"""Turn the raw Uber/Lyft trips into one table: requests per zone and per hour.

Run from the project root:  python src/ridecast/process.py
"""

from functools import reduce
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

# ---------------------------------------------------------------- Settings
ROOT_DIR = Path(__file__).resolve().parents[2] # ridecast/
RAW_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_FILE = ROOT_DIR / "data" / "processed" / "hourly_counts.parquet"

MONTHS = ["2026-05", "2026-06", "2026-07", "2026-08", "2026-09", "2026-10"]
START = "2026-05-01 00:00:00"
END = "2026-11-01 00:00:00"        # not included
LAST_HOUR = "2026-10-31 23:00:00"  # the last hour of the table
TRAIN_END = "2026-09-01 00:00:00"  # not included
UNKNOWN_ZONES = [264, 265]


# ---------------------------------------------------------------- Already done in the notebooks
def start_spark() -> SparkSession:
    return (
        SparkSession.builder.master("local[4]")
        .config("spark.driver.memory", "4g")  # "2g" with 8 GB of RAM
        # Spark must never shift our New York times to the computer's time zone
        .config("spark.sql.session.timeZone", "UTC")
        .appName("process")
        .getOrCreate()
    )


def load_trips(spark: SparkSession) -> DataFrame:
    """Read the six files and stack them."""
    columns = ["PULocationID", "request_datetime", "pickup_datetime"]
    files = [RAW_DIR / f"fhvhv_tripdata_{month}.parquet" for month in MONTHS]
    monthly = [spark.read.parquet(str(file)).select(columns) for file in files] # A list of spark dataframes
    return reduce(lambda a, b: a.unionByName(b), monthly) #This just returns one big spark df


def clean_trips(trips: DataFrame) -> DataFrame:
    """Apply the rules from 02_data_cleaning. Returns: zone, demand_time."""
    return (
        trips
        .withColumn("demand_time", F.least("request_datetime", "pickup_datetime"))
        .withColumnRenamed("PULocationID", "zone")
        .dropna(subset=["zone", "demand_time"])
        .filter(~F.col("zone").isin(UNKNOWN_ZONES))
        .filter((F.col("demand_time") >= START) & (F.col("demand_time") < END))
        .select("zone", "demand_time")
    )


# ---------------------------------------------------------------- Your turn
def count_per_hour(trips: DataFrame) -> DataFrame:
    """One row per trip  ->  one row per (zone, hour). Returns: zone, hour, requests.

        zone  demand_time               zone  hour              requests
        132   May 4, 18:12      ->      132   May 4, 18:00      2
        132   May 4, 18:47              132   May 4, 19:00      1
        132   May 4, 19:03
    """
    # TODO 1a: add a column "hour": demand_time cut down to its hour.
    #   New function: F.date_trunc("hour", <column name>)
    #   Then add .cast("timestamp_ntz") to keep a time without time zone.

    trips = trips.withColumn(
    "hour",
    F.date_trunc("hour", "demand_time").cast("timestamp_ntz") # This turns anything between hour i and hour i+1 (excluded) to i
)
    #
    # TODO 1b: group by zone and hour, and count the rows in a column named "requests".
    #   Hint: groupBy(...).agg(F.count("*").alias(...))
    counts = trips.groupBy("hour","zone").agg(F.count("*").alias("requests"))
    return counts
   


def build_grid(spark: SparkSession, counts: DataFrame) -> DataFrame:
    """Every zone combined with every hour, even hours with no request. Returns: zone, hour."""
    # TODO 2a: the list of zones: the different zones with a request before TRAIN_END.
    #   Hint: filter, select, distinct
    #   Think: why only the training period, and not all six months?
    zones = counts.filter(F.col("hour") < F.lit(TRAIN_END)).select("zone").distinct()

    # Given: the first and last hour, as Spark timestamps
    first = F.lit(START).cast("timestamp_ntz")
    last = F.lit(LAST_HOUR).cast("timestamp_ntz")
    one_hour = F.expr("INTERVAL 1 HOUR")

    # TODO 2b: a table with one column "hour" and one row for each hour of the period.
    #   New functions:
    #     F.sequence(first, last, step)  makes ONE list with all the hours
    #     F.explode(list)                turns that list into one row per item
    #   Start from spark.range(1), a table with a single row, and use .select(...)
    #   Don't forget .alias("hour")
    hours =spark.range(1).select(F.explode(F.sequence(first, last, one_hour)).alias("hour"))

    # TODO 2c: combine every zone with every hour.
    #   New function: table_a.crossJoin(table_b)
    hour_zone_pairs = zones.crossJoin(hours)
    return hour_zone_pairs
    


def fill_zeros(grid: DataFrame, counts: DataFrame) -> DataFrame:
    """Add the counts to the grid, with 0 where there is none. Returns: zone, hour, requests."""
    # TODO 3a: join counts to the grid on zone AND hour, keeping every row of the grid.
    #   Hint: grid.join(counts, on=[...], how=...)
    #   Think: which "how" keeps the hours that have no match?
    #
    requests = grid.join(counts, on = ["hour","zone"], how ="left")
    # TODO 3b: hours with no match have requests = null. Replace null with 0.
    #   New function: .fillna(value, subset=[...])
    requests = requests.fillna(0, subset=["requests"])
    return requests
    


def save(table: DataFrame) -> None:
    """Save the table with pandas (small enough, and avoids Spark's write problem on Windows)."""
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # TODO 4: sort by zone then hour, convert to pandas, and save to OUTPUT_FILE.
    #   Hint: orderBy, toPandas, then the pandas method to_parquet(path, index=False)
    pandas_table = table.orderBy("zone", "hour").toPandas()
    pandas_table.to_parquet(OUTPUT_FILE,index=False)
    


# ---------------------------------------------------------------- Checks and main
def check(table: DataFrame, counts: DataFrame) -> None:
    """Stop with an error if the table is not what we expect."""
    result = table.agg(
        F.count("*").alias("rows"),
        F.count_distinct("zone").alias("zones"),
        F.count_distinct("hour").alias("hours"),
        F.count_if(F.col("requests").isNull()).alias("nulls"),
        F.count_if(F.col("requests") == 0).alias("zeros"),
        F.sum("requests").alias("requests"),
    ).first()
    counted = counts.agg(F.sum("requests")).first()[0]

    print(f"Rows: {result['rows']:,} = {result['zones']} zones x {result['hours']:,} hours")
    print(f"Hours with zero requests: {result['zeros']:,}")
    print(f"Requests: {result['requests']:,} of {counted:,} counted")

    assert result["hours"] == 184 * 24, "Some hours are missing"
    assert result["rows"] == result["zones"] * result["hours"], "Missing or repeated rows"
    assert result["nulls"] == 0, "Some counts are still null"


def main() -> None:
    spark = start_spark()
    trips = clean_trips(load_trips(spark))

    # cache() keeps this small result in memory, so Spark doesn't recount all the trips each time
    counts = count_per_hour(trips).cache()
    counts.show(5)

    grid = build_grid(spark, counts)
    print(f"Grid: {grid.count():,} rows")

    table = fill_zeros(grid, counts)
    check(table, counts)

    save(table)
    print("Saved:", OUTPUT_FILE)
    spark.stop()


if __name__ == "__main__":
    main()