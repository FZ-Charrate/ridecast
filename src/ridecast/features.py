"""Build the model features. Used by both training and the API."""

import holidays
import pandas as pd

from pathlib import Path

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
HOURLY_FILE = PROCESSED_DIR / "hourly_counts.parquet"
FEATURES_FILE = PROCESSED_DIR / "features.parquet"

NY_HOLIDAYS = list(holidays.US(subdiv="NY", years=[2026, 2027]).keys())
FEATURES = [
    "zone", "hour_of_day", "day_of_week", "is_weekend",
    "is_holiday", "is_next_day_working", "lag_168",
]


def add_calendar(rows: pd.DataFrame) -> pd.DataFrame:
    """Add the five calendar features, calculated from "hour"."""
    rows = rows.copy()  # don't change the caller's table
    # TODO: move your notebook code here (use rows instead of rows)

    rows["hour_of_day"] = rows["hour"].dt.hour


    rows["day_of_week"] = rows["hour"].dt.dayofweek


    rows["is_weekend"] = rows["day_of_week"].apply(lambda x: x in [5,6]).astype(int)


    rows["is_holiday"] = rows["hour"].dt.date.isin(NY_HOLIDAYS).astype(int)

    next_day = rows["hour"] + pd.Timedelta(days=1)

    next_is_weekend = next_day.dt.dayofweek.apply(lambda x: x in [5,6])

    next_is_holiday = next_day.dt.date.isin(NY_HOLIDAYS)

    rows["is_next_day_working"] = (~(next_is_weekend | next_is_holiday)).astype(int)


    return rows


def add_last_week(rows: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Add lag_168, looked up in history (columns: zone, hour, requests)."""
    # TODO: move your notebook code here
    #   Think: which table do you copy "past" from, and which table do you merge it into?


    

    past = history[["zone", "hour", "requests"]].copy()

    past["hour"] = past["hour"] + pd.Timedelta(hours= 168)

    past = past.rename(columns={"requests" : "lag_168"})

    rows = rows.merge(past, on=["zone","hour"], how="left")


    return rows


def build_features(rows: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Add all the features to rows."""
    # TODO: call the two functions above, one after the other
    return add_last_week(add_calendar(rows),history)



def main() -> None:
    """Build the features for the whole hourly table and save them."""
    # TODO: read HOURLY_FILE with pandas
    hourly = pd.read_parquet(HOURLY_FILE)

    # TODO: build the features (in training, which table is the history?)
    history = hourly.copy()
    data = build_features(hourly,history)

    # TODO: save data to FEATURES_FILE (hint: like save() in process.py)
    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)



    data.to_parquet(FEATURES_FILE,index=False)

    print(f"Saved {len(data):,} rows to {FEATURES_FILE}")  # expect 1,152,576


if __name__ == "__main__":
    main()