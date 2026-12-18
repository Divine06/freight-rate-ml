"""Cleaning + feature engineering shared by validation and final prediction.

Nothing here uses the label (posted_rate). The only cross-row statistic is the
daily market_index profile, which is computed from the *features* of train +
validation + December inputs, so it is available at prediction time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
COORD_COLS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
WINDOW = 30  # days, centred window used to detrend market_index


def load_frame(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def daily_market_profile(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Daily mean market_index (gaps interpolated) and its centred rolling trend."""
    allf = pd.concat([f[["date", "market_index"]] for f in frames])
    daily = allf.groupby("date")["market_index"].mean()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max())).interpolate()
    trend = daily.rolling(WINDOW, center=True, min_periods=1).mean()
    return pd.DataFrame({"daily_mi": daily, "trend_mi": trend})


def build_features(df: pd.DataFrame, profile: pd.DataFrame, use_time_dev: bool = True,
                   use_raw_mi: bool = False) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["log_distance"] = np.log(df["distance"])
    X["distance"] = df["distance"]
    X["equipment"] = df["equipment"].map(EQUIPMENT)
    # ~0.6% of weights are negative sign flips (|w| matches the normal range) -> abs();
    # missing weights stay NaN (HistGradientBoosting handles them natively).
    X["weight"] = df["weight"].abs()
    X["weight_missing"] = df["weight"].isna().astype(int)
    X["quote_signal"] = df["quote_signal"]
    for c in COORD_COLS:
        X[c] = df[c]
    daily = df["date"].map(profile["daily_mi"])
    trend = df["date"].map(profile["trend_mi"])
    mi = df["market_index"].fillna(daily)  # missing market_index -> that day's mean
    if use_time_dev:
        # deviation of this load's index from the slow seasonal trend
        X["mi_dev"] = mi - trend
    if use_raw_mi:
        X["market_index"] = mi
    return X


CATEGORICAL = ["equipment"]
