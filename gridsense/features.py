"""Clean the raw meter readings and turn them into model features.

The golden rule of time-series features: a feature for time t may only use
information that is available BEFORE we predict t. Break that rule and the
model "sees the answer" during training (leakage) and looks far better than it
really is.

Task definition: at the start of interval t we predict hvac_kw for interval t
(a 15-minute-ahead forecast). We know:
  * all HVAC readings up to t-1           -> lags, rolling statistics
  * the outdoor temperature at t           -> from a weather sensor/forecast
  * the calendar                           -> cyclic time features
  * whether the home was occupied at t-1   -> smart-thermostat sensor
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# ------------------------------------------------------------------ cleaning
def load_raw(path=config.RAW_FILE) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["timestamp"])


def fill_short_gaps(s: pd.Series, max_gap: int) -> pd.Series:
    """Linearly interpolate runs of missing values that are at most `max_gap` long.

    (pandas' interpolate(limit=4) would fill the FIRST 4 values of a 24-value gap,
    inventing data in the middle of an outage. We only want to fill short gaps.)
    """
    missing = s.isna()
    run_id = (missing != missing.shift()).cumsum()               # label each run of equal values
    run_len = missing.groupby(run_id).transform("sum")           # length of each missing run
    fillable = missing & (run_len <= max_gap)
    return s.where(~fillable, s.interpolate(limit_area="inside"))


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = (raw.sort_values("timestamp")
             .drop_duplicates("timestamp")
             .set_index("timestamp"))

    # Put every reading on a complete 15-minute grid so that "shift(1)" really
    # means "15 minutes ago". Missing readings become NaN rows.
    full_index = pd.date_range(df.index.min(), df.index.max(), freq=config.FREQ, name="timestamp")
    df = df.reindex(full_index)
    df["is_imputed"] = df["hvac_kw"].isna()

    for col in ["outdoor_temp_c", "hvac_kw", "other_kw", "total_kw"]:
        df[col] = fill_short_gaps(df[col], config.MAX_GAP_TO_INTERPOLATE)
    df["occupied"] = df["occupied"].ffill(limit=config.MAX_GAP_TO_INTERPOLATE)
    return df


# ------------------------------------------------------------------ features
def add_cyclic_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode time as points on a circle so 23:45 is close to 00:00.

    hour = 23 and hour = 0 are 23 apart as numbers, but 15 minutes apart in reality.
    sin/cos of the angle puts them next to each other.
    """
    idx = df.index
    minute_of_day = idx.hour * 60 + idx.minute
    df["tod_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    df["tod_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
    df["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    df["doy_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    return df


def add_lag_features(df: pd.DataFrame, col: str, lags: list[int]) -> pd.DataFrame:
    for k in lags:
        df[f"{col}_lag_{k}"] = df[col].shift(k)          # value k steps (k*15 min) ago
    return df


def add_rolling_features(df: pd.DataFrame, col: str, windows: list[int]) -> pd.DataFrame:
    past = df[col].shift(1)          # <- THE important line: start from t-1, never include t
    for w in windows:
        roll = past.rolling(w, min_periods=w)
        df[f"{col}_roll_mean_{w}"] = roll.mean()
        df[f"{col}_roll_std_{w}"] = roll.std()
        df[f"{col}_roll_max_{w}"] = roll.max()
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df["outdoor_temp_c"]
    df["temp_lag_4"] = t.shift(4)
    df["temp_change_1h"] = t - t.shift(4)
    df["temp_roll_mean_16"] = t.rolling(16, min_periods=16).mean()   # temp at t is known, so t is allowed
    # Domain knowledge: HVAC works harder the further we are from a comfortable temperature
    df["cooling_degrees"] = np.clip(t - 22, 0, None)
    df["heating_degrees"] = np.clip(18 - t, 0, None)
    return df


def build_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    df = clean_df.copy()
    df = add_cyclic_time_features(df)
    df = add_lag_features(df, config.TARGET, config.LAGS)
    df = add_rolling_features(df, config.TARGET, config.ROLLING_WINDOWS)
    df = add_weather_features(df)
    df["occupied_lag_1"] = df["occupied"].shift(1)

    # Rows we cannot use:
    #  * the target itself was imputed (we must not train or grade on invented values)
    #  * any feature is missing (start of the series, or near a long outage)
    usable = ~df["is_imputed"] & df[feature_columns(df) + [config.TARGET]].notna().all(axis=1)
    return df.loc[usable].copy()


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Everything except the target, the raw same-interval readings and helper flags."""
    excluded = {config.TARGET, "other_kw", "total_kw", "occupied", "is_imputed"}
    # other_kw / total_kw at time t contain information about t that we would not
    # have when forecasting t (total_kw literally includes hvac_kw) -> leakage.
    return [c for c in df.columns if c not in excluded]


def main() -> pd.DataFrame:
    config.ensure_dirs()
    raw = load_raw()
    cleaned = clean(raw)
    feats = build_features(cleaned)
    feats.to_parquet(config.FEATURES_FILE)
    print(f"Raw readings: {len(raw):,} | on full grid: {len(cleaned):,} | "
          f"imputed: {int(cleaned['is_imputed'].sum()):,} | usable feature rows: {len(feats):,} | "
          f"features: {len(feature_columns(feats))}")
    return feats


if __name__ == "__main__":
    main()
