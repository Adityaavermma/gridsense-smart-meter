"""Run from the project folder with:  python -m pytest -q"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gridsense import config
from gridsense.features import (add_cyclic_time_features, add_rolling_features, build_features,
                                clean, feature_columns, fill_short_gaps)
from gridsense.generate import generate
from gridsense.train import chronological_split


def test_generation_is_reproducible():
    a, b = generate(seed=1), generate(seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_fill_short_gaps_only_fills_short_gaps():
    s = pd.Series([1.0, np.nan, 3.0, np.nan, np.nan, np.nan, np.nan, np.nan, 9.0])
    out = fill_short_gaps(s, max_gap=2)
    assert out[1] == 2.0                      # 1-long gap filled
    assert out[3:8].isna().all()              # 5-long gap left alone


def test_clean_puts_data_on_a_full_grid():
    ts = pd.date_range("2024-01-01", periods=10, freq="15min")
    raw = pd.DataFrame({"timestamp": ts, "outdoor_temp_c": 10.0, "occupied": 1,
                        "hvac_kw": np.arange(10.0), "other_kw": 0.2, "total_kw": 0.2})
    raw = raw.drop(index=[4])                 # one missing reading
    out = clean(raw)
    assert len(out) == 10
    assert out["is_imputed"].sum() == 1
    assert out.loc[ts[4], "hvac_kw"] == 4.0   # linear interpolation


def test_rolling_features_do_not_peek_at_current_value():
    idx = pd.date_range("2024-01-01", periods=6, freq="15min")
    df = pd.DataFrame({"hvac_kw": [0, 0, 0, 0, 100.0, 0]}, index=idx)
    out = add_rolling_features(df, "hvac_kw", [2])
    # at the spike row, the rolling mean must still be 0 (only past values)
    assert out.loc[idx[4], "hvac_kw_roll_mean_2"] == 0
    assert out.loc[idx[5], "hvac_kw_roll_mean_2"] == 50


def test_cyclic_time_makes_midnight_close_to_2345():
    idx = pd.DatetimeIndex(["2024-01-01 23:45", "2024-01-02 00:00", "2024-01-02 12:00"])
    df = add_cyclic_time_features(pd.DataFrame(index=idx))
    pts = df[["tod_sin", "tod_cos"]].to_numpy()
    assert np.linalg.norm(pts[0] - pts[1]) < 0.1        # 15 minutes apart
    assert np.linalg.norm(pts[1] - pts[2]) > 1.9        # 12 hours apart = opposite side


def test_no_leaky_columns_and_chronological_split():
    feats = build_features(clean(generate(seed=3)))
    cols = feature_columns(feats)
    for leaky in (config.TARGET, "total_kw", "other_kw"):
        assert leaky not in cols
    train, test = chronological_split(feats)
    assert train.index.max() < test.index.min()
    assert not feats["is_imputed"].any()
