"""Train and evaluate the HVAC load model with a CHRONOLOGICAL train/test split.

Outputs
    models/hvac_random_forest.joblib    the trained model
    reports/metrics.json                every number printed below
    reports/test_week.png               actual vs predicted for one test week
    reports/feature_importance.png      which features the forest relied on
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from . import config
from .features import feature_columns


def chronological_split(df: pd.DataFrame, test_fraction: float = config.TEST_FRACTION
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Past -> train, future -> test. Never shuffle a time series."""
    df = df.sort_index()
    cut = int(len(df) * (1 - test_fraction))
    train, test = df.iloc[:cut], df.iloc[cut:]
    assert train.index.max() < test.index.min(), "train must end before test starts"
    return train, test


def scores(y_true, y_pred) -> dict:
    return {
        "mae_kw": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_kw": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def fit_forest(X: pd.DataFrame, y: pd.Series, **overrides) -> RandomForestRegressor:
    model = RandomForestRegressor(**{**config.RF_PARAMS, **overrides})
    return model.fit(X, y)


def time_series_cv(train: pd.DataFrame, features: list[str], n_splits: int = 5,
                   details: list | None = None) -> list[float]:
    """Walk-forward validation inside the training period: each fold trains on the past
    and validates on the block right after it. Pass a list as `details` to collect
    the date range of every fold."""
    maes = []
    for fold, (tr, va) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(train), start=1):
        m = fit_forest(train.iloc[tr][features], train.iloc[tr][config.TARGET], n_estimators=100)
        mae = mean_absolute_error(train.iloc[va][config.TARGET], m.predict(train.iloc[va][features]))
        maes.append(round(float(mae), 4))
        print(f"  CV fold {fold}: train {len(tr):>6,} rows -> validate {len(va):>5,} rows  MAE {mae:.4f} kW")
        if details is not None:
            details.append({"fold": fold, "train_until": train.index[tr[-1]].date(),
                            "validate_from": train.index[va[0]].date(),
                            "validate_to": train.index[va[-1]].date(), "mae_kw": round(float(mae), 4)})
    return maes


def evaluate_models(features_df: pd.DataFrame, test_fraction: float = config.TEST_FRACTION,
                    rf_overrides: dict | None = None, include_leaky: bool = True) -> dict:
    """Split, score the baselines, train the forest (+ the leaky demo). Writes no files,
    so the Streamlit app can call it with different settings."""
    features = feature_columns(features_df)
    target = config.TARGET
    rf_overrides = rf_overrides or {}
    train, test = chronological_split(features_df, test_fraction)

    # ---- Baselines: a model is only interesting if it beats these
    y_test = test[target]
    results = {
        "baseline_train_mean": scores(y_test, np.full(len(test), train[target].mean())),
        "baseline_same_time_yesterday": scores(y_test, test[f"{target}_lag_96"]),
        "baseline_persistence_last_value": scores(y_test, test[f"{target}_lag_1"]),
    }

    # ---- Random Forest
    model = fit_forest(train[features], train[target], **rf_overrides)
    pred = model.predict(test[features])
    results["random_forest_chronological"] = scores(y_test, pred)

    # ---- What leakage looks like: add ONE feature that forgot the shift(1).
    # rolling(4).mean() WITHOUT shift includes the current value, i.e. part of the answer.
    if include_leaky:
        leaky_col = f"{target}_roll_mean_4_LEAKY"
        leaky_df = features_df.assign(**{leaky_col: features_df[target].rolling(4).mean()}).dropna()
        tr_l, te_l = chronological_split(leaky_df, test_fraction)
        leaky = fit_forest(tr_l[features + [leaky_col]], tr_l[target], **rf_overrides)
        results["random_forest_with_LEAKY_feature"] = scores(
            te_l[target], leaky.predict(te_l[features + [leaky_col]]))

    importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    return {"features": features, "train": train, "test": test, "pred": pred, "model": model,
            "results": results, "importances": importances}


def run(features_df: pd.DataFrame, do_cv: bool = False) -> dict:
    config.ensure_dirs()
    target = config.TARGET
    out = evaluate_models(features_df)
    features, train, test, pred, model, results, importances = (
        out["features"], out["train"], out["test"], out["pred"], out["model"], out["results"],
        out["importances"])
    y_test = test[target]
    print(f"Train: {train.index.min():%Y-%m-%d} -> {train.index.max():%Y-%m-%d}  ({len(train):,} rows)")
    print(f"Test : {test.index.min():%Y-%m-%d} -> {test.index.max():%Y-%m-%d}  ({len(test):,} rows)")

    if do_cv:
        print("Walk-forward cross-validation on the training period:")
        maes = time_series_cv(train, features)
        results["time_series_cv_mae_kw"] = {"folds": maes, "mean": round(float(np.mean(maes)), 4)}

    # ---- Save everything
    # compress=3: ~4x smaller file for a forest of 200 trees, a little slower to save/load
    joblib.dump({"model": model, "features": features}, config.MODEL_FILE, compress=3)
    meta = {
        "target": target,
        "n_features": len(features),
        "train_period": [str(train.index.min()), str(train.index.max())],
        "test_period": [str(test.index.min()), str(test.index.max())],
        "train_rows": len(train),
        "test_rows": len(test),
        "test_target_mean_kw": round(float(y_test.mean()), 4),
        "results": results,
    }
    config.METRICS_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    plot_test_week(test, pred)
    plot_importance(importances)

    print("\n{:<36} {:>8} {:>8} {:>7}".format("model", "MAE kW", "RMSE kW", "R2"))
    for name, s in results.items():
        if "mae_kw" in s:
            print(f"{name:<36} {s['mae_kw']:>8.4f} {s['rmse_kw']:>8.4f} {s['r2']:>7.4f}")
    print("\nTop 8 features:")
    print(importances.head(8).round(4).to_string())
    print(f"\nSaved model -> {config.MODEL_FILE}\nSaved metrics -> {config.METRICS_FILE}")
    return meta


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_test_week(test: pd.DataFrame, pred: np.ndarray) -> None:
    plt = _plt()
    s = pd.DataFrame({"actual": test[config.TARGET], "predicted": pred}, index=test.index)
    week = s.loc[s.index.min(): s.index.min() + pd.Timedelta(days=7)]
    # put the week back on a full 15-min grid so unusable stretches show as GAPS, not straight lines
    week = week.reindex(pd.date_range(week.index.min(), week.index.max(), freq=config.FREQ))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(week.index, week["actual"], color="#9aa5b1", linewidth=2.5, label="actual")
    ax.plot(week.index, week["predicted"], color="#1f4e8c", linewidth=1.2, label="predicted")
    ax.set_ylabel("HVAC load (kW)")
    ax.set_title("First week of the test period: actual vs predicted HVAC load")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "test_week.png", dpi=130)
    plt.close(fig)


def plot_importance(importances: pd.Series, top: int = 15) -> None:
    plt = _plt()
    imp = importances.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp.index, imp.values, color="#1f4e8c")
    ax.set_xlabel("importance (mean decrease in impurity)")
    ax.set_title(f"Top {top} features")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "feature_importance.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    run(pd.read_parquet(config.FEATURES_FILE))
