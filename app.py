"""GridSense dashboard: explore the meter data, the features and the model in the browser.

    streamlit run app.py

Then open the URL Streamlit prints (usually http://localhost:8501).
The sidebar lets you retrain the Random Forest with different settings and
compare the results with the baselines - a safe place to experiment.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from gridsense import config, features, generate, train

st.set_page_config(page_title="GridSense", page_icon="⚡", layout="wide")

MODEL_LABELS = {
    "baseline_train_mean": "Baseline: training mean",
    "baseline_same_time_yesterday": "Baseline: same time yesterday",
    "baseline_persistence_last_value": "Baseline: persistence (last value)",
    "random_forest_chronological": "Random Forest",
    "random_forest_with_LEAKY_feature": "Random Forest + LEAKY feature (fake!)",
}


BLUE, GOLD = "#1f4e8c", "#c9a227"


def ranked_hbar(series: pd.Series, x_title: str, ascending: bool = False) -> None:
    """Horizontal bars sorted by value. (st.bar_chart sorts text labels alphabetically,
    so we use Altair, which Streamlit ships with, to control the order.)"""
    df = series.rename("value").rename_axis("label").reset_index()
    chart = alt.Chart(df).mark_bar(color=BLUE).encode(
        x=alt.X("value:Q", title=x_title),
        y=alt.Y("label:N", sort="x" if ascending else "-x", title=None),
        tooltip=["label", alt.Tooltip("value:Q", format=".4f")],
    )
    st.altair_chart(chart, use_container_width=True)


# ------------------------------------------------------------------ data + model access
def data_version() -> float:
    """Changes whenever the pipeline rewrites the feature file -> invalidates the caches."""
    return config.FEATURES_FILE.stat().st_mtime if config.FEATURES_FILE.exists() else 0.0


@st.cache_data(show_spinner=False)
def load_raw(version: float) -> pd.DataFrame:
    return features.load_raw()


@st.cache_data(show_spinner=False)
def load_clean(version: float) -> pd.DataFrame:
    return features.clean(features.load_raw())


@st.cache_data(show_spinner=False)
def load_features(version: float) -> pd.DataFrame:
    return pd.read_parquet(config.FEATURES_FILE)


# cache_resource keeps the trained forests in memory without copying them
# (cache_data would pickle a ~100 MB model on every call). max_entries limits memory use.
@st.cache_resource(show_spinner="Training the Random Forest (10-20 s)...", max_entries=3)
def experiment(n_estimators: int, min_samples_leaf: int, max_features: float,
               test_fraction: float, version: float) -> dict:
    rf = dict(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
              max_features=max_features)
    return train.evaluate_models(load_features(version), test_fraction=test_fraction, rf_overrides=rf)


def run_full_pipeline() -> None:
    generate.main()
    feats = features.main()
    train.run(feats)
    st.cache_data.clear()
    st.cache_resource.clear()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("⚡ GridSense")
    if st.button("Run full pipeline", type="primary", use_container_width=True,
                 help="generate data -> clean -> features -> train -> save model and reports"):
        with st.spinner("Generating, cleaning, engineering features, training (~20 s)..."):
            run_full_pipeline()
        st.success("Pipeline finished. Model and reports saved.")

    if not config.FEATURES_FILE.exists():
        st.info("No data yet - click **Run full pipeline**.")
        st.stop()

    st.subheader("Experiment with the model")
    defaults = config.RF_PARAMS
    with st.form("settings"):
        n_estimators = st.slider("Trees (n_estimators)", 10, 300, defaults["n_estimators"], step=10)
        min_samples_leaf = st.slider("Min rows per leaf (min_samples_leaf)", 1, 50,
                                     defaults["min_samples_leaf"])
        max_features = st.slider("Share of features per split (max_features)", 0.1, 1.0,
                                 float(defaults["max_features"]), step=0.1)
        test_fraction = st.slider("Test set = last X of the year", 0.1, 0.4,
                                  config.TEST_FRACTION, step=0.05)
        st.form_submit_button("Train with these settings", use_container_width=True)
    st.caption("Defaults come from `gridsense/config.py`. Experiments here are NOT saved; "
               "the saved model always comes from **Run full pipeline**.")

version = data_version()
raw = load_raw(version)
clean = load_clean(version)
feats = load_features(version)
exp = experiment(n_estimators, min_samples_leaf, round(max_features, 2), round(test_fraction, 2),
                 version)

# ------------------------------------------------------------------ header
st.title("GridSense – Smart-Meter Pipeline & HVAC Load Analytics")
rf = exp["results"]["random_forest_chronological"]
persist = exp["results"]["baseline_persistence_last_value"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Meter readings", f"{len(raw):,}",
          help=f"15-minute readings in the raw file; {len(clean) - len(raw):,} intervals are missing")
c2.metric("Features", len(exp["features"]))
c3.metric("Random Forest MAE", f"{rf['mae_kw']:.4f}",
          help="Mean absolute error in kW on the held-out test period")
c4.metric("Error cut vs persistence", f"{100 * (1 - rf['mae_kw'] / persist['mae_kw']):.0f}%",
          help=f"Persistence baseline MAE {persist['mae_kw']:.4f} kW vs Random Forest {rf['mae_kw']:.4f} kW")

tabs = st.tabs(["Meter data", "Features", "Model results", "Leakage lab", "Cross-validation"])

# ------------------------------------------------------------------ Meter data
with tabs[0]:
    st.subheader("One week of raw readings")
    days = pd.Series(raw["timestamp"].dt.normalize().unique())
    start = st.select_slider("Week starting", options=list(days.dt.date[::7]),
                             value=days.dt.date.iloc[182 - 182 % 7])
    week = clean.loc[pd.Timestamp(start): pd.Timestamp(start) + pd.Timedelta(days=7)]
    left, right = st.columns([3, 2])
    left.line_chart(week[["hvac_kw", "other_kw"]], color=["#1f4e8c", "#c9a227"], y_label="kW")
    right.line_chart(week["outdoor_temp_c"], color="#c0392b", y_label="outdoor °C")
    st.caption("HVAC (blue) follows the outdoor temperature (red) and the occupancy schedule: "
               "it ramps up when people come home and the thermostat setpoint changes. "
               "Gaps are meter outages.")

    st.subheader("Monthly energy use")
    monthly = (clean.resample("ME")[["hvac_kw", "other_kw"]].sum() * 0.25)   # kW x 0.25 h = kWh
    monthly.index = monthly.index.strftime("%b")
    monthly.columns = ["HVAC", "other"]
    long = monthly.rename_axis("month").reset_index().melt("month", var_name="load", value_name="kWh")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("month:N", sort=list(monthly.index), title=None),     # calendar order, not A-Z
        y=alt.Y("kWh:Q", title="kWh"),
        color=alt.Color("load:N", scale=alt.Scale(range=[BLUE, GOLD]), title=None),
        tooltip=["month", "load", alt.Tooltip("kWh:Q", format=",.0f")],
    ), use_container_width=True)
    st.caption("Energy (kWh) = power (kW) × time. Each reading covers 0.25 h, so kWh = sum(kW) × 0.25. "
               "Heating dominates winter, cooling dominates summer.")

    st.subheader("Data quality")
    missing = clean["is_imputed"]
    run_id = (missing != missing.shift()).cumsum()
    gaps = (clean[missing].assign(run=run_id[missing]).reset_index()
            .groupby("run")["timestamp"].agg(["min", "count"]))
    gaps.columns = ["gap starts", "missing readings"]
    long_gaps = gaps[gaps["missing readings"] > config.MAX_GAP_TO_INTERPOLATE]
    q1, q2, q3 = st.columns(3)
    q1.metric("Missing readings", int(missing.sum()))
    q2.metric("Short gaps (interpolated)", int((gaps["missing readings"] <= config.MAX_GAP_TO_INTERPOLATE).sum()))
    q3.metric("Long outages (left missing)", len(long_gaps))
    st.dataframe(long_gaps, hide_index=True)

# ------------------------------------------------------------------ Features
with tabs[1]:
    st.subheader("The feature table the model learns from")
    st.dataframe(feats[exp["features"] + [config.TARGET]].head(200), use_container_width=True)

    st.subheader("Why shift(1)? Rolling features must only use the past")
    demo = clean[["hvac_kw"]].iloc[30_000:30_012].copy()
    demo["roll_mean_4 (correct: shift(1))"] = clean["hvac_kw"].shift(1).rolling(4).mean().iloc[30_000:30_012]
    demo["roll_mean_4 (LEAKY: includes now)"] = clean["hvac_kw"].rolling(4).mean().iloc[30_000:30_012]
    st.dataframe(demo.round(3), use_container_width=True)
    st.caption("The leaky column contains a quarter of the current value - the very thing we are "
               "trying to predict. See the *Leakage lab* tab for what that does to the score.")

    left, right = st.columns(2)
    with left:
        st.subheader("Cyclic time encoding")
        circle = feats[["tod_sin", "tod_cos"]].iloc[:96]
        st.scatter_chart(circle, x="tod_sin", y="tod_cos", color="#1f4e8c", height=330)
        st.caption("96 readings of one day form a circle: 23:45 sits next to 00:00, which a plain "
                   "`hour` number (23 vs 0) cannot express.")
    with right:
        st.subheader("Any feature vs the target")
        choice = st.selectbox("Feature", exp["features"],
                              index=exp["features"].index("outdoor_temp_c"))
        sample = feats.sample(3000, random_state=0)
        st.scatter_chart(sample, x=choice, y=config.TARGET, color="#1f4e8c", height=330)

# ------------------------------------------------------------------ Model results
with tabs[2]:
    test = exp["test"]
    st.subheader("Scores on the held-out test period")
    st.caption(f"Train {exp['train'].index.min():%d %b} → {exp['train'].index.max():%d %b %Y} "
               f"({len(exp['train']):,} rows) · Test {test.index.min():%d %b} → "
               f"{test.index.max():%d %b %Y} ({len(test):,} rows) · chronological split")
    table = pd.DataFrame(exp["results"]).T.rename(index=MODEL_LABELS)
    table.columns = ["MAE (kW)", "RMSE (kW)", "R²"]
    st.dataframe(table, use_container_width=True)
    honest = table.drop(index=[MODEL_LABELS["random_forest_with_LEAKY_feature"],
                               MODEL_LABELS["baseline_train_mean"]])
    ranked_hbar(honest["MAE (kW)"], "MAE (kW) - lower is better", ascending=True)

    st.subheader("Actual vs predicted")
    s = pd.DataFrame({"actual": test[config.TARGET], "predicted": exp["pred"]}, index=test.index)
    test_days = pd.Series(s.index.normalize().unique()).dt.date
    wk = st.select_slider("Test week starting", options=list(test_days[::7]))
    view = s.loc[pd.Timestamp(wk): pd.Timestamp(wk) + pd.Timedelta(days=7)]
    view = view.reindex(pd.date_range(view.index.min(), view.index.max(), freq=config.FREQ))
    st.line_chart(view, color=["#9aa5b1", "#1f4e8c"], y_label="HVAC kW")

    left, right = st.columns(2)
    with left:
        st.subheader("Error distribution")
        err = (s["predicted"] - s["actual"]).clip(-0.1, 0.1)        # tails go into the end bins
        counts, edges = np.histogram(err, bins=np.arange(-0.1, 0.1001, 0.005))
        hist = pd.DataFrame({"from": edges[:-1], "to": edges[1:], "intervals": counts, "zero": 0})
        st.altair_chart(alt.Chart(hist).mark_rect(color=BLUE).encode(   # each bar = a rectangle
            x=alt.X("from:Q", title="prediction error (kW)"), x2="to:Q",
            y=alt.Y("intervals:Q", title="intervals"), y2="zero:Q",
            tooltip=[alt.Tooltip("from:Q", format="+.3f"), alt.Tooltip("to:Q", format="+.3f"), "intervals"],
        ), use_container_width=True)
        st.caption("Most errors are within ±0.03 kW - roughly the size of the simulated meter noise "
                   "(0.02 kW), which no model can predict.")
    with right:
        st.subheader("Feature importance (top 12)")
        ranked_hbar(exp["importances"].head(12), "mean decrease in impurity")
        st.caption("Recent HVAC load dominates because of the building's thermal inertia. "
                   "Impurity importance splits credit between correlated lags - treat it as a hint.")

# ------------------------------------------------------------------ Leakage lab
with tabs[3]:
    st.subheader("What data leakage does to a score")
    res = exp["results"]
    good = res["random_forest_chronological"]["mae_kw"]
    leaky = res["random_forest_with_LEAKY_feature"]["mae_kw"]
    l1, l2, l3 = st.columns(3)
    l1.metric("Honest model MAE", f"{good:.4f} kW")
    l2.metric("Same model + 1 leaky feature", f"{leaky:.4f} kW")
    l3.metric("Looks better by", f"{100 * (1 - leaky / good):.0f}%", "but it is fake", delta_color="off")
    st.markdown("""
The leaky model gets **one extra feature**: `hvac_kw.rolling(4).mean()` *without* `shift(1)`.
That window includes the current interval - part of the answer. In training and testing the value
is available, so the score improves. **In production it is not available** (we are predicting
that interval), so the real-world error would be worse than the honest model's.

Two rules that prevent this:
1. Every feature for time *t* may only use data available **before** predicting *t*
   (here: `shift(1)` before any rolling window; `total_kw` at *t* is excluded because it contains `hvac_kw`).
2. Split **chronologically**: train on the past, test on the future. A shuffled split lets the model
   train on rows from after the test rows, whose lag features contain test answers.
""")

# ------------------------------------------------------------------ Cross-validation
with tabs[4]:
    st.subheader("Walk-forward cross-validation (TimeSeriesSplit)")
    st.markdown("Each fold trains on everything **before** a block and validates on that block. "
                "Five folds = five honest 'what if we had deployed then?' tests.")
    if st.button("Run 5-fold walk-forward CV (~15 s)"):
        details: list = []
        with st.spinner("Training 5 forests..."):
            train.time_series_cv(exp["train"], exp["features"], details=details)
        st.session_state["cv"] = pd.DataFrame(details)
    if "cv" in st.session_state:
        cv = st.session_state["cv"]
        st.dataframe(cv, hide_index=True, use_container_width=True)
        st.bar_chart(cv.set_index("fold")["mae_kw"], color="#1f4e8c", y_label="MAE (kW)")
        st.caption("A fold whose validation period is the first hot summer weeks has a much higher "
                   "error: summer AC loads are higher than anything in its training data, and a "
                   "Random Forest cannot predict above the values it has seen (no extrapolation).")
