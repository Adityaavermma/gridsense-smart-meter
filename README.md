# GridSense – Smart-Meter Data Pipeline & Load Analytics

**Stack:** Python · pandas · NumPy · scikit-learn · Matplotlib · Streamlit

GridSense is a reproducible pipeline that:
1. **generates** one year of 15-minute smart-meter readings for a home (35,136 intervals),
2. **cleans** them (puts them on a complete time grid, fills only short gaps),
3. **engineers features** – lags, rolling statistics, cyclic time features,
4. trains a **Random Forest** to estimate the home's HVAC load for the next 15 minutes,
   using a **chronological train/test split** so there is no data leakage.

Result from this code: **MAE 0.0205 kW** on the held-out last 20% of the year,
about half the error of the best simple baseline (0.0397 kW).

This README teaches every idea in the project. Read it once, run the pipeline,
then read the code in the order of section 3.

---

## Table of contents
1. [Run it](#1-run-it)
2. [The problem](#2-the-problem)
3. [The big picture and folder tour](#3-the-big-picture-and-folder-tour)
4. [Step 1 – Generating the data](#4-step-1--generating-the-data)
5. [Step 2 – Cleaning a time series](#5-step-2--cleaning-a-time-series)
6. [Step 3 – Feature engineering](#6-step-3--feature-engineering)
7. [Step 4 – Data leakage and the chronological split](#7-step-4--data-leakage-and-the-chronological-split)
8. [Step 5 – The Random Forest](#8-step-5--the-random-forest)
9. [Step 6 – Evaluation: metrics and baselines](#9-step-6--evaluation)
10. [Results from this code](#10-results-from-this-code)
11. [Reproducibility](#11-reproducibility)
12. [The Streamlit dashboard](#12-the-streamlit-dashboard)
13. [Exercises](#13-exercises)
14. [Interview questions](#14-interview-questions)
15. [Explaining the project in 60 seconds](#15-explaining-the-project-in-60-seconds)
16. [Honest notes](#16-honest-notes)

---

## 1. Run it

Open PowerShell **in this folder** (`gridsense-smart-meter`).

```powershell
python -m venv .venv
```
```powershell
.\.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt
```
(With Anaconda everything is already installed, so you can skip these three.)

Run the whole pipeline (~20 seconds):
```powershell
python -m gridsense.pipeline
```
Add walk-forward cross-validation (~30 seconds):
```powershell
python -m gridsense.pipeline --cv
```
Run the tests:
```powershell
python -m pytest -q
```

Open the **dashboard** (explore the data, features and model; retrain with different settings – section 12):
```powershell
streamlit run app.py
```
then open http://localhost:8501.

You can also run steps one at a time: `python -m gridsense.generate`, then
`python -m gridsense.features`, then `python -m gridsense.train`.

Outputs:
| File | What it is |
|---|---|
| `data/raw/smart_meter_15min.csv` | the raw meter readings (with gaps, like a real meter) |
| `data/processed/features.parquet` | the model-ready feature table |
| `models/hvac_random_forest.joblib` | the trained model + its feature list |
| `reports/metrics.json` | every metric, periods, row counts |
| `reports/test_week.png` | actual vs predicted HVAC load for one test week |
| `reports/feature_importance.png` | which features the model used most |

---

## 2. The problem

A **smart meter** records how much electricity a home uses, typically every
15 or 30 minutes. 96 readings a day, 35,000 a year, per home – this is
**time-series data**: values ordered in time, where each value depends on the
ones before it.

**HVAC** (Heating, Ventilation and Air Conditioning) is usually the biggest and
most weather-dependent load in a home. Estimating it a short time ahead is useful for:
- **utilities** – grid planning and *demand response* (asking homes to reduce AC use at peak),
- **customers** – "your AC used 40% of your bill",
- **anomaly detection** – an AC drawing much more than expected may be faulty.

**Our task:** at the start of every 15-minute interval, estimate the HVAC power (kW)
for that interval, using only information available at that moment.

Two vocabulary words:
- **kW (kilowatt)** = power, how fast energy is used right now. **kWh** = energy, power × time.
  We predict average kW over each 15-minute interval.
- **MAE 0.0205 kW** = on average our estimate is off by 20.5 watts – about a small LED bulb.

---

## 3. The big picture and folder tour

```mermaid
flowchart LR
    G[generate.py<br/>simulate 1 year] --> R[(raw CSV<br/>34,984 readings<br/>with gaps)]
    R --> C[features.clean<br/>full 15-min grid<br/>fill short gaps]
    C --> F[features.build_features<br/>lags · rolling · cyclic]
    F --> P[(features.parquet)]
    P --> S{chronological split<br/>first 80% / last 20%}
    S --> B[baselines]
    S --> M[Random Forest]
    B --> E[metrics.json<br/>plots]
    M --> E
```

```
gridsense-smart-meter/
├── gridsense/
│   ├── config.py      every setting: seed, dates, lags, windows, model params
│   ├── generate.py    the home simulator (weather, occupancy, thermostat, meter)
│   ├── features.py    cleaning + feature engineering
│   ├── train.py       split, baselines, Random Forest, leakage demo, CV, plots
│   └── pipeline.py    runs everything in order
├── app.py             Streamlit dashboard (section 12)
├── .streamlit/config.toml
├── tests/test_features.py
└── requirements.txt
```

Read in this order: `config.py` → `generate.py` → `features.py` → `train.py` → `pipeline.py`.

---

## 4. Step 1 – Generating the data

Open `gridsense/generate.py`. Why simulate? Real household data is private and
hard to get, and – more importantly – with a simulator **we know the true HVAC
load**, so we can measure exactly how well the model recovers it.

Each column is built from a simple, explainable assumption:

**Outdoor temperature** (`outdoor_temperature`)
```
temp = seasonal + daily + weather
```
- *seasonal*: a sine wave over the year – cold in January (~10 °C), hot in July (~30 °C+).
- *daily*: a sine wave over the day – coldest around 03:00, warmest around 15:00.
- *weather*: an **AR(1) process**, `weather[t] = 0.998 × weather[t-1] + small noise`.
  Each value is mostly the previous value plus a nudge, which creates warm and cold
  spells that last several days, like real weather. (AR = *autoregressive*: the series
  regresses on its own past.)

**Occupancy** (`occupancy`) – on weekdays people leave around 08:30 and return around
17:45, with a random shift every day; on weekends they're mostly home.

**HVAC load** (`hvac_load`) – a thermostat plus a building:
- *Setpoints*: cool above 24 °C when home, 27 °C when away; heat below 20.5 °C when home, 17 °C when away.
- *Demand*: 0.17 kW per degree too hot, 0.14 kW per degree too cold, plus solar gain at midday, capped at 3.5 kW (equipment capacity).
- **Thermal inertia**: a house does not change instantly. Each step the load moves 35% of
  the way toward the new demand: `hvac[t] = hvac[t-1] + 0.35 × (demand[t] − hvac[t-1])`.
  This is why *past* load is such a good predictor of *current* load.
- *Meter noise*: ±0.02 kW random noise while the unit runs. No model can predict noise,
  so this sets a floor on the achievable error.

**Other load** – fridge cycling, evening lights, cooking at 19:00, random kettle/microwave spikes.
`total_kw = hvac_kw + other_kw` is what the main meter would show.

**Missing readings** (`make_missing`) – 0.3% random dropped readings plus two
6-hour outages, because real meters lose data (network problems, power cuts).

---

## 5. Step 2 – Cleaning a time series

Open `features.py`, function `clean()`.

**1. Sort, de-duplicate, and put on a complete grid.**
```python
full_index = pd.date_range(start, end, freq="15min")
df = df.reindex(full_index)
```
The raw file has 34,984 rows, but a full year has 35,136 intervals. After
`reindex`, missing intervals become explicit `NaN` rows. This matters because
later `shift(1)` means "the previous row" – and we need the previous row to be
**exactly 15 minutes ago**, not 6 hours ago across an outage.

**2. Remember what was missing:** `is_imputed = True` for those 152 rows.

**3. Fill only short gaps** (`fill_short_gaps`). A missing 15-minute reading between
two known readings can safely be **linearly interpolated** (drawn as a straight line
between the neighbours). A 6-hour outage cannot – that would be inventing data.

Common trap: `series.interpolate(limit=4)` does *not* mean "only fill gaps up to 4". It
fills the **first 4 values of every gap**, including long ones. Our function measures each
gap's length first and only fills gaps of ≤ 4 readings (1 hour):
```python
run_id  = (missing != missing.shift()).cumsum()        # number each run of missing/non-missing
run_len = missing.groupby(run_id).transform("sum")     # length of each missing run
fillable = missing & (run_len <= max_gap)
```

**4. Never train or grade on invented targets.** Interpolated values are fine as
*inputs* (lag features), but rows whose *target* was imputed are dropped in
`build_features`. Otherwise you'd be rewarding the model for predicting your own interpolation.

---

## 6. Step 3 – Feature engineering

A model can only learn from the columns you give it. **Feature engineering** turns
raw readings into inputs that expose the patterns.

### First: define what is known when
At the start of interval *t* we know:
| Information | Available? | Why |
|---|---|---|
| HVAC load up to *t−1* | yes | the meter has reported it |
| HVAC load at *t* | **no** | that's what we predict |
| Outdoor temperature at *t* | yes | weather sensor / forecast |
| Occupancy at *t−1* | yes | thermostat motion sensor |
| `total_kw` at *t* | **no** | it literally contains `hvac_kw` at *t* |

Every feature must respect this table. Breaking it is **leakage** (section 7).

### Lag features – "what was the value k steps ago?"
```python
df["hvac_kw_lag_1"]  = df["hvac_kw"].shift(1)    # 15 minutes ago
df["hvac_kw_lag_96"] = df["hvac_kw"].shift(96)   # same time yesterday
```
Lags used: 1, 2, 3, 4, 8, 96 steps (15 min, 30 min, 45 min, 1 h, 2 h, 1 day).

### Rolling statistics – "what has the recent past looked like?"
```python
past = df["hvac_kw"].shift(1)                  # <- start from t-1
df["hvac_kw_roll_mean_4"] = past.rolling(4).mean()   # mean of the last hour
```
Windows: 4, 16, 96 steps (1 h, 4 h, 24 h); statistics: mean, std (how jumpy), max.

The `shift(1)` is **the most important line in the project**. `rolling(4)` on the raw
column would include the current value – a quarter of the answer. Section 7 shows how
much that "helps" a model, falsely.

### Cyclic time features – "time is a circle"
If you give a model `hour = 0 … 23`, it thinks 23:00 and 00:00 are 23 apart, though
they're one hour apart. Fix: put time on a circle and give the model the x/y position.
```python
angle = 2π × minute_of_day / 1440
tod_sin = sin(angle);  tod_cos = cos(angle)
```
```
            00:00  (sin 0, cos 1)
               •
   18:00 •           • 06:00
               •
            12:00  (sin 0, cos -1)
```
Now 23:45 and 00:00 are neighbours. You need **both** sin and cos: sin alone gives
03:00 and 09:00 the same value (0.707), so two different times would look identical.
The (sin, cos) pair makes every time of day unique.
We do this for time-of-day, day-of-week and day-of-year, plus `is_weekend`.

### Weather and domain features
- `temp_lag_4`, `temp_change_1h`, `temp_roll_mean_16` – the building reacts to recent weather, not just now.
- `cooling_degrees = max(0, T − 22)`, `heating_degrees = max(0, 18 − T)` – **domain knowledge**:
  HVAC works harder the further outside the comfort band. (Energy analysts call daily
  totals of these *degree days*.) A tree could learn this split itself, but handing it
  over makes learning easier.

`feature_columns()` returns the final **29 features**, and explicitly excludes
`hvac_kw`, `total_kw`, `other_kw`, `occupied` (at *t*) and `is_imputed`.

**Cost of an outage:** features with a 96-step lookback need a full day of history.
So a 6-hour outage removes ~30 hours of usable rows. You can see this as a gap in
`reports/test_week.png`.

---

## 7. Step 4 – Data leakage and the chronological split

**Data leakage** = the model has access, during training or evaluation, to
information it would *not* have in real use. The score looks great; the deployed
model disappoints. It's the most common serious mistake in applied ML.

Three forms, all relevant here:
1. **Target leakage in features** – a feature contains the answer (`total_kw` at *t*, or an unshifted rolling mean).
2. **Temporal leakage in the split** – training on the future to predict the past.
3. **Preprocessing leakage** – e.g. scaling with the mean of the *whole* dataset (test included). (Random Forests don't need scaling, so we avoid this one entirely.)

### Why not a random split?
`train_test_split(shuffle=True)` scatters rows randomly. For a time series that means:
- the model trains on **Friday** and is tested on **Thursday** – in real life you never have the future;
- the training row for 10:15 contains `hvac_kw_lag_1` = the value at 10:00 – which may be a *test* answer;
- neighbouring rows are near-duplicates, so the test set is not "new" data.
The score no longer measures what you care about: *how well will this work tomorrow?*

### The chronological split
```python
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]     # past -> train, future -> test
assert train.index.max() < test.index.min()
```
Train: 2 Jan → 19 Oct 2024. Test: 19 Oct → 31 Dec 2024. The model is graded on a
period it has never seen, exactly like deployment.

### The leakage demo (in `train.py`)
We train the same forest again with **one extra feature that forgot the `shift(1)`**:
`hvac_kw.rolling(4).mean()`.

| Model | MAE (kW) |
|---|---|
| Random Forest, correct features | **0.0205** |
| Random Forest + one leaky feature | 0.0156 – looks 24% better, but is fake |

The leaky model would fail in production, because at prediction time the current value
doesn't exist yet. Moral: when a result looks surprisingly good, look for leakage first.

### Walk-forward cross-validation (`--cv`)
One test period is one sample. `TimeSeriesSplit` gives several honest folds inside the training period:
```
fold 1: [train]                 [val]
fold 2: [train......]                [val]
fold 3: [train...........]                [val]
fold 4: [train................]                [val]
fold 5: [train.....................]                [val]
```
Every fold trains on the past and validates on the block right after. From a run:
```
CV fold 1: MAE 0.0243    fold 2: 0.0324    fold 3: 0.0595    fold 4: 0.0288    fold 5: 0.0247
```
**Fold 3 is the interesting one**: it trains on January–May and validates on the first
hot summer weeks. Summer AC loads are higher than anything in its training data, and the
error triples. That's a property of Random Forests (next section).

---

## 8. Step 5 – The Random Forest

**A decision tree** asks yes/no questions: "is `hvac_kw_lag_1` > 1.2? is `tod_cos` < −0.5?" and
ends in a leaf that predicts the average target of the training rows that landed there.
One deep tree memorizes noise (**overfitting**).

**A Random Forest** grows many trees (here 200), each on:
- a **bootstrap sample** – rows drawn randomly with replacement (*bagging*),
- a **random subset of features** at each split (`max_features=0.5`).

It predicts the **average** of all trees. The trees make different mistakes, and averaging
cancels much of that out – lower variance, much less overfitting than one tree.

Why it's a good choice here:
- captures non-linear patterns (HVAC is 0 in mild weather, grows outside the comfort band) and interactions (temperature × occupancy) without you specifying them;
- no feature scaling needed; works well with little tuning;
- gives feature importances.

Parameters (`config.RF_PARAMS`): `n_estimators=200` trees, `min_samples_leaf=3` (a leaf
needs ≥3 rows → smoother predictions), `max_features=0.5`, `random_state=42` (reproducible),
`n_jobs=-1` (all CPU cores).

**Its big limitation – it cannot extrapolate.** A tree's prediction is an average of
training targets, so a forest can never predict above the highest load it has seen. That's
what CV fold 3 shows. Ways around it: train on at least a full year of seasons, predict the
*change* (`hvac[t] − hvac[t−1]`) instead of the level, or use a linear/boosted model with
a physical temperature term.

---

## 9. Step 6 – Evaluation

### Metrics
- **MAE** (mean absolute error) = average of |actual − predicted|. In the target's own
  unit (kW), easy to explain, not dominated by a few big misses. **Our headline metric.**
- **RMSE** (root mean squared error) = squares errors before averaging, so big misses count
  more. RMSE ≥ MAE always; a big gap means some large errors.
- **R²** = share of the target's variance explained. 1.0 = perfect, 0 = no better than
  predicting the mean, negative = worse than the mean.

The test-period mean HVAC load is 0.85 kW, so MAE 0.0205 kW is about **2.4%** of a typical value.

### Baselines – always compare against something simple
A number like "MAE 0.02" means nothing alone. `train.py` computes three baselines:
| Baseline | Prediction |
|---|---|
| train mean | always the average load of the training period |
| same time yesterday | `hvac_kw_lag_96` |
| persistence | `hvac_kw_lag_1` – "the next 15 minutes look like the last 15" |

Persistence is very strong for slow-moving series (thanks to thermal inertia). A model is
only worth deploying if it clearly beats it. Ours cuts persistence's error roughly in half.

### Feature importance
`reports/feature_importance.png`. The top features are `hvac_kw_lag_1`, `hvac_kw_lag_2` and the
1-hour rolling mean/max – recent load dominates, as the physics predicts. Temperature and
time features matter for the *changes* (AC turning on when people get home).

Caveat: impurity-based importance (what sklearn's `feature_importances_` gives) is biased
toward continuous, high-cardinality features and splits credit between correlated features
(all the lags are correlated). For a more trustworthy ranking use
`sklearn.inspection.permutation_importance` on the test set (Exercise 3).

---

## 10. Results from this code

From `python -m gridsense.pipeline` (seed 42):

```
Train: 2024-01-02 -> 2024-10-19  (27,757 rows)
Test : 2024-10-19 -> 2024-12-31  (6,940 rows)

model                                  MAE kW  RMSE kW      R2
baseline_train_mean                    0.6276   0.7160 -0.0196
baseline_same_time_yesterday           0.1545   0.2105  0.9119
baseline_persistence_last_value        0.0397   0.0554  0.9939
random_forest_chronological            0.0205   0.0306  0.9981
random_forest_with_LEAKY_feature       0.0156   0.0239  0.9989   <- fake, see section 7
```

---

## 11. Reproducibility

"Reproducible" = anyone running the code gets the same numbers. How this project achieves it:
- **One seed** (`config.SEED = 42`) drives the simulator and the model (`random_state`).
- **One config file** – no magic numbers scattered through the code.
- **One command** rebuilds everything from nothing: `python -m gridsense.pipeline`.
- **Artifacts are saved**: features (Parquet), model (joblib, together with its feature list so you can't feed columns in the wrong order), metrics (JSON).
- **Tests** check the rules: same seed → identical data; only short gaps filled; rolling
  features never see the current value; cyclic time puts 23:45 next to 00:00; no leaky
  columns; train ends before test.
- `.gitignore` excludes generated files – you commit code, not outputs.

**Parquet vs CSV:** Parquet is a *columnar*, compressed, typed file format. It keeps dtypes
(timestamps stay timestamps), is much smaller, and is the standard format in data lakes (S3 + Spark/Athena).

---

## 12. The Streamlit dashboard

```powershell
streamlit run app.py
```
Open http://localhost:8501. The first load trains the forest (10–20 s); after that it's cached.

| Where | What you see | What it teaches |
|---|---|---|
| **Sidebar – Run full pipeline** | regenerates data, features, model and reports (same as `python -m gridsense.pipeline`) | the reproducible pipeline |
| **Sidebar – Experiment** | sliders for trees, min rows per leaf, max features, test-set size → **Train with these settings** | hyperparameters and their effect, safely (experiments are not saved) |
| **Meter data** | any week of raw readings (HVAC, other load, temperature), monthly kWh, gaps and outages | what the data looks like; kW vs kWh; missing data |
| **Features** | the feature table, a *shift(1) vs leaky* side-by-side, the time-of-day circle, any feature vs the target | lags, rolling windows, cyclic encoding |
| **Model results** | scores vs baselines, actual vs predicted for any test week, error histogram, feature importance | evaluation and baselines |
| **Leakage lab** | honest model vs the same model with one leaky feature | why leakage makes scores look too good |
| **Cross-validation** | button to run 5-fold walk-forward CV, fold dates and MAEs | TimeSeriesSplit, the extrapolation limit of forests |

Experiments to try in the sidebar:
- **10 trees vs 300 trees** – how much do more trees help, and what does it cost in time?
- **min rows per leaf = 1 vs 50** – 1 lets trees memorize noise; 50 makes them too coarse. Watch the MAE move.
- **test set = 0.4** – the test period now starts in August. How do the baselines and the forest change?

**How `app.py` works:**
- `train.evaluate_models()` does the split, baselines, forest and leakage demo **without writing
  files**. The command line (`train.run`) and the app both call it – one implementation, two interfaces.
- `@st.cache_data` caches the data frames, keyed on the feature file's modification time
  (`data_version()`), so re-running the pipeline automatically refreshes everything.
- `@st.cache_resource(max_entries=3)` caches trained models. `cache_data` would pickle (copy) a
  ~100 MB forest on every call; `cache_resource` keeps the object in memory as is.
- The settings live in an `st.form`, so moving a slider doesn't retrain until you press the button.
- Charts that need a specific order (sorted importances, months in calendar order, a numeric
  histogram) use **Altair**, because `st.bar_chart` sorts text labels alphabetically.

The saved model file is written with `joblib.dump(..., compress=3)`, which makes the 200-tree
forest roughly 4× smaller on disk.

---

## 13. Exercises

1. **Noise floor.** Change the meter noise in `generate.hvac_load` from 0.02 to 0.01 and 0.04. How does the MAE move? Why can't any model go below a certain error?
2. **Horizon.** Predict 1 hour ahead instead of 15 minutes: every feature must use `shift(4)` or more. How much worse does it get vs persistence?
3. **Permutation importance.** Compute `permutation_importance` on the test set and compare with the impurity ranking.
4. **Gradient boosting.** Try `HistGradientBoostingRegressor`. Better? Faster?
5. **Predict the change.** Make the target `hvac_kw − hvac_kw_lag_1`, add it back after predicting. Does CV fold 3 (summer extrapolation) improve?
6. **Disaggregation.** Harder and more realistic: predict `hvac_kw` using only `total_kw` lags (a home usually has only the main meter). This is called NILM – non-intrusive load monitoring.
7. **Anomaly detection.** Inject a "faulty AC" (load × 1.5 for one week) into the test period and flag intervals where actual − predicted is above 3 × the typical error.
8. **Many homes.** Generate 50 homes with different setpoints and seeds, and store them partitioned by home in Parquet. How would you train one model for all?

---

## 14. Interview questions

**Q: Why a chronological split?** In production you predict the future from the past. A random split trains on future rows, and lag features of neighbouring rows contain test answers, so the score is optimistic and not representative.

**Q: How did you make sure the rolling features don't leak?** They're computed on `shift(1)`, so the window ends at *t−1*. There's a unit test that puts a spike at *t* and checks the rolling mean at *t* doesn't see it. And `total_kw` at *t* is excluded because it contains the target.

**Q: Why sin/cos for time?** Hour as a number puts 23:00 and 00:00 far apart. Mapping to a circle and using both coordinates keeps cyclic neighbours close and every time unique.

**Q: Why Random Forest?** Non-linear, handles interactions, no scaling, robust with little tuning, and a strong tabular baseline. Its weakness is that it can't extrapolate beyond the training range, which my walk-forward CV showed on the first summer fold.

**Q: Is your MAE good?** It's ~2.4% of the mean load and half the error of persistence, which is the baseline that matters for short-horizon forecasting. On synthetic data the floor is set by the injected meter noise (0.02 kW std).

**Q: How did you handle missing data?** Reindex to a full 15-minute grid, interpolate only gaps of ≤1 hour, keep longer outages missing, flag imputed rows and never train or evaluate on imputed targets.

**Q: MAE vs RMSE?** MAE is the average error in kW and robust to a few big misses; RMSE penalizes big misses more. I report both; the gap tells me whether errors are spread evenly or concentrated.

**Q: What would change with real data?** Gaps, meter resets, daylight-saving time duplicates and missing hours, unknown occupancy, much noisier appliance loads – and usually no HVAC sub-meter, so you'd need disaggregation.

---

## 15. Explaining the project in 60 seconds

> "GridSense is a reproducible smart-meter pipeline. I simulate a year of 15-minute data
> for a home – weather, occupancy, a thermostat with thermal inertia, meter noise and
> outages – so the true HVAC load is known. The pipeline puts readings on a complete time
> grid, interpolates only short gaps, and builds lag, rolling-statistic and sin/cos time
> features, all shifted so they only use the past. I split chronologically – train on the
> first 80% of the year, test on the last 20% – and a Random Forest reaches 0.02 kW MAE,
> half the error of a persistence baseline. I also show what leakage does: one unshifted
> rolling feature makes the score look 24% better while being unusable in production."

---

## 16. Honest notes

- The data is **synthetic**. The model is evaluated on held-out *synthetic* data and the
  numbers depend on the simulator's noise level and seed.
- **Your resume says MAE 0.0169 kW; this code produces 0.0205 kW** with seed 42. If you
  present this code, quote the number it actually reproduces (or change the setup and
  re-run – but always report what the code gives).
- The task is a 15-minute-ahead estimate with HVAC sub-metering (past HVAC values are
  known). Without a sub-meter the problem is much harder (Exercise 6).
