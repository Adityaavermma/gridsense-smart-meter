"""Generate one year of synthetic 15-minute smart-meter data for a single home.

Why synthetic? Real household data is private and messy to obtain. A simulator
lets us KNOW the true HVAC load, so we can measure exactly how well a model
recovers it. Every number below is a simple, explainable physical assumption.

Columns produced
    timestamp        start of the 15-minute interval
    outdoor_temp_c   outdoor temperature (deg C)
    occupied         1 if someone is home
    hvac_kw          average HVAC power in the interval (the TARGET we forecast)
    other_kw         fridge, lights, cooking, laundry ...
    total_kw         what the main meter reads = hvac_kw + other_kw
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def outdoor_temperature(ts: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    doy = ts.dayofyear.to_numpy()
    hour = (ts.hour + ts.minute / 60).to_numpy()
    seasonal = 20 + 10 * np.sin(2 * np.pi * (doy - 110) / 365)      # cold Jan (~10), hot Jul (~30)
    daily = 6 * np.sin(2 * np.pi * (hour - 9) / 24)                  # coldest ~03:00, warmest ~15:00

    # "Weather": slow random swings that last days (an AR(1) process).
    # each step = 0.998 * previous step + a little noise
    phi, sigma = 0.998, 0.16
    weather = np.zeros(len(ts))
    noise = rng.normal(0, sigma, len(ts))
    for t in range(1, len(ts)):
        weather[t] = phi * weather[t - 1] + noise[t]
    return seasonal + daily + weather


def occupancy(ts: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Weekdays: out from ~08:30 to ~17:45 (a bit different every day). Weekends: mostly home."""
    occupied = np.ones(len(ts), dtype=int)
    hour = (ts.hour + ts.minute / 60).to_numpy()
    days = ts.normalize()
    for day in days.unique():
        mask = (days == day)
        if day.dayofweek < 5:
            leave = 8.5 + rng.normal(0, 0.4)
            back = 17.75 + rng.normal(0, 0.6)
            occupied[mask & (hour >= leave) & (hour < back)] = 0
        elif rng.random() < 0.5:                                     # weekend outing
            leave = rng.uniform(10, 15)
            occupied[mask & (hour >= leave) & (hour < leave + 3)] = 0
    return occupied


def hvac_load(temp: np.ndarray, occupied: np.ndarray, ts: pd.DatetimeIndex,
              rng: np.random.Generator) -> np.ndarray:
    """A thermostat with setpoints + a building that reacts slowly (thermal inertia)."""
    cool_sp = np.where(occupied == 1, 24.0, 27.0)   # cool above this
    heat_sp = np.where(occupied == 1, 20.5, 17.0)   # heat below this
    hour = (ts.hour + ts.minute / 60).to_numpy()
    sun = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)          # solar gain during the day

    demand = (0.17 * np.clip(temp - cool_sp, 0, None)               # kW per degree too hot
              + 0.14 * np.clip(heat_sp - temp, 0, None)             # kW per degree too cold
              + 0.25 * sun * (temp > cool_sp - 2))                  # sun heats the house
    demand = np.clip(demand, 0, 3.5)                                 # equipment capacity 3.5 kW

    # Thermal inertia: the house does not jump to the new demand, it moves 35% of the way per step
    hvac = np.zeros(len(temp))
    for t in range(1, len(temp)):
        hvac[t] = hvac[t - 1] + 0.35 * (demand[t] - hvac[t - 1])

    # Meter noise while the unit is running
    running = hvac > 0.02
    hvac[running] += rng.normal(0, 0.02, running.sum())
    return np.clip(hvac, 0, None)


def other_load(ts: pd.DatetimeIndex, occupied: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    hour = (ts.hour + ts.minute / 60).to_numpy()
    n = len(ts)
    base = 0.18 + 0.06 * (np.arange(n) % 4 < 2)                       # fridge compressor cycling
    lights = 0.25 * occupied * ((hour >= 18) | (hour < 0.5))
    cooking = occupied * ((hour >= 19) & (hour < 20)) * rng.choice([0, 1.6], n, p=[0.6, 0.4])
    spikes = rng.exponential(0.6, n) * (rng.random(n) < 0.03) * occupied   # kettle, microwave...
    return base + lights + cooking + spikes


def make_missing(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Real meters drop readings: a few random ones, plus a couple of longer outages."""
    drop = set(rng.choice(len(df), size=int(len(df) * 0.003), replace=False))   # isolated drops
    for start in rng.choice(len(df) - 50, size=2, replace=False):              # 6-hour outages
        drop.update(range(start, start + 24))
    return df.drop(index=sorted(drop)).reset_index(drop=True)


def generate(seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(config.START, config.END, freq=config.FREQ)
    temp = outdoor_temperature(ts, rng)
    occ = occupancy(ts, rng)
    hvac = hvac_load(temp, occ, ts, rng)
    other = other_load(ts, occ, rng)
    df = pd.DataFrame({
        "timestamp": ts,
        "outdoor_temp_c": temp.round(2),
        "occupied": occ,
        "hvac_kw": hvac.round(4),
        "other_kw": other.round(4),
        "total_kw": (hvac + other).round(4),
    })
    return make_missing(df, rng)


def main() -> pd.DataFrame:
    config.ensure_dirs()
    df = generate()
    df.to_csv(config.RAW_FILE, index=False)
    print(f"Generated {len(df):,} readings -> {config.RAW_FILE}")
    return df


if __name__ == "__main__":
    main()
