"""PokeMe detector: finds days that are unusual for one person.

Input: one row per person and day, with the signals below. A missing value stays missing.
Output: a score per day. A higher score means that the day is further from the person's normal.
The score is not a diagnosis and does not detect emergencies.

How it works
1. Normal: the median and the usual spread of 21 days. These days end one week before today,
   so that a slow change cannot quietly become part of "normal".
2. Distance: how many usual spreads is today away from normal? This is z.
3. Same scale: some signals jump around much more than others, for example steps. Each signal is
   divided by its own usual jumpiness, so that a restless signal does not drown a calm one.
4. Together: the score is the mean of the two largest distances. At least three signals are
   needed, so one broken sensor cannot decide alone.
5. EWMA adds up small distances over several days, for changes that no single day shows.
"""
import numpy as np
import pandas as pd

# What a phone can measure, and what a watch or another worn sensor can measure.
MOBILE = ["steps", "active_hours"]
WEARABLE = ["resting_hr", "day_hr", "sleep_hr", "breathing", "hrv", "sleep_hours"]
SIGNALS = MOBILE + WEARABLE
LOG_SIGNALS = ["steps", "hrv"]  # For these, percentages matter more than differences.

BASELINE_DAYS = 21
GAP_DAYS = 7
MIN_BASELINE = 10  # Usable days needed among the 21.
MIN_SIGNALS = 3
Z_LIMIT = 8.0
TODAY_WEIGHT = 0.3  # EWMA: today counts 30 %, all earlier days together 70 %.


def transform(values):
    """Raw signals to the scale on which they are compared."""
    result = values.astype(float).copy()
    for name in LOG_SIGNALS:
        if name in result:
            result[name] = np.log1p(result[name])
    return result


def _spread(window):
    known = window[~np.isnan(window)]
    return np.median(np.abs(known - np.median(known))) * 1.4826


def baselines(x):
    """Personal normal and spread for every day of ONE person. The index must hold every calendar day."""
    past = x.shift(GAP_DAYS)
    normal = past.rolling(BASELINE_DAYS, min_periods=MIN_BASELINE).median()
    spread = past.rolling(BASELINE_DAYS, min_periods=MIN_BASELINE).apply(_spread, raw=True)
    return normal, spread


def distance(x, normal, spread, smallest, jumpiness=1.0):
    """z per signal. `smallest` stops a very regular person from getting huge values."""
    return ((x - normal) / spread.clip(lower=smallest, axis=1) / jumpiness).clip(-Z_LIMIT, Z_LIMIT)


def learn_jumpiness(z):
    """After division by this number, 1 day in 10 lies beyond 1.28, as in a bell curve."""
    return (z.abs().quantile(0.9) / 1.2816).fillna(1.0).clip(lower=0.1)


def combine(z, need=MIN_SIGNALS):
    """Mean of the two largest distances. Missing (NaN) when too few signals are known."""
    size = np.abs(np.asarray(z, dtype=float))
    known = (~np.isnan(size)).sum(axis=1)
    ordered = np.sort(np.where(np.isnan(size), -1.0, size), axis=1)[:, ::-1]
    top = ordered[:, 0] if size.shape[1] == 1 else ordered[:, :2].mean(axis=1)
    return np.where(known >= max(need, min(2, size.shape[1])), top, np.nan)


def ewma(z, last=None):
    """Moving average of the distances. Today counts most, and older days are slowly forgotten.

    Rises and falls cancel out, a change in one direction remains. A missing day changes nothing.
    The result is on the same scale as z. Returns the scores and the state after each day.
    """
    z = np.asarray(z, dtype=float)
    level = np.zeros(z.shape[1]) if last is None else last.copy()
    levels = np.empty_like(z)
    for day, row in enumerate(z):
        known = ~np.isnan(row)
        level[known] = TODAY_WEIGHT * row[known] + (1 - TODAY_WEIGHT) * level[known]
        levels[day] = level
    usual = np.sqrt(TODAY_WEIGHT / (2 - TODAY_WEIGHT))
    return np.where(np.isnan(z), np.nan, levels / usual), levels


if __name__ == "__main__":
    # A short self-check with an invented person.
    random = np.random.default_rng(1)
    days = pd.date_range("2024-01-01", periods=60)
    person = pd.DataFrame({name: random.normal(60, 2, 60) for name in SIGNALS}, index=days)
    x = transform(person)
    normal, spread = baselines(x)
    changed = x.copy()
    changed.iloc[-GAP_DAYS:] += 100
    assert np.allclose(baselines(changed)[0].iloc[-1], normal.iloc[-1]), "Recent days must not change normal."
    z = distance(x, normal, spread, 0.01)
    assert z.iloc[:GAP_DAYS + MIN_BASELINE - 1].isna().all().all(), "No score without enough history."
    x.iloc[-1, 2:4] += 20
    after = distance(x, normal, spread, 0.01)
    assert combine(after)[-1] > combine(z)[-1], "A change must raise the score."
    after.iloc[-1, 2:] = np.nan
    assert np.isnan(combine(after)[-1]), "Two signals are not enough."
    small_change = ewma(np.full((10, 1), 1.0))[0][:, 0]
    assert (np.diff(small_change) > 0).all() and small_change[-1] > 1.5, "EWMA must add up a small change."
    print("Detector self-check passed.")
