"""PokeMe detector, version 3: deciders and supporters.

Input: one row per person and day. A missing value stays missing.
Output: a score per day. A higher score means that the day is further from the person's normal.
The score is not a diagnosis and does not detect emergencies. METHOD.md explains the formulas.

  z   distance of one signal from the person's own normal
  D   decider score: weighted power mean over the priority 1 families
  C   context between -1 and 1 from the priority 2 signals
  S = D * (1 + BETA * C)     the final score
"""
import numpy as np
import pandas as pd

import parameters

LOG_SIGNALS = ["steps", "hrv"]  # For these, percentages matter more than differences.
BASELINE_DAYS = 21
GAP_DAYS = 7
MIN_BASELINE = 10  # Usable days needed among the 21.
MIN_SIGNALS = 3
MIN_DECIDERS = 2  # Priority 1 measurements needed, so one broken sensor cannot decide alone.
Z_LIMIT = 8.0
POWER = 4  # 1 is the plain mean, infinity is the maximum.
BETA = 0.25  # Supporters can change the score by at most 25 %.
CONTEXT_SCALE = 3.0
TODAY_WEIGHT = 0.3  # Moving average: today counts 30 %, all earlier days together 70 %.
PHONE_DAYS = 3  # A phone alone must see little movement for this many days.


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


def family_means(z):
    """One value per family. Three heart rates are three views of one heart, so they count once."""
    groups = {**parameters.families("priority 1", z.columns), **parameters.families("priority 2", z.columns)}
    return pd.DataFrame({f: z[s].mean(axis=1) for f, s in groups.items()}, index=z.index)


def decider_score(family_z):
    """Weighted power mean. Missing families are left out of the sum AND of the weights."""
    names = [f for f in parameters.WEIGHT if f in family_z]
    size = family_z[names].abs().to_numpy()
    weight = np.where(np.isnan(size), 0.0, [parameters.WEIGHT[f] for f in names])
    total = weight.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (weight * np.nan_to_num(size) ** POWER).sum(axis=1) / total
    return np.where(total > 0, mean ** (1 / POWER), np.nan)


def context(family_z):
    """From -1 to 1. Less movement or unusual sleep raises it, more movement than usual lowers it."""
    parts = []
    if "movement" in family_z:
        parts.append(-family_z["movement"] / CONTEXT_SCALE)
    if "sleep" in family_z:
        parts.append((family_z["sleep"].abs() - 0.67) / CONTEXT_SCALE)  # 0.67 is the size on an average day.
    if not parts:
        return np.zeros(len(family_z))
    return pd.concat(parts, axis=1).mean(axis=1).fillna(0).clip(-1, 1).to_numpy()


def priority_score(z, family_jumpiness=1.0):
    """The final score S. Missing when fewer than MIN_DECIDERS priority 1 measurements are known."""
    deciders = [s for signals in parameters.families("priority 1", z.columns).values() for s in signals]
    family_z = family_means(z) / family_jumpiness
    score = decider_score(family_z) * (1 + BETA * context(family_z))
    return np.where(z[deciders].notna().sum(axis=1) >= MIN_DECIDERS, score, np.nan)


def combine(z, need=MIN_SIGNALS):
    """Version 2 rule, all signals equal: the mean of the two largest distances."""
    size = np.abs(np.asarray(z, dtype=float))
    known = (~np.isnan(size)).sum(axis=1)
    ordered = np.sort(np.where(np.isnan(size), -1.0, size), axis=1)[:, ::-1]
    return np.where(known >= need, ordered[:, :2].mean(axis=1), np.nan)


def ewma(z, last=None):
    """Moving average that slowly forgets old days, on the same scale as z. Missing days change nothing."""
    z = np.asarray(z, dtype=float)
    level = np.zeros(z.shape[1]) if last is None else last.copy()
    levels = np.empty_like(z)
    for day, row in enumerate(z):
        known = ~np.isnan(row)
        level[known] = TODAY_WEIGHT * row[known] + (1 - TODAY_WEIGHT) * level[known]
        levels[day] = level
    usual = np.sqrt(TODAY_WEIGHT / (2 - TODAY_WEIGHT))
    return np.where(np.isnan(z), np.nan, levels / usual), levels


def phone_only_score(movement):
    """For people without a wearable: little movement must last PHONE_DAYS days. Leads to a gentle question."""
    low, _ = ewma(-np.asarray(movement, dtype=float).reshape(-1, 1))
    return pd.Series(low[:, 0]).rolling(PHONE_DAYS, min_periods=PHONE_DAYS).min().to_numpy()


def check():
    """Tests the promises of METHOD.md on many random days."""
    random = np.random.default_rng(1)
    vital = ["resting_hr", "day_hr", "sleep_hr", "breathing", "hrv", "temperature"]
    support = ["steps", "active_hours", "sleep_hours"]
    z = pd.DataFrame(random.normal(0, 2, (5000, 9)), columns=vital + support).clip(-Z_LIMIT, Z_LIMIT)
    z = z.mask(random.random(z.shape) < 0.2)
    z.loc[z[vital].notna().sum(axis=1) < MIN_DECIDERS, vital] = 1.0
    score, family_z = priority_score(z), family_means(z)
    d = decider_score(family_z)
    only_support = z.copy()
    only_support[vital] = 0.0
    assert np.allclose(priority_score(only_support), 0), "1. Supporters alone must give a score of 0."
    assert (score <= (1 + BETA) * d + 1e-9).all() and (score >= (1 - BETA) * d - 1e-9).all(), "2. Bounded influence."
    no_support = z.copy()
    no_support[support] = np.nan
    assert np.allclose(priority_score(no_support), d), "3. Without supporters the deciders decide alone."
    stronger = z.copy()
    stronger[vital] *= 1.1
    assert (priority_score(stronger) >= score - 1e-9).all(), "4. A larger change never lowers the score."
    sizes = family_z[[f for f in parameters.WEIGHT if f in family_z]].abs()
    assert (d <= sizes.max(axis=1) + 1e-9).all() and (d >= sizes.min(axis=1) - 1e-9).all(), "5. D lies between."
    few = z.head(1).copy()
    few[vital] = np.nan
    few["day_hr"] = 8.0
    assert np.isnan(priority_score(few)[0]), "6. One measurement alone cannot decide."
    x = pd.DataFrame(random.normal(60, 2, (60, 9)), columns=vital + support,
                     index=pd.date_range("2024-01-01", periods=60))
    changed = x.copy()
    changed.iloc[-GAP_DAYS:] += 100
    assert np.allclose(baselines(changed)[0].iloc[-1], baselines(x)[0].iloc[-1]), "7. The last week is not normal yet."
    assert np.isnan(phone_only_score([-3, -3])[1]) and phone_only_score([-3, -3, -3])[2] > 0, "8. Phone needs days."
    print("All 8 promises of the detector hold.")


if __name__ == "__main__":
    check()
