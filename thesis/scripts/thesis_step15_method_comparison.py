"""Step 15, version 3: deciders and supporters, compared with other methods.

Run thesis_step15_prepare_data.py first. Data: RESILIENT. Real days are changed on purpose, and each
method must find the changes. The changes are designed, they are not medical events. People used to
learn a model or a threshold are never the people it is tested on.

Version 3 adds the priority rule, One-Class SVM, an autoencoder and a rule for people who only have a
phone. All of this is development. After this step the settings are frozen for the TIHM test.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

import pokeme_detector as detector

warnings.filterwarnings("ignore", category=ConvergenceWarning)
SEED = 42
FOLDS = 5
FLAGS_PER_DAY = {"1 flag per 2 weeks": 1 / 14, "1 flag per month": 1 / 30}
MAIN = "1 flag per 2 weeks"
EVENTS_PER_PERSON = 10
THESIS = Path(__file__).resolve().parent.parent
OUT = THESIS / "results" / "thesis_step15_method_comparison_v3"
OUT.mkdir(parents=True, exist_ok=True)
METHODS = ["same limits for all", "personal, all equal", "priority rule", "personal EWMA",
           "Isolation Forest", "One-Class SVM", "autoencoder", "phone only"]
lines = []


def heart(add):
    return {s: (add, 1) for s in ("resting_hr", "day_hr", "sleep_hr")}


def movement(steps, hours):
    return {"steps": (0, steps), "active_hours": (0, hours)}


# Name: (days, {signal: (add, multiply)})
CHANGES = {
    "heart rate +5": (3, heart(5)),
    "heart rate +10": (3, heart(10)),
    "breathing +3": (3, {"breathing": (3, 1)}),
    "HRV -30%": (3, {"hrv": (0, 0.7)}),
    "activity -50%": (5, movement(0.5, 0.7)),
    "several small changes": (5, {**heart(4), "breathing": (1.5, 1), "hrv": (0, 0.85), **movement(0.7, 0.85)}),
    "heart rate +5, moving less": (3, {**heart(5), **movement(0.5, 0.7)}),
    "BUSY DAYS (should be ignored)": (3, {"day_hr": (5, 1), "resting_hr": (2, 1), **movement(1.8, 1.3)}),
}


def say(text=""):
    print(text, flush=True)
    lines.append(str(text))


daily = pd.read_csv(THESIS / "data" / "processed" / "resilient_daily.csv", dtype={"person": str}, parse_dates=["day"])
SIGNALS = [c for c in daily.columns if c not in ("person", "day")]
raw = {p: d.set_index("day")[SIGNALS] for p, d in daily.groupby("person") if len(d) >= 35}
people = list(raw)
x, normal, spread = {}, {}, {}
for p in people:
    x[p] = detector.transform(raw[p])
    normal[p], spread[p] = detector.baselines(x[p])
say(f"People with at least 35 days: {len(people)}. Signals: {', '.join(SIGNALS)}")


class Fold:
    """Everything that is learned, from the training people only."""

    def __init__(self, train):
        days = pd.concat([x[p] for p in train])
        self.centre = days.median()
        width = (days - self.centre).abs().median() * 1.4826
        self.width = width.where(width > 0, 1.0)
        usual = pd.concat([spread[p] for p in train]).median()
        self.smallest = (usual * 0.5).where(usual > 0, 0.1)
        self.jumpiness, self.fixed_jumpiness = 1.0, 1.0
        self.jumpiness = detector.learn_jumpiness(pd.concat([self.z(x[p], p) for p in train]))
        self.fixed_jumpiness = detector.learn_jumpiness(pd.concat([self.fixed(x[p]) for p in train]))
        z = pd.concat([self.z(x[p], p) for p in train])
        self.family_jumpiness = detector.learn_jumpiness(detector.family_means(z))
        z = z[z.notna().sum(axis=1) >= detector.MIN_SIGNALS].fillna(0).to_numpy()  # 0 means "normal".
        self.forest = IsolationForest(n_estimators=200, random_state=SEED).fit(z)
        # A small gamma, because with the standard value all very unusual days get the same score.
        self.svm = OneClassSVM(nu=0.05, gamma=0.01).fit(z)
        # An autoencoder squeezes 8 signals through 3 numbers and back. Unusual days come back wrong.
        self.network = MLPRegressor(hidden_layer_sizes=(6, 3, 6), activation="tanh", alpha=1e-3, max_iter=400, early_stopping=True,
                                    random_state=SEED).fit(z / 3, z / 3)

    def z(self, values, p, rows=slice(None)):
        return detector.distance(values, normal[p].iloc[rows], spread[p].iloc[rows], self.smallest, self.jumpiness)

    def fixed(self, values):
        z = (values - self.centre) / self.width / self.fixed_jumpiness
        return z.clip(-detector.Z_LIMIT, detector.Z_LIMIT)

    def scores(self, values, p, rows=slice(None), earlier=None):
        """Scores of all methods. `earlier` holds the moving averages of the days before."""
        z = self.z(values, p, rows)
        move = (detector.family_means(z) / self.family_jumpiness)["movement"].to_numpy()
        smooth, levels = detector.ewma(z, earlier["levels"] if earlier else None)
        low, low_levels = detector.ewma(-move.reshape(-1, 1), earlier["low_level"] if earlier else None)
        low = low[:, 0]
        history = np.concatenate([earlier["low"], low]) if earlier else low
        phone = pd.Series(history).rolling(detector.PHONE_DAYS, min_periods=detector.PHONE_DAYS).min().to_numpy()
        result = {
            # Same days for every method: without a personal baseline, the same limits get no score either.
            "same limits for all": detector.combine(self.fixed(values).where(z.notna())),
            "personal, all equal": detector.combine(z),
            "priority rule": detector.priority_score(z, self.family_jumpiness),
            "personal EWMA": detector.combine(smooth),
            "phone only": phone[len(phone) - len(z):],
        }
        ready = z.notna().sum(axis=1).to_numpy() >= detector.MIN_SIGNALS
        filled = z[ready].fillna(0).to_numpy()
        for name in ("Isolation Forest", "One-Class SVM", "autoencoder"):
            result[name] = np.full(len(z), np.nan)
        if ready.any():
            result["Isolation Forest"][ready] = -self.forest.score_samples(filled)
            result["One-Class SVM"][ready] = -self.svm.decision_function(filled)
            wrong = (self.network.predict(filled / 3) * 3 - filled) ** 2
            result["autoencoder"][ready] = np.sqrt(np.nanmean(np.where(z[ready].notna(), wrong, np.nan), axis=1))
        table = pd.DataFrame(result, index=values.index)[METHODS]
        return table.where(table.notna().all(axis=1)), {"levels": levels, "low_level": low_levels, "low": low}


def before_day(state, i):
    first = max(0, i - detector.PHONE_DAYS + 1)
    return {"levels": state["levels"][i - 1], "low_level": state["low_level"][i - 1], "low": state["low"][first:i]}


def change(p, rows, effect):
    values = raw[p].iloc[rows].copy()
    for signal, (add, multiply) in effect.items():
        values[signal] = values[signal] * multiply + add
    return detector.transform(values)


random = np.random.default_rng(SEED)
order = random.permutation(people)
flags, found = [], []
for number in range(FOLDS):
    test = list(order[number::FOLDS])
    train = [p for p in people if p not in test]
    fold = Fold(train)
    training = pd.concat([fold.scores(x[p], p)[0] for p in train]).dropna()
    limits = {name: training.quantile(1 - rate) for name, rate in FLAGS_PER_DAY.items()}
    for p in test:
        before, state = fold.scores(x[p], p)
        usable = before.notna().all(axis=1).to_numpy()
        for name, limit in limits.items():
            flags.append({"flags": name, "person": p, "days": int(usable.sum()), **(before[usable] > limit).mean().to_dict()})
        for title, (length, effect) in CHANGES.items():
            starts = [i for i in range(1, len(before) - length + 1) if usable[i:i + length].all()]
            # A change can only be tested where the changed signals were measured.
            measured = raw[p][list(effect)].notna().to_numpy()
            starts = [i for i in starts if measured[i:i + length].any(axis=0).all()]
            chosen = []
            for i in random.permutation(starts):
                if len(chosen) < EVENTS_PER_PERSON and all(abs(i - j) >= length for j in chosen):
                    chosen.append(int(i))
            for i in chosen:
                rows = slice(i, i + length)
                after, _ = fold.scores(change(p, rows, effect), p, rows, before_day(state, i))
                for name, limit in limits.items():
                    hit, chance = after > limit, before.iloc[rows] > limit
                    for method in METHODS:
                        day = hit[method].to_numpy()
                        found.append({"flags": name, "change": title, "method": method, "person": p, "found": day.any(),
                                      "chance": chance[method].any(), "delay": int(day.argmax()) if day.any() else np.nan})
    say(f"Fold {number + 1} of {FOLDS} done")
flags, found = pd.DataFrame(flags), pd.DataFrame(found)


def interval(per_person):
    """Mean over people with a 95 % interval. People are drawn again, because their days belong together."""
    values = np.asarray(per_person, dtype=float)
    draws = np.random.default_rng(SEED).integers(0, len(values), (2000, len(values)))
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return values.mean(), low, high


part = flags[flags["days"] > 0]
say(f"\nUNCHANGED DAYS: flags per person per week ({part['person'].nunique()} people, "
    f"{part.drop_duplicates('person')['days'].sum()} days)")
say((part.groupby("flags", sort=False)[METHODS].mean() * 7).T.round(2).to_string())

rows = []
for (name, title, method), part in found.groupby(["flags", "change", "method"], sort=False):
    person = part.groupby("person")[["found", "chance"]].mean()
    mean, low, high = interval(person["found"])
    extra, extra_low, extra_high = interval(person["found"] - person["chance"])
    rows.append({"flags": name, "change": title, "method": method, "people": len(person), "events": len(part),
                 "found": mean, "low": low, "high": high, "found_without_change": person["chance"].mean(),
                 "extra": extra, "extra_low": extra_low, "extra_high": extra_high,
                 "median_delay_days": part["delay"].median()})
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "method_comparison_summary.csv", index=False)
for name in FLAGS_PER_DAY:
    part = summary[summary["flags"] == name]
    say(f"\nCHANGES FOUND at {name}. In brackets: flagged anyway, without a change")
    for title in CHANGES:
        one = part[part["change"] == title].set_index("method").loc[METHODS]
        say(f"  {title}  ({one['people'].iloc[0]} people, {one['events'].iloc[0]} events)")
        say("    " + "   ".join(f"{m} {r['found']:.0%} ({r['found_without_change']:.0%})" for m, r in one.iterrows()))

say(f"\nPRIORITY RULE minus another method, 95 % interval ({MAIN})")
rows = []
main = found[found["flags"] == MAIN]
for title in CHANGES:
    table = main[main["change"] == title].groupby(["person", "method"])["found"].mean().unstack()
    text = []
    for other in ("same limits for all", "personal, all equal", "Isolation Forest", "autoencoder"):
        mean, low, high = interval(table["priority rule"] - table[other])
        rows.append({"change": title, "compared_with": other, "difference": mean, "low": low, "high": high})
        text.append(f"{other} {mean:+.0%} ({low:+.0%} to {high:+.0%})")
    say(f"  {title:<30} " + "   ".join(text))
pd.DataFrame(rows).to_csv(OUT / "difference_summary.csv", index=False)

ages = pd.read_csv(THESIS / "data" / "RESILIENT" / "Demographics.csv", usecols=["user_id", "Age group"], dtype=str,
                   keep_default_na=False)
ages = ages.drop_duplicates("user_id").set_index("user_id")["Age group"].replace("", "unknown")
say(f"\nBY AGE GROUP: 'several small changes' found ({MAIN})")
part = main[main["change"] == "several small changes"].assign(age=lambda d: d["person"].map(ages).fillna("unknown"))
table = part.groupby(["age", "person", "method"])["found"].mean().unstack().groupby("age")
result = (table.mean()[METHODS[:7]] * 100).round().astype(int).T
result.columns = [f"{c} n={n}" for c, n in table.size().items()]
say(result.to_string())
result.to_csv(OUT / "age_group_summary.csv")

(OUT / "settings.json").write_text(json.dumps({
    "version": 3, "seed": SEED, "folds": FOLDS, "events_per_person": EVENTS_PER_PERSON, "changes": CHANGES,
    "flags_per_day": FLAGS_PER_DAY, "signals": SIGNALS, "weights": detector.parameters.WEIGHT,
    **{k.lower(): getattr(detector, k) for k in (
        "BASELINE_DAYS", "GAP_DAYS", "MIN_BASELINE", "MIN_SIGNALS", "MIN_DECIDERS", "Z_LIMIT", "POWER", "BETA",
        "CONTEXT_SCALE", "TODAY_WEIGHT", "PHONE_DAYS")}}, indent=2) + "\n")
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    say("matplotlib is not installed, so there is no figure.")
else:
    shown = METHODS[:7]
    part = summary[summary["flags"] == MAIN].pivot(index="change", columns="method", values="extra").loc[list(CHANGES), shown]
    figure, axis = plt.subplots(figsize=(10, 5.4))
    image = axis.imshow(part * 100, cmap="BrBG", vmin=-70, vmax=70, aspect="auto")
    for i in range(len(part)):
        for j in range(len(shown)):
            value = part.iloc[i, j] * 100
            axis.text(j, i, f"{value:+.0f}", ha="center", va="center", color="white" if abs(value) > 45 else "black")
    axis.set_xticks(range(len(shown)), [s.replace(" ", "\n", 1) for s in shown])
    axis.set_yticks(range(len(part)), list(CHANGES))
    axis.set_title("Changes found beyond chance, in percentage points")
    figure.colorbar(image, label="0 = no better than chance")
    figure.savefig(OUT / "step15_injection_detection.png", dpi=150, bbox_inches="tight")
print(f"\nSaved in {OUT.relative_to(THESIS)}")
