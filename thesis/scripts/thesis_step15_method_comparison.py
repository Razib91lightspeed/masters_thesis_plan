"""Step 15, version 2: does a personal baseline find changes better than the same limits for everyone?

Data: RESILIENT. Every method gets the same number of flags on unchanged days, then we change
real days on purpose and count how many changes each method finds. The changes are designed,
they are not medical events. People used to set a threshold are never the people it is tested on.

Changes since version 1, made after looking at its results. So this is a development result:
- Sleep mat: version 1 asked for 180 readings per night, but the mat stores far fewer.
- CUSUM is replaced by EWMA. CUSUM never forgets, so slow drifts kept many normal days at its upper limit.
- All signals are now put on the same scale, for every method.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import pokeme_detector as detector

SEED = 42
FOLDS = 5
MIN_NIGHT_READINGS = 30
FLAGS_PER_DAY = {"1 flag per 2 weeks": 1 / 14, "1 flag per month": 1 / 30}
EVENTS_PER_PERSON = 10
THESIS = Path(__file__).resolve().parent.parent
SOURCE = THESIS / "data" / "RESILIENT"
OUT = THESIS / "results" / "thesis_step15_method_comparison_v2"
OUT.mkdir(parents=True, exist_ok=True)
lines = []
night_sizes = []

HEART = ["resting_hr", "day_hr", "sleep_hr"]
# Name: (days, {signal: (add, multiply)})
CHANGES = {
    "heart rate +5": (3, {s: (5, 1) for s in HEART}),
    "heart rate +10": (3, {s: (10, 1) for s in HEART}),
    "breathing +3": (3, {"breathing": (3, 1)}),
    "HRV -30%": (3, {"hrv": (0, 0.7)}),
    "activity -50%": (5, {"steps": (0, 0.5), "active_hours": (0, 0.7)}),
    "several small changes": (5, {**{s: (4, 1) for s in HEART}, "breathing": (1.5, 1), "hrv": (0, 0.85),
                                  "steps": (0, 0.7), "active_hours": (0, 0.85)}),
}


def say(text=""):
    print(text, flush=True)
    lines.append(str(text))


# ---- 1. One row per person and day -----------------------------------------

def read(path, when, columns):
    d = pd.read_csv(path, usecols=[when, *columns])
    d[when] = pd.to_datetime(d[when], errors="coerce", utc=True, format="mixed")
    return d.dropna(subset=[when])


def daily(folder):
    parts = []
    hr = read(folder / "ScanWatch_HR.csv", "HR Timestamp", ["Heart Rate"])
    hr = hr[hr["Heart Rate"].between(25, 220)]
    group = hr.groupby(hr["HR Timestamp"].dt.floor("D"))
    worn = group["HR Timestamp"].agg(lambda t: t.dt.hour.nunique()) >= 12
    parts.append(pd.DataFrame({"resting_hr": group["Heart Rate"].quantile(0.1),
                               "day_hr": group["Heart Rate"].median()})[worn])

    steps = read(folder / "ScanWatch_Steps.csv", "Steps Timestamp", ["Steps"])
    steps = steps[steps["Steps"] >= 0]
    group = steps.groupby(steps["Steps Timestamp"].dt.floor("D"))["Steps"]
    table = pd.DataFrame({"steps": group.sum(), "active_hours": group.agg(lambda v: (v > 0).sum())})[group.size() >= 18]
    # A watch on the table also reports zero steps, so the heart rate must show that it was worn.
    parts.append(table[table.index.isin(worn.index[worn])])

    # A night belongs to the day on which the person wakes up.
    half_day = pd.Timedelta(hours=12)
    mat = read(folder / "Sleep_physio.csv", "Timestamp", ["Heart Rate", "Respiration Rate", "SDNN_1"])
    mat = mat[mat["Heart Rate"] > 0]
    if len(mat):
        numbers = mat[["Heart Rate", "Respiration Rate", "SDNN_1"]].apply(pd.to_numeric, errors="coerce")
        numbers = numbers.where(numbers > 0)
        group = numbers.groupby((mat["Timestamp"] + half_day).dt.floor("D"))
        night_sizes.extend(group.size())
        night = group.median()[group.size() >= MIN_NIGHT_READINGS]
        parts.append(night.set_axis(["sleep_hr", "breathing", "hrv"], axis=1))

    state = pd.read_csv(folder / "Sleep_state.csv")
    begin = pd.to_datetime(state["Start time"], errors="coerce", utc=True, format="mixed")
    end = pd.to_datetime(state["End time"], errors="coerce", utc=True, format="mixed")
    asleep = ~state["Sleep state"].astype(str).str.contains("wake", case=False)
    hours = ((end - begin).dt.total_seconds() / 3600).where(asleep)
    hours = hours[hours.between(0, 24)].groupby((begin + half_day).dt.floor("D")).sum()
    parts.append(hours[hours.between(2, 16)].rename("sleep_hours").to_frame())

    table = pd.concat(parts, axis=1).sort_index()
    if table.empty:
        return table
    every_day = pd.date_range(table.index.min(), table.index.max(), freq="D")
    return table.reindex(every_day).reindex(columns=detector.SIGNALS)


say("Reading RESILIENT ...")
raw = {}
for folder in sorted((SOURCE / "Sleepmat_Watch_Data").iterdir()):
    if folder.is_dir():
        table = daily(folder)
        if len(table) >= 35:
            raw[folder.name] = table
people = list(raw)
x, normal, spread = {}, {}, {}
for p in people:
    x[p] = detector.transform(raw[p])
    normal[p], spread[p] = detector.baselines(x[p])
say(f"People with at least 35 days: {len(people)}")
say(f"Sleep mat readings per night: lowest quarter {np.quantile(night_sizes, 0.25):.0f}, middle {np.median(night_sizes):.0f}, "
    f"nights with at least {MIN_NIGHT_READINGS}: {np.mean(np.array(night_sizes) >= MIN_NIGHT_READINGS):.0%}")
say("Days with a value and a personal baseline, per signal:")
for s in detector.SIGNALS:
    known = [(x[p][s].notna() & normal[p][s].notna()).sum() for p in people]
    say(f"  {'mobile  ' if s in detector.MOBILE else 'wearable'} {s:<13} days {sum(known):>5}   people {sum(k > 0 for k in known):>3}")

# ---- 2. The methods --------------------------------------------------------

GROUPS = {"personal": detector.SIGNALS, "personal, wearable only": detector.WEARABLE, "personal, mobile only": detector.MOBILE}
METHODS = ["same limits for all", "personal", "personal EWMA", "Isolation Forest",
           "personal, wearable only", "personal, mobile only"]


class Fold:
    """Everything that is learned, from the training people only."""

    def __init__(self, train):
        days = pd.concat([x[p] for p in train])
        self.centre = days.median()
        self.width = (days - self.centre).abs().median() * 1.4826
        self.width = self.width.where(self.width > 0, 1.0)
        usual = pd.concat([spread[p] for p in train]).median()
        self.smallest = (usual * 0.5).where(usual > 0, 0.1)
        self.jumpiness, self.fixed_jumpiness = 1.0, 1.0
        z = pd.concat([self.z(x[p], p) for p in train])
        self.jumpiness = detector.learn_jumpiness(z)
        self.fixed_jumpiness = detector.learn_jumpiness(pd.concat([self.fixed(x[p]) for p in train]))
        z = pd.concat([self.z(x[p], p) for p in train])
        z = z[z.notna().sum(axis=1) >= detector.MIN_SIGNALS]
        self.forest = IsolationForest(n_estimators=200, random_state=SEED).fit(z.fillna(0).to_numpy())

    def z(self, values, p, rows=slice(None)):
        return detector.distance(values, normal[p].iloc[rows], spread[p].iloc[rows], self.smallest, self.jumpiness)

    def fixed(self, values):
        z = (values - self.centre) / self.width / self.fixed_jumpiness
        return z.clip(-detector.Z_LIMIT, detector.Z_LIMIT)

    def scores(self, values, p, rows=slice(None), state=None):
        """Scores of all methods for some days of one person, and the EWMA state."""
        z = self.z(values, p, rows)
        # Same days for every method: without a personal baseline, the fixed limits get no score either.
        fixed = self.fixed(values).where(z.notna())
        total, levels = detector.ewma(z, state)
        result = {"same limits for all": detector.combine(fixed), "personal EWMA": detector.combine(total)}
        for name, signals in GROUPS.items():
            result[name] = detector.combine(z[signals], min(detector.MIN_SIGNALS, len(signals)))
        ready = z.notna().sum(axis=1).to_numpy() >= detector.MIN_SIGNALS
        forest = np.full(len(z), np.nan)
        if ready.any():
            forest[ready] = -self.forest.score_samples(z[ready].fillna(0).to_numpy())
        result["Isolation Forest"] = forest
        table = pd.DataFrame(result, index=values.index)[METHODS]
        return table.where(table.notna().all(axis=1)), levels


def change(p, rows, effect):
    values = raw[p].iloc[rows].copy()
    for signal, (add, multiply) in effect.items():
        values[signal] = values[signal] * multiply + add
    return detector.transform(values)


# ---- 3. The experiment -----------------------------------------------------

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
        before, levels = fold.scores(x[p], p)
        usable = before.notna().all(axis=1).to_numpy()
        for name, limit in limits.items():
            rate = (before[usable] > limit).mean()
            flags.append({"flags": name, "person": p, "days": int(usable.sum()), **rate.to_dict()})
        for title, (length, effect) in CHANGES.items():
            starts = [i for i in range(1, len(before) - length + 1) if usable[i:i + length].all()]
            chosen = []
            for i in random.permutation(starts):
                if len(chosen) < EVENTS_PER_PERSON and all(abs(i - j) >= length for j in chosen):
                    chosen.append(int(i))
            for i in chosen:
                rows = slice(i, i + length)
                after, _ = fold.scores(change(p, rows, effect), p, rows, levels[i - 1])
                for name, limit in limits.items():
                    hit, chance = after > limit, before.iloc[rows] > limit
                    for method in METHODS:
                        days = hit[method].to_numpy()
                        found.append({"flags": name, "change": title, "method": method, "person": p,
                                      "found": days.any(), "chance": chance[method].any(),
                                      "delay": int(days.argmax()) if days.any() else np.nan})
    say(f"Fold {number + 1} of {FOLDS} done")
flags, found = pd.DataFrame(flags), pd.DataFrame(found)


# ---- 4. Results ------------------------------------------------------------

def interval(per_person):
    """Mean over people with a 95 % interval. People are drawn again, because their days belong together."""
    values = np.asarray(per_person, dtype=float)
    draws = np.random.default_rng(SEED).integers(0, len(values), (2000, len(values)))
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return values.mean(), low, high


say(f"\nUNCHANGED DAYS: flags per person per week (test people, {flags['person'].nunique()} people, "
    f"{flags.drop_duplicates('person')['days'].sum()} days)")
for name, part in flags[flags["days"] > 0].groupby("flags", sort=False):
    say(f"  {name}: " + ", ".join(f"{m} {part[m].mean() * 7:.2f}" for m in METHODS))

rows = []
for (name, title, method), part in found.groupby(["flags", "change", "method"], sort=False):
    person = part.groupby("person")[["found", "chance"]].mean()
    mean, low, high = interval(person["found"])
    rows.append({"flags": name, "change": title, "method": method, "people": len(person), "events": len(part),
                 "found": mean, "low": low, "high": high, "found_without_change": person["chance"].mean(),
                 "median_delay_days": part["delay"].median()})
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "method_comparison_summary.csv", index=False)
for name in FLAGS_PER_DAY:
    part = summary[summary["flags"] == name]
    say(f"\nCHANGES FOUND at {name} (in brackets: flagged anyway, without a change)")
    text = part.assign(text=[f"{f:.0%} ({c:.0%})" for f, c in zip(part["found"], part["found_without_change"])])
    say(text.pivot(index="change", columns="method", values="text").loc[list(CHANGES), METHODS].to_string())

say("\nDIFFERENCE to 'same limits for all', 95 % interval (1 flag per 2 weeks)")
rows = []
main = found[found["flags"] == "1 flag per 2 weeks"]
for title in CHANGES:
    table = main[main["change"] == title].groupby(["person", "method"])["found"].mean().unstack()
    for method in ("personal", "personal EWMA", "Isolation Forest"):
        mean, low, high = interval(table[method] - table["same limits for all"])
        rows.append({"change": title, "method": method, "difference": mean, "low": low, "high": high})
        say(f"  {title:<22} {method:<17} {mean:+.0%}  ({low:+.0%} to {high:+.0%})")
pd.DataFrame(rows).to_csv(OUT / "difference_summary.csv", index=False)

ages = pd.read_csv(SOURCE / "Demographics.csv", usecols=["user_id", "Age group"], dtype=str, keep_default_na=False)
ages = ages.drop_duplicates("user_id").set_index("user_id")["Age group"].replace("", "unknown")
say("\nBY AGE GROUP: 'several small changes' found, 1 flag per 2 weeks")
part = main[main["change"] == "several small changes"].assign(age=lambda d: d["person"].map(ages).fillna("unknown"))
table = part.groupby(["age", "person", "method"])["found"].mean().unstack().groupby("age")
result = table.mean()[METHODS[:4]].map(lambda v: f"{v:.0%}")
result.insert(0, "people", table.size())
say(result.to_string())
result.to_csv(OUT / "age_group_summary.csv")

(OUT / "settings.json").write_text(json.dumps({
    "seed": SEED, "version": 2, "folds": FOLDS, "min_night_readings": MIN_NIGHT_READINGS, "events_per_person": EVENTS_PER_PERSON, "changes": CHANGES,
    "flags_per_day": FLAGS_PER_DAY, "baseline_days": detector.BASELINE_DAYS, "gap_days": detector.GAP_DAYS,
    "min_signals": detector.MIN_SIGNALS, "mobile": detector.MOBILE, "wearable": detector.WEARABLE}, indent=2) + "\n")
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    say("matplotlib is not installed, so there is no figure.")
else:
    colors = {"same limits for all": "#8a9698", "personal": "#0f5c63", "personal EWMA": "#c07a00",
              "Isolation Forest": "#6a5a9c"}
    figure, axis = plt.subplots(figsize=(9, 5.2))
    part = summary[summary["flags"] == "1 flag per 2 weeks"].set_index(["change", "method"])
    for k, (method, color) in enumerate(colors.items()):
        d = part.xs(method, level="method").loc[list(CHANGES)]
        y = np.arange(len(d)) + (k - 1.5) * 0.17
        axis.errorbar(d["found"] * 100, y, xerr=[(d["found"] - d["low"]) * 100, (d["high"] - d["found"]) * 100],
                      fmt="os^D"[k], color=color, label=method, capsize=2)
    axis.set_yticks(range(len(CHANGES)), list(CHANGES))
    axis.invert_yaxis()
    axis.set(xlim=(0, 100), xlabel="Changes found (%), mean over people with 95 % interval",
             title="Designed changes in real data, same number of flags for every method")
    axis.grid(axis="x", alpha=0.3)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False)
    figure.savefig(OUT / "step15_injection_detection.png", dpi=150, bbox_inches="tight")
say(f"\nSaved in {OUT.relative_to(THESIS)}")
