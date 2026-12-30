"""Step 15a: turns the raw files into one row per person and day, sorted by priority and device.

Writes to data/processed (not in Git):
  <dataset>_daily.csv                       all signals
  <dataset>_priority1_deciders.csv          vital signs from a wearable
  <dataset>_priority2_supporters_phone.csv  movement, which a phone can also measure
  <dataset>_priority2_supporters_wearable.csv  sleep
The TIHM alerts are not opened here, because they belong to the final test.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from parameters import CATALOG

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "processed"
HALF_DAY = pd.Timedelta(hours=12)  # A night belongs to the day on which the person wakes up.
MIN_NIGHT_READINGS = 30


def time(values):
    return pd.to_datetime(values, errors="coerce", utc=True, format="mixed")


def sleep_signals(when, numbers, names, minimum):
    numbers = numbers.apply(pd.to_numeric, errors="coerce")
    numbers = numbers.where(numbers > 0)
    group = numbers.groupby((when + HALF_DAY).dt.floor("D"))
    return group.median()[group.size() >= minimum].set_axis(names, axis=1)


def resilient(folder):
    parts = []
    hr = pd.read_csv(folder / "ScanWatch_HR.csv")
    hr["when"] = time(hr["HR Timestamp"])
    hr = hr[hr["Heart Rate"].between(25, 220)].dropna(subset=["when"])
    group = hr.groupby(hr["when"].dt.floor("D"))
    worn = group["when"].agg(lambda t: t.dt.hour.nunique()) >= 12
    parts.append(pd.DataFrame({"resting_hr": group["Heart Rate"].quantile(0.1),
                               "day_hr": group["Heart Rate"].median()})[worn])
    steps = pd.read_csv(folder / "ScanWatch_Steps.csv")
    steps["when"] = time(steps["Steps Timestamp"])
    steps = steps[steps["Steps"] >= 0].dropna(subset=["when"])
    group = steps.groupby(steps["when"].dt.floor("D"))["Steps"]
    table = pd.DataFrame({"steps": group.sum(), "active_hours": group.agg(lambda v: (v > 0).sum())})[group.size() >= 18]
    # A watch on the table also reports zero steps, so the heart rate must show that it was worn.
    parts.append(table[table.index.isin(worn.index[worn])])
    mat = pd.read_csv(folder / "Sleep_physio.csv")
    mat["when"] = time(mat["Timestamp"])
    mat = mat[mat["Heart Rate"] > 0].dropna(subset=["when"])
    if len(mat):
        parts.append(sleep_signals(mat["when"], mat[["Heart Rate", "Respiration Rate", "SDNN_1"]],
                                   ["sleep_hr", "breathing", "hrv"], MIN_NIGHT_READINGS))
    state = pd.read_csv(folder / "Sleep_state.csv")
    begin, end = time(state["Start time"]), time(state["End time"])
    hours = ((end - begin).dt.total_seconds() / 3600).where(~state["Sleep state"].astype(str).str.contains("wake", case=False))
    hours = hours[hours.between(0, 24)].groupby((begin + HALF_DAY).dt.floor("D")).sum()
    parts.append(hours[hours.between(2, 16)].rename("sleep_hours").to_frame())
    return pd.concat(parts, axis=1, sort=True)


def tihm(activity, physiology, sleep):
    """Home motion events stand in for steps. One heart rate reading a day is the daytime heart rate."""
    parts = []
    group = activity.groupby(activity["when"].dt.floor("D"))["when"]
    if len(activity):
        table = pd.DataFrame({"steps": group.size(), "active_hours": group.agg(lambda t: t.dt.hour.nunique())})
        # On these days many homes sent nothing, so the silence says nothing about the people.
        outage = (table.index >= "2019-06-14") & (table.index <= "2019-06-17")
        parts.append(table[~outage])
    for kind, name, low, high in (("Heart rate", "day_hr", 25, 220), ("Body Temperature", "temperature", 30, 43)):
        part = physiology[(physiology["device_type"] == kind) & physiology["value"].between(low, high)]
        parts.append(part.groupby(part["when"].dt.floor("D"))["value"].median().rename(name).to_frame())
    if len(sleep):
        parts.append(sleep_signals(sleep["when"], sleep[["heart_rate", "respiratory_rate"]], ["sleep_hr", "breathing"],
                                   MIN_NIGHT_READINGS))
        asleep = ~sleep["state"].astype(str).str.contains("awake|wake", case=False)
        hours = asleep.groupby((sleep["when"] + HALF_DAY).dt.floor("D")).sum() / 60  # One row per minute.
        parts.append(hours[hours.between(2, 16)].rename("sleep_hours").to_frame())
    return pd.concat(parts, axis=1, sort=True) if parts else pd.DataFrame()


def save(name, tables):
    order = [s for s in CATALOG["parameter"] if any(s in t for t in tables.values())]
    result = []
    for person, table in tables.items():
        if len(table):
            table = table.sort_index()
            every_day = pd.date_range(table.index.min(), table.index.max(), freq="D", name="day")
            result.append(table.reindex(every_day).reindex(columns=order).reset_index().assign(person=person))
    daily = pd.concat(result, ignore_index=True)[["person", "day", *order]]
    daily["day"] = daily["day"].dt.strftime("%Y-%m-%d")
    daily.to_csv(OUT / f"{name}_daily.csv", index=False)
    info = CATALOG.set_index("parameter")
    first = [s for s in order if info.loc[s, "group"] == "priority 1"]
    second = [s for s in order if info.loc[s, "group"] == "priority 2"]
    phone = [s for s in second if "phone" in info.loc[s, "device"]]
    for file, signals in (("priority1_deciders", first), ("priority2_supporters_phone", phone),
                          ("priority2_supporters_wearable", [s for s in second if s not in phone])):
        if signals:
            daily[["person", "day", *signals]].dropna(how="all", subset=signals).to_csv(OUT / f"{name}_{file}.csv", index=False)
    print(f"\n{name}: {daily['person'].nunique()} people, {len(daily)} person-days")
    for s in order:
        count = daily.loc[daily[s].notna()].groupby("person").size()
        print(f"  {info.loc[s, 'group']}  {s:<13} days {count.sum():>5}   people {len(count):>3}   "
              f"with 28+ days {(count >= 28).sum():>3}   typical value {daily[s].median():.1f}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    folders = sorted(p for p in (DATA / "RESILIENT" / "Sleepmat_Watch_Data").iterdir() if p.is_dir())
    save("resilient", {p.name: resilient(p) for p in folders})
    base = DATA / "TIHM_Dataset" / "Dataset"
    raw = [pd.read_csv(base / f"{n}.csv") for n in ("Activity", "Physiology", "Sleep")]
    for d in raw:
        d["when"] = time(d["date"])
    people = sorted(set().union(*(d["patient_id"] for d in raw)))
    save("tihm", {p: tihm(*(d[d["patient_id"] == p].dropna(subset=["when"]) for d in raw)) for p in people})
    print("\nSaved in data/processed")
