"""Step 12: which signals have enough days for a personal baseline? Reads only, changes no data."""
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent.parent
DATA = SCRIPTS.parent / "data"
OUT = SCRIPTS.parent / "results" / "thesis_step12_data_check"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(text=""):
    print(text)
    lines.append(str(text))


def days(values):
    return pd.to_datetime(values, errors="coerce", utc=True, format="mixed").dt.floor("D")


def coverage(name, person, day):
    """People, median days per person, and people with enough days for a 21-day baseline plus a test week."""
    table = pd.DataFrame({"person": person.astype(str), "day": day}).dropna().drop_duplicates()
    per = table.groupby("person").size()
    say(f"  {name:<34} people {len(per):>3}   median days {per.median():>5.0f}   with >=28 days {(per >= 28).sum():>3}")
    return table


say("CAREUP-IC")
for path in sorted((DATA / "CAREUP-IC").glob("meas_*.csv")):
    d = pd.read_csv(path, low_memory=False)
    when = "timestamp" if "timestamp" in d else "start_timestamp"
    value = pd.to_numeric(d["value"], errors="coerce")
    good = value > 0
    coverage(path.stem, d.loc[good, "user_id"], days(d.loc[good, when]))
    say(f"      rows {len(d)}, zero values {(value == 0).mean():.1%}, middle 98% of the rest "
        f"{value[good].quantile(0.01):g} to {value[good].quantile(0.99):g}")

say("\nRESILIENT")
people = sorted(p for p in (DATA / "RESILIENT" / "Sleepmat_Watch_Data").iterdir() if p.is_dir())
sources = [("ScanWatch_Steps.csv", "Steps Timestamp", ["Steps"]),
           ("ScanWatch_HR.csv", "HR Timestamp", ["Heart Rate"]),
           ("Sleep_physio.csv", "Timestamp", ["Heart Rate", "Respiration Rate", "SDNN_1"])]
for file, when, columns in sources:
    d = pd.concat([pd.read_csv(p / file).assign(person=p.name) for p in people if (p / file).exists()])
    day = days(d[when])
    for column in columns:
        value = pd.to_numeric(d[column], errors="coerce")
        good = value.notna() if column == "Steps" else value > 0
        coverage(f"{file[:-4]}: {column}", d.loc[good, "person"], day[good])
        say(f"      middle 98% {value[good].quantile(0.01):g} to {value[good].quantile(0.99):g}")
    if columns == ["Steps"]:
        daily = d.assign(day=day).groupby(["person", "day"])["Steps"].sum()
        usual = daily.groupby("person").median()
        say(f"      STEPS PER DAY, each person's median: lowest {usual.min():.0f}, quarter {usual.quantile(.25):.0f}, "
            f"middle {usual.median():.0f}, three quarters {usual.quantile(.75):.0f}, highest {usual.max():.0f}")
        say(f"      people whose median is below 500 steps a day: {(usual < 500).sum()} of {len(usual)}")

say("\nTIHM")
base = DATA / "TIHM_Dataset" / "Dataset"
activity = pd.read_csv(base / "Activity.csv", usecols=["patient_id", "date"])
physiology = pd.read_csv(base / "Physiology.csv")
sleep = pd.read_csv(base / "Sleep.csv")
streams = {"activity": coverage("activity", activity["patient_id"], days(activity["date"])),
           "sleep mat": coverage("sleep mat", sleep["patient_id"], days(sleep["date"]))}
for kind, part in physiology.groupby("device_type"):
    streams[kind] = coverage(kind, part["patient_id"], days(part["date"]))

say("\nTIHM alerts: how many have each signal on the same day AND on at least 7 of the 21 days before")
labels = pd.read_csv(base / "Labels.csv")
labels["day"] = days(labels["date"])
say(f"  alerts at exactly midnight: {(pd.to_datetime(labels['date'], format='mixed').dt.hour == 0).mean():.0%}")
lookup = {name: t.groupby("person")["day"].apply(set).to_dict() for name, t in streams.items()}
rows = []
for kind, part in labels.groupby("type"):
    row = {"alert": kind, "alerts": len(part), "person-days": len(part.drop_duplicates(["patient_id", "day"])),
           "people": part["patient_id"].nunique()}
    for name, known in lookup.items():
        row[name] = sum(
            day in known.get(str(person), set())
            and sum(day - pd.Timedelta(days=k) in known[str(person)] for k in range(1, 22)) >= 7
            for person, day in zip(part["patient_id"], part["day"]))
    rows.append(row)
table = pd.DataFrame(rows).set_index("alert").T
say(table.to_string())
table.to_csv(OUT / "tihm_alert_coverage.csv")

say("\nCOVID-19-Wearables")
table = []
for path in sorted((DATA / "COVID-19-Wearables").glob("*_hr.csv")):
    day = pd.read_csv(path, usecols=["datetime"])["datetime"].astype(str).str[:10]
    table.append((path.stem[:-3], day.nunique()))
per = pd.DataFrame(table, columns=["person", "days"])["days"]
say(f"  people with heart rate {len(per)}, median days {per.median():.0f}, with >=28 days {(per >= 28).sum()}")

(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
