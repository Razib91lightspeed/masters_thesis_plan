"""Step 14: how old are the people, and how many usable people does each age group have?"""
from pathlib import Path

import pandas as pd

THESIS = Path(__file__).resolve().parent.parent.parent
DATA = THESIS / "data"
OUT = THESIS / "results" / "thesis_step14_age_groups"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(text=""):
    print(text)
    lines.append(str(text))


def enough_days(person, when):
    """People with at least 28 days: 21 to learn what is normal, and one week to test."""
    day = pd.to_datetime(when, errors="coerce", utc=True, format="mixed").dt.floor("D")
    table = pd.DataFrame({"person": person.astype(str), "day": day}).dropna().drop_duplicates()
    size = table.groupby("person").size()
    return set(size[size >= 28].index)


def show(title, person, group, signals):
    table = pd.DataFrame({"person": person.astype(str), "group": group.astype(str)}).drop_duplicates("person")
    result = table.groupby("group").size().rename("people").to_frame()
    for name, usable in signals.items():
        result[name] = table[table["person"].isin(usable)].groupby("group").size()
    say(f"\n{title}")
    say(result.fillna(0).astype(int).to_string())


say("People per age group, and people with at least 28 days per signal")

base = DATA / "TIHM_Dataset" / "Dataset"
d = pd.read_csv(base / "Demographics.csv", keep_default_na=False)
physiology = pd.read_csv(base / "Physiology.csv")
activity = pd.read_csv(base / "Activity.csv", usecols=["patient_id", "date"])
signals = {"activity": enough_days(activity["patient_id"], activity["date"])}
for kind in ("Heart rate", "Body Temperature"):
    part = physiology[physiology["device_type"] == kind]
    signals[kind.lower()] = enough_days(part["patient_id"], part["date"])
labels = pd.read_csv(base / "Labels.csv")
signals["has alerts"] = set(labels["patient_id"].astype(str))
show("TIHM", d["patient_id"], d["age"], signals)

d = pd.read_csv(DATA / "RESILIENT" / "Demographics.csv", keep_default_na=False)
signals = {}
for name, file, when in (("heart rate", "ScanWatch_HR.csv", "HR Timestamp"),
                         ("breathing and HRV", "Sleep_physio.csv", "Timestamp")):
    parts = []
    for folder in sorted((DATA / "RESILIENT" / "Sleepmat_Watch_Data").iterdir()):
        if (folder / file).exists():
            parts.append(pd.DataFrame({"when": pd.read_csv(folder / file, usecols=[when])[when], "person": folder.name}))
    table = pd.concat(parts)
    signals[name] = enough_days(table["person"], table["when"])
show("RESILIENT", d["user_id"], d["Age group"], signals)

limits, names = [0, 60, 70, 80, 90, 120], ["under 60", "60-69", "70-79", "80-89", "90+"]
d = pd.read_csv(DATA / "maison-llf" / "maison-llf-demographics.csv")
show("MAISON-LLF", d["participant"], pd.cut(d["age"], limits, right=False, labels=names), {})
d = pd.read_csv(DATA / "CAREUP-IC" / "demographics_primary.csv")
show("CAREUP-IC (age in 2024)", d["user_id"], pd.cut(2024 - d["birth_year"], limits, right=False, labels=names), {})
say("\nHAR70+: 18 people aged 70 to 95, from the paper. COVID-19 smartwatch data: no age in the files.")

(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
