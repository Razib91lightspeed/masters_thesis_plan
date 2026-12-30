"""Sorts every parameter by rules, not by feeling.

Four yes/no questions are asked for each parameter:
  M  Can a phone or a wearable measure it by itself, without a separate device?
  V  Is it a vital sign or a direct sign of how the body works?
  C  Does it describe movement or sleep, so that it gives context?
  A  Do at least 30 older people in our data have 28 days of it?

  not M          -> left out
  M and V        -> priority 1, a decider
  M and C        -> priority 2, a supporter
  A decides whether we can test it now, or only design it.

A decider that is one of the vital signs in the hospital score NEWS2 has weight 1.
Any other decider has weight 0.5, because its link to acute illness is less established.
"""
from pathlib import Path

import pandas as pd

ENOUGH_PEOPLE = 30

# name: phone, wearable, vital, NEWS2, context, people with 28+ days, family, source
RAW = {
    "resting_hr": (0, 1, 1, 1, 0, 68, "heart rate", "RESILIENT"),
    "day_hr": (0, 1, 1, 1, 0, 68, "heart rate", "RESILIENT, TIHM"),
    "sleep_hr": (0, 1, 1, 1, 0, 60, "heart rate", "RESILIENT, TIHM"),
    "breathing": (0, 1, 1, 1, 0, 60, "breathing", "RESILIENT, TIHM"),
    "temperature": (0, 1, 1, 1, 0, 36, "temperature", "TIHM"),
    "spo2": (0, 1, 1, 1, 0, 0, "blood oxygen", "CAREUP-IC, too few good readings"),
    "hrv": (0, 1, 1, 0, 0, 60, "HRV", "RESILIENT"),
    "steps": (1, 1, 0, 0, 1, 69, "movement", "RESILIENT, home motion in TIHM"),
    "active_hours": (1, 1, 0, 0, 1, 69, "movement", "RESILIENT, home motion in TIHM"),
    "accelerometer": (1, 1, 0, 0, 1, 18, "movement", "MAISON-LLF, daily values"),
    "gyroscope": (1, 1, 0, 0, 1, 0, "movement", "PokeMe app only"),
    "sleep_hours": (0, 1, 0, 0, 1, 68, "sleep", "RESILIENT, TIHM"),
    "blood_pressure": (0, 0, 1, 1, 0, 29, "blood pressure", "TIHM"),
    "glucose": (0, 0, 1, 0, 0, 0, "glucose", "CAREUP-IC"),
    "weight": (0, 0, 0, 0, 0, 24, "body", "TIHM, CAREUP-IC"),
    "body_water": (0, 0, 0, 0, 0, 18, "body", "TIHM"),
    "muscle_mass": (0, 0, 0, 0, 0, 18, "body", "TIHM"),
    "grip_strength": (0, 0, 0, 0, 0, 7, "body", "CAREUP-IC"),
}


def classify(phone, wearable, vital, news2, context, people):
    """The rules from the top of this file."""
    if not (phone or wearable):
        return "left out", 0.0
    if vital:
        return "priority 1", 1.0 if news2 else 0.5
    if context:
        return "priority 2", 0.0
    return "left out", 0.0


rows = []
for name, (phone, wearable, vital, news2, context, people, family, source) in RAW.items():
    group, weight = classify(phone, wearable, vital, news2, context, people)
    device = " and ".join(d for d, yes in (("phone", phone), ("wearable", wearable)) if yes) or "own device"
    status = "" if group == "left out" else "test now" if people >= ENOUGH_PEOPLE else "design only"
    rows.append({"parameter": name, "group": group, "family": family, "weight": weight, "device": device,
                 "people_28_days": people, "status": status, "source": source})
CATALOG = pd.DataFrame(rows).sort_values("group", key=lambda s: s.map({"priority 1": 0, "priority 2": 1, "left out": 2}),
                                         kind="stable").reset_index(drop=True)


def families(group, columns):
    """{family: [signals]} for the signals that a dataset really has."""
    part = CATALOG[(CATALOG["group"] == group) & CATALOG["parameter"].isin(list(columns))]
    return {f: list(p) for f, p in part.groupby("family", sort=False)["parameter"]}


WEIGHT = CATALOG[CATALOG["group"] == "priority 1"].groupby("family")["weight"].max().to_dict()

if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "results" / "parameters"
    out.mkdir(parents=True, exist_ok=True)
    CATALOG.to_csv(out / "parameter_groups_summary.csv", index=False)
    print(CATALOG.to_string(index=False))
    print("\nSaved in results/parameters/parameter_groups_summary.csv")
