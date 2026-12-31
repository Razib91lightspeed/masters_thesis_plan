"""Counts how many parameters the SAME person has. Datasets are never mixed. TIHM alerts are not opened."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "processed"
PARAMETERS = {
    "Heart rate": ["resting_hr", "day_hr", "sleep_hr"],
    "HRV": ["hrv"],
    "Breathing": ["breathing"],
    "Temperature": ["temperature"],
    "Steps": ["steps"],
    "Physical activity": ["active_hours"],
    "Sleep": ["sleep_hours"],
}
GOOD_DAYS = 28

for name in ("resilient", "tihm"):
    daily = pd.read_csv(DATA / f"{name}_daily.csv", dtype={"person": str})
    has = pd.DataFrame({"person": daily["person"]})
    for parameter, columns in PARAMETERS.items():
        columns = [c for c in columns if c in daily.columns]
        if columns:
            has[parameter] = daily[columns].notna().any(axis=1)
    found = [p for p in PARAMETERS if p in has.columns]
    enough = has.groupby("person")[found].sum() >= GOOD_DAYS

    print(f"\n{name.upper()}: {len(enough)} people, {len(found)} of 7 parameters in this dataset")
    print("Not in this dataset:", ", ".join(p for p in PARAMETERS if p not in found) or "nothing")
    print(f"\nPeople with at least {GOOD_DAYS} good days of BOTH parameters (the diagonal is one parameter):")
    pairs = enough.astype(int).T.dot(enough.astype(int))
    pairs.columns = [c.replace("Physical activity", "Activity") for c in pairs.columns]
    print(pairs.to_string())

    together = has[found].all(axis=1).groupby(has["person"]).sum()
    print(f"\nPeople with enough days of every parameter: {int(enough.all(axis=1).sum())}")
    print(f"People with at least {GOOD_DAYS} days when ALL parameters were measured on the same day: "
          f"{int((together >= GOOD_DAYS).sum())}")
