"""Step 13: is the data real? Two kinds of evidence, both read-only.

1. Origin: is each local file identical to the file on the official Zenodo page?
2. Behaviour: does it behave like measurements from real people? The dataset that is
   known to be synthetic goes through the same tests, as a control.
No test can prove that data is real. Origin is the strong evidence, behaviour supports it.
"""
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

THESIS = Path(__file__).resolve().parent.parent.parent
DATA = THESIS / "data"
OUT = THESIS / "results" / "thesis_step13_authenticity"
OUT.mkdir(parents=True, exist_ok=True)
RECORDS = {"TIHM_Dataset": 7622128, "RESILIENT": 16755408, "CAREUP-IC": 15622154, "maison-llf": 17943110}
MAX_DOWNLOAD = 200e6
lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "thesis-data-check"})
    with urllib.request.urlopen(request, timeout=300) as answer:
        return answer.read()


# ---- 1. Origin -------------------------------------------------------------

def crc(path):
    value = 0
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            value = zlib.crc32(block, value)
    return value


def check_origin(folder, record):
    root = DATA / folder
    if not root.exists():
        say(f"  {folder}: folder not found")
        return
    local = {}
    for path in root.rglob("*"):
        if path.is_file() and not path.name.startswith("."):
            local.setdefault(path.name, []).append(path)
    files = json.loads(get(f"https://zenodo.org/api/records/{record}"))["files"]
    same, other, absent, skipped = 0, [], [], []
    for item in files:
        name, size = item["key"], item["size"]
        if name in local:
            md5 = hashlib.md5(local[name][0].read_bytes()).hexdigest()
            if item["checksum"] == f"md5:{md5}":
                same += 1
            else:
                other.append(name)
        elif name.endswith(".zip") and size <= MAX_DOWNLOAD:
            with zipfile.ZipFile(io.BytesIO(get(item["links"]["self"]))) as archive:
                for member in archive.infolist():
                    base = Path(member.filename).name
                    if member.is_dir() or base.startswith(".") or "__MACOSX" in member.filename:
                        continue
                    # Many people have files with the same name, so compare the folder name too.
                    tail = Path(member.filename).parts[-2:]
                    found = [p for p in local.get(base, []) if p.parts[-len(tail):] == tail] or local.get(base, [])
                    if not found:
                        absent.append(member.filename)
                    elif any(p.stat().st_size == member.file_size and crc(p) == member.CRC for p in found):
                        same += 1
                    else:
                        other.append(member.filename)
        elif name.endswith(".zip"):
            skipped.append(f"{name} ({size / 1e6:.0f} MB)")
        else:
            absent.append(name)
    say(f"  {folder}: {same} files identical to Zenodo record {record}, {len(other)} different, "
        f"{len(absent)} not in your folder")
    for title, names in [("different", other), ("not in your folder", absent), ("too large to check", skipped)]:
        if names:
            say(f"      {title}: {', '.join(names[:5])}{' ...' if len(names) > 5 else ''}")


# ---- 2. Behaviour ----------------------------------------------------------

def time(values):
    return pd.to_datetime(values, errors="coerce", utc=True, format="mixed")


def series_tests(name, d):
    """d has the columns person, time and hr. Real people differ, have a daily rhythm, and change slowly."""
    d = d.dropna()
    d = d[(d["hr"] > 25) & (d["hr"] < 220)].sort_values(["person", "time"])
    d = d.groupby("person").filter(lambda g: len(g) >= 200)
    if d["person"].nunique() < 3:
        say(f"  {name:<18} not enough long series")
        return
    group = d.groupby("person")["hr"]
    between = group.mean().var() / d["hr"].var()
    gap = d.groupby("person")["time"].diff().dt.total_seconds()
    close = gap.between(1, 1200)
    previous = group.shift()
    centred = d["hr"] - group.transform("mean")
    before = previous - group.transform("mean")
    memory = np.corrcoef(centred[close], before[close])[0, 1] if close.sum() > 100 else np.nan
    d = d.assign(centred=centred, hour=d["time"].dt.hour, half=d.groupby("person").cumcount() % 2)
    hour = d.groupby(["person", "hour"])["centred"].mean().unstack()
    rhythm = (hour.max(axis=1) - hour.min(axis=1)).median()
    # Does the same rhythm appear in both halves of the readings? In random data it does not.
    pieces = d.groupby(["person", "hour", "half"])["centred"].mean().unstack().dropna()
    repeat = pieces[0].corr(pieces[1])
    irregular = 1 - gap[gap > 0].round().value_counts(normalize=True).iloc[0]
    say(f"  {name:<18} people {d['person'].nunique():>3}   differ between people {between:>4.0%}   "
        f"memory {memory:>5.2f}   daily rhythm {rhythm:>4.1f} bpm, repeats {repeat:>5.2f}   irregular timing {irregular:>4.0%}")
    copies = d.groupby("person")["hr"].apply(lambda v: hash(tuple(v.iloc[:200])))
    if copies.duplicated().any():
        say(f"      WARNING: {copies.duplicated().sum()} people have the same first 200 values as someone else")


def pair_test(name, upper, lower):
    pair = pd.DataFrame({"upper": pd.to_numeric(upper, errors="coerce"),
                         "lower": pd.to_numeric(lower, errors="coerce")}).dropna()
    pair = pair[(pair > 0).all(axis=1)]
    values = pair["upper"]
    low, high = values.quantile([0.01, 0.99])
    third = (values.between(low + (high - low) / 3, high - (high - low) / 3)).mean()
    say(f"  {name:<18} pairs {len(pair):>6}   upper and lower move together {pair['upper'].corr(pair['lower']):>5.2f}   "
        f"values in the middle third {third:>4.0%}")


def tihm_pairs():
    d = pd.read_csv(DATA / "TIHM_Dataset" / "Dataset" / "Physiology.csv")
    d = d.pivot_table(index=["patient_id", "date"], columns="device_type", values="value", aggfunc="first")
    pair_test("TIHM", d["Systolic blood pressure"], d["Diastolic blood pressure"])


def careup_pairs():
    parts = [pd.read_csv(DATA / "CAREUP-IC" / f"meas_bp_{k}.csv").drop_duplicates(["user_id", "timestamp"])
             .set_index(["user_id", "timestamp"])["value"] for k in ("systolic", "diastolic")]
    d = pd.concat(parts, axis=1, keys=["upper", "lower"])
    pair_test("CAREUP-IC", d["upper"], d["lower"])


def synthetic_pairs():
    path = next((THESIS / "unused" / "Synthetic_Healthcare_Monitoring").glob("*.csv"))
    d = pd.read_csv(path)
    pair_test("SYNTHETIC control", d["Systolic Blood Pressure (mmHg)"], d["Diastolic Blood Pressure (mmHg)"])


def resilient_series():
    folders = sorted((DATA / "RESILIENT" / "Sleepmat_Watch_Data").iterdir())
    d = pd.concat([pd.read_csv(p / "ScanWatch_HR.csv").assign(person=p.name) for p in folders if p.is_dir()])
    series_tests("RESILIENT", pd.DataFrame({"person": d["person"], "time": time(d["HR Timestamp"]), "hr": d["Heart Rate"]}))


def careup_series():
    d = pd.read_csv(DATA / "CAREUP-IC" / "meas_heart_rate.csv")
    series_tests("CAREUP-IC", pd.DataFrame({"person": d["user_id"], "time": time(d["timestamp"]), "hr": d["value"]}))


def tihm_series():
    d = pd.read_csv(DATA / "TIHM_Dataset" / "Dataset" / "Sleep.csv", usecols=["patient_id", "date", "heart_rate"])
    series_tests("TIHM sleep mat", pd.DataFrame({"person": d["patient_id"], "time": time(d["date"]), "hr": d["heart_rate"]}))


def covid_series():
    parts = []
    for path in sorted((DATA / "COVID-19-Wearables").glob("*_hr.csv"))[:20]:
        d = pd.read_csv(path, nrows=200000)
        parts.append(pd.DataFrame({"person": path.stem[:-3], "time": time(d["datetime"]), "hr": d["heartrate"]}))
    series_tests("COVID (20 people)", pd.concat(parts))


def random_series():
    """What the tests say about invented heart rates without any pattern."""
    random = np.random.default_rng(42)
    times = pd.date_range("2024-01-01", periods=3000, freq="10min", tz="UTC")
    series_tests("RANDOM control", pd.concat(
        [pd.DataFrame({"person": p, "time": times, "hr": random.uniform(55, 95, len(times))}) for p in range(20)]))


def attempt(step, *arguments):
    try:
        step(*arguments)
    except Exception as error:  # One problem must not hide the other results.
        say(f"  {step.__name__} {arguments or ''}: could not be checked ({type(error).__name__}: {error})")


if "--offline" not in sys.argv:
    say("1. ORIGIN: comparison with the official files (downloads some of them, nothing is saved)")
    for dataset, number in RECORDS.items():
        attempt(check_origin, dataset, number)

say("\n2. BEHAVIOUR: heart rate over time")
for test in (resilient_series, careup_series, tihm_series, covid_series, random_series):
    attempt(test)

say("\n3. BEHAVIOUR: blood pressure")
for test in (tihm_pairs, careup_pairs, synthetic_pairs):
    attempt(test)

(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
