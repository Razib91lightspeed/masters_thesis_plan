#!/usr/bin/env python3
"""Dataset-specific, read-only quality checks for the PokeMe thesis.

Run from the thesis folder:
    python analyze_thesis_data.py

Dependencies: pandas, matplotlib, numpy.
Outputs are written only to thesis/thesis_diagnostics/.

IMPORTANT:
 - A sensor-event gap is NOT proof of inactivity.
 - A zero step count on a recorded hour is NOT the same as a missing hour.
 - TIHM health alerts are NOT ground-truth inactivity emergencies.
 - This code does not label, impute, or normalize clinical measurements.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Works without a desktop plotting window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    return pd.read_csv(path, low_memory=False)


def to_time(series: pd.Series, utc: bool = False) -> pd.Series:
    # Mixed whole-second / fractional-second timestamp formats occur in some CSVs.
    # pandas >= 2 handles them using format="mixed"; older versions use fallback.
    try:
        return pd.to_datetime(series, errors="coerce", utc=utc, format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(series, errors="coerce", utc=utc)


def date_text(value) -> str:
    return "" if pd.isna(value) else str(value)


def save_csv(frame: pd.DataFrame, path: Path):
    frame.to_csv(path, index=False)
    print(f"  Saved {path.name}: {len(frame)} rows")


def prettify(ax):
    ax.grid(alpha=0.2)
    ax.tick_params(axis="x", rotation=30)


def timestep_gap_hours(times: pd.Series) -> float:
    gaps = times.dropna().sort_values().drop_duplicates().diff().dt.total_seconds() / 3600
    return round(float(gaps.max()), 2) if gaps.notna().any() else np.nan


def analyze_tihm(root: Path, out: Path, report: list[str]):
    print("\n[1/4] TIHM: labels, activity and temporal overlap")
    src = root / "TIHM_Dataset" / "Dataset"
    demo = read(src / "Demographics.csv")
    activity = read(src / "Activity.csv")
    physiology = read(src / "Physiology.csv")
    labels = read(src / "Labels.csv")

    for frame in (activity, physiology, labels):
        frame["date"] = to_time(frame["date"])  # TIHM source uses naive timestamps.

    counts = (labels["type"].fillna("<missing>").astype(str)
              .value_counts().rename_axis("label_type").reset_index(name="records"))
    save_csv(counts, out / "tihm_label_types.csv")

    activity = activity.dropna(subset=["patient_id", "date"])
    labels = labels.dropna(subset=["patient_id", "date"])
    physiology = physiology.dropna(subset=["patient_id", "date"])
    rows = []
    for pid, act in activity.groupby("patient_id", sort=False):
        t = act["date"]
        labs = labels.loc[labels["patient_id"] == pid, "date"]
        phys = physiology.loc[physiology["patient_id"] == pid, "date"]
        a_min, a_max = t.min(), t.max()
        # Interval inclusion is merely a prerequisite for correlating events.
        lab_overlap = labs.between(a_min, a_max).sum()
        p_min, p_max = (phys.min(), phys.max()) if len(phys) else (pd.NaT, pd.NaT)
        has_physiology_overlap = (pd.notna(p_min) and
                                  max(a_min, p_min) <= min(a_max, p_max))
        rows.append({
            "patient_id": pid,
            "activity_events": len(act),
            "activity_days_observed": t.dt.normalize().nunique(),
            "first_activity": a_min,
            "last_activity": a_max,
            "largest_event_gap_hours_NOT_inactivity": timestep_gap_hours(t),
            "health_alert_records": len(labs),
            "alerts_within_activity_date_range": int(lab_overlap),
            "physiology_records": len(phys),
            "physiology_time_range_overlaps_activity": bool(has_physiology_overlap),
        })
    per = pd.DataFrame(rows).sort_values("activity_days_observed", ascending=False)
    save_csv(per, out / "tihm_participants.csv")

    matched_ids = labels["patient_id"].isin(activity["patient_id"].unique())
    in_activity = 0
    bounds = activity.groupby("patient_id")["date"].agg(["min", "max"])
    for pid, labs in labels.groupby("patient_id"):
        if pid in bounds.index:
            in_activity += int(labs["date"].between(bounds.loc[pid, "min"],
                                                    bounds.loc[pid, "max"]).sum())
    report.extend([
        "TIHM",
        f"  Demographic rows: {len(demo)}; activity events: {len(activity):,}; "
        f"physiology records: {len(physiology):,}; alert records: {len(labels):,}.",
        f"  Alert records with participant IDs present in activity: {int(matched_ids.sum()):,}.",
        f"  Alert records falling inside a participant's observed activity min-max range: "
        f"{in_activity:,}/{len(labels):,}.",
        "  IMPORTANT: This does not establish that alerts correspond to abnormal inactivity; "
        "do not convert the 'type' field into inactivity labels.",
        "  A long gap between home-motion events could also mean sleeping, "
        "leaving home, or sensor failure.",
        "",
    ])

    # A single patient's daily count gives a first visual impression, not a diagnosis.
    if len(per):
        pid = per.iloc[0]["patient_id"]
        subset = activity[activity.patient_id == pid]
        daily = subset.groupby(subset["date"].dt.floor("D")).size()
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(daily.index, daily.values, marker=".", linewidth=1.4,
                label="Observed activity sensor events/day")
        labdays = (labels.loc[labels.patient_id == pid, "date"].dt.floor("D")
                   .dropna().drop_duplicates())
        for j, day in enumerate(labdays):
            if daily.index.min() <= day <= daily.index.max():
                ax.axvline(day, alpha=0.35, linestyle="--",
                           label="Health alert date" if j == 0 else None)
        ax.set(title=f"TIHM patient {pid}: activity events (not an inactivity diagnosis)",
               xlabel="Date", ylabel="Logged sensor events / day")
        prettify(ax)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(out / "tihm_activity_example.png", dpi=170)
        plt.close(fig)


def analyze_resilient(root: Path, out: Path, report: list[str]):
    print("\n[2/4] RESILIENT (folder PerHeart): HR and hourly steps")
    base = root / "PerHeart"
    demographics = read(base / "Demographics.csv")
    people = base / "Sleepmat_Watch_Data"
    folders = sorted(p for p in people.iterdir() if p.is_dir())
    rows = []
    for folder in folders:
        hr_path, steps_path = folder / "ScanWatch_HR.csv", folder / "ScanWatch_Steps.csv"
        if not hr_path.exists() or not steps_path.exists():
            continue
        hr = read(hr_path)
        steps = read(steps_path)
        hr["time"] = to_time(hr["HR Timestamp"], utc=True)
        steps["time"] = to_time(steps["Steps Timestamp"], utc=True)
        hr["Heart Rate"] = pd.to_numeric(hr["Heart Rate"], errors="coerce")
        steps["Steps"] = pd.to_numeric(steps["Steps"], errors="coerce")
        h = hr.dropna(subset=["time", "Heart Rate"])
        s = steps.dropna(subset=["time", "Steps"])
        start = max(h.time.min(), s.time.min()) if len(h) and len(s) else pd.NaT
        end = min(h.time.max(), s.time.max()) if len(h) and len(s) else pd.NaT
        overlap_days = max(0.0, (end - start).total_seconds() / 86400) if pd.notna(start) and pd.notna(end) else 0
        rows.append({
            "participant_folder": folder.name,
            "hr_records": len(h),
            "hr_unique_days": h.time.dt.normalize().nunique(),
            "first_hr": h.time.min(), "last_hr": h.time.max(),
            "steps_records": len(s),
            "steps_unique_hours": s.time.dt.floor("h").nunique(),
            "steps_unique_days": s.time.dt.normalize().nunique(),
            "observed_zero_step_records": int((s["Steps"] == 0).sum()),
            "observed_zero_step_pct": round(100 * (s["Steps"] == 0).mean(), 2) if len(s) else np.nan,
            "first_steps": s.time.min(), "last_steps": s.time.max(),
            "hr_step_overlapping_span_days": round(overlap_days, 2),
            "hr_duplicate_timestamps": int(h.time.duplicated().sum()),
            "steps_duplicate_timestamps": int(s.time.duplicated().sum()),
        })
    per = pd.DataFrame(rows)
    if per.empty:
        report.extend(["RESILIENT", "  No complete HR + step participant folders found.", ""])
        return
    per = per.sort_values(["hr_step_overlapping_span_days", "steps_unique_hours"], ascending=False)
    save_csv(per, out / "resilient_participants.csv")
    report.extend([
        "RESILIENT (stored locally in PerHeart/)",
        f"  Demographic rows: {len(demographics)}; participant folders with both files: {len(per)}.",
        f"  Participant folders with positive HR/steps time-span overlap: "
        f"{int((per.hr_step_overlapping_span_days > 0).sum())}.",
        "  'Observed_zero_step_records' counts only recorded zero-step intervals. "
        "Absent hourly records are missing data, NOT evidence of inactivity.",
        "",
    ])

    # Choose a participant with overlapping HR/step spans.
    chosen = per.iloc[0]
    folder = people / chosen["participant_folder"]
    hr = read(folder / "ScanWatch_HR.csv")
    steps = read(folder / "ScanWatch_Steps.csv")
    hr["time"] = to_time(hr["HR Timestamp"], utc=True)
    steps["time"] = to_time(steps["Steps Timestamp"], utc=True)
    hr["Heart Rate"] = pd.to_numeric(hr["Heart Rate"], errors="coerce")
    steps["Steps"] = pd.to_numeric(steps["Steps"], errors="coerce")
    hr = hr.dropna(subset=["time", "Heart Rate"]).sort_values("time")
    steps = steps.dropna(subset=["time", "Steps"]).sort_values("time")
    if len(hr) == 0 or len(steps) == 0:
        return
    start = max(hr.time.min(), steps.time.min())
    end = min(start + pd.Timedelta(days=7), hr.time.max(), steps.time.max())
    if end < start:
        report.append("  Example chart skipped: HR/step timestamps do not overlap.")
        return
    hr = hr.loc[hr.time.between(start, end)]
    steps = steps.loc[steps.time.between(start, end)].copy()
    steps["hour"] = steps.time.dt.floor("h")
    # Duplicated hourly timestamps are a quality issue, so plot mean rather than sum.
    step_hour = steps.groupby("hour")["Steps"].mean()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax1.scatter(step_hour.index, step_hour.values, s=12, label="Recorded steps per hour")
    ax1.set_ylabel("Steps (recorded hours only)")
    prettify(ax1)
    ax2.scatter(hr.time, hr["Heart Rate"], s=9, alpha=.75)
    ax2.set(ylabel="Heart rate (bpm)", xlabel="Time (UTC)")
    prettify(ax2)
    fig.suptitle(f"RESILIENT participant {chosen['participant_folder']} — example measured readings")
    fig.tight_layout()
    fig.savefig(out / "resilient_hr_steps_example.png", dpi=170)
    plt.close(fig)


def analyze_careup(root: Path, out: Path, report: list[str]):
    print("\n[3/4] CAREUP-IC (folder FrailSafe): vital signs and sensor alignment")
    base = root / "FrailSafe"
    demographics = read(base / "demographics_primary.csv")
    names = ["meas_heart_rate.csv", "meas_spo2.csv",
             "meas_body_temperature.csv", "meas_respiration_rate.csv"]
    data = {}
    rows = []
    for filename in names:
        frame = read(base / filename)
        frame["time"] = to_time(frame["timestamp"], utc=True)
        frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
        frame = frame.dropna(subset=["user_id", "time"])
        data[filename] = frame
        vals = frame.value.dropna()
        rows.append({
            "signal_file": filename,
            "records": len(frame),
            "participants": frame.user_id.nunique(),
            "first_time": frame.time.min(), "last_time": frame.time.max(),
            "missing_value_records": int(frame.value.isna().sum()),
            "zero_value_records_CHECK_MEANING": int((frame.value == 0).sum()),
            "median_value_ALL_numeric": vals.median(),
            "min_value_ALL_numeric": vals.min(),
            "max_value_ALL_numeric": vals.max(),
        })
    save_csv(pd.DataFrame(rows), out / "careup_vital_signs.csv")
    hr = data["meas_heart_rate.csv"].copy()
    spo = data["meas_spo2.csv"].copy()
    hids, sids = set(hr.user_id), set(spo.user_id)
    # Matching measurements require the same participant and timestamp.
    same_time = hr[["user_id", "time"]].drop_duplicates().merge(
        spo[["user_id", "time"]].drop_duplicates(), on=["user_id", "time"])
    hr["day"] = hr.time.dt.floor("D")
    spo["day"] = spo.time.dt.floor("D")
    same_day = hr[["user_id", "day"]].drop_duplicates().merge(
        spo[["user_id", "day"]].drop_duplicates(), on=["user_id", "day"])
    report.extend([
        "CAREUP-IC (stored locally in FrailSafe/)",
        f"  Primary demographic rows: {len(demographics)}; "
        f"birth years {demographics.birth_year.min()}–{demographics.birth_year.max()}.",
        f"  Participants in both HR and SpO2: {len(hids & sids)}.",
        f"  Unique participant/time pairs in both HR and SpO2: {len(same_time):,}.",
        f"  Unique participant/day pairs in both HR and SpO2: {len(same_day):,}.",
        "  Zero SpO2 is flagged as suspicious; check device codes and documentation "
        "before treating zero as missing or creating clinical thresholds.",
        "",
    ])

    if len(same_day):
        best_id = same_day.user_id.value_counts().index[0]
        days = same_day[same_day.user_id == best_id].day.sort_values()
        start, end = days.iloc[0], days.iloc[0] + pd.Timedelta(days=7)
        h = hr[(hr.user_id == best_id) & hr.time.between(start, end)]
        s = spo[(spo.user_id == best_id) & spo.time.between(start, end)]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        ax1.scatter(h.time, h.value, s=10)
        ax1.set(ylabel="Heart rate (bpm)")
        prettify(ax1)
        ax2.scatter(s.time, s.value, s=10)
        ax2.set(ylabel="SpO2 (%, uncleaned)", xlabel="Time (UTC)")
        prettify(ax2)
        fig.suptitle(f"CAREUP-IC participant {best_id}: raw readings (including flagged zero values)")
        fig.tight_layout()
        fig.savefig(out / "careup_hr_spo2_example.png", dpi=170)
        plt.close(fig)


def analyze_maison(root: Path, out: Path, report: list[str]):
    print("\n[4/4] MAISON-LLF: daily physical activity + HR completeness")
    base = root / "maison-llf"
    demographics = read(base / "maison-llf-demographics.csv")
    feat = read(base / "maison-llf-features.csv")
    feat["time"] = to_time(feat["timestamp"])
    feat = feat.dropna(subset=["participant", "time"])
    fields = ["step-count", "motion-count", "heartrate-mean",
              "heartrate-hours-with-data", "acceleration-hours-with-data"]
    for field in fields:
        feat[field] = pd.to_numeric(feat[field], errors="coerce")
    rows = []
    for pid, d in feat.groupby("participant", sort=False):
        rows.append({
            "participant": pid,
            "observed_daily_rows": len(d),
            "unique_calendar_days": d.time.dt.normalize().nunique(),
            "first_day": d.time.min(), "last_day": d.time.max(),
            "days_with_hr_hours_positive": int((d["heartrate-hours-with-data"] > 0).sum()),
            "days_with_accel_hours_positive": int((d["acceleration-hours-with-data"] > 0).sum()),
            "days_with_missing_steps": int(d["step-count"].isna().sum()),
            "days_with_recorded_zero_steps": int((d["step-count"] == 0).sum()),
            "mean_step_count_observed_days": round(d["step-count"].mean(), 2),
        })
    per = pd.DataFrame(rows).sort_values("unique_calendar_days", ascending=False)
    save_csv(per, out / "maison_participants.csv")
    age = pd.to_numeric(demographics["age"], errors="coerce")
    report.extend([
        "MAISON-LLF",
        f"  Demographic rows: {len(demographics)}; observed age range: "
        f"{age.min():g}–{age.max():g}; daily feature records: {len(feat):,}.",
        f"  Participant count in daily feature table: {feat.participant.nunique()}.",
        "  Daily features can support changes in routine, but do not show the "
        "exact time/duration of a within-day inactivity episode.",
        "",
    ])
    if len(per):
        pid = per.iloc[0].participant
        d = feat[feat.participant == pid].sort_values("time").head(30)
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
        ax1.plot(d.time, d["step-count"], marker=".")
        ax1.set_ylabel("Steps / day")
        ax2.plot(d.time, d["heartrate-mean"], marker=".")
        ax2.set_ylabel("Mean HR (bpm)")
        ax3.plot(d.time, d["heartrate-hours-with-data"], marker=".", label="HR")
        ax3.plot(d.time, d["acceleration-hours-with-data"], marker=".", label="Accelerometer")
        ax3.set(ylabel="Hours with data", xlabel="Date")
        ax3.legend()
        for ax in (ax1, ax2, ax3):
            prettify(ax)
        fig.suptitle(f"MAISON-LLF participant {pid}: first 30 observed daily records")
        fig.tight_layout()
        fig.savefig(out / "maison_daily_features_example.png", dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Path to thesis directory (default: script location)")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    out = root / "thesis_diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    report = [
        "THESIS DATASET DIAGNOSTICS — FULL CSV READS",
        f"Input directory: {root}",
        "CSV file content is read locally. Original datasets are never modified.",
        "",
    ]
    analyses = [analyze_tihm, analyze_resilient, analyze_careup, analyze_maison]
    for analyze in analyses:
        try:
            analyze(root, out, report)
        except Exception as exc:
            report.append(f"ERROR in {analyze.__name__}: {type(exc).__name__}: {exc}")
            print(f"  ERROR: {type(exc).__name__}: {exc}")
    path = out / "summary.txt"
    path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n" + "\n".join(report))
    print(f"\nCompleted. Open report directory with: open '{out}'")
    print("Share summary.txt and the generated CSV reports for interpretation.")


if __name__ == "__main__":
    main()
