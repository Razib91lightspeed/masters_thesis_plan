#!/usr/bin/env python3
"""Read-only TIHM and RESILIENT recording-coverage audit for the PokeMe thesis.

Usage (from your thesis directory):
    python thesis_quality_audit.py

Reads original CSVs in TIHM_Dataset/ and PerHeart/; writes new reports only
under thesis_quality_audit/. No input data are changed or overwritten.

IMPORTANT:
- TIHM sensor-event silence is NOT validated inactivity or sensor downtime.
- RESILIENT missing step hours are NOT equivalent to recorded zero steps.
- The screening thresholds below are EXPLORATORY, not validated quality rules.
- UTC is used for RESILIENT time-bin comparisons. Local-time circadian
  activity analysis requires verifying timezone information first.
"""

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "thesis_quality_audit"
OUT.mkdir(exist_ok=True)


def load(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path, low_memory=False)


def parsed_time(values, utc=False):
    # pandas 2.x; this script was designed for the user's pandas 2.3 environment.
    return pd.to_datetime(values, errors="coerce", format="mixed", utc=utc)


def complete_interior_days(start, end):
    """Exclude first/last calendar dates, which may be partial observations.

    This is only an observation-span convention; it does not prove that the
    sensor was working continuously throughout the intervening dates.
    """
    if pd.isna(start) or pd.isna(end):
        return pd.DatetimeIndex([])
    begin = start.floor("D") + pd.Timedelta(days=1)
    finish = end.floor("D") - pd.Timedelta(days=1)
    if begin > finish:
        return pd.DatetimeIndex([])
    return pd.date_range(begin, finish, freq="D")


def audit_tihm():
    print("[1/2] TIHM home activity and health events")
    base = ROOT / "TIHM_Dataset" / "Dataset"
    act = load(base / "Activity.csv")
    phys = load(base / "Physiology.csv")
    lab = load(base / "Labels.csv")

    for df in (act, phys, lab):
        df["parsed_time"] = parsed_time(df["date"])

    invalid_times = int(act["parsed_time"].isna().sum())
    invalid_ids = int(act["patient_id"].isna().sum())
    exact_duplicates = int(act.duplicated(["patient_id", "date", "location_name"]).sum())

    valid = act.dropna(subset=["patient_id", "parsed_time"]).copy()
    valid["day"] = valid["parsed_time"].dt.floor("D")
    valid["hour"] = valid["parsed_time"].dt.floor("h")
    # Preserve duplicates in observational counts and flag them in the summary.
    daily = valid.groupby(["patient_id", "day"]).agg(
        sensor_events=("parsed_time", "size"),
        hours_with_events=("hour", "nunique"),
        sensor_locations=("location_name", "nunique"),
    )

    lab_valid = lab.dropna(subset=["patient_id", "parsed_time"]).copy()
    lab_valid["day"] = lab_valid["parsed_time"].dt.floor("D")
    label_counts = lab_valid.groupby(["patient_id", "day"]).size()

    phys_valid = phys.dropna(subset=["patient_id", "parsed_time"]).copy()
    phys_valid["day"] = phys_valid["parsed_time"].dt.floor("D")
    phys_counts = phys_valid.groupby(["patient_id", "day"]).size()

    day_rows, person_rows = [], []
    for person, group in valid.groupby("patient_id", sort=True):
        first, last = group["parsed_time"].min(), group["parsed_time"].max()
        full_days = complete_interior_days(first, last)
        n_with_events = n_10_3 = n_50_6 = n_no_events = 0
        for day in full_days:
            key = (person, day)
            if key in daily.index:
                rec = daily.loc[key]
                events = int(rec["sensor_events"])
                hours = int(rec["hours_with_events"])
                places = int(rec["sensor_locations"])
            else:
                events = hours = places = 0
            n_with_events += events > 0
            n_no_events += events == 0
            n_10_3 += events >= 10 and hours >= 3
            n_50_6 += events >= 50 and hours >= 6
            day_rows.append({
                "patient_id": person,
                "date": day.date().isoformat(),
                "sensor_events": events,
                "distinct_hours_with_events": hours,
                "distinct_sensor_locations": places,
                "physiology_records": int(phys_counts.get(key, 0)),
                "health_alert_records_NOT_inactivity_labels": int(label_counts.get(key, 0)),
                "event_observation_status": "EVENTS_RECORDED" if events else "NO_EVENTS_RECORDED_UNKNOWN_REASON",
                "screen_10_events_and_3_hours": int(events >= 10 and hours >= 3),
                "screen_50_events_and_6_hours": int(events >= 50 and hours >= 6),
            })

        gaps_h = group["parsed_time"].sort_values().diff().dt.total_seconds().div(3600)
        person_rows.append({
            "patient_id": person,
            "source_event_rows": len(group),
            "first_event": first,
            "last_event": last,
            "interior_calendar_days_NOT_verified_monitoring_days": len(full_days),
            "interior_days_with_any_event": n_with_events,
            "interior_days_without_recorded_events_UNKNOWN_REASON": n_no_events,
            "days_meeting_exploratory_10events_3hours": n_10_3,
            "days_meeting_exploratory_50events_6hours": n_50_6,
            "largest_gap_between_event_timestamps_hours_NOT_inactivity": round(float(gaps_h.max()), 2) if gaps_h.notna().any() else None,
            "health_alert_records_all_period": int((lab_valid["patient_id"] == person).sum()),
        })

    days_df = pd.DataFrame(day_rows)
    people_df = pd.DataFrame(person_rows)
    days_df.to_csv(OUT / "tihm_daily_observation.csv", index=False)
    people_df.to_csv(OUT / "tihm_participant_quality.csv", index=False)
    lab["type"].fillna("<missing>").value_counts().rename_axis("label_type").reset_index(name="records").to_csv(
        OUT / "tihm_label_types.csv", index=False
    )
    print(f"    {len(people_df)} participants; {len(days_df)} interior participant-days")
    return {
        "participants": len(people_df),
        "participant_days": len(days_df),
        "days_with_events": int(days_df["sensor_events"].gt(0).sum()) if len(days_df) else 0,
        "days_screen10": int(days_df["screen_10_events_and_3_hours"].sum()) if len(days_df) else 0,
        "days_screen50": int(days_df["screen_50_events_and_6_hours"].sum()) if len(days_df) else 0,
        "invalid_event_times": invalid_times,
        "missing_event_participant_ids": invalid_ids,
        "exact_duplicate_activity_rows_review_before_removing": exact_duplicates,
    }


def audit_resilient():
    print("[2/2] RESILIENT watch heart rate + hourly steps")
    base = ROOT / "PerHeart" / "Sleepmat_Watch_Data"
    folders = sorted(path for path in base.iterdir() if path.is_dir())
    day_rows, person_rows = [], []

    for ix, folder in enumerate(folders, 1):
        hr_path = folder / "ScanWatch_HR.csv"
        st_path = folder / "ScanWatch_Steps.csv"
        if not hr_path.exists() or not st_path.exists():
            person_rows.append({"participant_folder": folder.name, "status": "MISSING_HR_OR_STEPS_FILE"})
            continue
        hr = load(hr_path)
        st = load(st_path)
        hr["time"] = parsed_time(hr["HR Timestamp"], utc=True)
        st["time"] = parsed_time(st["Steps Timestamp"], utc=True)
        hr["value"] = pd.to_numeric(hr["Heart Rate"], errors="coerce")
        st["value"] = pd.to_numeric(st["Steps"], errors="coerce")

        bad_hr_times = int(hr["time"].isna().sum())
        bad_st_times = int(st["time"].isna().sum())
        missing_hr_values = int(hr["value"].isna().sum())
        missing_st_values = int(st["value"].isna().sum())
        nonpositive_hr = int(hr["value"].le(0).sum())
        negative_steps = int(st["value"].lt(0).sum())
        dupe_hr_times = int(hr.loc[hr["time"].notna(), "time"].duplicated().sum())
        dupe_st_times = int(st.loc[st["time"].notna(), "time"].duplicated().sum())

        # These checks only remove unusable values in memory for coverage counts.
        # Raw CSV files remain completely untouched.
        h = hr.loc[hr["time"].notna() & hr["value"].gt(0), ["time", "value"]].copy()
        s = st.loc[st["time"].notna() & st["value"].ge(0), ["time", "value"]].copy()
        if h.empty or s.empty:
            person_rows.append({"participant_folder": folder.name, "status": "NO_VALID_PAIRED_SENSOR_TIMESPAN"})
            continue
        span_start, span_end = max(h.time.min(), s.time.min()), min(h.time.max(), s.time.max())
        if span_end <= span_start:
            person_rows.append({"participant_folder": folder.name, "status": "NO_POSITIVE_PAIRED_TIMESPAN"})
            continue
        h = h[h.time.between(span_start, span_end)].copy()
        s = s[s.time.between(span_start, span_end)].copy()
        h["hour"] = h["time"].dt.floor("h")
        s["hour"] = s["time"].dt.floor("h")
        h["day"] = h["time"].dt.floor("D")
        s["day"] = s["time"].dt.floor("D")
        h_daily = h.groupby("day").agg(hr_readings=("time", "size"), hr_hours=("hour", "nunique"))
        s_daily = s.groupby("day").agg(steps_readings=("time", "size"), step_hours=("hour", "nunique"), zero_step_readings=("value", lambda x: int(x.eq(0).sum())))
        # Hours containing readings from both sources, not exact-time matches.
        shared_hours = pd.Index(h["hour"].unique()).intersection(pd.Index(s["hour"].unique()))
        paired_by_day = pd.Series(shared_hours).dt.floor("D").value_counts()

        full_days = complete_interior_days(span_start, span_end)
        paired_12_6 = paired_18_12 = paired_22_18 = 0
        days_both = 0
        for day in full_days:
            hrow = h_daily.loc[day] if day in h_daily.index else None
            srow = s_daily.loc[day] if day in s_daily.index else None
            hr_readings = int(hrow["hr_readings"]) if hrow is not None else 0
            hr_hours = int(hrow["hr_hours"]) if hrow is not None else 0
            step_readings = int(srow["steps_readings"]) if srow is not None else 0
            step_hours = int(srow["step_hours"]) if srow is not None else 0
            shared = int(paired_by_day.get(day, 0))
            zero_steps = int(srow["zero_step_readings"]) if srow is not None else 0
            days_both += hr_hours > 0 and step_hours > 0
            # Illustrative screening scenarios; NOT evidence of device uptime.
            q1 = step_hours >= 12 and hr_hours >= 6
            q2 = step_hours >= 18 and hr_hours >= 12
            q3 = step_hours >= 22 and hr_hours >= 18
            paired_12_6 += q1
            paired_18_12 += q2
            paired_22_18 += q3
            day_rows.append({
                "participant_folder": folder.name,
                "date_UTC": day.date().isoformat(),
                "recorded_step_hours_out_of_24": step_hours,
                "recorded_hr_hours_out_of_24": hr_hours,
                "hours_with_both_sensor_types": shared,
                "recorded_step_rows": step_readings,
                "recorded_hr_rows": hr_readings,
                "recorded_zero_step_rows_NOT_missing": zero_steps,
                "screen_12step_hours_and_6hr_hours": int(q1),
                "screen_18step_hours_and_12hr_hours": int(q2),
                "screen_22step_hours_and_18hr_hours": int(q3),
            })
        person_rows.append({
            "participant_folder": folder.name,
            "status": "HAS_OVERLAPPING_SENSOR_TIMESPANS",
            "source_hr_rows": len(hr),
            "source_step_rows": len(st),
            "overlap_start_UTC": span_start,
            "overlap_end_UTC": span_end,
            "interior_calendar_days_NOT_verified_monitoring_days": len(full_days),
            "days_with_recorded_hr_and_steps": days_both,
            "days_screen_12step_hours_6hr_hours": paired_12_6,
            "days_screen_18step_hours_12hr_hours": paired_18_12,
            "days_screen_22step_hours_18hr_hours": paired_22_18,
            "invalid_hr_timestamps": bad_hr_times,
            "invalid_step_timestamps": bad_st_times,
            "missing_hr_values": missing_hr_values,
            "missing_step_values": missing_st_values,
            "nonpositive_hr_values": nonpositive_hr,
            "negative_step_values": negative_steps,
            "duplicate_hr_timestamps_REVIEW": dupe_hr_times,
            "duplicate_step_timestamps_REVIEW": dupe_st_times,
        })
        if ix % 20 == 0:
            print(f"    processed {ix}/{len(folders)} participant folders")

    days_df = pd.DataFrame(day_rows)
    people_df = pd.DataFrame(person_rows)
    days_df.to_csv(OUT / "resilient_daily_observation.csv", index=False)
    people_df.to_csv(OUT / "resilient_participant_quality.csv", index=False)
    complete = people_df[people_df["status"] == "HAS_OVERLAPPING_SENSOR_TIMESPANS"] if "status" in people_df else pd.DataFrame()
    print(f"    {len(complete)} participants with overlap; {len(days_df)} interior participant-days")
    return {
        "participants_with_overlap": len(complete),
        "participant_days": len(days_df),
        "days_with_both_recorded": int(((days_df["recorded_step_hours_out_of_24"] > 0) & (days_df["recorded_hr_hours_out_of_24"] > 0)).sum()) if len(days_df) else 0,
        "days_screen_12step_6hr": int(days_df["screen_12step_hours_and_6hr_hours"].sum()) if len(days_df) else 0,
        "days_screen_18step_12hr": int(days_df["screen_18step_hours_and_12hr_hours"].sum()) if len(days_df) else 0,
        "days_screen_22step_18hr": int(days_df["screen_22step_hours_and_18hr_hours"].sum()) if len(days_df) else 0,
        "participants_with_at_least_7_screen18_days": int((complete["days_screen_18step_hours_12hr_hours"] >= 7).sum()) if len(complete) else 0,
    }


def main():
    print(f"Reading thesis folder: {ROOT}")
    print("No original dataset files will be modified.\n")
    ti = audit_tihm()
    re = audit_resilient()
    lines = [
        "THESIS / POKEME — OBSERVATION QUALITY AUDIT",
        "These are descriptive recording-coverage statistics, not clinical validation.",
        "The first and last calendar date of each overlapping observation span are excluded.",
        "Screening thresholds are exploratory and should be tested for sensitivity.",
        "TIHM: A gap or entire date with no sensor events has UNKNOWN cause.",
        "RESILIENT: An absent hourly step record is NOT a zero step value.",
        "RESILIENT: Dates and time bins are UTC, not verified participant-local time.",
        "TIHM label types are NOT ground-truth inactivity emergencies.",
        "",
        "TIHM",
        *[f"  {key}: {value}" for key, value in ti.items()],
        "",
        "RESILIENT",
        *[f"  {key}: {value}" for key, value in re.items()],
        "",
        "NEXT: Review distributions and participant-level failures before defining a usable cohort.",
    ]
    (OUT / "quality_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved reports in: {OUT}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError) as err:
        print(f"\nCannot complete the audit: {err}", file=sys.stderr)
        print("Check that the script is in the thesis root and the original datasets exist.", file=sys.stderr)
        sys.exit(1)
