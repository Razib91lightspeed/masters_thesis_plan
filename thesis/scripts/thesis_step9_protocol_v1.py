#!/usr/bin/env python3
"""Thesis / PokeMe Step 9: candidate experimental protocol v1.

Uses existing quality-audit and Step 5 processed CSV files. No raw-data changes.
Rebuilds prior-only personal medians, recalibrates population thresholds on
EARLY observations, and compares rules on LATE observations. TIHM's June 14-17
2019 period is flagged for sensitivity analysis; causal attribution is unknown.

Run from /Users/razibhasan/Desktop/thesis:
    conda activate ml
    python thesis_step9_protocol_v1.py

Requires pandas and numpy. NOT medical validation; does not send notifications.
"""

from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "thesis_step9_protocol_v1"
TIHM_FILE = ROOT / "thesis_quality_audit" / "tihm_daily_observation.csv"
RES_FILE = ROOT / "thesis_step5_pilot" / "resilient_daily_pilot_scores.csv"

# Candidate assumptions: report sensitivity, not medically established rules.
VERSION = "pokeme-thesis-protocol-v1.0-candidate"
LOOKBACK_DAYS = 21
MIN_PERSONAL_REFERENCE_DAYS = 7
LOW_ACTIVITY_RATIO = 0.25
EARLY_SPAN_FRACTION = 0.60
GLOBAL_LOWER_QUANTILE = 0.10
MIN_ELIGIBLE_EARLY_DAYS_PER_PERSON = 7
TIHM_MIN_REFERENCE_HOURS = 3
RES_MIN_HR_HOURS = 12
RES_MIN_STEP_HOURS = 18
TIHM_UNCERTAIN_START = "2019-06-14"
TIHM_UNCERTAIN_END = "2019-06-17"

REVIEW = "LOW_ACTIVITY_OBSERVATION_REVIEW_ONLY"
NORMAL = "NO_LOW_ACTIVITY_DEVIATION"
NO_BASELINE = "INSUFFICIENT_PERSONAL_BASELINE"
DATA_UNCERTAIN = "INSUFFICIENT_OR_UNVERIFIED_DATA"


def require_file(path):
    if not path.is_file():
        raise SystemExit(f"Missing required input: {path}\n"
                         "Run thesis_quality_audit.py and thesis_step5_pilot.py first.")
    return path


def read_tihm(exclude_review_window):
    d = pd.read_csv(require_file(TIHM_FILE), dtype={"patient_id": "string"})
    required = {"patient_id", "date", "sensor_events", "distinct_hours_with_events"}
    if not required.issubset(d.columns):
        raise ValueError(f"TIHM input missing: {sorted(required - set(d.columns))}")
    d = d.rename(columns={"patient_id": "participant_id", "sensor_events": "recorded_value"})
    d["dataset"] = "TIHM"
    d["unit"] = "home_motion_events_per_day"
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["recorded_value"] = pd.to_numeric(d["recorded_value"], errors="coerce")
    d["distinct_hours_with_events"] = pd.to_numeric(d["distinct_hours_with_events"], errors="coerce")
    affected = d["date"].between(pd.Timestamp(TIHM_UNCERTAIN_START), pd.Timestamp(TIHM_UNCERTAIN_END))
    d["needs_shared_outage_review"] = affected
    # Positive home-sensor counts alone cannot prove people were moving or that
    # sensors were consistently working. These flags mean usable *provisionally*.
    positive = d["recorded_value"].gt(0)
    not_review = ~affected if exclude_review_window else pd.Series(True, index=d.index)
    d["candidate_ok"] = positive & not_review
    d["baseline_ok"] = (d["candidate_ok"] &
                        d["distinct_hours_with_events"].ge(TIHM_MIN_REFERENCE_HOURS))
    d["minimum_baseline_median"] = 20.0
    d["quality_reason"] = np.where(affected & exclude_review_window,
        "SHARED_COLLECTION_PERIOD_REVIEW", np.where(~positive,
        "NO_SENSOR_EVENTS_CAUSE_UNKNOWN", "PROVISIONAL_SENSOR_EVENTS_RECORDED"))
    return d


def read_resilient():
    # Step 5 already produced daily step sums from the raw CSVs; do not silently
    # use observed zero steps as evidence of actual immobility or watch wear.
    d = pd.read_csv(require_file(RES_FILE), dtype={"participant_folder": "string"})
    required = {"participant_folder", "date", "recorded_value", "recorded_hr_hours_out_of_24",
                "valid_step_hours_raw", "conflicting_step_hours"}
    if not required.issubset(d.columns):
        raise ValueError(f"RESILIENT input missing: {sorted(required - set(d.columns))}")
    d = d.rename(columns={"participant_folder": "participant_id"})
    d["dataset"] = "RESILIENT"
    d["unit"] = "watch_steps_per_UTC_day"
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    for c in ("recorded_value", "recorded_hr_hours_out_of_24", "valid_step_hours_raw",
              "conflicting_step_hours"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["candidate_ok"] = (
        d["recorded_value"].ge(0) &
        d["recorded_hr_hours_out_of_24"].ge(RES_MIN_HR_HOURS) &
        d["valid_step_hours_raw"].ge(RES_MIN_STEP_HOURS) &
        d["conflicting_step_hours"].eq(0)
    )
    d["baseline_ok"] = d["candidate_ok"]
    d["minimum_baseline_median"] = 1.0
    d["needs_shared_outage_review"] = False
    d["quality_reason"] = np.where(d["candidate_ok"],
        "PROVISIONAL_STEP_AND_HR_COVERAGE", "INSUFFICIENT_STEP_OR_HR_COVERAGE")
    return d


def decide_activity(value, prior_median, ref_count, candidate_ok, min_median):
    """Pure, reusable decision function; NOT an emergency classifier.

    Client application must handle sensor health, consent and check-in workflow
    separately. Calling this function does not trigger any notification.
    """
    if not candidate_ok or pd.isna(value):
        return DATA_UNCERTAIN
    if ref_count < MIN_PERSONAL_REFERENCE_DAYS or pd.isna(prior_median) or prior_median < min_median:
        return NO_BASELINE
    return REVIEW if value / prior_median <= LOW_ACTIVITY_RATIO else NORMAL


def score_personal_history(d):
    if d["date"].isna().any() or d["participant_id"].isna().any():
        raise ValueError("Missing/invalid participant ID or date. Inspect input and stop.")
    if d.duplicated(["participant_id", "date"]).any():
        raise ValueError("Duplicate participant-date rows. Inspect input and stop.")
    all_rows = []
    for person, g in d.groupby("participant_id", sort=True):
        g = g.sort_values("date").reset_index(drop=True).copy()
        for i, current in g.iterrows():
            previous = g.iloc[:i]
            previous = previous.loc[
                previous["date"].ge(current["date"] - pd.Timedelta(days=LOOKBACK_DAYS)) &
                previous["baseline_ok"]
            ]
            priors = pd.to_numeric(previous["recorded_value"], errors="coerce").dropna()
            med = float(priors.median()) if len(priors) else np.nan
            val = float(current["recorded_value"]) if pd.notna(current["recorded_value"]) else np.nan
            state = decide_activity(val, med, len(priors), bool(current["candidate_ok"]),
                                    current["minimum_baseline_median"])
            item = {
                "dataset": current["dataset"],
                "participant_id": str(person),
                "date": current["date"],
                "unit": current["unit"],
                "recorded_value": val,
                "prior_median": med,
                "reference_days": len(priors),
                "personal_ratio": val / med if pd.notna(med) and med > 0 else np.nan,
                "status": state,
                "candidate_ok": bool(current["candidate_ok"]),
                "quality_reason": current["quality_reason"],
                "needs_shared_outage_review": bool(current["needs_shared_outage_review"]),
            }
            all_rows.append(item)
    result = pd.DataFrame(all_rows)
    if result.empty:
        raise ValueError("No participant days to score")
    return result


def temporal_compare(scored):
    d = scored.copy()
    span = d.groupby("participant_id")["date"].agg(["min", "max"])
    span["cut"] = span["min"] + (span["max"] - span["min"]) * EARLY_SPAN_FRACTION
    d = d.join(span["cut"], on="participant_id")
    d["early"] = d["date"].le(d["cut"])
    d["eligible"] = d["status"].isin([REVIEW, NORMAL])
    early = d[d["early"] & d["eligible"]]
    counts = early.groupby("participant_id").size()
    keep_people = counts[counts.ge(MIN_ELIGIBLE_EARLY_DAYS_PER_PERSON)].index
    training = early[early["participant_id"].isin(keep_people)]
    test = d[d["participant_id"].isin(keep_people) & ~d["early"] & d["eligible"]].copy()
    if training.empty or test.empty:
        raise ValueError("Insufficient eligible early/late days; investigate coverage")
    population_cut = float(training["recorded_value"].quantile(GLOBAL_LOWER_QUANTILE))
    test["population_cutoff"] = population_cut
    test["personal_flag"] = test["personal_ratio"].le(LOW_ACTIVITY_RATIO)
    test["population_flag"] = test["recorded_value"].le(population_cut)
    test["category"] = np.select([
        test["personal_flag"] & test["population_flag"],
        test["personal_flag"] & ~test["population_flag"],
        ~test["personal_flag"] & test["population_flag"],
    ], ["both", "personal_only", "population_only"], default="neither")
    metadata = {
        "total_participant_days": len(d),
        "participants": d["participant_id"].nunique(),
        "eligible_any_period": int(d["eligible"].sum()),
        "participants_in_comparison": int(test["participant_id"].nunique()),
        "early_calibration_days": int(len(training)),
        "late_comparison_days": int(len(test)),
        "population_cutoff": population_cut,
        "personal_flags": int(test["personal_flag"].sum()),
        "population_flags": int(test["population_flag"].sum()),
        "categories": {s: int((test["category"] == s).sum()) for s in
                       ("both", "personal_only", "population_only", "neither")},
    }
    return test, metadata


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_checks():
    # Neither a missing day nor a suspected shared outage is labeled inactivity.
    assert decide_activity(0, 100, 21, False, 20) == DATA_UNCERTAIN
    assert decide_activity(10, 100, 6, True, 20) == NO_BASELINE
    assert decide_activity(20, 100, 7, True, 20) == REVIEW
    assert decide_activity(80, 100, 7, True, 20) == NORMAL
    # Outage-review days must not contribute to historical reference.
    tiny = pd.DataFrame([
        {"dataset": "TIHM", "participant_id": "p", "date": pd.Timestamp("2019-06-12") + pd.Timedelta(days=i),
         "unit": "home_motion_events_per_day", "recorded_value": 100,
         "candidate_ok": i != 2, "baseline_ok": i != 2,
         "minimum_baseline_median": 20, "quality_reason": "TEST",
         "needs_shared_outage_review": i == 2} for i in range(10)
    ])
    tested = score_personal_history(tiny)
    target = tested.iloc[9]
    assert int(target["reference_days"]) == 8
    assert tested.iloc[2]["status"] == DATA_UNCERTAIN


def write_jsonl_replay(comparison):
    # Intentionally offline-only. No contact details or notifications.
    rows = comparison[comparison["personal_flag"]].sort_values(
        ["dataset", "date", "participant_id"]).groupby("dataset").head(12)
    path = OUT / "pokeme_offline_replay_v1.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows.itertuples(index=False):
            obj = {
                "schema_version": "pokeme.research-replay.v1",
                "source": r.dataset,
                "participant_id": r.participant_id,
                "date": r.date.date().isoformat(),
                "observation": {"kind": "daily_recorded_activity",
                                "value": r.recorded_value,
                                "unit": r.unit,
                                "prior_median": r.prior_median,
                                "historical_days": int(r.reference_days)},
                "analysis_status": REVIEW,
                "action": "OFFLINE_REVIEW_ONLY",
                "emergency_confirmed": None,
                "notification_sent": False,
            }
            f.write(json.dumps(obj, allow_nan=False) + "\n")


def main():
    run_checks()
    OUT.mkdir(exist_ok=True)
    tihm_excluded = score_personal_history(read_tihm(exclude_review_window=True))
    resilient = score_personal_history(read_resilient())
    # Full end-to-end rerun for a sensitivity scenario; the June review dates
    # are included in references and candidates here, but zero-event dates
    # remain uncertain. This is not a conclusion that the dates were valid.
    tihm_included = score_personal_history(read_tihm(exclude_review_window=False))
    results = {}
    comparisons = []
    for name, scored in [("TIHM", tihm_excluded), ("RESILIENT", resilient)]:
        comparison, stats = temporal_compare(scored)
        scored["date"] = scored["date"].dt.date.astype(str)
        comparison["date"] = comparison["date"].dt.date.astype(str)
        scored.to_csv(OUT / f"{name.lower()}_daily_candidate_protocol.csv", index=False)
        comparison.to_csv(OUT / f"{name.lower()}_heldout_comparison.csv", index=False)
        results[name] = stats
        comparisons.append(comparison)
    _inc_test, inc_stats = temporal_compare(tihm_included)
    results["TIHM_window_included_sensitivity"] = inc_stats
    pd.DataFrame([
        {"scenario": "TIHM_review_window_excluded", **results["TIHM"]},
        {"scenario": "TIHM_review_window_included", **inc_stats},
    ]).drop(columns=["categories"]).to_csv(OUT / "tihm_review_window_sensitivity.csv", index=False)
    comparison_all = pd.concat(comparisons, ignore_index=True)
    comparison_all["date"] = pd.to_datetime(comparison_all["date"])
    write_jsonl_replay(comparison_all)
    # Explicit protocol and file checksums make analysis reproducible.
    manifest = {
        "version": VERSION,
        "purpose": "retrospective recorded-activity review; not clinical validation",
        "input_sha256": {
            str(TIHM_FILE.relative_to(ROOT)): file_digest(TIHM_FILE),
            str(RES_FILE.relative_to(ROOT)): file_digest(RES_FILE),
        },
        "settings": {
            "lookback_calendar_days": LOOKBACK_DAYS,
            "minimum_prior_reference_days": MIN_PERSONAL_REFERENCE_DAYS,
            "personal_ratio_cutoff": LOW_ACTIVITY_RATIO,
            "population_early_quantile": GLOBAL_LOWER_QUANTILE,
            "early_fraction_of_each_person_observed_date_span": EARLY_SPAN_FRACTION,
            "minimum_early_eligible_days_per_person": MIN_ELIGIBLE_EARLY_DAYS_PER_PERSON,
            "tihm_min_reference_event_hours": TIHM_MIN_REFERENCE_HOURS,
            "tihm_minimum_reference_median": 20,
            "resilient_min_hr_hours": RES_MIN_HR_HOURS,
            "resilient_min_step_hours": RES_MIN_STEP_HOURS,
            "tihm_suspected_shared_collection_window": [TIHM_UNCERTAIN_START, TIHM_UNCERTAIN_END],
            "tihm_main_protocol_excludes_review_window_from_candidate_and_reference": True,
        },
        "limitations": [
            "No independently verified inactivity emergencies or ground-truth positives.",
            "TIHM home sensor events are not participant movement labels.",
            "RESILIENT positive HR in an hour does not prove continuous watch wear.",
            "RESILIENT days are UTC, participant-local date/time is not verified.",
            "Population cutoff is estimated on early eligible days only.",
            "Personal reference updates online from prior days, including prior late days.",
            "The suspected TIHM outage is a sensitivity scenario, not an established invalid-data label.",
            "Review flags are not true/false positives, clinical accuracy, or emergency alerts.",
        ],
        "results": results,
    }
    (OUT / "protocol_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    lines = [
        "STEP 9 — CANDIDATE RESEARCH PROTOCOL v1 (NOT MEDICAL VALIDATION)",
        "Recomputed personal baselines from preceding eligible days only.",
        "TIHM: June 14–17 excluded from BOTH candidate scoring and prior reference in primary scenario.",
        "TIHM: alternative scenario re-runs both methods including the review window.",
        "RESILIENT: screening is based on step-hour and HR-hour coverage, NOT validated wear.",
        "Each population threshold is re-calibrated from EARLY eligible days.",
        "Late-day comparisons are descriptive; no verified inactivity-event labels exist.",
        "",
    ]
    for name in ("TIHM", "RESILIENT", "TIHM_window_included_sensitivity"):
        s = results[name]
        lines += [f"{name}:",
                  f"  participants in comparison: {s['participants_in_comparison']}",
                  f"  early calibration days: {s['early_calibration_days']}",
                  f"  late compared days: {s['late_comparison_days']}",
                  f"  population threshold: {s['population_cutoff']:.2f}",
                  f"  personalized low-activity review flags: {s['personal_flags']}",
                  f"  population low-activity review flags: {s['population_flags']}",
                  f"  agreement counts: {s['categories']}", ""]
    lines += ["NEXT: Inspect reproducibility and cohort changes. Then design",
              "independently specified injected-anomaly experiments and, separately,",
              "an app-level check-in simulation. Do not claim clinical accuracy."]
    (OUT / "step9_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nOutputs: {OUT}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError) as exc:
        sys.exit(f"Analysis halted: {exc}")
