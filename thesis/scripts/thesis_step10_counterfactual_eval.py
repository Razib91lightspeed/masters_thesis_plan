#!/usr/bin/env python3
"""Step 10: controlled, counterfactual activity-drop evaluation for PokeMe thesis.

Reads Step 9's two held-out comparison files, freezes their earlier-derived
personal medians and population cutoffs, and applies *independently specified*
25%, 50%, 75%, and 90% reductions to individual held-out days that neither
method originally flagged. Each modification is evaluated in isolation;
original data and historical references are NOT modified.

This evaluates detection of an injected daily-activity reduction, not detection
of real inactivity, illness, or emergencies. No real notifications are sent.

Run from the thesis folder:
    conda activate ml
    python thesis_step10_counterfactual_eval.py

Optional for testing: --root /path/to/thesis
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DROPS = (0.25, 0.50, 0.75, 0.90)  # fraction REMOVED, not fraction remaining
EXPECTED_VERSION = "pokeme-thesis-protocol-v1.0-candidate"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checked_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing: {path}\nRun thesis_step9_protocol_v1.py first.")
    return path


def bool_series(s: pd.Series) -> pd.Series:
    return s.astype("string").str.lower().isin(["true", "1", "yes"])


def validate_recordings(root: Path, manifest: dict) -> None:
    """Detect any original input changing after the Step 9 protocol was made."""
    for name, old_hash in manifest.get("input_sha256", {}).items():
        path = checked_file(root / name)
        if digest(path) != old_hash:
            raise ValueError(f"Input changed since Step 9: {name}\n"
                             "Re-run Step 9 before Step 10.")


def load_comparison(folder: Path, dataset: str, manifest: dict) -> pd.DataFrame:
    path = checked_file(folder / f"{dataset.lower()}_heldout_comparison.csv")
    d = pd.read_csv(path, dtype={"participant_id": "string"})
    required = {"participant_id", "date", "recorded_value", "prior_median",
                "reference_days", "population_cutoff", "personal_flag",
                "population_flag", "candidate_ok", "category"}
    if missing := required - set(d.columns):
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    for col in ("recorded_value", "prior_median", "reference_days", "population_cutoff"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    for col in ("personal_flag", "population_flag", "candidate_ok"):
        d[col] = bool_series(d[col])
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if d["date"].isna().any() or d["participant_id"].isna().any():
        raise ValueError(f"{dataset}: invalid participant or date in comparison")
    if d.duplicated(["participant_id", "date"]).any():
        raise ValueError(f"{dataset}: duplicate participant/date rows")
    if len(d) != manifest["results"][dataset]["late_comparison_days"]:
        raise ValueError(f"{dataset}: held-out count differs from Step 9 manifest")
    if int(d["personal_flag"].sum()) != manifest["results"][dataset]["personal_flags"]:
        raise ValueError(f"{dataset}: personal flags do not match Step 9 manifest")
    if int(d["population_flag"].sum()) != manifest["results"][dataset]["population_flags"]:
        raise ValueError(f"{dataset}: population flags do not match Step 9 manifest")
    d["dataset"] = dataset
    return d


def evaluate_injection(d: pd.DataFrame, personal_ratio_cutoff: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    # "Neither" is chosen deliberately so *new* flags can be attributed to an
    # injected reduction; this subset is not a sample of clinically normal days.
    candidates = d.loc[
        (d["category"] == "neither") &
        (~d["personal_flag"]) & (~d["population_flag"]) &
        d["candidate_ok"] &
        d["recorded_value"].ge(0) &
        d["prior_median"].gt(0) &
        d["population_cutoff"].notna()
    ].copy()
    if candidates.empty:
        raise ValueError(f"{d['dataset'].iloc[0]}: no eligible, unflagged days for experiments")

    frames = []
    for drop in DROPS:
        x = candidates[["dataset", "participant_id", "date", "recorded_value",
                        "prior_median", "population_cutoff"]].copy()
        x = x.rename(columns={"recorded_value": "original_recorded_activity"})
        x["synthetic_reduction_fraction"] = drop
        # Both datasets report integer event counts / steps; keep modified values integers.
        x["modified_recorded_activity"] = np.floor(
            x["original_recorded_activity"] * (1.0 - drop)
        ).astype("int64")
        x["personal_flag_after_injection"] = (
            x["modified_recorded_activity"] / x["prior_median"] <= personal_ratio_cutoff
        )
        x["population_flag_after_injection"] = (
            x["modified_recorded_activity"] <= x["population_cutoff"]
        )
        x["is_simulated"] = True
        x["simulation_type"] = "REDUCED_RECORDED_DAILY_ACTIVITY"
        x["medical_emergency_ground_truth"] = "UNAVAILABLE"
        frames.append(x)
    modified = pd.concat(frames, ignore_index=True)

    summary = []
    for (dataset, drop), g in modified.groupby(
        ["dataset", "synthetic_reduction_fraction"], sort=True
    ):
        individual = g.groupby("participant_id")[[
            "personal_flag_after_injection", "population_flag_after_injection"
        ]].mean()
        summary.append({
            "dataset": dataset,
            "synthetic_reduction_pct": int(round(drop * 100)),
            "eligible_originally_unflagged_days": len(g),
            "participants": g["participant_id"].nunique(),
            "personal_new_flags": int(g["personal_flag_after_injection"].sum()),
            "population_new_flags": int(g["population_flag_after_injection"].sum()),
            "personal_injected_detection_fraction": float(g["personal_flag_after_injection"].mean()),
            "population_injected_detection_fraction": float(g["population_flag_after_injection"].mean()),
            "personal_mean_participant_detection_fraction": float(
                individual["personal_flag_after_injection"].mean()),
            "population_mean_participant_detection_fraction": float(
                individual["population_flag_after_injection"].mean()),
        })
    return modified, pd.DataFrame(summary)


def guarded_activity_decision(value, prior_median, population_cutoff,
                              candidate_ok, personal_ratio_cutoff):
    """Shared, minimal experimental policy for a day-level observation.

    This is not a clinical triage policy. When data are missing, do not
    issue a low-activity decision from either threshold.
    """
    if not candidate_ok or pd.isna(value):
        return "INSUFFICIENT_OR_UNVERIFIED_DATA", False, False
    if pd.isna(prior_median) or prior_median <= 0 or pd.isna(population_cutoff):
        return "INSUFFICIENT_PERSONAL_BASELINE", False, False
    personal = bool(value / prior_median <= personal_ratio_cutoff)
    population = bool(value <= population_cutoff)
    return "RECORDED_ACTIVITY_REVIEW" if (personal or population) else "NO_LOW_ACTIVITY_DEVIATION", personal, population


def simulated_dropout_check(comparison: pd.DataFrame, personal_ratio_cutoff: float) -> pd.DataFrame:
    """Actually execute the guard rule on synthetic missing-observation inputs."""
    examples = (comparison.loc[comparison["category"] == "neither"]
                .sort_values(["participant_id", "date"])
                .groupby("participant_id", sort=True).head(1).head(12))
    records = []
    for r in examples.itertuples(index=False):
        status, personal, population = guarded_activity_decision(
            value=None, prior_median=r.prior_median,
            population_cutoff=r.population_cutoff,
            candidate_ok=False, personal_ratio_cutoff=personal_ratio_cutoff
        )
        if status != "INSUFFICIENT_OR_UNVERIFIED_DATA" or personal or population:
            raise AssertionError("Missing sensor observation was misclassified")
        records.append({
            "dataset": r.dataset,
            "participant_id": r.participant_id,
            "date": r.date.date().isoformat(),
            "simulation_type": "MISSING_SENSOR_OBSERVATION",
            "observed_activity": None,
            "quality_status": status,
            "personal_flag": personal,
            "population_flag": population,
            "check_in_action": "NO_AUTOMATED_INACTIVITY_CONCLUSION",
            "notification_sent": False,
        })
    return pd.DataFrame(records)


def save_replay(modified: pd.DataFrame, dropouts: pd.DataFrame, output: Path) -> int:
    """Small, explicitly simulated JSONL sample; no real person/contact details."""
    output_path = output / "pokeme_simulated_replay_v1.jsonl"
    examples = (modified[modified["synthetic_reduction_fraction"] == 0.90]
                .sort_values(["dataset", "participant_id", "date"])
                .groupby("dataset", sort=True).head(8))
    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for r in examples.itertuples(index=False):
            payload = {
                "schema_version": "pokeme.research-replay.v1",
                "simulation": True,
                "simulation_type": "REDUCED_RECORDED_DAILY_ACTIVITY",
                "source": r.dataset,
                "participant_id": str(r.participant_id),
                "date": r.date.date().isoformat(),
                "original_observation": float(r.original_recorded_activity),
                "modified_observation": int(r.modified_recorded_activity),
                "unit": "home_motion_events_per_day" if r.dataset == "TIHM" else "watch_steps_per_UTC_day",
                "analysis_status": (
                    "LOW_ACTIVITY_OBSERVATION_REVIEW_ONLY"
                    if (r.personal_flag_after_injection or r.population_flag_after_injection)
                    else "NO_LOW_ACTIVITY_DEVIATION"
                ),
                "personal_flag": bool(r.personal_flag_after_injection),
                "population_flag": bool(r.population_flag_after_injection),
                "action": "OFFLINE_REVIEW_ONLY",
                "emergency_confirmed": None,
                "notification_sent": False,
            }
            f.write(json.dumps(payload) + "\n")
            count += 1
        for r in dropouts.head(4).itertuples(index=False):
            payload = {
                "schema_version": "pokeme.research-replay.v1",
                "simulation": True,
                "simulation_type": "MISSING_SENSOR_OBSERVATION",
                "source": r.dataset,
                "participant_id": str(r.participant_id),
                "date": r.date,
                "analysis_status": "INSUFFICIENT_OR_UNVERIFIED_DATA",
                "action": "NO_AUTOMATED_INACTIVITY_CONCLUSION",
                "emergency_confirmed": None,
                "notification_sent": False,
            }
            f.write(json.dumps(payload) + "\n")
            count += 1
    return count


def create_plots(summary: pd.DataFrame, out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping PNG plots")
        return
    for dataset, g in summary.groupby("dataset"):
        g = g.sort_values("synthetic_reduction_pct")
        xs = np.arange(len(g))
        width = 0.38
        fig, ax = plt.subplots(figsize=(8, 4.7))
        ax.bar(xs - width / 2, 100 * g["personal_injected_detection_fraction"],
               width, label="Personalized threshold")
        ax.bar(xs + width / 2, 100 * g["population_injected_detection_fraction"],
               width, label="Population-wide threshold")
        ax.set_xticks(xs, [f"{v}%" for v in g["synthetic_reduction_pct"]])
        ax.set_ylim(0, 105)
        ax.set_ylabel("Modified days flagged (%)")
        ax.set_xlabel("Injected reduction in recorded daily activity")
        ax.set_title(f"{dataset}: Controlled activity reductions (not real emergencies)")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / f"{dataset.lower()}_injection_detection.png", dpi=160)
        plt.close(fig)


def main(root: Path) -> None:
    step9 = root / "thesis_step9_protocol_v1"
    manifest_path = checked_file(step9 / "protocol_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != EXPECTED_VERSION:
        raise ValueError("Unexpected Step 9 protocol version. Check compatibility.")
    validate_recordings(root, manifest)
    personal_cut = float(manifest["settings"]["personal_ratio_cutoff"])

    out = root / "thesis_step10_counterfactual_eval"
    out.mkdir(exist_ok=True)
    interventions, summaries, dropouts = [], [], []
    input_digests = {"thesis_step9_protocol_v1/protocol_manifest.json": digest(manifest_path)}
    for dataset in ("TIHM", "RESILIENT"):
        input_name = f"{dataset.lower()}_heldout_comparison.csv"
        input_path = step9 / input_name
        input_digests[f"thesis_step9_protocol_v1/{input_name}"] = digest(checked_file(input_path))
        d = load_comparison(step9, dataset, manifest)
        inject, summary = evaluate_injection(d, personal_cut)
        interventions.append(inject)
        summaries.append(summary)
        dropouts.append(simulated_dropout_check(d, personal_cut))

    interventions = pd.concat(interventions, ignore_index=True)
    summaries = pd.concat(summaries, ignore_index=True)
    dropouts = pd.concat(dropouts, ignore_index=True)
    interventions["date"] = interventions["date"].dt.date.astype(str)
    interventions.to_csv(out / "injected_activity_results.csv", index=False)
    summaries.to_csv(out / "injected_activity_summary.csv", index=False)
    dropouts.to_csv(out / "simulated_sensor_dropout_checks.csv", index=False)

    # Replay needs timestamp type, so restore it only for the in-memory sample.
    interventions["date"] = pd.to_datetime(interventions["date"])
    n_replay = save_replay(interventions, dropouts, out)
    create_plots(summaries, out)
    method = {
        "experiment": "counterfactual isolated reductions to originally unflagged held-out daily activity",
        "version": "pokeme-thesis-simulation-v1",
        "input_sha256": input_digests,
        "source_protocol": EXPECTED_VERSION,
        "drop_fractions": list(DROPS),
        "selection": "only held-out days originally flagged by neither threshold, with usable personal baseline",
        "injection": "floor(original recorded daily activity * (1 - reduction_fraction))",
        "history_policy": "prior personal medians and population cutoffs remain frozen; no altered value enters the history",
        "metrics": "fraction of deliberately modified days flagged; descriptive, not clinical sensitivity or specificity",
        "limitations": [
            "Simulated changes to daily event/step totals are not confirmed within-day inactivity episodes.",
            "Originally unflagged days are not verified clinically normal days.",
            "Method operating points were chosen differently and are not matched for alert burden.",
            "Repeated days belong to the same participants; participant-macro rates are supplied.",
            "No true emergency labels, medical accuracy, or real alert testing.",
            "A simulated missing observation is passed through a guard function; this is a software check, not validation of physical sensor failures.",
        ],
    }
    (out / "simulation_manifest.json").write_text(
        json.dumps(method, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "STEP 10 — CONTROLLED INJECTED ACTIVITY REDUCTIONS (SIMULATED, NOT CLINICAL VALIDATION)",
        "Frozen Step 9 comparisons; earlier personal baselines and population cutoffs are not retrained.",
        "Baseline selection: only held-out days originally flagged by NEITHER method.",
        "An injection modifies a day's recorded event/step total, not a medical event.",
        "A clean/unmodified day is NOT ground-truth proof of health or safety.",
        "Methods have different initial thresholds; do not infer which is clinically superior.",
        "", "Injection-detection results:",
    ]
    for row in summaries.itertuples(index=False):
        lines.append(
            f"  {row.dataset}: {row.synthetic_reduction_pct}% reduction; "
            f"{row.eligible_originally_unflagged_days} days, {row.participants} people; "
            f"personal {row.personal_new_flags} "
            f"({row.personal_injected_detection_fraction:.1%}), "
            f"population {row.population_new_flags} "
            f"({row.population_injected_detection_fraction:.1%}); "
            f"person-macro {row.personal_mean_participant_detection_fraction:.1%}/"
            f"{row.population_mean_participant_detection_fraction:.1%}"
        )
    lines.extend([
        "", f"Simulated missing-data guard checks: {len(dropouts)} (all classified as insufficient data).",
        f"PokeMe simulation-only replay rows: {n_replay} (no notifications).",
        "The simulated detection percentages are NOT sensitivity for real emergencies.",
        "Next: review methodological validity, then test an offline PokeMe check-in state machine.",
    ])
    summary_path = out / "step10_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nOutputs: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Thesis folder containing thesis_step9_protocol_v1/")
    args = parser.parse_args()
    try:
        main(args.root.expanduser().resolve())
    except (ValueError, KeyError, FileNotFoundError) as error:
        raise SystemExit(f"Step 10 halted: {error}") from error
