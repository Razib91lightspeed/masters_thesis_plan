#!/usr/bin/env python3
"""PokeMe thesis Step 11: offline-only check-in state-machine simulation.

Reads existing Step 10 replay JSONL (or --input pointing to Step 9 replay).
For each historical record, runs a separate, deterministic simulated session.
No network calls, real contact details, real reminders, or notifications.
All times are simulated minutes; historical dataset dates are NOT event times.

From the thesis root:
    python thesis_step11_pokeme_checkin_sim.py --self-test
    python thesis_step11_pokeme_checkin_sim.py

Only standard-library modules are needed. Source files are read-only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import unittest


SCHEMA = "pokeme.research-replay.v1"
LOW_STATES = {"LOW_ACTIVITY_OBSERVATION_REVIEW_ONLY", "RECORDED_ACTIVITY_REVIEW"}
MISSING_STATES = {"INSUFFICIENT_OR_UNVERIFIED_DATA", "INSUFFICIENT_PERSONAL_BASELINE"}
NORMAL_STATES = {"NO_LOW_ACTIVITY_DEVIATION", "NORMAL_ACTIVITY_OBSERVATION"}
VALID_ACTIONS = {"OFFLINE_REVIEW_ONLY", "NO_AUTOMATED_INACTIVITY_CONCLUSION"}


class State(str, Enum):
    MONITORING = "MONITORING"
    CHECK_IN_PENDING = "CHECK_IN_PENDING"
    CHECK_IN_ACKNOWLEDGED = "CHECK_IN_ACKNOWLEDGED"
    FOLLOW_UP_REVIEW = "FOLLOW_UP_REVIEW_ONLY"
    SENSOR_CHECK_REQUIRED = "SENSOR_CHECK_REQUIRED"


@dataclass
class CheckInMachine:
    """One isolated simulated episode, not a medical assessment."""

    timeout_minutes: int = 30
    state: State = State.MONITORING
    deadline_minute: int | None = None

    def observe(self, analysis_status: str, now_minute: int = 0) -> str:
        if self.state != State.MONITORING:
            raise ValueError("An episode accepts only one initial observation")
        if now_minute < 0:
            raise ValueError("Simulation time cannot be negative")
        if analysis_status in MISSING_STATES:
            self.state = State.SENSOR_CHECK_REQUIRED
            return "SENSOR_DATA_CHECK_ONLY"
        if analysis_status in NORMAL_STATES:
            return "NO_CHECK_IN"
        if analysis_status in LOW_STATES:
            self.state = State.CHECK_IN_PENDING
            self.deadline_minute = now_minute + self.timeout_minutes
            return "DISPLAY_SIMULATED_CHECK_IN"
        raise ValueError(f"Unknown analysis_status: {analysis_status!r}")

    def acknowledge(self, now_minute: int) -> str:
        if self.state != State.CHECK_IN_PENDING:
            return "NO_PENDING_CHECK_IN"
        if now_minute >= self.deadline_minute:
            self.state = State.FOLLOW_UP_REVIEW
            return "LATE_RESPONSE_NOT_COUNTED_AS_ON_TIME"
        self.state = State.CHECK_IN_ACKNOWLEDGED
        return "USER_CONFIRMED_OK_IN_SIMULATION"

    def advance(self, now_minute: int) -> str:
        if self.state == State.CHECK_IN_PENDING and now_minute >= self.deadline_minute:
            self.state = State.FOLLOW_UP_REVIEW
            return "UNANSWERED_REVIEW_ONLY"
        return "NO_CHANGE"


class CheckInTests(unittest.TestCase):
    def test_normal(self):
        m = CheckInMachine()
        self.assertEqual(m.observe("NO_LOW_ACTIVITY_DEVIATION"), "NO_CHECK_IN")
        self.assertEqual(m.state, State.MONITORING)

    def test_missing_data_never_requests_checkin(self):
        m = CheckInMachine()
        self.assertEqual(m.observe("INSUFFICIENT_OR_UNVERIFIED_DATA"), "SENSOR_DATA_CHECK_ONLY")
        self.assertEqual(m.advance(1000), "NO_CHANGE")
        self.assertEqual(m.state, State.SENSOR_CHECK_REQUIRED)

    def test_acknowledgement_before_deadline(self):
        m = CheckInMachine(timeout_minutes=30)
        self.assertEqual(m.observe("LOW_ACTIVITY_OBSERVATION_REVIEW_ONLY"), "DISPLAY_SIMULATED_CHECK_IN")
        self.assertEqual(m.acknowledge(10), "USER_CONFIRMED_OK_IN_SIMULATION")
        self.assertEqual(m.advance(31), "NO_CHANGE")
        self.assertEqual(m.state, State.CHECK_IN_ACKNOWLEDGED)

    def test_unanswered_is_not_emergency(self):
        m = CheckInMachine(timeout_minutes=30)
        m.observe("LOW_ACTIVITY_OBSERVATION_REVIEW_ONLY")
        self.assertEqual(m.advance(30), "UNANSWERED_REVIEW_ONLY")
        self.assertEqual(m.state, State.FOLLOW_UP_REVIEW)

    def test_late_acknowledgement_not_on_time(self):
        m = CheckInMachine(timeout_minutes=30)
        m.observe("LOW_ACTIVITY_OBSERVATION_REVIEW_ONLY")
        self.assertEqual(m.acknowledge(30), "LATE_RESPONSE_NOT_COUNTED_AS_ON_TIME")
        self.assertEqual(m.state, State.FOLLOW_UP_REVIEW)

    def test_invalid_status_fails_closed(self):
        m = CheckInMachine()
        with self.assertRaises(ValueError):
            m.observe("EMERGENCY")

    def test_input_rejects_live_notifications(self):
        with self.assertRaises(ValueError):
            validate_record({"schema_version": SCHEMA, "analysis_status": "NO_LOW_ACTIVITY_DEVIATION",
                             "notification_sent": True, "action": "OFFLINE_REVIEW_ONLY"}, 1)


def validate_record(obj: dict, line_number: int) -> None:
    if not isinstance(obj, dict):
        raise ValueError(f"Line {line_number}: expected JSON object")
    if obj.get("schema_version") != SCHEMA:
        raise ValueError(f"Line {line_number}: unsupported replay schema")
    if obj.get("notification_sent") is not False:
        raise ValueError(f"Line {line_number}: only records with notification_sent=false are supported")
    if obj.get("emergency_confirmed", None) is not None:
        raise ValueError(f"Line {line_number}: emergency outcomes are prohibited in this offline demonstration")
    if obj.get("action") not in VALID_ACTIONS:
        raise ValueError(f"Line {line_number}: only offline/no-action replay records are supported")
    if obj.get("analysis_status") not in LOW_STATES | MISSING_STATES | NORMAL_STATES:
        raise ValueError(f"Line {line_number}: unrecognized analysis status")
    if not obj.get("source") or not obj.get("date"):
        raise ValueError(f"Line {line_number}: source/date is required")


def anonymize(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Replay file not found: {path}\nRun Step 10 or supply --input explicitly.")
    records = []
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Line {number}: invalid JSON") from error
            validate_record(item, number)
            records.append(item)
    if not records:
        raise ValueError("Replay has no records")
    return records


def simulate(records: list[dict], timeout_minutes: int) -> tuple[list[dict], list[dict]]:
    events: list[dict] = []
    cases: list[dict] = []
    low_number = 0

    for n, item in enumerate(records, start=1):
        machine = CheckInMachine(timeout_minutes=timeout_minutes)
        status = item["analysis_status"]
        source = str(item["source"])
        event_date = str(item["date"])
        pseudo_id = anonymize(source + ":" + str(item.get("participant_id", "not_provided")))
        episode_id = f"demo-{n:03d}"

        def log(now: int, kind: str, action: str) -> None:
            events.append({
                "episode_id": episode_id,
                "simulated_minute": now,
                "event_kind": kind,
                "state_after": machine.state.value,
                "local_action_only": action,
                "notification_sent": False,
            })

        action = machine.observe(status, now_minute=0)
        log(0, "HISTORICAL_DAILY_REPLAY_INPUT", action)
        response = "NOT_APPLICABLE"
        if status in LOW_STATES:
            # Use two deliberately scripted outcomes, NOT observed patient responses.
            low_number += 1
            if low_number % 2 == 1:
                response = "SCRIPTED_IM_OK"
                action = machine.acknowledge(10)
                log(10, "SIMULATED_USER_PRESSED_IM_OK", action)
            else:
                response = "SCRIPTED_NO_RESPONSE"
                action = machine.advance(timeout_minutes)
                log(timeout_minutes, "SIMULATED_CHECK_IN_DEADLINE", action)

        cases.append({
            "episode_id": episode_id,
            "source": source,
            "historical_date": event_date,
            "participant_pseudonym": pseudo_id,
            "input_was_simulated": bool(item.get("simulation", False)),
            "analysis_status": status,
            "simulated_response": response,
            "final_state": machine.state.value,
            "notification_sent": False,
            "emergency_confirmed": "NOT_EVALUATED",
        })
    return cases, events


def main(root: Path, input_file: Path | None, output_dir: Path | None, timeout_minutes: int) -> None:
    if timeout_minutes < 1:
        raise ValueError("--timeout-minutes must be at least one")
    default_input = (root / "thesis_step10_counterfactual_eval" / "pokeme_simulated_replay_v1.jsonl")
    source_path = input_file or default_input
    out = output_dir or (root / "thesis_step11_offline_checkin")
    records = load_jsonl(source_path)
    cases, events = simulate(records, timeout_minutes)
    out.mkdir(parents=True, exist_ok=True)

    with (out / "episode_outcomes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    with (out / "offline_event_log.jsonl").open("w", encoding="utf-8") as file:
        for event in events:
            file.write(json.dumps(event, sort_keys=True) + "\n")

    state_counts = Counter(row["final_state"] for row in cases)
    status_counts = Counter(row["analysis_status"] for row in cases)
    lines = [
        "STEP 11 — POKEME OFFLINE CHECK-IN STATE MACHINE (SOFTWARE DEMONSTRATION)",
        f"Replay records: {len(records)}; input: {source_path}",
        f"Simulated timeout: {timeout_minutes} minutes; NO REAL NOTIFICATIONS",
        "Independent simulated session per input record; all response actions are scripted.",
        "No emergency classification, clinical label, or continuous physical sensor monitoring.",
        "Dates in datasets are historical daily bins, not check-in times.",
        "", "Input status counts:",
    ]
    lines += [f"  {key}: {value}" for key, value in sorted(status_counts.items())]
    lines += ["", "Final simulated state counts:"]
    lines += [f"  {key}: {value}" for key, value in sorted(state_counts.items())]
    lines += [
        "", "Interpretation:",
        "- A low-activity flag triggers a *simulated* check-in prompt.",
        "- An unanswered check-in ends in FOLLOW_UP_REVIEW_ONLY, never a medical/emergency decision.",
        "- Missing observations lead to SENSOR_CHECK_REQUIRED, not inactivity detection.",
        "- This does not test real delivery, user interaction, network reliability, or response latency.",
    ]
    result = "\n".join(lines) + "\n"
    (out / "step11_summary.txt").write_text(result, encoding="utf-8")
    print(result)
    print(f"Results written to: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--input", type=Path, help="Optional existing Step 9 or Step 10 offline replay JSONL")
    parser.add_argument("--output", type=Path, help="Optional output folder")
    parser.add_argument("--timeout-minutes", type=int, default=30)
    parser.add_argument("--self-test", action="store_true", help="Run deterministic state-machine checks and exit")
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(CheckInTests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)
    try:
        main(args.root.expanduser().resolve(),
             args.input.expanduser().resolve() if args.input else None,
             args.output.expanduser().resolve() if args.output else None,
             args.timeout_minutes)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"Step 11 halted: {error}") from error
