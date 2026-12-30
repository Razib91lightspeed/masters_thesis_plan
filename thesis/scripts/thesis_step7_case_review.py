#!/usr/bin/env python3
"""Step 7: inspect disagreement and low-activity cases from Step 6.

Produces a reproducible, stratified *review sample* and context plots.
It does NOT label any observation as true inactivity, medical risk, or an emergency.
Does not write to or alter source CSVs and does not send notifications.

Run from the thesis project root:
    conda activate ml
    python thesis_step7_case_review.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
COMP = ROOT / 'thesis_step6_comparison' / 'step6_heldout_day_comparison.csv'
SCORES = ROOT / 'thesis_step5_pilot'
OUT = ROOT / 'thesis_step7_case_review'
FIGS = OUT / 'case_plots'
RNG = np.random.default_rng(20261223)
CATEGORIES = ('both', 'personal_only', 'population_only', 'neither')
SAMPLE_PER_CATEGORY = 8
PLOTS_PER_CATEGORY = 1
CONTEXT_DAYS = 7

SOURCE = {
    'TIHM': ('patient_id', 'tihm_daily_pilot_scores.csv', 'Home-motion sensor events/day'),
    'RESILIENT': ('participant_folder', 'resilient_daily_pilot_scores.csv', 'Steps per UTC day'),
}


def require_csv(path):
    if not path.is_file():
        sys.exit(f'Missing file: {path}\nRun thesis_step5_pilot.py and thesis_step6_compare.py first.')
    return path


def main():
    compare = pd.read_csv(require_csv(COMP), dtype={'patient_id': 'string', 'participant_folder': 'string'})
    must = {'dataset', 'date', 'comparison', 'recorded_value', 'historical_median',
            'personal_ratio', 'personal_flag', 'population_flag'}
    if not must.issubset(compare.columns):
        sys.exit(f'Step 6 comparison is missing: {sorted(must - set(compare.columns))}')
    if not set(compare['dataset'].unique()).issubset(SOURCE):
        sys.exit('Unexpected dataset identifier in Step 6 comparison.')

    compare['date'] = pd.to_datetime(compare['date'], errors='coerce')
    if compare['date'].isna().any():
        sys.exit('Invalid date(s) in Step 6 comparison; please inspect.')
    OUT.mkdir(exist_ok=True)
    FIGS.mkdir(exist_ok=True)

    samples, summary = [], [
        'STEP 7 — STRATIFIED CASE REVIEW; NO GROUND-TRUTH CLINICAL LABELS',
        'Based on held-out days from Step 6. Sample selection is reproducible.',
        'A review flag is a recorded activity deviation, not a medical emergency.',
        'The sample deliberately includes disagreements and unflagged controls.',
        'Human review should focus on recording consistency, not diagnosing participants.',
        '',
    ]

    for ds, (id_col, score_file, ylabel) in SOURCE.items():
        d = compare[compare['dataset'].eq(ds)].copy()
        if id_col not in d.columns:
            sys.exit(f'{ds}: required participant ID column {id_col!r} missing.')
        if d[id_col].isna().any() or d.duplicated([id_col, 'date']).any():
            sys.exit(f'{ds}: missing or duplicate participant/date identifiers.')

        scoring = pd.read_csv(require_csv(SCORES / score_file), dtype={id_col: 'string'})
        scoring['date'] = pd.to_datetime(scoring['date'], errors='coerce')
        if scoring['date'].isna().any():
            sys.exit(f'{ds}: invalid score date(s).')
        if scoring.duplicated([id_col, 'date']).any():
            sys.exit(f'{ds}: duplicated participant/day rows in Step 5 scores.')

        summary.append(f'{ds}: {len(d):,} eligible late days across {d[id_col].nunique()} participants')
        for category in CATEGORIES:
            subset = d[d['comparison'].eq(category)].copy()
            n = min(SAMPLE_PER_CATEGORY, len(subset))
            summary.append(f'  {category:15} total={len(subset):5}   sampled={n:2}')
            if n == 0:
                continue

            # Random stratified sample (not chosen only for extreme values).
            positions = RNG.choice(len(subset), size=n, replace=False)
            chosen = subset.iloc[positions].sort_values([id_col, 'date'])
            for _, row in chosen.iterrows():
                person, date = str(row[id_col]), row['date']
                nearby = scoring[
                    scoring[id_col].eq(person) &
                    scoring['date'].between(date - pd.Timedelta(days=CONTEXT_DAYS),
                                            date + pd.Timedelta(days=CONTEXT_DAYS))
                ].sort_values('date')
                prev = nearby[nearby['date'].lt(date)]
                following = nearby[nearby['date'].gt(date)]
                def _last_or_blank(frame, key, end):
                    if frame.empty or key not in frame.columns:
                        return ''
                    val = frame[key].iloc[-1 if end == 'last' else 0]
                    return '' if pd.isna(val) else val

                obs = {
                    'dataset': ds,
                    'participant_id': person,
                    'date': date.date().isoformat(),
                    'comparison': category,
                    'recorded_value': row['recorded_value'],
                    'historical_median': row['historical_median'],
                    'personal_ratio': row['personal_ratio'],
                    'population_threshold': row.get('population_threshold', ''),
                    'previous_observation': _last_or_blank(prev, 'recorded_value', 'last'),
                    'next_observation': _last_or_blank(following, 'recorded_value', 'first'),
                    'reference_days': row.get('reference_days', ''),
                    'distinct_hours_with_events': row.get('distinct_hours_with_events', ''),
                    'recorded_hr_hours_out_of_24': row.get('recorded_hr_hours_out_of_24', ''),
                    'valid_step_hours_raw': row.get('valid_step_hours_raw', ''),
                    'conflicting_step_hours': row.get('conflicting_step_hours', ''),
                    'shared_outage_review': row.get('shared_outage_review', ''),
                    # Intentionally unfilled: never infer a medical label.
                    'sensor_recording_quality_review': '',
                    'possible_explanation': '',
                    'reviewer_notes': '',
                    'clinically_verified_event': 'NOT_AVAILABLE',
                }
                samples.append(obs)

            for _, row in chosen.head(PLOTS_PER_CATEGORY).iterrows():
                person, date = str(row[id_col]), row['date']
                around = scoring[
                    scoring[id_col].eq(person) &
                    scoring['date'].between(date - pd.Timedelta(days=CONTEXT_DAYS),
                                            date + pd.Timedelta(days=CONTEXT_DAYS))
                ].sort_values('date').copy()
                if around.empty:
                    continue
                fig, ax = plt.subplots(figsize=(10.5, 4))
                ax.plot(around['date'], pd.to_numeric(around['recorded_value'], errors='coerce'),
                        marker='o', label='Recorded activity')
                ax.plot(around['date'], pd.to_numeric(around['historical_median'], errors='coerce'),
                        linestyle='--', label='Earlier 21-day personal median')
                ax.axvline(date, linestyle=':', linewidth=1.6, label='Case-review date')
                ax.set_title(f'{ds} · {category} · participant {person} · {date.date()}')
                ax.set_ylabel(ylabel)
                ax.set_xlabel('Observation day')
                ax.grid(alpha=0.25)
                ax.legend(loc='best', fontsize='small')
                fig.autofmt_xdate()
                fig.tight_layout()
                safe_name = f'{ds.lower()}_{category}_{person}_{date.date()}.png'
                fig.savefig(FIGS / safe_name, dpi=150)
                plt.close(fig)
        summary.append('')

    out = pd.DataFrame(samples)
    out = out.sort_values(['dataset', 'comparison', 'date', 'participant_id'])
    out.to_csv(OUT / 'case_review_sheet.csv', index=False)
    (OUT / 'step7_summary.txt').write_text('\n'.join(summary) + '\n', encoding='utf-8')
    (OUT / 'README.txt').write_text(
        'Each row is a *case for quality review*, selected from the Step 6 holdout.\n'
        'Categories: both, personal_only, population_only, neither.\n'
        'Fill reviewer notes about sensor completeness / plausible alternative explanations.\n'
        'Do not mark cases as confirmed emergencies without independent evidence.\n'
        'Plots show daily values and baseline; they cannot establish within-day immobility.\n'
        'No underlying dataset was modified. No notifications were sent.\n', encoding='utf-8'
    )
    print('\n'.join(summary))
    print(f'Wrote {len(out)} review cases to: {OUT / "case_review_sheet.csv"}')
    print(f'Context plots: {FIGS}')
    print('Original datasets remain unchanged. No clinical labels were created.')

if __name__ == '__main__':
    main()
