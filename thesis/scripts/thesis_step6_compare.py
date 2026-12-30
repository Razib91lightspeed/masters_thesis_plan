#!/usr/bin/env python3
"""Step 6: descriptive comparison of activity-review rules for PokeMe thesis.

Reads Step 5 score CSVs; does not modify any original dataset and does not
send notifications. Outputs a TEMPORAL HOLDOUT comparison and threshold
sensitivity. Flags are unvalidated deviations, NOT ground-truth emergencies.

Run from /Users/razibhasan/Desktop/thesis:
    conda activate ml
    python thesis_step6_compare.py

Requirements: pandas, numpy, matplotlib.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SCORES = ROOT / 'thesis_step5_pilot'
OUT = ROOT / 'thesis_step6_comparison'
PERSONAL_RATIOS = [0.10, 0.25, 0.50]  # Illustrative; NOT clinical cutoffs
MAIN_PERSONAL_RATIO = 0.25
GLOBAL_LOWER_QUANTILE = 0.10         # Global reference cut; not a medical cutoff
TRAIN_FRACTION_OF_OBSERVATION_SPAN = 0.60
MIN_TRAIN_VALID_DAYS_PER_PERSON = 7
ELIGIBLE = {'NO_LOW_ACTIVITY_DEVIATION', 'LOW_ACTIVITY_OBSERVATION_REVIEW_ONLY'}

DATASETS = [
    ('TIHM', 'tihm_daily_pilot_scores.csv', 'patient_id', 'home-motion events/day'),
    ('RESILIENT', 'resilient_daily_pilot_scores.csv', 'participant_folder', 'recorded steps/UTC day'),
]


def load(name, filename, person_col):
    f = SCORES / filename
    if not f.exists():
        sys.exit(f'Missing {f}\nRun python thesis_step5_pilot.py first.')
    d = pd.read_csv(f, dtype={person_col: 'string'})
    required = {person_col, 'date', 'status', 'recorded_value', 'historical_median',
                'reference_days'}
    missing = required - set(d.columns)
    if missing:
        sys.exit(f'{filename} is missing columns: {sorted(missing)}')
    d['date'] = pd.to_datetime(d['date'], errors='coerce')
    if d['date'].isna().any():
        sys.exit(f'{filename}: unparseable dates found; stop and inspect before continuing.')
    for c in ('recorded_value', 'historical_median', 'reference_days'):
        d[c] = pd.to_numeric(d[c], errors='coerce')
    if d.duplicated([person_col, 'date']).any():
        sys.exit(f'{filename}: duplicate participant/day pairs; stop and review.')
    unknown_status = set(d['status'].dropna()) - ELIGIBLE - {
        'INSUFFICIENT_PERSONAL_BASELINE', 'INSUFFICIENT_OR_UNVERIFIED_DATA'}
    if unknown_status:
        sys.exit(f'{filename}: unexpected statuses: {sorted(unknown_status)}')
    d['eligible'] = d['status'].isin(ELIGIBLE) & d['recorded_value'].notna() & \
                    d['historical_median'].gt(0) & d['reference_days'].ge(7)
    d['ratio_unrounded'] = d['recorded_value'] / d['historical_median']
    d['dataset'] = name
    # Make the early/late split separately for each participant using their
    # observed date range, including dates for which measurements are uncertain.
    ext = d.groupby(person_col)['date'].agg(['min', 'max'])
    ext['cut_date'] = ext['min'] + (ext['max'] - ext['min']) * TRAIN_FRACTION_OF_OBSERVATION_SPAN
    d = d.join(ext['cut_date'], on=person_col)
    d['period'] = np.where(d['date'] <= d['cut_date'], 'early', 'late')
    return d


def compare_dataset(name, d, person_col, unit):
    early_valid = d.loc[d['eligible'] & d['period'].eq('early')]
    eligible_train_counts = early_valid.groupby(person_col).size()
    eligible_people = eligible_train_counts.loc[
        eligible_train_counts.ge(MIN_TRAIN_VALID_DAYS_PER_PERSON)
    ].index
    training = early_valid.loc[early_valid[person_col].isin(eligible_people)].copy()
    test = d.loc[
        d[person_col].isin(eligible_people) & d['period'].eq('late') & d['eligible']
    ].copy()
    if training.empty or test.empty:
        raise ValueError(f'{name}: insufficient early/late data for comparison')

    global_threshold = float(training['recorded_value'].quantile(GLOBAL_LOWER_QUANTILE))
    test['personal_ratio'] = test['ratio_unrounded']
    test['personal_flag'] = test['personal_ratio'].le(MAIN_PERSONAL_RATIO)
    test['population_flag'] = test['recorded_value'].le(global_threshold)
    test['comparison'] = np.select([
        test['personal_flag'] & test['population_flag'],
        test['personal_flag'] & ~test['population_flag'],
        ~test['personal_flag'] & test['population_flag'],
    ], ['both', 'personal_only', 'population_only'], default='neither')
    test['population_threshold'] = global_threshold
    test['population_threshold_unit'] = unit
    test['date'] = test['date'].dt.date.astype(str)
    test['cut_date'] = test['cut_date'].dt.date.astype(str)

    breakdown = test['comparison'].value_counts()
    counts = {category: int(breakdown.get(category, 0))
              for category in ('both', 'personal_only', 'population_only', 'neither')}
    pcount = int(test['personal_flag'].sum())
    fcount = int(test['population_flag'].sum())
    # Macro per-participant estimates avoid hiding differences in the amount
    # of observation data each individual contributes.
    per_person = test.groupby(person_col).agg(
        assessed_days=('personal_flag', 'size'),
        personalized_flag_rate=('personal_flag', 'mean'),
        population_flag_rate=('population_flag', 'mean'),
    ).reset_index()
    per_person.insert(0, 'dataset', name)
    macro_personal = float(per_person['personalized_flag_rate'].mean())
    macro_pop = float(per_person['population_flag_rate'].mean())

    sensitivity = []
    for ratio in PERSONAL_RATIOS:
        flags = test['personal_ratio'].le(ratio)
        rates = test.assign(flag=flags).groupby(person_col)['flag'].mean()
        sensitivity.append({
            'dataset': name,
            'personal_ratio_cutoff': ratio,
            'test_participant_days': len(test),
            'flagged_test_days': int(flags.sum()),
            'flag_fraction_of_test_days': round(float(flags.mean()), 5),
            'average_person_flag_fraction': round(float(rates.mean()), 5),
            'people_with_at_least_one_flag': int(test.loc[flags, person_col].nunique()),
        })

    # Review a few dates of each type, retaining measurement-availability columns.
    review = []
    for category in ('personal_only', 'population_only', 'both'):
        part = test.loc[test['comparison'].eq(category)].copy()
        if category == 'population_only':
            part = part.sort_values('recorded_value')
        else:
            part = part.sort_values('personal_ratio')
        review.append(part.head(12))
    examples = pd.concat(review, ignore_index=True)
    keycols = [person_col, 'date', 'recorded_value', 'historical_median',
               'reference_days', 'personal_ratio', 'comparison',
               'population_threshold', 'population_threshold_unit']
    extra = [c for c in ('distinct_hours_with_events', 'shared_outage_review',
                         'recorded_hr_hours_out_of_24', 'valid_step_hours_raw',
                         'conflicting_step_hours') if c in examples.columns]
    examples = examples[keycols + extra].copy()
    examples.insert(0, 'dataset', name)

    lines = [
        f'{name}:',
        f'  Original assessed days: {len(d):,}; participants: {d[person_col].nunique()}',
        f'  Eligible days (any period): {int(d["eligible"].sum()):,}',
        f'  Participants with >= {MIN_TRAIN_VALID_DAYS_PER_PERSON} eligible early days: {len(eligible_people)}',
        f'  Early eligible days used to set population threshold: {len(training):,}',
        f'  Held-out late eligible days compared: {len(test):,} across {test[person_col].nunique()} participants',
        f'  Population-wide low-activity threshold: <= {global_threshold:,.2f} {unit}',
        f'    (10th percentile of eligible EARLY observations, pooled across eligible participants)',
        f'  Personalized cutoff: <= {MAIN_PERSONAL_RATIO:.0%} of each person\'s preceding 21-day median',
        f'  Personalized review flags: {pcount:,} ({pcount/len(test):.1%} of compared days)',
        f'  Population-wide review flags: {fcount:,} ({fcount/len(test):.1%} of compared days)',
        f'  Agreement categories: {counts}',
        f'  Average participant-level flag fraction: personal {macro_personal:.1%}; population {macro_pop:.1%}',
    ]
    return test, per_person, sensitivity, examples, lines


def main():
    OUT.mkdir(exist_ok=True)
    all_sensitivity, all_examples, all_test, all_people = [], [], [], []
    lines = [
        'THESIS STEP 6 — DESCRIPTIVE REVIEW-RULE COMPARISON (NOT CLINICAL VALIDATION)',
        'Data: Step 5 day-level scores. No diagnosed inactivity events or verified emergencies.',
        'Only day-level observations with a usable prior personal baseline are compared.',
        'Each person is split at 60% of their observed calendar span: early part for calibration; late part for comparison.',
        'The population cutoff is learned from early eligible readings, then held constant on late readings.',
        'Personal cutoffs use only preceding reference days (computed by Step 5).',
        'The two methods are compared on IDENTICAL late eligible participant-days.',
        'This is descriptive agreement and sensitivity analysis; it does not estimate accuracy or false alarms.',
        '',
    ]
    for name, file, person_col, unit in DATASETS:
        data = load(name, file, person_col)
        test, ppl, sens, examples, summary = compare_dataset(name, data, person_col, unit)
        all_test.append(test)
        all_people.append(ppl.rename(columns={person_col: 'participant_id'}))
        all_sensitivity += sens
        all_examples.append(examples.rename(columns={person_col: 'participant_id'}))
        lines.extend(summary + [''])

    # Combine only comparable OUTPUT SCHEMA, not the measurements across datasets.
    pd.concat(all_test, ignore_index=True).to_csv(OUT / 'step6_heldout_day_comparison.csv', index=False)
    pd.concat(all_people, ignore_index=True).to_csv(OUT / 'step6_participant_flag_rates.csv', index=False)
    pd.DataFrame(all_sensitivity).to_csv(OUT / 'step6_threshold_sensitivity.csv', index=False)
    pd.concat(all_examples, ignore_index=True).to_csv(OUT / 'step6_review_examples.csv', index=False)

    sens = pd.DataFrame(all_sensitivity)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(PERSONAL_RATIOS))
    barw = .35
    for i, name in enumerate(('TIHM', 'RESILIENT')):
        vals = sens.loc[sens['dataset'].eq(name), 'flag_fraction_of_test_days'].to_numpy() * 100
        ax.bar(x + (i - 0.5) * barw, vals, width=barw, label=name)
    ax.set_xticks(x, ['10%', '25%', '50%'])
    ax.set_xlabel('Personal activity ratio threshold (illustrative)')
    ax.set_ylabel('Flagged fraction of held-out eligible days (%)')
    ax.set_title('Sensitivity to personalized review threshold')
    ax.legend()
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(OUT / 'step6_threshold_sensitivity.png', dpi=150)
    plt.close(fig)

    lines += [
        'INTERPRETATION / CAUTIONS:',
        '- TIHM home-motion event counts do not directly measure the participant\'s movement.',
        '- RESILIENT daily steps are UTC-binned; 24 hourly records do not verify watch wear.',
        '- An activity flag is not an independently verified inactivity event or emergency.',
        '- Shared failures and missing signals can distort normal-activity estimates.',
        '- Longer-followed individuals contribute more day-level observations; review macro rates too.',
        '- Treat thresholds (10%, 25%, 50%, pooled 10th percentile) as exploratory design choices.',
        '- No models are trained and no real messages, check-ins, or alerts are sent.',
        '',
        'NEXT: Inspect sample flagged days and sensor coverage; define an explicit task and evaluation labels',
        'before any claim of sensitivity, specificity, accuracy, or emergency-response performance.',
    ]
    summary_path = OUT / 'step6_summary.txt'
    summary_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print(f'\nReports: {OUT}')


if __name__ == '__main__':
    main()
