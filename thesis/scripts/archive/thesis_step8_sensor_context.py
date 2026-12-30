#!/usr/bin/env python3
"""Step 8: investigate data availability around Step 7 review cases.

Read-only: does not modify input datasets, label emergencies, or notify anyone.
Outputs descriptive sensor evidence and an outage-window sensitivity comparison.
Run from your thesis directory: python thesis_step8_sensor_context.py
Requirements: pandas >= 2.0
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
CASES = ROOT / 'thesis_step7_case_review' / 'case_review_sheet.csv'
COMPARE = ROOT / 'thesis_step6_comparison' / 'step6_heldout_day_comparison.csv'
TIHM_FILE = ROOT / 'TIHM_Dataset' / 'Dataset' / 'Activity.csv'
RES_ROOT = ROOT / 'PerHeart' / 'Sleepmat_Watch_Data'
OUT = ROOT / 'thesis_step8_sensor_context'
# Review-only window around the documented June 2019 collection problems.
# Do not assume every reading in these days is invalid.
OUTAGE_REVIEW_FROM = '2019-06-14'
OUTAGE_REVIEW_TO = '2019-06-17'


def require_file(path):
    if not path.is_file():
        sys.exit(f'Missing required file: {path}\nCheck the path and run the previous step if necessary.')
    return path


def parse_utc(series):
    return pd.to_datetime(series, format='mixed', utc=True, errors='coerce')


def tihm_evidence(cases):
    selected = cases.loc[cases['dataset'].eq('TIHM'), ['participant_id', 'date']].copy()
    if selected.empty:
        return pd.DataFrame()
    ids = set(selected['participant_id'].astype(str))
    raw = pd.read_csv(require_file(TIHM_FILE), usecols=['patient_id', 'date', 'location_name'],
                      dtype={'patient_id': 'string', 'location_name': 'string'})
    raw = raw.loc[raw['patient_id'].isin(ids)].copy()
    raw['when'] = pd.to_datetime(raw['date'], errors='coerce')
    invalid = int(raw['when'].isna().sum())
    raw = raw[raw['when'].notna()].copy()
    raw['date_key'] = raw['when'].dt.strftime('%Y-%m-%d')
    raw['hour'] = raw['when'].dt.hour
    daily = raw.groupby(['patient_id','date_key'], dropna=False).agg(
        sensor_events=('when','size'),
        hours_with_sensor_events=('hour','nunique'),
        distinct_location_names=('location_name','nunique'),
        first_event=('when','min'),
        last_event=('when','max'),
    )
    out = []
    for r in selected.itertuples(index=False):
        day = pd.Timestamp(r.date)
        days = [(day + pd.Timedelta(days=shift)).strftime('%Y-%m-%d') for shift in (-1, 0, 1)]
        def extract(date_key, field, fallback):
            key = (str(r.participant_id), date_key)
            if key not in daily.index:
                return fallback
            x = daily.loc[key, field]
            return str(x) if field in ('first_event','last_event') else int(x)
        out.append({
            'dataset': 'TIHM', 'participant_id': str(r.participant_id),
            'date': r.date, 'raw_sensor_events': extract(days[1], 'sensor_events', 0),
            'raw_event_hours': extract(days[1], 'hours_with_sensor_events', 0),
            'raw_distinct_locations': extract(days[1], 'distinct_location_names', 0),
            'previous_day_sensor_events': extract(days[0], 'sensor_events', 0),
            'next_day_sensor_events': extract(days[2], 'sensor_events', 0),
            'first_sensor_event': extract(days[1], 'first_event', ''),
            'last_sensor_event': extract(days[1], 'last_event', ''),
            'in_shared_outage_REVIEW_window': OUTAGE_REVIEW_FROM <= r.date <= OUTAGE_REVIEW_TO,
            'source_timestamp_parse_failures_selected_participants': invalid,
            'interpretation_warning': 'Home sensor events are not confirmed human activity; event gaps have unknown cause.'
        })
    return pd.DataFrame(out)


def resilient_evidence(cases):
    selected = cases.loc[cases['dataset'].eq('RESILIENT'), ['participant_id', 'date']]
    out = []
    for person, group in selected.groupby('participant_id', sort=True):
        folder = RES_ROOT / str(person)
        steps_file = require_file(folder / 'ScanWatch_Steps.csv')
        hr_file = require_file(folder / 'ScanWatch_HR.csv')
        step = pd.read_csv(steps_file, usecols=['Steps Timestamp', 'Steps'])
        hr = pd.read_csv(hr_file, usecols=['HR Timestamp', 'Heart Rate'])
        step['when'] = parse_utc(step['Steps Timestamp'])
        hr['when'] = parse_utc(hr['HR Timestamp'])
        step['value'] = pd.to_numeric(step['Steps'], errors='coerce')
        hr['value'] = pd.to_numeric(hr['Heart Rate'], errors='coerce')
        step['hour'] = step['when'].dt.floor('h')
        hr['hour'] = hr['when'].dt.floor('h')
        # Per-hour export may repeat rows: retain one value only if duplicates agree.
        hour_step = step.dropna(subset=['hour']).groupby('hour')['value'].agg(['size','nunique','first'])
        hour_step['conflict'] = hour_step['nunique'] > 1
        hour_step['usable_steps'] = hour_step['first'].where(
            ~hour_step['conflict'] & hour_step['first'].ge(0), np.nan)
        positive_hr_hours = set(hr.loc[hr['value'].gt(0) & hr['hour'].notna(), 'hour'])
        for r in group.itertuples(index=False):
            day_start = pd.Timestamp(r.date, tz='UTC')
            day_end = day_start + pd.Timedelta(days=1)
            one = hour_step.loc[(hour_step.index >= day_start) & (hour_step.index < day_end)].copy()
            zero_hours = one.index[one['usable_steps'].eq(0)]
            out.append({
                'dataset': 'RESILIENT', 'participant_id': str(person), 'date': r.date,
                'raw_step_hours_present': len(one),
                'raw_step_hours_usable': int(one['usable_steps'].notna().sum()),
                'raw_step_hours_conflicting': int(one['conflict'].sum()),
                'raw_total_steps': float(one['usable_steps'].sum(min_count=1)) if len(one) else np.nan,
                'raw_zero_step_hours': int(one['usable_steps'].eq(0).sum()),
                'raw_zero_step_hours_with_positive_hr': sum(h in positive_hr_hours for h in zero_hours),
                'raw_positive_hr_hours': sum((day_start + pd.Timedelta(hours=i)) in positive_hr_hours for i in range(24)),
                'unparseable_step_rows_selected_participant': int(step['when'].isna().sum()),
                'unparseable_hr_rows_selected_participant': int(hr['when'].isna().sum()),
                'interpretation_warning': 'Positive HR in the same hour does not prove continuous watch wear or inactivity.'
            })
    return pd.DataFrame(out)


def main():
    case = pd.read_csv(require_file(CASES), dtype={'participant_id': 'string'})
    required = {'dataset','participant_id','date','comparison','recorded_value'}
    if not required.issubset(case.columns):
        sys.exit(f'Case sheet is missing: {sorted(required - set(case.columns))}')
    case['date'] = pd.to_datetime(case['date'], errors='coerce').dt.strftime('%Y-%m-%d')
    if case['date'].isna().any():
        sys.exit('Unparseable case date; stop and inspect input.')
    if case.duplicated(['dataset','participant_id','date']).any():
        sys.exit('Duplicate case IDs; stop and inspect input.')
    if set(case['dataset']) - {'TIHM','RESILIENT'}:
        sys.exit('Unexpected dataset identifier in cases.')
    OUT.mkdir(exist_ok=True)
    t = tihm_evidence(case)
    r = resilient_evidence(case)
    evidence = pd.concat([t, r], ignore_index=True)
    annotated = case.merge(evidence, on=['dataset','participant_id','date'], how='left', validate='one_to_one')
    annotated['raw_step_total_matches_prior_score'] = np.where(
        annotated['dataset'].eq('RESILIENT'),
        np.isclose(pd.to_numeric(annotated['recorded_value'], errors='coerce'),
                   pd.to_numeric(annotated['raw_total_steps'], errors='coerce'), rtol=0, atol=1e-6),
        np.nan)
    annotated.to_csv(OUT / 'step8_case_sensor_context.csv', index=False)
    notes = [
        'STEP 8 — SENSOR CONTEXT FOR STRATIFIED REVIEW CASES (NOT MEDICAL VALIDATION)',
        f'Cases processed: {len(annotated)}; TIHM {len(t)}; RESILIENT {len(r)}.',
        'Outage review window: 2019-06-14 through 2019-06-17 (sensitivity only, not automatic exclusion).',
        f'TIHM sampled cases inside review window: {int(t["in_shared_outage_REVIEW_window"].sum()) if len(t) else 0}.',
        'Missing sensor events are not equivalent to inactivity.',
        'RESILIENT zero steps with contemporaneous HR do not prove watch wear or immobility.',
        'No review cases are given medical labels. Original data are unchanged.',
        ''
    ]
    if len(r):
        good = annotated[annotated['dataset'].eq('RESILIENT')]
        notes.append(f'RESILIENT case days with raw step sum matching Step 7 recorded value: '
                     f'{int(good["raw_step_total_matches_prior_score"].eq(True).sum())}/{len(good)}.')
    if COMPARE.exists():
        comp = pd.read_csv(COMPARE)
        needed = {'dataset','date','comparison','personal_flag','population_flag'}
        if needed.issubset(comp.columns):
            tcmp = comp[comp['dataset'].eq('TIHM')].copy()
            before = len(tcmp)
            flagged_before = {'personal': int(tcmp['personal_flag'].sum()),
                              'population': int(tcmp['population_flag'].sum())}
            date_text = pd.to_datetime(tcmp['date'], errors='coerce').dt.strftime('%Y-%m-%d')
            affected = date_text.between(OUTAGE_REVIEW_FROM, OUTAGE_REVIEW_TO)
            after = tcmp[~affected]
            flagged_after = {'personal': int(after['personal_flag'].sum()),
                             'population': int(after['population_flag'].sum())}
            notes.extend([
                '',
                f'TIHM held-out days with June review window retained: {before}, '
                f'personal flags {flagged_before["personal"]}, population flags {flagged_before["population"]}.',
                f'TIHM held-out days outside June review window: {len(after)}, '
                f'personal flags {flagged_after["personal"]}, population flags {flagged_after["population"]}.',
                'Comparison above is a sensitivity check only; it does not demonstrate which flags are true.',
                'It uses the original calibrated thresholds, not re-calibrated cutoffs.',
            ])
            tcmp = tcmp.assign(in_outage_review_window=affected)
            tcmp.to_csv(OUT / 'step8_tihm_holdout_outage_window.csv', index=False)
        else:
            notes.append(f'Could not compare holdout dates: Step 6 file missing columns {needed - set(comp.columns)}.')
    else:
        notes.append('Step 6 heldout comparison not found; outage sensitivity section omitted.')
    (OUT / 'step8_summary.txt').write_text('\n'.join(notes) + '\n', encoding='utf-8')
    print('\n'.join(notes))
    print(f'\nWrote: {OUT / "step8_case_sensor_context.csv"}')
    print(f'Open the folder: open "{OUT}"')

if __name__ == '__main__':
    main()
