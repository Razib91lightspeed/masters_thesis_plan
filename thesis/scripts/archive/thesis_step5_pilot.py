#!/usr/bin/env python3
"""Step 5: exploratory personal activity baseline for TIHM and RESILIENT.

Run from the existing /Users/razibhasan/Desktop/thesis directory:
    python thesis_step5_pilot.py

Reads the Step 3/4 daily audit CSVs and RESILIENT source step CSVs.
Does NOT modify originals, send alerts, establish wear state, or train an ML model.

The 'low activity' flags are exploratory deviations from historical sensor
observations. They are NOT validated inactivity episodes or emergencies.
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / 'thesis_quality_audit'
SOURCE = ROOT / 'PerHeart' / 'Sleepmat_Watch_Data'
OUTPUT = ROOT / 'thesis_step5_pilot'

LOOKBACK_DAYS = 21
MIN_REFERENCE_DAYS = 7
LOW_RATIO = 0.25  # illustrative, not medically validated
TIHM_MIN_REF_HOURS = 3  # does not define true monitoring availability
RES_MIN_HR_HOURS = 12  # sensitivity-analysis assumption, not validated wear
RES_MIN_STEP_HOURS = 18


def require(path):
    if not path.exists():
        sys.exit(f'Missing: {path}\nRun thesis_quality_audit.py first, or check your dataset folders.')
    return path


def scoring(data, id_col, date_col, value_col, baseline_day_ok_col, candidate_ok_col,
            min_baseline=0):
    """Use only historical observations strictly before the assessed day.

    This is a retrospective *exploration* of low-activity observations. No
    health outcomes are available, hence there is no sensitivity/specificity.
    """
    results = []
    for person, g in data.groupby(id_col, sort=True):
        g = g.sort_values(date_col).reset_index(drop=True).copy()
        for i, current in g.iterrows():
            date = current[date_col]
            prior = g.iloc[:i]
            prior = prior.loc[
                (prior[date_col] >= date - pd.Timedelta(days=LOOKBACK_DAYS))
                & (prior[baseline_day_ok_col])
            ]
            prior_vals = pd.to_numeric(prior[value_col], errors='coerce').dropna()
            n_reference = int(len(prior_vals))
            median = float(prior_vals.median()) if n_reference else np.nan
            value = float(current[value_col]) if pd.notna(current[value_col]) else np.nan
            ratio = value / median if pd.notna(median) and median > 0 else np.nan

            if not bool(current[candidate_ok_col]):
                status = 'INSUFFICIENT_OR_UNVERIFIED_DATA'
            elif n_reference < MIN_REFERENCE_DAYS or pd.isna(median) or median < min_baseline:
                status = 'INSUFFICIENT_PERSONAL_BASELINE'
            elif pd.notna(ratio) and ratio <= LOW_RATIO:
                status = 'LOW_ACTIVITY_OBSERVATION_REVIEW_ONLY'
            else:
                status = 'NO_LOW_ACTIVITY_DEVIATION'
            results.append({
                id_col: person, 'date': date.date().isoformat(),
                'recorded_value': value, 'reference_days': n_reference,
                'historical_median': round(median, 3) if pd.notna(median) else np.nan,
                'fraction_of_personal_median': round(ratio, 4) if pd.notna(ratio) else np.nan,
                'status': status,
                'interpretation': 'Exploratory recorded-activity comparison; NOT a health diagnosis or verified inactivity.',
            })
    return pd.DataFrame(results)


def tihm_analysis():
    print('[1/2] TIHM daily motion-event pilot')
    daily = pd.read_csv(require(AUDIT / 'tihm_daily_observation.csv'))
    needed = ['patient_id', 'date', 'sensor_events', 'distinct_hours_with_events']
    if any(c not in daily.columns for c in needed):
        sys.exit(f'TIHM daily file missing required columns: {needed}')
    daily['date'] = pd.to_datetime(daily['date'], errors='coerce')
    daily = daily.dropna(subset=['patient_id', 'date']).copy()
    daily['sensor_events'] = pd.to_numeric(daily['sensor_events'], errors='coerce')
    daily['distinct_hours_with_events'] = pd.to_numeric(daily['distinct_hours_with_events'], errors='coerce')

    # Flag shared data gaps, without assuming the exact cause of the gap.
    shared = daily.groupby('date').agg(
        participant_days=('patient_id', 'nunique'),
        no_event_days=('sensor_events', lambda s: int(s.eq(0).sum())),
    ).reset_index()
    shared['no_event_fraction'] = shared['no_event_days'] / shared['participant_days']
    shared['review_shared_outage'] = (
        shared['participant_days'].ge(10) & shared['no_event_fraction'].ge(.5)
    )
    shared['date'] = shared['date'].dt.date.astype(str)
    shared.to_csv(OUTPUT / 'tihm_possible_shared_outages.csv', index=False)
    uncertain = set(shared.loc[shared['review_shared_outage'], 'date'])
    # The published TIHM paper also mentions a collection failure on June 14.
    # Flag that calendar date explicitly; do not assume any other dates are safe.
    uncertain.add('2019-06-14')
    daily['shared_outage_review'] = daily['date'].dt.date.astype(str).isin(uncertain)

    # Use quiet-but-observed days as possible candidate observations; do NOT
    # remove them based on the previous 50-events/6-hours *screen*.
    daily['baseline_ok'] = (
        daily['sensor_events'].gt(0)
        & daily['distinct_hours_with_events'].ge(TIHM_MIN_REF_HOURS)
        & ~daily['shared_outage_review']
    )
    daily['candidate_ok'] = daily['sensor_events'].gt(0) & ~daily['shared_outage_review']
    scored = scoring(daily, 'patient_id', 'date', 'sensor_events',
                     'baseline_ok', 'candidate_ok', min_baseline=20)
    extra = daily[['patient_id', 'date', 'sensor_events', 'distinct_hours_with_events',
                   'shared_outage_review']].copy()
    extra['date'] = extra['date'].dt.date.astype(str)
    scored = scored.merge(extra, on=['patient_id', 'date'], validate='one_to_one')
    scored.insert(0, 'dataset', 'TIHM')
    scored.to_csv(OUTPUT / 'tihm_daily_pilot_scores.csv', index=False)
    return scored, uncertain


def resilient_step_sums():
    """Read raw steps, resolving duplicate *hourly* records cautiously.

    If repeated hourly records disagree, exclude that hour from the sum and
    flag the day: there is no evidence-based way to select the correct value.
    """
    rows = []
    folders = sorted(p for p in require(SOURCE).iterdir() if p.is_dir())
    for folder in folders:
        f = folder / 'ScanWatch_Steps.csv'
        if not f.exists():
            continue
        d = pd.read_csv(f)
        if not {'Steps Timestamp', 'Steps'}.issubset(d.columns):
            raise ValueError(f'Unexpected RESILIENT columns in {f}: {list(d.columns)}')
        d['when'] = pd.to_datetime(d['Steps Timestamp'], format='mixed', utc=True, errors='coerce')
        d['steps'] = pd.to_numeric(d['Steps'], errors='coerce')
        d = d.dropna(subset=['when', 'steps']).loc[lambda x: x['steps'].ge(0)].copy()
        if d.empty:
            continue
        d['hour'] = d['when'].dt.floor('h')
        h = d.groupby('hour')['steps'].agg(['size', 'nunique', 'first']).reset_index()
        h['conflict'] = h['nunique'] > 1
        h['steps_usable'] = h['first'].where(~h['conflict'], np.nan)
        h['day'] = h['hour'].dt.strftime('%Y-%m-%d')
        day = h.groupby('day').agg(
            daily_steps=('steps_usable', lambda s: s.sum(min_count=1)),
            valid_step_hours_raw=('steps_usable', 'count'),
            conflicting_step_hours=('conflict', 'sum'),
            repeated_step_hours=('size', lambda s: int(s.gt(1).sum())),
        ).reset_index()
        day['participant_folder'] = folder.name
        rows.append(day)
    if not rows:
        raise ValueError(f'No usable step records found under {SOURCE}')
    return pd.concat(rows, ignore_index=True)


def resilient_analysis():
    print('[2/2] RESILIENT daily steps + HR coverage pilot')
    d = pd.read_csv(require(AUDIT / 'resilient_daily_observation.csv'))
    summed = resilient_step_sums()
    d = d.merge(summed, left_on=['participant_folder', 'date_UTC'],
                right_on=['participant_folder', 'day'], how='left', validate='one_to_one')
    d['day_parsed'] = pd.to_datetime(d['date_UTC'], utc=True, errors='coerce').dt.tz_localize(None)
    d = d.dropna(subset=['day_parsed'])
    d['baseline_ok'] = (
        d['recorded_hr_hours_out_of_24'].ge(RES_MIN_HR_HOURS)
        & d['valid_step_hours_raw'].ge(RES_MIN_STEP_HOURS)
        & d['conflicting_step_hours'].fillna(0).eq(0)
        & d['daily_steps'].notna()
    )
    d['candidate_ok'] = d['baseline_ok']
    scored = scoring(d, 'participant_folder', 'day_parsed', 'daily_steps',
                     'baseline_ok', 'candidate_ok', min_baseline=1)
    extra = d[['participant_folder', 'date_UTC', 'daily_steps',
               'recorded_hr_hours_out_of_24', 'valid_step_hours_raw',
               'conflicting_step_hours', 'repeated_step_hours']].copy()
    scored = scored.merge(extra, left_on=['participant_folder', 'date'],
                          right_on=['participant_folder', 'date_UTC'], validate='one_to_one')
    scored.insert(0, 'dataset', 'RESILIENT')
    scored.to_csv(OUTPUT / 'resilient_daily_pilot_scores.csv', index=False)
    return scored


def create_replay_examples(tihm, resilient):
    """A proposed adapter contract for *offline test mode*, not actual alerts."""
    ordered = []
    for name, df, id_col in [('TIHM', tihm, 'patient_id'),
                              ('RESILIENT', resilient, 'participant_folder')]:
        candidates = df[df['status'].eq('LOW_ACTIVITY_OBSERVATION_REVIEW_ONLY')].copy()
        candidates = candidates.sort_values(['date', id_col]).head(12)
        for row in candidates.to_dict('records'):
            ordered.append({
                'schema_version': 'pokeme.research-replay.v0',
                'source': name,
                'participant_id': str(row[id_col]),
                'date': row['date'],
                'observation': {
                    'kind': 'daily_sensor_activity',
                    'value': row['recorded_value'],
                    'unit': 'home_motion_events_per_day' if name == 'TIHM' else 'watch_steps_per_UTC_day',
                    'reference_days': row['reference_days'],
                    'historical_median': row['historical_median'],
                },
                'analysis_status': row['status'],
                'confidence_in_emergency': None,
                'check_in_sent': False,
                'purpose': 'offline_demo_only',
                'warning': 'Not a verified inactivity episode or medical emergency.',
            })
    with (OUTPUT / 'pokeme_replay_examples.jsonl').open('w', encoding='utf-8') as fp:
        for entry in ordered:
            fp.write(json.dumps(entry, allow_nan=False) + '\n')
    return len(ordered)


def plot_example(df, id_col, filename, ylabel):
    if df.empty:
        return
    counts = df.groupby(id_col)['historical_median'].count()
    if counts.empty:
        return
    subject = counts.idxmax()
    s = df[df[id_col].eq(subject)].sort_values('date')
    dates = pd.to_datetime(s['date'])
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(dates, s['recorded_value'], linewidth=1.1, label='Recorded daily activity')
    ax.plot(dates, s['historical_median'], linewidth=1.6,
            label='Historical 21-day median (prior usable days)')
    low = s['status'].eq('LOW_ACTIVITY_OBSERVATION_REVIEW_ONLY')
    if low.any():
        ax.scatter(dates[low], s.loc[low, 'recorded_value'], s=22, label='Review flag')
    ax.set(title=f'Exploratory activity comparison — anonymized participant {subject}',
           ylabel=ylabel, xlabel='Date')
    ax.legend(loc='best')
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=145)
    plt.close(fig)


def main():
    OUTPUT.mkdir(exist_ok=True)
    tihm, uncertain = tihm_analysis()
    resilient = resilient_analysis()
    samples = create_replay_examples(tihm, resilient)
    plot_example(tihm, 'patient_id', 'tihm_daily_example.png', 'Motion events/day')
    plot_example(resilient, 'participant_folder', 'resilient_daily_example.png', 'Recorded steps/UTC day')

    lines = [
        'STEP 5: EXPLORATORY PERSONALIZED ACTIVITY BASELINE — NOT CLINICAL VALIDATION',
        f'Lookback: {LOOKBACK_DAYS} calendar days; minimum prior reference: {MIN_REFERENCE_DAYS} days',
        f'Review threshold: current recorded activity <= {LOW_RATIO:.0%} of personal prior median',
        'Only earlier observations are used to construct each baseline (no look-ahead).',
        'No emergency ground truth exists for these low-activity flags.',
        'All screening conditions are illustrative, not final cohort criteria.',
        '',
    ]
    for name, df, id_col in [('TIHM', tihm, 'patient_id'), ('RESILIENT', resilient, 'participant_folder')]:
        lines += [f'{name}:',
                  f'  Participants in scored output: {df[id_col].nunique()}',
                  f'  Participant-days assessed: {len(df)}']
        for status, n in df['status'].value_counts().items():
            lines.append(f'  {status}: {n}')
        lines.append('')
    lines.extend([
        f'TIHM possible shared outage review dates (includes published 2019-06-14 warning): {", ".join(sorted(uncertain))}',
        f'Offline PokeMe replay examples written: {samples}',
        'Limitations:',
        '- TIHM motion-event counts reflect sensors, not confirmed person activity.',
        '- TIHM quiet days may be genuine rest or unreported sensor failure.',
        '- RESILIENT daily steps are UTC-binned; participant local days are unverified.',
        '- RESILIENT HR presence cannot validate wear state or true immobility.',
        '- No clinical sensitivity/specificity, false-alarm rate, or accuracy can be estimated.',
        '- Baselines may be biased by selectively observed days; inspect flagged examples.',
        '- This script sends no real check-in or emergency notifications.',
    ])
    (OUTPUT / 'step5_summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print(f'\nWrote outputs to: {OUTPUT}')


if __name__ == '__main__':
    main()
