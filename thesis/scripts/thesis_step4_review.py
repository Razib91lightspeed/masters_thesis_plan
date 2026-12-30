#!/usr/bin/env python3
"""Step 4: Review TIHM/RESILIENT cohort eligibility and inspect zero-step semantics.

Run from the thesis project root:
    python thesis_step4_review.py

Reads the prior audit reports and (if present) original RESILIENT watch files.
Never writes to or modifies the source datasets. Creates thesis_step4_review/.
Requires pandas and matplotlib.

CAUTION: All eligibility rules below are exploratory data-screening scenarios,
not validated monitoring coverage or ground truth for health emergencies.
"""
from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / 'thesis_quality_audit'
OUT = ROOT / 'thesis_step4_review'
OUT.mkdir(exist_ok=True)


def require_csv(name):
    p = AUDIT / name
    if not p.is_file():
        raise FileNotFoundError(f'Missing {p}. Run thesis_quality_audit.py first.')
    return pd.read_csv(p, dtype={'patient_id': 'string', 'participant_folder': 'string'})


def rate(n, d):
    return 100 * n / d if d else 0.0


def participant_report(df, id_col, screen_cols):
    summary = df.groupby(id_col, dropna=False).agg(assessed_days=(id_col, 'size'))
    for key in screen_cols:
        summary[key + '_days'] = df.groupby(id_col)[key].sum().astype('int64')
        summary[key + '_pct'] = (100 * summary[key + '_days'] / summary['assessed_days']).round(1)
    return summary.reset_index()


def datetime_parse(s):
    # The provided RESILIENT dataset uses UTC timestamps in the earlier audits.
    return pd.to_datetime(s, errors='coerce', utc=True)


def zero_step_check():
    """Cross-reference actual zero-step hours against recorded HR hours.

    This is NOT a definitive wear-status test; HR presence can support evidence
    of watch activity but absence cannot prove it was unworn.
    """
    base = ROOT / 'PerHeart' / 'Sleepmat_Watch_Data'
    if not base.is_dir():
        print('Original RESILIENT folder missing; skipping raw hourly cross-check.')
        return None
    rows = []
    for folder in sorted(base.iterdir()):
        if not folder.is_dir():
            continue
        hrfile = folder / 'ScanWatch_HR.csv'
        stfile = folder / 'ScanWatch_Steps.csv'
        if not hrfile.exists() or not stfile.exists():
            continue
        try:
            h = pd.read_csv(hrfile, usecols=['HR Timestamp', 'Heart Rate'])
            s = pd.read_csv(stfile, usecols=['Steps Timestamp', 'Steps'])
        except (ValueError, UnicodeDecodeError) as err:
            print(f'Could not inspect {folder.name}: {err}')
            continue
        h['time'] = datetime_parse(h['HR Timestamp'])
        s['time'] = datetime_parse(s['Steps Timestamp'])
        h['value'] = pd.to_numeric(h['Heart Rate'], errors='coerce')
        s['value'] = pd.to_numeric(s['Steps'], errors='coerce')
        h = h[h['time'].notna() & h['value'].gt(0)]
        s = s[s['time'].notna() & s['value'].ge(0)]
        hr_hours = set(h['time'].dt.floor('h'))
        s['has_hr_same_utc_hour'] = s['time'].dt.floor('h').isin(hr_hours)
        z = s[s['value'].eq(0)]
        nz = s[s['value'].gt(0)]
        rows.append({
            'participant_folder': folder.name,
            'valid_step_rows': len(s),
            'zero_step_rows': len(z),
            'zero_steps_with_hr_same_hour': int(z['has_hr_same_utc_hour'].sum()),
            'zero_steps_without_hr_same_hour': int((~z['has_hr_same_utc_hour']).sum()),
            'nonzero_step_rows_without_hr_same_hour': int((~nz['has_hr_same_utc_hour']).sum()),
            'zero_step_percent': round(rate(len(z), len(s)), 1),
            'NOTE': 'No HR in same hour does not prove absent watch; zero steps do not prove immobility.'
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        result.to_csv(OUT / 'resilient_zero_step_hr_crosscheck.csv', index=False)
    return result


def main():
    t = require_csv('tihm_daily_observation.csv')
    r = require_csv('resilient_daily_observation.csv')
    tp = participant_report(t, 'patient_id', ['screen_10_events_and_3_hours', 'screen_50_events_and_6_hours'])
    rp = participant_report(r, 'participant_folder', ['screen_12step_hours_and_6hr_hours', 'screen_18step_hours_and_12hr_hours', 'screen_22step_hours_and_18hr_hours'])
    tp['zero_event_days_unknown_cause'] = tp['patient_id'].map(t[t['sensor_events'].eq(0)].groupby('patient_id').size()).fillna(0).astype(int)
    tp['days_with_physiology'] = tp['patient_id'].map(t[t['physiology_records'].gt(0)].groupby('patient_id').size()).fillna(0).astype(int)
    rp['days_without_hr'] = rp['participant_folder'].map(r[r['recorded_hr_hours_out_of_24'].eq(0)].groupby('participant_folder').size()).fillna(0).astype(int)
    rp['median_hr_hours_per_assessed_day'] = rp['participant_folder'].map(r.groupby('participant_folder')['recorded_hr_hours_out_of_24'].median())
    tp.to_csv(OUT / 'tihm_participant_eligibility_review.csv', index=False)
    rp.to_csv(OUT / 'resilient_participant_eligibility_review.csv', index=False)

    # Dates where many simultaneously observed participant-series have no events.
    date_stats = t.assign(no_event=t['sensor_events'].eq(0)).groupby('date').agg(
        assessed_participants=('patient_id', 'nunique'), no_event_participants=('no_event', 'sum'))
    date_stats['no_event_percent'] = (100 * date_stats['no_event_participants'] / date_stats['assessed_participants']).round(1)
    date_stats = date_stats.sort_values(['no_event_participants', 'no_event_percent'], ascending=False).reset_index()
    date_stats.to_csv(OUT / 'tihm_shared_no_event_dates.csv', index=False)

    # Basic research figures.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(tp['screen_50_events_and_6_hours_days'], bins=15)
    axes[0].set(title='TIHM: screened days per participant', xlabel='Days', ylabel='Participants')
    axes[1].hist(rp['screen_18step_hours_and_12hr_hours_days'], bins=15)
    axes[1].set(title='RESILIENT: screened days per participant', xlabel='Days', ylabel='Participants')
    fig.tight_layout()
    fig.savefig(OUT / 'screened_days_distribution.png', dpi=160)
    plt.close(fig)

    top = date_stats.head(12).sort_values('no_event_participants')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(top['date'], top['no_event_participants'])
    ax.set(title='TIHM: participant-days without activity events', xlabel='Participants with no events')
    fig.tight_layout()
    fig.savefig(OUT / 'tihm_shared_no_event_dates.png', dpi=160)
    plt.close(fig)

    crosscheck = zero_step_check()
    t_screen = int(t['screen_50_events_and_6_hours'].sum())
    r_screen = int(r['screen_18step_hours_and_12hr_hours'].sum())
    lines = [
        'THESIS STEP 4 — COHORT SCREENING REVIEW (NOT CLINICAL VALIDATION)',
        '',
        f'TIHM: {t_screen}/{len(t)} assessed participant-days pass the 50-event/6-hour screen ({rate(t_screen,len(t)):.1f}%).',
        f'TIHM: participants with >=30 screened days: {int((tp["screen_50_events_and_6_hours_days"]>=30).sum())}/{len(tp)}.',
        f'TIHM: days with no events (UNKNOWN cause): {int(t["sensor_events"].eq(0).sum())}.',
        'Top dates for shared absence of events:',
    ]
    for _, row in date_stats.head(5).iterrows():
        lines.append(f'  {row["date"]}: {int(row["no_event_participants"])}/{int(row["assessed_participants"])} participants without events')
    lines += [
        '',
        f'RESILIENT: {r_screen}/{len(r)} assessed participant-days pass the 18-step-hour/12-HR-hour screen ({rate(r_screen,len(r)):.1f}%).',
        f'RESILIENT: participants with >=30 screened days: {int((rp["screen_18step_hours_and_12hr_hours_days"]>=30).sum())}/{len(rp)}.',
        f'RESILIENT: days with no recorded HR hours: {int(r["recorded_hr_hours_out_of_24"].eq(0).sum())}.',
        f'RESILIENT: assessed days with exactly 24 recorded step hours: {int(r["recorded_step_hours_out_of_24"].eq(24).sum())}/{len(r)}.',
        f'RESILIENT: recorded zero-step rows / recorded step rows: {r["recorded_zero_step_rows_NOT_missing"].sum():.0f}/{r["recorded_step_rows"].sum():.0f} ({rate(r["recorded_zero_step_rows_NOT_missing"].sum(),r["recorded_step_rows"].sum()):.1f}%).',
    ]
    if crosscheck is not None and not crosscheck.empty:
        zeros = int(crosscheck['zero_step_rows'].sum())
        paired = int(crosscheck['zero_steps_with_hr_same_hour'].sum())
        lines += [
            f'RESILIENT raw cross-check: {paired}/{zeros} zero-step records have a positive HR record in the same UTC hour ({rate(paired,zeros):.1f}%).',
            'This is only a same-hour HR presence check, NOT evidence of confirmed wear state or true inactivity.',
        ]
    else:
        lines.append('RESILIENT raw cross-check skipped: source files not found.')
    lines += [
        '',
        'CAVEATS:',
        '- TIHM 50-event rule can systematically exclude genuinely quiet days. Do NOT treat it as a valid inactivity-label definition.',
        '- A TIHM no-event day may be monitoring failure, absence from home, sleep, or another cause.',
        '- Hourly steps may be zero-filled or routinely exported; verify dataset documentation/device behavior.',
        '- The first/last observation dates are excluded by the prior audit.',
        '- UTC date bins may not correspond to participant local days.',
        '- These screens are for sensitivity analysis; they are not final exclusion criteria.',
        '- No validated inactivity emergency outcomes were established.',
    ]
    (OUT / 'step4_summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print('\nSaved to:', OUT)


if __name__ == '__main__':
    try:
        main()
    except (FileNotFoundError, KeyError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(1)
