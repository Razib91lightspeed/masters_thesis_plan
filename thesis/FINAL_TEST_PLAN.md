# Plan for the final test (step 16)

Written on 30 December 2026, **before** the detector was compared with any TIHM alert. The alerts were only counted, to see if there are enough of them.

## What is frozen

The files `scripts/parameters.py` and `scripts/pokeme_detector.py` at the Git tag `step15-frozen`. This includes the groups, the weights, p = 4, β = 0.25, 21 baseline days and 7 skipped days.

These settings are not changed after the test, even if the result is bad. A bug may be fixed, but then the plan must say what was fixed and why.

## Question

Does the priority rule give higher scores on days with a real alert than on the same person's other days?

## Data

- TIHM, 56 people, prepared by `thesis_step15_prepare_data.py`.
- Signals: daytime and sleeping heart rate, breathing, temperature, home motion and sleep. TIHM has no resting heart rate and no HRV.
- 14 to 17 June 2019 have no motion data, because many homes sent nothing.
- The scale of each signal and the threshold are learned from other TIHM people, without looking at their alerts (5 groups of people, seed 42).

## Alerts

| Role | Alert | Why |
| --- | --- | --- |
| Main result | Agitation | Not a simple limit on one of our vital signs. To be checked in the TIHM paper before the test |
| Extra | Pulse | The heart rate from the daily reading is **removed** from the score. Otherwise the test would be circular |
| Extra | Blood pressure, body water | Not measured by the detector |
| Not tested | Weight, temperature | Too few alerts |

An alert counts for its own day. As an extra, a flag on one of the two days before also counts.

## Methods

1. Priority rule
2. Priority rule without supporters (C = 0). This shows if movement and sleep help
3. Same limits for everyone
4. Personal baseline, all signals equal
5. Isolation Forest

## Measures

- **Main measure:** ROC-AUC inside each person, averaged over people. 0.5 is chance.
- **Main comparison:** priority rule minus same limits for everyone.
- Extra: precision, recall, F1 and flags per week at one flag in two weeks.
- All with 95 % intervals. People are drawn again, not days.

## How the result is read

- The interval of the main comparison is above 0: the personal priority rule is better on real alerts.
- The interval includes 0: no difference was shown. This is also a result and is reported.
- Everything outside the main result is a first look, not proof.
