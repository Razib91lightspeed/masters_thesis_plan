# Detecting unusual changes in older adults from their own normal

MSc thesis project. Status: 30 December 2026.

**In one sentence:** the computer learns what is normal for each older person, and notices when a day is clearly different.

This is research. It is not a medical device, it does not detect emergencies, and it does not diagnose anyone.

## The question

Can a personal baseline across several signals detect unusual changes in older adults with fewer false alarms than the same limits for everyone?

"Unusual" means a clear change from the person's own normal. It does not mean that the person is ill.

## Who the thesis is about

People aged **60 and over**. The World Health Organization also uses 60 and over when it reports on ageing.

| Dataset | People | Age |
| --- | --- | --- |
| TIHM | 56 | 17 people 70–80, 26 people 80–90, 13 people over 90 |
| RESILIENT | 73 | 11 people 72–75, 45 people 76–87, 14 people 88–99, 3 unknown |
| CAREUP-IC | 65 | 60 to 86 |
| MAISON-LLF | 18 | 60 to 94 |
| HAR70+ | 18 | 70 to 95 |

- A limit of 40 or 50 would add no one with a known age from these datasets.
- The main results come from RESILIENT, so they describe people over 70.
- Results are shown for each age group, but there is no separate model for each group. Every person is compared with their own past.
- The COVID-19 smartwatch data has no ages, so it is not used for conclusions about older people.

## Datasets

| Dataset | What it gives | Role |
| --- | --- | --- |
| RESILIENT | Steps, heart rate, breathing, heart rate variability (HRV), sleep. More than four months per person on average | Main dataset for building and comparing the methods |
| TIHM | Home motion, daily heart rate, temperature, 608 alerts checked by a monitoring team | Final test, not done yet |
| CAREUP-IC | Heart rate and breathing from a sleep sensor, 18 people | Possible extra test |
| MAISON-LLF | Daily summaries after a leg fracture, 18 people, 8 weeks | Possible extra test |
| HAR70+ | Labelled sitting, lying and walking, about 40 minutes per person | Activity recognition only |
| COVID-19 smartwatch data | Heart rate, steps and sleep, 120 people | Optional, age unknown |

Links and folder names are in `data/README.md`. The data itself is not in this repository.

Two folders had wrong names at first: `FrailSafe` was CAREUP-IC, and `PerHeart` was RESILIENT. One dataset, `Healthcare_Monitoring_System`, is synthetic and is not used.

## Parameters

| Group | Parameter | Status |
| --- | --- | --- |
| Mobile phone | Steps, active hours | Tested |
| Mobile phone | Accelerometer, gyroscope, walking pattern, still time | Only in the PokeMe app. No dataset has weeks of these from a phone |
| Wearable | Resting, daytime and sleeping heart rate | Tested |
| Wearable | Breathing rate in sleep | Tested |
| Wearable | HRV in sleep | Tested |
| Wearable | Sleep duration | Used in the detector, not tested alone |
| Wearable | Blood oxygen, skin temperature | Not used, too little good data |
| Left out | Glucose, blood pressure, weight, BMI, muscle mass, body water, grip strength, pulse strength, pulse wave | Need their own device, or are not reliable from a watch |

In RESILIENT a watch counted the steps, and a mat under the mattress measured breathing, HRV and sleep. They stand in for a phone and a wearable.

## Is the data real?

No test can prove this completely. The evidence is:

1. **Same files.** All 340 local files of TIHM, RESILIENT, CAREUP-IC and MAISON-LLF are identical to the official files on Zenodo.
2. **Same behaviour as real people.** The daily heart rhythm repeats in both halves of the readings (0.95 to 0.99). Random numbers give 0.07.
3. **Published studies.** Ethics approval was found for TIHM, RESILIENT and CAREUP-IC. MAISON-LLF still has to be checked in its paper.

A blood pressure test was dropped, because a synthetic dataset passed it too. CAREUP-IC smartwatch values for blood pressure, oxygen and temperature are not used: the oxygen values take only 4 different numbers in 39,723 readings.

## Why this data is enough

- **The method learns from days, not from illnesses.** It needs about four weeks per person. RESILIENT has 68 people with at least 28 days of heart rate, and 64 with breathing.
- **There are many days.** The experiment used 6,671 days from 69 people.
- **It is enough to see a difference.** For a heart rate rise of 10, the personal baseline found 46 percentage points more than the same limits for all. The 95 % interval is 34 to 59, so it is clearly above zero.
- **There are real alerts for the final test.** TIHM has 135 agitation alerts (27 people), 95 pulse alerts (16 people) and 305 blood pressure alerts (42 people).
- **Others work with the same amount.** The TIHM authors trained machine learning models on the same 56 people.

**It is not enough for** a deep learning model that recognises illnesses, for medical claims, or for conclusions about people under 70.

## The method

1. Learn the normal of each person from 21 earlier days. The most recent week is skipped, so that a slow change does not become normal.
2. Measure how far today is from that normal, for each signal.
3. Put all signals on the same scale and take the mean of the two largest distances. At least three signals are needed.
4. A high score suggests a check-in: "Are you OK?"

The code is in `scripts/pokeme_detector.py`.

## Results so far

Step 15, version 2. Real days were changed on purpose, and each method had to find the changes. Thresholds were set on other people, aiming at one flag per person every two weeks. The number in brackets is how often the same days were flagged without a change.

| Change | Same limits for all | Personal baseline | EWMA | Isolation Forest |
| --- | --- | --- | --- | --- |
| Heart rate +10 | 28 % (18 %) | **74 %** (12 %) | 57 % (11 %) | **74 %** (13 %) |
| Heart rate +5 | 17 % (14 %) | 36 % (14 %) | 20 % (11 %) | **40 %** (14 %) |
| Breathing +3 | 17 % (15 %) | **41 %** (12 %) | 28 % (10 %) | 33 % (12 %) |
| HRV −30 % | 15 % (15 %) | **24 %** (11 %) | 13 % (9 %) | 23 % (13 %) |
| Several small changes | 22 % (19 %) | 50 % (18 %) | 32 % (12 %) | **56 %** (20 %) |
| Activity −50 % | 21 % (20 %) | 19 % (16 %) | 15 % (12 %) | 19 % (17 %) |

What this means:

- Comparing people with themselves works much better than one limit for everyone, for heart rate, breathing and several small changes together.
- The machine learning method (Isolation Forest) is about as good as the simple personal baseline. It is a little better for several small changes, and a little worse for breathing.
- HRV is found only a little more often. A drop in activity is not found: steps change too much from day to day.
- With wearable signals only, the personal baseline finds more (heart rate +5: 51 %) than with steps included (36 %).
- The personal baseline finds about half of the "several small changes" in every age group: 51 %, 48 % and 51 %. The youngest and oldest groups have only 10 and 11 people.

## Limits

- The changes were designed for the test. They are not medical events, and their sizes still need sources from the literature.
- This is a development result. The method was improved after a first run on the same dataset. Version 1 had two mistakes: it threw away most sleep mat nights, and CUSUM could not raise a flag. It is kept in `results/thesis_step15_method_comparison`.
- The number of flags was not exactly equal for all methods on new people (0.72 per week for the same limits, about 0.5 for the others). This gives the same limits an advantage, and they still found fewer changes.
- The final test on the real TIHM alerts has not been done.

## Steps

| Step | What was done | Status |
| --- | --- | --- |
| 1–3 | First look at the data and its quality | Done |
| 4–9 | Baseline for activity only, with a fixed protocol | Done |
| 10 | First test with artificial changes. Cutting steps by half was found on only 11.7 % of the days | Done |
| 11 | Simulation of the check-in | Done |
| 12 | Which signals have enough days | Done |
| 13 | Is the data real | Done |
| 14 | Age groups | Done |
| 15 | Detector with eight signals, four methods compared | Done |
| 16 | Final test on real TIHM alerts, with frozen settings | **Next** |

## Folders

| Folder | Content |
| --- | --- |
| `scripts` | `pokeme_detector.py` and the current step. `data_checks` and `archive` hold the earlier ones |
| `data` | Datasets, not in Git |
| `results` | One folder for each step. Git only has the summaries |
| `papers`, `overview`, `unused` | Only on the local computer |

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib
python3 scripts/pokeme_detector.py
python3 scripts/thesis_step15_method_comparison.py
```

## Sources

- TIHM: Palermo et al. 2023, https://doi.org/10.1038/s41597-023-02519-y
- RESILIENT: Céspedes Gómez et al. 2025, https://doi.org/10.1038/s41597-025-05958-x
- CAREUP-IC: https://doi.org/10.5281/zenodo.15622154
- MAISON-LLF, version 4: https://zenodo.org/records/17943110
- HAR70+: Ustad et al. 2023, https://doi.org/10.3390/s23052368
- COVID-19 smartwatch data: Mishra et al. 2020, https://doi.org/10.1038/s41551-020-00640-6
- Ageing, 60 and over: https://www.who.int/news-room/fact-sheets/detail/ageing-and-health
