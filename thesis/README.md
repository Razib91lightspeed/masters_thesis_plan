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

The proposal lists 12 parameters. 7 are ready, 3 are partly ready and 2 are missing. "People" means older people with at least 28 good days, unless the table says something else.

### Physiological

| Parameter | Status | People | Dataset | Why, or what is missing |
| --- | --- | --- | --- | --- |
| Heart Rate (HR) | **Ready** | 68 | RESILIENT | Nothing |
| Heart Rate Variability (HRV) | **Ready** | 60 | RESILIENT | Measured only during sleep |
| Blood Oxygen (SpO₂) | **Missing** | – | CAREUP-IC | Bad watch values, too few oximeter readings |
| Body/Skin Temperature | **Ready** | 36 | TIHM | Body temperature only |
| Respiratory Rate | **Ready** | 60 | RESILIENT | Measured only during sleep |

### Behavioral

| Parameter | Status | People | Dataset | Why, or what is missing |
| --- | --- | --- | --- | --- |
| Accelerometer | **Partly** | 18 in the dataset | MAISON-LLF | Few people, used as daily values |
| Gyroscope | **Missing** | – | None yet | SisFall and UMAFall have it, not downloaded yet |
| Step Count | **Ready** | 68 | RESILIENT | Nothing |
| Physical Activity | **Ready** | 68 | RESILIENT | Counted as active hours per day |
| Walking Pattern | **Partly** | 18 in the dataset | HAR70+ | Short recordings, not weeks |
| Sitting/Lying Duration | **Partly** | 18 in the dataset | HAR70+ | Short recordings, not weeks |
| Sleep Information | **Ready** | 68 | RESILIENT | Used as hours of sleep |

In RESILIENT a watch counted the steps and measured the heart rate. A mat under the mattress measured sleep, breathing and HRV.

### Which parameters belong to the same person

Parameters are connected only inside one person. The key of every row is **dataset + person + day**. Values of different people or datasets are never combined, and an empty value stays empty.

| Dataset | Parameters in the same person | People with at least 28 good days of each |
| --- | --- | --- |
| RESILIENT | Heart rate, HRV, breathing, steps, physical activity, sleep | 60 of 73. For 57 of them, all six were measured on the same days |
| TIHM | Heart rate and temperature | 28 of 56 |
| TIHM | Temperature and movement at home | 36 of 56 |
| TIHM | Heart rate, breathing, temperature, movement at home, sleep | 10 of 56 |

- RESILIENT is the main dataset, because 57 people have six parameters together. It has no temperature.
- Temperature can only be studied in TIHM, together with heart rate or movement. TIHM has no HRV.
- No dataset has all seven ready parameters in one person, so the thesis does not study all seven together.

The counts come from `scripts/data_checks/check_same_person.py`.

### What this data can and cannot show

- It can show that a day is **unusual** for a person.
- It cannot show that there is an **emergency**. Real emergency examples, data by the second or minute, and the person's answer to "Are you OK?" are missing.
- The missing parameters do not stop the main part of the thesis. The gyroscope helps with falls. Blood oxygen is left for future work.

### Which parameters decide

- **Priority 1, decide:** heart rate, breathing, temperature, blood oxygen (design only), and HRV with half weight.
- **Priority 2, support:** steps, activity, sleep, accelerometer and gyroscope. They never decide alone.
- **Left out:** blood pressure, glucose, weight, muscle mass, body water and grip strength. They need their own device.

The rules are in `scripts/parameters.py` and `METHOD.md`.

## Is the data real?

No test can prove this completely. The evidence is:

1. **Same files.** All 340 local files of TIHM, RESILIENT, CAREUP-IC and MAISON-LLF are identical to the official files on Zenodo.
2. **Same behaviour as real people.** The daily heart rhythm repeats in both halves of the readings (0.95 to 0.99). Random numbers give 0.07.
3. **Published studies.** Ethics approval was found for TIHM, RESILIENT and CAREUP-IC. MAISON-LLF still has to be checked in its paper.

A blood pressure test was dropped, because a synthetic dataset passed it too. CAREUP-IC smartwatch values for blood pressure, oxygen and temperature are not used: the oxygen values take only 4 different numbers in 39,723 readings.

## Why this data is enough

- **The method learns from days, not from illnesses.** It needs about four weeks per person. RESILIENT has 68 people with at least 28 days of heart rate, and 60 with breathing.
- **There are many days.** The experiment used 6,592 days from 67 people.
- **It is enough to see a difference.** For a heart rate rise of 10, the priority rule found 53 percentage points more than the same limits for all. The 95 % interval is 39 to 66, so it is clearly above zero.
- **There are real alerts for the final test.** TIHM has 135 agitation alerts (27 people), 95 pulse alerts (16 people) and 305 blood pressure alerts (42 people).
- **Others work with the same amount.** The TIHM authors trained machine learning models on the same 56 people.

**It is not enough for** a deep learning model that recognises illnesses, for medical claims, or for conclusions about people under 70.

## The method

1. Learn the normal of each person from 21 earlier days. The most recent week is skipped, so that a slow change does not become normal.
2. Measure how far today is from that normal, for each signal.
3. **D**: combine the priority 1 signals. At least two measurements are needed.
4. **C**: turn movement and sleep into a number between −1 and 1.
5. Score = D × (1 + 0.25 × C). A high score suggests a check-in: "Are you OK?"

If the priority 1 signals are exactly normal, the score is 0. Supporters can never decide alone. The formulas and proofs are in `METHOD.md`, the code is in `scripts/pokeme_detector.py`.

## Results so far

Step 15, version 3, RESILIENT. Real days were changed on purpose, and each method had to find the changes. Thresholds were set on other people, aiming at one flag per person every two weeks. The number in brackets is how often the same days were flagged without a change.

| Change | Same limits for all | Personal, all signals equal | **Priority rule** | Isolation Forest | One-Class SVM | Autoencoder |
| --- | --- | --- | --- | --- | --- | --- |
| Heart rate +5 | 18 % (15 %) | 39 % (14 %) | **48 %** (11 %) | 45 % (18 %) | 32 % (15 %) | 30 % (17 %) |
| Heart rate +10 | 30 % (16 %) | 78 % (15 %) | **83 %** (15 %) | 73 % (17 %) | 74 % (15 %) | 55 % (17 %) |
| Breathing +3 | 20 % (16 %) | 54 % (14 %) | **55 %** (13 %) | 46 % (17 %) | 52 % (14 %) | 17 % (16 %) |
| HRV −30 % | 16 % (15 %) | 32 % (15 %) | 39 % (13 %) | 31 % (18 %) | 37 % (15 %) | **47 %** (16 %) |
| Several small changes | 21 % (18 %) | 55 % (20 %) | **68 %** (22 %) | 61 % (22 %) | 49 % (20 %) | 45 % (25 %) |
| Activity −50 % | 20 % (18 %) | 20 % (16 %) | 20 % (18 %) | 20 % (18 %) | 19 % (17 %) | 27 % (26 %) |
| Busy days, should be ignored | 19 % (16 %) | 23 % (11 %) | 25 % (14 %) | 23 % (12 %) | 19 % (12 %) | 23 % (16 %) |

EWMA found fewer changes than the priority rule in every row, and is in the result files.

What this means:

- **The priority rule finds far more than the same limits for everyone**, for heart rate, breathing, HRV and several small changes. It also raised the fewest flags on unchanged days (0.47 per week).
- **It is better than treating all signals equally** for heart rate, HRV and several small changes. For breathing the two are about equal.
- **Compared with Isolation Forest** it is better for heart rate +10, breathing and HRV. For heart rate +5 there is no clear difference.
- **The autoencoder is better for HRV** (8 points, interval 4 to 12), and weaker for heart rate and breathing.
- **With one flag per month** the priority rule still finds 72 % of heart rate +10. Isolation Forest finds 54 %.
- **A phone alone is weak.** It finds 27 % (11 %) of the activity drops.

What did not work:

- **Busy days are not ignored.** The priority rule should stay quiet, but it flagged 25 % instead of 14 %. No clear difference from the other methods was found.
- So the results support letting the vital signs decide. They do **not** show yet that movement and sleep improve the score. Step 16 therefore tests the rule with and without supporters.

By age, the priority rule finds 70 % (72–75, 9 people), 70 % (76–87, 39 people) and 58 % (88–99, 11 people) of the several small changes. The youngest and oldest groups are too small for a firm conclusion.

## Limits

- The changes were designed for the test. They are not medical events, and their sizes still need sources from the literature.
- This is a development result. The method was changed twice after looking at the same dataset, so these numbers can be too good. Only the TIHM test can confirm them.
- Many comparisons were made. An interval close to zero is weak evidence.
- The number of flags was not exactly equal for all methods on new people (0.75 per week for the same limits, 0.47 to 0.55 for the others).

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
| 15 | Priority rule, eight methods compared (version 3) | Done, settings frozen |
| 16 | Final test on real TIHM alerts, plan in `FINAL_TEST_PLAN.md` | **Next** |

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
python3 scripts/parameters.py
python3 scripts/pokeme_detector.py
python3 scripts/thesis_step15_prepare_data.py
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
