# Scripts

Run every script from the folder `thesis`, for example `python3 scripts/thesis_step15_method_comparison.py`.

## Use again

| File | What it does |
| --- | --- |
| `pokeme_detector.py` | The detector. All later steps and the app logic build on it |
| `thesis_step15_method_comparison.py` | Compares the methods on RESILIENT. Run it after every change to the detector |

## `data_checks`: only when a dataset changes

| File | What it does |
| --- | --- |
| `thesis_step12_data_check.py` | Counts usable days for each signal |
| `thesis_step13_authenticity.py` | Compares the files with the official ones |
| `thesis_step14_age_groups.py` | Counts people in each age group |

## `archive`: finished, do not change

The first exploration and steps 4 to 11: the activity-only method and the check-in simulation. Keep them, because they show how the method developed. The links in this folder point to the data and the results, so the scripts still run.
