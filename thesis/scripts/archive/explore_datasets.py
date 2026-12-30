#!/usr/bin/env python3
"""Read-only dataset inventory and sample-based profiling for a thesis project.

Usage:
  python explore_datasets.py
  python explore_datasets.py --sample-size 2000
  python explore_datasets.py --inspect TIHM_Dataset/Dataset/Labels.csv
  python explore_datasets.py --root /path/to/thesis

Creates dataset_audit/*.csv; never modifies source datasets.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import pandas as pd

DATA_EXTENSIONS = {".csv", ".xlsx"}
EXCLUDE_DIRS = {"dataset_audit", ".git", ".venv", "venv", "__pycache__"}
SIGNALS = {
    "heart_rate": ("heart_rate", "heartrate", "pulse", "scanwatch_hr", "_hr"),
    "spo2": ("spo2", "oxygen_saturation", "blood_oxygen", "oximetry"),
    "temperature": ("temperature", "temp"),
    "blood_pressure": ("blood_pressure", "systolic", "diastolic", "_bp"),
    "respiration": ("respiration", "respiratory", "breathing", "breath"),
    "movement": ("activity", "motion", "steps", "acceler", "gyro", "walking", "movement"),
    "sleep": ("sleep",),
    "labels": ("labels", "label", "anomaly", "alert", "target", "ground_truth"),
}
TIME_RE = re.compile(r"(^|[_ .])(time|date|datetime|timestamp)([_ .]|$)|timestamp|createdat", re.I)
ID_RE = re.compile(r"participant|patient|subject|person|user.?id|resident|individual|^id$", re.I)
LABEL_RE = re.compile(r"(^|[_ .])(label|target|anomaly|alert|class|event)([_ .]|$)", re.I)


def human_mb(n_bytes: int) -> float:
    return round(n_bytes / (1024 * 1024), 3)


def detect_delimiter(path: Path) -> str:
    with path.open("r", encoding="utf-8-sig", errors="replace") as file:
        sample = file.read(8192)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        header = next((line for line in sample.splitlines() if line.strip()), "")
        return max((",", ";", "\t", "|"), key=header.count)


def load_csv_sample(path: Path, rows: int) -> pd.DataFrame:
    delimiter = detect_delimiter(path)
    try:
        return pd.read_csv(path, sep=delimiter, nrows=rows, low_memory=False, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, sep=delimiter, nrows=rows, low_memory=False, encoding="latin-1")


def read_samples(path: Path, rows: int):
    """Yield (sheet_name, dataframe) tuples. CSV has no sheet name."""
    if path.suffix.lower() == ".csv":
        yield "", load_csv_sample(path, rows)
    else:
        with pd.ExcelFile(path, engine="openpyxl") as book:
            for sheet in book.sheet_names:
                yield sheet, pd.read_excel(book, sheet_name=sheet, nrows=rows)


def detected_signals(text: str) -> str:
    normalized = str(text).lower().replace("-", "_").replace(" ", "_")
    return ", ".join(
        name for name, keywords in SIGNALS.items()
        if any(keyword in normalized for keyword in keywords)
    )


def examples(series: pd.Series, limit: int = 3) -> str:
    vals = series.dropna().astype(str).drop_duplicates().head(limit)
    return " | ".join(val.replace("\n", " ")[:65] for val in vals)


def report_file(path: Path, root: Path, sample_size: int):
    relative = path.relative_to(root)
    dataset = relative.parts[0] if len(relative.parts) > 1 else "ROOT"
    common = {
        "dataset": dataset,
        "file": relative.as_posix(),
        "size_mb": human_mb(path.stat().st_size),
    }
    try:
        result = []
        profiles = []
        for sheet, df in read_samples(path, sample_size):
            key = f"{relative.as_posix()} :: {sheet}" if sheet else relative.as_posix()
            cols = [str(col) for col in df.columns]
            text_to_detect = f"{path.name} {' '.join(cols)}"
            result.append({
                **common,
                "table": key,
                "sample_rows": len(df),
                "n_columns": len(cols),
                "column_names": " | ".join(cols),
                "time_candidates": " | ".join(c for c in cols if TIME_RE.search(c)),
                "id_candidates": " | ".join(c for c in cols if ID_RE.search(c)),
                "label_candidates": " | ".join(c for c in cols if LABEL_RE.search(c)),
                "signal_hints": detected_signals(text_to_detect),
                "status": "OK",
            })
            for col in df.columns:
                series = df[col]
                numeric = pd.to_numeric(series, errors="coerce")
                # Display numeric statistics only when the sampled column is mostly numeric.
                num_fraction = numeric.notna().sum() / max(series.notna().sum(), 1)
                use_num = num_fraction >= 0.90 and numeric.notna().any()
                profiles.append({
                    "dataset": dataset,
                    "table": key,
                    "column": str(col),
                    "sample_dtype": str(series.dtype),
                    "sample_rows": len(series),
                    "missing_percent_sample": round(series.isna().mean() * 100, 2),
                    "unique_values_sample": series.nunique(dropna=True),
                    "examples_sample": examples(series),
                    "numeric_min_sample": numeric.min() if use_num else "",
                    "numeric_median_sample": numeric.median() if use_num else "",
                    "numeric_max_sample": numeric.max() if use_num else "",
                })
        return result, profiles
    except Exception as exc:
        error_row = {
            **common,
            "table": relative.as_posix(),
            "sample_rows": 0,
            "n_columns": 0,
            "column_names": "",
            "time_candidates": "",
            "id_candidates": "",
            "label_candidates": "",
            "signal_hints": "",
            "status": f"ERROR: {type(exc).__name__}: {str(exc)[:160]}",
        }
        return [error_row], []


def inspect(root: Path, user_path: str, rows: int):
    path = (root / user_path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Inspect path must be inside the thesis folder")
    if not path.is_file() or path.suffix.lower() not in DATA_EXTENSIONS:
        raise FileNotFoundError(f"Cannot find supported data file: {path}")
    for sheet, df in read_samples(path, rows):
        print(f"\nFILE: {path.relative_to(root)}" + (f" | SHEET: {sheet}" if sheet else ""))
        print(f"Sample rows: {len(df)} | Columns: {len(df.columns)}")
        print("\nCOLUMNS & TYPES:")
        print(df.dtypes.to_string())
        print("\nFIRST 5 ROWS:")
        with pd.option_context("display.max_columns", 30, "display.width", 160, "display.max_colwidth", 35):
            print(df.head(5).to_string(index=False))
        print("\nSAMPLE MISSING VALUES (%):")
        print((df.isna().mean() * 100).round(1).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--sample-size", type=int, default=1000, help="Rows sampled per CSV / Excel sheet")
    parser.add_argument("--inspect", type=str, help="Show a preview of one path relative to the thesis folder")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Thesis folder does not exist: {root}")
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")
    if args.inspect:
        inspect(root, args.inspect, args.sample_size)
        return

    paths = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in DATA_EXTENSIONS
        and not any(part in EXCLUDE_DIRS or part.startswith(".") for part in p.relative_to(root).parts)
    )
    if not paths:
        parser.error(f"No CSV or XLSX files found under {root}")

    inventory_rows, profile_rows = [], []
    print(f"Scanning {len(paths)} CSV/XLSX files (up to {args.sample_size} rows per file)...")
    for n, path in enumerate(paths, 1):
        inventory, profiles = report_file(path, root, args.sample_size)
        inventory_rows.extend(inventory)
        profile_rows.extend(profiles)
        if n % 50 == 0 or n == len(paths):
            print(f"  {n}/{len(paths)} files")

    out = root / "dataset_audit"
    out.mkdir(exist_ok=True)
    inventory = pd.DataFrame(inventory_rows)
    columns = pd.DataFrame(profile_rows)
    inventory.to_csv(out / "file_inventory.csv", index=False)
    columns.to_csv(out / "column_profiles.csv", index=False)

    summary = (inventory.groupby("dataset", sort=True, dropna=False)
               .agg(files=("file", "nunique"),
                    tables=("table", "size"),
                    size_mb=("size_mb", lambda x: round(sum(x.drop_duplicates()), 2)),
                    errors=("status", lambda x: int((x != "OK").sum())))
               .reset_index())
    # Use original file sizes rather than summing each Excel worksheet multiple times.
    sizes = inventory.drop_duplicates("file").groupby("dataset")["size_mb"].sum()
    summary["size_mb"] = summary["dataset"].map(sizes).round(2)
    summary.to_csv(out / "dataset_summary.csv", index=False)

    print("\nDATASET OVERVIEW (sample-based scan):")
    print(summary.to_string(index=False))
    print("\nPOTENTIALLY IMPORTANT FILES:")
    important = inventory[inventory["signal_hints"].str.contains("heart_rate|spo2|movement|labels", na=False)]
    for row in important.head(15).itertuples(index=False):
        print(f"  {row.table}  [{row.signal_hints}]")
    if len(important) > 15:
        print(f"  ...and {len(important) - 15} more (see file_inventory.csv)")

    print(f"\nReports written to: {out}")
    print("  dataset_summary.csv   -> number and size of files per dataset")
    print("  file_inventory.csv    -> paths, columns, timestamp/ID/label candidates")
    print("  column_profiles.csv   -> sampled data types, missingness and example values")
    print("\nIMPORTANT: Counts, missingness, and ranges are based only on the first")
    print(f"{args.sample_size} rows per file; they are NOT full-dataset statistics.")


if __name__ == "__main__":
    main()
