# -*- coding: utf-8 -*-
"""SECOM dataset cleaning helper.

The SECOM CSV (``data/raw/secom/uci-secom.csv``) is largely clean but has a large
number of columns with high missingness.  This script **does not drop** any
columns automatically – it merely reports the situation and optionally performs
median imputation on numeric columns that have *less than* 30 % missing values.
The target label column ``Pass/Fail`` is never touched.

Running the script without arguments prints a summary and **does not write**
any files.  Use ``--write`` to create a cleaned copy under
``data/processed/secom/``.
"""

import argparse
import pathlib
import pandas as pd

RAW = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "secom"
PROC = pathlib.Path(__file__).resolve().parents[2] / "data" / "processed" / "secom"

# Columns identified in the validation report as having >30 % missing values.
HIGH_MISS = {
    "72", "73", "85", "109", "110", "111", "112",
    "157", "158", "220", "244", "245", "246", "247",
    "292", "293", "345", "346", "358", "382", "383", "384",
    "385", "492", "516", "517", "518", "519", "578", "579", "580", "581",
}

def median_impute(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Impute missing values in *cols* with the column median (numeric only)."""
    for c in cols:
        median = df[c].median(skipna=True)
        df[c].fillna(median, inplace=True)
    return df

def main(write: bool = False, overwrite: bool = False) -> None:
    src = RAW / "uci-secom.csv"
    df = pd.read_csv(src)

    # Determine numeric columns that are *not* high‑missingness and need imputation.
    numeric_cols = [c for c in df.select_dtypes(include=["number"]).columns
                    if c not in HIGH_MISS and df[c].isnull().mean() > 0]

    if numeric_cols:
        print(f"Median-imputing {len(numeric_cols)} numeric columns with <30% missing: {numeric_cols}")
        df = median_impute(df, numeric_cols)
    else:
        print("No numeric columns require median imputation.")

    if write:
        PROC.mkdir(parents=True, exist_ok=True)
        out_path = PROC / "uci-secom_cleaned.csv"
        if out_path.is_file() and not overwrite:
            print(f"[WARN] Destination {out_path} already exists. Use --overwrite to replace it.")
            return
        df.to_csv(out_path, index=False)
        print(f"[INFO] Cleaned SECOM written to {out_path}")
    else:
        print("[DRY‑RUN] No file written. Use --write to create a cleaned copy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SECOM cleaning script.")
    parser.add_argument("--write", action="store_true", help="Write cleaned CSV to data/processed/secom/")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing destination file if it exists.")
    args = parser.parse_args()
    main(write=args.write, overwrite=args.overwrite)
