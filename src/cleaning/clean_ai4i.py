# -*- coding: utf-8 -*-
"""AI4I 2020 Predictive Maintenance – optional cleaning script.

The AI4I CSV is already clean (no missing values, no duplicates).
Running this script simply copies the raw file to ``data/processed/ai4i/``
so downstream pipelines can rely on a uniform ``processed`` folder layout.

The copy is performed **only** when the ``--write`` flag is supplied.
Otherwise the script prints a dry‑run message and exits.
"""

import argparse
import pathlib
import shutil

RAW = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "ai4i_2020"
PROC = pathlib.Path(__file__).resolve().parents[2] / "data" / "processed" / "ai4i"

def main(write: bool = False, overwrite: bool = False) -> None:
    src = RAW / "predictive_maintenance.csv"
    if not src.is_file():
        raise FileNotFoundError(f"AI4I source not found: {src}")
    if write:
        PROC.mkdir(parents=True, exist_ok=True)
        dst = PROC / src.name
        if dst.is_file() and not overwrite:
            print(f"[WARN] Destination {dst} already exists. Use --overwrite to replace it.")
            return
        shutil.copyfile(src, dst)
        print(f"[INFO] AI4I file copied to {dst}")
    else:
        print("[DRY-RUN] No file written. Use --write to copy the raw CSV to data/processed/ai4i/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optional AI4I cleaning / copy script.")
    parser.add_argument("--write", action="store_true", help="Write the processed copy.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing destination file if it exists.")
    args = parser.parse_args()
    main(write=args.write, overwrite=args.overwrite)
