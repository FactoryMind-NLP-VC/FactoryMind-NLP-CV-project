# -*- coding: utf-8 -*-
"""Data‑quality analysis for FactoryMind datasets.

Runs under the project's virtual environment (Python 3.14).
The script inspects:
* AI4I 2020 Predictive Maintenance dataset
* SECOM dataset
* The five NHTSA CSV files (complaints, investigations, ratings, recalls, car_models)

For each file it reports:
- Row / column counts
- Column names & pandas dtype
- Missing‑value counts & percentages
- Blank‑string counts (for object columns)
- Exact duplicate‑row count (computed via row‑hash set)
- Noted target / identifier columns (heuristic)
- Any obvious data‑quality warnings

The results are written to ``reports/validation_report.md``.
"""

import pathlib
import pandas as pd
import hashlib
from typing import Dict, List, Tuple

RAW_ROOT = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw"
REPORT_PATH = pathlib.Path(__file__).resolve().parents[2] / "reports" / "validation_report.md"

CHUNKSIZE = 100_000  # memory‑friendly for large NHTSA files

def _row_hash(row: pd.Series) -> str:
    """Return a stable hash string for a dataframe row.
    Uses SHA256 on the UTF‑8 representation of the concatenated values.
    ``NaN`` is represented by the string ``'<NA>'``.
    """
    # Convert each element to string, handling NaN specially
    parts = []
    for v in row:
        if pd.isna(v):
            parts.append("<NA>")
        else:
            parts.append(str(v))
    joined = "|".join(parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()

def analyze_csv(path: pathlib.Path, chunksize: int = CHUNKSIZE) -> Dict:
    """Analyse a CSV file in a memory‑conscious way.

    Returns a dictionary containing all statistics needed for the markdown report.
    """
    stats: Dict = {
        "path": str(path),
        "rows": 0,
        "columns": 0,
        "column_names": [],
        "dtypes": {},
        "missing_counts": {},
        "blank_counts": {},  # only for object columns
        "duplicate_rows": 0,
        "duplicate_method": "full‑set hash (exact)",
    }
    # Duplicate detection using a temporary SQLite DB to keep memory usage bounded.
    import sqlite3, tempfile, os
    temp_db = tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite")
    conn = sqlite3.connect(temp_db.name)
    cur = conn.cursor()
    cur.execute("CREATE TABLE hashes (h TEXT PRIMARY KEY)")
    # Process file in chunks
    for i, chunk in enumerate(pd.read_csv(path, chunksize=chunksize)):
        if i == 0:
            stats["columns"] = len(chunk.columns)
            stats["column_names"] = list(chunk.columns)
            stats["dtypes"] = {c: str(dt) for c, dt in chunk.dtypes.items()}
            # initialise per‑column counters
            for col in chunk.columns:
                stats["missing_counts"][col] = 0
                if chunk[col].dtype == "object":
                    stats["blank_counts"][col] = 0
        # Row count
        rows_this = len(chunk)
        stats["rows"] += rows_this
        # Missing values
        miss = chunk.isnull().sum()
        for col, cnt in miss.items():
            stats["missing_counts"][col] += int(cnt)
        # Blank strings (only object columns) – count empty and whitespace‑only strings
        obj_cols = [c for c in chunk.columns if chunk[c].dtype == "object"]
        if obj_cols:
            blanks = (chunk[obj_cols] == "").sum()
            # Count whitespace‑only strings safely per column
            whitespace_counts = {}
            for col in obj_cols:
                series = chunk[col]
                ws = series.apply(lambda x: isinstance(x, str) and x.strip() == "").sum()
                whitespace_counts[col] = ws
            for col in obj_cols:
                stats["blank_counts"][col] += int(blanks[col]) + int(whitespace_counts[col])


        # Duplicate detection via SQLite (hash per row)
        for _, row in chunk.iterrows():
            h = _row_hash(row)
            try:
                cur.execute("INSERT INTO hashes (h) VALUES (?)", (h,))
            except sqlite3.IntegrityError:
                stats["duplicate_rows"] += 1
        conn.commit()
    conn.close()
    # Remove temporary DB file
    try:
        os.remove(temp_db.name)
    except OSError:
        pass
    return stats

def format_percent(num: int, denom: int) -> str:
    if denom == 0:
        return "0%"
    return f"{num/denom:.2%}"

def generate_report(analyses: List[Dict]):
    lines = []
    lines.append("# FactoryMind – Data‑Quality Validation Report")
    lines.append("")
    lines.append(f"Generated on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    for a in analyses:
        lines.append(f"## Dataset: `{a['path']}`")
        lines.append("")
        lines.append(f"**Rows:** {a['rows']}  ")
        lines.append(f"**Columns:** {a['columns']}  ")
        lines.append("")
        # Column table
        lines.append("| Column | dtype | Missing | % Missing | Blank strings | % Blank |")
        lines.append("|--------|-------|---------|----------|---------------|---------|")
        for col in a["column_names"]:
            miss = a["missing_counts"][col]
            miss_pct = format_percent(miss, a["rows"])
            blank = a["blank_counts"].get(col, 0)
            blank_pct = format_percent(blank, a["rows"]) if a["blank_counts"] else "0%"
            dtype = a["dtypes"][col]
            lines.append(f"| {col} | {dtype} | {miss} | {miss_pct} | {blank} | {blank_pct} |")
        lines.append("")
        lines.append(f"**Exact duplicate rows:** {a['duplicate_rows']} (detected with {a['duplicate_method']})")
        lines.append("")
        # Heuristic target / identifier detection
        target = None
        identifier = None
        if "Machine failure" in a["column_names"]:
            target = "Machine failure"
        if "Pass/Fail" in a["column_names"]:
            target = "Pass/Fail"
        # Simple heuristic for NHTSA tables – look for columns ending with '_id' or containing 'Number'
        id_candidates = [c for c in a["column_names"] if c.lower().endswith('_id') or 'number' in c.lower()]
        if id_candidates:
            identifier = ", ".join(id_candidates[:2])
        lines.append("**Inferred target column:** " + (target or "(none identified)"))
        lines.append("**Inferred identifier column(s):** " + (identifier or "(none identified)"))
        lines.append("")
        # Simple warnings – high missingness (>30%) or unexpected dtypes
        warnings: List[str] = []
        for col in a["column_names"]:
            miss_pct = a["missing_counts"][col] / a["rows"] if a["rows"] else 0
            if miss_pct > 0.30:
                warnings.append(f"Column `{col}` has >30% missing values ({miss_pct:.0%}).")
            # suspicious mixed types – object dtype with many numeric‑looking strings
            if a["dtypes"][col] == "object":
                # peek first 100 non‑null values
                sample = pd.read_csv(a["path"], usecols=[col], nrows=5000).dropna().head(100)
                num_numeric = pd.to_numeric(sample[col], errors='coerce').notnull().sum()
                if num_numeric / len(sample) > 0.8:
                    warnings.append(f"Column `{col}` is object type but appears numeric ({num_numeric}% of sample).")
        if warnings:
            lines.append("**Data‑quality warnings:**")
            for w in warnings:
                lines.append(f"- {w}")
            lines.append("")
        lines.append("---\n")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {REPORT_PATH}")

def main():
    datasets = []
    # AI4I
    datasets.append(RAW_ROOT / "ai4i_2020" / "predictive_maintenance.csv")
    # SECOM
    datasets.append(RAW_ROOT / "secom" / "uci-secom.csv")
    # NHTSA files
    nhtsa_dir = RAW_ROOT / "nhtsa"
    for fname in ["complaints.csv", "investigations.csv", "ratings.csv", "recalls.csv", "car_models.csv"]:
        datasets.append(nhtsa_dir / fname)
    analyses = []
    for p in datasets:
        if not p.is_file():
            print(f"Skipping {p.name} (not found on disk) …")
            continue
        print(f"Analyzing {p} …")
        analyses.append(analyze_csv(p))
    if analyses:
        generate_report(analyses)
    else:
        print("[WARN] No datasets found to analyze.")

if __name__ == "__main__":
    main()
