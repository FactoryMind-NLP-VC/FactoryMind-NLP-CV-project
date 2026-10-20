import pandas as pd
import pathlib
import sys

def load_ai4i(path: str):
    """Load the AI4I 2020 Predictive Maintenance CSV and return a DataFrame."""
    df = pd.read_csv(path)
    return df

def summarize(df: pd.DataFrame):
    summary = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": list(df.columns),
        "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
        "missing_counts": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    return summary

if __name__ == "__main__":
    # Path relative to project root
    base_path = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "ai4i_2020" / "predictive_maintenance.csv"
    if not base_path.is_file():
        print(f"[ERROR] AI4I file not found at {base_path}")
        sys.exit(1)
    df = load_ai4i(str(base_path))
    summary = summarize(df)
    print("--- AI4I 2020 Dataset Summary ---")
    for k, v in summary.items():
        print(f"{k}: {v}")
