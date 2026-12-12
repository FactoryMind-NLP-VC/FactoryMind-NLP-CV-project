"""AI4I 2020 loading + feature engineering (Plan 2.2)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RENAME = {
    "UDI": "udi", "Product ID": "product_id", "Type": "type",
    "Air temperature [K]": "air_temp_k", "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rot_speed_rpm", "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min", "Machine failure": "machine_failure",
}
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
RAW = ["air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min"]
ENGINEERED = ["temp_diff_k", "power_w", "wear_torque"]
TYPE_DUMMIES = ["type_L", "type_M", "type_H"]
FEATURES = RAW + ENGINEERED + TYPE_DUMMIES
REGIME_FEATURES = RAW  # operating-regime clustering uses raw process variables only


def load_ai4i(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns=RENAME)
    missing = [c for c in RAW + ["type", "machine_failure"] + MODES if c not in df.columns]
    if missing:
        raise ValueError(f"AI4I file missing columns: {missing}")
    return add_features(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["temp_diff_k"] = df["process_temp_k"] - df["air_temp_k"]            # heat-dissipation driver
    df["power_w"] = df["torque_nm"] * df["rot_speed_rpm"] * 2 * np.pi / 60  # power-failure driver
    df["wear_torque"] = df["tool_wear_min"] * df["torque_nm"]              # overstrain driver
    for t in "LMH":
        df[f"type_{t}"] = (df["type"] == t).astype(int)
    return df


def split_xy(df: pd.DataFrame, target: str, seed: int = 42):
    """Stratified 60/20/20 train/val/test. Failure-mode flags, UDI and Product ID
    are NEVER features (they would leak the label: machine_failure = OR of the modes)."""
    X, y = df[FEATURES], df[target]
    assert not set(MODES + ["machine_failure", "udi", "product_id"]) & set(X.columns)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te
