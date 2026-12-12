"""Synthetic production-line timeline with five injected root-cause signatures
and known ground truth (Plan 2.1), plus an AI4I-shaped stand-in for offline tests."""
from __future__ import annotations
import numpy as np
import pandas as pd

CAUSES = ["cap_misalignment", "torque_drift", "label_feed_jam",
          "fill_level_variation", "inspection_calibration_drift"]
SKUS = ["SKU-A", "SKU-B", "SKU-C"]
SIGNALS = ["capping_torque_nm", "fill_ml", "label_jams", "inspection_offset"]


def _shift(hour: int) -> str:
    return "S1" if 6 <= hour < 14 else "S2" if 14 <= hour < 22 else "S3"


def generate_timeline(days: int = 21, interval_min: int = 30, seed: int = 42,
                      base_reject: float = 0.02, tenant_id: str = "demo",
                      line_id: str = "LINE-1", asset_id: str = "FILLER-01"):
    """Returns (timeline_df, incidents_df).

    `true_cause` / `in_incident` are ground truth for EVALUATION ONLY - never features.
    The first ~1/6 of the timeline is incident-free (SPC Phase-I baseline).
    """
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-05", periods=days * 24 * 60 // interval_min,
                       freq=f"{interval_min}min", tz="UTC")
    n = len(ts)
    df = pd.DataFrame({"tenant_id": tenant_id, "line_id": line_id, "asset_id": asset_id,
                       "timestamp_utc": ts})
    df["shift"] = [_shift(h) for h in ts.hour]
    block = (np.arange(n) * interval_min // 240)           # 4-hour SKU runs
    df["sku"] = [SKUS[b % 3] for b in block]
    df["batch_id"] = [f"B{t:%Y%m%d}-{s}-{k[-1]}-{b}" for t, s, k, b in zip(ts, df["shift"], df["sku"], block)]
    df["produced"] = rng.poisson(300, n) + np.where(df["shift"] == "S3", -60, 0)

    torque = rng.normal(2.5, 0.08, n)
    fill = rng.normal(500, 1.5, n)
    jams = rng.poisson(0.2, n).astype(float)
    offset = rng.normal(0, 0.02, n)
    p = np.full(n, base_reject)
    cause_col = np.array(["none"] * n, dtype=object)

    slot = n // 6
    if slot < 100:
        raise ValueError("timeline too short for 5 incidents: need >= 600 intervals (e.g. 13+ days at 30 min)")
    order = list(rng.permutation(CAUSES))
    rows = []
    for i, cause in enumerate(order):
        s = (i + 1) * slot + int(rng.integers(10, 50))
        e = min(s + int(rng.integers(24, 49)), (i + 2) * slot - 20, n)
        m = e - s
        ramp = np.linspace(0, 1, m)
        if cause == "cap_misalignment":
            torque[s:e] = rng.normal(2.5, 0.08 * 3, m); p[s:e] += 0.05
        elif cause == "torque_drift":
            torque[s:e] += 0.6 * ramp; p[s:e] += 0.06 * ramp
        elif cause == "label_feed_jam":
            jams[s:e] = rng.poisson(3.0, m); p[s:e] += 0.04
        elif cause == "fill_level_variation":
            fill[s:e] = rng.normal(500, 1.5 + 4.5 * ramp, m); p[s:e] += 0.04
        elif cause == "inspection_calibration_drift":
            offset[s:e] += 0.25 * ramp; p[s:e] += 0.05 * ramp
        cause_col[s:e] = cause
        rows.append(dict(incident_id=f"INC-{i+1}", cause=cause, start_idx=s, end_idx=e,
                         start_ts=ts[s], end_ts=ts[e - 1]))
    df["capping_torque_nm"], df["fill_ml"] = torque, fill
    df["label_jams"], df["inspection_offset"] = jams, offset
    df["rejected"] = rng.binomial(df["produced"].clip(lower=1), np.clip(p, 0, 1))
    df["true_cause"] = cause_col
    df["in_incident"] = (cause_col != "none").astype(int)
    return df, pd.DataFrame(rows)


def make_ai4i_like(n: int = 10000, seed: int = 0) -> pd.DataFrame:
    """OFFLINE STAND-IN shaped like UCI AI4I 2020 (same columns / failure rules).
    For tests and dry runs only - use the real CSV for reported results."""
    rng = np.random.default_rng(seed)
    typ = rng.choice(list("LMH"), n, p=[0.6, 0.3, 0.1])
    air = 300 + np.cumsum(rng.normal(0, 0.05, n)); air = 300 + (air - air.mean()) / (air.std() + 1e-9) * 2
    proc = air + 10 + rng.normal(0, 1, n)
    rpm = np.clip(rng.normal(1540, 150, n), 1168, 2886)
    tq = np.clip(rng.normal(40, 6, n), 3, 77)
    wear = rng.integers(0, 254, n).astype(float)
    thr = np.select([typ == "L", typ == "M"], [11000, 12000], 13000)
    twf = ((wear >= 200) & (wear <= 240) & (rng.random(n) < 0.03)).astype(int)
    hdf = (((proc - air) < 8.6) & (rpm < 1380)).astype(int)
    power = tq * rpm * 2 * np.pi / 60
    pwf = ((power < 3500) | (power > 9000)).astype(int)
    osf = (wear * tq > thr).astype(int)
    rnf = (rng.random(n) < 0.001).astype(int)
    fail = ((twf + hdf + pwf + osf + rnf) > 0).astype(int)
    return pd.DataFrame({"UDI": np.arange(1, n + 1), "Product ID": [f"{t}{i}" for i, t in enumerate(typ)],
                         "Type": typ, "Air temperature [K]": air, "Process temperature [K]": proc,
                         "Rotational speed [rpm]": rpm, "Torque [Nm]": tq, "Tool wear [min]": wear,
                         "Machine failure": fail, "TWF": twf, "HDF": hdf, "PWF": pwf, "OSF": osf, "RNF": rnf})
