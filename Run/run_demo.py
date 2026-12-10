"""End-to-end Member 2 demo. Usage: python run_demo.py [path/to/ai4i2020.csv]
Without a path, an AI4I-SHAPED SYNTHETIC stand-in is used (numbers are NOT real AI4I results)."""
import os, sys, json
import numpy as np, pandas as pd
from backend.ts import features, supervised, anomaly, spc, changepoint, incident_classifier as ic
from backend.ts.synth_timeline import generate_timeline, make_ai4i_like, SIGNALS

OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 160, "display.float_format", "{:.3f}".format)

# ---- AI4I supervised
path = sys.argv[1] if len(sys.argv) > 1 else None
raw = pd.read_csv(path) if path else make_ai4i_like()
df = features.add_features(raw.rename(columns=features.RENAME))
print(f"== AI4I ({'REAL' if path else 'SYNTHETIC STAND-IN'}), n={len(df)}, failures={df.machine_failure.sum()}")
models, res, (Xte, yte) = supervised.train_machine_failure(df)
print(res[["roc_auc", "pr_auc", "precision", "recall", "f1"]]); res.to_csv(f"{OUT}/ai4i_binary_metrics.csv")
res_s = supervised.train_machine_failure(df, smote=True)[1]
print("\nSMOTE (train-only):"); print(res_s[["roc_auc", "pr_auc", "precision", "recall", "f1"]])
modes = supervised.train_failure_modes(df); print("\nFailure modes (OvR LightGBM):"); print(modes[["n_pos", "pr_auc", "f1"]])
modes.to_csv(f"{OUT}/ai4i_mode_metrics.csv")
supervised.shap_summary(models["lightgbm"], Xte, f"{OUT}/shap_lightgbm.png")

# ---- regimes
m, k, pca = anomaly.cluster_regimes(df, features.REGIME_FEATURES)
print(f"\nRegimes (best KMeans k={k} by silhouette):"); print(m)

# ---- synthetic line timeline: anomalies, SPC, change points
tl, inc = generate_timeline()
base_n = int(len(tl) / 6)
scores, _ = anomaly.run_window_detectors(tl, SIGNALS, base_n)
print("\nWindow anomaly detectors (fit on baseline only):")
print(evaluate := anomaly.evaluate_detectors(scores, tl["in_incident"].to_numpy(), base_n))
rate = (tl.rejected / tl.produced).to_numpy()
starts, ends = inc.start_idx.tolist(), inc.end_idx.tolist()
for name, cps in [("PELT", changepoint.detect_pelt(rate)), ("BinSeg", changepoint.detect_binseg(rate, n_bkps=10)),
                  ("CUSUM", [a["est_start_idx"] for a in changepoint.cusum(rate, base_n, k=0.5, h=5)])]:
    print(name, {k_: v for k_, v in changepoint.detection_delays(starts, cps, ends).items() if k_ != "detected"})
pc, ew = spc.p_chart(tl.rejected, tl.produced, base_n), spc.ewma_chart(tl.rejected, tl.produced, base_n)
inwin = tl.in_incident.to_numpy().astype(bool)
for nm, c in [("p-chart", pc), ("EWMA", ew)]:
    a = c.alarm.to_numpy(); print(f"{nm}: alarms in-incident={a[inwin].mean():.2f}  alarms in-control (post-baseline)={a[~inwin][base_n:].mean():.3f}")

# ---- fused incident classifier (demo placeholder data)
_, r = ic.train_incident_classifier(ic.make_demo_fused()); print(f"\nIncident classifier (PLACEHOLDER fused data) macro-F1={r['macro_f1']:.3f}")
tl.to_csv(f"{OUT}/synthetic_timeline.csv", index=False); inc.to_csv(f"{OUT}/synthetic_incidents.csv", index=False)
