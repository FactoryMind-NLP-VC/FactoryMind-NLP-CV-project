# FactoryMind v2 — External Dataset & End-to-End Evaluation Summary

## 1. Dataset Isolation, Licenses & Checksums

All external datasets were placed under `data/external/` (added to `.gitignore`) with zero mixing between train/calibration and test splits, and the 6 packaging defect classes (`normal`, `cap_tilted`, `label_skewed_wrinkled`, `dent`, `low_fill`, `missing_seal`) were kept untouched.

| Module | Dataset / Source | Path | License | SHA256 (prefix) | Split / Role |
|---|---|---|---|---|---|
| **CV** | Own Packaging Photos | `data/raw/own_photos` | Internal Coursework | — | Train=14, Val=3, Test=6 (13 pHash near-dups dropped; session-stratified) |
| **TS** | UCI AI4I 2020 | `data/external/ts/ai4i2020.csv` | CC BY 4.0 | `dc6630cd9b1f0f85...` | 10,000 rows: Train=6,000 / Val=2,000 / Test=2,000 (stratified) |
| **NLP** | NHTSA Complaints (500-row sample) | `data/external/nlp/nhtsa_external_sample.csv` | Public Domain | `8c4ff53664d898a0...` | External smoke eval only (100 texts; 6-class labels untouched) |
| **RAG** | NIST AMS 100-40 PDF | `data/external/rag_sops/NIST_AMS_100_40.pdf` | Public Domain | `a3414b61196f4cee...` | 31 pages extracted, 45 total indexed chunks (with 5 SOPs) |

### External Download Blockers
* **VisA (`VisA_20220922.tar`)**: Reachable (HTTP 200, ~1.84 GB) at ~0.31 MB/s — skipped full download due to size/bandwidth.
* **MVTec AD (`bottle.tar.xz`)**: Returned HTTP 404 on the direct mirror; requires manual license acceptance on `mvtec.com`.
* **HuggingFace Work Order dataset**: Returned HTTP 401 Unauthorized; used local public-domain NHTSA complaints sample instead.

---

## 2. Per-Module Evaluation Metrics

### Computer Vision (`backend/cv/`)
* **PatchCore (Normal-Only Training + Val Calibration + Held-Out Test):**
  * Train: 1 normal image (784 patches → 78 coreset patches at `0.1` ratio, dim 1536)
  * Validation threshold: `48.6216` (val F1 = `0.80`, recall = `1.0`, precision = `0.6667`)
  * Held-out Test: **Image AUROC = `1.0`**, **Image PR-AUC = `1.0`**
  * Heatmap panel: `artifacts/external_eval/patchcore_test_panel.png`
* **EfficientNet-B0 (6-Class Checkpoint Evaluation):**
  * Held-out Test (6 images): Accuracy = `0.1667`, Macro-F1 = `0.0476`
  * Grad-CAM overlay: `artifacts/external_eval/gradcam_test.png`

### Time-Series / Sensor ML (`backend/ts/`, AI4I 2020)
* **Supervised Machine Failure (Test `n=2,000`):**
  * Logistic Regression: ROC-AUC = `0.9254`, PR-AUC = `0.412`, F1 = `0.4516`
  * Random Forest: ROC-AUC = `0.9745`, PR-AUC = `0.8735`, F1 = `0.8788`
  * LightGBM: **ROC-AUC = `0.9771`**, **PR-AUC = `0.8951`**, F1 = `0.8485`
* **Supervised Failure Modes (One-vs-Rest LightGBM):** `HDF` F1=`1.0`, `PWF` F1=`0.9744`, `OSF` F1=`0.9744`, `TWF` F1=`0.1455`, `RNF` F1=`0.0091` (random by construction).
* **Unsupervised Anomaly Detection (Fit on Normal Train Only):**
  * Isolation Forest: Test ROC-AUC = `0.8397`, PR-AUC = `0.1273`
  * Local Outlier Factor (LOF): Test ROC-AUC = `0.8925`, PR-AUC = `0.3711`
* **SHAP Plot:** `artifacts/external_eval/ai4i_shap.png`

### NLP (`backend/nlp/`)
* Internal bilingual baseline Macro-F1: `1.0`
* External smoke check (`n=100` NHTSA `summary` rows): detected `99` `en` / `1` `mixed`, `15` samples with extracted entities.

### RAG (`backend/rag/`)
* Extracted `31/31` non-empty pages from `NIST_AMS_100_40.pdf`, indexed `45` total chunks.
* Top hit for `"manufacturing prognostics health management"`: `NIST-AMS-100-40-P9#c0`.
* Grounded citation check: **passed (`true`)**; ungrounded number claim (`99.9%`): **abstained (`true`, `"cannot determine"`)**.

---

## 3. End-to-End Agent, Guardrails, API & Pytest Verification

* **Investigation Agent:**
  * Normal case (`CAP-01` / `BATCH-205`): `INV-3FA55B`, `status="completed"`, `audit_steps=5`, `confidence_band="high"`, finding: `"Reject rate on CAP-01 reached 2.61% (baseline 2.0%)."`
  * Abstention case (`UNKNOWN-99`): `INV-AB01BC`, `status="abstained"`, `finding="cannot determine"`, `reason="mismatched_join"`.
* **Guardrails:** `blocked_unlisted_tool=true`, `injection_flagged=true`, `injection_redacted=true`, `mismatched_join_blocked=true`.
* **FastAPI Endpoints (`TestClient`):** `/v1/health` (200), `/v1/overview` (200), `/v1/nlp/analyze` (200, linked `CAP-01`, predicted `cap_misalignment`), `/v1/rag/search` (200, 3 hits), `/v1/investigations` (200), `/review` (200), `/export` (200, `1685` bytes PDF).
* **Pytest Suite (`run_project.py --test`):** **68 passed, 3 warnings** in `198.11s`.

---

## 4. Generated Artifacts
* `artifacts/external_eval/step3_metrics.json`
* `artifacts/external_eval/step4_metrics.json`
* `artifacts/external_eval/patchcore_test_panel.png`
* `artifacts/external_eval/gradcam_test.png`
* `artifacts/external_eval/ai4i_shap.png`
* `artifacts/external_eval/sample_investigation.pdf`
* `reports/external_eval_summary.md`
