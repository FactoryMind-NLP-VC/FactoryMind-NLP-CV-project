# FactoryMind v2 - Member 2: Time-Series, Classical ML & Evidence Store

Covers Plan Section 4, Section 2.3 and Screens A (Data Intake) and B (Quality Timeline).

## Layout
| Path | What |
|---|---|
| `backend/ts/synth_timeline.py` | Line timeline generator with 5 root-cause signatures + ground-truth incidents; AI4I-shaped stand-in (tests only) |
| `backend/ts/features.py` | AI4I loading, engineered features (temp diff, power, wear*torque), leakage-safe stratified 60/20/20 split |
| `backend/ts/supervised.py` | LogReg / RandomForest / LightGBM, class weights or train-only SMOTE, validation-chosen threshold, OvR failure modes, SHAP |
| `backend/ts/anomaly.py` | IsolationForest, LOF, OneClassSVM, rolling-z on windows; KMeans + GMM regimes (Silhouette, Davies-Bouldin), PCA 2D |
| `backend/ts/changepoint.py` | PELT, BinSeg (ruptures), CUSUM, detection-delay scoring vs injected incidents |
| `backend/ts/spc.py` | Variable-n p-chart and EWMA chart |
| `backend/ts/stats.py` | Wilson CI, two-proportion z-test |
| `backend/ts/incident_classifier.py` | Fused-feature cause classifier (5 causes + undeterminable); demo data is a PLACEHOLDER |
| `backend/evidence/schema.py` | SQLite tables: upload, ingestion, ingestion_flag, quality_event, signal_sample, investigation, evidence_item |
| `backend/ingestion/ingest.py` | CSV ingestion; flags missing / out-of-order / assumed-UTC timestamps, invalid counts, duplicates; never repairs |
| `backend/ingestion/analytics.py` | Bucketed timeline (Wilson bands, p-chart, EWMA, PELT) and pre/during/post comparison, SKU+shift standardised |
| `backend/ingestion/api.py` | `POST /v1/uploads`, `POST /v1/ingestions`, `GET /v1/lines/{id}/quality`, plus investigations endpoints |
| `frontend/trends/app.py` | Streamlit Screens A and B |

## Run
    pip install -r requirements.txt
    python run_demo.py data/ai4i2020.csv        # real UCI AI4I 2020 file; omit the path for the synthetic stand-in
    pytest -q
    uvicorn backend.ingestion.api:app --port 8000
    streamlit run frontend/trends/app.py

All API calls need an `X-Tenant-ID` header; tenant scope is never read from bodies.

## Things to state in your report
* AI4I labels follow synthetic rules (HDF/PWF/OSF are deterministic functions of the features, TWF/RNF are random).
  Results validate the method, not live plant forecasting. Failure-mode flags, UDI and Product ID are excluded from features.
* Thresholds are chosen on validation data only; SMOTE is applied to the training split only.
* SPC Phase-I baseline = first 20% of buckets by default (`baseline_buckets` param). Verify it is in control.
* Incident comparison uses direct standardisation over (SKU, shift) strata present in all three periods; the Wilson CI uses
  an effective n derived from the standardised variance (an approximation - say so).
* `true_cause` / `in_incident` in the synthetic timeline are evaluation labels, never features.
* The `incident_classifier` demo data is synthetic placeholder until Members 1 and 3 deliver CV scores and document similarity.
