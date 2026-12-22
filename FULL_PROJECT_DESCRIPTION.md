# FactoryMind v2 — Complete Project Description

> **One-Sentence Summary:**  
> FactoryMind v2 is a multimodal factory quality-control and root-cause investigation platform that combines **Computer Vision**, **Bilingual NLP (English, Arabic, Arabizi)**, **Supervised & Unsupervised Machine Learning**, **Hybrid RAG**, and a **Guardrailed Investigation Agent** behind a FastAPI backend and web/dashboard UI.

---

## 1. System Architecture (Plain-English Overview)

```mermaid
flowchart TD
    A["1. Raw Factory Inputs (Product Photos, Sensor CSVs, Quality Logs, Bilingual Notes, SOP Manuals)"] --> B["2. Hygiene & Normalization (pHash Dedup, CLAHE Lighting Fix, Timestamp Validation, Arabic/Arabizi Cleaning)"]
    B --> C["3. Computer Vision (PatchCore Anomaly Maps + EfficientNet-B0 Defect Classifier + Grad-CAM)"]
    B --> D["4. Sensor & Time-Series Analytics (Supervised Failure Models + Unsupervised Anomaly, Change-Point & SPC)"]
    B --> E["5. Bilingual NLP & RAG (Ticket Cause Classifier, NER + Asset Linking, Topic Clustering, Hybrid BM25/FAISS Search)"]
    C --> F["6. Investigation Agent (Audited Tool Calls, Prompt-Injection Sanitizer, Cross-Modal Join Check)"]
    D --> F
    E --> F
    F --> G["7. Grounded Answer & Citation Verifier (Checks Every ID & Number Against Evidence or Abstains)"]
    G --> H["8. Engineer Review, Dashboards & PDF Report Export"]
```

### Description of the Figure
1. **Raw Factory Inputs:** The system ingests product photos, machine sensor and reject-rate CSVs, bilingual operator notes/tickets (English, Egyptian Arabic, Arabizi), and Standard Operating Procedures (SOPs).
2. **Hygiene & Normalization:** Photos are deduplicated with perceptual hashing (`pHash`), cropped, and lighting-corrected (`CLAHE`). CSV timestamps are validated and stored in SQLite without silent repair. Bilingual text is normalized (diacritics removed, digits converted, Arabizi mapped, engineering units unified).
3. **Computer Vision:** Unsupervised **PatchCore** detects abnormal regions on product photos without needing defect labels, while supervised **EfficientNet-B0** classifies 6 packaging defect types and generates **Grad-CAM** visual explanations.
4. **Sensor & Time-Series Analytics:** Supervised models predict machine failure and root causes, while unsupervised detectors (Isolation Forest, LOF, One-Class SVM, PELT, CUSUM, SPC charts) catch anomalies and exact shift points.
5. **Bilingual NLP & RAG:** NLP classifies ticket causes, extracts 6 entity types, links machine names to canonical IDs, and discovers ticket topics. RAG indexes SOP manuals using both keyword search (BM25) and semantic vectors (FAISS).
6. **Investigation Agent:** When asked a question, the agent runs a step-budgeted sequence of read-only tools, redacts prompt injections, and verifies that metrics, images, and documents match the same machine, batch, and time window.
7. **Grounded Answer & Citation Verifier:** Every number and evidence ID in the final finding is checked against collected evidence. If anything is ungrounded or mismatched, the system abstains (`"cannot determine"`).
8. **Engineer Review & Export:** Engineers review, approve, or override findings in the UI/API and export an audit-stamped PDF report.

---

## 2. What We Used in Each Part

### A. Computer Vision (`backend/cv/`)
| Component | What We Used | Purpose |
|---|---|---|
| **Unsupervised Anomaly Detection (Track A)** | **PatchCore** (`WideResNet50` backbone, greedy k-center coreset subsampling `max_coreset=4000`, validation-only threshold calibration, multi-category VisA `--categories all`) | Learns from normal images only; outputs anomaly score + pixel-level heatmap |
| **Supervised Defect Classification (Track B)** | **EfficientNet-B0** (`timm` with `torchvision` fallback), two-stage freeze/unfreeze fine-tuning, class-weighted cross-entropy, label smoothing, `AdamW`, `CosineAnnealingLR`, explicit out-of-domain flagging | Classifies 6 bottle-packaging classes: `normal`, `cap_tilted`, `label_skewed_wrinkled`, `dent`, `low_fill`, `missing_seal` |
| **Classical CV Baseline** | Color histograms, Local Binary Patterns (LBP), Sobel edge histograms, HOG features + **SVM (`SVC`)** or **Isolation Forest** | Lightweight non-deep-learning baseline |
| **Preprocessing & Augmentation** | **OpenCV** & **Pillow**: EXIF extraction, ROI crop, LAB-**CLAHE**, bilateral denoising, `torchvision.transforms` (train-only crop, rotation, flip, color jitter, blur, random erasing) | Standardizes lighting/geometry and prevents overfitting |
| **Explainability & Visualization** | Hook-based **Grad-CAM**, `matplotlib`, `seaborn`, **UMAP** / **t-SNE** | Shows which pixels drove predictions and visualizes feature clusters |
| **Data Hygiene & Tracking** | **pHash** (64-bit DCT perceptual hash), session-stratified 70/15/15 split, Cohen's kappa, license manifest guard, **MLflow** / **W&B** / JSON logs | Prevents duplicate leakage, enforces academic vs. commercial license rules, logs runs |

### B. NLP (`backend/nlp/`)
| Component | What We Used | Purpose |
|---|---|---|
| **Bilingual Cleaning & Language ID** | `unicodedata` (NFKC), custom Arabic regexes, Arabizi dictionary (`terminology_map.json`), unit standardization regexes, `pypdf` | Cleans English, Egyptian Arabic, and Arabizi; unifies units (`deg C`, `bar`, `rpm`, `Nm`, `ml`); detects `en` / `ar` / `mixed` |
| **Supervised Ticket Classification** | **TF-IDF + Logistic Regression** (baseline) and **Multilingual Transformer (`xlm-roberta-base`)** via `transformers` & `torch` | Predicts 1 of 6 root-cause families (`cap_misalignment`, `torque_drift`, `label_feed_jam`, `fill_level_variation`, `calibration_drift`, `other`) |
| **Named Entity Recognition (NER) & Linking** | Gazetteer + regex BIO tagger (`ASSET`, `COMPONENT`, `SYMPTOM`, `ACTION`, `PARAMETER`, `DATE/SHIFT`), `seqeval` F1, **RapidFuzz** (`WRatio`) | Extracts structured entities and links messy machine names to canonical IDs (`asset_registry.json`) |
| **Unsupervised Topic Discovery** | **TF-IDF + K-Means** (baseline) and **Multilingual `SentenceTransformer` + UMAP + HDBSCAN** (with `TfidfVectorizer + TruncatedSVD + HDBSCAN` fallback) | Discovers recurring themes in unlabeled maintenance tickets |
| **Unsupervised Summarization** | **TF-IDF salience ranking** | Generates extractive shift-handover bullets with exact ticket citations |

### C. Supervised & Unsupervised Time-Series / Sensor Analytics (`backend/ts/`)
| Component | What We Used | Purpose |
|---|---|---|
| **Feature Engineering** | `pandas`, `numpy`, physical features (`temp_diff_k`, `power_w`, `wear_torque`), stratified 60/20/20 splits | Prepares AI4I sensor data without target leakage |
| **Supervised Failure & Incident Models** | **Logistic Regression**, **Random Forest**, **LightGBM**, **SMOTE** (`imbalanced-learn`), **SHAP** | Predicts binary machine failure, multi-label failure modes, and fused multimodal incident causes |
| **Unsupervised Anomaly & Regimes** | **Isolation Forest**, **Local Outlier Factor (LOF)**, **One-Class SVM**, rolling z-score; **K-Means**, **Gaussian Mixture Model (GMM)**, **PCA** | Detects unusual sensor windows against baseline and discovers operating regimes |
| **Change-Point & Statistical Process Control** | **PELT** & **Binary Segmentation** (`ruptures`), **CUSUM**, variable-width **`p`-chart**, **EWMA**, **Wilson CI**, two-proportion z-test (`scipy.stats`) | Pinpoints when reject rates or signals shift out of control |

### D. RAG & LLM-Style Grounded Answering (`backend/rag/`)
| Component | What We Used | Purpose |
|---|---|---|
| **Chunking & Indexing** | Overlapping word chunker (400 tokens, 50 overlap), **BM25 (`rank_bm25`)**, **FAISS (`IndexFlatIP`)** with cached **`_TransformersDenseEmbedder`** (`transformers` `AutoModel`, default `paraphrase-multilingual-MiniLM-L12-v2` or `BAAI/bge-m3`) | Indexes SOPs and tickets for both lexical and semantic search |
| **Hybrid Search & Reranking** | **Reciprocal Rank Fusion (RRF)** + optional **`CrossEncoder` (`BAAI/bge-reranker-v2-m3`)** or lexical-overlap fallback | Combines keyword and semantic rankings with tenant/asset filtering |
| **Answer Contract & Citation Check** | **Pydantic (`AnswerContract`)** + regex number/ID verifier (`verify_citations`) | Enforces structured findings and abstains (`"cannot determine"`) if any cited ID or number lacks evidence |

### E. Investigation Agent (`backend/agent/`)
| Component | What We Used | Purpose |
|---|---|---|
| **Orchestration** | Bounded state-graph workflow (`run_investigation_agent`, `max_calls=10`, `max_seconds=30`, `state_graph` vs `fixed_pipeline` modes) | Runs metrics → change-points → images → RAG SOPs → similar incidents → join check → citation check |
| **Guardrails** | Read-only `ALLOWED_TOOLS` allowlist, regex prompt-injection redaction (`INJECTION_RE`), cross-modal `verify_join`, replayable traces + confirmed-incident memory | Blocks unauthorized tools, redacts injections, ensures evidence alignment, and stores human-approved cases |

### F. Backend Gateway, Storage, Reporting & UI
| Component | What We Used | Purpose |
|---|---|---|
| **API & Auth** | **FastAPI**, **Uvicorn**, **Pydantic**, stdlib **HS256 JWT** (`hmac`, `hashlib`) with RBAC (`operator`, `engineer`, `admin`), CSV + `image_zip` + `sop_pdf` uploads | Exposes unified REST endpoints and enforces tenant/role security |
| **Database & Ingestion** | **SQLite** (`factorymind.db`, Postgres-portable DDL), `pandas` CSV validator, `pypdf` & `zipfile` intake | Stores uploads, ingestion flags, quality events, signals, and investigations |
| **Reporting & Benchmarks** | **ReportLab** wrapped multi-page PDF generator, unified `member3_benchmarks.py` & `pytest` (`82 passed`) | Generates audit-stamped PDF reports and evaluates NLP/RAG/Agent/CV |
| **Frontend** | **Next.js** web app (`frontend/web/`, calibrated CV threshold slider, domain-mismatch banner, staggered PELT labels) + **Streamlit** apps (`frontend/app.py`, `cv_inspector`, `trends`) | Interactive UI for inspection, timelines, NLP workbench, RAG, and agent review |

---

## 3. Complete `backend/` File Reference

* **`backend/`**: `__init__.py`, `contracts.py` (shared Pydantic schemas).
* **`backend/api/`**: `app.py` (unified FastAPI gateway), `auth.py` (JWT & RBAC), `sama_routes.py` (investigation routes).
* **`backend/agent/`**: `graph.py` (investigation workflow), `guardrails.py` (tool allowlist & injection sanitizer), `tools.py` (live SQLite/PELT/CV/join tools).
* **`backend/rag/`**: `index.py` (BM25 + FAISS index), `hybrid.py` (RRF hybrid search), `rerank.py` (cross-encoder/fallback reranker), `answer_schema.py` (`AnswerContract`), `citation_check.py` (ID & number grounding verifier).
* **`backend/nlp/`**: `normalize_ar.py` (normalization, unit standardization, language ID, PDF extraction), `corpus.py` (SOPs & bilingual corpus), `asset_registry.json`, `terminology_map.json`, `classify/ticket_classifier.py`, `ner/ner_pipeline.py`, `cluster/topic_discovery.py`, `summarize/handover_summary.py`.
* **`backend/ts/`**: `features.py`, `supervised.py`, `incident_classifier.py`, `anomaly.py`, `changepoint.py`, `spc.py`, `stats.py`, `synth_timeline.py`.
* **`backend/cv/`**: `config.py`, `preprocess.py`, `augment.py`, `inference.py`, `classical/baseline.py`, `patchcore/` (`model.py`, `train.py`), `classifier/` (`model.py`, `train.py`, `tracking.py`), `eval/` (`metrics.py`, `ablations.py`), `viz/` (`gradcam.py`, `plots.py`, `embeddings.py`), `datasets/` (`base.py`, `license_manifest.py`, `phash.py`, `labeling_guide.py`, `mvtec.py`, `visa.py`, `own_photos.py`, plus tabular CSVs).
* **`backend/ingestion/`**: `api.py`, `ingest.py`, `analytics.py`.
* **`backend/evidence/`**: `schema.py` (SQLite DDL & connection helper).
* **`backend/reporting/`**: `pdf_export.py` (ReportLab PDF export).
* **`backend/eval/`**: `member3_benchmarks.py` (NLP, RAG, and Agent benchmark suite).
* **`backend/mocks/`**: `member1_2_mocks.py` (deterministic mock fallbacks when DB/CV records are absent).
