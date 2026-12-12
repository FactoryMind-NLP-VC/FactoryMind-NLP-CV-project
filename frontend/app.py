# -*- coding: utf-8 -*-
"""
frontend/app.py
===============
FactoryMind v2 — Unified 7-Screen Streamlit Web Application connecting
Member 1 (CV Inspector), Member 2 (Data Intake & Quality Timeline),
and Member 3 (Incident Dossier, Ask FactoryMind, NLP Workbench, Agent Audit)
to the Unified FastAPI Gateway (http://127.0.0.1:8000).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import requests
import streamlit as st

from backend.agent.tools import (
    detect_changepoints_live,
    get_metric_window_live,
    inspect_images_live,
)
from backend.nlp.classify.ticket_classifier import train_baseline_classifier
from backend.nlp.corpus import SOPS, generate_bilingual_corpus
from backend.nlp.ner.ner_pipeline import (
    extract_entities_from_bio,
    gazetteer_ner_bio,
    link_asset_entity,
)
from backend.nlp.normalize_ar import detect_language, normalize_text
from backend.rag.hybrid import hybrid_search
from backend.rag.index import HybridDocumentIndex

API_BASE = os.getenv("FM_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="FactoryMind v2 — Unified Platform", layout="wide")
st.sidebar.title("FactoryMind v2")
tenant_id = st.sidebar.text_input("Tenant ID", value="tenant_demo")
HEADERS = {"X-Tenant-ID": tenant_id}

screen = st.sidebar.radio(
    "Navigate Screens (A – G)",
    [
        "A. Data Intake (Member 2)",
        "B. Quality Timeline (Member 2)",
        "C. Incident Investigation (Member 3)",
        "D. Ask FactoryMind (Member 3)",
        "E. CV Inspector (Member 1)",
        "F. NLP Workbench (Member 3)",
        "G. Agent Audit Panel (Member 3)",
    ],
)


def api_call(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, f"{API_BASE}{path}", headers=HEADERS, timeout=60, **kwargs)
    except requests.RequestException as exc:
        st.error(f"Unified FastAPI backend unreachable at {API_BASE}: {exc}")
        st.info("Launch the full stack with: `python run_project.py`")
        st.stop()
    if r.status_code >= 400:
        st.error(f"API error {r.status_code}: {r.text}")
        st.stop()
    return r


# ── Screen A: Data Intake (Member 2) ─────────────────────────────────────────
if screen.startswith("A."):
    st.title("Screen A — Data Intake (Member 2)")
    st.caption("Upload quality_events or signals CSVs into SQLite Evidence Store, or seed 21 days of synthetic line data.")

    if st.button("Seed 21-Day Synthetic Production Line (LINE-1)"):
        res = api_call("POST", "/v1/demo/seed", params={"line_id": "LINE-1"}).json()
        st.success(f"Database ready: {res}")

    st.divider()
    kind = st.selectbox("CSV File Kind", ["quality_events", "signals"])
    f = st.file_uploader("Upload CSV", type=["csv"])
    if f and st.button("Upload & Ingest CSV"):
        up = api_call("POST", "/v1/uploads", data={"kind": kind}, files={"file": (f.name, f.getvalue(), "text/csv")}).json()
        ing = api_call("POST", "/v1/ingestions", json={"upload_id": up["upload_id"]}).json()
        c = st.columns(4)
        c[0].metric("Rows Total", ing["rows_total"])
        c[1].metric("Loaded", ing["rows_loaded"])
        c[2].metric("Flagged", ing["rows_flagged"])
        c[3].metric("Rejected", ing["rows_rejected"])
        if ing.get("flags"):
            st.warning("Data-quality flags detected:")
            st.json(ing["flags"])


# ── Screen B: Quality Timeline (Member 2) ────────────────────────────────────
elif screen.startswith("B."):
    st.title("Screen B — Quality Timeline & SPC / PELT (Member 2)")
    c = st.columns(4)
    line_id = c[0].text_input("Line ID", value="LINE-1")
    bucket = c[1].selectbox("Bucket", ["1h", "shift", "day"])
    sku = c[2].text_input("SKU filter (optional)") or None
    conf = c[3].select_slider("Wilson Confidence", [0.90, 0.95, 0.99], 0.95)

    params = {k: v for k, v in dict(bucket=bucket, sku=sku, conf=conf).items() if v}
    d = api_call("GET", f"/v1/lines/{line_id}/quality", params=params).json()
    if not d.get("points"):
        st.warning("No timeline rows yet. Go to Screen A and click 'Seed 21-Day Synthetic Production Line'.")
    else:
        df = pd.DataFrame(d["points"])
        df["t"] = pd.to_datetime(df["t"])
        try:
            import plotly.graph_objects as go

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df.t, y=df.wilson_hi, line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=df.t, y=df.wilson_lo, fill="tonexty", line=dict(width=0), name=f"Wilson {int(conf*100)}%"))
            fig.add_trace(go.Scatter(x=df.t, y=df.rate, mode="lines", name="Reject Rate"))
            if "ucl" in df:
                fig.add_trace(go.Scatter(x=df.t, y=df.ucl, line=dict(dash="dot"), name="p-chart UCL"))
            for cp in d.get("pelt_changepoints", []):
                fig.add_vline(x=pd.Timestamp(cp["t"]).timestamp() * 1000, line_dash="dash", line_color="red")
            fig.update_layout(yaxis_tickformat=".1%", height=480)
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            st.line_chart(df.set_index("t")[["rate", "wilson_lo", "wilson_hi"]])

        st.caption(d.get("note", ""))
        st.write(f"**PELT Change Points Detected:** {len(d.get('pelt_changepoints', []))} | **Incident Windows:** {len(d.get('incident_windows', []))}")


# ── Screen C: Incident Investigation (Member 3 + Live M1 & M2) ───────────────
elif screen.startswith("C."):
    st.title("Screen C — Multimodal Incident Investigation")
    col1, col2 = st.columns(2)
    asset_id = col1.selectbox("Asset ID", ["CAP-01", "CAP-02", "LBL-01", "FIL-01", "CAM-01", "UNKNOWN-99"])
    batch_id = col2.text_input("Batch ID", value="BATCH-205")

    met = get_metric_window_live(tenant_id, asset_id, "2026-10-01T14:00:00Z", "2026-10-01T16:00:00Z")
    cp = detect_changepoints_live(tenant_id, asset_id, "2026-10-01T14:00:00Z", "2026-10-01T16:00:00Z")
    imgs = inspect_images_live(tenant_id, asset_id, batch_id)

    c1, c2 = st.columns(2)
    c1.subheader("Numeric & Change-Point Evidence (Member 2)")
    c1.json({"metrics": met, "changepoints": cp})
    c2.subheader("Visual Inspection Evidence (Member 1)")
    c2.json(imgs)


# ── Screen D: Ask FactoryMind (Cited Chat + PDF Export via FastAPI) ──────────
elif screen.startswith("D."):
    st.title("Screen D — Ask FactoryMind (EN / Egyptian Arabic / Arabizi)")
    q = st.text_input("Investigation question:", value="Why did Capper 1 rejects rise during evening shift?")
    q_asset = st.selectbox("Asset Filter", ["CAP-01", "CAP-02", "LBL-01", "FIL-01", "CAM-01", "UNKNOWN-99"])

    if st.button("Run Grounded Investigation (via FastAPI)"):
        inv = api_call(
            "POST",
            "/v1/investigations",
            json={"question": q, "tenant_id": tenant_id, "asset_id": q_asset, "batch_id": "BATCH-205"},
        ).json()
        st.session_state["last_inv"] = inv

    inv = st.session_state.get("last_inv")
    if inv:
        if inv["status"] == "abstained":
            st.error("Abstained: 'cannot determine' — insufficient or mismatched evidence.")
        else:
            st.success(f"Investigation {inv['id']} completed (Human Review: {inv['human_review'].upper()})")
        st.json(inv["claim_records"])

        pdf_bytes = api_call("GET", f"/v1/investigations/{inv['id']}/export").content
        st.download_button(
            "Download Audit-Stamped PDF",
            data=pdf_bytes,
            file_name=f"{inv['id']}.pdf",
            mime="application/pdf",
        )

    with st.expander("Search SOP Knowledge Base Directly (Hybrid BM25)"):
        idx = HybridDocumentIndex(use_dense=False)
        idx.build(SOPS)
        st.json(hybrid_search(idx, q, tenant_id=tenant_id, top_k=3))


# ── Screen E: CV Inspector (Member 1) ────────────────────────────────────────
elif screen.startswith("E."):
    st.title("Screen E — CV Inspector (Member 1)")
    st.caption("Upload a product image to compute anomaly score, heatmap overlay, predicted defect class, and save a typed EvidenceItem.")

    c1, c2, c3 = st.columns(3)
    cv_asset = c1.selectbox("Asset ID", ["CAP-01", "CAP-02", "LBL-01", "FIL-01", "CAM-01"])
    cv_batch = c2.text_input("Batch ID", value="BATCH-205")
    thresh = c3.slider("Anomaly Threshold", 0.0, 1.0, 0.50, 0.05)

    img_file = st.file_uploader("Upload product photo (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if img_file is not None:
        import io
        from PIL import Image
        from backend.cv.inference import CVInspectorService, build_image_evidence, save_image_evidence

        raw_bytes = img_file.getvalue()
        svc = CVInspectorService()
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        res = svc.inspect_image(pil_img, filename=img_file.name, threshold_override=thresh, raw_bytes=raw_bytes)

        m1, m2, m3 = st.columns(3)
        m1.metric("Anomaly Score", f"{res.anomaly_score:.3f}")
        m2.metric("Decision", "ANOMALOUS" if res.is_anomalous else "NORMAL")
        m3.metric("Predicted Defect", res.predicted_defect)

        i1, i2 = st.columns(2)
        i1.image(res.rgb_preprocessed, caption="Preprocessed Product Image (CLAHE)")
        i2.image(res.heatmap_overlay, caption=f"Anomaly Heatmap ({res.model_version})")

        if st.button("Save Typed Image Evidence for Investigation Agent"):
            ev = build_image_evidence(res, tenant_id=tenant_id, asset_id=cv_asset, batch_id=cv_batch)
            out_path = save_image_evidence(ev)
            st.success(f"Saved {ev.evidence_id} -> {out_path}. The Investigation Agent (Screen C/D) will now use this real CV evidence!")


# ── Screen F: NLP Workbench (Member 3) ───────────────────────────────────────
elif screen.startswith("F."):
    st.title("Screen F — Bilingual NLP Workbench (Member 3)")
    sample = st.text_area(
        "Paste an English, Egyptian Arabic, or Arabizi maintenance ticket:",
        value="مَكِينَة الغَطَا ١ فيها حرارة ٦٥ °C — makina Capper 1 feeha ghata mayel",
    )
    if sample.strip():
        norm = normalize_text(sample)
        lang = detect_language(sample)
        toks, tags = gazetteer_ner_bio(norm)
        ents = extract_entities_from_bio(toks, tags)
        linked = link_asset_entity(
            ents["ASSET"][0] if ents["ASSET"] else "",
            _REPO_ROOT / "backend" / "nlp" / "asset_registry.json",
        )
        _, tickets = generate_bilingual_corpus(240, 42)
        vec, clf, _ = train_baseline_classifier(tickets)
        pred = clf.predict(vec.transform([norm]))[0]

        st.write(f"**Language:** `{lang}` | **Linked Asset:** `{linked}` | **Predicted Cause:** `{pred}`")
        st.write(f"**Normalized:** `{norm}`")
        st.json({"entities": ents, "bio_tags": list(zip(toks, tags))})


# ── Screen G: Agent Audit Panel (Member 3 via FastAPI) ───────────────────────
elif screen.startswith("G."):
    st.title("Screen G — Agent Audit Panel & Human Sign-Off (Member 3)")
    invs = api_call("GET", "/v1/investigations").json()
    if not invs:
        st.info("No investigations yet. Run one in Screen D first.")
    else:
        by_id = {x["id"]: x for x in invs}
        sel_id = st.selectbox("Select Investigation", list(by_id.keys()))
        inv = by_id[sel_id]
        st.write(f"**Status:** `{inv['status']}` | **Human Review:** `{inv['human_review'].upper()}` | **Reviewer:** `{inv.get('reviewer')}`")
        st.subheader("Replayable Tool-Call Audit Trace")
        st.json(inv["audit_log"])

        reviewer = st.text_input("Engineer Name", value="Eng. Sama")
        b1, b2 = st.columns(2)
        if b1.button("Approve Finding"):
            api_call("POST", f"/v1/investigations/{sel_id}/review", json={"decision": "approved", "reviewer": reviewer})
            st.success("Approved!")
            st.rerun()
        if b2.button("Override / Request Manual Check"):
            api_call("POST", f"/v1/investigations/{sel_id}/review", json={"decision": "overridden", "reviewer": reviewer})
            st.warning("Marked overridden!")
            st.rerun()
