# -*- coding: utf-8 -*-
"""
frontend/member3_app.py
=======================
Member 3 — Section 8.1: Streamlit UI covering Screens C, D, F & G:
  - Screen C: Incident Investigation (Dossier & Join Quality)
  - Screen D: Ask FactoryMind (Cited Chat + Abstention + PDF Export)
  - Screen F: NLP Workbench (Normalization, Lang ID, NER, Entity Linking, Classifier)
  - Screen G: Agent Audit Panel (Replayable Tool Trace + Approve / Override)
"""

from pathlib import Path
import streamlit as st

from backend.agent.graph import run_investigation_agent
from backend.mocks.member1_2_mocks import (
    mock_detect_changepoints,
    mock_get_metric_window,
    mock_inspect_images,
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
from backend.reporting.pdf_export import export_investigation_pdf

st.set_page_config(page_title="FactoryMind v2 — Member 3", layout="wide")
st.title("FactoryMind v2 — NLP, Hybrid RAG & Investigation Agent")
st.caption("All demo metrics, CV scores, and tickets below are marked as simulated until live plant integration.")

if "investigations" not in st.session_state:
    st.session_state["investigations"] = {}

tab_c, tab_d, tab_f, tab_g = st.tabs([
    "Screen C: Incident Investigation",
    "Screen D: Ask FactoryMind (Cited Chat)",
    "Screen F: NLP Workbench",
    "Screen G: Agent Audit Panel",
])

# ── Screen C: Incident Investigation ─────────────────────────────────────────
with tab_c:
    st.subheader("Screen C — Multimodal Incident Dossier")
    col1, col2, col3 = st.columns(3)
    asset_id = col1.selectbox("Asset ID", ["CAP-01", "CAP-02", "LBL-01", "FIL-01", "CAM-01", "UNKNOWN-99"])
    batch_id = col2.text_input("Batch ID", value="BATCH-205")
    weak_join = col3.checkbox("Simulate weak image join (same_batch_only)")

    met = mock_get_metric_window("tenant_demo", asset_id, "2026-10-01T14:00:00Z", "2026-10-01T16:00:00Z")
    cp = mock_detect_changepoints("tenant_demo", asset_id, "2026-10-01T14:00:00Z", "2026-10-01T16:00:00Z")
    imgs = mock_inspect_images("tenant_demo", asset_id, batch_id, force_weak_join=weak_join)

    c1, c2 = st.columns(2)
    c1.markdown("**Numeric & Change-Point Evidence (Member 2 Mock)**")
    c1.json({"metrics": met, "changepoints": cp})
    c2.markdown("**Visual Inspection Evidence (Member 1 Mock)**")
    c2.json(imgs)

# ── Screen D: Ask FactoryMind (Cited Chat + PDF Export) ──────────────────────
with tab_d:
    st.subheader("Screen D — Ask FactoryMind (EN / Egyptian Arabic / Arabizi)")
    q = st.text_input("Ask an investigation question:", value="Why did Capper 1 rejects rise during evening shift?")
    q_asset = st.selectbox("Target Asset Filter", ["CAP-01", "CAP-02", "LBL-01", "FIL-01", "CAM-01", "UNKNOWN-99"], key="chat_asset")

    if st.button("Run Grounded Investigation"):
        inv = run_investigation_agent(
            question=q,
            tenant_id="tenant_demo",
            asset_id=q_asset,
            batch_id="BATCH-205",
            start_ts="2026-10-01T14:00:00Z",
            end_ts="2026-10-01T16:00:00Z",
        )
        st.session_state["investigations"][inv.id] = inv
        st.session_state["active_inv_id"] = inv.id

    active_id = st.session_state.get("active_inv_id")
    if active_id and active_id in st.session_state["investigations"]:
        inv = st.session_state["investigations"][active_id]
        if inv.status == "abstained":
            st.error("Abstained: 'cannot determine' — insufficient or mismatched evidence.")
        else:
            st.success(f"Investigation {inv.id} completed (Human Review: {inv.human_review.upper()})")
        st.json(inv.claim_records)

        pdf_out = export_investigation_pdf(inv, Path(f"artifacts/{inv.id}.pdf"))
        st.download_button(
            "Export Audit-Stamped PDF",
            data=pdf_out.read_bytes(),
            file_name=f"{inv.id}.pdf",
            mime="application/pdf",
        )

    with st.expander("Search SOP Knowledge Base Directly (Hybrid BM25)"):
        idx = HybridDocumentIndex(use_dense=False)
        idx.build(SOPS)
        sop_hits = hybrid_search(idx, q, tenant_id="tenant_demo", top_k=3)
        st.json(sop_hits)

# ── Screen F: NLP Workbench ──────────────────────────────────────────────────
with tab_f:
    st.subheader("Screen F — Bilingual NLP Workbench (EN / AR / Arabizi)")
    sample = st.text_area(
        "Enter a maintenance ticket or handover note:",
        value="مَكِينَة الغَطَا ١ فيها حرارة ٦٥ °C — makina Capper 1 feeha ghata mayel",
    )
    if sample.strip():
        norm = normalize_text(sample)
        lang = detect_language(sample)
        toks, tags = gazetteer_ner_bio(norm)
        entities = extract_entities_from_bio(toks, tags)
        linked = link_asset_entity(
            entities["ASSET"][0] if entities["ASSET"] else "",
            Path("backend/nlp/asset_registry.json"),
        )
        _, tickets = generate_bilingual_corpus(240, 42)
        vec, clf, _ = train_baseline_classifier(tickets)
        pred_cause = clf.predict(vec.transform([norm]))[0]

        st.write(f"**Language ID:** `{lang}` | **Linked Asset ID:** `{linked}` | **Predicted Cause:** `{pred_cause}`")
        st.write(f"**Normalized Text:** `{norm}`")
        st.json({"entities": entities, "bio_pairs": list(zip(toks, tags))})

# ── Screen G: Agent Audit Panel ──────────────────────────────────────────────
with tab_g:
    st.subheader("Screen G — Agent Audit Trace & Human Sign-Off")
    inv_ids = list(st.session_state["investigations"].keys())
    if not inv_ids:
        st.info("Run an investigation in Screen D first to inspect its audit trace.")
    else:
        sel_id = st.selectbox("Select Investigation", inv_ids)
        sel_inv = st.session_state["investigations"][sel_id]
        st.write(f"**Current Human Review Status:** `{sel_inv.human_review.upper()}` | **Reviewer:** `{sel_inv.reviewer}`")
        st.json(sel_inv.audit_log)

        reviewer_name = st.text_input("Engineer Name", value="Eng. Sama")
        c_app, c_ovr = st.columns(2)
        if c_app.button("Approve Finding"):
            sel_inv.human_review = "approved"
            sel_inv.reviewer = reviewer_name
            st.rerun()
        if c_ovr.button("Override / Request Manual Check"):
            sel_inv.human_review = "overridden"
            sel_inv.reviewer = reviewer_name
            st.rerun()
