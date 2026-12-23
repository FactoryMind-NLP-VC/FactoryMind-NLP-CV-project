from __future__ import annotations
"""FactoryMind v2 — Screen E: CV Inspector Streamlit Application."""

import sys
from pathlib import Path

# Resolve repository root dynamically so 'backend' imports work under `streamlit run`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import io
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from backend.cv.config import OWN_DEFECT_CLASSES, resolve_repo_path
from backend.cv.inference import (
    CVInspectorService,
    InspectionResult,
    build_image_evidence,
    compute_threshold_tradeoff,
    load_image_evidence_history,
    save_image_evidence,
)
from backend.cv.preprocess import PreprocessConfig


st.set_page_config(
    page_title="FactoryMind v2 | CV Inspector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Inject executive industrial AI dashboard styling (Slate-Navy, Burgundy, Emerald, Amber, Crimson)."""
    st.markdown(
        """
        <style>
        /* App Canvas & Typography */
        .stApp {
            background-color: #F1F5F9;
            color: #0F172A;
            font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
            color: #F8FAFC;
            border-right: 3px solid #800020;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span {
            color: #E2E8F0 !important;
        }
        section[data-testid="stSidebar"] .stTextInput input,
        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
            background-color: #0F172A !important;
            color: #F8FAFC !important;
            border: 1px solid #334155 !important;
            border-radius: 8px !important;
        }

        /* Top Executive Banner */
        .fm-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 65%, #6D1A2A 100%);
            color: #F8FAFC;
            padding: 1.35rem 1.75rem;
            border-radius: 14px;
            border-left: 6px solid #D97706;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
            margin-bottom: 1.25rem;
        }
        .fm-banner-title {
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 0.25rem 0;
            color: #FFFFFF;
        }
        .fm-banner-sub {
            font-size: 0.94rem;
            color: #CBD5E1;
            margin: 0 0 0.85rem 0;
        }
        .fm-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
        }
        .fm-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.72rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }
        .fm-badge-navy {
            background: rgba(255, 255, 255, 0.12);
            color: #F8FAFC;
            border: 1px solid rgba(255, 255, 255, 0.22);
        }
        .fm-badge-emerald {
            background: rgba(5, 150, 105, 0.18);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }
        .fm-badge-amber {
            background: rgba(217, 119, 6, 0.22);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.45);
        }
        .fm-badge-crimson {
            background: rgba(220, 38, 38, 0.22);
            color: #FCA5A5;
            border: 1px solid rgba(248, 113, 113, 0.45);
        }

        /* Light Card Containers */
        .fm-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.9rem;
        }
        .fm-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0F172A;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .fm-kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.10);
        }
        .fm-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .fm-kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .fm-kpi-sub {
            font-size: 0.8rem;
            color: #475569;
            margin-top: 0.25rem;
        }

        /* Status Pills (Main Canvas) */
        .fm-status-pass {
            display: inline-block;
            background-color: #ECFDF5;
            color: #059669;
            border: 1px solid #10B981;
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            font-weight: 700;
            font-size: 0.85rem;
        }
        .fm-status-fail {
            display: inline-block;
            background-color: #FEF2F2;
            color: #DC2626;
            border: 1px solid #EF4444;
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            font-weight: 700;
            font-size: 0.85rem;
        }

        /* Streamlit Native Metrics */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.8rem 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
        }

        /* Tabs Styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background-color: #E2E8F0;
            padding: 0.35rem;
            border-radius: 12px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.5rem 1.1rem;
            font-weight: 600;
            color: #334155;
            background-color: transparent;
        }
        .stTabs [aria-selected="true"] {
            background-color: #0F172A !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.2);
        }

        /* Buttons & Forms */
        .stButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(135deg, #800020 0%, #6D1A2A 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            padding: 0.55rem 1.25rem;
            font-weight: 600;
            transition: all 0.18s ease;
            box-shadow: 0 2px 8px rgba(128, 0, 32, 0.25);
        }
        .stButton > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            background: linear-gradient(135deg, #991B1B 0%, #800020 100%);
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(128, 0, 32, 0.35);
        }

        /* File Uploader Dropzone */
        section[data-testid="stFileUploaderDropzone"] {
            background-color: #F8FAFC;
            border: 2px dashed #94A3B8;
            border-radius: 12px;
            padding: 1rem;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }
        section[data-testid="stFileUploaderDropzone"]:hover {
            border-color: #800020;
            background-color: #FFF1F2;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _generate_demo_samples() -> List[Tuple[str, np.ndarray, int]]:
    """Load held-out test demo_images/ if present, else fall back to synthetic packaging samples."""
    demo_dir = resolve_repo_path("demo_images")
    manifest_path = demo_dir / "manifest.json"
    if manifest_path.exists():
        import json

        records = json.loads(manifest_path.read_text(encoding="utf-8"))
        loaded: List[Tuple[str, np.ndarray, int]] = []
        for rec in records:
            img_p = demo_dir / rec["filename"]
            if img_p.exists():
                with Image.open(img_p) as pil:
                    arr = np.asarray(pil.convert("RGB"), dtype=np.uint8)
                loaded.append((rec["filename"], arr, int(bool(rec.get("is_anomaly", False)))))
        if loaded:
            return loaded

    rng = np.random.default_rng(42)
    samples: List[Tuple[str, np.ndarray, int]] = []
    for idx in range(6):
        img = np.full((256, 256, 3), 215, dtype=np.uint8)
        # Draw bottle body + cap
        cv2.rectangle(img, (78, 70), (178, 225), (60, 120, 180), -1)
        cv2.rectangle(img, (96, 32), (160, 70), (220, 60, 50), -1)
        cv2.rectangle(img, (84, 110), (172, 185), (242, 240, 230), -1)

        is_anom = idx >= 2
        if idx == 2:
            cv2.rectangle(img, (90, 26), (166, 62), (240, 200, 40), -1)
            name = "demo_cap_tilted.png"
        elif idx == 3:
            cv2.circle(img, (158, 150), 22, (20, 20, 25), -1)
            name = "demo_dent.png"
        elif idx == 4:
            cv2.line(img, (84, 120), (172, 172), (30, 30, 30), 5)
            cv2.line(img, (84, 155), (172, 130), (45, 45, 45), 4)
            name = "demo_label_wrinkled.png"
        elif idx == 5:
            cv2.rectangle(img, (96, 32), (160, 70), (30, 30, 30), -1)
            name = "demo_missing_seal.png"
        else:
            name = f"demo_normal_{idx + 1}.png"

        noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        samples.append((name, img, int(is_anom)))
    return samples


@st.cache_resource
def _get_service(use_clahe: bool, use_bilateral: bool) -> CVInspectorService:
    prep = PreprocessConfig(use_clahe=use_clahe, use_bilateral_denoise=use_bilateral)
    return CVInspectorService(preprocess_config=prep)


def _draw_anomaly_bounding_regions(
    overlay_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    is_anomalous: bool,
) -> np.ndarray:
    """Highlight peak anomaly hotspot regions with clean bounding boxes on the overlay."""
    canvas = overlay_rgb.copy()
    if not is_anomalous:
        return canvas
    hi = float(anomaly_map.max())
    lo = float(anomaly_map.min())
    if hi <= lo:
        return canvas

    norm = (anomaly_map - lo) / (hi - lo)
    mask = (norm >= 0.68).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h >= 36:
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 215, 0), 2)
    return canvas


def _threshold_risk_badge(threshold: float) -> Tuple[str, str, str]:
    if threshold < 0.35:
        return (
            "HIGH SENSITIVITY (Strict)",
            "#D97706",
            "Flags subtle variations; higher false-alarm risk.",
        )
    if threshold <= 0.70:
        return (
            "BALANCED OPERATING BAND",
            "#059669",
            "Recommended trade-off between defect recall and false alarms.",
        )
    return (
        "HIGH PRECISION (Conservative)",
        "#DC2626",
        "Minimizes false rejects; subtle defects may be missed.",
    )


def _format_label(label: str) -> str:
    return label.replace("_", " ").title()


def main() -> None:
    _inject_custom_css()

    # ---- Sidebar Controls ----
    with st.sidebar:
        st.markdown("## 🔍 FactoryMind CV")
        st.caption("Screen E • Defect Localization & Triage")

        st.markdown("### 1. Inspection Mode")
        mode = st.radio(
            "Input Source",
            options=["Synthetic Demo", "Single Image", "Batch Upload"],
            index=0,
            help="Choose between built-in packaging samples, a single image, or multi-image batch inspection.",
        )

        st.markdown("### 2. Threshold & Sensitivity")
        threshold = st.slider(
            "Anomaly Score Threshold",
            min_value=0.0,
            max_value=2.0,
            value=0.50,
            step=0.01,
            help="Adjust operating threshold to inspect live Precision / Recall / FPR trade-offs.",
        )
        risk_title, risk_color, risk_desc = _threshold_risk_badge(threshold)
        st.markdown(
            f"""
            <div style="background: rgba(15,23,42,0.75); border-left: 4px solid {risk_color};
                        padding: 0.55rem 0.75rem; border-radius: 8px; margin-bottom: 0.8rem;">
                <div style="font-size:0.75rem; font-weight:700; color:{risk_color};">{risk_title}</div>
                <div style="font-size:0.75rem; color:#CBD5E1; margin-top:0.15rem;">{risk_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### 3. Preprocessing & XAI")
        use_clahe = st.checkbox("LAB CLAHE (clip=2.0, grid=8x8)", value=True)
        use_bilateral = st.checkbox("Bilateral Denoise", value=False)
        show_gradcam = st.checkbox("EfficientNet Grad-CAM", value=True)
        highlight_boxes = st.checkbox("Highlight Hotspot Bounding Boxes", value=True)

        st.markdown("### 4. Provenance Metadata")
        tenant_id = st.text_input("Tenant ID", value="tenant_demo")
        asset_id = st.text_input("Asset ID", value="CAP-01")
        batch_id = st.text_input("Batch ID", value="BATCH-205")
        link_quality = st.selectbox(
            "Link Quality",
            options=["exact_timestamp", "same_batch_only", "mismatched"],
            index=0,
        )

    service = _get_service(use_clahe=use_clahe, use_bilateral=use_bilateral)

    patchcore_active = service.patchcore is not None
    classifier_active = service.classifier is not None

    with st.sidebar:
        st.markdown("### 5. Active Model Status")
        pc_label = "Loaded (WideResNet50)" if patchcore_active else "Saliency Fallback (Untrained)"
        clf_label = "Loaded (EfficientNet-B0)" if classifier_active else "Heuristic Fallback (Untrained)"
        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.06); border: 1px solid #334155;
                        border-radius: 10px; padding: 0.7rem 0.85rem; font-size: 0.78rem;">
                <div><strong>Track A (PatchCore):</strong> {pc_label}</div>
                <div style="margin-top:0.3rem;"><strong>Track B (Classifier):</strong> {clf_label}</div>
                <div style="margin-top:0.3rem;"><strong>Default Thr:</strong> {service.default_threshold:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---- Executive Header Banner ----
    pc_badge_cls = "fm-badge-emerald" if patchcore_active else "fm-badge-amber"
    clf_badge_cls = "fm-badge-emerald" if classifier_active else "fm-badge-amber"
    clahe_badge_cls = "fm-badge-emerald" if use_clahe else "fm-badge-navy"
    st.markdown(
        f"""
        <div class="fm-banner">
            <div class="fm-banner-title">🔍 FactoryMind v2 — CV Defect &amp; Anomaly Inspector</div>
            <div class="fm-banner-sub">
                Screen E • Evidence-Grounded Manufacturing Quality Localization, Sensitivity Analysis &amp; Operator Adjudication
            </div>
            <div class="fm-badge-row">
                <span class="fm-badge {pc_badge_cls}">
                    PatchCore Unsupervised: {"Active" if patchcore_active else "Fallback Mode"}
                </span>
                <span class="fm-badge {clf_badge_cls}">
                    EfficientNet-B0 Classifier: {"Active" if classifier_active else "Fallback Mode"}
                </span>
                <span class="fm-badge {clahe_badge_cls}">
                    LAB CLAHE: {"ON" if use_clahe else "OFF"}
                </span>
                <span class="fm-badge fm-badge-navy">
                    Asset: {asset_id} • Batch: {batch_id}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Image Acquisition Based on Sidebar Mode ----
    uploaded_files = []
    if mode == "Single Image":
        single = st.file_uploader(
            "Upload Single Inspection Image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            accept_multiple_files=False,
        )
        if single is not None:
            uploaded_files = [single]
    elif mode == "Batch Upload":
        uploaded_files = st.file_uploader(
            "Upload Batch of Packaging / PCB Images",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            accept_multiple_files=True,
        ) or []

    inspections: List[InspectionResult] = []
    calibration_labels: List[int] = []

    if uploaded_files:
        for uf in uploaded_files:
            raw = uf.read()
            pil = Image.open(io.BytesIO(raw)).convert("RGB")
            res = service.inspect_image(
                pil,
                filename=uf.name,
                threshold_override=threshold,
                raw_bytes=raw,
                compute_gradcam=show_gradcam,
            )
            inspections.append(res)
            low = uf.name.lower()
            calibration_labels.append(0 if ("normal" in low or "good" in low) else 1)
    elif mode == "Synthetic Demo":
        for name, arr, is_anom in _generate_demo_samples():
            res = service.inspect_image(
                arr,
                filename=name,
                threshold_override=threshold,
                compute_gradcam=show_gradcam,
            )
            inspections.append(res)
            calibration_labels.append(is_anom)

    if not inspections:
        st.markdown(
            """
            <div class="fm-card">
                <strong>Ready for Inspection:</strong> Upload image(s) above or switch the sidebar
                <strong>Input Source</strong> to <em>Synthetic Demo</em> to preview live anomaly heatmaps,
                threshold trade-offs, and typed <code>EvidenceItem</code> capture.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # ---- Image Selection & Top-Level KPI Cards ----
    scores = [r.anomaly_score for r in inspections]
    tradeoff = compute_threshold_tradeoff(calibration_labels, scores, threshold=threshold)

    sel_col1, sel_col2 = st.columns([2.2, 1.0])
    with sel_col1:
        selected_name = st.selectbox(
            "Active Inspection Unit",
            options=[r.filename for r in inspections],
            help="Select an image from the current batch to inspect its localization map and submit operator review.",
        )
    selected = next(r for r in inspections if r.filename == selected_name)
    top_conf = max(selected.class_probabilities.values()) * 100.0
    score_delta = selected.anomaly_score - selected.threshold
    status_html = (
        '<span class="fm-status-fail">DEFECTIVE / ANOMALY</span>'
        if selected.is_anomalous
        else '<span class="fm-status-pass">NORMAL / PASSED</span>'
    )
    with sel_col2:
        st.markdown(
            f"""
            <div style="padding-top: 1.65rem; text-align: right;">
                {status_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    accent_status = "#DC2626" if selected.is_anomalous else "#059669"
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="fm-kpi-card" style="border-top-color: {accent_status};">
                <div class="fm-kpi-label">Anomaly Score</div>
                <div class="fm-kpi-value">{selected.anomaly_score:.3f}</div>
                <div class="fm-kpi-sub">Threshold: {selected.threshold:.2f} ({"+" if score_delta >= 0 else ""}{score_delta:.3f})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="fm-kpi-card" style="border-top-color: #800020;">
                <div class="fm-kpi-label">Predicted Defect Class</div>
                <div class="fm-kpi-value">{_format_label(selected.predicted_defect)}</div>
                <div class="fm-kpi-sub">Model: {selected.model_version}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="fm-kpi-card" style="border-top-color: #D97706;">
                <div class="fm-kpi-label">Classifier Confidence</div>
                <div class="fm-kpi-value">{top_conf:.1f}%</div>
                <div class="fm-kpi-sub">SHA-256: {selected.image_sha256[:12]}…</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        flagged_cnt = sum(1 for r in inspections if r.is_anomalous)
        st.markdown(
            f"""
            <div class="fm-kpi-card" style="border-top-color: #0F172A;">
                <div class="fm-kpi-label">Batch Inspection Status</div>
                <div class="fm-kpi-value">{flagged_cnt} / {len(inspections)} Flagged</div>
                <div class="fm-kpi-sub">Precision {tradeoff['precision']:.2f} • Recall {tradeoff['recall']:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

    # ---- Tabbed Workspace ----
    tab_visual, tab_analytics, tab_review = st.tabs(
        [
            "🔍 Visual Inspection & Heatmap Overlay",
            "📈 Threshold & Trade-off Analytics",
            "📝 Operator Review & Typed Evidence",
        ]
    )

    # ==================== TAB 1: VISUAL INSPECTION ====================
    with tab_visual:
        display_heatmap = (
            _draw_anomaly_bounding_regions(
                selected.heatmap_overlay,
                selected.anomaly_map,
                selected.is_anomalous,
            )
            if highlight_boxes
            else selected.heatmap_overlay
        )

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown('<div class="fm-card">', unsafe_allow_html=True)
            st.markdown("**Original / Preprocessed Input (224×224)**")
            st.image(
                selected.rgb_preprocessed,
                caption=f"{selected.filename} ({'LAB CLAHE' if use_clahe else 'Raw RGB'})",
                use_container_width=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with col_b:
            st.markdown('<div class="fm-card">', unsafe_allow_html=True)
            st.markdown("**Pixel Anomaly Heatmap Overlay**")
            st.image(
                display_heatmap,
                caption=(
                    f"Score={selected.anomaly_score:.3f} vs Thr={selected.threshold:.2f} "
                    + ("• Gold boxes = peak regions" if (highlight_boxes and selected.is_anomalous) else "")
                ),
                use_container_width=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with col_c:
            st.markdown('<div class="fm-card">', unsafe_allow_html=True)
            if selected.gradcam_overlay is not None:
                st.markdown("**EfficientNet-B0 Grad-CAM Localization**")
                st.image(
                    selected.gradcam_overlay,
                    caption=f"Class Activation: {_format_label(selected.predicted_defect)} ({top_conf:.1f}%)",
                    use_container_width=True,
                )
            else:
                st.markdown("**Defect Class Probability Profile**")
                prob_df = pd.DataFrame(
                    [
                        {
                            "Class": _format_label(k),
                            "Probability (%)": round(v * 100.0, 2),
                        }
                        for k, v in sorted(
                            selected.class_probabilities.items(),
                            key=lambda kv: kv[1],
                            reverse=True,
                        )
                    ]
                )
                st.bar_chart(prob_df.set_index("Class"), color="#800020")
                st.dataframe(prob_df, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("#### Batch Inspection Roster")
        summary_df = pd.DataFrame(
            [
                {
                    "Image": r.filename,
                    "Anomaly Score": round(r.anomaly_score, 4),
                    "Threshold": round(r.threshold, 2),
                    "Status": "🔴 ANOMALY" if r.is_anomalous else "🟢 NORMAL",
                    "Predicted Defect": _format_label(r.predicted_defect),
                    "Confidence (%)": round(max(r.class_probabilities.values()) * 100.0, 1),
                    "Model": r.model_version,
                }
                for r in inspections
            ]
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # ==================== TAB 2: THRESHOLD & TRADE-OFF ANALYTICS ====================
    with tab_analytics:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Live Precision", f"{tradeoff['precision']:.3f}")
        m2.metric("Live Recall", f"{tradeoff['recall']:.3f}")
        m3.metric("Live F1 Score", f"{tradeoff['f1']:.3f}")
        m4.metric("False Alarm Rate (FPR)", f"{tradeoff['fpr']:.3f}")
        m5.metric("TP / FP / FN / TN", f"{tradeoff['tp']}/{tradeoff['fp']}/{tradeoff['fn']}/{tradeoff['tn']}")

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown('<div class="fm-card">', unsafe_allow_html=True)
            st.markdown("**Precision / Recall / FPR Sensitivity Curve**")
            sweep = np.linspace(0.0, max(1.0, max(scores) * 1.15), 45)
            precs = [compute_threshold_tradeoff(calibration_labels, scores, t)["precision"] for t in sweep]
            recs = [compute_threshold_tradeoff(calibration_labels, scores, t)["recall"] for t in sweep]
            fprs = [compute_threshold_tradeoff(calibration_labels, scores, t)["fpr"] for t in sweep]

            fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=140)
            fig.patch.set_facecolor("#F8FAFC")
            ax.set_facecolor("#FFFFFF")
            ax.plot(sweep, precs, label="Precision", color="#0F172A", linewidth=2.2)
            ax.plot(sweep, recs, label="Recall", color="#059669", linewidth=2.2)
            ax.plot(sweep, fprs, label="False Alarm Rate (FPR)", color="#D97706", linewidth=1.8, linestyle=":")
            ax.axvline(threshold, color="#DC2626", linestyle="--", linewidth=2.0, label=f"Active Thr = {threshold:.2f}")
            ax.set_xlabel("Anomaly Score Threshold")
            ax.set_ylabel("Rate")
            ax.set_ylim(-0.05, 1.05)
            ax.legend(fontsize=8, frameon=True)
            ax.grid(True, linestyle="--", alpha=0.3)
            st.pyplot(fig, clear_figure=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with chart_col2:
            st.markdown('<div class="fm-card">', unsafe_allow_html=True)
            st.markdown("**Batch Anomaly Score Distribution vs. Operating Cutoff**")
            fig2, ax2 = plt.subplots(figsize=(6.0, 3.6), dpi=140)
            fig2.patch.set_facecolor("#F8FAFC")
            ax2.set_facecolor("#FFFFFF")
            names = [r.filename[:18] for r in inspections]
            bar_colors = ["#DC2626" if r.is_anomalous else "#059669" for r in inspections]
            y_pos = np.arange(len(names))
            ax2.barh(y_pos, scores, color=bar_colors, edgecolor="#0F172A", linewidth=0.5)
            ax2.axvline(threshold, color="#D97706", linestyle="--", linewidth=2.0, label=f"Cutoff = {threshold:.2f}")
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels(names, fontsize=8)
            ax2.invert_yaxis()
            ax2.set_xlabel("Anomaly Score")
            ax2.legend(fontsize=8, frameon=True)
            ax2.grid(True, axis="x", linestyle="--", alpha=0.3)
            st.pyplot(fig2, clear_figure=True)
            st.markdown("</div>", unsafe_allow_html=True)

    # ==================== TAB 3: OPERATOR REVIEW & EVIDENCE ====================
    with tab_review:
        st.markdown(
            f"""
            <div class="fm-card">
                <strong>Active Unit Under Review:</strong> <code>{selected.filename}</code> &nbsp;|&nbsp;
                <strong>Model Prediction:</strong> <code>{selected.predicted_defect}</code> ({top_conf:.1f}%) &nbsp;|&nbsp;
                <strong>Anomaly Score:</strong> <code>{selected.anomaly_score:.4f}</code> &nbsp;|&nbsp;
                <strong>Link Quality:</strong> <code>{link_quality}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

        label_options = list(getattr(service, "class_names", OWN_DEFECT_CLASSES))
        default_idx = (
            label_options.index(selected.predicted_defect)
            if selected.predicted_defect in label_options
            else 0
        )

        with st.form("operator_correction_form"):
            fc1, fc2, fc3 = st.columns([1.2, 1.0, 1.0])
            corrected_label = fc1.selectbox(
                "Verified / Corrected Defect Class",
                options=label_options,
                index=default_idx,
                format_func=_format_label,
            )
            operator_id = fc2.text_input("Operator ID", value="qa_operator_01")
            fc3.text_input("Asset / Batch Reference", value=f"{asset_id} / {batch_id}", disabled=True)
            notes = st.text_area(
                "Inspection & Root-Cause Notes",
                placeholder="e.g., Cap tilted ~5 deg under side LED illumination; verified against SOP-CAP-02.",
            )
            submitted = st.form_submit_button("💾 Save as Typed Image Evidence (EvidenceItem)")

        if submitted:
            out_img_dir = resolve_repo_path("artifacts/cv/evidence/images")
            out_img_dir.mkdir(parents=True, exist_ok=True)
            saved_img_path = out_img_dir / selected.filename
            Image.fromarray(selected.rgb_preprocessed).save(saved_img_path)

            evidence = build_image_evidence(
                inspection=selected,
                tenant_id=tenant_id,
                asset_id=asset_id,
                batch_id=batch_id,
                operator_id=operator_id,
                corrected_label=corrected_label,
                correction_notes=notes,
                link_quality=link_quality,
                content_pointer=str(saved_img_path),
            )
            store_file = save_image_evidence(evidence)
            st.toast(f"Saved EvidenceItem {evidence.evidence_id}", icon="✅")
            st.success(
                f"EvidenceItem `{evidence.evidence_id}` persisted to `{store_file}` "
                f"(final label: `{evidence.metadata.get('final_defect_label')}`)."
            )
            with st.expander("View Saved Typed EvidenceItem JSON", expanded=True):
                st.json(evidence.model_dump())

        history = load_image_evidence_history()
        if history:
            with st.expander(f"📋 Saved Typed Image Evidence Log ({len(history)} records)", expanded=False):
                hist_rows = [
                    {
                        "Evidence ID": ev.evidence_id,
                        "Asset": ev.asset_id,
                        "Batch": ev.batch_id,
                        "Predicted": ev.metadata.get("predicted_defect"),
                        "Final Label": ev.metadata.get("final_defect_label"),
                        "Corrected": ev.metadata.get("operator_corrected"),
                        "Anomaly Score": ev.metadata.get("anomaly_score"),
                        "Link Quality": ev.link_quality,
                    }
                    for ev in history[-20:]
                ]
                st.dataframe(pd.DataFrame(hist_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
