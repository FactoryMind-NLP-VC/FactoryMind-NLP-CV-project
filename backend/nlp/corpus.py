# -*- coding: utf-8 -*-
"""
backend/nlp/corpus.py
=====================
Member 3 — Section 5.1: Bilingual Corpus Creation (5 SOPs + 150-300 simulated
tickets & handover notes in EN, Egyptian Arabic, and Arabizi) with template-level
train/test splitting so entire templates are held out for testing.
"""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

from backend.nlp.normalize_ar import detect_language, normalize_text

CAUSE_FAMILIES = [
    "cap_misalignment",
    "torque_drift",
    "label_feed_jam",
    "fill_level_variation",
    "calibration_drift",
    "other",
]

SOPS: List[Dict[str, str]] = [
    {
        "doc_id": "SOP-CAP-01",
        "sop_version": "v2.3",
        "tenant_id": "tenant_demo",
        "asset_id": "CAP-01",
        "cause_family": "cap_misalignment",
        "language": "en",
        "simulated": "true",
        "text": (
            "SOP-CAP-01 (v2.3): Capper 1 Alignment & Chute Inspection. "
            "If tilted or off-center caps exceed 1.5% on LINE-A, inspect the star-wheel guide "
            "and capper chuck height. Standard air pressure is 6.0 bar and line speed 120 rpm. "
            "Do not adjust chuck torque before verifying chute rail clearance."
        ),
    },
    {
        "doc_id": "SOP-TRQ-02",
        "sop_version": "v1.8",
        "tenant_id": "tenant_demo",
        "asset_id": "CAP-02",
        "cause_family": "torque_drift",
        "language": "mixed",
        "simulated": "true",
        "text": (
            "SOP-TRQ-02 (v1.8): Capping Head Torque Drift / معايرة عزم الغطاء. "
            "Nominal torque on Capper 2 is 2.4 Nm at 45 deg C max motor temperature. "
            "عند ارتفاع حرارة الموتور عن 55 deg C يحدث انحراف في العزم (torque drift). "
            "Check clutch spring tension and log torque meter reading before restart."
        ),
    },
    {
        "doc_id": "SOP-LBL-03",
        "sop_version": "v3.1",
        "tenant_id": "tenant_demo",
        "asset_id": "LBL-01",
        "cause_family": "label_feed_jam",
        "language": "ar",
        "simulated": "true",
        "text": (
            "SOP-LBL-03 (v3.1): إجراءات فك انحشار وحدة الملصقات (Labeler 1). "
            "عند توقف سير الملصقات أو وجود ملصق معوج، يجب تنظيف رول السحب من بقايا الغراء "
            "وضبط شد البكرة على 1.2 bar ومراجعة حساس الورق قبل تشغيل الوردية."
        ),
    },
    {
        "doc_id": "SOP-FIL-04",
        "sop_version": "v2.0",
        "tenant_id": "tenant_demo",
        "asset_id": "FIL-01",
        "cause_family": "fill_level_variation",
        "language": "en",
        "simulated": "true",
        "text": (
            "SOP-FIL-04 (v2.0): Piston Filler 01 Volume Consistency. "
            "Target fill volume is 500 ml (+/- 3 ml). Low fill or foam overflow indicates "
            "air leak in manifold seal or pressure drop below 4.5 bar. Inspect O-rings and purge line."
        ),
    },
    {
        "doc_id": "SOP-CAL-05",
        "sop_version": "v1.4",
        "tenant_id": "tenant_demo",
        "asset_id": "CAM-01",
        "cause_family": "calibration_drift",
        "language": "mixed",
        "simulated": "true",
        "text": (
            "SOP-CAL-05 (v1.4): Vision Camera 1 Calibration / معايرة كاميرا الفحص. "
            "Run golden reference bottle test every shift. If false reject rate rises without "
            "physical defects, recalibrate exposure and white-balance under 6500K dome lighting."
        ),
    },
]

# Held-out template split: TRAIN_TEMPLATES (17) vs TEST_TEMPLATES (9)
TRAIN_TEMPLATES: List[Tuple[str, str, str, str]] = [
    ("T_TR_01", "cap_misalignment", "CAP-01", "Capper 1 chute jammed during {shift} shift; tilted cap observed at {speed} rpm."),
    ("T_TR_02", "cap_misalignment", "CAP-01", "ماكينة الغطا 1 بتطلع غطا مايل في وردية {shift_ar} والضغط {pressure} بار."),
    ("T_TR_03", "cap_misalignment", "CAP-01", "makina Capper 1 feeha ghata mayel we el sor3a {speed} rpm."),
    ("T_TR_04", "torque_drift", "CAP-02", "Capper 2 torque dropped to {torque} Nm; motor temperature reached {temp} deg C."),
    ("T_TR_05", "torque_drift", "CAP-02", "عزم رأس الغطا 2 نزل لـ {torque} نيوتن متر وسخونة الموتور وصلت {temp} مئوية."),
    ("T_TR_06", "torque_drift", "CAP-02", "matoor Capper 2 feeh so5ona {temp} deg C we el 3azm wa2ef."),
    ("T_TR_07", "label_feed_jam", "LBL-01", "Labeler 1 web snapped and label skewed; cleaned glue roller at {pressure} bar."),
    ("T_TR_08", "label_feed_jam", "LBL-01", "انحشار في ماكينة الملصقات 1 والملصق معوج على السير في وردية {shift_ar}."),
    ("T_TR_09", "label_feed_jam", "LBL-01", "makina Labeler 1 feeha laz2 ma3woog we el seir waqef."),
    ("T_TR_10", "fill_level_variation", "FIL-01", "Filler 1 low fill {vol} ml detected; pneumatic pressure fell to {pressure} bar."),
    ("T_TR_11", "fill_level_variation", "FIL-01", "تذبذب في مستوى التعبئة على ماكينة التعبئة 1 الحجم {vol} مل والضغط {pressure} بار."),
    ("T_TR_12", "fill_level_variation", "FIL-01", "makina Filler 1 feeha tasreeb hawa we el ta2beea {vol} ml."),
    ("T_TR_13", "calibration_drift", "CAM-01", "Vision Camera 1 throwing false rejects; recalibrated sensor under shift {shift}."),
    ("T_TR_14", "calibration_drift", "CAM-01", "كاميرا الفحص 1 بتعمل رفض كاذب ومحتاجه معايرة للحساس في وردية {shift_ar}."),
    ("T_TR_15", "calibration_drift", "CAM-01", "7assas Vision Camera 1 mehtag mo3ayra fe wardiya {shift}."),
    ("T_TR_16", "other", "CAP-01", "Routine cleaning and lubrication completed on LINE-A during {shift} shift; no fault."),
    ("T_TR_17", "other", "FIL-01", "تم عمل صيانة وقائية وتنظيف عام على الخط في وردية {shift_ar} بدون أعطال."),
]

TEST_TEMPLATES: List[Tuple[str, str, str, str]] = [
    ("T_TE_01", "cap_misalignment", "CAP-01", "Off-center caps piling up on Capping Head 01 outlet at {speed} rpm; checked star-wheel."),
    ("T_TE_02", "cap_misalignment", "CAP-01", "الغطا طالع مايل من رأس التغطية ١ والسرعة {speed} لفة/دقيقة."),
    ("T_TE_03", "torque_drift", "CAP-02", "Torque Head 2 overheating at {temp} °C causing loose caps ({torque} Nm)."),
    ("T_TE_04", "torque_drift", "CAP-02", "harara {temp} deg C fe matoor Capper 2 we 3azm el ghata da3eef {torque} Nm."),
    ("T_TE_05", "label_feed_jam", "LBL-01", "Label Feed 01 torn backing paper; adhesive buildup stopped conveyor."),
    ("T_TE_06", "label_feed_jam", "LBL-01", "سير الملصقات اتعطل والورق اتقطع عند {pressure} بار."),
    ("T_TE_07", "fill_level_variation", "FIL-01", "Piston Filler 01 underfilling bottles at {vol} ml due to manifold air leak ({pressure} bar)."),
    ("T_TE_08", "calibration_drift", "CAM-01", "Optical Inspector sensor drift flagged normal bottles during {shift} shift."),
    ("T_TE_09", "other", "LBL-01", "Scheduled blade replacement and shift handover check complete on {shift}."),
]


def _inject_noise(text: str, rng: random.Random) -> str:
    """Injects realistic typos, abbreviations, Arabic-Indic digits, and missing asset IDs."""
    if rng.random() < 0.25:
        text = text.replace("pressure", "press.").replace("temperature", "temp.")
    if rng.random() < 0.20 and any("\u0600" <= c <= "\u06FF" for c in text):
        text = text.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
    if rng.random() < 0.15:
        text = text.replace("Capper 1", "Capper").replace("Filler 1", "Filler")
    return text


def generate_bilingual_corpus(
    n_tickets: int = 240,
    seed: int = 42,
    output_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Generates simulated bilingual tickets split strictly by template plus 5 SOPs."""
    rng = random.Random(seed)
    base_ts = datetime(2026, 10, 1, 6, 0, 0, tzinfo=timezone.utc)
    tickets: List[Dict[str, str]] = []

    n_train = int(n_tickets * 0.75)
    for i in range(n_tickets):
        is_train = i < n_train
        pool = TRAIN_TEMPLATES if is_train else TEST_TEMPLATES
        tpl_id, cause, asset_id, tpl = pool[i % len(pool)]

        raw_text = tpl.format(
            shift=rng.choice(["morning", "evening", "night"]),
            shift_ar=rng.choice(["الصباحية", "المسائية", "الليلية"]),
            speed=rng.choice([110, 120, 135, 145]),
            pressure=round(rng.uniform(3.2, 6.4), 1),
            torque=round(rng.uniform(1.4, 2.8), 1),
            temp=rng.randint(48, 72),
            vol=rng.randint(470, 515),
        )
        noisy_text = _inject_noise(raw_text, rng)
        norm_text = normalize_text(noisy_text)
        ts = (base_ts + timedelta(minutes=35 * i)).isoformat()

        tickets.append(
            {
                "ticket_id": f"TKT-{i+1:04d}",
                "tenant_id": "tenant_demo",
                "line_id": "LINE-A",
                "asset_id": asset_id,
                "batch_id": f"BATCH-{200 + (i // 10)}",
                "timestamp_utc": ts,
                "template_id": tpl_id,
                "split": "train" if is_train else "test",
                "cause_family": cause,
                "language": detect_language(noisy_text),
                "raw_text": noisy_text,
                "normalized_text": norm_text,
                "sop_version": "n/a",
                "simulated": "true",
            }
        )

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "sops.json", "w", encoding="utf-8") as f:
            json.dump(SOPS, f, ensure_ascii=False, indent=2)
        with open(output_dir / "tickets_bilingual.json", "w", encoding="utf-8") as f:
            json.dump(tickets, f, ensure_ascii=False, indent=2)

    return SOPS, tickets
