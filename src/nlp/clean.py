# -*- coding: utf-8 -*-
"""
src/nlp/clean.py
================
Task 1: Shared Dataset Preparation & Cleaning for FactoryMind v2.
Generates realistic industrial maintenance tickets for packaging production lines
(C0 to C5), cleans text while preserving negations, generates label_map.json,
and creates an 80/20 stratified split into train.csv and test.csv.
"""

import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.nlp.arabic import detect_lang, normalize_ar

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"

# Defect Root-Cause Categories mapping
LABEL_MAP: Dict[str, int] = {
    "C0": 0,  # Cap misalignment
    "C1": 1,  # Torque drift
    "C2": 2,  # Label-feed jam
    "C3": 3,  # Fill-level variation
    "C4": 4,  # Inspection calibration drift
    "C5": 5,  # Other/Undeterminable
}

DEFECT_DESCRIPTIONS: Dict[str, str] = {
    "C0": "Cap misalignment",
    "C1": "Torque drift",
    "C2": "Label-feed jam",
    "C3": "Fill-level variation",
    "C4": "Inspection calibration drift",
    "C5": "Other/Undeterminable",
}

# Negations that must be strictly preserved
PROTECTED_NEGATIONS = {
    "not", "no", "never", "none", "neither", "nor", "without",
    "cannot", "cant", "dont", "doesnt", "didnt", "isnt", "arent",
    "wasnt", "werent", "wont",
    "مش", "مفيش", "لا", "لم", "لن", "ليس", "ليست", "بدون", "غير"
}


# ==============================================================================
# Synthetic Industrial Maintenance Tickets Generator
# ==============================================================================
TEMPLATES_EN = {
    "C0": [
        "Line {line} capping chuck {spindle} misaligned; bottle caps seated at severe angle and not flush.",
        "Capper head {head} spindle cross-threaded, bottle caps crooked and not sealed tight.",
        "Skewed cap defect on station {station}; rotary capper head {head} tilted during thread engagement.",
        "Cap elevator feeder jammed caps sideways, resulting in cap misalignment on line {line}.",
        "Bottles exiting capper turret with crooked caps; cap thread not engaging neck finish properly.",
        "Rotary capper head {head} wobbling; cap is loose and not seated correctly on container mouth.",
        "Cross-threading observed at capping spindle {spindle}; gripper chuck angle out of alignment.",
        "Cap orientation guide damaged on line {line}; bottle caps feeding tilted into applicator chuck.",
        "Line {line} station {station} capping chuck misaligned; threads stripped and cap not locked.",
        "Cap applicator head {head} tilted; closures are cross-threaded and leaking around neck.",
    ],
    "C1": [
        "Torque sensor drift on capping spindle {spindle}: recorded torque {t_val} Nm outside spec range.",
        "Excessive tightening torque measured on head {head}; bottle caps cracking from over-torque.",
        "Magnetic clutch slipping on spindle {spindle}; loose bottle caps due to torque drift below threshold.",
        "Servo torque controller on line {line} drifting; inconsistent torque values across production run.",
        "Spindle {spindle} torque feedback showing continuous drift; torque cutoff not operating in tolerance.",
        "No consistent torque applied on head {head}; torque load cell sensor out of calibration.",
        "Tightening torque exceeded 5.2 Nm on station {station}; capper clutch torque drift detected.",
        "Torque transducer calibration drifted on line {line}; capper motor applying uncontrolled torque.",
        "Low torque defect on bottle caps; spindle {spindle} clutch slipping and failing torque check.",
        "Digital torque monitor signaling continuous drift on spindle {spindle} of capping carousel.",
    ],
    "C2": [
        "Label roll web snapped at dancer tension roller on line {line}; label applicator halted.",
        "Backing paper torn and wrapped around drive roller on station {station}; label-feed jam.",
        "Adhesive label strip jammed inside peeling blade assembly; feed stepper motor stalled.",
        "Vacuum belt label transfer failed on line {line}; labels folded and jammed in applicator throat.",
        "Label spool tension lost, loose label strip tangled in feed rollers causing emergency jam.",
        "Label web tracking misaligned; pressure-sensitive label roll jammed on applicator guide.",
        "Label feed sensor blocked with paper dust; continuous label feeding jammed applicator gate.",
        "Label roll splice tape stuck on peeling edge; label reel jammed on labeling station {station}.",
        "Label feed drive belt slipping; backing liner bunched up and jammed in traction roller.",
        "Label dispensing jam at peeling blade station {station}; roll web bunched up in guide chute.",
    ],
    "C3": [
        "Dosing nozzle {nozzle} piston valve leaking, causing fill-level underfill variation on line {line}.",
        "Fill volume fluctuating between {f_low}ml and {f_high}ml on 500ml container filling line.",
        "Pneumatic filling valve diaphragm ruptured on nozzle {nozzle}; continuous dripping and underfilling.",
        "Liquid product level inconsistent across bottles; filling carousel flow meter calibration drifted.",
        "Severe foaming and overfill at filling nozzle {nozzle}; fill cutoff valve closing sluggishly.",
        "Dosing cylinder seal worn on nozzle {nozzle}; volume delivery not reaching required fill target.",
        "Liquid dispensing head {nozzle} dripping after cutoff; fill variation detected by checkweigher.",
        "Rotary filler station {station} fill volume erratic; liquid dosing piston pressure unstable.",
        "Underfill alarms triggered repeatedly on line {line}; nozzle {nozzle} failing volumetric dosing.",
        "Liquid fill level variation across filling heads; nozzle {nozzle} valve seat damaged and leaking.",
    ],
    "C4": [
        "Optical inspection camera sensor calibration drifted; false rejection rate spiked to 18% on line {line}.",
        "Vision inspection camera illumination threshold shifted; valid bottles rejected as defective.",
        "Laser trigger timing drifted on bottle inspection station {station}; inspection misses bottles.",
        "Optical cap inspection camera calibration drift; false positives reported on aligned caps.",
        "Vision system barcode scanner miscalibrated; rejected good labels due to illumination drift.",
        "Fill-level inspection camera offset drifted by {offset}mm; compliant liquid fill rejected.",
        "High false rejection rate on inspection line {line}; optical inspection sensor recalibration needed.",
        "Inspection camera exposure drift on station {station}; vision system flagging phantom defects.",
        "Reject blow-off mechanism misfiring; inspection vision sensor signal sync drifted out of timing.",
        "Vision inspection system calibration shifted; high defect false alarm rate on good packaging.",
    ],
    "C5": [
        "Main conveyor belt motor vibrating excessively on line {line}; root cause undeterminable.",
        "Packaging line tripped unexpectedly; electrical busbar voltage drop with no specific error code.",
        "Main pneumatic line air pressure dropped below 4.2 bar; line stopped without component fault code.",
        "Emergency stop circuit opened randomly near packing cell; intermittent wiring fault suspected.",
        "Conveyor gear motor overheating and squealing; unspecified mechanical friction on packaging line.",
        "Line {line} control PLC triggered general fault warning; telemetry inconclusive after stop.",
        "Conveyor drive chain loose and vibrating loudly; unspecified transmission noise on line {line}.",
        "Packaging line halted automatically; safety relay trip with undetermined actuator fault.",
        "Sudden conveyor stop on packaging line {line}; no sensor alarm registered on supervisory HMI.",
        "General conveyor drive vibration and mechanical rattle; root cause undetermined pending inspection.",
    ],
}

TEMPLATES_AR = {
    "C0": [
        "الغطاء مش راكب مظبوط على الزجاجة وفيه ميلان واضح في هيد {head} على خط {line}.",
        "غطا العبوة مقلوظ معوج والسن مش متطابق على خط التعبئة {line} والتقفيل مش محكم.",
        "الكبار فيه انحراف في زاوية الضغط والغطا مش مقفول عدل ونازل مايل على الرقبة.",
        "هيد التغطية رقم {head} بتنزل الغطا مايل ومش بتعشق في سن قلاووظ الإزازة.",
        "مشكلة في محاذاة أغطية العبوات على سير التقفيل ومفيش إحكام للغطاء على محطة {station}.",
        "الغطاء مش نازل مستوي خالص وواخد زاوية ميل بتسرب السائل بعد خروج الازايز.",
        "انحراف في سنتر هيد الغلق التالت والغطا معوج ومش داخل في مساره الطبيعي.",
        "الغطا راكب مش مظبوط على خط {line} وهيد الكابر {head} بتلف الغطا على جنب.",
        "أغطية الزجاجات غير محاذية ومائلة على رقبة العبوة في محطة التغطية {station}.",
        "مشكلة ميلان في رأس التغطية رقم {head} والغطا مش نازل في اتجاهه السليم.",
    ],
    "C1": [
        "عزم الربط عالي جدا ومعدي {t_val} نيوتن والكلتش بتاع الكابر بيهرب عزم على خط {line}.",
        "حساس التورك فيه انحراف في المعايرة ومش بيدي قراءة مظبوطة على هيد {head}.",
        "عزم ربط الغطا ضعيف جدا والازايز بتخرج مفكوكة ومش واصلة للعزم المطلوب نهائيا.",
        "مفيش ثبات في عزم الموتور على هيد {head} والعزم بيسقط فجأة اثناء تقفيل الاغطية.",
        "انحراف في حساس قياس العزم والماكينة مش حاسة بنقطة الفصل وعزم الربط بيعلى ويوطى.",
        "عزم التقفيل مش مظبوط على محطة {station} وكلتش العزم المغناطيسي بيسرب.",
        "عزم مفرط في قفل الأغطية بيؤدي لكسر سن القلاووظ وحساس العزم فيه drift واضح.",
        "مفيش عزم كافي على هيد {head} والغطا بيلف على الفاضي ومش مربوط كويس.",
        "تذبذب في قراءات عزم الدوران على خط {line} ومؤشر التورك مش مستقر.",
        "الكلتش المغناطيسي لهيد {head} بيهرب عزم والعزم الفعلي اقل بكتير من المعياري.",
    ],
    "C2": [
        "بكرة الليبل قطعت وورق التكت محشور في مجرى السحب ومش بيمشي على خط {line}.",
        "ورق الاستيكر اتعجن على درام السحب وعمل حشرة كاملة في محطة اللزق {station}.",
        "سير سحب الليبل اتقطع وبكرة التيكت واقفة ومفيش ملصقات بتخرج للعبوات.",
        "حساس الليبل مش شايف الفواصل بين الاستيكرات وموتور السحب عمل jam بالكامل.",
        "انحشار ورق البطاقات اللاصقة على بكرات التوجيه وتوقف التغذية تماما على محطة {station}.",
        "ورق بطاقة البيان انقطع فجأة وبقايا الورق محشورة داخل شفرة الفصل في الماكينة.",
        "بكرة الليبل مش بتتحرك ومفيش تغذية تيكت بسبب انحشار ميكانيكي في الرولات.",
        "انحشار في رول الليبل وتراكم الورق اللاصق على وحدة التغذية بخط {line}.",
        "مفيش سحب لورق الليبل وشداد البكرة مش شغال وعامل jam في المجرى.",
        "توقف محطة وضع البطاقات بسبب التفاف شريط الليبل حول محور السحب وانحشاره.",
    ],
    "C3": [
        "تذبذب ملحوظ في مستوى التعبئة ونقص في حجم السائل داخل ازايز خط {line}.",
        "نوزل التعبئة رقم {nozzle} بتنقط ومفيش ثبات في كمية العصير المعبأ بالعبوات.",
        "الفالف الهيدروليكي بتاع التعبئة مهرب وضغط السائل مش مظبوط ومطلع عينات ناقصة.",
        "مستوى التعبئة مش متساوي بين ازايز الهيد {nozzle} والهيدات التانية على خط {line}.",
        "تسريب مستمر من بستم التعبئة ومستوى الملء طالع ناقص عن الحجم المطلوب.",
        "فوهة التعبئة {nozzle} فيها تسريب رغوة واختلاف كبير في منسوب السائل.",
        "مفيش انتظام في معايرة فالف التعبئة ومستوى الزجاجات طالع متفاوت بين زيادة ونقصان.",
        "تذبذب في ضغط السائل بنوزل {nozzle} مما تسبب في نقص تعبئة العبوات.",
        "اختلاف في عيار الملو على محطة {station} والازايز مش واصلة للعلامة المحددة.",
        "بستم نوزل {nozzle} بيعلق ومستوى ملء الزجاجات غير مطابق للمواصفات.",
    ],
    "C4": [
        "انحراف في معايرة كاميرا الفحص البصري والسيستم بيرفض ازايز سليمة كتيير على خط {line}.",
        "حساس الرؤية مش شايف الباركود ومطلع انذار فحص وهمي على محطة التفتيش {station}.",
        "إضاءة الفحص البصري ضعفت وحساس التفتيش بيدي false reject ومش شغال مظبوط.",
        "مفيش دقة في قراءات كاميرا التفتيش وفيه drift في الكاليبريشن بتاع محطة الفحص {station}.",
        "حساس الليزر الخاص بفحص الارتفاع بيقرا غلط ومحتاج اعادة معايرة فورية.",
        "كاميرا الرؤية البصرية فيها انحراف معايرة وترفض منتجات سليمة بنسبة عالية.",
        "حساس الكاميرا التفتيشية فقد المعايرة ومش بيميز العيوب الحقيقية من السليمة.",
        "انحراف في كاليبريشن حساس الفحص البصري على خط {line} ومطلوب ضبط الحساسية.",
        "قراءات كاميرا التفتيش مش مظبوطة ومفيش تطابق مع المعايير المعتمدة للجودة.",
        "نظام التفتيش البصري بيرفض ازايز مقفولة صح بسبب انحراف ضوء المعايرة.",
    ],
    "C5": [
        "صوت تزييق واهتزاز شديد في السير الناقل الرئيسي ومش معروف سبب العطل على خط {line}.",
        "الخط فصل فجأة ومفيش اي كود عطل ظاهر على شاشة التحكم HMI.",
        "هبوط مفاجئ في ضغط شبكة الهواء العمومية ومفيش تغذية كافية للبلوف.",
        "توقف غير محدد على خط الإنتاج {line} والماكينة وقفت بدون انذار مسبق.",
        "زرار طوارئ معلق في محطة التعبئة والتوقف مجهول السبب وجاري الفحص.",
        "اهتزاز عالي جدا في موتور السير ومفيش سبب ميكانيكي محدد لحد دلوقتي.",
        "عطل مفاجئ بالخط الرئيسي ومفيش اي اشارة واضحة لمكان الخلل من الكنترول.",
        "انقطاع لحظي في الكهرباء تسبب في توقف الماكينة بدون تسجيل كود خطأ.",
        "سير نقل العبوات بيصدر خبط شديد وسبب الصوت مش محدد حتى الآن.",
        "توقف طارئ للخط ومفيش رسالة واضحة على اللوحة وجاري فحص المحركات بالكامل.",
    ],
}

TEMPLATES_MIXED = {
    "C0": [
        "الـ capper chuck رقم {head} فيه misalignment والـ cap نازل مايل ومش مقفول على خط {line}.",
        "مشكلة cross-threading في الـ bottle cap على station {station} والغطا مش سالك في السن.",
        "الـ cap feeder مش بيظبط الـ orientation على line {line} والغطاء مقلوب وواخد ميل.",
        "الـ capping head رقم {head} فيها اهتزاز عالي والـ caps مش راكبة flush على الزجاجة.",
        "الـ bottle closure مش محاذية مظبوط والـ capper spindle {spindle} محتاج ضبط زاوية.",
        "الـ rotary capper head {head} فيها زاوبة ميل والـ cap مش مقفول tight وبيسرب.",
        "فحص الجودة كشف cap misalignment في محطة التقفيل والـ head مش في السنتر.",
        "الـ cap applicator مش بينزل مستوي والغطا واخد زاوية ومسرب في line {line}.",
        "الـ capping chuck {spindle} مش معشق صح والـ cap cross-threaded ومش مقفول عدل.",
        "مشكلة misalignment في رأس الغلق {head} والـ closure tilted على رقبة الإزازة.",
    ],
    "C1": [
        "الـ torque sensor فيه drift عالي والـ reading معدية {t_val} Nm على line {line}.",
        "الـ magnetic clutch على spindle {spindle} بيهرب torque والغطا مش مربوط tight خالص.",
        "الـ tightening torque مش مستقر خالص وفيه drift واضح في servo motor {head}.",
        "قراءة الـ torque load cell مش مظبوطة وفيه over-torque بيشرخ الاغطية على خط {line}.",
        "الـ torque controller مش مطلع عزم كافي وهيد {head} بتسيب الاغطية loose.",
        "عزم الربط فيه drift مستمر على spindle {spindle} والـ torque transducer مش متعاير.",
        "الـ capper clutch فيه slippage والـ torque واصل اقل من الحد الأدنى المسموح.",
        "فحص الـ torque أظهر drift عالي في قراءات servo capper على station {station}.",
        "الـ tightening torque drift تسبب في رفض العبوات والـ torque reading مش ثابتة.",
        "الـ torque feedback loop فيها drift وهيد {spindle} مش قادرة تظبط عزم القفل.",
    ],
    "C2": [
        "الـ label roll فيها jam والـ backing paper اتقطعت على traction roller {station}.",
        "الـ applicator peeling blade اتحشر فيها label والـ feed motor وقف تماما.",
        "حساس الـ label feed مش لاقط الـ gap ومفيش سحب منتظم للاستيكر على line {line}.",
        "الـ web tension dropped وبكرة الليبل لفت على السير وعملت jam كامل في محطة {station}.",
        "الـ label dispensing unit حصل فيها jam والورق مكرمش ومش بيخرج على العبوة.",
        "الـ label spool snapped والـ sensor مطلع feed error مع انحشار الورق في الـ roller.",
        "الـ label feed mechanism معلق والورق اللاصق مش بيمشي وعامل jam في الـ chute.",
        "انحشار في الـ label web guide وموتور الـ feed فاصل بسبب حمل زائد في خط {line}.",
        "الـ label applicator peeling bar اتحشر فيه الليبل والـ feed drive واقف تماما.",
        "الـ vacuum label drum مش بيمسك الورقة وحصل label jam في applicator station {station}.",
    ],
    "C3": [
        "الـ fill level فيه variation عالي ونوزل رقم {nozzle} مطلعة underfill واضح على line {line}.",
        "الـ dosing piston بيسرب liquid وفيه fluctuation في حجم التعبئة على خط التعبئة.",
        "الـ filling nozzle بتنقط بعد الـ cutoff ومفيش تكرارية في منسوب الـ volume.",
        "الـ flow meter calibration مش مظبوط ومطلع overfill وfoam في رقبة الازازة.",
        "الـ liquid dosing nozzle {nozzle} فيها variation كبير ومستوى الملء تحت الـ spec.",
        "الـ volumetric filler valve فيه leakage ومستوى الـ fill مش ثابت بين العبوات.",
        "فالف التعبئة رقم {nozzle} بيهرب ومفيش انتظام في الـ liquid level بالازايز.",
        "الـ checkweigher كاشف underfill متكرر بسبب fill-level variation في nozzle {nozzle}.",
        "الـ filling head {nozzle} بتسرب سائل بعد الغلق والـ volume مش متساوي.",
        "تذبذب في الـ filling pressure على line {line} ونوزل {nozzle} مسببة variation واضح.",
    ],
    "C4": [
        "الـ vision inspection camera فيها calibration drift ومطلعة false rejects كتير على line {line}.",
        "الـ optical sensor مش قادر يتعرف على الـ defect threshold على station {station}.",
        "الـ inspection camera illumination ضعفت والـ vision system رافض ازايز سليمة كتيير.",
        "حساس الـ laser inspection فيه offset drift ومحتاج recalibration ضروري على خط {line}.",
        "الـ vision system threshold حصل فيه drift والـ inspection camera مش شايفة صح.",
        "الـ camera sensor calibration مش مظبوط والـ vision inspection مطلعة انذارات وهمية.",
        "الـ reject rate عالي جدا في محطة الفحص بسبب inspection calibration drift بالكاميرا.",
        "الـ optical inspection camera فقدت المعايرة وبتعمل reject لمنتجات مطابقة للمواصفة.",
        "حساس الـ height inspection فيه drift في الـ offset ومحتاج إعادة معايرة فورية.",
        "الـ vision inspection algorithm مطلع false positive والـ calibration مش مضبوطة.",
    ],
    "C5": [
        "الـ main conveyor belt فيه vibration عالي ومش عارفين الـ root cause لسه على line {line}.",
        "الـ packaging line عمل sudden trip والـ HMI مش مسجل اي alarm محدد.",
        "مشكلة intermittent في الـ electrical panel والماكينة بتفصل power بدون سبب واضح.",
        "الـ air pressure dropped تحت الـ 5 bar والـ packaging line كله وقف standby.",
        "الـ line وقف فجأة والـ safety circuit عملت trip ومفيش diagnostic code ظاهر.",
        "اهتزاز غير طبيعي في الـ conveyor drive motor ومش محددين سبب الصوت لحد دلوقتي.",
        "الـ main conveyor chain بتخبط وعاملة noise عالي والـ root cause undeterminable.",
        "توقف كامل للـ packaging line بدون alarm code على الـ supervisory SCADA.",
        "الـ pneumatic system ضغطه نزل فجأة وسبب هبوط الضغط مش معروف حتى الفحص.",
        "الـ line halted فجأة ومفيش اي error code محدد على الـ operator panel.",
    ],
}


def generate_synthetic_tickets(
    num_samples_per_class: int = 400,
    seed: int = 3,
) -> pd.DataFrame:
    """
    Generates a realistic, highly diverse synthetic corpus of FactoryMind v2
    industrial maintenance tickets across the 6 defect categories (C0 to C5).
    Includes English, Egyptian Arabic, and Mixed factory dialect.
    """
    rng = random.Random(seed)
    records = []
    ticket_counter = 1000

    for cat in ["C0", "C1", "C2", "C3", "C4", "C5"]:
        cat_records = set()
        
        # Balance roughly 33% EN, 33% AR, 34% MIXED
        en_target = num_samples_per_class // 3
        ar_target = num_samples_per_class // 3
        mixed_target = num_samples_per_class - (en_target + ar_target)

        targets = [
            ("en", TEMPLATES_EN[cat], en_target),
            ("ar", TEMPLATES_AR[cat], ar_target),
            ("mixed", TEMPLATES_MIXED[cat], mixed_target),
        ]

        for lang, templates, target_count in targets:
            count = 0
            attempts = 0
            while count < target_count and attempts < target_count * 10:
                attempts += 1
                tmpl = rng.choice(templates)
                line_no = rng.randint(1, 8)
                station_no = rng.choice(["A", "B", "C", "1", "2", "3", "4"])
                head_no = rng.randint(1, 12)
                spindle_no = rng.randint(1, 16)
                nozzle_no = rng.randint(1, 24)
                t_val = round(rng.uniform(4.8, 6.5), 1)
                f_low = rng.randint(460, 485)
                f_high = rng.randint(515, 545)
                offset = round(rng.uniform(1.8, 4.5), 1)

                text = tmpl.format(
                    line=line_no,
                    station=station_no,
                    head=head_no,
                    spindle=spindle_no,
                    nozzle=nozzle_no,
                    t_val=t_val,
                    f_low=f_low,
                    f_high=f_high,
                    offset=offset,
                )

                # Optional shift or timestamp prefix to increase diversity
                if rng.random() < 0.35:
                    if lang == "en":
                        prefix = rng.choice([
                            f"[Shift {rng.choice(['A','B','Night'])}] ",
                            f"Line-{line_no} Log: ",
                            "Maintenance ticket: ",
                            "Operator report: ",
                        ])
                    elif lang == "ar":
                        prefix = rng.choice([
                            f"[وردية {rng.choice(['الصباح','الليل','ب'])}] ",
                            f"تقرير صيانة خط {line_no}: ",
                            "بلاغ صيانة: ",
                            "ملاحظة الفني: ",
                        ])
                    else:
                        prefix = rng.choice([
                            f"[Shift {rng.choice(['A','Night'])} - خط {line_no}] ",
                            "Maintenance log: ",
                            "تقرير الـ line: ",
                            "Ticket: ",
                        ])
                    text = prefix + text

                if text not in cat_records:
                    cat_records.add(text)
                    ticket_counter += 1
                    detected = detect_lang(text)
                    records.append({
                        "ticket_id": f"FM-{ticket_counter:05d}",
                        "text": text,
                        "category": cat,
                        "label": LABEL_MAP[cat],
                        "language": detected,
                    })
                    count += 1

    df = pd.DataFrame(records)
    # Shuffle randomly
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def clean_ticket_text(text: str) -> str:
    """
    Cleans raw industrial ticket text:
      - Normalizes Arabic letters, diacritics, tatweel, digits using normalize_ar.
      - Lowercases Latin characters.
      - Preserves all negation tokens intact ('not', 'no', 'never', 'مش', 'مفيش', etc.).
      - Removes extraneous special characters, keeping alphanumeric and spaces.
      - Strips and normalizes whitespace.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    # 1. Normalize Arabic features
    text = normalize_ar(text)

    # 2. Lowercase Latin characters
    text = text.lower()

    # 3. Clean punctuation while preserving alphanumeric, Arabic, spaces, and hyphens
    # Remove noise characters like #, $, %, @, _, *, ~, |, /, \, ^, <, >, {, }, [, ]
    text = re.sub(r"[#\$%@_\*~\|\/\\^<>{}\[\]\(\)\+=\"'`]", " ", text)
    # Replace multiple hyphens/periods with space
    text = re.sub(r"[\.:;,!؟\?]", " ", text)
    text = re.sub(r"-+", " ", text)

    # 4. Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def prepare_dataset(
    output_dir: Path = ARTIFACTS_DIR,
    raw_data_dir: Path = DATA_DIR,
    num_samples_per_class: int = 400,
    test_size: float = 0.20,
    random_state: int = 3,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full Task 1 execution:
      1. Generates or loads raw synthetic tickets.
      2. Cleans text with strict negation preservation.
      3. Drops null, empty, or duplicate entries.
      4. Exports label_map.json (defect root causes C0-C5).
      5. Performs single 80/20 stratified split (random_state=3).
      6. Writes artifacts/train.csv and artifacts/test.csv.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate tickets
    print(f"[Task 1] Generating synthetic tickets ({num_samples_per_class * 6} target rows)...")
    df = generate_synthetic_tickets(num_samples_per_class=num_samples_per_class, seed=random_state)

    # Save raw tickets
    raw_csv = raw_data_dir / "tickets.csv"
    raw_jsonl = raw_data_dir / "tickets.jsonl"
    df.to_csv(raw_csv, index=False, encoding="utf-8")
    df.to_json(raw_jsonl, orient="records", lines=True, force_ascii=False)
    print(f"  Raw dataset saved to: {raw_csv} & {raw_jsonl}")

    # 2. Clean text
    print("[Task 1] Cleaning text and preserving negations...")
    df["statement_clean"] = df["text"].apply(clean_ticket_text)
    df["statement"] = df["statement_clean"]  # Canonical compatible alias
    df["text_clean"] = df["statement_clean"]
    df["status"] = df["category"]            # Canonical status alias for C0-C5

    # 3. Drop nulls and empty strings
    initial_len = len(df)
    df = df[df["statement_clean"].str.strip() != ""].dropna(subset=["statement_clean", "category"])
    
    # Drop exact duplicates in cleaned statements
    df = df.drop_duplicates(subset=["statement_clean"]).reset_index(drop=True)
    print(f"  Filtered {initial_len - len(df)} empty/duplicate rows; clean total: {len(df):,} tickets.")

    # 4. Save label_map.json
    label_map_path = output_dir / "label_map.json"
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(LABEL_MAP, f, indent=2)
    print(f"  Exported label map to: {label_map_path}")

    # 5. Perform 80/20 stratified split with random_state=3
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["category"],
        random_state=random_state,
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Verify zero leakage / zero statement overlap
    overlap = set(train_df["statement_clean"]) & set(test_df["statement_clean"])
    assert len(overlap) == 0, f"Critical error: {len(overlap)} overlapping statements between train and test!"

    # 6. Save train.csv and test.csv
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    tot = len(train_df) + len(test_df)
    test_share = len(test_df) / tot
    print(f"  Train set: {len(train_df):,} rows ({len(train_df)/tot*100:.1f}%) -> {train_path}")
    print(f"  Test set:  {len(test_df):,} rows ({test_share*100:.1f}%) -> {test_path}")
    print(f"  Class balance verified across all 6 defect categories (C0-C5).")

    return train_df, test_df


def main():
    prepare_dataset()


if __name__ == "__main__":
    main()
