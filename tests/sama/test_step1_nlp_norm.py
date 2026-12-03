from backend.nlp.normalize_ar import normalize_text, detect_language
from backend.nlp.corpus import generate_bilingual_corpus

def test_normalization_rules():
    raw = "مَكِينَة الغَطَا ١ فيها حرارة ٦٥ °C و ضغط 4.5 بار — makina wa2ef"
    norm = normalize_text(raw)
    assert "مكينه" in norm
    assert "65 deg C" in norm
    assert "4.5 bar" in norm
    assert "machine stopped" in norm

def test_language_id_slices():
    assert detect_language("Capper 1 motor overheating at 60 deg C") == "en"
    assert detect_language("انحشار في ماكينة الملصقات والضغط منخفض") == "ar"
    assert detect_language("Capper 1 فيها مشكلة في الغطا") == "mixed"

def test_template_split_no_leakage():
    sops, tickets = generate_bilingual_corpus(n_tickets=240, seed=42)
    assert len(sops) == 5
    assert 150 <= len(tickets) <= 300
    assert all(t["simulated"] == "true" for t in tickets)
    tr = {t["template_id"] for t in tickets if t["split"] == "train"}
    te = {t["template_id"] for t in tickets if t["split"] == "test"}
    assert tr.isdisjoint(te)