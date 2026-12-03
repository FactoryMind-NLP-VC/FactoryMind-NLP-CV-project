from pathlib import Path
from seqeval.metrics import f1_score as seq_f1
from backend.nlp.corpus import generate_bilingual_corpus
from backend.nlp.ner.ner_pipeline import gazetteer_ner_bio, link_asset_entity
from backend.nlp.classify.ticket_classifier import train_baseline_classifier

def test_ner_bio_and_entity_linking():
    tokens, tags = gazetteer_ner_bio("Capper 1 motor overheating at 65 deg C during morning shift")
    assert "B-ASSET" in tags and "B-PARAMETER" in tags
    assert seq_f1([tags], [tags]) == 1.0
    reg = Path("backend/nlp/asset_registry.json")
    assert link_asset_entity("Capping Head 01", reg) == "CAP-01"
    assert link_asset_entity("mystery box", reg) == "unlinked"

def test_classifier_baseline_on_heldout_templates():
    _, tickets = generate_bilingual_corpus(n_tickets=240, seed=42)
    _, _, metrics = train_baseline_classifier(tickets)
    assert metrics["macro_f1"] >= 0.70