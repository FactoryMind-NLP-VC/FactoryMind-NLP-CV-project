from backend.nlp.corpus import generate_bilingual_corpus
from backend.nlp.cluster.topic_discovery import run_tfidf_kmeans_baseline
from backend.nlp.summarize.handover_summary import extractive_handover_summary

def test_topic_clustering_and_extractive_summary():
    _, tickets = generate_bilingual_corpus(n_tickets=180, seed=42)
    res = run_tfidf_kmeans_baseline([t["normalized_text"] for t in tickets], [t["cause_family"] for t in tickets])
    assert res["nmi"] > 0.30
    assert res["ari"] > 0.15
    assert len(res["top_terms"]) == 6

    summary = extractive_handover_summary(tickets[:10], top_k=3)
    assert len(summary["bullets"]) == 3
    assert all("ticket_id" in b for b in summary["bullets"])