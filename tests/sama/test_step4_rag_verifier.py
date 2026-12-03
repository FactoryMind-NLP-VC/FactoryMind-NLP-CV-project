from backend.nlp.corpus import SOPS
from backend.rag.index import HybridDocumentIndex
from backend.rag.hybrid import hybrid_search
from backend.rag.answer_schema import AnswerContract
from backend.rag.citation_check import verify_citations

def test_hybrid_bm25_and_citation_verifier():
    idx = HybridDocumentIndex(use_dense=False)
    idx.build(SOPS)
    hits = hybrid_search(idx, "انحشار ماكينة الملصقات", tenant_id="tenant_demo", top_k=2)
    assert len(hits) >= 1
    assert "SOP-LBL-03" in hits[0]["chunk_id"]

    store = {"EV-MET-CAP-01": {"type": "metric_window", "tenant_id": "tenant_demo", "reject_rate": 2.9}}
    bad = AnswerContract(
        finding="Reject rate jumped to 99.9%.", supporting_evidence_ids=["EV-FAKE-999"],
        contradictory_evidence_ids=[], assumptions=[], alternative_explanations=[],
        confidence_band="high", recommended_manual_checks=[], not_enough_evidence=False,
    )
    checked, diag = verify_citations(bad, store, expected_tenant_id="tenant_demo")
    assert checked.finding == "cannot determine" and checked.not_enough_evidence is True and not diag["passed"]