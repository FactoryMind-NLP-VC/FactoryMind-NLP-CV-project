import uuid
from typing import Any, Dict, List
from backend.agent.guardrails import assert_tool_allowed, sanitize_untrusted_doc
from backend.agent.tools import verify_join
from backend.contracts import Investigation
from backend.mocks.member1_2_mocks import mock_detect_changepoints, mock_get_metric_window, mock_inspect_images
from backend.nlp.corpus import SOPS
from backend.rag.answer_schema import AnswerContract
from backend.rag.citation_check import verify_citations
from backend.rag.hybrid import hybrid_search
from backend.rag.index import HybridDocumentIndex


def run_investigation_agent(
    question: str, tenant_id: str, asset_id: str, batch_id: str,
    start_ts: str, end_ts: str, max_calls: int = 8,
) -> Investigation:
    audit_log: List[Dict[str, Any]] = []
    evidence_store: Dict[str, Dict[str, Any]] = {}

    def call_tool(name: str, fn, **kwargs):
        if len(audit_log) >= max_calls:
            raise RuntimeError("Step budget exceeded")
        assert_tool_allowed(name)
        res = fn(**kwargs)
        safe_args = {
            k: (v if isinstance(v, (str, int, float, bool, list, dict, type(None))) else type(v).__name__)
            for k, v in kwargs.items()
        }
        audit_log.append({"step": len(audit_log) + 1, "tool": name, "args": safe_args, "result_summary": str(res)[:160]})
        return res

    met = call_tool("get_metric_window", mock_get_metric_window, tenant_id=tenant_id, asset_id=asset_id, start_ts=start_ts, end_ts=end_ts)
    evidence_store[met["evidence_id"]] = met
    cp = call_tool("detect_changepoints", mock_detect_changepoints, tenant_id=tenant_id, asset_id=asset_id, start_ts=start_ts, end_ts=end_ts)
    evidence_store[cp["evidence_id"]] = cp
    imgs = call_tool("inspect_images", mock_inspect_images, tenant_id=tenant_id, asset_id=asset_id, batch_id=batch_id)
    for im in imgs:
        evidence_store[im["evidence_id"]] = im

    idx = HybridDocumentIndex(use_dense=False)
    idx.build(SOPS)
    docs = call_tool("search_documents", hybrid_search, index=idx, query=question, tenant_id=tenant_id, asset_id=asset_id, top_k=2)
    for d in docs:
        cleaned, flagged = sanitize_untrusted_doc(d["raw_text"])
        d["raw_text"] = cleaned
        d["type"] = "document_span"
        d["injection_flagged"] = flagged
        evidence_store[d["chunk_id"]] = d

    join_res = call_tool("verify_join", verify_join, evidence_items=[met] + imgs)
    if not join_res["join_ok"]:
        return Investigation(
            id=f"INV-{uuid.uuid4().hex[:6].upper()}",
            tenant_id=tenant_id, question=question,
            resolved_filters={"asset_id": asset_id, "batch_id": batch_id},
            claim_records=[{"finding": "cannot determine", "reason": "mismatched_join"}],
            status="abstained", human_review="pending", audit_log=audit_log,
        )

    draft = AnswerContract(
        finding=f"Reject rate on {asset_id} reached {met['reject_rate']}% (baseline {met['baseline_rate']}%).",
        supporting_evidence_ids=[met["evidence_id"], imgs[0]["evidence_id"]] + [d["chunk_id"] for d in docs],
        contradictory_evidence_ids=[],
        assumptions=[f"Join quality: {join_res['overall_quality']}"],
        alternative_explanations=["Sensor or lighting variation could contribute to false rejects."],
        confidence_band="medium" if join_res["overall_quality"] == "same_batch_only" else "high",
        recommended_manual_checks=["Inspect physical alignment before restarting line."],
        not_enough_evidence=False,
    )
    checked, _ = verify_citations(draft, evidence_store, expected_tenant_id=tenant_id)
    return Investigation(
        id=f"INV-{uuid.uuid4().hex[:6].upper()}",
        tenant_id=tenant_id, question=question,
        resolved_filters={"asset_id": asset_id, "batch_id": batch_id},
        claim_records=[checked.model_dump()],
        status="abstained" if checked.not_enough_evidence else "completed",
        human_review="pending", audit_log=audit_log,
    )