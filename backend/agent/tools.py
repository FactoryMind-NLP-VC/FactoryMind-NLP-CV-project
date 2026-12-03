from typing import Any, Dict, List

def verify_join(evidence_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    qualities = [e.get("link_quality", "mismatched") for e in evidence_items]
    if "mismatched" in qualities or not evidence_items:
        return {"join_ok": False, "overall_quality": "mismatched"}
    if "same_batch_only" in qualities:
        return {"join_ok": True, "overall_quality": "same_batch_only"}
    return {"join_ok": True, "overall_quality": "exact_timestamp"}