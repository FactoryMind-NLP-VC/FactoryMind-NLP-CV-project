import re
from typing import Any, Dict, Tuple
from backend.rag.answer_schema import AnswerContract

NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")

def verify_citations(
    answer: AnswerContract,
    evidence_store: Dict[str, Dict[str, Any]],
    expected_tenant_id: str,
) -> Tuple[AnswerContract, Dict[str, Any]]:
    valid_ids, invalid_ids, modalities, allowed_nums = [], [], set(), set()

    for ev_id in answer.supporting_evidence_ids:
        ev = evidence_store.get(ev_id)
        if ev is None or ev.get("tenant_id") != expected_tenant_id:
            invalid_ids.append(ev_id)
        else:
            valid_ids.append(ev_id)
            modalities.add(ev.get("type"))
            for n in re.findall(r"\d+(?:\.\d+)?", str(ev)):
                allowed_nums.add(n)

    claimed_nums = [n.rstrip("%") for n in NUM_RE.findall(answer.finding)]
    ungrounded_nums = [n for n in claimed_nums if n not in allowed_nums]

    passed = (len(invalid_ids) == 0) and (len(valid_ids) > 0) and (len(ungrounded_nums) == 0)
    if not passed:
        abstained = AnswerContract(
            finding="cannot determine",
            supporting_evidence_ids=valid_ids,
            contradictory_evidence_ids=answer.contradictory_evidence_ids,
            assumptions=answer.assumptions,
            alternative_explanations=answer.alternative_explanations,
            confidence_band="low",
            recommended_manual_checks=answer.recommended_manual_checks or [
                "Verify matching asset_id and timestamp window before concluding."
            ],
            not_enough_evidence=True,
        )
        return abstained, {"passed": False, "invalid_ids": invalid_ids, "ungrounded_nums": ungrounded_nums}

    return answer, {"passed": True, "modalities": list(modalities), "valid_count": len(valid_ids)}