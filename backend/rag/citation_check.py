import re
from typing import Any, Dict, Set, Tuple
from backend.rag.answer_schema import AnswerContract

NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
WORD_RE = re.compile(r"[a-zA-Z0-9\u0600-\u06FF_]{3,}")


def _extract_tokens(text: str) -> Set[str]:
    return {w.lower() for w in WORD_RE.findall(text or "")}


def verify_citations(
    answer: AnswerContract,
    evidence_store: Dict[str, Dict[str, Any]],
    expected_tenant_id: str,
    require_multimodal: bool = False,
) -> Tuple[AnswerContract, Dict[str, Any]]:
    valid_ids, invalid_ids, modalities, allowed_nums = [], [], set(), set()
    evidence_tokens: Set[str] = set()

    for ev_id in answer.supporting_evidence_ids:
        ev = evidence_store.get(ev_id)
        if ev is None or ev.get("tenant_id") != expected_tenant_id:
            invalid_ids.append(ev_id)
        else:
            valid_ids.append(ev_id)
            modalities.add(ev.get("type"))
            ev_str = str(ev)
            for n in re.findall(r"\d+(?:\.\d+)?", ev_str):
                allowed_nums.add(n)
            evidence_tokens.update(_extract_tokens(ev_str))

    claimed_nums = [n.rstrip("%") for n in NUM_RE.findall(answer.finding)]
    ungrounded_nums = [n for n in claimed_nums if n not in allowed_nums]

    finding_tokens = _extract_tokens(answer.finding)
    overlap_ratio = (
        len(finding_tokens & evidence_tokens) / max(1, len(finding_tokens))
        if finding_tokens
        else 0.0
    )
    multimodal_ok = (not require_multimodal) or (len(modalities - {None}) >= 2)

    passed = (
        (len(invalid_ids) == 0)
        and (len(valid_ids) > 0)
        and (len(ungrounded_nums) == 0)
        and (overlap_ratio > 0.0 or not finding_tokens)
        and multimodal_ok
    )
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
        return abstained, {
            "passed": False,
            "invalid_ids": invalid_ids,
            "ungrounded_nums": ungrounded_nums,
            "overlap_ratio": round(overlap_ratio, 3),
            "multimodal_ok": multimodal_ok,
        }

    return answer, {
        "passed": True,
        "modalities": list(modalities),
        "valid_count": len(valid_ids),
        "overlap_ratio": round(overlap_ratio, 3),
        "multimodal_ok": multimodal_ok,
    }
