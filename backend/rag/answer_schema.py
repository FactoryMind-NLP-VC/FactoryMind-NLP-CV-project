from typing import List, Literal
from pydantic import BaseModel

class AnswerContract(BaseModel):
    finding: str
    supporting_evidence_ids: List[str]
    contradictory_evidence_ids: List[str]
    assumptions: List[str]
    alternative_explanations: List[str]
    confidence_band: Literal["low", "medium", "high"]
    recommended_manual_checks: List[str]
    not_enough_evidence: bool