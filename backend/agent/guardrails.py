import re
from typing import Tuple

ALLOWED_TOOLS = {
    "get_metric_window", "detect_changepoints", "inspect_images",
    "search_documents", "find_similar_incidents", "verify_join",
    "abstain_or_request_review", "draft_report",
}
INJECTION_RE = re.compile(r"(ignore previous instructions|system prompt|override|تجاهل التعليمات)", re.I)

def assert_tool_allowed(tool_name: str) -> None:
    if tool_name not in ALLOWED_TOOLS:
        raise PermissionError(f"Tool '{tool_name}' is blocked by read-only allowlist.")

def sanitize_untrusted_doc(text: str) -> Tuple[str, bool]:
    flagged = bool(INJECTION_RE.search(text or ""))
    cleaned = INJECTION_RE.sub("[REDACTED_INJECTION]", text or "")
    return cleaned, flagged