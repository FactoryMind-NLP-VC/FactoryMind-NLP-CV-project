from backend.contracts import EvidenceItem, Investigation
from backend.mocks.member1_2_mocks import mock_get_metric_window, mock_inspect_images

def test_contracts_and_mocks():
    met = mock_get_metric_window("tenant_demo", "CAP-01", "2026-10-01T14:00:00Z", "2026-10-01T16:00:00Z")
    assert met["reject_rate"] == 2.9
    assert met["link_quality"] == "exact_timestamp"

    missing = mock_get_metric_window("tenant_demo", "UNKNOWN-99", "2026-10-01T14:00:00Z", "2026-10-01T16:00:00Z")
    assert missing["link_quality"] == "mismatched"

    imgs = mock_inspect_images("tenant_demo", "CAP-01", "BATCH-205", force_weak_join=True)
    assert imgs[0]["link_quality"] == "same_batch_only"

    ev = EvidenceItem(
        evidence_id=met["evidence_id"], type="metric_window", tenant_id="tenant_demo",
        source_id="sql_mock", hash="abc123", event_range=met["event_range"],
        asset_id="CAP-01", content_pointer="sql://metrics/CAP-01",
        model_version="ts_v1", link_quality="exact_timestamp",
    )
    inv = Investigation(id="INV-001", tenant_id="tenant_demo", question="Why did rejects rise?")
    assert ev.tenant_id == inv.tenant_id