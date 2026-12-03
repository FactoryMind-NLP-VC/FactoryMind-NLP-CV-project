from fastapi.testclient import TestClient
from backend.api.sama_routes import app
def test_api_investigation_review_and_pdf_export():
    client = TestClient(app)
    r1 = client.post("/v1/investigations", json={"question": "Why did Capper 1 rejects rise?"})
    assert r1.status_code == 200
    inv_id = r1.json()["id"]

    r2 = client.post(f"/v1/investigations/{inv_id}/review", json={"decision": "approved", "reviewer": "Eng. Sama"})
    assert r2.status_code == 200 and r2.json()["human_review"] == "approved"

    r3 = client.get(f"/v1/investigations/{inv_id}/export")
    assert r3.status_code == 200 and r3.content.startswith(b"%PDF")