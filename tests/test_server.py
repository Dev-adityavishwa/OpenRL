"""Server contract tests."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.app import app


def test_health_and_schema_endpoints() -> None:
    client = TestClient(app)

    root = client.get("/")
    health = client.get("/health")
    schema = client.get("/schema")
    metadata = client.get("/metadata")

    assert root.status_code == 200
    assert root.json()["docs"] == "/docs"
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert schema.status_code == 200
    assert set(schema.json()) == {"action", "observation", "state"}
    assert metadata.status_code == 200
    assert metadata.json()["name"] == "Customer Support Triage"


def test_http_reset_step_and_state_flow() -> None:
    client = TestClient(app)

    reset = client.post("/reset", json={"seed": 7, "task_id": "easy_damaged_refund"})
    assert reset.status_code == 200
    assert reset.json()["observation"]["task_id"] == "easy_damaged_refund"

    step = client.post(
        "/step",
        json={
            "action": {
                "action_type": "classify_ticket",
                "category": "damaged_item",
            }
        },
    )
    assert step.status_code == 200
    assert step.json()["reward"] == 0.2
    assert step.json()["observation"]["progress_summary"]["classified"] is True

    state = client.get("/state")
    assert state.status_code == 200
    assert state.json()["step_count"] == 1
    assert state.json()["progress_flags"]["classified_correctly"] is True
