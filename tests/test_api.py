"""API contract tests with a temporary SQLite database and synchronous execution."""
import importlib
import time

import pytest

from research.ingestion.loaders import PROCESSED

pytestmark = pytest.mark.skipif(not (PROCESSED / "hans.jsonl").exists(), reason="run `research.cli prepare` first")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 't.db').as_posix()}")
    import research.pipeline as p

    monkeypatch.setattr(p, "RUNS", tmp_path / "runs")
    import backend.app.database as dbm
    import backend.app.main as main
    import backend.app.workers as w

    importlib.reload(dbm)
    importlib.reload(w)
    importlib.reload(main)
    monkeypatch.setattr(w, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(main, "RUNS", tmp_path / "runs")
    from fastapi.testclient import TestClient

    with TestClient(main.app) as c:
        yield c


def _wait(client, eid, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        st = client.get(f"/api/experiments/{eid}").json()["status"]
        if st in {"completed", "failed", "cancelled"}:
            return st
        time.sleep(0.5)
    raise TimeoutError


def test_end_to_end(client):
    assert any(d["name"] == "hans" for d in client.get("/api/datasets").json())
    names = [m["name"] for m in client.get("/api/models").json()]
    assert "synthetic-lexical_overlap" in names and "validator-distilroberta" not in names
    r = client.post("/api/experiments", json={"name": "api", "dataset": "hans", "models": ["synthetic-lexical_overlap"],
                                              "policy": "ucb", "n_samples": 30, "budget": 20, "validation": "rules_only"})
    assert r.status_code == 201
    eid = r.json()["id"]
    assert _wait(client, eid) == "completed"
    m = client.get(f"/api/experiments/{eid}/metrics").json()
    assert m["models"]["synthetic-lexical_overlap"]["target_queries"] == 20
    ex = client.get(f"/api/experiments/{eid}/examples", params={"only_failures": True}).json()
    assert ex["total"] >= 1 and ex["items"][0]["failure"] is True
    f = client.get(f"/api/experiments/{eid}/failures").json()
    assert f["total"] >= 1 and f["items"][0]["verification"] == "behavioral_evidence_only"
    assert client.get(f"/api/experiments/{eid}/export/examples.csv").status_code == 200
    assert client.get(f"/api/experiments/{eid}/export/manifest.json").status_code == 200
    assert client.get(f"/api/experiments/{eid}/export/../../secret").status_code == 404
    cid = ex["items"][0]["candidate_id"]
    assert client.post("/api/annotations", json={"candidate_id": cid, "experiment_id": eid, "annotator": "t",
                                                 "valid": True}).status_code == 201
    q = client.get("/api/annotations", params={"experiment_id": eid}).json()["quality"]
    assert q["accepted"]["n"] == 1
    assert client.post(f"/api/experiments/{eid}/cancel").status_code == 409


def test_validation_errors(client):
    r = client.post("/api/experiments", json={"models": ["nope"]})
    assert r.status_code == 422
    r = client.post("/api/experiments", json={"models": ["validator-distilroberta"]})
    assert r.status_code == 422
    assert client.get("/api/experiments/missing").status_code == 404
