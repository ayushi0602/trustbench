"""API integration tests (hashing embedder, heuristic contradiction checks, temp SQLite)."""
import pytest
from fastapi.testclient import TestClient

from tests.conftest import SAMPLE_DOCS


@pytest.fixture
def client(tmp_settings):
    from app.main import create_app

    with TestClient(create_app(tmp_settings)) as c:
        yield c


@pytest.fixture
def loaded(client):
    r = client.post("/api/documents/load-samples")
    assert r.status_code == 200 and len(r.json()["uploaded"]) == 6
    return client


def test_health_and_settings(client):
    assert client.get("/api/health").json()["status"] == "ok"
    s = client.get("/api/settings").json()
    assert s["pipeline"]["generation_mode"] == "extractive"
    assert s["system"]["ollama"]["available"] in (True, False)
    r = client.put("/api/settings", json={"top_k": 6, "chunk_size": 400})
    assert r.json()["pipeline"]["top_k"] == 6 and r.json()["reindex_required"] is True
    assert client.put("/api/settings", json={"chunk_size": 100, "chunk_overlap": 200}).status_code == 422
    assert client.put("/api/settings", json={"top_k": 0}).status_code == 422
    assert client.put("/api/settings", json={"generation_mode": "gpt4"}).status_code == 422


def test_document_lifecycle(client):
    r = client.post("/api/documents", files=[("files", ("notes.txt", b"The office opens at 9 am every weekday.", "text/plain"))])
    assert r.status_code == 200
    doc = r.json()["uploaded"][0]
    assert doc["status"] == "indexed" and doc["num_chunks"] == 1
    detail = client.get(f"/api/documents/{doc['id']}").json()
    assert detail["chunks"][0]["text"].startswith("The office")
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.get(f"/api/documents/{doc['id']}").status_code == 404
    assert client.delete("/api/documents/999").status_code == 404


def test_upload_validation(client):
    r = client.post("/api/documents", files=[("files", ("img.png", b"\x89PNG....", "image/png"))])
    assert r.status_code == 422 and "Unsupported" in r.json()["detail"]
    r = client.post("/api/documents", files=[("files", ("a.txt", b"Valid content for this document here.", "text/plain")),
                                             ("files", ("b.png", b"x", "image/png"))])
    assert len(r.json()["uploaded"]) == 1 and len(r.json()["errors"]) == 1


def test_ask_requires_documents(client):
    assert client.post("/api/rag/ask", json={"question": "anything here?"}).status_code == 409
    assert client.post("/api/rag/ask", json={"question": "  "}).status_code == 422


def test_ask_and_evaluation_flow(loaded):
    r = loaded.post("/api/rag/ask", json={"question": "How long is the Aurora X1 warranty?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer_mode"] == "extractive" and "No LLM was used" in body["answer_mode_description"]
    assert "24 months" in body["answer"]
    ev = body["evaluation"]
    assert set(ev["scores"]) == {"retrieval_relevance", "evidence_coverage", "citation_coverage",
                                 "factual_consistency", "context_sufficiency", "answer_relevance"}
    assert ev["classification"]["label"] in ("Reliable", "Needs Review", "Unreliable")
    detail = loaded.get(f"/api/evaluations/{body['evaluation_id']}").json()
    assert detail["attribution"] is not None and detail["retrieved"]
    lst = loaded.get("/api/evaluations").json()
    assert lst["total"] == 1


def test_external_answer_evaluation_and_failures(loaded):
    r = loaded.post("/api/evaluations", json={
        "question": "How long is the Aurora X1 warranty?",
        "answer": "The Aurora X1 has a 10 year warranty that covers water damage and is free of charge."})
    ev = r.json()["evaluation"]
    assert r.json()["answer_mode"] == "external"
    assert ev["hallucination"]["unsupported_claim_count"] >= 1
    assert ev["attribution"]["primary"] is not None
    f = loaded.get("/api/failures").json()
    assert f["items"] and sum(f["category_counts"].values()) >= 1


def test_dashboard_with_filters(loaded):
    loaded.post("/api/rag/ask", json={"question": "How many days of paid annual leave do employees get?"})
    d = loaded.get("/api/dashboard").json()
    assert d["total_documents"] == 6 and d["total_evaluations"] == 1
    assert sum(d["label_distribution"].values()) == 1
    assert d["daily_trend"] and d["recent_evaluations"]
    doc_id = d["documents"][0]["id"]
    assert loaded.get(f"/api/dashboard?document_id={doc_id}").status_code == 200
    assert loaded.get("/api/dashboard?label=Reliable").status_code == 200
    assert loaded.get("/api/dashboard?date_from=2099-01-01").json()["total_evaluations"] == 0
    assert loaded.get("/api/dashboard?label=Bogus").status_code == 422


def test_regression_flow(loaded):
    assert loaded.post("/api/regression/run").status_code == 400  # no cases yet
    assert loaded.post("/api/regression/cases/load-samples").json()["added"] == 13
    case = loaded.post("/api/regression/cases", json={
        "name": "warranty", "question": "How long is the Aurora X1 warranty?",
        "expected_answer": "The Aurora X1 includes a limited warranty of 24 months from the date of purchase.",
        "expected_sources": ["aurora_x1_product_manual.txt"]}).json()
    run1 = loaded.post("/api/regression/run", json={"case_ids": [case["id"]]}).json()
    res = run1["results"][0]
    assert res["previous_score"] is None and res["status"] in ("passed", "needs_review", "failed")
    # Degrade the pipeline: retrieve a single chunk with a very high threshold -> abstention
    loaded.put("/api/settings", json={"min_retrieval_score": 0.99})
    run2 = loaded.post("/api/regression/run", json={"case_ids": [case["id"]]}).json()
    r2 = run2["results"][0]
    assert r2["status"] == "failed" and r2["previous_score"] == res["overall_score"]
    if res["status"] != "failed":
        assert r2["is_regression"] and run2["regressions"] == 1
    assert len(loaded.get("/api/regression/runs").json()) == 2
    ev_id = loaded.post("/api/rag/ask", json={"question": "warranty?", "save": True}).json()["evaluation_id"]
    assert loaded.post(f"/api/regression/cases/from-evaluation/{ev_id}").status_code == 201
    assert loaded.delete(f"/api/regression/cases/{case['id']}").status_code == 204


def test_security_endpoints(client):
    cases = client.get("/api/security/cases").json()
    assert len(cases) == 11
    run = client.post("/api/security/run").json()
    assert run["total"] == 11 and 0 <= run["passed"] <= 10 and "disclaimer" in run
    assert client.get("/api/documents").json() == []    # isolated: user KB untouched
    assert client.get("/api/security/latest").json()["latest"]["id"] == run["id"]


def test_classifier_endpoints(client):
    info = client.get("/api/classifier").json()
    assert "info" in info
    r = client.post("/api/classifier/predict", json={
        "retrieval_relevance": 0.9, "evidence_coverage": 1, "citation_coverage": 1, "factual_consistency": 1,
        "context_sufficiency": 0.9}).json()
    assert r["label"] == "Reliable"
    assert client.post("/api/classifier/predict", json={"retrieval_relevance": 2}).status_code == 422


def test_reindex(loaded):
    before = loaded.get("/api/health").json()["indexed_chunks"]
    loaded.put("/api/settings", json={"chunk_size": 300, "chunk_overlap": 50})
    r = loaded.post("/api/documents/reindex").json()
    assert r["documents_indexed"] == 6 and r["total_chunks"] > before
