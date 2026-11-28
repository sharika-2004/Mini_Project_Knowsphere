import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.config import settings
from app.llm.client import LLMError
from app.observability import tracker
from app.rag.pipeline import Answer, Citation


def _answer():
    return Answer(
        question="q",
        text="22 days [1]",
        answered=True,
        citations=[Citation(1, "policy.docx", "Annual Leave", 0, "excerpt", 0.9)],
        retrieved=[],
        prompt_version="v2",
        model="test-model",
        timings={"retrieval_s": 0.1, "generation_s": 0.2, "total_s": 0.3},
        evidence="strong",
    )


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "log_db", str(tmp_path / "api.db"))
    tracker.init_db()
    monkeypatch.setattr(main, "ask", lambda *args, **kwargs: _answer())
    return TestClient(main.app)


def test_ask_rejects_empty_question(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_rejects_bad_role(client):
    assert client.post("/ask", json={"question": "hi", "role": "HR/../x"}).status_code == 422


def test_ask_rejects_traversal_in_prompt_version(client):
    assert client.post("/ask", json={"question": "hi", "prompt_version": "../secrets"}).status_code == 422


def test_ask_rejects_unknown_prompt_version(client):
    assert client.post("/ask", json={"question": "hi", "prompt_version": "zz9"}).status_code == 400


def test_ask_returns_answer_and_logs(client):
    response = client.post("/ask", json={"question": "How many days?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "22 days [1]"
    assert body["query_id"] == 1
    assert body["citations"][0]["source"] == "policy.docx"
    assert client.get("/stats").json()["total_queries"] == 1


def test_llm_failure_returns_503_and_is_logged(client, monkeypatch):
    def broken(*args, **kwargs):
        raise LLMError("down")

    monkeypatch.setattr(main, "ask", broken)
    assert client.post("/ask", json={"question": "hello"}).status_code == 503
    assert client.get("/stats").json()["errors"] == 1


def test_feedback_roundtrip(client):
    query_id = client.post("/ask", json={"question": "hello"}).json()["query_id"]
    response = client.post("/feedback", json={"query_id": query_id, "rating": 1, "comment": "good"})
    assert response.status_code == 200
    assert client.get("/stats").json()["feedback_up"] == 1


def test_feedback_for_unknown_query(client):
    assert client.post("/feedback", json={"query_id": 99, "rating": 1}).status_code == 404


def test_feedback_rating_must_be_plus_or_minus_one(client):
    assert client.post("/feedback", json={"query_id": 1, "rating": 5}).status_code == 422


def test_ingest_rejects_unsupported_type(client):
    files = [("files", ("evil.exe", b"MZ", "application/octet-stream"))]
    result = client.post("/ingest", files=files).json()["results"][0]
    assert result["status"] == "rejected"


def test_builtin_documents_cannot_be_deleted(client):
    assert client.delete("/documents/employees.csv").status_code == 404


def test_unknown_evaluation_run(client):
    assert client.get("/evaluation/nope").status_code == 404
