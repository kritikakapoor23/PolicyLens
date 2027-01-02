import pytest
from fastapi.testclient import TestClient

from policylens.api import create_app
from policylens.llm import LLMError

CHUNKS = [{"page": 13, "text": "36 months"}]


def good_model(prompt):
    return '{"found": true, "answer": "36 months", "pages": [13]}'


def busy_model(prompt):
    raise LLMError("503")


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.delenv("POLICYLENS_API_KEY", raising=False)


def client(generate=good_model):
    app = create_app(
        load_index=lambda: (CHUNKS, [[1.0, 0.0]]),
        embed=lambda texts, task_type: [[1.0, 0.0]],
        generate=generate,
    )
    return TestClient(app)


def test_ask_returns_a_cited_answer():
    with client() as c:
        reply = c.post("/ask", json={"question": "How long?"})
    assert reply.json() == {"found": True, "answer": "36 months", "pages": [13]}


def test_empty_question_is_rejected():
    with client() as c:
        assert c.post("/ask", json={"question": ""}).status_code == 422


def test_model_failure_is_reported_without_details():
    with client(busy_model) as c:
        reply = c.post("/ask", json={"question": "How long?"})
    assert reply.status_code == 503
    assert "503" not in reply.json()["detail"]


def test_api_key_is_required_when_configured(monkeypatch):
    monkeypatch.setenv("POLICYLENS_API_KEY", "s3cret")
    body = {"question": "How long?"}
    with client() as c:
        assert c.post("/ask", json=body).status_code == 401
        assert c.post("/ask", json=body, headers={"x-api-key": "s3cret"}).status_code == 200