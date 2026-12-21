"""HTTP tests with FastAPI's TestClient: health, streaming chat and the approval flow."""

from fastapi.testclient import TestClient

import llm_config
from app.main import create_app
from llm_config.testing import ai, tool_call
from tests.fakes import StreamingFakeModel, parse_sse


def client_for(settings, embeddings, responses):
    return TestClient(create_app(model=StreamingFakeModel(responses), embeddings=embeddings, settings=settings))


def test_health_needs_no_api_key(settings):
    client = TestClient(create_app(settings=settings))  # no model, no key
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["agent_loaded"] is False


def test_ui_is_served(settings):
    res = TestClient(create_app(settings=settings)).get("/")
    assert res.status_code == 200 and "Research Assistant" in res.text


def test_chat_streams_server_sent_events(settings, embeddings):
    client = client_for(settings, embeddings, [
        tool_call("search_knowledge_base", query="chunking"),
        ai("Split on headings first [rag-fundamentals.md#2]."),
    ])
    res = client.post("/chat", json={"thread_id": "t1", "message": "How should I chunk documents?"})
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(res.text)
    assert [e["type"] for e in events][0] == "tool_call"
    assert "".join(e["content"] for e in events if e["type"] == "token") == "Split on headings first [rag-fundamentals.md#2]."
    assert events[-1]["type"] == "done"
    assert client.get("/health").json()["index_built"] is True  # built lazily on first chat


def test_approval_flow_over_http(settings, embeddings):
    client = client_for(settings, embeddings, [
        tool_call("save_note", title="todo", body="read about MCP"),
        ai("Saved."),
    ])
    events = parse_sse(client.post("/chat", json={"thread_id": "t9", "message": "save a todo"}).text)
    assert [e["type"] for e in events][-2:] == ["approval_required", "done"]
    assert events[-1]["pending_approval"] is True

    events = parse_sse(client.post("/approve", json={"thread_id": "t9", "decision": "approve"}).text)
    assert any(e["type"] == "tool_result" and "Saved note 'todo'" in e["content"] for e in events)
    assert events[-1]["type"] == "done"

    # nothing left to approve now
    assert client.post("/approve", json={"thread_id": "t9", "decision": "approve"}).status_code == 409


def test_request_validation(settings, embeddings):
    client = client_for(settings, embeddings, [])
    assert client.post("/chat", json={"thread_id": "t1", "message": ""}).status_code == 422
    assert client.post("/approve", json={"thread_id": "t1", "decision": "maybe"}).status_code == 422


def test_missing_model_configuration_returns_503(settings, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("no API key")

    monkeypatch.setattr(llm_config, "get_chat_model", broken)
    res = TestClient(create_app(settings=settings)).post("/chat", json={"thread_id": "t", "message": "hi"})
    assert res.status_code == 503 and "no API key" in res.json()["detail"]
