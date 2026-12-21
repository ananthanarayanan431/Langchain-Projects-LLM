"""Offline tests: no Ollama server needed. Run: uv run pytest"""

import httpx
import pytest
from openai import OpenAI

import ollama_utils
from llm_config.testing import FakeToolModel, ai, fake_embeddings, load_script

chat = load_script("01_chat_with_local_model.py")
rag = load_script("02_local_rag.py")
compat = load_script("03_openai_compatible_api.py")


class RecordingModel(FakeToolModel):
    """Fake model that remembers the prompts it was given."""

    prompts: list = []

    def invoke(self, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        return super().invoke(prompt, *args, **kwargs)


def fake_tags(models):
    def get(url, timeout):
        return httpx.Response(200, json={"models": [{"name": m} for m in models]}, request=httpx.Request("GET", url))
    return get


def test_not_running_gives_install_advice():
    todo = ollama_utils.problems(["llama3.2"], base_url="http://127.0.0.1:9")  # nothing listens on port 9
    assert "not running" in todo[0] and "ollama.com/download" in todo[1]


def test_missing_model_gives_pull_command(monkeypatch):
    monkeypatch.setattr(ollama_utils.httpx, "get", fake_tags(["llama3.2:latest"]))
    assert ollama_utils.problems(["llama3.2", "nomic-embed-text"]) == [
        "Model 'nomic-embed-text' is not pulled yet. Run:  ollama pull nomic-embed-text"
    ]


def test_require_exits_with_a_friendly_message(monkeypatch, capsys):
    monkeypatch.setattr(ollama_utils.httpx, "get", fake_tags([]))
    with pytest.raises(SystemExit):
        ollama_utils.require("llama3.2")
    assert "ollama pull llama3.2" in capsys.readouterr().out


def test_local_model_is_configured_without_connecting():
    model = chat.local_model("llama3.2")
    assert model.model == "llama3.2" and model.num_ctx == 8192


def test_stream_reply_collects_tokens():
    seen = []
    assert chat.stream_reply(FakeToolModel([ai("private and free")]), "q", on_token=seen.append) == "private and free"
    assert len(seen) > 1


def test_chunks_are_split_by_heading_with_source():
    chunks = rag.load_chunks()
    assert {c.metadata["source"] for c in chunks} == {"orbit_faq.md", "orbit_handbook.md", "orbit_menu.md"}
    assert any(c.metadata.get("section") == "Allergens" for c in chunks)


def test_rag_puts_retrieved_context_in_the_prompt():
    store = rag.build_index(fake_embeddings(), rag.load_chunks())
    model = RecordingModel([ai("18 days [orbit_handbook.md]")])
    text, hits = rag.answer(model, store, "How many days of leave?", k=3)
    assert text.startswith("18 days") and len(hits) == 3
    assert "Context:" in model.prompts[-1] and "How many days of leave?" in model.prompts[-1]


def test_openai_sdk_talks_to_the_compatible_endpoint():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "llama3.2",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Mars"}}],
        })

    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama",
                    http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert compat.ask_with_sdk(client, "Name one planet") == "Mars"


def test_langchain_openai_class_points_at_local_server():
    model = compat.langchain_via_openai_api("llama3.2", "http://localhost:11434/v1")
    assert model.openai_api_base == "http://localhost:11434/v1" and model.model_name == "llama3.2"
