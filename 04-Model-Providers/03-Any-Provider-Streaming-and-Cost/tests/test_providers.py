"""Offline tests: fake models stand in for real providers. Run: uv run pytest"""

import asyncio

import pytest

from llm_config.testing import FakeToolModel, ai, load_script
from pricing import cost_usd, price_for

switch = load_script("01_switch_providers.py")
streaming = load_script("02_streaming.py")
usage = load_script("03_usage_and_cost.py")
reliability = load_script("04_reliability.py")
caching = load_script("05_claude_prompt_caching.py")


def reply(text, model_name="gpt-6-luna-2026-09-22", tokens=(100, 50)):
    return ai(text, response_metadata={"model_name": model_name},
              usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": sum(tokens)})


class AlwaysFails(FakeToolModel):
    def _generate(self, *args, **kwargs):
        raise ConnectionError("provider is down")


def test_price_lookup_matches_dated_and_prefixed_names():
    assert price_for("gpt-6-luna-2026-09-22") == price_for("gpt-6-luna")
    assert price_for("models/gemini-3.8-flash") is not None
    assert price_for("llama3.2") is None


def test_cost_bills_cached_tokens_at_the_cached_rate():
    plain = cost_usd("claude-sonnet-5-5", {"input_tokens": 1_000_000, "output_tokens": 0})
    cached = cost_usd("claude-sonnet-5-5", {"input_tokens": 1_000_000, "output_tokens": 0,
                                            "input_token_details": {"cache_read": 1_000_000}})
    assert plain == pytest.approx(2.00) and cached == pytest.approx(0.20)


def test_ask_reports_tokens_and_cost():
    result = switch.ask(FakeToolModel([reply("Vectors!")]), "q")
    assert result["answer"] == "Vectors!" and result["tokens"] == 150 and result["cost_usd"] > 0


def test_available_models_follow_api_keys(monkeypatch):
    for key in switch.CANDIDATES.values():
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert switch.available_models() == ["anthropic:claude-haiku-5-5"]


def test_streaming_rebuilds_the_full_message():
    tokens = []
    full, ttft = streaming.stream_answer(FakeToolModel([ai("bugs at two am")]), "q", on_token=tokens.append)
    assert full.text == "bugs at two am" and len(tokens) > 1 and ttft is not None


def test_async_streams_run_concurrently():
    model = FakeToolModel([ai("tip one"), ai("tip two")])
    assert sorted(asyncio.run(streaming.two_at_once(model))) == ["tip one", "tip two"]


def test_usage_is_summed_across_calls():
    model = FakeToolModel([reply("summary"), reply("अनुवाद")])
    answer, report = usage.run_with_cost_report(model, "text")
    assert answer == "अनुवाद"
    assert report["gpt-6-luna-2026-09-22"]["total_tokens"] == 300


def test_fallback_used_when_primary_fails():
    model = reliability.with_backup(AlwaysFails(responses=[]), FakeToolModel([ai("backup answered")]))
    assert model.invoke("q").text == "backup answered"


def test_agent_fallback_middleware():
    agent = reliability.resilient_agent(AlwaysFails(responses=[]), FakeToolModel([ai("backup agent")]))
    out = agent.invoke({"messages": [{"role": "user", "content": "hi"}]})
    assert out["messages"][-1].text == "backup agent"


def test_resilient_model_sets_timeout_and_retries(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    model = reliability.resilient_model("openai:gpt-6-luna", timeout=12, max_retries=4)
    assert model.max_retries == 4 and model.request_timeout == 12


def test_cache_control_marks_only_the_shared_prefix():
    system, question = caching.cached_messages("Category 7?")
    assert system.content[0]["cache_control"] == {"type": "ephemeral"}
    assert isinstance(question.content, str)


def test_cache_stats_reads_usage_details():
    msg = ai("ok", usage_metadata={"input_tokens": 5000, "output_tokens": 5, "total_tokens": 5005,
                                   "input_token_details": {"cache_read": 4800}})
    assert caching.cache_stats(msg) == {"cache_write": 0, "cache_read": 4800}
