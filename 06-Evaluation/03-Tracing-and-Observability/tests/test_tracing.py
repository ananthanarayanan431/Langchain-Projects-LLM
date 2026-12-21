"""Offline tests for the local tracer and report. Run: uv run pytest"""

import json

from llm_config.testing import FakeToolModel, ai, load_script, tool_call
from local_tracer import JsonlTracer, estimate_cost
from report import load, summarise

step1 = load_script("01_local_jsonl_tracer.py")
step2 = load_script("02_langsmith_tracing.py")
USAGE = {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}


def test_estimate_cost_uses_price_table_and_skips_unknown_models():
    assert estimate_cost("gpt-6-luna", 1_000_000, 0) == 0.10
    assert estimate_cost("gpt-6-luna-2026-09-22", 0, 1_000_000) == 0.50  # dated versions match by prefix
    assert estimate_cost("llama3.2", 100, 100) is None
    assert estimate_cost(None, 100, 100) is None


def test_tracer_records_llm_and_tool_calls_with_tokens(tmp_path):
    model = FakeToolModel([
        tool_call("get_weather", city="Chennai"),
        ai("Chennai is 33°C", usage_metadata=USAGE),
    ])
    tracer = step1.run(model, questions=["weather?"], path=tmp_path / "t.jsonl")
    records = load(tracer.path)

    assert [r["kind"] for r in records] == ["llm", "tool", "llm"]
    assert len({r["trace_id"] for r in records}) == 1  # all steps grouped under one trace
    assert records[1]["name"] == "get_weather" and "33" in records[1]["output"]
    assert records[2]["input_tokens"] == 1000 and records[2]["output_tokens"] == 500
    assert all(r["latency_ms"] >= 0 for r in records)


def test_tool_errors_are_recorded_and_the_agent_recovers(tmp_path):
    model = FakeToolModel([tool_call("get_weather", city="Atlantis"), ai("I have no data for Atlantis.")])
    tracer = step1.run(model, questions=["Atlantis?"], path=tmp_path / "t.jsonl")
    tool_record = [r for r in load(tracer.path) if r["kind"] == "tool"][0]
    assert tool_record["error"].startswith("ValueError")


def test_report_summarises_runs_cost_and_error_rate(tmp_path):
    path = tmp_path / "t.jsonl"
    rows = [
        {"trace_id": "a", "kind": "llm", "name": "gpt-6-luna", "latency_ms": 900, "input_tokens": 10,
         "output_tokens": 5, "cost_usd": 0.001, "error": None},
        {"trace_id": "a", "kind": "tool", "name": "get_weather", "latency_ms": 20, "error": "ValueError: x"},
        {"trace_id": "b", "kind": "llm", "name": "gpt-6-luna", "latency_ms": 300, "input_tokens": 1,
         "output_tokens": 1, "cost_usd": 0.002, "error": None},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    summary = summarise(load(path))
    assert summary["runs"]["a"]["llm_calls"] == 1 and summary["runs"]["a"]["tool_calls"] == 1
    assert summary["total_cost_usd"] == 0.003
    assert summary["total_tokens"] == 17
    assert summary["error_rate"] == round(1 / 3, 3)
    assert summary["slowest_steps"][0] == ("llm", "gpt-6-luna", 900)


def test_langsmith_config_has_searchable_name_tags_and_metadata(monkeypatch):
    cfg = step2.run_config("u1", "compare")
    assert cfg["run_name"] == "weather-agent:compare"
    assert "feature:compare" in cfg["tags"] and cfg["metadata"]["user_id"] == "u1"
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    assert step2.langsmith_enabled() is False
