"""A zero-account tracer: every LLM and tool call becomes one line in a JSONL file.

LangSmith and Langfuse do the same thing with a nicer UI. Writing a small version yourself
shows exactly what "tracing" is: callback hooks that fire around every model and tool call.

    tracer = JsonlTracer("traces/trace.jsonl")
    agent.invoke(inputs, config={"callbacks": [tracer]})
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

# EXAMPLE prices in USD per 1M tokens (input, output). Prices change often:
# check your provider's pricing page and edit this table before trusting the numbers.
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "gemini-3.8-flash": (0.75, 3.75),
}


def estimate_cost(model_name: str | None, input_tokens: int, output_tokens: int) -> float | None:
    """USD cost for one call, or None when the model is not in the price table (e.g. local Ollama)."""
    if not model_name:
        return None
    for known, (price_in, price_out) in PRICES_PER_MILLION.items():
        if model_name.startswith(known):
            return round((input_tokens * price_in + output_tokens * price_out) / 1_000_000, 8)
    return None


def _preview(value: Any, limit: int = 300) -> str:
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + "…"


class JsonlTracer(BaseCallbackHandler):
    """Writes llm/tool events with latency, tokens and cost. Groups them by trace_id."""

    def __init__(self, path: str | Path = "traces/trace.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._starts: dict[UUID, dict[str, Any]] = {}
        self._root_of: dict[UUID, UUID] = {}  # run_id -> id of the top-level run (the "trace")

    # --- helpers -----------------------------------------------------------
    def _trace_id(self, run_id: UUID, parent_run_id: UUID | None) -> UUID:
        root = self._root_of.get(parent_run_id, parent_run_id) if parent_run_id else run_id
        self._root_of[run_id] = root
        return root

    def _start(self, run_id, parent_run_id, kind: str, name: str, inputs: Any, **extra) -> None:
        self._starts[run_id] = {
            "trace_id": str(self._trace_id(run_id, parent_run_id)),
            "run_id": str(run_id),
            "kind": kind,
            "name": name,
            "input": _preview(inputs),
            "t0": time.perf_counter(),
            **extra,
        }

    def _finish(self, run_id: UUID, **fields: Any) -> None:
        start = self._starts.pop(run_id, None)
        if start is None:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "latency_ms": round((time.perf_counter() - start.pop("t0")) * 1000, 1),
            **start,
            **fields,
        }
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    # --- the chain run is only used to know where a trace starts -------------
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs):
        self._trace_id(run_id, parent_run_id)

    # --- LLM calls ----------------------------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, metadata=None, **kwargs):
        metadata = metadata or {}
        params = kwargs.get("invocation_params") or {}
        model = metadata.get("ls_model_name") or params.get("model") or params.get("model_name")
        last = messages[0][-1].content if messages and messages[0] else ""
        self._start(run_id, parent_run_id, "llm", model or "chat_model", last,
                    provider=metadata.get("ls_provider"), model=model)

    def on_llm_end(self, response, *, run_id, **kwargs):
        start = self._starts.get(run_id, {})
        message = getattr(response.generations[0][0], "message", None) if response.generations else None
        usage = (getattr(message, "usage_metadata", None) or {}) if message else {}
        model = start.get("model") or (message.response_metadata.get("model_name") if message else None)
        tokens_in, tokens_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        tool_calls = [c["name"] for c in getattr(message, "tool_calls", []) or []]
        self._finish(
            run_id,
            model=model,
            output=_preview(message.content if message else response.generations[0][0].text),
            tool_calls=tool_calls,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=estimate_cost(model, tokens_in, tokens_out),
            error=None,
        )

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, error=f"{type(error).__name__}: {error}")

    # --- tool calls ---------------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, inputs=None, **kwargs):
        self._start(run_id, parent_run_id, "tool", (serialized or {}).get("name", "tool"), inputs or input_str)

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._finish(run_id, output=_preview(getattr(output, "content", output)), error=None)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, error=f"{type(error).__name__}: {error}")
