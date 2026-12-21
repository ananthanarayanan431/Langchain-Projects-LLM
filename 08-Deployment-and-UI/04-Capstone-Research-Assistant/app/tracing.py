"""A zero-setup tracer: one JSON line per model call and tool call.

(Taught in 06-Evaluation/03-Tracing-and-Observability. Swap in LangSmith or Langfuse
by setting their env vars / callback; this file shows what they record.)

Each line: timestamp, request_id, thread_id, event, name, latency_ms and, for model
calls, input/output tokens. Inspect with:  tail -f storage/traces.jsonl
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

_LOCK = threading.Lock()


class JsonlTracer(BaseCallbackHandler):
    def __init__(self, path: Path, request_id: str, thread_id: str):
        self.path = Path(path)
        self.request_id = request_id
        self.thread_id = thread_id
        self._starts: dict[UUID, tuple[float, str]] = {}
        self.totals = {"model_calls": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}

    # ---- helpers -------------------------------------------------------
    def _write(self, record: dict[str, Any]) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": self.request_id,
            "thread_id": self.thread_id,
            **record,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def _elapsed(self, run_id: UUID) -> tuple[float, str]:
        start, name = self._starts.pop(run_id, (time.perf_counter(), "?"))
        return round((time.perf_counter() - start) * 1000, 1), name

    # ---- model calls ---------------------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        name = (metadata or {}).get("ls_model_name") or (serialized or {}).get("name", "chat_model")
        self._starts[run_id] = (time.perf_counter(), name)

    def on_llm_end(self, response, *, run_id, **kwargs):
        latency, name = self._elapsed(run_id)
        usage: dict[str, Any] = {}
        try:
            usage = response.generations[0][0].message.usage_metadata or {}
        except (IndexError, AttributeError):
            pass
        self.totals["model_calls"] += 1
        self.totals["input_tokens"] += usage.get("input_tokens", 0)
        self.totals["output_tokens"] += usage.get("output_tokens", 0)
        self._write({"event": "model_call", "name": name, "latency_ms": latency,
                     "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")})

    def on_llm_error(self, error, *, run_id, **kwargs):
        latency, name = self._elapsed(run_id)
        self._write({"event": "model_error", "name": name, "latency_ms": latency, "error": repr(error)})

    # ---- tool calls ----------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self._starts[run_id] = (time.perf_counter(), (serialized or {}).get("name", "tool"))

    def on_tool_end(self, output, *, run_id, **kwargs):
        latency, name = self._elapsed(run_id)
        self.totals["tool_calls"] += 1
        self._write({"event": "tool_call", "name": name, "latency_ms": latency})

    def on_tool_error(self, error, *, run_id, **kwargs):
        latency, name = self._elapsed(run_id)
        self._write({"event": "tool_error", "name": name, "latency_ms": latency, "error": repr(error)})
