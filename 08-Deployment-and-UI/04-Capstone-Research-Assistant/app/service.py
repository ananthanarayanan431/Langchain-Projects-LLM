"""Turn the agent's LangGraph stream into simple UI events.

Event types sent to the browser (one per Server-Sent Event):
  token             {"content": "..."}                 a piece of the answer as it is generated
  tool_call         {"name": ..., "args": {...}}       the agent decided to use a tool
  tool_result       {"name": ..., "content": "..."}    what the tool returned (truncated)
  approval_required {"actions": [{"name","args","description"}]}   paused for a human
  done              {"usage": {...}, "request_id": ..., "pending_approval": bool}
  error             {"message": "..."}
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any, Literal

from langgraph.types import Command

from app.config import Settings
from app.tools import UserContext
from app.tracing import JsonlTracer

Event = dict[str, Any]


class ChatService:
    def __init__(self, agent, settings: Settings):
        self.agent = agent
        self.settings = settings

    @staticmethod
    def _config(thread_id: str, tracer: JsonlTracer | None = None) -> dict:
        config: dict = {"configurable": {"thread_id": thread_id}}
        if tracer:
            config["callbacks"] = [tracer]
        return config

    def pending_actions(self, thread_id: str) -> list[dict]:
        """The tool calls waiting for approval in this thread (empty if none)."""
        state = self.agent.get_state(self._config(thread_id))
        actions: list[dict] = []
        for intr in state.interrupts:
            actions.extend(intr.value.get("action_requests", []))
        return actions

    def chat(self, thread_id: str, message: str, user_id: str = "demo-user") -> Iterator[Event]:
        if self.pending_actions(thread_id):
            yield {"type": "error", "message": "This thread is waiting for approval. Approve or reject first."}
            return
        yield from self._run({"messages": [{"role": "user", "content": message}]}, thread_id, user_id)

    def resume(
        self, thread_id: str, decision: Literal["approve", "reject"], user_id: str = "demo-user", reason: str = ""
    ) -> Iterator[Event]:
        actions = self.pending_actions(thread_id)
        if not actions:
            yield {"type": "error", "message": "Nothing is waiting for approval in this thread."}
            return
        if decision == "approve":
            decisions = [{"type": "approve"} for _ in actions]
        else:
            note = reason or "The user rejected this action."
            decisions = [{"type": "reject", "message": note} for _ in actions]
        yield from self._run(Command(resume={"decisions": decisions}), thread_id, user_id)

    def _run(self, graph_input, thread_id: str, user_id: str) -> Iterator[Event]:
        request_id = uuid.uuid4().hex[:12]
        tracer = JsonlTracer(self.settings.trace_path, request_id=request_id, thread_id=thread_id)
        pending = False
        try:
            for mode, chunk in self.agent.stream(
                graph_input,
                self._config(thread_id, tracer),
                context=UserContext(user_id=user_id),
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":
                    yield from self._message_events(*chunk)
                else:
                    for event in self._update_events(chunk):
                        pending = pending or event["type"] == "approval_required"
                        yield event
        except Exception as exc:  # surface errors to the UI instead of dropping the connection
            yield {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
            return
        yield {"type": "done", "request_id": request_id, "usage": tracer.totals, "pending_approval": pending}

    @staticmethod
    def _message_events(message, metadata) -> Iterator[Event]:
        node = metadata.get("langgraph_node")
        if node == "model" and type(message).__name__ == "AIMessageChunk":
            text = message.text
            if text:
                yield {"type": "token", "content": text}
        elif node == "tools" and message.type == "tool":
            content = str(message.content)
            yield {"type": "tool_result", "name": message.name,
                   "content": content[:500] + ("…" if len(content) > 500 else "")}

    @staticmethod
    def _update_events(update: dict) -> Iterator[Event]:
        if "__interrupt__" in update:
            actions = []
            for intr in update["__interrupt__"]:
                actions.extend(intr.value.get("action_requests", []))
            yield {"type": "approval_required", "actions": actions}
            return
        model_update = update.get("model") or {}
        for msg in model_update.get("messages", []):
            for call in getattr(msg, "tool_calls", None) or []:
                yield {"type": "tool_call", "name": call["name"], "args": call["args"]}
