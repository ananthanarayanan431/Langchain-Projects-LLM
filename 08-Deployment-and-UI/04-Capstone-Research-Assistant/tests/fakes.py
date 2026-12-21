"""Test doubles for the capstone. Everything here runs offline: no keys, no network, no cost."""

from __future__ import annotations

import json
from typing import Any, Iterator

from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from pydantic import Field

from llm_config.testing import FakeToolModel


class StreamingFakeModel(FakeToolModel):
    """A scripted chat model that streams like a real provider and records what it was sent.

    * The shared FakeToolModel splits `content` into word chunks, so a tool-call turn
      (empty content) streams nothing. Here a tool-call turn is one chunk carrying
      `tool_call_chunks`, the way real providers stream it.
    * `received` keeps every prompt (list of messages) the model saw, so tests can check
      what the middleware put in the prompt.
    """

    received: list[list[BaseMessage]] = Field(default_factory=list)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        self.received.append(list(messages))
        message = next(self.messages)
        if getattr(message, "tool_calls", None):
            chunk = AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                    for i, c in enumerate(message.tool_calls)
                ],
            )
            yield ChatGenerationChunk(message=chunk)
            return
        words = message.content.split(" ")
        for i, word in enumerate(words):
            token = word if i == len(words) - 1 else word + " "
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                run_manager.on_llm_new_token(token, chunk=chunk)
            yield chunk


def parse_sse(body: str) -> list[dict]:
    """Turn a Server-Sent Events body into the list of event dicts the UI receives."""
    events = []
    for block in body.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events
