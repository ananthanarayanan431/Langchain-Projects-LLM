"""Fake models for offline tests: no API keys, no network, no cost.

    from llm_config.testing import FakeToolModel, ai, tool_call
    model = FakeToolModel(responses=[tool_call("add", a=2, b=3), ai("It is 5")])

The model replies with the scripted messages in order, including tool calls,
so you can test agents, graphs and tools deterministically.
"""

from __future__ import annotations

import itertools
import json
from typing import Any, Iterator

import hashlib
import math

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

_ids = itertools.count(1)


def ai(content: str = "", **kwargs: Any) -> AIMessage:
    """A plain assistant reply."""
    return AIMessage(content=content, **kwargs)


def tool_call(name: str, /, **args: Any) -> AIMessage:
    """An assistant turn that asks to call one tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}"}])


class FakeToolModel(GenericFakeChatModel):
    """GenericFakeChatModel that also accepts bind_tools / with_structured_output."""

    def __init__(self, responses: list[AIMessage] | None = None, **kwargs: Any) -> None:
        if responses is not None:
            kwargs["messages"] = iter(responses)
        super().__init__(**kwargs)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolModel":  # noqa: ARG002
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        # The base fake streams `content` word by word, so a tool-call turn (empty
        # content) would stream nothing. Stream it as one tool_call_chunks chunk,
        # the way real providers do, so streaming agents work in tests too.
        message = next(self.messages)
        if getattr(message, "tool_calls", None):
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                for i, c in enumerate(message.tool_calls)
            ]))
            return
        self.messages = itertools.chain([message], self.messages)
        yield from super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)


class HashEmbeddings(Embeddings):
    """Pure-Python fake embeddings (no numpy, no network).

    Each word is hashed into a bucket, so texts that share words get similar
    vectors: good enough for retrieval tests to behave sensibly.
    """

    def __init__(self, size: int = 256) -> None:
        self.size = size

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.size
        for word in text.lower().split():
            word = word.strip(".,;:!?()[]\"'")
            if word:
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size
                vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def fake_embeddings(size: int = 256) -> HashEmbeddings:
    """Deterministic embeddings: the same text always maps to the same vector."""
    return HashEmbeddings(size=size)


def load_script(path: str):
    """Import a numbered script such as '02_agent_loop.py' (not importable by name)."""
    import importlib.util
    import sys
    from pathlib import Path

    file = Path(path).resolve()
    name = "script_" + file.stem
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
