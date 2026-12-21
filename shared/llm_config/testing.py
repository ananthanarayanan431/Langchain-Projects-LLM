"""Fake models for offline tests: no API keys, no network, no cost.

    from llm_config.testing import FakeToolModel, ai, tool_call
    model = FakeToolModel(responses=[tool_call("add", a=2, b=3), ai("It is 5")])

The model replies with the scripted messages in order, including tool calls,
so you can test agents, graphs and tools deterministically.
"""

from __future__ import annotations

import itertools
from typing import Any

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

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


def fake_embeddings(size: int = 256) -> DeterministicFakeEmbedding:
    """Deterministic embeddings: the same text always maps to the same vector."""
    return DeterministicFakeEmbedding(size=size)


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
