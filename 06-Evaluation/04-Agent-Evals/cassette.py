"""Record the model's turns from a live run, then replay them offline.

A "cassette" stores what the model said (text + tool calls) for each golden case. Replaying
it with a fake model re-runs your real tools, agent wiring and evaluators for free, so CI
catches broken plumbing on every commit. Live runs (RUN_LIVE_EVALS=1) catch model changes.
"""

import json
from pathlib import Path

from langchain_core.messages import AIMessage

from llm_config.testing import FakeToolModel

CASSETTE = Path("golden/recorded_responses.json")


def to_turns(messages) -> list[dict]:
    """Keep only the model's turns: its text and the tools it asked for."""
    return [
        {"content": m.text, "tool_calls": [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]}
        for m in messages
        if isinstance(m, AIMessage)
    ]


def save(recordings: dict[str, list[dict]], path: Path = CASSETTE) -> None:
    path.write_text(json.dumps(recordings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load(path: Path = CASSETTE) -> dict[str, list[dict]]:
    return json.loads(path.read_text(encoding="utf-8"))


def replay_model(turns: list[dict]) -> FakeToolModel:
    messages = [
        AIMessage(content=t["content"], tool_calls=[
            {"name": c["name"], "args": c["args"], "id": f"call_{i}_{j}"} for j, c in enumerate(t["tool_calls"])
        ])
        for i, t in enumerate(turns)
    ]
    return FakeToolModel(messages)
