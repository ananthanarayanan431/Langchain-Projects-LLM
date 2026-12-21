"""All settings in one place, read from environment variables (the repo-root .env).

Importing llm_config loads the root .env, so keys and LLM_MODEL work like every other project.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import llm_config  # noqa: F401  (loads API keys from the repo-root .env)

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name) or default)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("CAPSTONE_DATA_DIR") or PROJECT_DIR / "data"))
    index_path: Path = field(
        default_factory=lambda: Path(os.environ.get("CAPSTONE_INDEX_PATH") or PROJECT_DIR / "storage" / "index.json")
    )
    trace_path: Path = field(
        default_factory=lambda: Path(os.environ.get("CAPSTONE_TRACE_PATH") or PROJECT_DIR / "storage" / "traces.jsonl")
    )
    # Agent limits: the first lines of defence against runaway loops and runaway bills.
    max_model_calls_per_run: int = field(default_factory=lambda: _int("CAPSTONE_MAX_MODEL_CALLS", 8))
    max_tool_calls_per_run: int = field(default_factory=lambda: _int("CAPSTONE_MAX_TOOL_CALLS", 10))
    # Summarize older turns once a thread gets this long (approximate tokens).
    summarize_after_tokens: int = field(default_factory=lambda: _int("CAPSTONE_SUMMARIZE_AFTER_TOKENS", 6000))
    search_k: int = field(default_factory=lambda: _int("CAPSTONE_SEARCH_K", 4))

    @property
    def model_name(self) -> str:
        return llm_config.LLM_MODEL

    @property
    def embedding_model_name(self) -> str:
        return llm_config.EMBEDDING_MODEL
