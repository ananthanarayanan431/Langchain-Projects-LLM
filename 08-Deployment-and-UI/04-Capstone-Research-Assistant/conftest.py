"""Shared pytest fixtures for tests/ and evals/ (all offline)."""

import pytest

from app.config import PROJECT_DIR, Settings
from app.knowledge import KnowledgeBase
from llm_config.testing import fake_embeddings


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Real bundled corpus, but index and traces go to a temp dir."""
    return Settings(
        data_dir=PROJECT_DIR / "data",
        index_path=tmp_path / "index.json",
        trace_path=tmp_path / "traces.jsonl",
    )


@pytest.fixture
def embeddings():
    """Shared offline embeddings: texts that share words get similar vectors."""
    return fake_embeddings(size=512)


@pytest.fixture
def kb(settings, embeddings) -> KnowledgeBase:
    return KnowledgeBase.build(settings.data_dir, embeddings)
