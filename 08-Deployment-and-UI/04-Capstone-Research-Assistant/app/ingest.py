"""(Re)build the vector index from data/*.md.

Run:  uv run python -m app.ingest
Uses EMBEDDING_MODEL from the repo-root .env (default openai:text-embedding-3-small).
Changing the embedding model? Re-run this: vectors from different models don't mix.
"""

from __future__ import annotations

from llm_config import get_embeddings

from app.config import Settings
from app.knowledge import KnowledgeBase, load_chunks


def ingest(settings: Settings | None = None, embeddings=None) -> int:
    settings = settings or Settings()
    embeddings = embeddings or get_embeddings()
    kb = KnowledgeBase.build(settings.data_dir, embeddings)
    kb.save(settings.index_path)
    return len(load_chunks(settings.data_dir))


def main() -> None:
    settings = Settings()
    count = ingest(settings)
    print(f"Indexed {count} chunks from {settings.data_dir} -> {settings.index_path}")


if __name__ == "__main__":
    main()
