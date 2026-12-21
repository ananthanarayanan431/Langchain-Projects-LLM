"""The knowledge base: load Markdown, chunk it, embed it, search it.

Every chunk gets a stable id like `rag-fundamentals.md#3`; the agent cites these ids,
and the evals check that cited ids really came back from a search.
(Taught in 02-RAG-Applications and 03-Advanced-RAG.)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

HEADERS = [("#", "title"), ("##", "section")]


def load_chunks(data_dir: Path, chunk_size: int = 800, chunk_overlap: int = 80) -> list[Document]:
    """Split each Markdown file on headings first, then by size, and give each chunk an id."""
    by_heading = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=False)
    by_size = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Document] = []
    for path in sorted(Path(data_dir).glob("*.md")):
        sections = by_heading.split_text(path.read_text(encoding="utf-8"))
        for n, doc in enumerate(by_size.split_documents(sections), start=1):
            doc.metadata.update(source=path.name, chunk_id=f"{path.name}#{n}")
            doc.id = doc.metadata["chunk_id"]
            chunks.append(doc)
    return chunks


@dataclass
class SearchHit:
    chunk_id: str
    section: str
    text: str
    score: float


class KnowledgeBase:
    def __init__(self, store: InMemoryVectorStore):
        self.store = store

    @classmethod
    def build(cls, data_dir: Path, embeddings: Embeddings) -> "KnowledgeBase":
        chunks = load_chunks(data_dir)
        if not chunks:
            raise FileNotFoundError(f"No Markdown files found in {data_dir}")
        store = InMemoryVectorStore(embeddings)
        store.add_documents(chunks, ids=[c.id for c in chunks])
        return cls(store)

    @classmethod
    def load_or_build(cls, data_dir: Path, index_path: Path, embeddings: Embeddings) -> "KnowledgeBase":
        """Reuse the saved index if there is one (run `python -m app.ingest` to rebuild it)."""
        if index_path.exists():
            return cls(InMemoryVectorStore.load(str(index_path), embeddings))
        kb = cls.build(data_dir, embeddings)
        kb.save(index_path)
        return kb

    def save(self, index_path: Path) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        self.store.dump(str(index_path))

    def search(self, query: str, k: int = 4) -> list[SearchHit]:
        results = self.store.similarity_search_with_score(query, k=k)
        return [
            SearchHit(
                chunk_id=doc.metadata["chunk_id"],
                section=doc.metadata.get("section") or doc.metadata.get("title", ""),
                text=doc.page_content,
                score=round(float(score), 4),
            )
            for doc, score in results
        ]
