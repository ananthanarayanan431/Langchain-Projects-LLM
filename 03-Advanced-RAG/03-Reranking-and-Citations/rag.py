"""The retrieval pipeline shared by the scripts in this folder.

Two-stage retrieval:
  stage 1  vector search  -> fast, recalls ~20 *possibly* relevant chunks
  stage 2  cross-encoder  -> slower but precise, re-scores each (question, chunk) pair
                             together and keeps the best ~4 for the prompt
"""

from pathlib import Path
from typing import Callable

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

CORPUS_DIR = Path(__file__).parent / "corpus"
CACHE_DIR = Path(__file__).parent / ".flashrank_cache"

# A reranker takes (question, candidate docs, top_n) and returns the best top_n docs.
Reranker = Callable[[str, list[Document], int], list[Document]]


def load_corpus(directory: Path = CORPUS_DIR) -> list[Document]:
    """One Document per markdown file; the filename becomes the citable `source`."""
    docs = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        docs.append(Document(page_content=text, metadata={"source": path.name, "title": title}))
    return docs


def split_documents(docs: list[Document], chunk_size: int = 300, chunk_overlap: int = 50) -> list[Document]:
    """Small chunks = precise citations. Metadata (source) is copied onto every chunk."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def build_store(chunks: list[Document], embeddings) -> InMemoryVectorStore:
    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(chunks)
    return store


def vector_search(store: InMemoryVectorStore, question: str, k: int = 20) -> list[Document]:
    """Stage 1: nearest neighbours by embedding similarity."""
    return store.similarity_search(question, k=k)


def flashrank_reranker(model_name: str = "ms-marco-MiniLM-L-12-v2") -> Reranker:
    """Stage 2: a small cross-encoder that runs on CPU (no PyTorch, ~30 MB download)."""
    from flashrank import Ranker, RerankRequest

    ranker = Ranker(model_name=model_name, cache_dir=str(CACHE_DIR), log_level="WARNING")

    def rerank(question: str, docs: list[Document], top_n: int = 4) -> list[Document]:
        passages = [{"id": i, "text": d.page_content} for i, d in enumerate(docs)]
        ranked = ranker.rerank(RerankRequest(query=question, passages=passages))
        best = []
        for item in ranked[:top_n]:
            doc = docs[item["id"]]
            best.append(Document(page_content=doc.page_content,
                                 metadata={**doc.metadata, "rerank_score": float(item["score"])}))
        return best

    return rerank


def retrieve(store, question: str, reranker: Reranker | None = None, k: int = 20, top_n: int = 4) -> list[Document]:
    """The full pipeline. Without a reranker it is plain top-`top_n` vector search."""
    if reranker is None:
        return vector_search(store, question, k=top_n)
    return reranker(question, vector_search(store, question, k=k), top_n)
