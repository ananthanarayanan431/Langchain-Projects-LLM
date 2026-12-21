"""Index the handbook: load markdown -> chunk -> embed into an in-memory vector store."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

HANDBOOK_DIR = Path(__file__).parent / "handbook"


def load_handbook(directory: Path = HANDBOOK_DIR) -> list[Document]:
    return [Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
            for p in sorted(directory.glob("*.md"))]


def build_store(embeddings, docs: list[Document] | None = None) -> InMemoryVectorStore:
    splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=50)
    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(splitter.split_documents(docs or load_handbook()))
    return store


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] (source: {d.metadata['source']})\n{d.page_content}" for i, d in enumerate(docs))
