"""Step 2: a 100% local RAG pipeline: local embeddings + local vector store + local LLM.

Nothing is sent to the internet, which makes this pattern suitable for private
documents. The documents in data/ describe a fictional company, so a correct answer
proves the model read them rather than relying on what it learned in training.

Setup:  ollama pull llama3.2 && ollama pull nomic-embed-text
Run:    uv run 02_local_rag.py "How many days of leave do I get?"
"""

import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

from ollama_utils import CHAT_MODEL, EMBED_MODEL, OLLAMA_URL, require

DATA = Path(__file__).parent / "data"

PROMPT = """Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".
Cite the source file in brackets, like [orbit_faq.md].

Context:
{context}

Question: {question}"""


def load_chunks(folder: Path = DATA) -> list[Document]:
    """Split each Markdown file by its headings so every chunk is one topic."""
    splitter = MarkdownHeaderTextSplitter([("#", "title"), ("##", "section")])
    chunks = []
    for path in sorted(folder.glob("*.md")):
        for chunk in splitter.split_text(path.read_text()):
            chunk.metadata["source"] = path.name
            chunks.append(chunk)
    return chunks


def build_index(embeddings, chunks: list[Document]) -> InMemoryVectorStore:
    return InMemoryVectorStore.from_documents(chunks, embeddings)


def answer(model, store: InMemoryVectorStore, question: str, k: int = 3) -> tuple[str, list[Document]]:
    hits = store.similarity_search(question, k=k)
    context = "\n\n".join(f"[{d.metadata['source']} / {d.metadata.get('section', '')}]\n{d.page_content}" for d in hits)
    reply = model.invoke(PROMPT.format(context=context, question=question))
    return reply.text, hits


def main() -> None:
    require(CHAT_MODEL, EMBED_MODEL)
    from langchain_ollama import ChatOllama

    question = " ".join(sys.argv[1:]) or "Is the Eclipse Mocha safe for someone with a nut allergy?"
    store = build_index(OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL), load_chunks())
    text, hits = answer(ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_URL, num_ctx=8192), store, question)
    print(f"Q: {question}\nA: {text}\n\nRetrieved: {[h.metadata['source'] + ' / ' + h.metadata.get('section', '') for h in hits]}")


if __name__ == "__main__":
    main()
