"""Step 1: see what a reranker changes.

Vector search compares two embeddings computed *separately* (question vs chunk), so it is
fast but fuzzy. A cross-encoder reads the question and the chunk *together* and scores
how well the chunk answers it, which is far more precise and too slow for a whole corpus.
So: recall broadly with vectors (k=20), then rerank and keep the best 4.

Run:  uv run 01_two_stage_retrieval.py "What voids the battery warranty?"
"""

import sys

from llm_config import get_embeddings
from rag import build_store, flashrank_reranker, load_corpus, split_documents, vector_search


def compare(store, reranker, question: str, k: int = 20, top_n: int = 4) -> None:
    candidates = vector_search(store, question, k=k)
    print(f"\nQ: {question}\n\nStage 1: vector search, top {top_n} of {len(candidates)} candidates")
    for rank, doc in enumerate(candidates[:top_n], 1):
        print(f"  {rank}. {doc.metadata['source']:<22} {doc.page_content[:70]!r}")

    print(f"\nStage 2: after cross-encoder reranking (top {top_n})")
    for rank, doc in enumerate(reranker(question, candidates, top_n), 1):
        print(f"  {rank}. {doc.metadata['source']:<22} score={doc.metadata['rerank_score']:.3f} "
              f"{doc.page_content[:50]!r}")


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What voids the battery warranty?"
    chunks = split_documents(load_corpus())
    print(f"Indexed {len(chunks)} chunks from the corpus/ folder")
    compare(build_store(chunks, get_embeddings()), flashrank_reranker(), question)


if __name__ == "__main__":
    main()
