"""Step 2: answer with citations, then verify every citation in code.

Run:  uv run 02_answer_with_citations.py "Can I return a bike I have ridden 30 km?"
"""

import sys

from citations import answer_with_citations, verify_citations
from llm_config import get_chat_model, get_embeddings
from rag import build_store, flashrank_reranker, load_corpus, retrieve, split_documents


def ask(model, store, reranker, question: str):
    docs = retrieve(store, question, reranker=reranker)
    answer = answer_with_citations(model, question, docs)
    return answer, verify_citations(answer, docs)


def main() -> None:
    question = " ".join(sys.argv[1:]) or "Can I return a bike I have ridden 30 km, and who pays shipping?"
    store = build_store(split_documents(load_corpus()), get_embeddings())
    answer, checks = ask(get_chat_model(), store, flashrank_reranker(), question)

    print(f"Q: {question}\n\nA: {answer.answer}\n")
    for citation, ok in checks:
        mark = "✔ verified" if ok else "✘ NOT FOUND in retrieved context"
        print(f"  [{citation.source}] \"{citation.quote}\"  {mark}")
    if not all(ok for _, ok in checks):
        print("\nSome citations could not be verified: in a real app, drop them or regenerate.")


if __name__ == "__main__":
    main()
