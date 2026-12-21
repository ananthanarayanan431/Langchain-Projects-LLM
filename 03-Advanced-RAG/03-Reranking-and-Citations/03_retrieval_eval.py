"""Step 3: measure retrieval instead of eyeballing it.

For each hand-written question we know which file holds the answer, so we can score:
  hit rate@4  did the right source appear anywhere in the 4 chunks we send to the LLM?
  MRR         1 / rank of the first chunk from the right source (1.0 = always first)
and compare plain vector search against vector search + reranking.

Run:  uv run 03_retrieval_eval.py
"""

from eval_questions import EVAL_SET
from llm_config import get_embeddings
from rag import build_store, flashrank_reranker, load_corpus, retrieve, split_documents


def reciprocal_rank(sources: list[str], expected: str) -> float:
    for rank, source in enumerate(sources, 1):
        if source == expected:
            return 1.0 / rank
    return 0.0


def evaluate(store, eval_set=EVAL_SET, reranker=None, top_n: int = 4) -> dict[str, float]:
    hits, rr = 0, 0.0
    for question, expected in eval_set:
        sources = [d.metadata["source"] for d in retrieve(store, question, reranker=reranker, top_n=top_n)]
        hits += expected in sources
        rr += reciprocal_rank(sources, expected)
    n = len(eval_set)
    return {"hit_rate": hits / n, "mrr": rr / n}


def main() -> None:
    store = build_store(split_documents(load_corpus()), get_embeddings())
    baseline = evaluate(store)
    reranked = evaluate(store, reranker=flashrank_reranker())

    print(f"{'pipeline':<28}{'hit rate@4':>12}{'MRR':>8}")
    print(f"{'vector search only':<28}{baseline['hit_rate']:>12.2f}{baseline['mrr']:>8.2f}")
    print(f"{'vector top-20 + rerank':<28}{reranked['hit_rate']:>12.2f}{reranked['mrr']:>8.2f}")
    print("\nOn a 10-file corpus both may score high; the gap grows with corpus size. Try exercise 3.")


if __name__ == "__main__":
    main()
