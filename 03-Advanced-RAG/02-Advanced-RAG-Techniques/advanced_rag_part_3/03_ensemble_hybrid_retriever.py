"""Hybrid search, part 3: the ensemble retriever.

Combines the BM25 (sparse) and FAISS (dense) retrievers with equal weights, so
results get credit for both keyword and meaning matches.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 03_ensemble_hybrid_retriever.py
"""

# Ensemble Retriever

from langchain.retrievers import EnsembleRetriever

from common import build_bm25_retriever, build_faiss_retriever

bm25_retriever = build_bm25_retriever()
faiss_retriever = build_faiss_retriever()

ensemble_retriever = EnsembleRetriever(retrievers=[bm25_retriever, faiss_retriever],
                                       weights=[0.5, 0.5])

docs = ensemble_retriever.get_relevant_documents("Playing Cricket")

print(docs)

docs = ensemble_retriever.get_relevant_documents("Sachin Tendulkar")
print(docs)
