"""Hybrid search, part 2: a dense retriever over FAISS.

The documents are embedded with Gemini and stored in a FAISS index; the query
matches by meaning, not by shared words.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 02_faiss_dense_retriever.py
"""

# Embeddings - Dense retrievers FAISS

from common import build_faiss_retriever

faiss_retriever = build_faiss_retriever()

print(faiss_retriever.get_relevant_documents("A Playing Cricket"))
