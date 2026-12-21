"""Hybrid search, part 1: BM25, a sparse (keyword) retriever.

BM25 scores documents by the words they share with the query. It needs no
embeddings and no API call, and it finds exact keywords that embeddings can miss.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 01_bm25_sparse_retriever.py
"""

# # **Hybrid Search**

# BM25 Retriever - Sparse retriever

from common import build_bm25_retriever

bm25_retriever = build_bm25_retriever()

print(bm25_retriever.get_relevant_documents("Cricket"))

print(bm25_retriever.get_relevant_documents("a sports"))

print(bm25_retriever.dict)
