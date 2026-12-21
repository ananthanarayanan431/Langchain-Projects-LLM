# Advanced RAG, part 3: Hybrid Search

Combine keyword search (BM25) with vector search (FAISS), so retrieval catches both exact terms and meaning.

## Parts, in order
1. [`01_bm25_sparse_retriever.py`](01_bm25_sparse_retriever.py): BM25, a sparse keyword retriever. No API call.
2. [`02_faiss_dense_retriever.py`](02_faiss_dense_retriever.py): a dense retriever over Gemini embeddings in FAISS.
3. [`03_ensemble_hybrid_retriever.py`](03_ensemble_hybrid_retriever.py): an ensemble that weights the two equally.

`common.py` holds the shared setup: API keys, Gemini embeddings, the cricket documents, `build_bm25_retriever()` and `build_faiss_retriever()`.

## Run
Put `GOOGLE_API_KEY` in the repo-root `.env` (part 1 doesn't need it to retrieve, but `common.py` configures Gemini on import).

```bash
uv sync                      # at the repo root
cd 03-Advanced-RAG/02-Advanced-RAG-Techniques/advanced_rag_part_3
uv run python 01_bm25_sparse_retriever.py   # then 02, 03
```

Converted from the notebook `Advanced_RAG_Part_3.ipynb`.
