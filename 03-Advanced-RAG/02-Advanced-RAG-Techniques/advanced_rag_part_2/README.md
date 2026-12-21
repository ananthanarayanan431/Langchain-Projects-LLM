# Advanced RAG, part 2: Parent Document Retriever

Search small chunks for precision, but hand the model the full document or a larger parent chunk for context.

## Parts, in order
1. [`01_full_documents.py`](01_full_documents.py): index small chunks, return the whole original document.
2. [`02_larger_chunks.py`](02_larger_chunks.py): return larger parent chunks, then answer a question with Gemini through `RetrievalQA`.

`common.py` holds the shared setup: API keys, Gemini embeddings and `load_docs()`.

## Run
The scripts read the LangChain blog posts from `/content/DataInfo/` (the Colab upload folder). Put the files there, or change the paths in `common.py`.

```bash
uv sync                      # at the repo root
cd 03-Advanced-RAG/02-Advanced-RAG-Techniques/advanced_rag_part_2
uv run python 01_full_documents.py
uv run python 02_larger_chunks.py
```

Converted from the notebook `Advanced_RAG_part_2.ipynb`.
