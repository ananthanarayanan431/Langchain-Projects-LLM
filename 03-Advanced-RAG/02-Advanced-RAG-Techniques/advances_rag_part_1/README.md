# Advanced RAG, part 1: Self-Query Retriever

The LLM reads the question and writes a structured query: the text to search for plus filters on the documents' metadata (grape, colour, year, country, rating).

## Parts, in order
1. [`01_self_query_retriever.py`](01_self_query_retriever.py): questions that turn into metadata filters, such as "wines from Italy" or "rating above 97".
2. [`02_self_query_with_limit.py`](02_self_query_with_limit.py): `enable_limit=True`, so the question can also set how many results come back.

`common.py` holds the shared setup: API keys, Gemini embeddings and chat model, the wine documents, `build_vectorstore()` and the metadata description.

## Run
Put `GOOGLE_API_KEY` in the repo-root `.env`.

```bash
uv sync                      # at the repo root
cd 03-Advanced-RAG/02-Advanced-RAG-Techniques/advances_rag_part_1
uv run python 01_self_query_retriever.py   # then 02
```

Converted from the notebook `Advances_RAG_Part_1.ipynb`.
