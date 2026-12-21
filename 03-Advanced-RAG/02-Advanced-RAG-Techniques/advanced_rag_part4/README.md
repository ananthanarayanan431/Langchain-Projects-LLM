# Advanced RAG, part 4: Contextual Compression

Retrieve chunks, then shrink or filter them before they reach the model, so the prompt carries only what answers the question.

## Parts, in order
1. [`01_base_retriever.py`](01_base_retriever.py): the plain FAISS retriever that the later parts compress.
2. [`02_llm_chain_extractor.py`](02_llm_chain_extractor.py): an LLM extracts only the relevant sentences.
3. [`03_llm_chain_filter.py`](03_llm_chain_filter.py): an LLM keeps or drops whole chunks (YES/NO).
4. [`04_embeddings_filter.py`](04_embeddings_filter.py): keep chunks above a similarity threshold, with no LLM call.
5. [`05_pipelines.py`](05_pipelines.py): combine a splitter, redundancy filter, relevance filter and the extractor.

`common.py` holds the shared setup: API keys, Gemini embeddings and chat model, `load_texts()`, `build_retriever()` and `pretty_print_docs()`.

## Run
The scripts read the LangChain blog posts from `/content/Data/` (the Colab upload folder). Put the files there, or change the paths in `common.py`.

```bash
uv sync                      # at the repo root
cd 03-Advanced-RAG/02-Advanced-RAG-Techniques/advanced_rag_part4
uv run python 01_base_retriever.py   # then 02 … 05
```

Converted from the notebook `Advanced_RAG_Part4.ipynb`.
