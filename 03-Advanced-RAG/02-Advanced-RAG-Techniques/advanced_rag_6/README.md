# Advanced RAG, part 6: RAG Fusion

Rewrite one question into several search queries, retrieve for each, and merge the results with reciprocal rank fusion. Compared against a plain RAG chain.

## Parts, in order
1. [`01_download_data.py`](01_download_data.py): download the Singapore travel text files into `./singapore_text`.
2. [`02_build_index.py`](02_build_index.py): split the English files and save a FAISS index to `./index`.
3. [`03_basic_rag.py`](03_basic_rag.py): a plain RAG chain over the index (the baseline).
4. [`04_rag_fusion.py`](04_rag_fusion.py): multi-query generation, reciprocal rank fusion, then the answer.

`common.py` holds the shared setup: API keys, the helpers (`download`, `zip`, `wrap_text`), Gemini embeddings and chat model, and `load_retriever()`, which loads the saved index.

## Run
Run the parts in order: 3 and 4 load the index that part 2 saves. Part 2 reads from Colab's `/content/singapore_text/…`; locally, change the loader path to `singapore_text/Textfiles3/English/`.

```bash
uv sync                      # at the repo root
cd 03-Advanced-RAG/02-Advanced-RAG-Techniques/advanced_rag_6
uv run python 01_download_data.py   # then 02 … 04
```

Converted from the notebook `Advanced_RAG_6.ipynb`.
