# Vector embeddings with LangChain

Four ways to turn text into vectors, one runnable file each.

| Part | What it shows |
|------|---------------|
| [`01_openai_embeddings_similarity.py`](01_openai_embeddings_similarity.py) | OpenAI embeddings and cosine similarity: find the document closest to a query. |
| [`02_huggingface_embeddings.py`](02_huggingface_embeddings.py) | Hugging Face embeddings: embed documents locally with sentence-transformers (no API key). |
| [`03_cohere_multilingual_embeddings.py`](03_cohere_multilingual_embeddings.py) | Cohere multilingual embeddings: the same greeting in nine languages. |
| [`04_deeplake_retrieval_qa.py`](04_deeplake_retrieval_qa.py) | Deep Lake vector store: store embeddings and answer a question with RetrievalQA. |

## Run
From this folder, after `uv sync` at the repo root (add `--extra huggingface` for part 02 and `--extra deeplake` for part 04):

```bash
uv run python 01_openai_embeddings_similarity.py
```

Keys come from the repo-root `.env`: `OPENAI_API_KEY`, `COHERE_API_KEY` (part 03), `ACTIVELOOP_TOKEN` (part 04).

Converted from the notebook `vector_embeddings_lang.ipynb`.
