# Advanced RAG, part 5: HyDE (Hypothetical Document Embeddings)

Ask the model for a hypothetical answer, embed that answer instead of the question, and retrieve documents that look like it.

## Parts, in order
1. [`01_hyde_basics.py`](01_hyde_basics.py): a HyDE embedder with a built-in prompt.
2. [`02_multiple_generations.py`](02_multiple_generations.py): several hypothetical answers, combined into one embedding.
3. [`03_own_prompt.py`](03_own_prompt.py): your own prompt for the hypothetical answer.
4. [`04_using_hyde.py`](04_using_hyde.py): index the LangChain blog posts and search them with HyDE.

`common.py` holds the shared setup: API keys, the OpenAI chat model (`gpt-6-luna`) and the base embeddings (`text-embedding-3-small`).

## Run
Part 4 reads the LangChain blog posts from `/content/Data/` (the Colab upload folder). Put the files there, or change the paths in `04_using_hyde.py`.

```bash
uv sync                      # at the repo root
cd 03-Advanced-RAG/02-Advanced-RAG-Techniques/advanced_rag_part_5
uv run python 01_hyde_basics.py   # then 02 … 04
```

Converted from the notebook `Advanced_RAG_Part_5.ipynb`.
