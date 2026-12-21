# Gemini with LangChain

Use Gemini through LangChain: chat models, chains, a mini RAG, a PAL chain and image input.

## Parts, in order
1. `01_generate_text.py`: list models and generate text with the Gemini SDK
2. `02_basic_llm_chain.py`: `ChatGoogleGenerativeAI`, invoke and stream
3. `03_multi_chain.py`: a `prompt | model | parser` chain
4. `04_mini_rag.py`: embeddings, an in-memory vector store, retrieval and answering
5. `05_pal_chain.py`: the model writes Python to solve maths word problems
6. `06_multimodal.py`: ask about an image from a URL

`common.py` holds the shared setup: the API key, the model names (`gemini-3.8-flash`, `models/gemini-embedding-001`) and the output parser.

## Run
Put `GOOGLE_API_KEY` in the repo-root `.env`, run `uv sync` at the repo root, then from this folder:

```bash
uv run python 01_generate_text.py
```

Converted from the notebook `Gemini_&_Langchain.ipynb`.
