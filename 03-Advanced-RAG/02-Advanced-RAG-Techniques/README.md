# Advanced RAG Techniques

Six retrieval techniques, each fixing a common failure of basic RAG. Work through them in order.

| # | Technique | Code | Fixes |
|---|-----------|------|-------|
| 1 | Self-query retriever | [`Advances_RAG_Part_1.py`](Advances_RAG_Part_1.py) | Questions with filters ("red wines after 2015") turned into metadata queries |
| 2 | Parent document retriever | [`advanced_rag_part_2/`](advanced_rag_part_2) | Small chunks that lose context |
| 3 | Hybrid search (BM25 + vectors) | [`Advanced_RAG_Part_3.py`](Advanced_RAG_Part_3.py) | Exact keywords that embeddings miss |
| 4 | Contextual compression | [`advanced_rag_part4/`](advanced_rag_part4) | Chunks full of irrelevant text |
| 5 | HyDE | [`advanced_rag_part_5/`](advanced_rag_part_5) | Short questions that don't look like the documents |
| 6 | RAG Fusion | [`advanced_rag_6/`](advanced_rag_6) | One phrasing of the question missing relevant chunks |

Single files run with `uv run python <file>.py` from this folder. Each folder has numbered parts (`01_…`, `02_…`) that run on their own, plus a `common.py` with the shared setup; see its README.

Models: Gemini `gemini-3.8-flash` with `models/gemini-embedding-001` embeddings (parts 1–4 and 6), and OpenAI `gpt-6-luna` with `text-embedding-3-small` (part 5). Keys come from the repo-root `.env`.

Some parts read the LangChain blog posts from `/content/…`, the folder where Colab keeps uploaded files. Put the files there, or change the paths.
