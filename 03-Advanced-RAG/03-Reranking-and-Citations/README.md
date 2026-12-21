# Reranking and Citations

> **Stage 03 · Advanced RAG** · ~1.5 hours · Prerequisite: [02 · Advanced RAG Techniques](../02-Advanced-RAG-Techniques)

## What you'll learn
- **Two-stage retrieval:** recall ~20 candidates with vector search, then **rerank** them with a cross-encoder and keep the best 4.
- How to make the model answer with **citations** (source file + exact quote) using **structured output**.
- How to **verify citations in code**, so an invented quote never reaches a user.
- How to **measure retrieval** with hit rate and MRR instead of eyeballing results.

## Why it matters
Embeddings compare a question and a chunk that were encoded *separately*, so similar-sounding chunks ("battery **warranty**" vs "frame **warranty**") get mixed up. A cross-encoder reads the question and chunk *together* and is much more precise, but it's too slow to run over a whole corpus. Hence two stages. Citations turn "trust me" into "check it yourself", and checking them in code catches the cases where the model invents a quote.

## How it works
```
question ─► vector search (k=20) ─► cross-encoder rerank ─► top 4 chunks
                                                                │
          verified ✔ / ✘ ◄── verify quotes in code ◄── answer + [{source, quote}]
```
- `corpus/` is the support knowledge base of a **fictional** bike company (Orbit Cycles), so the model can't answer from memory: it has to retrieve.
- The reranker is [FlashRank](https://github.com/PrithivirajDamodaran/FlashRank) `ms-marco-MiniLM-L-12-v2`: it runs on CPU through ONNX (no PyTorch) and is a ~22 MB download, cached in `.flashrank_cache/` on first run.

## Run it
```bash
cd 03-Advanced-RAG/03-Reranking-and-Citations
uv run 01_two_stage_retrieval.py "What voids the battery warranty?"   # vector order vs reranked order
uv run 02_answer_with_citations.py "Can I return a bike I rode 30 km?" # answer + ✔/✘ citations
uv run 03_retrieval_eval.py                                           # hit rate@4 and MRR, with vs without rerank
uv run pytest                                                         # offline tests, no API key needed
```
The chat model comes from `LLM_MODEL` and the embeddings from `EMBEDDING_MODEL` in the repo-root `.env` (defaults: `openai:gpt-5-mini`, `openai:text-embedding-3-small`). For a fully free, local setup, use `ollama:llama3.2` and `ollama:nomic-embed-text`.

## Files
| File | What it shows |
|------|---------------|
| `corpus/` | 10 short markdown docs with deliberately overlapping vocabulary |
| `rag.py` | Load → chunk (300 chars) → embed → vector search → FlashRank rerank |
| `citations.py` | `CitedAnswer` schema, the grounded prompt, and `verify_citations()` |
| `eval_questions.py` | 12 hand-written questions, each with the file that answers it |
| `01_two_stage_retrieval.py` | Side-by-side ranking before and after reranking |
| `02_answer_with_citations.py` | The full pipeline with citation verification |
| `03_retrieval_eval.py` | Hit rate@4 and MRR for both pipelines |
| `tests/` | Offline tests (fake embeddings, scripted model); the real reranker test runs once the model is cached |

## Exercises
1. Run `03_retrieval_eval.py` with `top_n=2`. Which pipeline degrades more, and why?
2. Write 5 harder questions that use synonyms not found in the corpus ("money back" instead of "refund"). Does reranking help more?
3. Make the corpus bigger: copy in a few unrelated docs (or the PDFs from stage 02) and re-run the eval. Watch the gap between the two pipelines grow.
4. When `verify_citations` finds an invalid quote, retry the LLM call once with feedback ("this quote was not found: …"). How often does it fix itself?
5. Swap FlashRank for a hosted reranker (Cohere Rerank or Voyage) behind the same `Reranker` signature. Only `rag.py` should change.

## Further reading
- [Pinecone: Rerankers and two-stage retrieval](https://www.pinecone.io/learn/series/rag/rerankers/)
- [Sentence-Transformers: Retrieve & Re-Rank](https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
- [LangChain: Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [Anthropic: Reduce hallucinations by citing sources](https://docs.claude.com/en/docs/test-and-evaluate/strengthen-guardrails/reduce-hallucinations)
