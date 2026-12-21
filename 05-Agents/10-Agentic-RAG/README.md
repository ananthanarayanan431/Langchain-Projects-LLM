# Agentic RAG

> **Stage 05 · Agents** · ~2 hours · Prerequisites: [06 · LangGraph Fundamentals](../06-LangGraph-Fundamentals) and [03-Advanced-RAG / 03 · Reranking and Citations](../../03-Advanced-RAG/03-Reranking-and-Citations)

## What you'll learn
- **Corrective RAG** as a LangGraph state machine: retrieve → **grade** → **rewrite the query** if needed → generate with sources → **check groundedness**.
- How to make the model return small **structured decisions** (`Grade`, `Rewrite`, `Groundedness`) that your code branches on.
- How to **bound every loop** so a self-correcting system can't spin forever.
- The simpler alternative, a **retriever as a tool** for `create_agent`, and **when to choose each**.

## Why it matters
Plain RAG retrieves once and hopes. Real questions are vague ("prod is down at 3am, who do I call?"), so the first search often misses, and nothing stops the model from answering anyway. Agentic RAG adds checkpoints: it notices bad retrieval, tries again with better words, and refuses to return an answer the documents don't support.

## How it works
```
START → retrieve → grade ──relevant──────────────────► generate → check_grounded ──grounded──► END
          ▲          │                                    ▲              │
          │          ├─nothing relevant, rewrites left─► rewrite         └─not grounded, retries left
          └──────────┼──────────────────────────────────────┘                (back to generate)
                     └─nothing relevant, no rewrites left─► give_up → END
```
| | Graph (`01_…`) | Agent + retriever tool (`02_…`) |
|---|---|---|
| Who controls the steps | **You** (explicit edges) | **The model** |
| Quality checks | Guaranteed: grading and groundedness every time | Only if the model decides to |
| Cost and latency | Predictable, bounded | Varies per question |
| Best for | Production Q&A, compliance, strict citations | Open-ended, multi-part questions; fast prototypes |

Start with the agent. Move to a graph when you need guarantees.

## Run it
```bash
cd 05-Agents/10-Agentic-RAG
uv run 01_corrective_rag_graph.py "Prod is down at 3am and on-call isn't answering. What happens?"
uv run 01_corrective_rag_graph.py --mermaid     # print the graph as a Mermaid diagram (no API key)
uv run 02_retriever_as_tool.py "How do I roll back a deploy, and can I deploy on Friday?"
uv run pytest                                   # offline tests, no API key needed
```
The handbook in `handbook/` belongs to a **fictional** company (Lumen Labs), so the model can't answer from memory. The model and embeddings come from `LLM_MODEL` and `EMBEDDING_MODEL` in the repo-root `.env`.

## Files
| File | What it shows |
|------|---------------|
| `handbook/` | 8 short policy docs (on-call, incidents, deploys, reviews, expenses…) |
| `retrieval.py` | Chunk + embed into an in-memory vector store; number the docs for grading |
| `graph_rag.py` | The corrective RAG graph: structured decisions, routing functions, loop bounds |
| `01_corrective_rag_graph.py` | Streams each node as it runs, so you can watch the graph think |
| `02_retriever_as_tool.py` | The same knowledge as a tool for `create_agent`, with the trade-off table |
| `tests/` | Scripted transcripts covering the relevant, rewrite, give-up and re-generate paths |

## Exercises
1. Run both scripts on a vague question and on a two-part question. Which approach wins each?
2. Add a **reranking** step between `retrieve` and `grade` using the `Reranker` from [03-Advanced-RAG/03](../../03-Advanced-RAG/03-Reranking-and-Citations).
3. Add a `web_search` fallback node that runs when `rewrite` has been tried twice (Tavily or DuckDuckGo).
4. Grading currently uses **one** LLM call for all documents. Change it to one call per document and compare cost (token usage) and accuracy.
5. Add a `checkpointer` and an `interrupt()` before `give_up` so a human can supply the answer, which is then stored for next time.

## Further reading
- [LangGraph: Agentic RAG tutorial](https://docs.langchain.com/oss/python/langgraph/agentic-rag)
- [Corrective Retrieval Augmented Generation (CRAG) paper](https://arxiv.org/abs/2401.15884)
- [Self-RAG paper](https://arxiv.org/abs/2310.11511)
- [LangChain: Retrieval](https://docs.langchain.com/oss/python/langchain/retrieval)
