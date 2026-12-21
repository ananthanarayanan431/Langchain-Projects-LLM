# Stage 03 · Advanced RAG

Basic RAG often retrieves the wrong chunks. This stage covers the techniques that make retrieval precise, and makes answers **cite their sources**.

## Learning goals
- Use LlamaIndex as an alternative to LangChain for indexing and querying
- Apply self-query, parent-document, hybrid (BM25 + vector), compression, HyDE and RAG Fusion retrieval
- Rerank retrieved chunks with a cross-encoder and measure the gain (hit rate / MRR)
- Generate answers with verifiable citations

## Projects, in order
| # | Project | You'll learn | Env |
|---|---------|--------------|-----|
| 01 | [LlamaIndex](01-LlamaIndex) | RAG with LlamaIndex using OpenAI and Llama 2 | root (`--extra llamaindex`) |
| 02 | [Advanced RAG Techniques](02-Advanced-RAG-Techniques) | Six techniques, in order: self-query → parent doc → hybrid → compression → HyDE → RAG Fusion. The longer ones are split into numbered parts ([guide](02-Advanced-RAG-Techniques/README.md)) | root |
| 03 | [Reranking & Citations](03-Reranking-and-Citations) | Retrieve 20 → rerank to 4 → answer with checked citations; retrieval metrics | own |

## Ready to move on when you can…
- [ ] say which retrieval technique fits a given failure (missing keywords → hybrid; too-small chunks → parent document…)
- [ ] measure retrieval quality instead of eyeballing it
- [ ] return answers whose quotes can be traced back to a source

**Coming later:** agentic RAG, where the model grades and rewrites its own retrieval, is in [05-Agents/10-Agentic-RAG](../05-Agents/10-Agentic-RAG). RAG evaluation with RAGAS is in [06-Evaluation/01-RAGAS](../06-Evaluation/01-RAGAS).

**← Previous** [Stage 02](../02-RAG-Applications) · **Next →** [Stage 04 · Model Providers](../04-Model-Providers)
