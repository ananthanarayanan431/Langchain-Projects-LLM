# Local Models with Ollama

> **Stage 04 · Model Providers** · ~1 hour (plus model download) · Prerequisite: [03 · Any Provider](../03-Any-Provider-Streaming-and-Cost)

## What you'll learn
- How to install **Ollama** and run open-weight models (Llama, Qwen, Gemma, Mistral…) on your own machine.
- How to use `ChatOllama` and `OllamaEmbeddings`, with the same interface as every other LangChain model.
- How to build a **fully local RAG** pipeline: local embeddings, in-memory vector store, local LLM.
- How to call local models through the **OpenAI-compatible API** with the `openai` SDK.

## Why it matters
Local models cost nothing per token, work offline and keep private data on your machine. That makes them good for learning on a budget, for sensitive documents and for bulk jobs like classification or drafting. The trade-off is that they're weaker than frontier models and their speed depends on your hardware. Knowing when a local model is *good enough* is a valuable skill.

## Setup
1. **Install Ollama** from https://ollama.com/download:
   - macOS / Windows: download and run the installer, then open the app.
   - Linux: `curl -fsSL https://ollama.com/install.sh | sh`
2. **Pull the models** used here (about 2.3 GB in total):
   ```bash
   ollama pull llama3.2          # chat model, ~2 GB, runs on most laptops (8 GB RAM)
   ollama pull nomic-embed-text  # embedding model, ~270 MB
   ```
3. Optional: choose other models in the repo-root `.env` with `OLLAMA_CHAT_MODEL=qwen3:8b`, `OLLAMA_EMBED_MODEL=…`, or `OLLAMA_BASE_URL` for a remote server.

You can also use Ollama in **every other modern project** in this repo: set `LLM_MODEL=ollama:llama3.2` and `EMBEDDING_MODEL=ollama:nomic-embed-text` in `.env`.

## How it works
```
data/*.md ─► split by heading ─► OllamaEmbeddings ─► InMemoryVectorStore
                                                         │ top-k chunks
question ───────────────────────────────────────────► prompt ─► ChatOllama ─► answer [source]
                      (every arrow runs on localhost:11434)
```

## Run it
```bash
cd 04-Model-Providers/04-Local-Models-with-Ollama
uv run 01_chat_with_local_model.py                         # streaming chat with a local model
uv run 02_local_rag.py "Can I bring my own cup?"           # private RAG over data/
uv run 03_openai_compatible_api.py                         # openai SDK + ChatOpenAI -> Ollama
uv run pytest                                              # offline tests, Ollama not needed
```
If Ollama isn't running or a model is missing, the scripts tell you exactly what to do instead of crashing.

## Files
| File | What it shows |
|------|---------------|
| `ollama_utils.py` | Checks that the server is up and the models are pulled, with friendly fixes |
| `data/` | Three short documents about a **fictional** coffee company (answers must come from here) |
| `01_chat_with_local_model.py` | `ChatOllama`, `num_ctx` (context window), streaming |
| `02_local_rag.py` | Heading-aware chunking, local embeddings, retrieval, cited answers |
| `03_openai_compatible_api.py` | `OpenAI(base_url=".../v1")` and `ChatOpenAI` against a local server |
| `tests/` | Offline tests: fake model and embeddings, mocked HTTP server |

## Exercises
1. Ask `02_local_rag.py` something the documents don't cover ("Do you sell tea?"). Does the model say "I don't know"? Try a smaller model (`llama3.2:1b`) and compare.
2. Pull a second chat model (for example `qwen3:4b`) and compare answer quality and speed against `llama3.2` on five questions.
3. Swap `InMemoryVectorStore` for a persistent store (Chroma or FAISS from stage 02) so the index survives restarts.
4. Point `03_openai_compatible_api.py` at hosted OpenAI by changing only `base_url` and the key. What else had to change?
5. Run the [tool-calling loop](../../01-Foundations/07-Tool-Calling-and-Agent-Loop) with `LLM_MODEL=ollama:llama3.2`. How reliable is tool calling on a small local model?

## Next
➡️ [05 · Multimodal: Vision and Documents](../05-Multimodal-Vision-and-Documents)

## Further reading
- [Ollama documentation](https://docs.ollama.com) and [model library](https://ollama.com/library)
- [LangChain: ChatOllama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama)
- [Ollama: OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility)
