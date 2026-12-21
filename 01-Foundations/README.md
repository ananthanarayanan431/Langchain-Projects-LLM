# Stage 01 · Foundations

Start here. By the end of this stage you can call any LLM, shape its output, give it tools, and you'll understand what an "agent" really is.

## Learning goals
- Write clear prompts and know the common prompt failure modes
- Build chains with LangChain and the LangChain Expression Language (LCEL)
- Understand embeddings and similarity search, the base of every RAG system
- Get **typed, validated** output from a model with structured output
- Understand **tool calling** and write an agent loop yourself

## Projects, in order
| # | Project | You'll learn | Env |
|---|---------|--------------|-----|
| 01 | [Prompt Engineering](01-Prompt-Engineering) | Prompting basics, step-by-step reasoning, LLMOps overview | root |
| 02 | [LangChain Workshop](02-LangChain-Workshop) | LLMs, prompts, chains, memory, loaders, LCEL, agents in 4 sections | root |
| 03 | [LangChain Core Concepts](03-LangChain-Core-Concepts) | Prompt techniques, text splitters, embeddings, retrievers, Whisper | root |
| 04 | [LangChain Expression Language](04-LangChain-Expression-Language) | Composing chains with `\|`, RAG chains, streaming | root |
| 05 | [Embeddings & Similarity](05-Embeddings-and-Similarity) | Text embeddings, cosine similarity, a similar-words app | root |
| 06 | [Structured Output](06-Structured-Output) | Pydantic schemas → validated JSON, extraction, retries | own |
| 07 | [Tool Calling & the Agent Loop](07-Tool-Calling-and-Agent-Loop) | Tool schemas, the tool-calling protocol, a hand-written agent loop | own |

**Env column:**
- **root:** run `uv sync` once at the repo root, then `uv run <script>` inside the folder.
- **own:** the project has its own `pyproject.toml` (LangChain 1.x); `cd` into it and `uv run <script>`, and uv installs it automatically. Each of these projects has offline tests: `uv run pytest`.

## Ready to move on when you can…
- [ ] explain what a token, a context window and temperature are
- [ ] build an LCEL chain `prompt | model | parser` from memory
- [ ] extract a Pydantic object from messy text and handle a validation error
- [ ] explain, step by step, what happens when a model "calls a tool"

## Mini-project
Combine 06 and 07: an assistant that reads a pasted job description, extracts it into a `JobPost` schema, and uses a `calculator` tool to convert the salary to monthly pay.

**Next →** [Stage 02 · RAG Applications](../02-RAG-Applications)
