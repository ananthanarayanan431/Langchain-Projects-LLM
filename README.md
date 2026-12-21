# LLM Engineering Course

A hands-on, **step-by-step course** for building LLM applications: from your first prompt to RAG, agents, MCP, evaluation, fine-tuning and a deployed capstone. Every project is runnable code with OpenAI, Claude, Gemini or free local models, using LangChain, LangGraph, LlamaIndex, CrewAI and more.

Work through the stages **in number order**. Each stage folder has its own README with learning goals, the project order, a "ready to move on" checklist and a mini-project.

---

## Quick start

The repo uses [uv](https://docs.astral.sh/uv/) to manage Python and packages. One command sets up everything; you don't need to install Python yourself.

**1. Install uv** (once)

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**2. Clone and install**

```bash
git clone https://github.com/ananthanarayanan431/llm-engineering-course.git
cd llm-engineering-course
uv sync            # installs Python 3.11 + core packages into .venv
```

**3. Add your API keys** in one place

```bash
cp .env.example .env     # then open .env and paste the keys you need
```

Every project reads its keys from this root `.env` file through its `constant.py`, so you never have to paste keys into the code. `.env` is git-ignored. **Never commit real keys.**

**4. Run a project** from inside its folder

```bash
cd 01-Foundations/02-LangChain-Workshop
uv run section1.py                    # plain Python scripts

cd 02-RAG-Applications/01-Chat-with-PDF-and-Summarize
uv run streamlit run app.py           # Streamlit apps
```

### Two kinds of project

| Label in the stage READMEs | What it means | How to run |
|---|---|---|
| **root** | Original projects (LangChain 0.3). They share the root environment. | `uv sync` once at the repo root, then `uv run …` inside the folder |
| **own** | New projects (LangChain 1.x / LangGraph). Each has its own `pyproject.toml` and offline tests. | `cd` into the folder, then `uv run 01_*.py` (uv installs automatically) and `uv run pytest` |

**Pick any model provider.** The "own" projects read `LLM_MODEL` from `.env`, for example `openai:gpt-6-luna` (default), `anthropic:claude-sonnet-5-5`, `google_genai:gemini-3.8-flash`, or `ollama:llama3.2`, which is free and runs locally (see [04-Model-Providers/04](04-Model-Providers/04-Local-Models-with-Ollama)).

### Extra packages per stage (root environment)

`uv sync` installs what stages 01–04 need. Later stages use optional extras, so you only download what you use:

| Extra | Command | Needed for |
|-------|---------|-----------|
| `llamaindex` | `uv sync --extra llamaindex` | 03 · LlamaIndex, `llamaindex.py` |
| `agents` | `uv sync --extra agents` | 05 · PandasAI, Mixture of Agents |
| `eval` | `uv sync --extra eval` | 06 · RAGAS, DeepEval |
| `apps` | `uv sync --extra apps` | 08 · FastAPI, Mesop, DeepBlue; Replicate chatbot |
| `huggingface` | `uv sync --extra huggingface` | Local Hugging Face models (PyTorch, Transformers, sentence-transformers). Large download. |
| `finetune` | `uv sync --extra finetune` | 07 · Fine-tuning (PEFT, TRL). Training needs an NVIDIA GPU. |
| `whisper` | `uv sync --extra whisper` | Whisper transcription (needs `ffmpeg` installed) |
| `deeplake` | `uv sync --extra deeplake` | 01/02 · Deep Lake vector store examples (`vector_embeddings_lang/04_deeplake_retrieval_qa.py`, `langchain101/03_deeplake_retrieval_agent.py`, `youtube_langchain/04_question_answering_with_deeplake.py`) |
| all of them | `uv sync --all-extras` | Everything |

Combine extras like this: `uv sync --extra agents --extra eval`.

### Notes

- **CrewAI Trip Planner** has its own environment because it pins an early CrewAI release: `cd 05-Agents/04-CrewAI-Trip-Planner && uv run main.py`.
- **Former notebooks:** every Jupyter notebook is now a plain `.py` script with the same name. Markdown cells became comments, and `!pip install` lines became comments at the point where they were needed. Outputs were dropped.
- **GPU scripts** (Llama 2, Mistral and Gemma fine-tuning; Llama 2 and Mistral inference) were written for Google Colab with a GPU. Run them on a GPU machine or paste them into Colab cells, and install what the commented `pip install` lines list. Some early scripts list old library versions there (for example `langchain==0.0.208`).

---

## Roadmap

| Stage | Topic | What you learn |
|-------|-------|----------------|
| [01](01-Foundations) | **Foundations** | Prompting, LangChain and LCEL, embeddings, **structured output**, **tool calling and a hand-written agent loop** |
| [02](02-RAG-Applications) | **RAG Applications** | Chat with PDFs, websites and YouTube; summarization; chatbots; a full RAG app |
| [03](03-Advanced-RAG) | **Advanced RAG** | LlamaIndex, self-query, parent-document, hybrid, compression, HyDE, RAG Fusion, **reranking and citations** |
| [04](04-Model-Providers) | **Model Providers** | Gemini and Gemma, **any provider incl. Claude**, **streaming and cost**, **local models with Ollama**, **multimodal** |
| [05](05-Agents) | **Agents** | ReAct, CrewAI, Mixture of Agents, **LangGraph**, **`create_agent` and middleware**, **memory**, **MCP**, **agentic RAG**, **multi-agent** |
| [06](06-Evaluation) | **Evaluation and Safety** | RAGAS, DeepEval, **tracing and observability**, **agent evals in CI**, **guardrails and prompt-injection defense** |
| [07](07-Fine-Tuning) | **Fine-Tuning** | OpenAI fine-tuning, LoRA/QLoRA on Llama 2, Mistral and Gemma |
| [08](08-Deployment-and-UI) | **Deployment and UI** | FastAPI, Mesop, Streamlit, and a **capstone research assistant** (streaming API + UI, Docker) |

Topics in **bold** are covered by the newer LangChain 1.x projects.

<details>
<summary><b>Full project list</b></summary>

**01 · Foundations:** [Prompt Engineering](01-Foundations/01-Prompt-Engineering) · [LangChain Workshop](01-Foundations/02-LangChain-Workshop) · [Core Concepts](01-Foundations/03-LangChain-Core-Concepts) · [LCEL](01-Foundations/04-LangChain-Expression-Language) · [Embeddings](01-Foundations/05-Embeddings-and-Similarity) · [Structured Output](01-Foundations/06-Structured-Output) · [Tool Calling & Agent Loop](01-Foundations/07-Tool-Calling-and-Agent-Loop)

**02 · RAG:** [Chat with PDF](02-RAG-Applications/01-Chat-with-PDF-and-Summarize) · [Chat with Website](02-RAG-Applications/02-Chat-with-Website) · [Chatbots](02-RAG-Applications/03-Chatbots) · [YouTube Summarizer](02-RAG-Applications/04-YouTube-Summarizer) · [YouTube Q&A](02-RAG-Applications/05-YouTube-QA-App) · [Docs Helper](02-RAG-Applications/06-LangChain-Documentation-Helper)

**03 · Advanced RAG:** [LlamaIndex](03-Advanced-RAG/01-LlamaIndex) · [Advanced RAG Techniques 1–6](03-Advanced-RAG/02-Advanced-RAG-Techniques) · [Reranking & Citations](03-Advanced-RAG/03-Reranking-and-Citations)

**04 · Model Providers:** [Gemini](04-Model-Providers/01-Google-Gemini) · [Gemma](04-Model-Providers/02-Google-Gemma) · [Any Provider, Streaming & Cost](04-Model-Providers/03-Any-Provider-Streaming-and-Cost) · [Local Models with Ollama](04-Model-Providers/04-Local-Models-with-Ollama) · [Multimodal](04-Model-Providers/05-Multimodal-Vision-and-Documents)

**05 · Agents:** [ReAct](05-Agents/01-ReAct-Agent) · [Code Interpreter](05-Agents/02-Code-Interpreter-Agent) · [PandasAI](05-Agents/03-PandasAI-Data-Analysis) · [CrewAI](05-Agents/04-CrewAI-Trip-Planner) · [Mixture of Agents](05-Agents/05-Mixture-of-Agents) · [LangGraph Fundamentals](05-Agents/06-LangGraph-Fundamentals) · [Agents & Middleware](05-Agents/07-LangChain-Agents-and-Middleware) · [Agent Memory](05-Agents/08-Agent-Memory) · [MCP Server & Client](05-Agents/09-MCP-Server-and-Client) · [Agentic RAG](05-Agents/10-Agentic-RAG) · [Multi-Agent Supervisor](05-Agents/11-Multi-Agent-Supervisor)

**06 · Evaluation:** [RAGAS](06-Evaluation/01-RAGAS) · [DeepEval](06-Evaluation/02-DeepEval) · [Tracing & Observability](06-Evaluation/03-Tracing-and-Observability) · [Agent Evals](06-Evaluation/04-Agent-Evals) · [Guardrails & Security](06-Evaluation/05-Guardrails-and-Security)

**07 · Fine-Tuning:** [OpenAI](07-Fine-Tuning/01-OpenAI-Fine-Tuning) · [Llama 2](07-Fine-Tuning/02-Llama-2-Fine-Tuning) · [Mistral](07-Fine-Tuning/03-Mistral-Fine-Tuning)

**08 · Deployment:** [FastAPI](08-Deployment-and-UI/01-FastAPI-Serving) · [Mesop](08-Deployment-and-UI/02-Mesop-Chat-UI) · [DeepBlue](08-Deployment-and-UI/03-DeepBlue-Stock-Analyst-Capstone) · [Capstone: Research Assistant](08-Deployment-and-UI/04-Capstone-Research-Assistant)

</details>

### Suggested pace
About 10–12 weeks at 6–8 hours a week: one week per stage, two weeks for Stage 05 (Agents), and a week for the capstone. In a hurry? Do 01 → 02 → 05 Part B → 06 → the capstone.

---

## Repository layout

```
01-Foundations/ … 08-Deployment-and-UI/   the course, one folder per stage
shared/llm_config/                        loads .env keys; get_chat_model(); offline test fakes
pyproject.toml, uv.lock                   root environment for the original projects
.env.example                              every API key and setting, documented
```

## License

See [LICENSE](LICENSE).
