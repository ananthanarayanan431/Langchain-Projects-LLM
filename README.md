# Langchain-Projects-LLM

Hands-on projects with Large Language Models (OpenAI GPT, Llama 2, Mistral, Gemini, Gemma and other open-source models from Hugging Face) built with LangChain, LlamaIndex, CrewAI and friends.

The repo is ordered as a **learning path**. Work through the stages in number order: each stage builds on the ideas from the one before it.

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
git clone https://github.com/ananthanarayanan431/Langchain-Projects-LLM.git
cd Langchain-Projects-LLM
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

uv run jupyter lab                    # notebooks (run from the repo root)
```

### Extra packages per stage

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
| all of them | `uv sync --all-extras` | Everything |

Combine extras like this: `uv sync --extra agents --extra eval`.

### Notes

- **CrewAI Trip Planner** has its own environment because it pins an early CrewAI release: `cd 05-Agents/04-CrewAI-Trip-Planner && uv run main.py`.
- **GPU notebooks** (Llama 2, Mistral and Gemma fine-tuning; Llama 2 and Mistral inference) were written for Google Colab with a GPU. Open them in Colab: each notebook's first cells install what it needs.
- Some early notebooks pin old library versions in their `!pip install` cells (for example `langchain==0.0.208`). They still run in Colab as written. Locally, the shared environment uses LangChain 0.3, which still supports the classic `langchain.llms` / `langchain.vectorstores` imports used throughout.

---

## Roadmap

| Stage | Topic | What you learn |
|-------|-------|----------------|
| [01](01-Foundations) | Foundations | Prompting, LangChain building blocks, LCEL, embeddings |
| [02](02-RAG-Applications) | RAG Applications | Chat with PDFs, websites and YouTube; summarization; chatbots |
| [03](03-Advanced-RAG) | Advanced RAG | LlamaIndex, self-query, parent-document, hybrid search, compression, HyDE, RAG Fusion |
| [04](04-Model-Providers) | Model Providers | Google Gemini and Gemma, multimodal input, Text-to-SQL |
| [05](05-Agents) | Agents | ReAct, tool use, code interpreter, PandasAI, CrewAI, Mixture of Agents |
| [06](06-Evaluation) | Evaluation | Measuring RAG and LLM quality with RAGAS and DeepEval |
| [07](07-Fine-Tuning) | Fine-Tuning | OpenAI fine-tuning, LoRA/QLoRA on Llama 2, Mistral, Gemma |
| [08](08-Deployment-and-UI) | Deployment & UI | Serving with FastAPI, chat UIs with Mesop, an end-to-end capstone |

---

## 01 · Foundations

Start here if you are new to LLMs or LangChain.

1. **[Prompt Engineering](01-Foundations/01-Prompt-Engineering)**: prompting basics with the OpenAI API, step-by-step reasoning, and an LLMOps PDF guide.
2. **[LangChain Workshop](01-Foundations/02-LangChain-Workshop)**: a four-part workshop. `section1` covers LLMs, prompts, chains and memory; `section2` document loaders and vector stores; `section3` LCEL and streaming; `section4` agents, tools and evaluation.
3. **[LangChain Core Concepts](01-Foundations/03-LangChain-Core-Concepts)**: prompting techniques, chain-of-thought, text splitters, embeddings, retrievers with contextual compression, and a Whisper-powered YouTube summarizer.
4. **[LangChain Expression Language (LCEL)](01-Foundations/04-LangChain-Expression-Language)**: composing chains with the `|` operator in four parts, from basic chains to RAG, tools and streaming.
5. **[Embeddings & Similarity](01-Foundations/05-Embeddings-and-Similarity)**: text embeddings, cosine similarity and a similar-words search app.

## 02 · RAG Applications

Apply what you learned to build Retrieval-Augmented Generation apps.

1. **[Chat with PDF & Summarize](02-RAG-Applications/01-Chat-with-PDF-and-Summarize)**: start with `Langchain101.ipynb` and `main.py`, then move on to the Streamlit app (`app.py`), summarization (`summarize.py`, `summary_PDF_ANY.ipynb`), Hugging Face, Google PaLM and Pinecone variants, a CSV agent and a Medium blog analyzer.
2. **[Chat with Website](02-RAG-Applications/02-Chat-with-Website)**: website Q&A with both FAISS and Chroma vector stores.
3. **[Chatbots](02-RAG-Applications/03-Chatbots)**: URL chatbot with Pinecone, a Streamlit website chatbot with memory, and a Llama 2 chatbot via Replicate.
4. **[YouTube Summarizer](02-RAG-Applications/04-YouTube-Summarizer)**: summarize YouTube transcripts and generate scripts with Streamlit.
5. **[YouTube Q&A App](02-RAG-Applications/05-YouTube-QA-App)**: question answering over a YouTube video using LCEL.
6. **[LangChain Documentation Helper](02-RAG-Applications/06-LangChain-Documentation-Helper)**: a full RAG project: ingest docs into Pinecone (`ingestion.py`), a backend chain (`backend/core.py`) and a Streamlit chat UI (`main.py`).

## 03 · Advanced RAG

1. **[LlamaIndex](03-Advanced-RAG/01-LlamaIndex)**: RAG with LlamaIndex using OpenAI and Llama 2 (uses the *Attention Is All You Need* paper as sample data).
2. **[Advanced RAG Techniques](03-Advanced-RAG/02-Advanced-RAG-Techniques)**: a six-part series, done in order:
   - Part 1: Self-query retriever
   - Part 2: Parent document retriever
   - Part 3: Hybrid search (BM25 + vector)
   - Part 4: Contextual compression retriever
   - Part 5: Hypothetical Document Embeddings (HyDE)
   - Part 6: RAG Fusion (multi-query + reciprocal rank fusion)

## 04 · Model Providers

1. **[Google Gemini](04-Model-Providers/01-Google-Gemini)**: start with `Gemini.ipynb`, then `Gemini_&_Langchain.ipynb` and `Gemini_chromadb.ipynb`. Mini-apps: a Q&A chat (`qachat.py`), multiple-PDF chat (`multiple_PDFS.py`), an ATS resume tracker (`Resume Tracking/`) and Text-to-SQL (`TextToSQL/`).
2. **[Google Gemma](04-Model-Providers/02-Google-Gemma)**: running Gemma with Hugging Face, plus a sentiment-analysis fine-tuning project.

## 05 · Agents

1. **[ReAct Agent](05-Agents/01-ReAct-Agent)**: build a ReAct agent from scratch with custom callbacks (includes the ReAct paper).
2. **[Code Interpreter Agent](05-Agents/02-Code-Interpreter-Agent)**: a Python REPL agent and a CSV agent.
3. **[PandasAI Data Analysis](05-Agents/03-PandasAI-Data-Analysis)**: talk to a cricket dataset in natural language.
4. **[CrewAI Trip Planner](05-Agents/04-CrewAI-Trip-Planner)**: a multi-agent crew with custom search and calculator tools.
5. **[Mixture of Agents](05-Agents/05-Mixture-of-Agents)**: combine several LLMs (OpenAI, Groq, Anthropic) with LlamaIndex.

## 06 · Evaluation

1. **[RAGAS](06-Evaluation/01-RAGAS)**: evaluate a LlamaIndex RAG pipeline (faithfulness, answer relevancy, context precision and so on).
2. **[DeepEval](06-Evaluation/02-DeepEval)**: unit-test LLM outputs and track them with LangChain callbacks.

## 07 · Fine-Tuning

1. **[OpenAI Fine-Tuning](07-Fine-Tuning/01-OpenAI-Fine-Tuning)**: prepare a medical reports dataset (`medical.py`), fine-tune (`fine_tuning.py`) and run inference (`main.py`).
2. **[Llama 2 Fine-Tuning](07-Fine-Tuning/02-Llama-2-Fine-Tuning)**: QLoRA fine-tuning in Colab, testing the tuned model, and Text-to-SQL with Llama 2.
3. **[Mistral Fine-Tuning](07-Fine-Tuning/03-Mistral-Fine-Tuning)**: MistralOrca 7B inference and Mistral fine-tuning with PEFT/TRL.

## 08 · Deployment & UI

1. **[FastAPI Serving](08-Deployment-and-UI/01-FastAPI-Serving)**: expose a RAG chain as a REST API.
2. **[Mesop Chat UI](08-Deployment-and-UI/02-Mesop-Chat-UI)**: a chat UI with Mesop, LangChain and Groq.
3. **[DeepBlue Stock Analyst (Capstone)](08-Deployment-and-UI/03-DeepBlue-Stock-Analyst-Capstone)**: a Streamlit app that combines RAG, live stock data and charts.

---

## Repository layout

```
01-Foundations/
02-RAG-Applications/
03-Advanced-RAG/
04-Model-Providers/
05-Agents/
06-Evaluation/
07-Fine-Tuning/
08-Deployment-and-UI/
```

Each project folder is self-contained: its scripts read data files and `constant.py` from the same folder, so run them from inside that folder.

## License

See [LICENSE](LICENSE).
