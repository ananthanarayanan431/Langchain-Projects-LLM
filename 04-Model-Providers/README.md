# Stage 04 · Model Providers

There is no single "best" model. This stage teaches you to work with several providers, stream responses, control cost, run models locally for free, and handle images and documents.

## Learning goals
- Use Google Gemini and Gemma, OpenAI, Anthropic Claude and local models through one interface
- Stream tokens, read token usage and estimate cost; add fallbacks and retries
- Run open models locally with Ollama (free and private)
- Send images and documents to multimodal models and extract structured data

## Projects, in order
| # | Project | You'll learn | Env |
|---|---------|--------------|-----|
| 01 | [Google Gemini](01-Google-Gemini) | Gemini API, LangChain integration, Text-to-SQL, ATS resume tracker | root |
| 02 | [Google Gemma](02-Google-Gemma) | Open Gemma models with Hugging Face, sentiment fine-tuning | Colab |
| 03 | [Any Provider: Streaming & Cost](03-Any-Provider-Streaming-and-Cost) | One API for OpenAI/Claude/Gemini/Ollama, streaming, usage and cost, fallbacks, prompt caching | own |
| 04 | [Local Models with Ollama](04-Local-Models-with-Ollama) | Local chat, local embeddings, a fully offline RAG | own |
| 05 | [Multimodal: Vision & Documents](05-Multimodal-Vision-and-Documents) | Image understanding, receipt → JSON, PDF input | own |

**Tip:** every "own" project in this repo reads `LLM_MODEL` from `.env`. Once you've finished 04, set `LLM_MODEL=ollama:llama3.2` and you can do the rest of the course for free.

## Ready to move on when you can…
- [ ] switch a project between two providers by changing configuration, not code
- [ ] estimate what 1,000 user requests will cost
- [ ] explain when a local model is the right choice, and when it isn't

**← Previous** [Stage 03](../03-Advanced-RAG) · **Next →** [Stage 05 · Agents](../05-Agents)
