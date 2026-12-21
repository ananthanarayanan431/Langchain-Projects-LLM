# Stage 08 · Deployment & UI

Put it all together: serve your LLM app over an API, give it a UI, and ship a capstone that uses everything from the course.

## Learning goals
- Serve chains and agents with FastAPI, including **streaming** responses
- Build chat UIs (Mesop, Streamlit, plain HTML + JavaScript)
- Package an app with Docker and configure it through environment variables
- Combine RAG, agents, memory, guardrails, tracing and evals in one production-shaped app

## Projects, in order
| # | Project | You'll learn | Env |
|---|---------|--------------|-----|
| 01 | [FastAPI Serving](01-FastAPI-Serving) | Exposing a RAG chain as a REST API | root (`--extra apps`) |
| 02 | [Mesop Chat UI](02-Mesop-Chat-UI) | A chat UI with Mesop, LangChain and Groq | Colab / root |
| 03 | [DeepBlue Stock Analyst](03-DeepBlue-Stock-Analyst-Capstone) | Streamlit app: RAG + live stock data + charts | root (`--extra apps`) |
| 04 | [**Capstone: Research Assistant**](04-Capstone-Research-Assistant) | Streaming agent API + UI with RAG citations, memory, approvals, guardrails, tracing, evals and Docker | own |

## You've finished the course when you can…
- [ ] deploy the capstone with Docker and explain each part of its architecture
- [ ] extend it with a new tool, a new eval and a new guardrail, without breaking the tests

**← Previous** [Stage 07](../07-Fine-Tuning) · **Back to** [the roadmap](../README.md)
