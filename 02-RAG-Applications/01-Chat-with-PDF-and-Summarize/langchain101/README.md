# LangChain 101

A first tour of LangChain: models, prompt templates and chains, memory, a Deep Lake retrieval agent and web-search agents.

## Parts, in order
1. `01_llms_and_chains.py`: call a chat model directly, then use a prompt template in an `LLMChain`
2. `02_conversation_memory.py`: a `ConversationChain` with `ConversationBufferMemory`
3. `03_deeplake_retrieval_agent.py`: Deep Lake vector store, `RetrievalQA`, and an agent that uses it as a tool (needs `uv sync --extra deeplake` and an Activeloop token)
4. `04_web_search_agent.py`: a ReAct agent with a DuckDuckGo search tool
5. `05_search_and_summarize_agent.py`: an agent with search and summarizer tools

`common.py` loads the API keys from the repo-root `.env` and holds the model names (`gpt-6-luna`, `text-embedding-3-small`).

## Run
From this folder, after `uv sync` at the repo root:

```bash
uv run python 01_llms_and_chains.py
```

Converted from the notebook `Langchain101.ipynb`.
