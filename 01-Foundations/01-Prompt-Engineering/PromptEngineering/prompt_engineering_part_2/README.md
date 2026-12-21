# Prompt Engineering, part 2

Advanced prompting techniques: few-shot, chain-of-thought, prompt chaining, ReAct agents and RAG. One runnable file per technique.

| Part | What it shows |
|------|---------------|
| [`01_few_shot_in_context_learning.py`](01_few_shot_in_context_learning.py) | Few-shot in-context learning: classify text as offensive or not from a handful of examples in the prompt. |
| [`02_chain_of_thought_and_prompt_chaining.py`](02_chain_of_thought_and_prompt_chaining.py) | Chain-of-thought prompting for movie recommendations, then prompt chaining: a second prompt extracts only the final answer from the first one's step-by-step output. |
| [`03_react_agent.py`](03_react_agent.py) | ReAct: an agent that reasons and acts with a web-search tool (SerpAPI) and a calculator. |
| [`04_rag_data_augmentation.py`](04_rag_data_augmentation.py) | RAG / data augmentation: answer a question from a downloaded text with a Chroma vector store and cited sources. |

`common.py` creates the OpenAI client and the `get_completion()` helper used by parts 01 and 02.

## Run
After `uv sync` at the repo root, put `OPENAI_API_KEY` (and `SERPAPI_API_KEY` for the ReAct part) in the repo-root `.env`, then from this folder:

```bash
uv run python 01_few_shot_in_context_learning.py
```

Converted from the notebook `prompEngineering_part_2.ipynb`.
