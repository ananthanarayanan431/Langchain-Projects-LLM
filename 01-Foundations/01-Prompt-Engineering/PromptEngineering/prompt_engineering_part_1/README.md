# Prompt Engineering, part 1

Five core prompting techniques with the OpenAI API, one runnable file each.

| Part | What it shows |
|------|---------------|
| [`01_be_clear_and_specific.py`](01_be_clear_and_specific.py) | Be clear and specific: a movie-recommendation system prompt, first with vague then with concrete user interests. |
| [`02_adding_delimiters.py`](02_adding_delimiters.py) | Adding delimiters: mark the input with #### so the model knows which part to act on. |
| [`03_specify_output_format.py`](03_specify_output_format.py) | Specify the output format: ask for the answer as a JSON object. |
| [`04_think_step_by_step.py`](04_think_step_by_step.py) | Think step by step: break a small arithmetic problem into steps. |
| [`05_role_playing.py`](05_role_playing.py) | Role playing: give the assistant a persona and a short conversation history. |

`common.py` creates the OpenAI client and the `get_completion()` helper the parts share.

## Run
After `uv sync` at the repo root, put `OPENAI_API_KEY` in the repo-root `.env`, then from this folder:

```bash
uv run python 01_be_clear_and_specific.py
```

Converted from the notebook `promptingEngineering_part1.ipynb`.
