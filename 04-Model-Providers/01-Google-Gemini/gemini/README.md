# Gemini SDK basics

Call Gemini directly with the `google-generativeai` Python SDK: text, streaming, generation and safety settings, chat and images.

## Parts, in order
1. `01_text_generation.py`: list models, generate text, stream a response
2. `02_generation_config_and_safety.py`: temperature, top_p/top_k, max tokens and safety settings
3. `03_chat.py`: a multi-turn chat that keeps its history
4. `04_vision.py`: describe and compare images (download the pictures first with the commented `curl` lines)

`common.py` holds the shared setup: the API key, the model name (`gemini-3.8-flash`) and the generation config.

## Run
Put `GOOGLE_API_KEY` in the repo-root `.env`, run `uv sync` at the repo root, then from this folder:

```bash
uv run python 01_text_generation.py
```

> The `google-generativeai` SDK is no longer supported by Google. These examples still show the ideas; for new code use the `google-genai` SDK.

Converted from the notebook `Gemini.ipynb`.
