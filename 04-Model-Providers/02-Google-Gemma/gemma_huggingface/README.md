# Gemma 7B with Hugging Face

Run Google's open Gemma 7B instruction model in 4-bit with Transformers and try it on instructions, code and maths.

## Parts, in order
1. [`01_load_and_prompt_format.py`](01_load_and_prompt_format.py): the tokenizer, Gemma's chat template (`<start_of_turn>user … <end_of_turn>`) and a first answer.
2. [`02_instruction_answering.py`](02_instruction_answering.py): instructions with different system prompts and personas.
3. [`03_code_generation.py`](03_code_generation.py): complete Java and Python functions.
4. [`04_gsm8k_reasoning.py`](04_gsm8k_reasoning.py): GSM8K-style maths word problems, then two translation prompts.

`common.py` loads the model and tokenizer and defines `wrap_text()` and `generate()`, which the parts share.

## Run
It needs an NVIDIA GPU, so use Google Colab (a free T4 is enough for 4-bit Gemma 7B):
1. Run the commented `pip install` lines at the top of `common.py`.
2. Paste `common.py` into a cell and run it once to load the model.
3. Paste a numbered part into the next cell and run it.

On a local GPU machine: `uv sync --extra huggingface` at the repo root, then `uv run python 01_load_and_prompt_format.py` from this folder. Each part loads the model again.

Converted from the notebook `Gemma_+_HuggingFace.ipynb`.
