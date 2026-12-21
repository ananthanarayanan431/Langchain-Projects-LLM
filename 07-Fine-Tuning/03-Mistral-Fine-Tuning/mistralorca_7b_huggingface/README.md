# MistralOrca 7B with Hugging Face Transformers

Run the open MistralOrca 7B model locally on a GPU and try it on code, writing, chat and math prompts using its ChatML prompt format.

Converted from the notebook `MistralOrca_7B_+_HuggingFace.ipynb`.

## Parts, in order
1. [`01_first_generation_and_prompt_format.py`](01_first_generation_and_prompt_format.py): a first generation and the ChatML prompt format.
2. [`02_code_generation.py`](02_code_generation.py): HTML/CSS, Python and Java code.
3. [`03_writing_and_reasoning.py`](03_writing_and_reasoning.py): analogies, persona emails, short answers, a story.
4. [`04_chat.py`](04_chat.py): continuing a conversation.
5. [`05_mathematics.py`](05_mathematics.py): step-by-step word problems.

[`common.py`](common.py) loads the model and defines `wrap_text()` and `generate()`, which every part uses.

## How to run
Written for Google Colab with a GPU. Upload this folder, install what the commented `pip install` lines in `common.py` list, then run any part, for example `python 02_code_generation.py`.
