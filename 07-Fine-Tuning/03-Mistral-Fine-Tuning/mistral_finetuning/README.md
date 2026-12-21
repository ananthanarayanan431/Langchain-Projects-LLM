# Fine-tune Mistral 7B for dialogue summaries

Fine-tune a 4-bit GPTQ build of Mistral 7B Instruct with LoRA on SAMSum, a dataset of chat dialogues and their summaries, then use the adapter to summarize a new dialogue.

Converted from the notebook `mistral_finetuning.ipynb`.

## Parts, in order
1. [`01_train.py`](01_train.py): format the dataset, load the quantized model, add LoRA adapters, train with TRL's `SFTTrainer`, push to the Hub.
2. [`02_inference.py`](02_inference.py): load the saved adapter and generate a summary, timing the call.

## How to run
Written for Google Colab with a GPU. Install what the commented `pip install` line in `01_train.py` lists, then run `python 01_train.py` and `python 02_inference.py`. Paths under `/content/` are Colab paths: change them to run elsewhere.
