# Fine-tune Llama 2 with QLoRA

Fine-tune `NousResearch/Llama-2-7b-chat-hf` on a 1k-example instruction dataset with QLoRA (4-bit base model + LoRA adapters), then merge the adapter and push the model to the Hugging Face Hub.

Converted from the notebook `Fine_Tune_LLAMA2.ipynb`.

## Parts, in order
1. [`01_train.py`](01_train.py): QLoRA settings, training with TRL's `SFTTrainer`, saving the adapter, a quick test generation.
2. [`02_merge_and_push.py`](02_merge_and_push.py): load the saved adapter, merge it into the base model, push model and tokenizer to the Hub.

[`common.py`](common.py) holds the settings both parts share (base model, dataset, output name, device map).

## How to run
Written for Google Colab with a GPU (a free T4 works). Upload this folder, install what the commented `pip install` line in `common.py` lists, then run `python 01_train.py` and `python 02_merge_and_push.py`.
