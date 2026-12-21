"""Part 2: merge the LoRA adapter saved by 01_train.py into the base model and push it to the Hub.

Run 01_train.py first (it saves the adapter to the `new_model` folder).
Written for Google Colab: it needs a GPU.
Paste common.py and this file into Colab cells (or upload both and run
`python 02_merge_and_push.py`), after the commented `pip install` line in common.py.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from common import model_name, new_model, device_map

base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    low_cpu_mem_usage=True,
    return_dict=True,
    torch_dtype=torch.float16,
    device_map=device_map,
)
model = PeftModel.from_pretrained(base_model, new_model)
model = model.merge_and_unload()

# Reload tokenizer to save it
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

import locale
locale.getpreferredencoding = lambda: "UTF-8"

from huggingface_hub import notebook_login

notebook_login()

model.push_to_hub("Anantha28/Llama-2-7b-chat-finetune", check_pr=True)

tokenizer.push_to_hub("Anantha28/Llama-2-7b-chat-finetune",check_pr=True)
