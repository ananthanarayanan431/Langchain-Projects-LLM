"""Shared settings for the Llama 2 QLoRA fine-tuning parts.

Converted from the Jupyter notebook Fine_Tune_LLAMA2.ipynb.
Imported by 01_train.py and 02_merge_and_push.py.
"""

# !pip install -q accelerate==0.21.0 peft==0.4.0 bitsandbytes==0.40.2 transformers==4.31.0 trl==0.4.7

# The model that you want to train from the Hugging Face hub
model_name = "NousResearch/Llama-2-7b-chat-hf"

# The instruction dataset to use
dataset_name = "mlabonne/guanaco-llama2-1k"

# Fine-tuned model name
new_model = "Llama-2-7b-chat-finetune"

# Load the entire model on the GPU 0
device_map = {"": 0}
