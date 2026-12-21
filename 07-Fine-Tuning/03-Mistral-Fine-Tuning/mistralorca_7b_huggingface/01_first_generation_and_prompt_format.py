"""Part 1: a first generation with the raw ChatML prompt, then the prompt format MistralOrca expects.

Written for Google Colab: it needs a GPU.
Upload this folder to Colab and run `python 01_first_generation_and_prompt_format.py`, after the commented
`pip install` lines in common.py.
"""

from common import model, tokenizer, model_inputs, wrap_text

generated_ids = model.generate(**model_inputs, max_new_tokens=1000, do_sample=True)
decoded = tokenizer.batch_decode(generated_ids)
print(decoded[0])

# # **Prompt Format**

print(
    '''
    <|im_start|>system
You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!
<|im_end|>
<|im_start|>user
How are you?<|im_end|>
<|im_start|>assistant
I am doing well!<|im_end|>
<|im_start|>user
Please tell me about how mistral winds have attracted super-orcas.<|im_end|>
    '''
)

print(wrap_text("Hello I'm Anantha Narayanan Follow me on LinkedIn"))
