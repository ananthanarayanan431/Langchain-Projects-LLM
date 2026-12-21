"""Gemma, part 1: the tokenizer, Gemma's chat template and a first generation.

Written for Google Colab with a GPU: paste common.py and this file into Colab cells
(common.py first) and run the commented `pip install` lines in common.py first.
"""

from common import model, tokenizer

print(tokenizer.vocab_size)

chat = [
    { "role": "user", "content": "What is the difference between LLaMAs, Alpacas, and Vicunas" },
]

prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

print(prompt)

inputs = tokenizer.encode(prompt, add_special_tokens=True, return_tensors="pt")

outputs = model.generate(input_ids=inputs.to(model.device),
                         max_new_tokens=512)

text = tokenizer.decode(outputs[0],skip_special_tokens=True, clean_up_tokenization_spaces=True)

print(text)  # was display(Markdown(...)), which only renders in a notebook

chat = [
    { "role": "user", "content": "What is the difference between LLaMAs, Alpacas, and Vicunas" },
]

prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
print(prompt)

print(prompt)

print("""

Prompt Format

<start_of_turn>user
What is the difference between LLaMAs, Alpacas, and Vicunas<end_of_turn>
<start_of_turn>model
""")
