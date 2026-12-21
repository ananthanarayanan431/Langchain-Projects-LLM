"""MistralOrca_7B_+_HuggingFace

Converted from the Jupyter notebook MistralOrca_7B_+_HuggingFace.ipynb.
Written for Google Colab: it needs a GPU or Colab-only helpers.
Paste it into a Colab notebook and run the commented `pip install` lines first.
"""

# # **MistralOrca 7B + HuggingFace[image: noww.png]**

# !pip -q install git+https://github.com/huggingface/transformers #Install from GitHub
# !pip install -q datasets loralib sentencepiece
# !pip -q install bitsandbytes accelerate xformers einops
# !pip -q install langchain

# !nvidia-smi

import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

print(torch.set_default_device('cuda'))

model = AutoModelForCausalLM.from_pretrained("Open-Orca/Mistral-7B-OpenOrca",
                                             torch_dtype="auto")

tokenizer = AutoTokenizer.from_pretrained("Open-Orca/Mistral-7B-OpenOrca",
                                          torch_dtype="auto")

text = """<|im_start|>system\n
You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!\n
<|im_end|>\n
<|im_start|>user\n
what is the meaning of life?\n
<|im_end|>"""

encodeds = tokenizer(text, return_tensors="pt", add_special_tokens=False)

device = 'cuda'
model_inputs = encodeds.to(device)
model.to(device)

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

import textwrap

def wrap_text(text, width=90): #preserve_newlines
    # Split the input text into lines based on newline characters
    lines = text.split('\n')

    # Wrap each line individually
    wrapped_lines = [textwrap.fill(line, width=width) for line in lines]

    # Join the wrapped lines back together using newline characters
    wrapped_text = '\n'.join(wrapped_lines)

    return wrapped_text

print(wrap_text("Hello I'm Anantha Narayanan Follow me on LinkedIn"))

def generate(input_text, system_prompt="",max_length=512):
    if system_prompt != "":
        system_prompt = f"""<|im_start|> system\n{system_prompt}<|im_end|>"""
    else:
        system_prompt = ""
    prompt = f"""<|im_start|> user\n{input_text}<|im_end|>"""
    final_prompt = system_prompt + prompt
    inputs = tokenizer(final_prompt, return_tensors="pt", add_special_tokens=False)
    model_inputs = encodeds.to(device)
    model.to(device)
    outputs = model.generate(**inputs,
                             max_length=max_length,
                             temperature=0.1,
                             pad_token_id = 3200,
                             do_sample=True)
    text = tokenizer.batch_decode(outputs)[0]
    # text = text[len(final_prompt):] if text.startswith(final_prompt) else text
    text = text.replace(final_prompt, '', 1)
    wrapped_text = wrap_text(text)
    print(wrapped_text)

# # **Code Generation**

print(generate('''```HTML CSS
Write a basic HTML CSS code for basic portfolio website
   """''', system_prompt="You are a genius web developer"))

print(generate('''```python
def detect_prime(n):
   """
   detect if a number is a prime number or not. return True or False
   """''', system_prompt="You are a genius python coder"))

print(generate('''```Java
public static boolean isPrime(int n)
   """
   detect if a number is a prime number or not. return True or False
   """''', system_prompt="You are a genius Java coder"))

print(generate('Write a detailed analogy between mathematics and a lighthouse.',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512))

# %%time
print(generate('Write a detailed analogy between mathematics and a music.',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=256))

# %%time
print(generate('What is the difference between a Open source model and closed source model?',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512))

# %%time
print(generate('Write a short email to Sam Altman giving reasons to open source GPT-4',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512))

# %%time
print(generate('Write a short email to Sam Altman giving reasons to open source GPT-4',
         system_prompt="You are Anantha Narayanan a young 5 year old boy who is scared AI will end the world, write only with the language of a young child!",
         max_length=512))

# %%time
print(generate('Write a short email to Sam Altman giving reasons to open source GPT-4',
         system_prompt="You are Anantha Narayanan, the Vice president of USA, you are against regulatory capture and like to explain that!",
         max_length=512))

# %%time
print(generate('What is the capital of India?',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your short and succinct!",
         max_length=256))

print(generate('Can Geoffrey Hinton have a conversation with Sachin Tendulkar? Give the rationale before answering.',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512))

print(generate('reWrite a Titanic Movie story with Jack and Rose having Happy life after ship wreck.',
         system_prompt="You are MistralOrca, a genius story teller. Write out your with details and make it compelling!",
         max_length=1024))

# # **Chat Based model**

print(generate("""Anantha Naraya nan: I don't know why, I'm struggling to maintain focus while studying. Any suggestion? \n\n Bob:""",
         system_prompt="You are MistralOrca, a LLM that generates great conversations. continue as krithickRaghav here",
         max_length=512))

# # **Mathematics**

print(generate('Answer the following question by reasoning step by step. The cafeteria had 23 apples. If they used 20 for lunch, and bought 6 more, how many apple do they have?',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=256))

print(generate("Anantha earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512))

print(generate("A deep-sea monster rises from the waters once every hundred years to feast on a ship and sate its hunger. Over three hundred years, it has consumed 847 people. Ships have been built larger over time, so each new ship has twice as many people as the last ship. How many people were on the ship the monster ate in the first hundred years?",
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=1024))
