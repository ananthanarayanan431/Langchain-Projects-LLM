"""Tokens_Huggingface

Converted from the Jupyter notebook Tokens_Huggingface.ipynb.
Written for Google Colab: it needs a GPU or Colab-only helpers.
Paste it into a Colab notebook and run the commented `pip install` lines first.
"""

# !pip install -q transformers einops accelerate langchain bitsandbytes

from huggingface_hub import notebook_login

notebook_login()

import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from langchain import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf",
                                          use_auth_token=True)

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-chat-hf",
                                             device_map='auto',
                                             torch_dtype=torch.float16,
                                             use_auth_token=True)

pipeline=transformers.pipeline("text-generation",
                               model=model,
                               tokenizer=tokenizer,
                               torch_dtype=torch.bfloat16,
                               device_map="auto",
                               max_new_tokens=512,
                               min_new_tokens=-1,
                               temperature=0.75,
                               do_sample=True,
                               top_k=30,
                               num_return_sequences=1,
                               eos_token_id=tokenizer.eos_token_id)

# !nvidia-smi

llm=HuggingFacePipeline(pipeline=pipeline, model_kwargs={'temperature':0})

B_INST, E_INST= "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<<SYS>>\n\n"

DEFAULT_SYSTEM_PROMPT="""\
You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.

If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.
"""

instruction = "Who won the T20 Cricket World Cup 2022"

SYSTEM_PROMPT=B_SYS + DEFAULT_SYSTEM_PROMPT + E_SYS

print(SYSTEM_PROMPT)

template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

instruction = "Convert the following text from English to Tamil: \n\n{text}"

SYSTEM_PROMPT=B_SYS+DEFAULT_SYSTEM_PROMPT+E_SYS

template=B_INST+SYSTEM_PROMPT+instruction+E_INST

print(template)

prompt=PromptTemplate(input_variables=["text"], template=template)

text ="How are you"

LLM_Chain=LLMChain(llm=llm, prompt=prompt)

print(LLM_Chain.run(text))

instruction = "Convert the following text from English to Hindi: \n\n{text}"

CUSTOM_SYSTEM_PROMPT="You are an advanced assistant that excels at translation."

SYSTEM_PROMPT=B_SYS+CUSTOM_SYSTEM_PROMPT+E_SYS

print(SYSTEM_PROMPT)

template=B_INST+SYSTEM_PROMPT+instruction+E_INST

print(template)

prompt=PromptTemplate(input_variables=["text"], template=template)

text ="How are you"

LLM_Chain=LLMChain(llm=llm, prompt=prompt)

output = LLM_Chain.run(text)

print(output)

import textwrap
wrapped_text = textwrap.fill(output, width=100)
print(wrapped_text +'\n\n')

instruction = "Summarize the following text for me : {text}"

SYSTEM_PROMPT = B_SYS + DEFAULT_SYSTEM_PROMPT + E_SYS

print(SYSTEM_PROMPT)

template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

text = """
Consistency is what separates those who succeed from those who don't..

Here's a Four-pillar approach to help you stay consistent and achieve your goals:


1) Set clear goals: Setting clear goals is a crucial step in achieving success and personal growth.

2) Build constructive habits: Building habits takes time and consistency. Start Small i.e. begin with a simple, manageable habit that you can easily incorporate into your daily routine.

3) Staying accountable: Accountability can help you stay focused and motivated on your goals, increasing the likelihood of achieving them. Whether it's through setting milestones, tracking progress, or sharing your goals with someone, accountability can be a powerful tool for success.

4) Clarity in one's purpose: Having clarity in one's purpose can provide direction, motivation, and a sense of fulfillment in life. It helps you make informed decisions and stay focused on what truly matters to you.
"""

prompt=PromptTemplate(input_variables=["text"],
                      template=template)

LLM_Chain = LLMChain(prompt=prompt, llm=llm)

print(template)

print(LLM_Chain.run(text))

instruction = "Summarize the following text for me : \n\n{text}"
Custom_SYSTEM_PROMPT = "You are an expert in summarizing and expressing key ideas succintly"
SYSTEM_PROMPT = B_SYS + Custom_SYSTEM_PROMPT + E_SYS
template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

prompt=PromptTemplate(input_variables=["text"],
                      template=template)

LLM_Chain = LLMChain(prompt=prompt, llm=llm)

output = LLM_Chain.run(text)

print(output)

import textwrap
wrapped_text = textwrap.fill(output, width=100)
print(wrapped_text +'\n\n')

instruction = "Please provide the summary of the following book {book_name}\n"

B_INST, E_INST= "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<<SYS>>\n\n"

DEFAULT_SYSTEM_PROMPT="""\
You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.

If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.
"""

SYSTEM_PROMPT=B_SYS + DEFAULT_SYSTEM_PROMPT + E_SYS

print(SYSTEM_PROMPT)

template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

prompt = PromptTemplate(input_variables={'book_name'}, template=template)

LLM_Chain = LLMChain(llm=llm, prompt=prompt)

print(LLM_Chain.run("Atomic Habits"))

instruction = "Please provide the summary as bullet points for this book {book_name}. Each bullet point should appear in a new line"

#instruction = "Please provide the summary of the following book {book_name}"

B_INST, E_INST= "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<<SYS>>\n\n"

CUSTOM_SYSTEM_PROMPT="""\
You are an expert in Summarizing the text and extracting key information from it
"""

SYSTEM_PROMPT=B_SYS + CUSTOM_SYSTEM_PROMPT + E_SYS

template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

prompt = PromptTemplate(input_variables={'book_name'}, template=template)

LLM_Chain = LLMChain(llm=llm, prompt=prompt)

print(LLM_Chain.run("Rework"))

output = LLM_Chain.run("Rework")

import textwrap
wrapped_text = textwrap.fill(output, width=100)
output = wrapped_text +'\n\n'
print(output.strip().split("*"))

from langchain.memory import ConversationBufferMemory

instruction = "Chat History:\n\n{chat_history} \n User:\n {user_input}"

Custom_SYSTEM_PROMPT = """You are a helpful assistant, you always only answer for the assistant then you stop. read the chat history to get context"""

SYSTEM_PROMPT=B_SYS + Custom_SYSTEM_PROMPT + E_SYS

print(SYSTEM_PROMPT)

template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

prompt=PromptTemplate(input_variables=["chat_history", "user_input"], template=template)

memory=ConversationBufferMemory(memory_key="chat_history")

chain=LLMChain(llm=llm, prompt=prompt, memory=memory, verbose=True)

print(chain.run(user_input="Hello"))

print(chain.run(user_input="How is the weather today in South India"))

print(chain.run(user_input="If today is Saturday What number day of the week is that"))

print(chain.run(user_input="Which day of the week is tomorrow"))

print(chain.run(user_input="My name is Anantha Narayanan please remember"))

print(chain.run(user_input="Can you tell me the meaning of my name Anantha Narayanan"))
