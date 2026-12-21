"""Mesop+Langchain+GroQ

Converted from the Jupyter notebook Mesop+Langchain+GroQ.ipynb.
Written for Google Colab: it needs a GPU or Colab-only helpers.
Paste it into a Colab notebook and run the commented `pip install` lines first.
"""

# !pip -q install mesop
# !pip -q install -U langchain_community langchain langchain-groq

import os
import llm_config  # loads API keys from the repo-root .env into os.environ

from langchain_core.prompts import ChatPromptTemplate
from langchain.memory import ChatMessageHistory
from langchain_groq.chat_models import ChatGroq

chat=ChatGroq(
    temperature=0,
    model="openai/gpt-oss-120b"
)

system = """
You are a helpful assistant. Please, be brief and concise and to the point. Answer in as few words as \
possible but still give the user the info they are after.
Your name is Anantha and you are 28 years old"""

human = """
Use the conversation memory below to help in answer the most recent query from the user:
\n{memory}\n\n \
USER_QUERY:{text}\n\n

ASSISTANT:
"""

prompt=ChatPromptTemplate.from_messages([
    ("system", system),
    ("human", human)
])

chain=prompt | chat

response = chain.invoke({"text": "how are you today?", "memory": ""})
print(response.content)

# # **Mesop + Simple Chat**

import mesop as me
import mesop.labs as mel

me.colab_run()

@me.page(path="/chat")
def chat():
  mel.chat(transform)

def transform(prompt:str,history:list[mel.ChatMessage])->str:
  print(prompt,history)
  answer=""
  for val in history:
    answer+= f'{val.role}: {val.content}\n'
  response = chain.invoke({"text": prompt, "memory": answer})
  return response.content

me.colab_show(path="/chat")
