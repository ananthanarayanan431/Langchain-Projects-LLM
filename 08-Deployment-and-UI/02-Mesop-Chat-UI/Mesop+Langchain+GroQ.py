"""Mesop+Langchain+GroQ

Converted from the Jupyter notebook Mesop+Langchain+GroQ.ipynb.
Run it with: uv run python "Mesop+Langchain+GroQ.py"
"""

# !pip -q install mesop
# !pip -q install -U langchain_community langchain langchain-groq

import os
from google.colab import userdata
os.environ["GROQ_API_KEY"] = userdata.get('GROQ_API_KEY')

from langchain_core.prompts import ChatPromptTemplate
from langchain.memory import ChatMessageHistory
from langchain_groq.chat_models import ChatGroq

chat=ChatGroq(
    temperature=0,
    model="llama3-70b-8192"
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
response.content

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
