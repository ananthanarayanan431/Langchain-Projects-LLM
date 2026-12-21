"""Gemini_&_Langchain

Converted from the Jupyter notebook Gemini_&_Langchain.ipynb.
Run it from this folder (after `uv sync` at the repo root):
    uv run python "Gemini_&_Langchain.py"
"""

# [image: Blue Colourful Tutorial YouTube Thumbnail.png]

# !pip install -q langchain_experimental langchain_core
# !pip install -q google-generativeai==0.3.1
# !pip install -q google-ai-generativelanguage==0.4.0
# !pip install -q langchain-google-genai
# !pip install -q "langchain[docarray]"

# !pip show langchain langchain-core

import os
import google.generativeai as genai

from IPython.display import display
from IPython.display import Markdown

import llm_config  # loads API keys from the repo-root .env into os.environ

genai.configure(api_key=os.environ['GOOGLE_API_KEY'])

models = [m for m in genai.list_models()]

print(models)

# Generate Text

prompt = "Tell about deadlist Sea Monster any two and proof for existance"

model = genai.GenerativeModel('gemini-pro')

response = model.generate_content(prompt)
print(response.text)

# ## Google's Gemini with Langchain

print("Basic LLM Chain")

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model="gemini-pro",
    temperature=0.7
)

result = llm.invoke("What is extact location of Titanic ship?")

print(result.content)

for chunk in llm.stream("Write a famous titanic movie song."):
  print(chunk.content)
  print("---"*100)

# # Basic Multi Chain

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser

model = ChatGoogleGenerativeAI(
    model="gemini-pro",
    temperature=0.7
)

prompt = ChatPromptTemplate.from_template(
    "Tell me a short facts about {topic} return in proper points"
)

output_parsers = StrOutputParser()

chain = prompt | model | output_parsers

print(chain.invoke({"topic":"Large Language Model"}))

# # More Complicated Chain - Mini RAG

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import DocArrayInMemorySearch

model = ChatGoogleGenerativeAI(
    model="gemini-pro",
    temperature=0.7
)

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

vectorstore = DocArrayInMemorySearch.from_texts(
    ["Gemini Pro is a Large Language Model was made by GoogleDeepMind",
     "Gemini can be either a star sign or a name of a series of language models",
     "A Language model is trained by predicting the next token",
     "LLMs can easily do a variety of NLP tasks as well as text generation"],

    embedding=embeddings
)

retriever = vectorstore.as_retriever()

print(retriever.get_relevant_documents("what is Gemini?"))

print(retriever.get_relevant_documents("what is gemini pro?"))

template = """Answer the question a a full sentence, based only on the following context:
{context}

Return you answer in three back ticks

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

from langchain.schema.runnable import RunnableMap

print(retriever.get_relevant_documents("Who made Gemini pro?"))

chain = RunnableMap({
    "context":lambda x: retriever.get_relevant_documents(x['question']),
    "question":lambda x: x['question']
}) | prompt | model | output_parsers

print(chain.invoke({'question':'Who created Gemini pro?'}))

# # PAL Chain

from langchain_experimental.pal_chain import PALChain
from langchain.chains.llm import LLMChain

model = ChatGoogleGenerativeAI(
    model="gemini-pro",
    temperature=0
)

pal_chain = PALChain.from_math_prompt(model,verbose=True)

question="There are 18 pencils in a box. If you give away 7 pencils, how many pencils are left?"

print(pal_chain.invoke(question))

question = "If you wake up at 7:00 a.m. and it takes you 1 hour and 30 minutes to get ready \
 and walk to school, at what time will you get to school?"

print(pal_chain.invoke(question))

# # Multi Modal

import requests
from IPython.display import Image

image_url = "https://akm-img-a-in.tosshub.com/indiatoday/images/story/202311/virat-kohli-had-the-belief-of-going-past-sachin-tendulkar-robin-uthappa-courtesy-ap-183615394-16x9_0.jpg?VersionId=pby0iv1p8US0htw.hqauHAl4mS4_jtvN&size=690:388"

content = requests.get(image_url).content
print(Image(content,width=650))

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model="gemini-pro-vision"
)

message = HumanMessage(
    content=[
        {
            "type":"text",
            "text":"What's in this Image and Tell about that Person",
        },
        {
            "type":"image_url",
            "image_url":image_url
        },
    ]
)

print(llm.invoke([message]))
