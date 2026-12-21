"""youtube_langchain

Converted from the Jupyter notebook youtube_langchain.ipynb.
Run it from this folder (after `uv sync --extra whisper` at the repo root):
    uv run python "youtube_langchain.py"
"""

# !pip install -q yt_dlp deeplake langchain openai

# pip install -q openai-whisper

import os
import llm_config  # loads API keys from the repo-root .env into os.environ

import yt_dlp

def download_youtube(url):
  filename="video.mp4"
  ydl_opts = {
      'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]',
      'outtmpl': filename,
      'quiet': True,
  }

  with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    result = ydl.extract_info(url, download=True)

url = "https://www.youtube.com/watch?v=aU-8BbPRqbo"
print(download_youtube(url))

import whisper

model = whisper.load_model("base")
result = model.transcribe("video.mp4")

# !pip install -q langchain-openai langchain-community langchain-core

from langchain_openai.chat_models import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema.runnable import RunnablePassthrough

from langchain_text_splitters import RecursiveCharacterTextSplitter

content = result['text']
llm=ChatOpenAI(model="gpt-4o-mini")

from langchain.schema import Document
from langchain_community.document_loaders import TextLoader

with open('content.txt','w') as file:
  file.write(content)

loader = TextLoader('content.txt')
documents = loader.load()

# print(documents[0])
print(type(documents[0]))
print(len(documents))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)

splits = text_splitter.split_documents(documents)

print(len(splits))
print(type(splits[0]))

docs = [Document(page_content=t.page_content) for t in splits]
print(len(docs))

# # **Summarization**

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain import hub
import warnings
warnings.filterwarnings("ignore")

template = hub.pull("rlm/map-prompt")
prompt = ChatPromptTemplate.from_messages(template.messages)

chain = prompt | llm | StrOutputParser()
print(chain.invoke(docs))

print(template[0])

# # **Ask Any Question**

# !pip install -q chromadb

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings()
)

retriever = vectorstore.as_retriever()

template = """
Answer the question based only on the following context:
{context}

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

chain = (
    {'context':retriever, "question":RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

while True:
    user_input = input("User: ")
    if user_input.lower() in ["quit", "exit", "q"]:
        break
    else:
        print("Bot:", chain.invoke(user_input))
