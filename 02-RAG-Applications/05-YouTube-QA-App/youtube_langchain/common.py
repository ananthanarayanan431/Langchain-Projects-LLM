"""Shared setup for the YouTube Q&A parts: download the video, transcribe it
with Whisper, and split the transcript into documents.

Both parts call load_transcript_docs(), so each one runs on its own.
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

# !pip install -q langchain-openai langchain-community langchain-core

from langchain_openai.chat_models import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema.runnable import RunnablePassthrough

from langchain_text_splitters import RecursiveCharacterTextSplitter

llm=ChatOpenAI(model="gpt-6-luna")

from langchain.schema import Document
from langchain_community.document_loaders import TextLoader


def load_transcript_docs():
  """Download the video, transcribe it and return the transcript as split documents."""
  download_youtube(url)

  import whisper

  model = whisper.load_model("base")
  result = model.transcribe("video.mp4")

  content = result['text']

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
  return docs
