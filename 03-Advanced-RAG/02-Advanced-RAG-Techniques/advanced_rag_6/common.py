"""Shared setup for the RAG Fusion examples.

Loads API keys, defines the download/zip/wrap helpers, creates the Gemini
embeddings and chat model, and loads the FAISS index that 02_build_index.py saves.
"""

# !pip install -q langchain_experimental langchain_core google-generativeai==0.3.1 google-ai-generativelanguage==0.4.0 langchain-google-genai
# !pip install -q "langchain[docarray]"

# !pip -q install langchain huggingface_hub openai google-search-results tiktoken chromadb==0.4.3 lark

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

import requests
import zipfile
from io import BytesIO
import textwrap

def download(url,target_folder):

  if not os.path.exists(target_folder):
    os.makedirs(target_folder)

  response = requests.get(url)
  if response.status_code!=200:
    raise Exception(f"Failed to download file :{url}")

  with zipfile.ZipFile(BytesIO(response.content)) as zip_ref:
    zip_ref.extractall(target_folder)

  print(f"File extracted to {target_folder}")

def zip(folder_path,zip_file_path):
  with zipfile.ZipFile(zip_file_path,'w',zipfile.ZIP_DEFLATED) as zipf:

    for root, dirs, files in os.walk(folder_path):
      for file in files:
         relative_path = os.path.relpath(os.path.join(root, file), os.path.dirname(folder_path))
         zipf.write(os.path.join(root,file), arcname=relative_path)

  print(f"{zip_file_path} created Successfully")

def wrap_text(text, width=90):
    lines = text.split('\n')
    wrapped_lines = [textwrap.fill(line, width=width) for line in lines]
    wrapped_text = '\n'.join(wrapped_lines)

    return wrapped_text

# !pip show langchain langchain-core

import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain.vectorstores.faiss import FAISS

embeddings = GoogleGenerativeAIEmbeddings(model = "models/gemini-embedding-001")

model = ChatGoogleGenerativeAI(model="gemini-3.8-flash",temperature=0.8)


def load_retriever():
    """Load the FAISS index saved by 02_build_index.py (run that first)."""
    # allow_dangerous_deserialization: the index is a pickle you created yourself
    vectorstore = FAISS.load_local("index", embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(k=5) # can add mmr fetch_k=20, search_type="mmr"
    return retriever
