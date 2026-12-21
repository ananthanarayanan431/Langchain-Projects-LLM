"""Similar_words_app

Converted from the Jupyter notebook Similar_words_app.ipynb.
Run it from this folder (after `uv sync` at the repo root):
    uv run python "Similar_words_app.py"

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# !pip install -q langchain openai tiktoken faiss-cpu

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS

# !pip install -q langchain-openai

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

from langchain.document_loaders.csv_loader import  CSVLoader

loader = CSVLoader(
    file_path="/content/myData.csv",
    csv_args={
        'delimiter':',',
        'quotechar': '"',
        'fieldnames':['words']
    }
)

data = loader.load()

print(data)

db = FAISS.from_documents(data,embeddings)

user=input("Enter a word ")

while user.lower()!='quit':
  docs = db.similarity_search(user)
  print(docs[0].page_content.split(':')[1])
  print(docs[1].page_content.split(':')[1])
  user=input("Enter a word ")
