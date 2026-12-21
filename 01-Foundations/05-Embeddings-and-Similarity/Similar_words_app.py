"""Similar_words_app

Converted from the Jupyter notebook Similar_words_app.ipynb.
Run it with: uv run python "Similar_words_app.py"
"""

# !pip install -q langchain openai tiktoken faiss-cpu

import os

os.environ['OPENAI_API_KEY']=""

from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS

# !pip install -q langchain-openai

embeddings = OpenAIEmbeddings()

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
