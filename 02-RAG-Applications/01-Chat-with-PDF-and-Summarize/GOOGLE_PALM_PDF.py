"""GOOGLE_PALM_PDF

Converted from the Jupyter notebook GOOGLE_PALM_PDF.ipynb.
Run it from this folder (after `uv sync` at the repo root):
    uv run python "GOOGLE_PALM_PDF.py"
"""

# !pip install langchain

# !pip install pinecone-client
# !pip install pypdf

# !pip install -q google-generativeai


# Google's PaLM API was shut down; Gemini replaces it.
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.vectorstores import Pinecone
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFDirectoryLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

import pinecone
import os
import sys

# !mkdir pdfs

loader = PyPDFDirectoryLoader("pdfs")
data = loader.load()

print(data)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

text_chunks = text_splitter.split_documents(data)

print(len(text_chunks))

print(text_chunks[2])

import llm_config  # loads API keys from the repo-root .env into os.environ

embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

query_result = embedding.embed_query("Hello World")
print(len(query_result))

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY',"YOUR_PINECONE_API_KEY")
PINECONE_API_ENV = os.environ.get("PINECONE_API_ENV","gcp-starter")

pinecone.init(
    api_key=PINECONE_API_KEY,
    environment=PINECONE_API_ENV
)

index_name="anantha"

docsearch = Pinecone.from_texts([t.page_content for t in text_chunks],embedding=embedding,index_name=index_name)

#docsearch = Pinecone.from_existing_index(index_name, embeddings)

query = "What is Data Science?"

docs = docsearch.similarity_search(query,k=4)

print(docs)

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0.7)

QA = RetrievalQA.from_chain_type(llm=llm,chain_type="stuff",retriever=docsearch.as_retriever())

print(QA.run(query))

query1 = "Why we should study Data Science?"

print(QA.run(query1))

query2 = "Difference between Machine learning and Data science"

print(QA.run(query2))

while True:
  user_input = input("Input Prompt:")
  if user_input=='exit':
    print("Exit...")
    sys.exit()
  if user_input=='':
    continue

  result = QA({'query':user_input})
  print("Answer : ",{result['result']})
