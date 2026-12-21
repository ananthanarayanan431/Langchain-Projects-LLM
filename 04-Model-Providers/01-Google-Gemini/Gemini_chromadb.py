"""Gemini_chromadb

Converted from the Jupyter notebook Gemini_chromadb.ipynb.
Run it from this folder (after `uv sync` at the repo root):
    uv run python "Gemini_chromadb.py"

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# [image: now.png]

# !pip install -q langchain
# !pip install -q pypdf
# !pip install -q chromadb

from langchain import PromptTemplate
from langchain.chains.question_answering import load_qa_chain
from langchain.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma

# !mkdir PDFS

loader = PyPDFDirectoryLoader("/content/PDFS")
data = loader.load_and_split()

print(data)

print(data[4].page_content)

context = "\n".join(str(p.page_content) for p in data)

print("The Total Number of words in the context: ")
print(len(context))

tect_splitter = RecursiveCharacterTextSplitter(
    chunk_size=10000,
    chunk_overlap=200
)

context = "\n\n".join(str(p.page_content) for p in data)

texts = tect_splitter.split_text(context)

print(len(texts))

print(texts[1])

# !pip install -q --upgrade google-generativeai langchain-google-genai python-dotenv

import google.generativeai as genai

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

Gemini_API = os.environ["GOOGLE_API_KEY"]

genai.configure(api_key=Gemini_API)

os.environ['GOOGLE_API_KEY']=Gemini_API

from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(model = "models/gemini-embedding-001")

vector_index = Chroma.from_texts(texts, embeddings).as_retriever()

question = "What is Artificial Intelligence?"
docs = vector_index.get_relevant_documents(question)

print(docs)

prompt_template = """
  Answer the question as detailed as possible from the provided context, make sure to provide all the details, if the answer is not in
  provided context just say, "answer is not available in the context", don't provide the wrong answer\n\n
  Context:\n {context}?\n
  Question: \n{question}\n

  Answer:
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=['context','question']
)

from langchain_google_genai import ChatGoogleGenerativeAI
model = ChatGoogleGenerativeAI(model="gemini-3.8-flash",
                             temperature=0.3)

chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)


response = chain(
    {"input_documents":docs, "question": question}
    , return_only_outputs=True)

print(response['output_text'])
