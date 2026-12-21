"""Advanced_RAG_6

Converted from the Jupyter notebook Advanced_RAG_6.ipynb.
Run it from this folder (after `uv sync` at the repo root):
    uv run python "Advanced_RAG_6.py"

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# !pip install -q langchain_experimental langchain_core google-generativeai==0.3.1 google-ai-generativelanguage==0.4.0 langchain-google-genai
# !pip install -q "langchain[docarray]"

# !pip -q install langchain huggingface_hub openai google-search-results tiktoken chromadb==0.4.3 lark

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

import os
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

url = "https://www.dropbox.com/scl/fi/av3nw07o5mo29cjokyp41/singapore_text_files_languages.zip?rlkey=xqdy5f1modtbnrzzga9024jyw&dl=1" # Ensure dl=1 for direct download

folder = "singapore_text"

download(url, folder)

# !pip show langchain langchain-core

import os
import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.schema import Document

embeddings = GoogleGenerativeAIEmbeddings(model = "models/embedding-001")

from langchain.document_loaders import DirectoryLoader
from langchain.document_loaders import TextLoader

# !pip install -q unstructured

# %%time
loader = DirectoryLoader('/content/singapore_text/Textfiles3/English/', glob="*.txt", show_progress=False)
docs = loader.load()

print(len(docs))

print(docs[0])

raw_text = ""

for i,doc in enumerate(docs):
  text = doc.page_content
  if text:
    raw_text += text

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100,
    length_function = len,
    is_separator_regex = False
)

texts = text_splitter.split_text(raw_text)

print(len(texts))

print(texts[1])

# !pip install -q hnswlib==0.7.0 chroma-hnswlib==0.7.1 chromadb==0.4.3

# !pip uninstall -q hnswlib

# !pip install -q faiss-gpu faiss-cpu

# %%time
from langchain.vectorstores.faiss import FAISS

vectorstore = FAISS.from_texts(texts,embeddings)

print(vectorstore.save_local("index"))

vectorstore = FAISS.load_local("index",embeddings)

query = "Tell me about Universal Studios Singapore?"

print(vectorstore.similarity_search(query, k=5))

retriever = vectorstore.as_retriever(k=5) # can add mmr fetch_k=20, search_type="mmr"

print(retriever.get_relevant_documents(query)[1])

from operator import itemgetter

from langchain_google_genai.chat_models import ChatGoogleGenerativeAI

from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnableLambda, RunnablePassthrough


template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

model = ChatGoogleGenerativeAI(model="gemini-pro",temperature=0.8)

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

text_reply = chain.invoke("Tell me about Universal Studio Singapore")

print(wrap_text(text_reply))

# # **With RagFusion**

from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain.schema.output_parser import StrOutputParser
from langchain.prompts import SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain.prompts import ChatMessagePromptTemplate, PromptTemplate

prompt = ChatPromptTemplate(
    input_variables=['original_query'],
    messages=[
        SystemMessagePromptTemplate(prompt=PromptTemplate(input_variables=[], template='You are a helpful assistant that generates multiple search queries based on a single input query.')),
        HumanMessagePromptTemplate(prompt=PromptTemplate(input_variables=['original_query'], template='Generate multiple search queries related to: {question} \n OUTPUT (4 queries):'))
        ]
    )

print(prompt)

generate_queries = (
    prompt
    | ChatGoogleGenerativeAI(model="gemini-pro",temperature=0.8,convert_system_message_to_human=True)
    | StrOutputParser()
    | (lambda x: x.split("\n"))
)

original_query = "universal studios Singapore"

from langchain.load import dumps, loads


def reciprocal_rank_fusion(results: list[list], k=60):
    fused_scores = {}
    for docs in results:
        # Assumes the docs are returned in sorted order of relevance
        for rank, doc in enumerate(docs):
            doc_str = dumps(doc)
            if doc_str not in fused_scores:
                fused_scores[doc_str] = 0
            previous_score = fused_scores[doc_str]
            fused_scores[doc_str] += 1 / (rank + k)

    reranked_results = [
        (loads(doc), score)
        for doc, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    ]
    return reranked_results

ragfusion_chain = generate_queries | retriever.map() | reciprocal_rank_fusion

# !pip install -q langchain

import langchain
langchain.debug = True

print(ragfusion_chain.input_schema.schema())

print(ragfusion_chain.invoke({"question": original_query}))

from langchain.schema.runnable import RunnablePassthrough
template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

full_rag_fusion_chain = (
    {
        "context": ragfusion_chain,
        "question": RunnablePassthrough()
    }
    | prompt
    | model
    | StrOutputParser()
)

print(full_rag_fusion_chain.input_schema.schema())

print(full_rag_fusion_chain.invoke({"question": "Tell me about Universal Studio Singapore?"}))
