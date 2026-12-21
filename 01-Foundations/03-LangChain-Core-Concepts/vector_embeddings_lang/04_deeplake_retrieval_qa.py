"""Deep Lake vector store

Deep Lake vector store: store embeddings and answer a question with RetrievalQA.
Run it from this folder (after `uv sync --extra deeplake` at the repo root):
    uv run python 04_deeplake_retrieval_qa.py
"""

# !pip install deeplake

import os

import llm_config  # loads API keys from the repo-root .env into os.environ


from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import DeepLake
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI  # the langchain_community class always sends temperature=0.7, which gpt-6 models reject
from langchain.chains import RetrievalQA

texts = [
    "Napoleon Bonaparte was born in 15 August 1769",
    "Louis XIV was born in 5 September 1638",
    "Lady Gaga was born in 28 March 1986",
    "Michael Jeffrey Jordan was born in 17 February 1963"
]

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
docs = text_splitter.create_documents(texts)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

my_activeloop_org_id = ""
my_activeloop_dataset_name = "langchain_course_embeddings"
dataset_path = f"hub://{my_activeloop_org_id}/{my_activeloop_dataset_name}"
db = DeepLake(dataset_path=dataset_path, embedding_function=embeddings)


print(db.add_documents(docs))

retriever = db.as_retriever()

model = ChatOpenAI(model='gpt-6-luna')

qa_chain = RetrievalQA.from_llm(model, retriever=retriever)

print(qa_chain.run("When was Michael Jordan born?"))
