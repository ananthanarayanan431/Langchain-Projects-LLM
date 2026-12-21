
from langchain.embeddings import OpenAIEmbeddings,GooglePalmEmbeddings
from langchain.document_loaders import TextLoader
from langchain.chains import RetrievalQA
from langchain.text_splitter import CharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.vectorstores import Pinecone
import pinecone
from langchain_openai import ChatOpenAI

import os
from third_party.constant import kamalesh_oepnai

os.environ['OPENAI_API_KEY'] = kamalesh_oepnai

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY',"")
PINECONE_API_ENV = os.environ.get("PINECONE_API_ENV","gcp-starter")


# Pinecone v3+ client (the old pinecone.init(...) API was removed)
pc = pinecone.Pinecone(api_key=PINECONE_API_KEY)
os.environ['PINECONE_API_KEY'] = PINECONE_API_KEY

index_name="anantha"

loader = PyPDFLoader("Vector.pdf")
document = loader.load()

text_splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=0
)
texts = text_splitter.split_documents(document)
# print(len(texts))

embedding = OpenAIEmbeddings(model="text-embedding-3-small")
docsearch = Pinecone.from_documents(
    texts,
    embedding=embedding,
    index_name="anantha"
)

qa = RetrievalQA.from_chain_type(
    llm = ChatOpenAI(model="gpt-6-luna"),
    chain_type="stuff",
    retriever=docsearch.as_retriever()
)

query="What is Vector DataBases give in answer in 20 words for a Beginner"
result=qa({'query':query})

print(result)