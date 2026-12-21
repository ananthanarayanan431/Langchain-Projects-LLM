"""HuggingFace_PDFS

Converted from the Jupyter notebook HuggingFace_PDFS.ipynb.
Written for Google Colab: it needs a GPU or Colab-only helpers.
Paste it into a Colab notebook and run the commented `pip install` lines first.
"""

# !pip install langchain
# !pip install pinecone-client
# !pip install sentence_transformers
# !pip install pdf2image
# !pip install pypdf
# !pip install xformers
# !pip install bitsandbytes accelerate transformers

from langchain.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Pinecone
import pinecone

from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import pipeline

import os
import sys

from langchain import HuggingFacePipeline, PromptTemplate
from langchain.chains import RetrievalQA

# !mkdir pdfs

loader = PyPDFDirectoryLoader("pdfs")
data = loader.load()

print(data)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=20
)

docs = text_splitter.split_documents(data)

print(len(docs))

print(docs[0])

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

query = embeddings.embed_query("Hello World")

print("Length",len(query))

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY','YOUR_PINECONE_API_KEY')
PINECONE_API_ENV = os.environ.get('PINECONE_API_ENV','gcp-starter')

pinecone.init(
    api_key=PINECONE_API_KEY,
    environment=PINECONE_API_ENV
)

index_name = "anantha"

docsearch = Pinecone.from_texts([t.page_content for t in docs],embeddings,index_name=index_name)

#docsearch = Pinecone.from_existing_index(index_name, embeddings)
#if you have already have an index

query = "What is Data Science?"

docs = docsearch.similarity_search(query,k=4)

print(docs)

from huggingface_hub import notebook_login
import torch

notebook_login()

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf",
                                          use_auth_token=True)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-chat-hf",
    device_map="auto",
    torch_dtype=torch.float16,
    use_auth_token=True,
    load_in_8bit=True
)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    max_new_tokens=512,
    do_sample=True,
    top_k=30,
    num_return_sequences=1,
    eos_token_id=tokenizer.eos_token_id
)

llm = HuggingFacePipeline(
    pipeline=pipe,
    model_kwargs={'temperature':0.1}
)

SYSTEM_PROMPT = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer."""

B_INST, E_INST = "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"

SYSTEM_PROMPT = B_SYS + SYSTEM_PROMPT + E_SYS

print(SYSTEM_PROMPT)

instruction = """
{context}

Question: {question}
"""

template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

prompt = PromptTemplate(
    template=template,
    input_variables=['context','question']
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=docsearch.as_retriever(search_kwargs={'k':2}),
    return_source_documents=True,
    chain_type_kwargs={'prompt':prompt}
)

result = qa_chain("What is Data Science?")

print(result['result'])

while True:
    user_input=input(f"prompt:")
    if user_input=='exit':
        print('Exiting')
        sys.exit()
    if user_input=='':
        continue
    result=qa_chain({'query':user_input})
    print(f"Answer:{result['result']}")
