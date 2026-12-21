"""URL_Chatbot

Converted from the Jupyter notebook URL_Chatbot.ipynb.
Written for Google Colab: it needs a GPU or Colab-only helpers.
Paste it into a Colab notebook and run the commented `pip install` lines first.
"""

# !pip -q install langchain
# !pip -q install bitsandbytes accelerate transformers
# !pip -q install datasets loralib sentencepiece
# !pip -q install pypdf
# !pip -q install sentence_transformers

# !pip -q install openai
# !pip -q install tiktoken

# !pip -q install unstructured

# !pip install tokenizers
# !pip install faiss-cpu

# !pip install xformers

# !pip install pinecone-client

from langchain.document_loaders import UnstructuredURLLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.vectorstores import FAISS
from langchain.vectorstores import Pinecone
import pinecone
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.embeddings import HuggingFaceEmbeddings
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import pipeline
from langchain import HuggingFacePipeline
from huggingface_hub import notebook_login
import textwrap
import sys
import os
import torch
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

import llm_config  # loads API keys from the repo-root .env into os.environ

URLs=[
    'https://blog.gopenai.com/paper-review-llama-2-open-foundation-and-fine-tuned-chat-models-23e539522acb',
    'https://www.mosaicml.com/blog/mpt-7b',
    'https://stability.ai/blog/stability-ai-launches-the-first-of-its-stablelm-suite-of-language-models',
    'https://lmsys.org/blog/2023-03-30-vicuna/'

]

loaders=UnstructuredURLLoader(urls=URLs)
data=loaders.load()

print(data)

print(len(data))

text_splitter=CharacterTextSplitter(separator='\n',
                                    chunk_size=1000,
                                    chunk_overlap=200)


text_chunks=text_splitter.split_documents(data)

print(len(text_chunks))

print(text_chunks[3])

embeddings=HuggingFaceEmbeddings()

query_result = embeddings.embed_query("Hello world")
print(len(query_result))

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore=FAISS.from_documents(text_chunks, embeddings)

# PINECONE_API_KEY=os.environ.get('PINECONE_API_KEY','YOUR_PINECONE_API_KEY')
# PINECONE_API_ENV=os.environ.get('PINECONE_API_ENV', 'gcp-starter')

# pinecone.init(api_key=PINECONE_API_KEY,
#               environment=PINECONE_API_ENV)

# index_name="anantha"

#vectorstore=Pinecone.from_texts([t.page_content for t in text_chunks], embeddings, index_name=index_name)

#vectorstore=Pinecone.from_documents(text_chunks, embeddings, index_name=index_name)

llm=ChatOpenAI(model="gpt-6-luna")
print(llm)

notebook_login()

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf",
                                          use_auth_token=True,)


model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-chat-hf",
                                             device_map='auto',
                                             torch_dtype=torch.float16,
                                             use_auth_token=True,
                                             load_in_8bit=True,
                                              #load_in_4bit=True
                                             )

pipe = pipeline("text-generation",
                model=model,
                tokenizer= tokenizer,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                max_new_tokens = 512,
                do_sample=True,
                top_k=30,
                num_return_sequences=1,
                eos_token_id=tokenizer.eos_token_id
                )

llm=HuggingFacePipeline(pipeline=pipe, model_kwargs={'temperature':0})

print(llm.predict("Please provide a concise summary of the Book Alchemist"))

chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=vectorstore.as_retriever())

result=chain({"question": "How good is Vicuna?"}, return_only_outputs=True)

print(result['answer'])

wrapped_text = textwrap.fill(result['answer'], width=500)

print(wrapped_text)

result=chain({"question": "How does Llama 2 outperforms other models"}, return_only_outputs=True)

print(result['answer'])

wrapped_text = textwrap.fill(result['answer'], width=500)

print(wrapped_text)

result=chain({"question": "What is is stableLM?"}, return_only_outputs=True)

print(result['answer'])

wrapped_text = textwrap.fill(result['answer'], width=500)

print(wrapped_text)

result=chain({"question": "Can you please share some details about MPT-7b Model"}, return_only_outputs=True)

print(result['answer'])

wrapped_text = textwrap.fill(result['answer'], width=100)

print(wrapped_text)

while True:
  query=input(f"Prompt: ")
  if query == 'exit':
    print('Exiting')
    sys.exit()
  if query =='':
    continue
  result=chain({'question':query})
  print(f"Answer: " +result["answer"])
