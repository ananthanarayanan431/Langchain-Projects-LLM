"""Advanced_RAG_Part_5

Converted from the Jupyter notebook Advanced_RAG_Part_5.ipynb.
Run it from this folder (after `uv sync` at the repo root):
    uv run python "Advanced_RAG_Part_5.py"

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# !pip -q install langchain huggingface_hub openai google-search-results tiktoken chromadb lark

# !pip -q install sentence_transformers
# !pip -q install -U FlagEmbedding

# !mkdir -p Data
# !unzip -q /content/langchain_blog_posts.zip -d Data

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

# # **Hypothetical Document Embeddings (HyDE)**
#
# HyDE is a technique that uses a large language model to generate hypothetical answers, which can then be used for better retrieval in a RAG system

from langchain.llms import OpenAI
from langchain.embeddings import OpenAIEmbeddings
from langchain.chains import LLMChain, HypotheticalDocumentEmbedder
from langchain.prompts import PromptTemplate

from langchain.document_loaders import TextLoader
import langchain

llm = OpenAI()

embeddings = HypotheticalDocumentEmbedder.from_llm(llm,
                                                   OpenAIEmbeddings(),
                                                   prompt_key="web_search"
                                                   )

print(embeddings.llm_chain.prompt)

langchain.debug = True

result = embeddings.embed_query("What items does McDonalds make?")

# # **Multiple Documents / Generation**

llms = OpenAI(n=4, best_of=4)

embeddings = HypotheticalDocumentEmbedder.from_llm(
    llms,
    embeddings,
    "web_search"
)

result = embeddings.embed_query("What is McDonalds best selling item?")

# # **Own Prompt**

prompt_template = """Please answer the user's question as a single food item
Question: {question}
Answer:"""

prompt = PromptTemplate(input_variables=["question"], template=prompt_template)

llm_chain = LLMChain(llm=llm, prompt=prompt)

embeddings = HypotheticalDocumentEmbedder(
    llm_chain=llm_chain,
    base_embeddings=embeddings
)

result = embeddings.embed_query(
    "What is is McDonalds best selling item?"
)

print(result)

# # **Using HYDE**

from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma

loaders = [
    TextLoader('/content/Data/blog.langchain.dev_announcing-langsmith_.txt'),
    TextLoader('/content/Data/blog.langchain.dev_benchmarking-question-answering-over-csv-data_.txt'),
    TextLoader('/content/Data/blog.langchain.dev_chat-loaders-finetune-a-chatmodel-in-your-voice_.txt'),
]

docs = []
for l in loaders:
    docs.extend(l.load())

text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=20)

texts = text_splitter.split_documents(docs) #split_text

print(texts)

prompt_template = """Please answer the user's question as related to Large Language Models
Question: {question}
Answer:"""

prompt = PromptTemplate(input_variables=["question"], template=prompt_template)

llm_chain = LLMChain(llm=llm, prompt=prompt)

embeddings = HypotheticalDocumentEmbedder(
    llm_chain=llm_chain,
    base_embeddings=embeddings
)

docsearch = Chroma.from_documents(texts, embeddings)

query = "What are chat loaders?"
docs = docsearch.similarity_search(query)

print(docs[0].page_content)
