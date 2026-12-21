"""HyDE, part 4: index real documents and search them with HyDE embeddings.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 04_using_hyde.py

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# !mkdir -p Data
# !unzip -q /content/langchain_blog_posts.zip -d Data

# # **Using HYDE**

from langchain.chains import LLMChain, HypotheticalDocumentEmbedder
from langchain.prompts import PromptTemplate
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma

from common import base_embeddings, llm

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
    base_embeddings=base_embeddings
)

docsearch = Chroma.from_documents(texts, embeddings)

query = "What are chat loaders?"
docs = docsearch.similarity_search(query)

print(docs[0].page_content)
