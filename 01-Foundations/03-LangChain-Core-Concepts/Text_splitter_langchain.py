"""Text_splitter_langchain

Converted from the Jupyter notebook Text_splitter_langchain.ipynb.
Run it from this folder (after `uv sync` at the repo root):
    uv run python "Text_splitter_langchain.py"

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# !pip install -q langchain==0.0.208 deeplake openai tiktoken

# pip install -q pypdf

from langchain.document_loaders import PyPDFLoader

loader = PyPDFLoader("/content/Day1.pdf")
pages = loader.load_and_split()

from langchain.text_splitter import CharacterTextSplitter

text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=20)
texts = text_splitter.split_documents(pages)

print(texts[0])

print (f"You have {len(texts)} documents")
print ("Preview:")
print (texts[0].page_content)

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

loader = PyPDFLoader("/content/Day1.pdf")
pages = loader.load_and_split()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=10,
    length_function=len,
)

docs = text_splitter.split_documents(pages)
for doc in docs:
    print(doc)

# pip install -q nltk

import nltk
nltk.download('punkt')

from langchain.text_splitter import NLTKTextSplitter

with open("/content/my_file.txt",encoding="unicode_escape") as f:
  sample_text = f.read()

text_splitter = NLTKTextSplitter(chunk_size=200)
texts = text_splitter.split_text(sample_text)
print(texts)

from langchain.text_splitter import SpacyTextSplitter

with open("/content/my_file.txt",encoding="unicode_escape") as f:
  sample_text = f.read()

text_splitter = SpacyTextSplitter(chunk_size=500, chunk_overlap=20)

texts = text_splitter.split_text(sample_text)
print(texts[0])

from langchain.text_splitter import MarkdownTextSplitter

markdown_text = """
#

# Welcome to My Blog!

## Introduction
Hello everyone! My name is **John Doe** and I am a _software developer_. I specialize in Python, Java, and JavaScript.

Here's a list of my favorite programming languages:

1. Python
2. JavaScript
3. Java

You can check out some of my projects on [GitHub](https://github.com).

## About this Blog
In this blog, I will share my journey as a software developer. I'll post tutorials, my thoughts on the latest technology trends, and occasional book reviews.

Here's a small piece of Python code to say hello:

\``` python
def say_hello(name):
    print(f"Hello, {name}!")

say_hello("John")
\```

Stay tuned for more updates!

## Contact Me
Feel free to reach out to me on [Twitter](https://twitter.com) or send me an email at johndoe@email.com.

"""

markdown_splitter = MarkdownTextSplitter(chunk_size=100, chunk_overlap=0)
docs = markdown_splitter.create_documents([markdown_text])

print(docs)

# !pip install -q tiktoken

from langchain.text_splitter import TokenTextSplitter

with open("/content/my_file.txt",encoding="unicode_escape") as f:
  sample_text = f.read()

text_splitter = TokenTextSplitter(chunk_size=100, chunk_overlap=50)


texts = text_splitter.split_text(sample_text)
print(texts[0])
