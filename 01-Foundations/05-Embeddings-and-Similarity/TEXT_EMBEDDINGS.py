"""TEXT_EMBEDDINGS

Converted from the Jupyter notebook TEXT_EMBEDDINGS.ipynb.
Run it from this folder (after `uv sync` at the repo root):
    uv run python "TEXT_EMBEDDINGS.py"

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# !pip install openai langchain

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

from langchain.embeddings import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

text = "Hello world"

# !pip install -q tiktoken

text_embedding = embeddings.embed_query(text)

print(text_embedding)

print(len(text_embedding))

import pandas as pd
df = pd.read_excel("/content/data.xlsx")
print(df)

df['embedding'] = df['words'].apply(lambda x:embeddings.embed_query(x))
df.to_csv('word_embedding.csv')

new_df = pd.read_csv("/content/word_embedding.csv")
print(new_df)

text = "Artiicial Intelligence"

text_embedding = embeddings.embed_query(text)

print(len(text_embedding))
print(text_embedding)

# !pip install -q spacy scipy

# from openai.embeddings_utils import cosine_similarity -> It's Gone

from scipy.spatial.distance import cosine

df['similarity score'] = df['embedding'].apply(lambda x: cosine(x, text_embedding))

print(df.head(10))

print(df.sort_values('similarity score',ascending=False).head(10))
