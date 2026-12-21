"""TEXT_EMBEDDINGS

Converted from the Jupyter notebook TEXT_EMBEDDINGS.ipynb.
Run it with: uv run python "TEXT_EMBEDDINGS.py"
"""

# !pip install openai langchain

import os

os.environ['OPENAI_API_KEY']="Your-Key"

from langchain.embeddings import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()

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

df.head(10)

df.sort_values('similarity score',ascending=False).head(10)
