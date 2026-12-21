"""HyDE, part 2: generate several hypothetical answers and combine their embeddings.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 02_multiple_generations.py
"""

# # **Multiple Documents / Generation**

from langchain_openai import ChatOpenAI
from langchain.chains import HypotheticalDocumentEmbedder

from common import base_embeddings

# The notebook asked for n=4 / best_of=4 answers per call. Newer OpenAI models reject `n`,
# and LangChain's HyDE embedder keeps only the first generation anyway. To average several
# hypothetical answers, call embed_query a few times and average the vectors yourself.
llms = ChatOpenAI(model="gpt-6-luna")

embeddings = HypotheticalDocumentEmbedder.from_llm(
    llms,
    base_embeddings,
    "web_search"
)

result = embeddings.embed_query("What is McDonalds best selling item?")
