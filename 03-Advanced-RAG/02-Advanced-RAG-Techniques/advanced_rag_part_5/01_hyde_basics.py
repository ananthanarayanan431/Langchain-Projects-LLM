"""HyDE, part 1: embed a hypothetical answer instead of the question.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 01_hyde_basics.py
"""

# # **Hypothetical Document Embeddings (HyDE)**
#
# HyDE is a technique that uses a large language model to generate hypothetical answers, which can then be used for better retrieval in a RAG system

from langchain.chains import LLMChain, HypotheticalDocumentEmbedder
import langchain

from common import base_embeddings, llm

embeddings = HypotheticalDocumentEmbedder.from_llm(llm,
                                                   base_embeddings,
                                                   prompt_key="web_search"
                                                   )

print(embeddings.llm_chain.prompt)

langchain.debug = True

result = embeddings.embed_query("What items does McDonalds make?")
