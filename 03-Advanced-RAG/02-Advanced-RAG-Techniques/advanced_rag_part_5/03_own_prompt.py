"""HyDE, part 3: use your own prompt to generate the hypothetical answer.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 03_own_prompt.py
"""

# # **Own Prompt**

from langchain.chains import LLMChain, HypotheticalDocumentEmbedder
from langchain.prompts import PromptTemplate

from common import base_embeddings, llm

prompt_template = """Please answer the user's question as a single food item
Question: {question}
Answer:"""

prompt = PromptTemplate(input_variables=["question"], template=prompt_template)

llm_chain = LLMChain(llm=llm, prompt=prompt)

embeddings = HypotheticalDocumentEmbedder(
    llm_chain=llm_chain,
    base_embeddings=base_embeddings
)

result = embeddings.embed_query(
    "What is is McDonalds best selling item?"
)

print(result)
