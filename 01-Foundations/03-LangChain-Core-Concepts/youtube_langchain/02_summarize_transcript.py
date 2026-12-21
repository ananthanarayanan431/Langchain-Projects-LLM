"""Summarize the transcript

Summarize the transcript: map-reduce, stuff (bullet points) and refine summarization chains over text.txt (run part 01 first).
Run it from this folder (after `uv sync` at the repo root):
    uv run python 02_summarize_transcript.py
"""

from common import llm, text_splitter

from langchain.chains import LLMChain

from langchain.chains.mapreduce import MapReduceChain
from langchain.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain

from langchain.docstore.document import Document

with open('text.txt') as f:
  text = f.read()

texts = text_splitter.split_text(text)
docs = [Document(page_content=t) for t in texts[:4]]

print(docs)

print(len(docs))

from langchain.chains.summarize import load_summarize_chain
import textwrap

chain = load_summarize_chain(llm,chain_type="map_reduce")

output_summary = chain.run(docs)
wrapped_text = textwrap.fill(output_summary,width=100)
print(wrapped_text)

print(chain.llm_chain.prompt.template)

prompt_template = """Write a concise bullet point summary of the following:


{text}


CONSCISE SUMMARY IN BULLET POINTS:"""


BULLET_POINT_PROMPT = PromptTemplate(template=prompt_template,
                        input_variables=["text"])

chain = load_summarize_chain(
    llm,
    chain_type="stuff",
    prompt=BULLET_POINT_PROMPT
)

output_summary = chain.run(docs)

wrapped_text = textwrap.fill(
    output_summary,
    width=1000,
    break_long_words=False,
    replace_whitespace=False
)

print(wrapped_text)

chain = load_summarize_chain(llm,chain_type="refine")

output_summary = chain.run(docs)

wrapped_text = textwrap.fill(output_summary,width=100)

print(wrapped_text)
