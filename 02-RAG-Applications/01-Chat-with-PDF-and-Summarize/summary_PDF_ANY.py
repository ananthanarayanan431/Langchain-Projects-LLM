"""summary_PDF_ANY

Converted from the Jupyter notebook summary_PDF_ANY.ipynb.
Run it with: uv run python "summary_PDF_ANY.py"
"""

# !pip install -q gradio openai pypdf tiktoken langchain

import os

openai_key=""
os.environ['OPENAI_API_KEY']= openai_key

from langchain.llms import OpenAI
from langchain.callbacks import get_openai_callback
from langchain.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

import gradio as gr
import tiktoken
import openai

# !wget https://s3.amazonaws.com/static.nomic.ai/gpt4all/2023_GPT4All_Technical_Report.pdf

loader=PyPDFLoader("/content/2023_GPT4All_Technical_Report.pdf")

docs=loader.load()

# print(docs)

text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

texts=text_splitter.split_documents(docs)

llm = OpenAI(temperature=0.5)

chain=load_summarize_chain(llm, chain_type='map_reduce', verbose=True)

chain.run(texts)

def summarize_pdf(pdf_file_path):
  loader=PyPDFLoader(pdf_file_path)
  docs=loader.load()
  text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
  texts=text_splitter.split_documents(docs)
  chain=load_summarize_chain(llm, chain_type="map_reduce")
  summary=chain.run(texts)
  return summary

input_pdf_path=gr.components.Textbox(label="Provide the PDF File Path ")
output_summary=gr.components.Textbox(label="Summary")

interface=gr.Interface(
    fn=summarize_pdf,
    inputs=input_pdf_path,
    outputs=output_summary,
    title="PDF Summarizer",
    description="Provide PDF File Path to get the Summary"
).launch(share=True,debug=False)
