"""Shared setup for the YouTube summarizer

The chat model and text splitter used by parts 02 and 04.
Not meant to be run on its own: run the numbered files instead.
"""

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

from langchain_openai import ChatOpenAI


llm = ChatOpenAI(model="gpt-6-luna", temperature=0, reasoning_effort="none")

from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=0,
    separators=[" ",",","\n"]
)
