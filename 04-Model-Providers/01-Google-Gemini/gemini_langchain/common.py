"""Shared setup for the Gemini + LangChain examples: API key, model names and the output parser."""

# [image: Blue Colourful Tutorial YouTube Thumbnail.png]

# !pip install -q langchain_experimental langchain_core
# !pip install -q google-generativeai==0.3.1
# !pip install -q google-ai-generativelanguage==0.4.0
# !pip install -q langchain-google-genai
# !pip install -q "langchain[docarray]"

# !pip show langchain langchain-core

import os
import google.generativeai as genai

from langchain.schema.output_parser import StrOutputParser

import llm_config  # loads API keys from the repo-root .env into os.environ

CHAT_MODEL = "gemini-3.8-flash"  # text and images (it replaces gemini-pro and gemini-pro-vision)
EMBEDDING_MODEL = "models/gemini-embedding-001"

genai.configure(api_key=os.environ['GOOGLE_API_KEY'])

output_parsers = StrOutputParser()
