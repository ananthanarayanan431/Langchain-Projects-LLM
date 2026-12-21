"""Shared setup for the Gemini SDK examples: API key, model names and the generation config.

Note: these examples use the `google-generativeai` SDK, whose support has ended.
They still show the core ideas; new code should use the `google-genai` SDK.
"""

# [image: download.jpg]

# ### Google's Gemini AI now available worldwide for **developers**

# !pip install -q google-generativeai==0.3.0
# !pip install-q google-ai-generativelanguage==0.4.0

import google.generativeai as genai
import os

import llm_config  # loads API keys from the repo-root .env into os.environ

CHAT_MODEL = "gemini-3.8-flash"  # text and images (it replaces gemini-pro and gemini-pro-vision)

GOOGLE_AI_STUDIO = os.environ["GOOGLE_API_KEY"]

genai.configure(api_key=GOOGLE_AI_STUDIO)

# own model

generation_config = {
    "temperature": 0.9,
    "top_p": 1,
    "top_k": 1,
    "max_output_tokens" : 2048,
}
