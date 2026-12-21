"""Part 1: list the Gemini models and generate text with the Gemini SDK.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 01_generate_text.py
"""

from IPython.display import display
from IPython.display import Markdown

from common import CHAT_MODEL, genai

models = [m for m in genai.list_models()]

print(models)

# Generate Text

prompt = "Tell about deadlist Sea Monster any two and proof for existance"

model = genai.GenerativeModel(CHAT_MODEL)

response = model.generate_content(prompt)
print(response.text)
