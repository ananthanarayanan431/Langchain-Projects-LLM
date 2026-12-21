"""Part 1: list the models, generate text and stream a response with the Gemini SDK.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 01_text_generation.py
"""

from common import CHAT_MODEL, genai

for m in genai.list_models():
  print(m.name)
  print(m.supported_generation_methods)

model = genai.GenerativeModel(CHAT_MODEL)

# %%time
response = model.generate_content("Tell me about the India?")

print(response.text)

print(response.prompt_feedback)

# %%time
response = model.generate_content("Tell me about the IPL which is happening in India",stream=True)

for chunk in response:
  print(chunk.text)
  print("-"*80)
