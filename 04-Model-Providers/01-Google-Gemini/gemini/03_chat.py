"""Part 3: a multi-turn chat session that keeps its own history.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 03_chat.py
"""

from IPython.display import display
from IPython.display import Markdown

from common import CHAT_MODEL, generation_config, genai

# # Chat Model

genearation_config ={
    "temperature": 0.9,
    "top_p" : 1,
    "top_k" : 1,
    "max_output_tokens":2048,
}

safety_settings = [
  {
    "category": "HARM_CATEGORY_HARASSMENT",
    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
  },
  {
    "category": "HARM_CATEGORY_HATE_SPEECH",
    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
  },
  {
    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "threshold": "BLOCK_ONLY_HIGH"
  },
  {
    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
    "threshold": "BLOCK_ONLY_HIGH"
  }
]

model = genai.GenerativeModel(model_name=CHAT_MODEL,
                              generation_config=generation_config,
                              safety_settings=safety_settings)

chat = model.start_chat(history=[])

print(chat.send_message("Tell me about top ten cricketers in world for current generation players"))

print(chat.last.text)

chat.send_message("Tell me about top 3 IPL stars in india")

print(chat.last.text)

for message in chat.history:
  display(Markdown(f'**{message.role}**: {message.parts[0].text}'))

print(chat.history)
