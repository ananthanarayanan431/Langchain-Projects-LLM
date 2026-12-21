"""Part 2: your own model settings: a generation config (temperature, top_p, top_k, max tokens) and safety settings.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 02_generation_config_and_safety.py
"""

from common import CHAT_MODEL, generation_config, genai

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

model = genai.GenerativeModel(
    model_name=CHAT_MODEL,
    generation_config=generation_config,
    safety_settings=safety_settings
)

prompt_parts = [
    "Who is the current best cricket player in the world?"
]

response = model.generate_content(prompt_parts)

print(response.text)

print(response.prompt_feedback)
