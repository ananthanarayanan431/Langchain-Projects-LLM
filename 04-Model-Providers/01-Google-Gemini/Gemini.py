"""Gemini

Converted from the Jupyter notebook Gemini.ipynb.
Run it from this folder (after `uv sync` at the repo root):
    uv run python "Gemini.py"
The image examples need the pictures first: run the commented `curl` lines in a terminal.
"""

# [image: download.jpg]

# ### Google's Gemini AI now available worldwide for **developers**

# !pip install -q google-generativeai==0.3.0
# !pip install-q google-ai-generativelanguage==0.4.0

import google.generativeai as genai
import os

import llm_config  # loads API keys from the repo-root .env into os.environ

from IPython.display import display
from IPython.display import Markdown

GOOGLE_AI_STUDIO = os.environ["GOOGLE_API_KEY"]

genai.configure(api_key=GOOGLE_AI_STUDIO)

for m in genai.list_models():
  print(m.name)
  print(m.supported_generation_methods)

model = genai.GenerativeModel('gemini-pro')

# %%time
response = model.generate_content("Tell me about the India?")

print(response.text)

print(response.prompt_feedback)

# %%time
response = model.generate_content("Tell me about the IPL which is happening in India",stream=True)

for chunk in response:
  print(chunk.text)
  print("-"*80)

# own model

generation_config = {
    "temperature": 0.9,
    "top_p": 1,
    "top_k": 1,
    "max_output_tokens" : 2048,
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

model = genai.GenerativeModel(
    model_name="gemini-pro",
    generation_config=generation_config,
    safety_settings=safety_settings
)

prompt_parts = [
    "Who is the current best cricket player in the world?"
]

response = model.generate_content(prompt_parts)

print(response.text)

print(response.prompt_feedback)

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

model = genai.GenerativeModel(model_name="gemini-pro",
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

# # Gemini Pro Vision

# !curl -o Virat_kohli.jpg https://www.livemint.com/lm-img/img/2023/12/12/600x338/CRICKET-WORLDCUP-IND-AUS--600_1702375600556_1702375688912.JPG

import PIL.Image

img = PIL.Image.open('Virat_kohli.jpg')

print(img)

new_size = (200, 200)
img = img.resize(new_size)

model = genai.GenerativeModel('gemini-pro-vision')

response = model.generate_content(img)

print(response.text)

response = model.generate_content(["Give me top 10 incident happaend to him like main facts and dates:", img], stream=True)
print(response.resolve())

print(response.text)

print("Above Answers are not accurate. What?")

# !curl -o Rohit_sharma.jpg https://www.hindustantimes.com/ht-img/img/2023/12/13/550x309/FILES-CRICKET-IND-ROHIT-KOHLI-1_1702477147608_1702477194650.jpg

# !curl -o vijay.jpg https://akm-img-a-in.tosshub.com/indiatoday/images/story/202208/vijay-deverakonda_164196900796_1200x768.jpeg?VersionId=DTMZ3htiD.4HFOSxnwmVIkysxJ.YQ4or&size=690:388

img1 = PIL.Image.open("Rohit_sharma.jpg")
img2 = PIL.Image.open('vijay.jpg')

print(img1)

print(img2)

new_size = (200, 200)

resized_img1 = img1.resize(new_size)
resized_img2 = img2.resize(new_size)

response = model.generate_content([ "Give me some of the differences between these 2 planets:",resized_img2,resized_img1 ], stream=True)
print(response.resolve())

print(response.text)

print(response.prompt_feedback)

# Colab only: export the original notebook to PDF.
# !wget -nc https://raw.githubusercontent.com/brpy/colab-pdf/master/colab_pdf.py
# from colab_pdf import colab_pdf
# colab_pdf('Gemini.ipynb')
