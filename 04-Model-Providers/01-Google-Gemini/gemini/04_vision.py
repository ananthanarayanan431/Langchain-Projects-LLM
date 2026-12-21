"""Part 4: send images to Gemini: describe one picture, then compare two.

Download the pictures first: run the commented `curl` lines below in a terminal, in this folder.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 04_vision.py
"""

from common import CHAT_MODEL, genai

# # Gemini Pro Vision

# !curl -o Virat_kohli.jpg https://www.livemint.com/lm-img/img/2023/12/12/600x338/CRICKET-WORLDCUP-IND-AUS--600_1702375600556_1702375688912.JPG

import PIL.Image

img = PIL.Image.open('Virat_kohli.jpg')

print(img)

new_size = (200, 200)
img = img.resize(new_size)

model = genai.GenerativeModel(CHAT_MODEL)  # was 'gemini-pro-vision'; current Gemini models read images directly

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
