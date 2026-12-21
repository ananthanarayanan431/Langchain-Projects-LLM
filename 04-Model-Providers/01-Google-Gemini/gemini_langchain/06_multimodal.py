"""Part 6: multimodal: ask Gemini about an image from a URL.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 06_multimodal.py
"""

from common import CHAT_MODEL

# # Multi Modal

import requests
from IPython.display import Image

image_url = "https://akm-img-a-in.tosshub.com/indiatoday/images/story/202311/virat-kohli-had-the-belief-of-going-past-sachin-tendulkar-robin-uthappa-courtesy-ap-183615394-16x9_0.jpg?VersionId=pby0iv1p8US0htw.hqauHAl4mS4_jtvN&size=690:388"

content = requests.get(image_url).content
print(Image(content,width=650))

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model=CHAT_MODEL  # was "gemini-pro-vision"; current Gemini models read images directly
)

message = HumanMessage(
    content=[
        {
            "type":"text",
            "text":"What's in this Image and Tell about that Person",
        },
        {
            "type":"image_url",
            "image_url":image_url
        },
    ]
)

print(llm.invoke([message]))
