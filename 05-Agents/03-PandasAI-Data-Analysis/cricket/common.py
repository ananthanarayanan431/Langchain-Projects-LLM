"""Shared setup for the India vs England PandasAI walkthrough.

Configures PandasAI's LLM, loads the series CSV committed next to this folder,
and defines handle_response() for text, table and chart answers.
"""

# # **India vs England in Tests: Who Dominated the Series?**

# [image: 404710.webp]

# !pip install -q pandasai pandasai-litellm

# !pip install numpy==1.26.4

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
# pandasai-openai only accepts older model names (its default, gpt-4.1-mini, shuts down on
# Jan 14, 2027), so the LLM goes through PandasAI's LiteLLM adapter, which takes any model ID.
from pandasai_litellm.litellm import LiteLLM
import pandasai as pai

import llm_config  # loads API keys from the repo-root .env into os.environ

openai_api_key = os.environ["OPENAI_API_KEY"]

llm = LiteLLM(model="gpt-6-luna", api_key=openai_api_key)

pai.config.set({"llm": llm})

from pathlib import Path

data = pai.read_csv(str(Path(__file__).parent.parent / "ind vs eng.csv"))

def handle_response(response):
    if response.type == 'chart':
        chart_path = response.value
        if os.path.exists(chart_path):
            img = mpimg.imread(chart_path)
            plt.imshow(img)
            plt.axis('off')
            plt.title("Chart Output")
            plt.show()
        else:
            print(f"Chart file not found: {chart_path}")

    elif response.type == 'dataframe':
        df = pd.DataFrame(response.value)
        print(df)

    elif response.type == 'string':
        print(response.value)

    else:
        print("Unknown response type:")
        print(response)
