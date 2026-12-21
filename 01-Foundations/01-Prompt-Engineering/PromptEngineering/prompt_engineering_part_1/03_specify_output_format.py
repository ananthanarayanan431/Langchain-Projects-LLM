"""Specify the output format

Specify the output format: ask for the answer as a JSON object.
Run it from this folder (after `uv sync` at the repo root):
    uv run python 03_specify_output_format.py
"""

from common import get_completion

# Specify Ouput Format

prompt = """
Your task is: given a product description, return the requested information in the section delimited by ### ###. Format the output as a JSON object.

Product Description: Introducing the Nike Air Max 270 React: a comfortable and stylish sneaker that combines two of Nike's best technologies. With a sleek black design and a unique bubble sole, these shoes are perfect for everyday wear.

###
product_name: the name of the product
product_bran: the name of the brand (if any)
###
"""

message = [
    {
        "role": "user",
        "content": prompt
    }
]

print(get_completion(message))
