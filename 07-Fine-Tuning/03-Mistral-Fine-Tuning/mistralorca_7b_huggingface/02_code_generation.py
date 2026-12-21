"""Part 2: code generation (HTML/CSS, Python, Java) with a system prompt.

Written for Google Colab: it needs a GPU.
Upload this folder to Colab and run `python 02_code_generation.py`, after the commented
`pip install` lines in common.py.
"""

from common import generate

# # **Code Generation**

generate('''```HTML CSS
Write a basic HTML CSS code for basic portfolio website
   """''', system_prompt="You are a genius web developer")

generate('''```python
def detect_prime(n):
   """
   detect if a number is a prime number or not. return True or False
   """''', system_prompt="You are a genius python coder")

generate('''```Java
public static boolean isPrime(int n)
   """
   detect if a number is a prime number or not. return True or False
   """''', system_prompt="You are a genius Java coder")
