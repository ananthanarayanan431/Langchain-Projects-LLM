"""Gemma, part 3: complete Java and Python functions.

Written for Google Colab with a GPU: paste common.py and this file into Colab cells
(common.py first) and run the commented `pip install` lines in common.py first.
"""

from common import generate

# # **Coding Generation part**

generate('''```Java

    private static boolean isPrime(int num) {:
   """
   Print all primes between 1 and n
   """''', system_prompt="You are a genius Java coder, please think carefully and write the following code:")

generate('''```python
def detect_prime(n):
   """
   detect if a number is a prime number or not. return True or False
   """''', system_prompt="You are a genius python coder, please think carefully and write the following code:")
