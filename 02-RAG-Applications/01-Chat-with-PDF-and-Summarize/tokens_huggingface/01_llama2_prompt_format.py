"""Llama 2, part 1: build a prompt in Llama 2's chat format ([INST] … [/INST] with a <<SYS>> block).

Written for Google Colab with a GPU: paste common.py and this file into Colab cells
(common.py first) and run the commented `pip install` line in common.py first.
"""

from common import B_INST, E_INST, B_SYS, E_SYS, DEFAULT_SYSTEM_PROMPT

instruction = "Who won the T20 Cricket World Cup 2022"

SYSTEM_PROMPT=B_SYS + DEFAULT_SYSTEM_PROMPT + E_SYS

print(SYSTEM_PROMPT)

template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)
