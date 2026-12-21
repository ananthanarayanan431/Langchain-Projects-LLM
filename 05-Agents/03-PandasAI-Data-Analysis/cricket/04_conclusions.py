"""Part 4: ask for comparisons, summaries and conclusions about both teams.

Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python 04_conclusions.py
"""

from common import data, handle_response

val=data.chat("Based on the data, tell me which team would have won the overall championship.")
print(handle_response(val))

val=data.chat("give me chart for comparison of the batting average of each indian player with the england player and for simplicity take top 11 player from each team")
print(handle_response(val))

val=data.chat("Which player has done well with both bat and ball from both the team and give me comprative study")
print(handle_response(val))

val=data.chat("Tell me about Indian team just summarizes their batting unit and bowling unit and give me a conclusion")
print(handle_response(val))

val=data.chat("Tell me about England team just summarizes their batting unit and bowling unit and give me a conclusion")
print(handle_response(val))
