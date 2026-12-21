"""Part 3: ask for bar and pie charts of runs and wickets.

Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python 03_charts.py
"""

from common import data, handle_response

val=data.chat("give me bar graph plotting the runs scored by each player from both the team")
print(handle_response(val))

val=data.chat("give me bar graph plotting the wickets taken by each player from both the team")
print(handle_response(val))

val=data.chat("plot a pie chart indicating the distribution of runs scored by each player to total score from Indian team")
print(handle_response(val))

val=data.chat("plot a pie chart indicating the distribution of runs scored by each player to total score from England team")
print(handle_response(val))
