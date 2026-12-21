"""Part 2: ask the DataFrame about players and team strengths.

Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python 02_player_and_team_stats.py
"""

from common import data, handle_response

value=data.chat("Tell me who is best batsman")
print(handle_response(value))

value=data.chat("Give me bar graph ploting which bowler bowled most number of over in the series")
print(handle_response(value))

val=data.chat("What is the batting average of each Indian player?")
print(handle_response(val))

val=data.chat("give me top 3 batsman based on run, average, 100s and make comparative study")
print(handle_response(val))

val=data.chat("Which team is better when it's comes to bowling unit and ignore the match count and just compare other bowling statistics")
print(handle_response(val))

val=data.chat("Give me chart between indian and england bowling team")
print(handle_response(val))
