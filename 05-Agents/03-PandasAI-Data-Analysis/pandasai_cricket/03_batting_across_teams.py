"""Part 3: compare both batting cards at once with SmartDatalake.

Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python 03_batting_across_teams.py
"""

from common import SmartDatalake, get_llm, afg_innings_df, ban_innings_df

llm = get_llm()

#To work with two DataFrame at a time

batting=SmartDatalake([afg_innings_df, ban_innings_df],config={"llm": llm})

print(batting.chat("Give me top 3 batmans based on Run"))

print(batting.chat("Give me top 3 batmans based on SR"))

print(batting.chat("Who played most number of Balls?"))

print(batting.chat("Give me 3 Batsman who played most number of Balls"))

print(batting.chat("Give me the best Batsman based on Run and SR"))

print(batting.chat("Drive a conclusion based on Batsman Run from both the team"))
