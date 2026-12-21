"""Part 5: compare both bowling attacks at once with SmartDatalake.

Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python 05_bowling_across_teams.py
"""

from common import SmartDatalake, get_llm, afg_bowling_data_df, ban_bowling_data_df

llm = get_llm()

bowling=SmartDatalake([afg_bowling_data_df, ban_bowling_data_df],config={"llm": llm})

print(bowling.chat("Give me top 3 Bowler based on Wickets"))

print(bowling.chat("Give me top 3 Bowler based on Econ"))

print(bowling.chat("Drive a conclusion based on Bowler from both the team"))

print(bowling.chat("Give me the best Bowler based on Econ and Wickets"))
