"""Part 4: ask each team's bowling scorecard questions with SmartDataframe.

Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python 04_bowling_questions.py
"""

from common import SmartDataframe, afg_bowling_data_df, ban_bowling_data_df

sdf_afg_ball=SmartDataframe(afg_bowling_data_df)

print(sdf_afg_ball.chat("Who took More number of wickets?"))

print(sdf_afg_ball.chat("Who has better Econ?"))

print(sdf_afg_ball.chat("Plot a pie chart for distribution of Run to total Runs by different Bowler"))

print(sdf_afg_ball.chat("Give me 2 best bowler based on Wickets"))

sdf_ban_ball=SmartDataframe(ban_bowling_data_df)

print(sdf_ban_ball.chat("Who took More number of wickets?"))

print(sdf_ban_ball.chat("Who has better Econ?"))

print(sdf_ban_ball.chat("Plot a pie chart for distribution of Run to total Runs by different Bowler"))

print(sdf_ban_ball.chat("Give me 2 best bowler based on Wickets"))
