"""Part 2: ask each team's batting scorecard questions with SmartDataframe.

Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python 02_batting_questions.py
"""

from common import SmartDataframe, afg_innings_df, ban_innings_df

sdf_afg_bat=SmartDataframe(afg_innings_df)

print(sdf_afg_bat.chat("Who scored a more runs?"))

print(sdf_afg_bat.chat("Who has better SR and give top 3 people"))

print(sdf_afg_bat.chat("Plot a chart of Balls"))

sdf_ban_bat=SmartDataframe(ban_innings_df)

print(sdf_ban_bat.chat("Who scored a more runs?"))

print(sdf_ban_bat.chat("Who has better SR and give top 3 people"))

print(sdf_ban_bat.chat("Plot a chart of the Balls"))
