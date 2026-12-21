"""Part 1: the four scorecards as pandas DataFrames (no LLM calls).

Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python 01_scorecards.py
"""

from common import afg_innings_df, ban_innings_df, afg_bowling_data_df, ban_bowling_data_df

print(afg_innings_df)

print(ban_innings_df)

print(afg_bowling_data_df)

print(ban_bowling_data_df)
