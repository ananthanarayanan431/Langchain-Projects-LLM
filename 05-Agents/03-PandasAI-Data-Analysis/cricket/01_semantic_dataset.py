"""Part 1: describe the CSV as a PandasAI semantic dataset, then ask it a question.

Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python 01_semantic_dataset.py
"""

import pandasai as pai

from common import data, handle_response

print(data.head())

cricket = pai.create(
    path="cricket/indvseng",
    df = data,
    description="Dataset containing India and England cricket players data",
    columns = [
        {"name": "Player Name", "type": "string", "description": "Full name of the cricketer"},
        {"name": "Category", "type": "string", "description": "Role of the player (e.g., BATTER, BOWLER, ALL-ROUNDER, WICKETKEEPER-BATTER)"},
        {"name": "Team", "type": "string", "description": "Team the player belongs to (e.g., INDIA, ENGLAND)"},
        {"name": "Matches", "type": "integer", "description": "Number of matches played"},
        {"name": "Runs Scored", "type": "integer", "description": "Total runs scored by the player"},
        {"name": "Highest Score", "type": "integer", "description": "Highest individual score by the player"},
        {"name": "Batting Average", "type": "float", "description": "Average number of runs scored per dismissal"},
        {"name": "S/R", "type": "float", "description": "Batting strike rate (runs per 100 balls faced)"},
        {"name": "100s", "type": "integer", "description": "Number of centuries (scores of 100 or more)"},
        {"name": "50s", "type": "integer", "description": "Number of half-centuries (scores between 50 and 99)"},
        {"name": "4s", "type": "integer", "description": "Number of boundaries (fours) hit"},
        {"name": "6s", "type": "integer", "description": "Number of sixes hit"},
        {"name": "Overs Bowled", "type": "float", "description": "Total overs bowled by the player"},
        {"name": "Runs conceded", "type": "integer", "description": "Total runs conceded while bowling"},
        {"name": "Wickets", "type": "integer", "description": "Total number of wickets taken"},
        {"name": "Bowling Average", "type": "float", "description": "Average runs conceded per wicket taken"},
        {"name": "Economy", "type": "float", "description": "Average runs conceded per over"},
        {"name": "Best Bowling Figure", "type": "string", "description": "Best bowling performance in a match (e.g., '5/30')"},
        {"name": "4w", "type": "integer", "description": "Number of times the player took 4 wickets in an innings"},
        {"name": "5w", "type": "integer", "description": "Number of times the player took 5 wickets in an innings"}
    ]
)

cricket_data = pai.load("cricket/indvseng")

value=pai.chat("Tell me who is best batsman",cricket_data)
print(handle_response(value))
