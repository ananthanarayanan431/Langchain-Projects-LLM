"""cricket

Converted from the Jupyter notebook cricket.ipynb.
Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python "cricket.py"

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# # **India vs England in Tests: Who Dominated the Series?**

# [image: 404710.webp]

# !pip install -q pandasai pandasai-openai

# !pip install numpy==1.26.4

openai_api_key="<OPENAI-API-KEY>"

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pandasai_openai import OpenAI
import pandasai as pai

llm = OpenAI(api_token=openai_api_key)


print(pai.config.set({"llm": llm}))

from pathlib import Path

data = pai.read_csv(str(Path(__file__).parent / "ind vs eng.csv"))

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

def handle_response(response):
    if response.type == 'chart':
        chart_path = response.value
        if os.path.exists(chart_path):
            img = mpimg.imread(chart_path)
            plt.imshow(img)
            plt.axis('off')
            plt.title("Chart Output")
            plt.show()
        else:
            print(f"Chart file not found: {chart_path}")

    elif response.type == 'dataframe':
        df = pd.DataFrame(response.value)
        print(df)

    elif response.type == 'string':
        print(response.value)

    else:
        print("Unknown response type:")
        print(response)

value=pai.chat("Tell me who is best batsman",cricket_data)
print(handle_response(value))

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

val=data.chat("give me bar graph plotting the runs scored by each player from both the team")
print(handle_response(val))

val=data.chat("give me bar graph plotting the wickets taken by each player from both the team")
print(handle_response(val))

val=data.chat("plot a pie chart indicating the distribution of runs scored by each player to total score from Indian team")
print(handle_response(val))

val=data.chat("plot a pie chart indicating the distribution of runs scored by each player to total score from England team")
print(handle_response(val))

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
