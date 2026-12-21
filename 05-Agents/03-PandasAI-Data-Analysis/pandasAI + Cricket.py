"""pandasAI + Cricket

Converted from the Jupyter notebook pandasAI + Cricket.ipynb.
Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python "pandasAI + Cricket.py"
"""

# # PandasAI + Cricket

# !pip install -q pandasai

import os
import pandas as pd

import llm_config  # loads API keys from the repo-root .env into os.environ

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
print(warnings.filterwarnings('ignore'))

afg_innings_data={
    "Batsman":["Rahmanullah Gurbaz","Ibrahim Zadran","Azmatullah Omarzai","Gulbadin Naib","Mohammad Nabi","Karim Janat","Rashid Khan (c)"],
    "Dismissal":["c Soumya Sarkar b Rishad Hossain","c Tanzim Hasan Sakib b Rishad Hossain","c Litton Das b Mustafizur","c Soumya Sarkar b Rishad Hossain","c Shanto b Taskin Ahmed","Not Out","Not Out"],
    "Run":[43,18,10,4,1,7,19],
    "Balls":[55,29,12,3,5,6,10],
    "4s": [3, 1, 0, 1, 0, 1, 0],
    "6s": [1, 0, 0, 1, 0, 0, 3],
    "SR": [78.18, 78.18, 83.33, 133.33, 20.00, 116.67, 190.00]
}

afg_innings_df=pd.DataFrame(afg_innings_data,index=[1,2,3,4,5,6,7])
print(afg_innings_df)

ban_innings_data={
    "Batsman":["Litton Das (wk)","Tanzid Hasan","Najmul Hossain Shanto (c)","Shakib Al Hasan","Soumya Sarkar","Towhid Hridoy","Mahmudullah","Rishad Hossain","Tanzim Hasan Sakib","Taskin Ahmed","Mustafizur Rahman"],
    "Dismissal":["Not Out","lbw b Fazalhaq Farooqi","c Nabi b Naveen-ul-Haq","c and b Naveen-ul-Haq","b Rashid Khan","c Ibrahim Zadran b Rashid Khan","c (sub)Mohammad Ishaq b Rashid Khan","b Rashid Khan","c Nabi b Gulbadin","b Naveen-ul-Haq","lbw b Naveen-ul-Haq"],
    "Run":[54,0,5,0,10,14,6,0,3,2,0],
    "Balls":[49,3,5,1,10,9,9,1,10,9,1],
    "4s": [5, 0, 1, 0, 1, 2, 1, 0, 0, 0, 0],
    "6s": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "SR": [110.20, 0.00, 100.00, 0.00, 100.00, 155.56, 66.67, 0.00, 30.00, 22.22, 0.00]
}
ban_innings_df=pd.DataFrame(ban_innings_data,index=[1,2,3,4,5,6,7,8,9,10,11])
print(ban_innings_df)

afg_bowling_data={
    "Bowler":["Naveen-ul-Haq","Fazalhaq Farooqi","Mohammad Nabi","Rashid Khan (c)","Noor Ahmad","Gulbadin Naib"],
    "Overs":[3.5,2,2,4,4,2],
    "Maidens":[0,0,0,0,0,0],
    "Runs":[26,15,15,23,13,5],
    "Wickets":[4,1,0,4,0,1],
    "Econ":[6.80,7.50,7.50,5.80,3.20,2.50],
    "0s":[12,3,5,9,18,7],
    "4s":[3,1,2,2,2,0],
    "6s":[1,0,0,0,0,0],
    "WD":[0,2,0,1,0,0],
    "NB":[0,0,0,0,0,0],
}

afg_bowling_data_df=pd.DataFrame(afg_bowling_data,index=[1,2,3,4,5,6])
print(afg_bowling_data_df)

ban_bowling_data={
    "Bowler":["Tanzim Hasan Sakib","Taskin Ahmed","Shakib Al Hasan","Mustafizur Rahman","Rishad Hossain"],
    "Maidens":[0,1,0,0,0],
    "Runs":[36,12,19,17,26],
    "Wickets":[0,1,0,1,3],
    "Econ":[9.00,3.00,4.75,4.25,6.50],
    "0s":[9,19,11,14,13],
    "4s":[1,0,0,2,3],
    "6s":[2,1,1,0,0],
    "WD":[1,0,0,0,1],
    "NB":[0,0,0,0,0],
}

ban_bowling_data_df=pd.DataFrame(ban_bowling_data,index=[1,2,3,4,5])
print(ban_bowling_data_df)

from pandasai import SmartDataframe

sdf_afg_bat=SmartDataframe(afg_innings_df)

print(sdf_afg_bat.chat("Who scored a more runs?"))

print(sdf_afg_bat.chat("Who has better SR and give top 3 people"))

print(sdf_afg_bat.chat("Plot a chart of Balls"))

sdf_ban_bat=SmartDataframe(ban_innings_df)

print(sdf_ban_bat.chat("Who scored a more runs?"))

print(sdf_ban_bat.chat("Who has better SR and give top 3 people"))

print(sdf_ban_bat.chat("Plot a chart of the Balls"))

from pandasai import SmartDatalake
from pandasai.llm import OpenAI


llm=OpenAI(temperature=0.7)

#To work with two DataFrame at a time

batting=SmartDatalake([afg_innings_df, ban_innings_df],config={"llm": llm})

print(batting.chat("Give me top 3 batmans based on Run"))

print(batting.chat("Give me top 3 batmans based on SR"))

print(batting.chat("Who played most number of Balls?"))

print(batting.chat("Give me 3 Batsman who played most number of Balls"))

print(batting.chat("Give me the best Batsman based on Run and SR"))

print(batting.chat("Drive a conclusion based on Batsman Run from both the team"))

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

bowling=SmartDatalake([afg_bowling_data_df, ban_bowling_data_df],config={"llm": llm})

print(bowling.chat("Give me top 3 Bowler based on Wickets"))

print(bowling.chat("Give me top 3 Bowler based on Econ"))

print(bowling.chat("Drive a conclusion based on Bowler from both the team"))

print(bowling.chat("Give me the best Bowler based on Econ and Wickets"))
