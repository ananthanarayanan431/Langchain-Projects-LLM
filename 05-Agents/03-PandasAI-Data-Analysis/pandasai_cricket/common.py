"""Shared setup for the PandasAI cricket walkthrough.

Holds the four scorecards (Afghanistan vs Bangladesh, T20 World Cup 2024) as
pandas DataFrames and the LLM used by the SmartDatalake parts. Every numbered
script imports from here.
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

from pandasai import SmartDataframe
from pandasai import SmartDatalake
# pandasai-openai only accepts older model names (its default, gpt-4.1-mini, shuts down on
# Jan 14, 2027), so the LLM goes through PandasAI's LiteLLM adapter, which takes any model ID.
from pandasai_litellm.litellm import LiteLLM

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


def get_llm():
    """The LLM for the SmartDatalake parts."""
    # gpt-6-luna accepts a temperature only with reasoning turned off.
    # (allowed_openai_params lets LiteLLM pass reasoning_effort through for this model.)
    llm=LiteLLM(model="gpt-6-luna", temperature=0.7, reasoning_effort="none",
                allowed_openai_params=["reasoning_effort"])
    return llm
