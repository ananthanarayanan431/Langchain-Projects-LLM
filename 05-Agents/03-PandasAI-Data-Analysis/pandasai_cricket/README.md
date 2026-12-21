# PandasAI + Cricket

Ask questions in plain English about the Afghanistan vs Bangladesh scorecards (T20 World Cup 2024) with PandasAI.

## Parts, in order

1. `01_scorecards.py` prints the four scorecards as pandas DataFrames. It makes no LLM calls.
2. `02_batting_questions.py` asks each team's batting card questions with `SmartDataframe`.
3. `03_batting_across_teams.py` compares both batting cards at once with `SmartDatalake`.
4. `04_bowling_questions.py` asks each team's bowling card questions with `SmartDataframe`.
5. `05_bowling_across_teams.py` compares both bowling attacks with `SmartDatalake`.

`common.py` holds the scorecard data and the LLM setup that the parts share.

## Run

From the repo root run `uv sync --extra agents` and put `OPENAI_API_KEY` in `.env`. Then, from this folder:

```bash
uv run python 01_scorecards.py
```

Converted from the notebook `pandasAI + Cricket.ipynb`.
