# India vs England: Who Dominated the Series?

Analyse the India vs England Test series stats (`../ind vs eng.csv`) by asking PandasAI questions in plain English. Answers come back as text, tables or charts.

## Parts, in order

1. `01_semantic_dataset.py` describes the CSV as a PandasAI semantic dataset (column names, types and meanings), loads it and asks one question.
2. `02_player_and_team_stats.py` asks about the best batsman, batting averages, top batsmen and each team's bowling unit.
3. `03_charts.py` asks for bar and pie charts of runs and wickets.
4. `04_conclusions.py` asks for comparisons, all-rounders, team summaries and who would have won.

`common.py` configures the LLM, loads the CSV and defines `handle_response()`, which prints text and tables and shows charts.

## Run

From the repo root run `uv sync --extra agents` and put `OPENAI_API_KEY` in `.env`. Then, from this folder:

```bash
uv run python 01_semantic_dataset.py
```

Converted from the notebook `cricket.ipynb`.
