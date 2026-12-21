"""Step 2: LLM-as-judge, with calibration against human labels.

String checks can't tell whether "It's on its way, 2 more days" is correct. A judge model
with a rubric can, but judges have biases: they prefer longer answers (verbosity bias), the
first option shown (position bias) and text from their own model family (self-preference).
So before trusting a judge, measure how often it agrees with humans on labelled examples.

Run:  uv run 02_llm_as_judge.py
"""

import json
from pathlib import Path

from evaluators import judge_passes, llm_judge
from llm_config import get_chat_model

CALIBRATION = Path("golden/judge_calibration.jsonl")


def calibrate(judge_model, rows: list[dict]) -> dict:
    """Agreement between the judge's pass/fail and the human label on each row."""
    agree, details = 0, []
    for row in rows:
        score = llm_judge(judge_model, row["question"], row["answer"], row["reference"])
        verdict = judge_passes(score)
        agree += verdict == row["human_pass"]
        details.append({"id": row["id"], "human": row["human_pass"], "judge": verdict,
                        "correctness": score.correctness, "grounded": score.grounded,
                        "reasoning": score.reasoning})
    return {"agreement": agree / len(rows), "details": details}


def main() -> None:
    rows = [json.loads(line) for line in CALIBRATION.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = calibrate(get_chat_model(), rows)
    for d in report["details"]:
        flag = "" if d["human"] == d["judge"] else "   <-- disagrees with human"
        print(f"{d['id']:24} human={d['human']!s:5} judge={d['judge']!s:5} "
              f"correctness={d['correctness']} grounded={d['grounded']}{flag}")
    print(f"\nJudge-human agreement: {report['agreement']:.0%} "
          "(aim for >= 80% before using the judge as a gate)")


if __name__ == "__main__":
    main()
