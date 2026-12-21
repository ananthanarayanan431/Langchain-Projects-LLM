"""Step 3 (optional): run the same evals as a LangSmith experiment.

LangSmith stores each run as an "experiment" so you can compare prompts or models side by
side in a UI. Needs LANGSMITH_API_KEY in the repo-root .env (free tier is enough).

Run:  uv run 03_langsmith_evaluate.py
"""

import os

import llm_config  # noqa: F401  (loads LANGSMITH_* from the repo-root .env)
from agent import build_agent
from evaluators import contains_all, contains_none, get_trajectory, load_dataset, trajectory_match
from llm_config import get_chat_model

DATASET_NAME = "support-agent-golden"


def to_examples(cases: list[dict]) -> list[dict]:
    return [{"inputs": {"question": c["question"]},
             "outputs": {k: c[k] for k in ("must_include", "expected_tools", "trajectory_mode", "reference")
                         if k in c} | {"must_not_include": c.get("must_not_include", [])}}
            for c in cases]


# LangSmith evaluators: any function taking (outputs, reference_outputs) and returning a score.
def answer_contains(outputs: dict, reference_outputs: dict) -> dict:
    ok = contains_all(outputs["answer"], reference_outputs["must_include"]) and \
        contains_none(outputs["answer"], reference_outputs["must_not_include"])
    return {"key": "answer_contains", "score": ok}


def trajectory(outputs: dict, reference_outputs: dict) -> dict:
    ok = trajectory_match(outputs["tools"], reference_outputs["expected_tools"], reference_outputs["trajectory_mode"])
    return {"key": "trajectory", "score": ok}


def main() -> None:
    if not os.environ.get("LANGSMITH_API_KEY"):
        print("Set LANGSMITH_API_KEY in the repo-root .env to run this step. Steps 1-2 need no account.")
        return
    from langsmith import Client, evaluate

    client = Client()
    if not client.has_dataset(dataset_name=DATASET_NAME):
        client.create_dataset(DATASET_NAME, description="Golden cases for the support agent")
        client.create_examples(dataset_name=DATASET_NAME, examples=to_examples(load_dataset()))

    agent = build_agent(get_chat_model())

    def target(inputs: dict) -> dict:
        messages = agent.invoke({"messages": [{"role": "user", "content": inputs["question"]}]})["messages"]
        return {"answer": messages[-1].text, "tools": get_trajectory(messages)}

    results = evaluate(target, data=DATASET_NAME, evaluators=[answer_contains, trajectory],
                       experiment_prefix="support-agent", metadata={"model": llm_config.LLM_MODEL})
    print(f"Experiment: {results.experiment_name}. Open it in LangSmith to compare runs.")


if __name__ == "__main__":
    main()
