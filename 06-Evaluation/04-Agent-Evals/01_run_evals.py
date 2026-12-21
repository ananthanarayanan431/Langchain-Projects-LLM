"""Step 1: run the golden dataset through the agent and score answers + trajectories.

Run:  uv run 01_run_evals.py            # live model from LLM_MODEL in the root .env
      uv run 01_run_evals.py --record   # ...and save the model's turns as the new cassette
"""

import sys

import cassette
from agent import build_agent
from evaluators import load_dataset, pass_rate, run_case, score_case
from llm_config import get_chat_model


def run_suite(agent_for_case, cases) -> tuple[list[dict], dict[str, list[dict]]]:
    """agent_for_case(case) -> agent. Returns scored results and the model turns per case."""
    results, recordings = [], {}
    for case in cases:
        messages = run_case(agent_for_case(case), case)
        recordings[case["id"]] = cassette.to_turns(messages)
        results.append(score_case(case, messages))
    return results, recordings


def print_results(results: list[dict]) -> None:
    def mark(ok: bool) -> str:
        return "✓" if ok else "✗"

    print(f"{'case':18} {'pass':5} {'answer':7} {'avoids':7} {'path':5}  tools")
    for r in results:
        c = r["checks"]
        print(f"{r['id']:18} {mark(r['passed']):5} {mark(c['answer_contains']):7} "
              f"{mark(c['answer_avoids']):7} {mark(c['trajectory']):5}  {r['tools']}")
    print(f"\nPass rate: {pass_rate(results):.0%}")


def main() -> None:
    agent = build_agent(get_chat_model())
    results, recordings = run_suite(lambda case: agent, load_dataset())
    print_results(results)
    if "--record" in sys.argv:
        cassette.save(recordings)
        print(f"Saved {len(recordings)} recordings to {cassette.CASSETTE}")


if __name__ == "__main__":
    main()
