"""Step 1: trace an agent to a local JSONL file, no account needed.

Run:  uv run 01_local_jsonl_tracer.py   then   uv run report.py traces/trace.jsonl
"""

from agent import build_agent
from llm_config import get_chat_model
from local_tracer import JsonlTracer
from report import load, print_report, summarise

QUESTIONS = [
    "How much warmer is Chennai than London?",
    "What's the weather in Atlantis?",  # unknown city -> the tool raises, and the trace records the error
]


def run(model, questions=QUESTIONS, path="traces/trace.jsonl") -> JsonlTracer:
    tracer = JsonlTracer(path)
    agent = build_agent(model)
    for q in questions:
        result = agent.invoke({"messages": [{"role": "user", "content": q}]}, config={"callbacks": [tracer]})
        print(f"Q: {q}\nA: {result['messages'][-1].text}\n")
    return tracer


def main() -> None:
    tracer = run(get_chat_model())
    print_report(summarise(load(tracer.path)))


if __name__ == "__main__":
    main()
