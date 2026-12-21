"""Step 1: a supervisor that delegates to a researcher and a writer.

Watch the trace: the supervisor's tool calls ARE the delegations. Count the model calls
at the end; multi-agent systems trade cost for focus.

Run:  uv run 01_supervisor_subagents_as_tools.py "Write a short note for a homeowner: heat pump or gas boiler?"
"""

import sys

from langchain_core.callbacks import BaseCallbackHandler

from llm_config import get_chat_model
from supervisor import build_supervisor


class CallCounter(BaseCallbackHandler):
    """Counts every LLM call made by the supervisor AND its sub-agents."""

    def __init__(self) -> None:
        self.calls = 0

    def on_chat_model_start(self, *args, **kwargs) -> None:
        self.calls += 1


def run(supervisor, request: str, callbacks=None) -> str:
    result = supervisor.invoke({"messages": [{"role": "user", "content": request}]},
                               {"callbacks": callbacks or []})
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", []) or []:
            first_arg = next(iter(call["args"].values()), "")
            print(f"  supervisor -> {call['name']}: {str(first_arg)[:80]!r}")
    return result["messages"][-1].text


def main() -> None:
    request = " ".join(sys.argv[1:]) or "Write a short note for a homeowner: should I replace my gas boiler with a heat pump?"
    counter = CallCounter()
    print("\n" + run(build_supervisor(get_chat_model()), request, [counter]))
    print(f"\nLLM calls in total: {counter.calls} (a single agent would typically need 2-4)")


if __name__ == "__main__":
    main()
