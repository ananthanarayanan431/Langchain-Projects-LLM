"""Step 1: short-term memory = the conversation in one thread, and keeping it small.

The checkpointer (thread_id) already remembers every message in a thread. The problem is
that threads grow, and every message is re-sent to the model each turn: more cost, more
latency, and eventually a context-window overflow. Two fixes:

  * Trimming     : keep only the last N messages. Cheap, but old details are LOST.
  * Summarizing  : replace old turns with a summary. Costs one extra model call, but the
                   gist is KEPT (e.g. the user's name from turn 1).

Run:  uv run 01_short_term_memory.py
"""

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware, before_model
from langchain_core.messages import RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from llm_config import get_chat_model

KEEP_LAST = 4


@before_model
def keep_last_messages(state, runtime):
    """Trimming: before each model call, drop everything except the last KEEP_LAST messages."""
    messages = state["messages"]
    if len(messages) <= KEEP_LAST:
        return None
    recent = messages[-KEEP_LAST:]
    while recent and recent[0].type == "tool":  # never start on a tool result without its call
        recent = recent[1:]
    return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *recent]}


def build_trimming_agent(model):
    return create_agent(model, tools=[], system_prompt="You are a friendly assistant.",
                        middleware=[keep_last_messages], checkpointer=InMemorySaver())


def build_summarizing_agent(model, summary_model=None):
    return create_agent(
        model, tools=[], system_prompt="You are a friendly assistant.",
        middleware=[SummarizationMiddleware(model=summary_model or model, trigger=("messages", 6), keep=("messages", 2))],
        checkpointer=InMemorySaver(),
    )


def run_conversation(agent, turns: list[str], thread_id: str) -> list:
    config = {"configurable": {"thread_id": thread_id}}
    for text in turns:
        result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
        print(f"  you: {text}\n  bot: {result['messages'][-1].text[:100]}")
    return agent.get_state(config).values["messages"]


TURNS = [
    "Hi! My name is Meera and I'm learning about agents.",
    "What is a checkpointer, in one sentence?",
    "What is a reducer, in one sentence?",
    "What is a node, in one sentence?",
    "What's my name?",  # trimming will have forgotten; summarizing should remember
]


def main() -> None:
    model = get_chat_model()
    print("TRIMMING (keep last 4 messages):")
    kept = run_conversation(build_trimming_agent(model), TURNS, "trim")
    print(f"  -> {len(kept)} messages stored\n")
    print("SUMMARIZING (summarize after 6 messages):")
    kept = run_conversation(build_summarizing_agent(model), TURNS, "summary")
    print(f"  -> {len(kept)} messages stored; first one is now the summary:\n  {kept[0].text[:200]}")


if __name__ == "__main__":
    main()
