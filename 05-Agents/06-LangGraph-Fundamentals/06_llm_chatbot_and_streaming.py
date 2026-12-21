"""Step 6: add an LLM. A chatbot node + memory per thread + streaming.

  * MessagesState : a ready-made state with `messages` and the `add_messages` reducer,
                    which appends new messages (and replaces ones with the same id).
  * Streaming modes:
      "values"   -> the full state after each step
      "updates"  -> only what each node changed
      "messages" -> LLM tokens as they are generated (for live typing in a UI)

Run:  uv run 06_llm_chatbot_and_streaming.py
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from llm_config import get_chat_model

SYSTEM = "You are a friendly tutor who explains things in two short sentences."


def build_graph(model, checkpointer=None):
    def chatbot(state: MessagesState) -> dict:
        reply = model.invoke([("system", SYSTEM), *state["messages"]])
        return {"messages": [reply]}

    g = StateGraph(MessagesState)
    g.add_node("chatbot", chatbot)
    g.add_edge(START, "chatbot")
    g.add_edge("chatbot", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def stream_tokens(app, text: str, config: dict) -> str:
    """Print tokens as they arrive; return the full reply."""
    chunks = []
    for token, _meta in app.stream({"messages": [("user", text)]}, config, stream_mode="messages"):
        if token.content:
            print(token.content, end="", flush=True)
            chunks.append(token.content)
    print()
    return "".join(chunks)


def main() -> None:
    app = build_graph(get_chat_model())
    config = {"configurable": {"thread_id": "learner-1"}}

    print("updates mode:")
    for update in app.stream({"messages": [("user", "My name is Sam. What is LangGraph?")]}, config, stream_mode="updates"):
        print("  ", {node: change["messages"][-1].content[:80] for node, change in update.items()})

    print("\nmessages mode (token streaming):")
    stream_tokens(app, "What's my name? (memory check)", config)  # remembers Sam via the thread


if __name__ == "__main__":
    main()
