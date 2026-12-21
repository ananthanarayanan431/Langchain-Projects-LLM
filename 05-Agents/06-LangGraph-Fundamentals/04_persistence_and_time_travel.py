"""Step 4: checkpoints, threads and time travel. No LLM needed.

Compile a graph with a *checkpointer* and LangGraph saves the state after EVERY step.
  * thread_id     : each conversation/run gets its own thread; calling again continues it.
  * get_state     : the latest snapshot of a thread (values + which node runs next).
  * get_state_history : every snapshot, newest first. That's your audit log.
  * Time travel   : invoke(None, old_snapshot.config) replays from that point;
                    update_state(old_config, values) FORKS a new branch with edited state.
InMemorySaver forgets everything when the process exits; in production use a database
checkpointer (SQLite / Postgres) with exactly the same code.

Run:  uv run 04_persistence_and_time_travel.py
"""

import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


class CartState(TypedDict):
    items: Annotated[list[str], operator.add]
    total: float


PRICES = {"apple": 0.5, "bread": 2.0, "milk": 1.2, "coffee": 6.0}


def add_item(state: CartState) -> dict:
    """Recompute the total from all items (including those from previous turns)."""
    return {"total": round(sum(PRICES.get(i, 0) for i in state["items"]), 2)}


def build_graph(checkpointer=None):
    g = StateGraph(CartState)
    g.add_node("add_item", add_item)
    g.add_edge(START, "add_item")
    g.add_edge("add_item", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def main() -> None:
    app = build_graph()
    alice = {"configurable": {"thread_id": "alice"}}
    bob = {"configurable": {"thread_id": "bob"}}

    # Same thread = state carries over between calls (the `items` reducer appends).
    app.invoke({"items": ["apple"]}, alice)
    app.invoke({"items": ["bread"]}, alice)
    app.invoke({"items": ["coffee"]}, alice)
    app.invoke({"items": ["milk"]}, bob)  # a different thread is completely separate

    print("alice:", app.get_state(alice).values)
    print("bob:  ", app.get_state(bob).values)

    print("\nalice's history (newest first):")
    history = list(app.get_state_history(alice))
    for snap in history:
        print(f"  step {snap.metadata.get('step'):>2} | next={snap.next} | {snap.values}")

    # Time travel: find the snapshot right after "bread" was added and fork from there.
    after_bread = next(s for s in history if s.values.get("items") == ["apple", "bread"] and not s.next)
    forked = app.update_state(after_bread.config, {"items": ["milk"]}, as_node="add_item")
    print("\nForked branch from the 'bread' checkpoint and added milk instead of coffee:")
    print("  ", app.get_state(forked).values, "(total not recomputed: update_state skips nodes)")
    print("Latest alice state is now the fork:", app.get_state(alice).values["items"])


if __name__ == "__main__":
    main()
