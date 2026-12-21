"""Step 2: branching and looping. No LLM needed.

  * add_conditional_edges(node, router, [targets]) : a router function reads the state and
    returns the NAME of the next node. That is how a graph makes decisions.
  * Loops are just edges pointing backwards. Every loop needs an exit condition, and
    LangGraph adds a safety net: `recursion_limit` (max steps per run, default 25).

Example: a support-ticket router, then a "draft -> review -> revise" loop.

Run:  uv run 02_conditional_routing_and_loops.py
"""

import operator
from typing import Annotated, Literal, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

# ---------------------------------------------------------------- 1. routing
class TicketState(TypedDict):
    ticket: str
    team: str
    reply: str


def classify(state: TicketState) -> dict:
    text = state["ticket"].lower()
    if any(w in text for w in ("refund", "invoice", "charge", "payment")):
        return {"team": "billing"}
    if any(w in text for w in ("error", "crash", "bug", "login")):
        return {"team": "tech"}
    return {"team": "general"}


def route(state: TicketState) -> Literal["billing", "tech", "general"]:
    return state["team"]  # the router just returns a node name


def billing(state: TicketState) -> dict:
    return {"reply": "Billing team: we'll review the charge within 24h."}


def tech(state: TicketState) -> dict:
    return {"reply": "Tech team: please send the error message and your app version."}


def general(state: TicketState) -> dict:
    return {"reply": "Thanks for reaching out! A teammate will reply soon."}


def build_router():
    g = StateGraph(TicketState)
    g.add_node("classify", classify)
    for name, fn in (("billing", billing), ("tech", tech), ("general", general)):
        g.add_node(name, fn)
        g.add_edge(name, END)
    g.add_edge(START, "classify")
    # The list of possible targets lets LangGraph draw the graph correctly.
    g.add_conditional_edges("classify", route, ["billing", "tech", "general"])
    return g.compile()


# ---------------------------------------------------------------- 2. loops
class DraftState(TypedDict):
    draft: str
    revisions: Annotated[list[str], operator.add]


def review_score(draft: str) -> int:
    """A stand-in for an LLM judge: longer, more specific drafts score higher."""
    return min(10, len(draft.split()))


def write(state: DraftState) -> dict:
    return {"draft": "Our product is good."}


def revise(state: DraftState) -> dict:
    better = state["draft"] + " It saves teams two hours a week."
    return {"draft": better, "revisions": [f"revision {len(state['revisions']) + 1}"]}


def good_enough(state: DraftState) -> Literal["revise", "__end__"]:
    return END if review_score(state["draft"]) >= 10 else "revise"


def build_loop():
    g = StateGraph(DraftState)
    g.add_node("write", write)
    g.add_node("revise", revise)
    g.add_edge(START, "write")
    g.add_conditional_edges("write", good_enough, ["revise", END])
    g.add_conditional_edges("revise", good_enough, ["revise", END])  # edge back to itself = loop
    return g.compile()


def main() -> None:
    router = build_router()
    for ticket in ("I was charged twice", "App crashes on login", "Love the new design"):
        out = router.invoke({"ticket": ticket, "team": "", "reply": ""})
        print(f"{ticket!r:28} -> {out['team']:8} | {out['reply']}")

    loop = build_loop()
    out = loop.invoke({"draft": "", "revisions": []})
    print("\nFinal draft:", out["draft"], "| revisions:", out["revisions"])

    try:  # the same loop with a tiny step budget hits the safety net
        loop.invoke({"draft": "", "revisions": []}, {"recursion_limit": 2})
    except GraphRecursionError:
        print("recursion_limit=2 stopped the loop early (GraphRecursionError), as expected.")


if __name__ == "__main__":
    main()
