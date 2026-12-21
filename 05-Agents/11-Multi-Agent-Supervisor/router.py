"""Router + handoffs as an explicit LangGraph graph (customer-support style).

    START ─► triage ──Command(goto=...)──► billing ─┐
                                 └────────► tech ───┤ a specialist may hand off ONCE
                                                    └──► the other specialist ─► END

* triage makes ONE structured decision (Route) and jumps there with Command(goto=...).
* Each specialist is a create_agent with its own tools. It can call `transfer_to` to hand
  the conversation to the other team; the graph (not the model) enforces MAX_HANDOFFS.
"""

from typing import Literal

from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

MAX_HANDOFFS = 1
Department = Literal["billing", "tech"]

INVOICES = {"INV-1001": "paid on 2026-11-02", "INV-1002": "overdue since 2026-12-01 (49 euros)"}
SERVICES = {"api": "operational", "dashboard": "degraded: slow page loads since 09:40 UTC"}


class Route(BaseModel):
    """Which team should handle the request."""

    department: Department = Field(description="billing for invoices, payments, refunds; tech for bugs, outages, errors")


class SupportState(MessagesState):
    department: str
    handoffs: int


@tool
def lookup_invoice(invoice_id: str) -> str:
    """Look up the status of an invoice, e.g. INV-1001."""
    return INVOICES.get(invoice_id.upper(), f"No invoice {invoice_id}")


@tool
def check_service_status(service: str) -> str:
    """Check whether a service (api or dashboard) is healthy."""
    return SERVICES.get(service.lower(), f"Unknown service {service}")


@tool
def transfer_to(department: Department, reason: str) -> str:
    """Hand the conversation to another team when the request is outside your area."""
    return f"Transferring to {department}: {reason}"


def build_router(model):
    triage = model.with_structured_output(Route)
    agents = {
        "billing": create_agent(model, [lookup_invoice, transfer_to], name="billing",
                                system_prompt="You are the billing team. Handle invoices and payments only; "
                                              "use transfer_to for technical problems."),
        "tech": create_agent(model, [check_service_status, transfer_to], name="tech",
                             system_prompt="You are technical support. Handle bugs and outages only; "
                                           "use transfer_to for billing questions."),
    }

    def triage_node(state: SupportState) -> Command[Department]:
        route = triage.invoke([("system", "Route the customer's request to the right team."),
                               *state["messages"]])
        return Command(goto=route.department, update={"department": route.department, "handoffs": 0})

    def make_specialist(name: str):
        def specialist(state: SupportState) -> Command:
            result = agents[name].invoke({"messages": state["messages"]})
            new_messages = result["messages"][len(state["messages"]):]
            transfers = [c for m in new_messages for c in (getattr(m, "tool_calls", None) or [])
                         if c["name"] == "transfer_to" and c["args"]["department"] != name]
            if transfers and state.get("handoffs", 0) < MAX_HANDOFFS:
                target = transfers[-1]["args"]["department"]
                return Command(goto=target, update={"messages": new_messages, "department": target,
                                                    "handoffs": state.get("handoffs", 0) + 1})
            return Command(goto="__end__", update={"messages": new_messages})

        return specialist

    graph = StateGraph(SupportState)
    graph.add_node("triage", triage_node, destinations=("billing", "tech"))
    graph.add_node("billing", make_specialist("billing"), destinations=("tech", "__end__"))
    graph.add_node("tech", make_specialist("tech"), destinations=("billing", "__end__"))
    graph.add_edge(START, "triage")
    return graph.compile()
