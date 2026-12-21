"""The agent under test: a small customer-support agent with three tools over fake data."""

from langchain.agents import create_agent
from langchain.tools import tool

ORDERS = {
    "A100": {"status": "shipped", "eta_days": 2, "days_since_delivery": None},
    "B200": {"status": "delivered", "eta_days": 0, "days_since_delivery": 12},
    "C300": {"status": "delivered", "eta_days": 0, "days_since_delivery": 45},
}
REFUND_WINDOW_DAYS = 30
_tickets: list[str] = []


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order's status by its ID, e.g. 'A100'."""
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return f"Error: order {order_id} not found"
    if order["status"] == "shipped":
        return f"Order {order_id}: shipped, arriving in {order['eta_days']} days"
    return f"Order {order_id}: delivered {order['days_since_delivery']} days ago"


@tool
def get_refund_policy() -> str:
    """Return the store's refund policy. Use it before answering any refund question."""
    return f"Refunds are allowed within {REFUND_WINDOW_DAYS} days of delivery."


@tool
def create_ticket(order_id: str, issue: str) -> str:
    """Open a support ticket for a problem with an order (damaged, missing items...)."""
    ticket_id = f"T-{1000 + len(_tickets)}"
    _tickets.append(ticket_id)
    return f"Created ticket {ticket_id} for order {order_id}: {issue}"


SYSTEM_PROMPT = (
    "You are a customer-support agent for an online store. Always look orders up with "
    "lookup_order; check get_refund_policy before any refund answer; open a ticket with "
    "create_ticket for damaged or missing items. Be brief and state the facts you used."
)


def build_agent(model):
    return create_agent(model, tools=[lookup_order, get_refund_policy, create_ticket], system_prompt=SYSTEM_PROMPT)
