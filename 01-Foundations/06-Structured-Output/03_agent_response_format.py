"""Step 3 (teaser for stage 05): structured output from an *agent*.

`create_agent(..., response_format=Schema)` lets an agent use tools first and then
return a typed object in `result["structured_response"]`. Two strategies:

  * ToolStrategy(Schema)     - the schema is offered as an extra "tool" the model calls
                               to finish. Works with any model that supports tool calling.
                               Invalid output is sent back to the model to retry.
  * ProviderStrategy(Schema) - uses the provider's native structured-output / JSON-schema
                               mode (OpenAI, Anthropic, Gemini...). Strictest guarantees,
                               but only on models that support it.
Passing the bare Schema lets LangChain pick: native if supported, otherwise tools.

Run:  uv run 03_agent_response_format.py
"""

from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import tool
from pydantic import BaseModel, Field

from llm_config import get_chat_model

FAKE_STOCK = {"widget": 12, "gadget": 0, "gizmo": 3}


@tool
def check_stock(product: str) -> int:
    """Return how many units of a product are in the warehouse."""
    return FAKE_STOCK.get(product.lower(), 0)


class StockReport(BaseModel):
    """Final answer: stock status for every product the user asked about."""

    in_stock: list[str] = Field(description="Products with at least one unit")
    out_of_stock: list[str]
    reorder_priority: Literal["low", "medium", "high"] = Field(
        description="high if anything is out of stock, medium if anything has fewer than 5 units"
    )


def build_agent(model, strategy=None):
    return create_agent(
        model,
        tools=[check_stock],
        system_prompt="Check stock with the tool for every product mentioned, then report.",
        response_format=strategy or ToolStrategy(StockReport),
    )


def stock_report(agent, question: str) -> StockReport:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["structured_response"]


def main() -> None:
    agent = build_agent(get_chat_model())
    print(stock_report(agent, "Do we have widgets, gadgets and gizmos?").model_dump_json(indent=2))


if __name__ == "__main__":
    main()
