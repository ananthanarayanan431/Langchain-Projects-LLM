"""Step 2: make the agent return a typed object instead of free text.

Pass a Pydantic model as `response_format`. The agent can still call tools first; when it
is done, its final answer is validated against your schema and returned in
result["structured_response"], ready for your code, database or UI.

Run:  uv run 02_structured_output.py
"""

from langchain.agents import create_agent
from pydantic import BaseModel, Field

from llm_config import get_chat_model
from tools import UserContext, get_weather


class PackingAdvice(BaseModel):
    city: str
    temperature: str = Field(description="Temperature with units, as reported by the tool")
    bring_umbrella: bool
    items: list[str] = Field(description="3-5 things to pack")


def build_agent(model):
    return create_agent(
        model,
        tools=[get_weather],
        system_prompt="Check the weather with the tool, then give packing advice.",
        response_format=PackingAdvice,
        context_schema=UserContext,
    )


def packing_advice(agent, city: str) -> PackingAdvice:
    result = agent.invoke({"messages": [{"role": "user", "content": f"I'm flying to {city} tomorrow."}]},
                          context=UserContext())
    return result["structured_response"]


def main() -> None:
    advice = packing_advice(build_agent(get_chat_model()), "London")
    print(advice.model_dump_json(indent=2))
    if advice.bring_umbrella:
        print("-> your code can branch on typed fields, no string parsing needed")


if __name__ == "__main__":
    main()
