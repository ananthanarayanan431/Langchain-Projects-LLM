"""Step 3: per-user runtime context and multi-turn conversations (threads).

  * context=UserContext(...) : per-request data (user, settings, permissions). Tools read it
    through `runtime.context` (see tools.get_weather), and the model never sees it unless you
    choose to show it. That is safer than stuffing it into the prompt.
  * checkpointer + thread_id : the agent remembers earlier turns in the same thread.

Run:  uv run 03_runtime_context_and_threads.py
"""

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from llm_config import get_chat_model
from tools import UserContext, get_weather


def build_agent(model, checkpointer=None):
    return create_agent(
        model,
        tools=[get_weather],
        system_prompt="You are a travel helper. Use the weather tool when asked about weather.",
        context_schema=UserContext,
        checkpointer=checkpointer or InMemorySaver(),
    )


def chat(agent, text: str, thread_id: str, context: UserContext) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": text}]},
                          {"configurable": {"thread_id": thread_id}}, context=context)
    return result["messages"][-1].text


def main() -> None:
    agent = build_agent(get_chat_model())
    us_user = UserContext(user_name="Jo", units="fahrenheit")
    in_user = UserContext(user_name="Anu", units="celsius")

    print("Jo :", chat(agent, "Weather in Chennai?", "jo-thread", us_user))   # °F
    print("Anu:", chat(agent, "Weather in Chennai?", "anu-thread", in_user))  # °C
    print("Jo :", chat(agent, "And which city did I just ask about?", "jo-thread", us_user))  # remembered


if __name__ == "__main__":
    main()
