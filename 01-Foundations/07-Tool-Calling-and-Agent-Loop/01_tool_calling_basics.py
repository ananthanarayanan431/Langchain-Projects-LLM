"""Step 1: how function (tool) calling really works.

You will see that:
  1. The model never runs your code. It replies with a *request*: tool name + JSON args.
  2. YOUR program runs the tool and sends the result back as a ToolMessage.
  3. The model then writes the final answer using that result.

Run:  uv run 01_tool_calling_basics.py
"""

import json

from langchain_core.messages import HumanMessage, ToolMessage

from llm_config import get_chat_model
from tools import ALL_TOOLS

TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}


def show_schemas() -> None:
    """Print what the model actually receives for each tool."""
    for t in ALL_TOOLS:
        print(f"--- {t.name} ---")
        print(json.dumps(t.args_schema.model_json_schema(), indent=2))


def ask_once(model, question: str) -> str:
    """One round trip: question -> tool request(s) -> run tools -> final answer."""
    model_with_tools = model.bind_tools(ALL_TOOLS)
    messages = [HumanMessage(question)]

    reply = model_with_tools.invoke(messages)
    messages.append(reply)
    print("Model asked for:", reply.tool_calls or "no tools")

    for call in reply.tool_calls:
        result = TOOLS_BY_NAME[call["name"]].invoke(call["args"])
        print(f"  ran {call['name']}({call['args']}) -> {result}")
        messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    if not reply.tool_calls:
        return reply.text
    return model_with_tools.invoke(messages).text


def main() -> None:
    show_schemas()
    answer = ask_once(get_chat_model(), "What's the weather in Tokyo right now?")
    print("\nFinal answer:", answer)


if __name__ == "__main__":
    main()
