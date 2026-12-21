"""Step 7: the agent loop from 01-Foundations/07, rebuilt as a graph.

    START -> agent --(tool calls?)--> tools --> agent ... --(no tool calls)--> END

  * ToolNode       : runs every tool call in the last AI message and appends ToolMessages.
  * tools_condition: the router: "tools" if the model asked for tools, else END.
Compare with `run_agent` in 01-Foundations/07: same loop, but now you get checkpoints,
streaming, interrupts and a drawable graph for free. LangChain's `create_agent`
(next project) is this graph plus middleware.

Run:  uv run 07_react_agent_graph.py
"""

from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from llm_config import get_chat_model


@tool
def word_length(word: str) -> int:
    """Return the number of letters in a single word."""
    return len(word)


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


TOOLS = [word_length, multiply]


def build_graph(model, checkpointer=None):
    model_with_tools = model.bind_tools(TOOLS)

    def agent(state: MessagesState) -> dict:
        return {"messages": [model_with_tools.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    g.add_edge("tools", "agent")                       # loop back after running tools
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def main() -> None:
    app = build_graph(get_chat_model())
    print(app.get_graph().draw_mermaid())
    config = {"configurable": {"thread_id": "react-1"}, "recursion_limit": 10}
    question = "How many letters are in 'LangGraph', multiplied by 3?"
    for update in app.stream({"messages": [("user", question)]}, config, stream_mode="updates"):
        for node, change in update.items():
            msg = change["messages"][-1]
            print(f"[{node}]", msg.tool_calls or msg.content)


if __name__ == "__main__":
    main()
