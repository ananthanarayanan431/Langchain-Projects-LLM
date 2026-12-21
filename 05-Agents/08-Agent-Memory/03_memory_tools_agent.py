"""Step 3: an agent that manages its own memory with tools.

The agent gets three tools (see memory.py): save_memory, recall_memories, forget_memory.
They reach the Store through `runtime.store` and the current user through
`runtime.context.user_id`, so the model can't read or write another user's memories,
even if a prompt tells it to.

Watch: facts saved in thread "monday" are recalled in a brand-new thread "friday".

Run:  uv run 03_memory_tools_agent.py
"""

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from llm_config import get_chat_model, get_embeddings
from memory import MEMORY_TOOLS, UserContext, list_all, make_store

SYSTEM_PROMPT = (
    "You are a personal study coach with long-term memory.\n"
    "- When the user shares a lasting preference, goal or personal fact, call save_memory.\n"
    "- Before answering anything personal, call recall_memories.\n"
    "- If the user asks you to forget something, recall it to find the id, then forget_memory.\n"
    "Never store secrets such as passwords or card numbers."
)


def build_agent(model, store):
    return create_agent(
        model,
        tools=MEMORY_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        context_schema=UserContext,
        store=store,                   # long-term: shared across threads
        checkpointer=InMemorySaver(),  # short-term: per thread
    )


def say(agent, user_id: str, thread_id: str, text: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": text}]},
                          {"configurable": {"thread_id": thread_id}}, context=UserContext(user_id=user_id))
    return result["messages"][-1].text


def main() -> None:
    embeddings = get_embeddings()
    store = make_store(embeddings, len(embeddings.embed_query("probe")))
    agent = build_agent(get_chat_model(), store)

    print("[monday]", say(agent, "meera", "monday", "I'm Meera. I learn best with diagrams, and my goal is to pass the AWS ML exam."))
    print("[friday]", say(agent, "meera", "friday", "Can you suggest how I should study today?"))  # new thread
    print("\nWhat the agent remembers about Meera:")
    for item in list_all(store, "meera"):
        print("  ", item)


if __name__ == "__main__":
    main()
