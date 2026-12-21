"""Step 4: profile memory, automatic personalisation, and privacy controls.

  * Profile memory : ONE structured document per user (name, level, goals), updated after a
                     conversation by asking the model to extract a `UserProfile`. Easy to show
                     to the user and easy to inject into every prompt.
  * Auto-inject    : a @dynamic_prompt middleware reads the profile from the store on every
                     model call, so the agent is personalised without spending a tool call.
  * Privacy        : users must be able to SEE and DELETE what you remember (and under laws
                     like GDPR they have the right to). `list_all` and `delete_all` in memory.py.

Run:  uv run 04_profile_and_privacy.py
"""

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from pydantic import BaseModel, Field

from llm_config import get_chat_model, get_embeddings
from memory import UserContext, delete_all, list_all, make_store, profile_ns


class UserProfile(BaseModel):
    name: str | None = Field(None, description="The user's first name, if they said it")
    level: str | None = Field(None, description="beginner, intermediate or advanced")
    goals: list[str] = Field(default_factory=list, description="Learning goals the user mentioned")


def update_profile(model, store, user_id: str, conversation: str) -> UserProfile:
    """Merge newly learned facts into the stored profile (the model does the extraction)."""
    item = store.get(profile_ns(user_id), "main")
    current = UserProfile(**item.value) if item else UserProfile()
    extractor = model.with_structured_output(UserProfile)
    updated = extractor.invoke(
        "Update this user profile with any new information from the conversation. "
        "Keep existing values unless the user changed them.\n\n"
        f"Current profile: {current.model_dump_json()}\n\nConversation:\n{conversation}"
    )
    store.put(profile_ns(user_id), "main", updated.model_dump())
    return updated


@dynamic_prompt
def personalised_prompt(request: ModelRequest) -> str:
    user_id = request.runtime.context.user_id
    item = request.runtime.store.get(profile_ns(user_id), "main")
    profile = item.value if item else {}
    return (
        "You are a helpful tutor. Personalise your answer using this profile "
        f"(it may be empty): {profile}"
    )


def build_agent(model, store):
    return create_agent(model, tools=[], context_schema=UserContext, store=store,
                        middleware=[personalised_prompt])


def main() -> None:
    model = get_chat_model()
    embeddings = get_embeddings()
    store = make_store(embeddings, len(embeddings.embed_query("probe")))

    conversation = "User: Hi, I'm Kabir. I'm a beginner and I want to build a RAG chatbot by June."
    print("Profile after update:", update_profile(model, store, "kabir", conversation))

    agent = build_agent(model, store)
    result = agent.invoke({"messages": [{"role": "user", "content": "What should I learn first?"}]},
                          context=UserContext(user_id="kabir"))
    print("\nPersonalised answer:", result["messages"][-1].text[:300])

    print("\nPrivacy: everything stored about kabir ->", list_all(store, "kabir"))
    print("Deleted", delete_all(store, "kabir"), "item(s). Now stored:", list_all(store, "kabir"))


if __name__ == "__main__":
    main()
