"""Offline tests with a fake chat model and fake embeddings. Run: uv run pytest"""

import pytest

import memory
from llm_config.testing import FakeToolModel, ai, fake_embeddings, load_script, tool_call

s1 = load_script("01_short_term_memory.py")
s3 = load_script("03_memory_tools_agent.py")
s4 = load_script("04_profile_and_privacy.py")


@pytest.fixture
def store():
    return memory.make_store(fake_embeddings(64), 64)


def test_trimming_keeps_only_recent_messages():
    agent = s1.build_trimming_agent(FakeToolModel([ai(f"reply {i}") for i in range(5)]))
    messages = s1.run_conversation(agent, [f"turn {i}" for i in range(5)], "t")
    assert len(messages) <= s1.KEEP_LAST + 1
    assert all("turn 0" not in m.text for m in messages)  # the first turn is gone for good


def test_summarizing_keeps_the_gist():
    agent = s1.build_summarizing_agent(FakeToolModel([ai(f"reply {i}") for i in range(5)]),
                                       summary_model=FakeToolModel([ai("User is Meera, learning agents.")] * 3))
    messages = s1.run_conversation(agent, s1.TURNS, "s")
    assert len(messages) < 10
    assert any("Meera" in m.text for m in messages)


def test_store_search_is_semantic_and_scoped_per_user(store):
    memory.save(store, "alice", "Alice is vegetarian", "preference")
    memory.save(store, "alice", "Alice lives in Bengaluru", "fact")
    memory.save(store, "bob", "Bob is allergic to peanuts", "fact")
    assert memory.search(store, "alice", "Alice is vegetarian")[0]["text"] == "Alice is vegetarian"
    assert all("Bob" not in h["text"] for h in memory.search(store, "alice", "peanuts", limit=10))
    facts = store.search(memory.memories_ns("alice"), filter={"kind": "fact"})
    assert [f.value["text"] for f in facts] == ["Alice lives in Bengaluru"]


def test_agent_saves_then_recalls_across_threads(store):
    model = FakeToolModel([
        tool_call("save_memory", text="Meera learns best with diagrams", kind="preference"),
        ai("Noted!"),
        tool_call("recall_memories", query="Meera learns best with diagrams"),
        ai("Let's use diagrams today."),
    ])
    agent = s3.build_agent(model, store)
    s3.say(agent, "meera", "monday", "I like diagrams")
    reply = s3.say(agent, "meera", "friday", "How should I study?")  # different thread
    assert reply == "Let's use diagrams today."
    friday = agent.get_state({"configurable": {"thread_id": "friday"}}).values["messages"]
    assert "diagrams" in [m for m in friday if m.type == "tool"][0].content
    assert memory.list_all(store, "other-user") == []  # nothing leaks to other users


def test_agent_can_forget(store):
    key = memory.save(store, "meera", "Meera's old goal", "goal")
    agent = s3.build_agent(FakeToolModel([tool_call("forget_memory", memory_id=key), ai("Forgotten.")]), store)
    s3.say(agent, "meera", "t", "forget my old goal")
    assert memory.list_all(store, "meera") == []


def test_profile_update_injection_and_delete_all(store):
    model = FakeToolModel([tool_call("UserProfile", name="Kabir", level="beginner", goals=["build a RAG chatbot"])])
    profile = s4.update_profile(model, store, "kabir", "I'm Kabir, a beginner.")
    assert profile.name == "Kabir"

    seen = []

    class Capture(FakeToolModel):
        def _generate(self, messages, *a, **k):
            seen.append(messages[0].content)
            return super()._generate(messages, *a, **k)

    agent = s4.build_agent(Capture([ai("Start with embeddings.")]), store)
    agent.invoke({"messages": [{"role": "user", "content": "What first?"}]}, context=memory.UserContext("kabir"))
    assert "Kabir" in seen[0] and "beginner" in seen[0]  # profile injected into the system prompt

    memory.save(store, "kabir", "likes Python", "preference")
    assert len(memory.list_all(store, "kabir")) == 2
    assert memory.delete_all(store, "kabir") == 2
    assert memory.list_all(store, "kabir") == []
