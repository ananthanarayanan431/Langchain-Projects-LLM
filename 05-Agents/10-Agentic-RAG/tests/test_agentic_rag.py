"""Offline tests with a scripted fake model and fake embeddings. Run: uv run pytest

Each structured decision (grade, rewrite, answer, groundedness) consumes one scripted
tool call, so the tests read like a transcript of the graph's reasoning.
"""

from graph_rag import MAX_REWRITES, build_graph
from llm_config.testing import FakeToolModel, ai, fake_embeddings, load_script, tool_call
from retrieval import build_store, load_handbook

graph_script = load_script("01_corrective_rag_graph.py")
tool_script = load_script("02_retriever_as_tool.py")


def store():
    return build_store(fake_embeddings())


def answer(text="Page the secondary.", sources=("on-call.md",)):
    return tool_call("Answer", answer=text, sources=list(sources))


def test_handbook_loads():
    assert len(load_handbook()) == 8


def test_relevant_path_goes_straight_to_an_answer():
    model = FakeToolModel([
        tool_call("Grade", relevant_ids=[0, 2]),
        answer(),
        tool_call("Groundedness", grounded=True),
    ])
    result = graph_script.ask(build_graph(model, store(), k=3), "who do I call?", verbose=False)
    assert result["answer"].answer == "Page the secondary."
    assert result["grounded"] is True
    assert len(result["documents"]) == 2 and "rewrites" not in result


def test_rewrite_path_retries_with_a_new_query():
    model = FakeToolModel([
        tool_call("Grade", relevant_ids=[]),                  # first search finds nothing useful
        tool_call("Rewrite", query="on-call escalation policy"),
        tool_call("Grade", relevant_ids=[1]),
        answer(),
        tool_call("Groundedness", grounded=True),
    ])
    result = graph_script.ask(build_graph(model, store(), k=3), "prod down at 3am", verbose=False)
    assert result["query"] == "on-call escalation policy"
    assert result["rewrites"] == 1
    assert result["answer"].sources == ["on-call.md"]


def test_gives_up_after_max_rewrites():
    script = [tool_call("Grade", relevant_ids=[])]
    for i in range(MAX_REWRITES):
        script += [tool_call("Rewrite", query=f"attempt {i}"), tool_call("Grade", relevant_ids=[])]
    result = graph_script.ask(build_graph(FakeToolModel(script), store(), k=2), "what is the cafeteria menu?",
                              verbose=False)
    assert result["answer"].answer.startswith("I couldn't find")
    assert result["rewrites"] == MAX_REWRITES


def test_ungrounded_answer_is_regenerated_once_then_stops():
    model = FakeToolModel([
        tool_call("Grade", relevant_ids=[0]),
        answer("Made-up claim."),
        tool_call("Groundedness", grounded=False),
        answer("Supported claim."),
        tool_call("Groundedness", grounded=True),
    ])
    result = graph_script.ask(build_graph(model, store(), k=2), "q", verbose=False)
    assert result["answer"].answer == "Supported claim." and result["generations"] == 2


def test_retriever_as_tool_agent_searches_then_answers():
    model = FakeToolModel([tool_call("search_handbook", query="rollback deploy"), ai("Run `lumen rollback`.")])
    result = tool_script.build_agent(model, store()).invoke({"messages": [{"role": "user", "content": "rollback?"}]})
    tool_output = [m for m in result["messages"] if m.type == "tool"][0].content
    assert "(source:" in tool_output
    assert result["messages"][-1].text == "Run `lumen rollback`."
