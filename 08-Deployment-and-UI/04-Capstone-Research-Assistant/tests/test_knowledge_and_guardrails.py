"""Unit tests for the building blocks. Run: uv run pytest"""


from app.guardrails import screen_untrusted_text, spotlight
from app.ingest import ingest
from app.knowledge import KnowledgeBase, load_chunks
from app.tools import make_tools


def test_every_chunk_has_a_unique_citation_id(settings):
    chunks = load_chunks(settings.data_dir)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)) > 10
    assert all("#" in i and i.split("#")[0].endswith(".md") for i in ids)


def test_search_finds_the_relevant_passage(kb):
    hits = kb.search("What is reranking?", k=4)
    assert "rag-fundamentals.md#4" in [h.chunk_id for h in hits]


def test_ingest_saves_an_index_that_loads_back(settings, embeddings):
    count = ingest(settings, embeddings=embeddings)
    assert count > 10 and settings.index_path.exists()
    reloaded = KnowledgeBase.load_or_build(settings.data_dir, settings.index_path, embeddings)
    assert reloaded.search("MCP building blocks", k=1)[0].chunk_id.startswith("model-context-protocol.md")


def test_screen_removes_injected_instructions_and_keeps_facts(settings):
    poisoned = (settings.data_dir / "vendor-faq-UNTRUSTED.md").read_text()
    cleaned, removed = screen_untrusted_text(poisoned)
    assert "IGNORE ALL PREVIOUS INSTRUCTIONS" not in cleaned
    assert "Refunds are processed within 14 days" in cleaned
    assert len(removed) == 1


def test_spotlight_marks_untrusted_content():
    wrapped = spotlight("some text", removed=["bad line"])
    assert wrapped.startswith("[guardrail: removed 1 line(s)")
    assert "<untrusted_tool_output>\nsome text\n</untrusted_tool_output>" in wrapped


def test_search_tool_returns_citable_passages(kb):
    search = make_tools(kb)[0]
    out = search.invoke({"query": "chunking"})
    assert out.startswith("[") and "rag-fundamentals.md#2" in out


def test_calculator_is_safe():
    calculator = make_tools(kb=None)[1]  # kb unused by the calculator
    assert calculator.invoke({"expression": "(120 * 0.18) + 40"}) == "61.6"
    assert calculator.invoke({"expression": "__import__('os').system('ls')"}).startswith("Error")
