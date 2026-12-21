"""Offline tests: fake embeddings + a scripted fake model. Run: uv run pytest"""

import pytest
from langchain_core.documents import Document

from citations import Citation, CitedAnswer, answer_with_citations, format_context, verify_citations
from eval_questions import EVAL_SET
from llm_config.testing import FakeToolModel, fake_embeddings, load_script, tool_call
from rag import CACHE_DIR, build_store, load_corpus, retrieve, split_documents

evaluation = load_script("03_retrieval_eval.py")


@pytest.fixture(scope="module")
def chunks():
    return split_documents(load_corpus())


@pytest.fixture(scope="module")
def store(chunks):
    return build_store(chunks, fake_embeddings())


def test_corpus_loads_and_chunks_keep_their_source(chunks):
    assert len(load_corpus()) == 10
    assert all(c.metadata["source"].endswith(".md") for c in chunks)
    assert len(chunks) > 10  # files were actually split


def test_eval_set_points_at_real_files():
    names = {d.metadata["source"] for d in load_corpus()}
    assert all(expected in names for _, expected in EVAL_SET)


def test_retrieve_returns_top_n_and_uses_the_reranker(store):
    assert len(retrieve(store, "battery warranty", top_n=4)) == 4

    seen = {}

    def reverse_reranker(question, docs, top_n):
        seen["candidates"] = len(docs)
        return list(reversed(docs))[:top_n]

    result = retrieve(store, "battery warranty", reranker=reverse_reranker, k=10, top_n=3)
    assert seen["candidates"] == 10 and len(result) == 3


def test_reciprocal_rank():
    assert evaluation.reciprocal_rank(["a.md", "b.md"], "a.md") == 1.0
    assert evaluation.reciprocal_rank(["a.md", "b.md"], "b.md") == 0.5
    assert evaluation.reciprocal_rank(["a.md"], "z.md") == 0.0


def test_evaluate_scores_a_perfect_reranker_at_one(store, chunks):
    by_source = {}
    for c in chunks:
        by_source.setdefault(c.metadata["source"], c)
    expected = dict(EVAL_SET)

    def oracle(question, docs, top_n):  # cheats by knowing the answer: should score 1.0
        return [by_source[expected[question]]] + docs[: top_n - 1]

    assert evaluation.evaluate(store, reranker=oracle) == {"hit_rate": 1.0, "mrr": 1.0}


def test_verify_citations_accepts_real_quotes_and_rejects_invented_ones():
    docs = [Document("Bikes ridden fewer than 50 km can be returned within 14 days.", metadata={"source": "returns.md"})]
    answer = CitedAnswer(answer="...", citations=[
        Citation(source="returns.md", quote="ridden fewer than  50 km"),   # whitespace differs: still ok
        Citation(source="returns.md", quote="within 90 days"),             # invented
        Citation(source="shipping.md", quote="within 14 days"),            # wrong source
    ])
    assert [ok for _, ok in verify_citations(answer, docs)] == [True, False, False]


def test_answer_with_citations_parses_structured_output():
    docs = [Document("Express delivery takes 2 business days.", metadata={"source": "shipping.md"})]
    assert "[source: shipping.md]" in format_context(docs)
    model = FakeToolModel([tool_call("CitedAnswer", answer="2 business days.",
                                     citations=[{"source": "shipping.md", "quote": "Express delivery takes 2 business days"}])])
    answer = answer_with_citations(model, "How fast is express?", docs)
    assert answer.answer == "2 business days."
    assert all(ok for _, ok in verify_citations(answer, docs))


@pytest.mark.skipif(not (CACHE_DIR / "ms-marco-MiniLM-L-12-v2").exists(),
                    reason="reranker model not downloaded yet (run 01_two_stage_retrieval.py once)")
def test_flashrank_puts_the_relevant_passage_first():
    from rag import flashrank_reranker

    docs = [Document("Bananas are rich in potassium.", metadata={"source": "x.md"}),
            Document("Water immersion voids the battery warranty.", metadata={"source": "warranty-battery.md"})]
    best = flashrank_reranker()("What voids the battery warranty?", docs, 1)
    assert best[0].metadata["source"] == "warranty-battery.md"
