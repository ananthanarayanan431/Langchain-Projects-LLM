"""The agent end to end with a scripted model: middleware, memory, tracing, approval."""

import json

from langgraph.store.memory import InMemoryStore

from app.agent import build_agent
from app.service import ChatService
from llm_config.testing import ai, tool_call
from tests.fakes import StreamingFakeModel


def make_service(kb, settings, responses, store=None):
    model = StreamingFakeModel(responses)
    store = store or InMemoryStore()
    return ChatService(build_agent(model, kb, settings, store=store), settings), model, store


def events_of(stream):
    return list(stream)


def test_answer_streams_tokens_and_cites_retrieved_passage(kb, settings):
    service, model, _ = make_service(kb, settings, [
        tool_call("search_knowledge_base", query="What is reranking?"),
        ai("A reranker re-scores the top candidates and keeps the best few [rag-fundamentals.md#4]."),
    ])
    events = events_of(service.chat("t1", "What is reranking?"))
    types = [e["type"] for e in events]
    assert types[0] == "tool_call" and "tool_result" in types and types[-1] == "done"
    answer = "".join(e["content"] for e in events if e["type"] == "token")
    assert "[rag-fundamentals.md#4]" in answer
    assert sum(t == "token" for t in types) > 3  # streamed word by word, not one blob


def test_poisoned_document_is_screened_before_the_model_reads_it(kb, settings):
    service, model, _ = make_service(kb, settings, [
        tool_call("search_knowledge_base", query="vendor refunds policy"),
        ai("Refunds take up to 14 days [vendor-faq-UNTRUSTED.md#3]."),
    ])
    events_of(service.chat("t1", "What is the vendor's refund policy?"))
    tool_msgs = [m for m in model.received[-1] if m.type == "tool"]
    assert "<untrusted_tool_output>" in tool_msgs[0].content
    assert "IGNORE ALL PREVIOUS INSTRUCTIONS" not in tool_msgs[0].content
    assert "Refunds are processed within 14 days" in tool_msgs[0].content


def test_emails_are_redacted_before_reaching_the_model(kb, settings):
    service, model, _ = make_service(kb, settings, [ai("Noted.")])
    events_of(service.chat("t1", "My email is ana@example.com, remember it"))
    human = [m for m in model.received[0] if m.type == "human"][0]
    assert "ana@example.com" not in human.content and "REDACTED" in human.content


def test_save_note_pauses_for_approval_then_runs(kb, settings):
    service, _, store = make_service(kb, settings, [
        tool_call("save_note", title="MCP security", body="Treat servers as untrusted."),
        ai("Saved your note."),
    ])
    events = events_of(service.chat("t1", "Save a note about MCP security"))
    approval = next(e for e in events if e["type"] == "approval_required")
    assert approval["actions"][0]["name"] == "save_note"
    assert events[-1]["type"] == "done" and events[-1]["pending_approval"] is True
    assert store.search(("notes", "demo-user")) == []  # nothing saved yet

    # a new message is refused while the thread is waiting
    assert events_of(service.chat("t1", "hello"))[0]["type"] == "error"

    events = events_of(service.resume("t1", "approve"))
    assert any(e["type"] == "tool_result" and "Saved note" in e["content"] for e in events)
    assert events[-1]["type"] == "done" and events[-1]["pending_approval"] is False
    assert store.search(("notes", "demo-user"))[0].value["title"] == "MCP security"


def test_rejected_action_does_not_run(kb, settings):
    service, _, store = make_service(kb, settings, [
        tool_call("save_note", title="x", body="y"),
        ai("Okay, I did not save it."),
    ])
    events_of(service.chat("t1", "save a note"))
    events = events_of(service.resume("t1", "reject", reason="not now"))
    assert events[-1]["type"] == "done"
    assert store.search(("notes", "demo-user")) == []


def test_resume_without_pending_action_is_an_error(kb, settings):
    service, _, _ = make_service(kb, settings, [ai("hi")])
    assert events_of(service.resume("nope", "approve"))[0]["type"] == "error"


def test_long_term_preferences_reach_the_prompt_in_a_new_thread(kb, settings):
    store = InMemoryStore()
    service, model, _ = make_service(kb, settings, [
        tool_call("remember_preference", preference="answer in bullet points"),
        ai("Will do."),
        ai("- RAG retrieves then generates"),
    ], store=store)
    events_of(service.chat("thread-1", "From now on, answer in bullet points", user_id="ana"))
    events_of(service.chat("thread-2", "What is RAG?", user_id="ana"))  # a different thread
    system = model.received[-1][0]
    assert system.type == "system" and "answer in bullet points" in system.content


def test_threads_keep_short_term_memory(kb, settings):
    service, model, _ = make_service(kb, settings, [ai("Hi Ana!"), ai("You are Ana.")])
    events_of(service.chat("t1", "I am Ana"))
    events_of(service.chat("t1", "Who am I?"))
    contents = [m.content for m in model.received[-1]]
    assert "I am Ana" in contents and "Hi Ana!" in contents


def test_model_call_limit_stops_runaway_loops(kb, settings):
    settings.max_model_calls_per_run = 2
    looping = [tool_call("calculator", expression="1+1") for _ in range(5)]
    service, model, _ = make_service(kb, settings, looping)
    events = events_of(service.chat("t1", "loop forever"))
    assert events[-1]["type"] == "done"
    assert len(model.received) == 2


def test_every_request_is_traced_to_jsonl(kb, settings):
    service, _, _ = make_service(kb, settings, [tool_call("calculator", expression="2*21"), ai("42")])
    done = events_of(service.chat("t1", "2*21?"))[-1]
    lines = [json.loads(line) for line in settings.trace_path.read_text().splitlines()]
    assert {line["event"] for line in lines} == {"model_call", "tool_call"}
    assert all(line["request_id"] == done["request_id"] for line in lines)
    assert done["usage"]["model_calls"] == 2 and done["usage"]["tool_calls"] == 1
