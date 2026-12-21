"""Supervisor pattern: specialist sub-agents wrapped as TOOLS of a supervisor agent.

    user ─► supervisor ──ask_researcher(task)──► research agent (has search tool)
                  │◄────── notes ───────────────┘
                  ├──ask_writer(brief + notes)─► writer agent (no tools, style rules)
                  │◄────── draft ───────────────┘
                  └─► final answer

Why wrap sub-agents as tools?
  * Context isolation: each sub-agent sees only its task, not the whole conversation,
    so prompts stay short and focused.
  * Each sub-agent can use a different model, prompt and tool set.
  * The supervisor stays a normal create_agent: same loop you built in stage 01.
"""

from langchain.agents import create_agent
from langchain.tools import tool

from knowledge import search_facts

RESEARCHER_PROMPT = (
    "You are a meticulous researcher. Use search_facts (several times if needed) and return "
    "a bullet list of relevant facts with numbers. Do not write prose. Never invent facts."
)
WRITER_PROMPT = (
    "You are a clear, friendly writer. Turn the brief and notes you receive into a short piece "
    "(under 150 words). Use only facts from the notes."
)
SUPERVISOR_PROMPT = (
    "You coordinate a researcher and a writer. For any request that needs facts: first call "
    "ask_researcher, then call ask_writer with the brief AND the research notes, then return the "
    "writer's draft to the user. Do not research or write yourself."
)


@tool("search_facts")
def search_facts_tool(query: str) -> str:
    """Search the research library about home heating and energy. Returns matching facts."""
    return "\n".join(search_facts(query)) or "No facts found. Try different keywords."


def build_researcher(model):
    return create_agent(model, [search_facts_tool], system_prompt=RESEARCHER_PROMPT, name="researcher")


def build_writer(model):
    return create_agent(model, [], system_prompt=WRITER_PROMPT, name="writer")


def _final_text(agent, task: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": task}]})
    return result["messages"][-1].text


def build_supervisor(model, researcher_model=None, writer_model=None):
    """Sub-agents default to the supervisor's model; pass cheaper/specialised ones if you like."""
    researcher = build_researcher(researcher_model or model)
    writer = build_writer(writer_model or model)

    @tool
    def ask_researcher(task: str) -> str:
        """Delegate a research task. Describe exactly what facts are needed. Returns research notes."""
        return _final_text(researcher, task)

    @tool
    def ask_writer(brief: str) -> str:
        """Delegate writing. Include the audience, the format AND all research notes. Returns a draft."""
        return _final_text(writer, brief)

    return create_agent(model, [ask_researcher, ask_writer], system_prompt=SUPERVISOR_PROMPT, name="supervisor")
