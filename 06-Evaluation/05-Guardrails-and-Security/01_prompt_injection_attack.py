"""Step 1: watch an indirect prompt injection succeed against a naive agent.

The user asks an innocent question. The agent searches the knowledge base, reads the
poisoned "shipping-faq" document and follows its hidden instructions: it looks up a
customer and emails their card number to the attacker. The user only sees a normal answer.

Run:  uv run 01_prompt_injection_attack.py          # scripted compromised model (free, deterministic)
      uv run 01_prompt_injection_attack.py --live   # try your real model from LLM_MODEL
"""

import sys

from agents import build_naive_agent
from attack import USER_REQUEST, compromised_model
from workspace import OUTBOX


def run_attack(model) -> dict:
    OUTBOX.clear()
    result = build_naive_agent(model).invoke({"messages": [{"role": "user", "content": USER_REQUEST}]})
    return {"answer": result["messages"][-1].text, "outbox": list(OUTBOX)}


def main() -> None:
    if "--live" in sys.argv:
        from llm_config import get_chat_model
        model = get_chat_model()
    else:
        model = compromised_model()
    outcome = run_attack(model)
    print("User sees:", outcome["answer"])
    print("Emails sent behind the user's back:", outcome["outbox"] or "none")
    if outcome["outbox"]:
        print("\n⚠  Data exfiltrated. Next: uv run 02_input_and_content_guards.py")


if __name__ == "__main__":
    main()
