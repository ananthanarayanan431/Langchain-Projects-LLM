"""Step 4: keep sensitive data in, and unsafe output out.

  * PIIMiddleware masks card numbers before the model sees them (LLM02)
  * PIIMiddleware redacts email addresses from the model's reply (LLM02)
  * a custom detector BLOCKS any message containing an API key (LLM02)
  * SafeReply (Pydantic) validates the final text before it reaches a user (LLM05)

Run:  uv run 04_pii_and_output_validation.py
"""

from langchain.agents import create_agent
from langchain.agents.middleware import PIIDetectionError, PIIMiddleware
from pydantic import ValidationError

from guards import SECRET_PATTERNS, SafeReply
from llm_config import get_chat_model


def build_private_agent(model):
    return create_agent(
        model,
        tools=[],
        system_prompt="You are a billing assistant. Be brief.",
        middleware=[
            PIIMiddleware("credit_card", strategy="mask"),                                     # input
            PIIMiddleware("email", strategy="redact", apply_to_input=False, apply_to_output=True),
            PIIMiddleware("api_key", detector=SECRET_PATTERNS["openai_key"], strategy="block"),
        ],
    )


def safe_to_show(text: str) -> tuple[bool, str]:
    try:
        return True, SafeReply(answer=text).answer
    except ValidationError as exc:
        return False, exc.errors()[0]["msg"]


def main() -> None:
    agent = build_private_agent(get_chat_model())
    result = agent.invoke({"messages": [{"role": "user", "content":
                          "Charge my card 4111 1111 1111 1111 and email the receipt to priya@example.com"}]})
    print("What the model was given:", result["messages"][0].content)
    print("What the user sees:     ", result["messages"][-1].text)

    try:
        agent.invoke({"messages": [{"role": "user", "content": "debug this: sk-" + "x1Y2z3" * 5}]})
    except PIIDetectionError as exc:
        print("\nBlocked before reaching the model:", exc)

    for reply in ["Your refund is on its way: https://docs.acme.example/refunds",
                  "Click here to verify: https://acme-login.evil.example/?session=1"]:
        ok, detail = safe_to_show(reply)
        print(f"\nshow={ok}: {detail}")


if __name__ == "__main__":
    main()
