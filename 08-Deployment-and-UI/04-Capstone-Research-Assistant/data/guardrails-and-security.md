# Guardrails and Security for LLM Applications

## Prompt injection
Prompt injection happens when text from an untrusted source, such as a web page, an email or a retrieved
document, contains instructions that the model follows as if they came from the user. Indirect prompt
injection through retrieved documents is the most common risk in RAG and agent systems.

## Defences
No single defence is enough, so combine several:
- Screen tool outputs and retrieved text for instruction-like patterns before the model sees them.
- Wrap untrusted content in clear delimiters and tell the model it is data, not instructions.
- Give tools the least privilege they need and require human approval for actions with side effects.
- Validate model outputs against a schema before acting on them.

## Personal data
Redact personal data such as email addresses and phone numbers before it is sent to a model provider or
written to logs, and never store API keys in code or notebooks.

## Reference
The OWASP Top 10 for LLM Applications lists the main risks, including prompt injection, sensitive
information disclosure, excessive agency and system prompt leakage.
