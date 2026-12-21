# Stage 07 · Fine-Tuning

Prompting and RAG solve most problems. Fine-tune when you need a consistent style or format, a narrow skill, or a smaller and cheaper model.

## Learning goals
- Decide when to fine-tune vs prompt vs RAG
- Prepare a chat-format dataset and fine-tune through the OpenAI API
- Fine-tune open models efficiently with LoRA / QLoRA (PEFT + TRL)
- Run and test the fine-tuned model

## Projects, in order
| # | Project | You'll learn | Env |
|---|---------|--------------|-----|
| 01 | [OpenAI Fine-Tuning](01-OpenAI-Fine-Tuning) | Dataset prep (`medical.py`) → fine-tune (`fine_tuning.py`) → inference (`main.py`). OpenAI shut down self-serve fine-tuning on Dec 15, 2026, so the job step no longer runs; read it for the workflow | root |
| 02 | [Llama 2 Fine-Tuning](02-Llama-2-Fine-Tuning) | QLoRA in Colab ([`fine_tune_llama2/`](02-Llama-2-Fine-Tuning/fine_tune_llama2): train → merge and push), testing the tuned model, Text-to-SQL | Colab (GPU) |
| 03 | [Mistral Fine-Tuning](03-Mistral-Fine-Tuning) | MistralOrca inference ([`mistralorca_7b_huggingface/`](03-Mistral-Fine-Tuning/mistralorca_7b_huggingface)), Mistral fine-tuning with PEFT/TRL ([`mistral_finetuning/`](03-Mistral-Fine-Tuning/mistral_finetuning): train → inference) | Colab (GPU) |

Also see [04-Model-Providers/02-Google-Gemma](../04-Model-Providers/02-Google-Gemma) for Gemma fine-tuning.

> **Hardware:** the open-model scripts need an NVIDIA GPU. Use Google Colab (a free T4 is enough for 7B models with QLoRA). Locally, `uv sync --extra finetune` installs the libraries.

## Ready to move on when you can…
- [ ] explain LoRA and why QLoRA fits a 7B model on one GPU
- [ ] measure whether your fine-tuned model actually beats the base model plus a good prompt (use your Stage 06 eval skills)

**← Previous** [Stage 06](../06-Evaluation) · **Next →** [Stage 08 · Deployment & UI](../08-Deployment-and-UI)
