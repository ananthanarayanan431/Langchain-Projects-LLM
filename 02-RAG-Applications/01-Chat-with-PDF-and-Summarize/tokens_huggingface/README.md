# Prompting Llama 2 with Hugging Face and LangChain

Load Llama-2-7b-chat with Transformers, wrap it as a LangChain LLM, and use Llama 2's own prompt format for translation, summarization and chat.

## Parts, in order
1. [`01_llama2_prompt_format.py`](01_llama2_prompt_format.py): build a prompt in Llama 2's chat format: `[INST] <<SYS>> system <</SYS>> instruction [/INST]`.
2. [`02_translation.py`](02_translation.py): English to Tamil, then to Hindi with a custom system prompt.
3. [`03_text_summarization.py`](03_text_summarization.py): summarize a passage with the default and a custom system prompt.
4. [`04_book_summaries.py`](04_book_summaries.py): book summaries from the model's own knowledge, then as bullet points.
5. [`05_chat_with_memory.py`](05_chat_with_memory.py): a chat that remembers earlier turns with `ConversationBufferMemory`.

`common.py` logs in to Hugging Face, loads the model, creates `llm` and defines the prompt markers and default system prompt.

## Run
It needs an NVIDIA GPU and access to the gated `meta-llama/Llama-2-7b-chat-hf` model on Hugging Face, so use Google Colab:
1. Run the commented `pip install` line at the top of `common.py`.
2. Paste `common.py` into a cell and run it once (it asks for your Hugging Face token).
3. Paste a numbered part into the next cell and run it.

Converted from the notebook `Tokens_Huggingface.ipynb`.
