# Stage 02 · RAG Applications

Retrieval-Augmented Generation (RAG) lets a model answer from *your* documents: load → split → embed → store → retrieve → generate. This stage builds that pipeline over PDFs, websites and YouTube videos.

## Learning goals
- Load and chunk PDFs, web pages and transcripts
- Store embeddings in FAISS, Chroma and Pinecone
- Build question-answering and summarization chains (stuff, map-reduce, refine)
- Wrap a RAG pipeline in a Streamlit or Gradio UI

## Projects, in order
| # | Project | You'll learn |
|---|---------|--------------|
| 01 | [Chat with PDF & Summarize](01-Chat-with-PDF-and-Summarize) | Start with [`langchain101/`](01-Chat-with-PDF-and-Summarize/langchain101) (five short parts) → `main.py` → `app.py` (Streamlit); summarization; Hugging Face, Pinecone and CSV-agent variants |
| 02 | [Chat with Website](02-Chat-with-Website) | Website Q&A with FAISS vs Chroma |
| 03 | [Chatbots](03-Chatbots) | URL chatbot, chat memory, a Llama 2 chatbot via Replicate |
| 04 | [YouTube Summarizer](04-YouTube-Summarizer) | Transcript summarization with Streamlit |
| 05 | [YouTube Q&A App](05-YouTube-QA-App) | Whisper transcript → summary, then Q&A over the video with LCEL ([`youtube_langchain/`](05-YouTube-QA-App/youtube_langchain)) |
| 06 | [LangChain Documentation Helper](06-LangChain-Documentation-Helper) | A full RAG app: ingestion → Pinecone → backend chain → chat UI |

All projects here use the **root** environment: run `uv sync` at the repo root, then `uv run <script>` (or `uv run streamlit run app.py`) inside the folder.

## Ready to move on when you can…
- [ ] explain why we chunk documents and how chunk size and overlap trade off
- [ ] pick between FAISS (local), Chroma (local + persistence) and Pinecone (hosted)
- [ ] build a PDF Q&A app end to end without copying code

## Mini-project
Index this repo's own READMEs and build a "Course assistant" that answers questions about which project teaches what.

**← Previous** [Stage 01](../01-Foundations) · **Next →** [Stage 03 · Advanced RAG](../03-Advanced-RAG)
