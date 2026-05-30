# RAG for Automation Framework

A standalone Python RAG (Retrieval-Augmented Generation) application for your automation framework documentation and code. Upload your framework files and ask natural-language questions to get precise, source-cited answers.

Built from the n8n workflow architecture — same ingestion pipeline, same retrieval pattern, same strict system prompt.

## Architecture

```
┌─────────────────┐     ┌──────────────────────────────────┐
│   Chat Web UI   │────▶│  FastAPI Backend  (main.py)       │
│  (static/)      │     │  POST /chat                       │
└─────────────────┘     │  POST /ingest/files               │
                        │  GET  /documents                  │
                        └──────┬───────────┬────────────────┘
                               │           │
                        ┌──────▼──┐  ┌─────▼──────┐
                        │retrieval│  │ ingestion  │
                        │  .py    │  │   .py      │
                        └──────┬──┘  └─────┬──────┘
                               │           │
                        ┌──────▼──┐  ┌─────▼──────┐
                        │  Groq   │  │  ChromaDB  │
                        │  LLM    │  │  + BGE     │
                        └─────────┘  └────────────┘
```

### Component mapping to n8n nodes

| n8n Node | Python Module |
|---|---|
| Upload Documents Form + Split Files + Extract File Content | `main.py` → `/ingest/files` |
| Text Splitter (Recursive, overlap=200) | `ingestion.py` → `RecursiveCharacterTextSplitter` |
| HuggingFace Embeddings (BAAI/bge-large-en-v1.5) | `ingestion.py` → `HuggingFaceEmbeddings` |
| Insert into Vector Store (In-Memory) | ChromaDB persistent store via `ingestion.py` |
| Chat Trigger → Framework Assistant Agent | `main.py` → `/chat` |
| Framework Knowledge Base (retrieve-as-tool, topK=10) | `retrieval.py` → `get_vector_store().similarity_search()` |
| Groq Model (llama-3.3-70b-versatile, temp=0.1, maxTokens=4096) | `model.py` → `ChatGroq` |
| Chat Memory (Window Buffer, size=10) | `retrieval.py` → chat history truncated to window |
| System Prompt | `model.py` → `SYSTEM_PROMPT` |

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
copy .env.example .env
```

Edit `.env` with your keys:

```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
```

Get your keys:
- Groq: https://console.groq.com/keys
- HuggingFace: https://huggingface.co/settings/tokens

### 3. Run the server

```bash
python main.py
```

Or:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 in your browser.

## Usage

### Web UI

1. Drag & drop or browse to upload your automation framework files (`.js`, `.ts`, `.py`, `.java`, `.json`, `.yaml`, `.yml`, `.md`, `.txt`)
2. The files are chunked, embedded with BGE-large, and stored in ChromaDB
3. Ask questions in the chat — the assistant retrieves relevant chunks and answers using Groq's llama-3.3-70b

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ingest/files` | Upload multiple files (multipart form `files[]`) |
| `POST` | `/ingest/file` | Upload a single file |
| `POST` | `/ingest/directory` | Ingest all supported files from a directory path |
| `POST` | `/chat` | Ask a question: `{"question": "...", "chat_history": []}` |
| `GET` | `/documents` | List all indexed documents |
| `GET` | `/health` | Health check |

### Example API calls

Ingest files:
```bash
curl -X POST http://localhost:8000/ingest/files \
  -F "files=@LoginPage.java" \
  -F "files=@framework-config.yaml"
```

Ask a question:
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I use the custom click method?", "chat_history": []}'
```

## Use Cases Covered

1. **Developer Onboarding** — Ask about framework setup and patterns
2. **Code Review Assistant** — Upload guidelines, ask if code follows patterns
3. **API Documentation Helper** — Get exact method signatures and usage
4. **Configuration Guide** — Ask about config options from uploaded files
5. **Troubleshooting Assistant** — Upload error logs, get framework-specific solutions
6. **Test Automation Helper** — Get test examples from your actual test suite
7. **Migration Guide** — Compare old and new framework versions
8. **Custom Method Library** — Discover existing utilities before writing duplicates
9. **Framework Standards Enforcer** — Ask about naming conventions and standards
10. **Integration Documentation** — Get project-specific integration patterns

## Configuration

Edit `config.py` or set environment variables:

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — | Groq API key (required) |
| `HF_TOKEN` | — | HuggingFace token (recommended) |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model to use |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Vector store location |
| `CHUNK_SIZE` | 1000 | Text chunk size in characters |
| `CHUNK_OVERLAP` | 200 | Chunk overlap in characters |
| `TOP_K` | 10 | Number of chunks to retrieve per query |
| `MEMORY_WINDOW` | 10 | Chat history window size |
