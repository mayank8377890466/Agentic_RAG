import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")

CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))

EMBEDDING_MODEL_PRIMARY = "BAAI/bge-large-en-v1.5"
EMBEDDING_MODEL_FALLBACK = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL = EMBEDDING_MODEL_PRIMARY
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

CHUNK_SIZE_LARGE_FILE = 2000
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 10
MEMORY_WINDOW = 10

LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 4096

COLLECTION_NAME = "automation_framework_docs"

SUPPORTED_EXTENSIONS = {".js", ".ts", ".json", ".md", ".txt", ".py", ".yaml", ".yml", ".java"}

ARCHIVE_EXTENSIONS = {".zip", ".tar", ".gz", ".tgz", ".rar"}

MAX_UPLOAD_SIZE_MB = 500
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
