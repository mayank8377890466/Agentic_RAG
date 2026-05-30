from pathlib import Path
from typing import Optional
import uuid
import zipfile
import tarfile
import tempfile
import threading
from datetime import datetime, timezone

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

import config


_embeddings: Optional[HuggingFaceEmbeddings] = None
_vector_store: Optional[Chroma] = None
_init_error: Optional[str] = None
_ingest_progress: dict = {"status": "idle", "progress": 0, "total": 0, "message": ""}
_progress_lock = threading.Lock()


def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings, _init_error
    if _embeddings is not None:
        return _embeddings
    if _init_error:
        raise RuntimeError(_init_error)

    models_to_try = [config.EMBEDDING_MODEL_PRIMARY]
    if config.EMBEDDING_MODEL_FALLBACK != config.EMBEDDING_MODEL_PRIMARY:
        models_to_try.append(config.EMBEDDING_MODEL_FALLBACK)

    last_error = None

    for model_name in models_to_try:
        # Try sentence-transformers local first (no API auth needed)
        try:
            _embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            _embeddings.embed_query("test")
            print(f"Embeddings loaded locally: {model_name}")
            return _embeddings
        except Exception as e:
            last_error = e
            # If gated model, try HF API if token is set
            if config.HF_TOKEN:
                try:
                    _embeddings = HuggingFaceEmbeddings(
                        model_name=model_name,
                        model_kwargs={"token": config.HF_TOKEN},
                        encode_kwargs={"normalize_embeddings": True},
                    )
                    _embeddings.embed_query("test")
                    print(f"Embeddings loaded via HF API: {model_name}")
                    return _embeddings
                except Exception as e_api:
                    last_error = e_api
            continue

    _init_error = (
        f"Failed to load any embedding model. "
        f"Last error: {last_error}. "
        f"First run downloads the model (~1.3GB for BGE-large, ~90MB for MiniLM). "
        f"Ensure internet access and that sentence-transformers is installed. "
        f"If using BGE models, accept terms at: https://huggingface.co/BAAI/bge-large-en-v1.5 "
        f"and run: huggingface-cli login"
    )
    raise RuntimeError(_init_error)


def get_vector_store() -> Chroma:
    global _vector_store
    if _vector_store is None:
        embedding_function = _get_embeddings()
        _vector_store = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=embedding_function,
            persist_directory=str(config.CHROMA_PERSIST_DIR),
        )
    return _vector_store


def _extract_text(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return file_path.read_text(encoding="latin-1")
        except Exception:
            return f"[Binary or unreadable file: {file_path.name}]"


def ingest_file(file_path: Path) -> dict:
    """Ingest a single file into the vector store. Returns ingestion stats."""

    ext = file_path.suffix.lower()
    if ext not in config.SUPPORTED_EXTENSIONS:
        return {"file_name": file_path.name, "status": "skipped", "reason": f"Unsupported extension {ext}"}

    text = _extract_text(file_path)
    if not text.strip():
        return {"file_name": file_path.name, "status": "skipped", "reason": "Empty or unreadable file"}

    chunk_size = config.CHUNK_SIZE_LARGE_FILE if len(text) > 50000 else config.CHUNK_SIZE

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_text(text)
    now_iso = datetime.now(timezone.utc).isoformat()
    documents = []
    for chunk in chunks:
        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "source": file_path.name,
                    "file_path": str(file_path),
                    "uploaded_at": now_iso,
                    "chunk_id": str(uuid.uuid4()),
                },
            )
        )

    ids = [doc.metadata["chunk_id"] for doc in documents]

    store = get_vector_store()
    store.add_documents(documents, ids=ids)

    return {
        "file_name": file_path.name,
        "status": "ingested",
        "chunks": len(documents),
        "uploaded_at": now_iso,
    }


def get_ingest_progress() -> dict:
    with _progress_lock:
        return dict(_ingest_progress)


def _run_ingestion_thread(documents: list[Document]):
    global _ingest_progress
    store = get_vector_store()
    batch_size = 100
    total = len(documents)

    with _progress_lock:
        _ingest_progress = {"status": "ingesting", "progress": 0, "total": total, "message": f"Embedding {total} chunks..."}

    for i in range(0, total, batch_size):
        batch = documents[i : i + batch_size]
        ids = [doc.metadata["chunk_id"] for doc in batch]
        store.add_documents(batch, ids=ids)
        done = min(i + batch_size, total)
        with _progress_lock:
            _ingest_progress["progress"] = done
            _ingest_progress["message"] = f"Embedding {done}/{total} chunks..."
        print(f"Progress: {done}/{total} chunks")

    with _progress_lock:
        _ingest_progress = {"status": "done", "progress": total, "total": total, "message": f"Ingested {total} chunks"}


def ingest_files_background(file_paths: list[tuple[Path, str]]) -> dict:
    """
    Queue multiple files for background ingestion.
    First splits all files into documents, then embeds in background thread.
    Returns submission status immediately.
    """
    global _ingest_progress

    all_documents = []
    skipped = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for file_path, source_name in file_paths:
        ext = file_path.suffix.lower()
        if ext not in config.SUPPORTED_EXTENSIONS:
            skipped.append({"file_name": file_path.name, "status": "skipped", "reason": f"Unsupported extension {ext}"})
            continue

        text = _extract_text(file_path)
        if not text.strip():
            skipped.append({"file_name": file_path.name, "status": "skipped", "reason": "Empty or unreadable file"})
            continue

        chunk_size = config.CHUNK_SIZE_LARGE_FILE if len(text) > 50000 else config.CHUNK_SIZE

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_text(text)
        for chunk in chunks:
            all_documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": source_name,
                        "file_path": str(file_path),
                        "uploaded_at": now_iso,
                        "chunk_id": str(uuid.uuid4()),
                    },
                )
            )

    if not all_documents:
        return {"status": "skipped", "reason": "No documents to ingest", "skipped_files": skipped}

    with _progress_lock:
        _ingest_progress = {"status": "pending", "progress": 0, "total": len(all_documents), "message": "Starting background ingestion..."}

    thread = threading.Thread(target=_run_ingestion_thread, args=(all_documents,), daemon=True)
    thread.start()

    return {
        "status": "queued",
        "total_chunks": len(all_documents),
        "skipped_files": skipped,
        "message": f"Ingestion started in background for {len(all_documents)} chunks. Check /ingest/progress for status.",
    }


def ingest_directory(dir_path: Path) -> list[dict]:
    """Recursively ingest all supported files from a directory."""
    results = []
    for file_path in dir_path.rglob("*"):
        if file_path.is_file():
            results.append(ingest_file(file_path))
    return results


def _extract_zip(archive_path: Path, dest_dir: Path) -> list[Path]:
    extracted = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.namelist():
            # Skip directories
            if member.endswith("/") or member.endswith("\\"):
                continue
            zf.extract(member, dest_dir)
            extracted.append(dest_dir / member)
    return extracted


def _extract_tar(archive_path: Path, dest_dir: Path) -> list[Path]:
    extracted = []
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            tf.extract(member, dest_dir)
            extracted.append(dest_dir / member.path)
    return extracted


def _extract_rar(archive_path: Path, dest_dir: Path) -> list[Path]:
    try:
        import rarfile
    except ImportError:
        raise RuntimeError(
            "RAR support requires the 'rarfile' package. Install it with: pip install rarfile"
        )
    if not rarfile.tool_setup():
        raise RuntimeError(
            "RAR extraction requires unrar/unar tool. "
            "Windows: install WinRAR or download unrar.dll from rarlab.com. "
            "Linux: apt install unrar. macOS: brew install unrar."
        )
    extracted = []
    with rarfile.RarFile(archive_path, "r") as rf:
        for member in rf.infolist():
            if member.is_dir():
                continue
            rf.extract(member, dest_dir)
            extracted.append(dest_dir / member.filename)
    return extracted


def ingest_archive(archive_path: Path) -> list[dict]:
    """Extract an archive and ingest all supported files within it."""
    ext = archive_path.suffix.lower()
    if ext not in config.ARCHIVE_EXTENSIONS:
        return [{"file_name": archive_path.name, "status": "skipped", "reason": f"Not an archive: {ext}"}]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        try:
            if ext == ".zip":
                extracted = _extract_zip(archive_path, tmp)
            elif ext in (".gz", ".tgz", ".tar"):
                extracted = _extract_tar(archive_path, tmp)
            elif ext == ".rar":
                extracted = _extract_rar(archive_path, tmp)
            else:
                return [{"file_name": archive_path.name, "status": "skipped", "reason": f"Unsupported archive: {ext}"}]
        except Exception as e:
            return [{"file_name": archive_path.name, "status": "error", "reason": f"Extraction failed: {e}"}]

        results = []
        for file_path in extracted:
            if not file_path.is_file():
                continue
            file_ext = file_path.suffix.lower()
            if file_ext not in config.SUPPORTED_EXTENSIONS:
                # Skip binary/non-text files inside archives quietly
                continue
            # Prefix source with archive name for clarity
            result = ingest_file(file_path)
            if result["status"] == "ingested":
                result["source_archive"] = archive_path.name
            results.append(result)

        if not results:
            return [{"file_name": archive_path.name, "status": "skipped", "reason": "No supported files found in archive"}]

        total_chunks = sum(r.get("chunks", 0) for r in results if r["status"] == "ingested")
        return [{
            "file_name": archive_path.name,
            "status": "ingested",
            "chunks": total_chunks,
            "files_extracted": len([r for r in results if r["status"] == "ingested"]),
            "files_skipped": len([r for r in results if r["status"] == "skipped"]),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "details": results,
        }]


def list_documents() -> list[dict]:
    """List all documents currently in the vector store."""
    store = get_vector_store()
    try:
        data = store.get(include=["metadatas"])
        seen = {}
        for metadata in (data.get("metadatas") or []):
            source = metadata.get("source", "Unknown")
            if source not in seen:
                seen[source] = {
                    "file_name": source,
                    "uploaded_at": metadata.get("uploaded_at", "Unknown"),
                }
        return list(seen.values())
    except Exception:
        return []


def delete_document(file_name: str) -> dict:
    """Delete all chunks belonging to a file from the vector store."""
    store = get_vector_store()
    try:
        data = store.get(include=["metadatas"])
        ids_to_delete = []
        for doc_id, metadata in zip(data.get("ids", []), data.get("metadatas", []) or data.get("metadata", []) or []):
            if metadata and metadata.get("source") == file_name:
                ids_to_delete.append(doc_id)

        if not ids_to_delete:
            return {"status": "not_found", "file_name": file_name, "chunks_deleted": 0}

        store.delete(ids=ids_to_delete)
        return {"status": "deleted", "file_name": file_name, "chunks_deleted": len(ids_to_delete)}
    except Exception as e:
        return {"status": "error", "file_name": file_name, "error": str(e), "chunks_deleted": 0}
