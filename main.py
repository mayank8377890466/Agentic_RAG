from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from ingestion import ingest_file, list_documents, ingest_directory, delete_document, ingest_archive, ingest_files_background, get_ingest_progress
from retrieval import answer_query

app = FastAPI(title="RAG for Automation Framework")


@app.on_event("startup")
async def startup():
    """Warm up embeddings on startup so errors surface immediately."""
    from ingestion import _get_embeddings
    try:
        emb = _get_embeddings()
        emb.embed_query("warmup")
        print(f"Embeddings ready.")
    except Exception as e:
        print(f"WARNING: Embeddings not ready - {e}")
        print("The model will be downloaded on first use (~1.3GB for BGE-large, ~90MB for MiniLM).")
        print("Make sure you have internet access.")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str
    chat_history: list[dict] = []


@app.post("/ingest/file")
async def ingest_single(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No file provided")

    ext = Path(file.filename).suffix.lower()

    content = await file.read()
    if len(content) > config.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(400, f"File exceeds {config.MAX_UPLOAD_SIZE_MB}MB limit")

    file_path = config.UPLOAD_DIR / file.filename
    with open(file_path, "wb") as f:
        f.write(content)

    if ext in config.ARCHIVE_EXTENSIONS:
        results = ingest_archive(file_path)
        return JSONResponse(results)
    if ext not in config.SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    result = ingest_file(file_path)
    return JSONResponse(result)


SYNC_INGEST_THRESHOLD_MB = 5


@app.post("/ingest/files")
async def ingest_multiple(files: list[UploadFile] = File(...)):
    small_files = []
    large_files = []

    for file in files:
        if not file.filename:
            continue
        ext = Path(file.filename).suffix.lower()

        content = await file.read()
        size_mb = len(content) / 1024 / 1024

        if len(content) > config.MAX_UPLOAD_SIZE_BYTES:
            return JSONResponse([{
                "file_name": file.filename,
                "status": "skipped",
                "reason": f"File exceeds {config.MAX_UPLOAD_SIZE_MB}MB limit ({size_mb:.1f}MB)"
            }])
            continue

        file_path = config.UPLOAD_DIR / file.filename
        with open(file_path, "wb") as f:
            f.write(content)

        if size_mb > SYNC_INGEST_THRESHOLD_MB:
            large_files.append((file_path, file.filename))
        else:
            small_files.append((file_path, file.filename, ext))

    results = []

    # Process small files synchronously
    for file_path, filename, ext in small_files:
        if ext in config.ARCHIVE_EXTENSIONS:
            archive_results = ingest_archive(file_path)
            results.extend(archive_results)
        elif ext in config.SUPPORTED_EXTENSIONS:
            results.append(ingest_file(file_path))
        else:
            results.append({"file_name": filename, "status": "skipped", "reason": f"Unsupported type {ext}"})

    # Queue large files for background processing
    if large_files:
        archive_names = [fn for _, fn in large_files]
        bg_result = ingest_files_background(large_files)
        results.append({
            "file_name": ", ".join(archive_names),
            "status": "queued",
            "total_chunks": bg_result["total_chunks"],
            "message": bg_result["message"],
            "progress_endpoint": "/ingest/progress",
        })

    return JSONResponse(results)


@app.post("/ingest/directory")
async def ingest_dir(path: str):
    dir_path = Path(path)
    if not dir_path.exists() or not dir_path.is_dir():
        raise HTTPException(400, f"Directory not found: {path}")
    results = ingest_directory(dir_path)
    return JSONResponse(results)


@app.post("/chat")
async def chat(req: ChatRequest):
    result = answer_query(req.question, req.chat_history)
    return JSONResponse(result)


@app.get("/documents")
async def get_documents():
    try:
        docs = list_documents()
        return JSONResponse(docs)
    except RuntimeError as e:
        raise HTTPException(500, str(e))


@app.delete("/documents/{file_name:path}")
async def delete_doc(file_name: str):
    result = delete_document(file_name)
    return JSONResponse(result)


@app.get("/ingest/progress")
async def ingest_progress():
    return JSONResponse(get_ingest_progress())


@app.get("/")
async def serve_ui():
    index_path = Path(__file__).parent / "static" / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>UI not found</h1>", status_code=404)


@app.get("/health")
async def health():
    return {"status": "ok"}


ui_path = Path(__file__).parent / "static"
if ui_path.exists():
    app.mount("/static", StaticFiles(directory=str(ui_path)), name="static")
