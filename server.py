"""
server.py — Lightweight FastAPI Backend for Grounded Document Q&A
=================================================================
Serves the clean HTML/CSS/JS dashboard (`static/`) and exposes simple JSON
endpoints wired directly to `rag_engine.py`:
  - GET    /api/status               : Current indexed PDFs, pages, chunks & API key status
  - POST   /api/upload               : Parse uploaded PDFs page-by-page & persist NumPy index
  - DELETE /api/documents/{filename} : Remove a single PDF from the index
  - POST   /api/clear                : Clear the entire document index
  - POST   /api/ask                  : Run hybrid search + Gemini 3.5 Flash-Lite cited generation
"""

from __future__ import annotations

import io
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_engine import (
    build_index,
    build_retrieval_query,
    extract_chunks_with_stats,
    generate_answer,
    hybrid_search,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_CACHE_DIR = BASE_DIR / ".index_cache"
CHUNKS_CACHE_PATH = INDEX_CACHE_DIR / "chunks.json"
EMBEDDINGS_CACHE_PATH = INDEX_CACHE_DIR / "embeddings.npy"

# Minimum semantic cosine similarity before flagging a low-confidence warning.
LOW_CONFIDENCE_THRESHOLD = 0.25

app = FastAPI(
    title="Grounded Document Q&A Assistant with Citations",
    version="1.1.0",
)

# Serve CSS, JS, and frontend assets from `/static`.
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# In-Memory + Disk-Persisted Knowledge Base State
# ---------------------------------------------------------------------------
knowledge_base: dict[str, Any] = {
    "chunks": [],
    "embeddings": np.empty((0, 384), dtype=np.float32),
    "doc_stats": {},
    "skipped_pages": {},  # {filename: [page_num, ...]}
}


class AskRequest(BaseModel):
    query: str
    strict_mode: bool = True
    top_k: int = 4
    api_key: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)


def _compute_doc_stats(chunks: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Aggregate indexed page count and chunk count per PDF filename."""
    pages_by_doc: dict[str, set[int]] = defaultdict(set)
    chunks_by_doc: dict[str, int] = defaultdict(int)

    for chunk in chunks:
        src = chunk["source"]
        pages_by_doc[src].add(chunk["page"])
        chunks_by_doc[src] += 1

    return {
        src: {"pages": len(pages_by_doc[src]), "chunks": chunks_by_doc[src]}
        for src in chunks_by_doc
    }


def _save_index_to_disk() -> None:
    """Persist chunks, skipped-page metadata, and NumPy embeddings to `.index_cache/`."""
    if not knowledge_base["chunks"]:
        for path in (CHUNKS_CACHE_PATH, EMBEDDINGS_CACHE_PATH):
            if path.exists():
                path.unlink()
        return

    INDEX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "chunks": knowledge_base["chunks"],
        "skipped_pages": knowledge_base["skipped_pages"],
    }
    CHUNKS_CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")
    np.save(EMBEDDINGS_CACHE_PATH, knowledge_base["embeddings"])


def _load_index_from_disk() -> None:
    """Restore previously indexed PDFs on server startup if cached files exist."""
    if not (CHUNKS_CACHE_PATH.exists() and EMBEDDINGS_CACHE_PATH.exists()):
        return

    try:
        saved = json.loads(CHUNKS_CACHE_PATH.read_text(encoding="utf-8"))
        chunks = saved.get("chunks", [])
        skipped_pages = saved.get("skipped_pages", {})
        embeddings = np.asarray(np.load(EMBEDDINGS_CACHE_PATH), dtype=np.float32)

        if chunks and embeddings.shape[0] == len(chunks):
            knowledge_base["chunks"] = chunks
            knowledge_base["embeddings"] = embeddings
            knowledge_base["doc_stats"] = _compute_doc_stats(chunks)
            knowledge_base["skipped_pages"] = skipped_pages
    except Exception:
        # Ignore corrupted cache and start clean.
        knowledge_base["chunks"] = []
        knowledge_base["embeddings"] = np.empty((0, 384), dtype=np.float32)
        knowledge_base["doc_stats"] = {}
        knowledge_base["skipped_pages"] = {}


def _filter_out_sources(
    sources_to_remove: set[str],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Return `(remaining_chunks, remaining_embeddings)` excluding `sources_to_remove`."""
    existing_chunks = knowledge_base["chunks"]
    existing_embeddings = knowledge_base["embeddings"]
    if not existing_chunks:
        return [], np.empty((0, 384), dtype=np.float32)

    keep_indices = [
        idx
        for idx, chunk in enumerate(existing_chunks)
        if chunk["source"] not in sources_to_remove
    ]
    if not keep_indices:
        return [], np.empty((0, 384), dtype=np.float32)

    kept_chunks = [existing_chunks[idx] for idx in keep_indices]
    kept_embeddings = existing_embeddings[keep_indices]
    return kept_chunks, kept_embeddings


def _status_payload() -> dict[str, Any]:
    """Build a consistent status dictionary for the dashboard."""
    doc_stats = knowledge_base["doc_stats"]
    skipped_pages = knowledge_base["skipped_pages"]
    return {
        "total_docs": len(doc_stats),
        "total_pages": sum(item["pages"] for item in doc_stats.values()),
        "total_chunks": len(knowledge_base["chunks"]),
        "documents": [
            {
                "name": name,
                "pages": stats["pages"],
                "chunks": stats["chunks"],
                "skipped_pages": skipped_pages.get(name, []),
            }
            for name, stats in doc_stats.items()
        ],
        "skipped_pages": [
            {"source": name, "pages": pages}
            for name, pages in skipped_pages.items()
            if pages
        ],
        "has_env_api_key": bool(os.getenv("GEMINI_API_KEY")),
    }


# Restore persisted knowledge base (if any) when module loads.
_load_index_from_disk()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def serve_dashboard() -> FileResponse:
    """Serve the main HTML dashboard."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    """Return current knowledge-base counts and API key availability."""
    return _status_payload()


@app.post("/api/upload")
async def upload_pdfs(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """
    Extract ~500-char overlapping chunks from uploaded PDFs and update the
    persisted NumPy embedding index. Re-uploading a file replaces its chunks.
    """
    if not files:
        raise HTTPException(status_code=400, detail="Please select at least one PDF file.")

    memory_files: list[io.BytesIO] = []
    uploaded_names: set[str] = set()

    for upload in files:
        filename = os.path.basename(upload.filename or "document.pdf")
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{filename}'. Only PDF files are allowed.",
            )
        raw_bytes = await upload.read()
        if not raw_bytes:
            continue

        buffer = io.BytesIO(raw_bytes)
        buffer.name = filename
        memory_files.append(buffer)
        uploaded_names.add(filename)

    if not memory_files:
        raise HTTPException(status_code=400, detail="Uploaded PDF files were empty.")

    parsed = extract_chunks_with_stats(memory_files)
    new_chunks = parsed["chunks"]
    new_skipped = {item["source"]: item["pages"] for item in parsed["skipped_pages"]}

    if not new_chunks:
        raise HTTPException(
            status_code=422,
            detail=(
                "No selectable text could be extracted from the uploaded PDF(s). "
                "The file may contain scanned images without an OCR text layer."
            ),
        )

    new_embeddings = build_index(new_chunks)

    kept_chunks, kept_embeddings = _filter_out_sources(uploaded_names)
    if kept_chunks:
        combined_chunks = kept_chunks + new_chunks
        combined_embeddings = np.vstack([kept_embeddings, new_embeddings])
    else:
        combined_chunks = new_chunks
        combined_embeddings = new_embeddings

    # Merge skipped-page map for active documents.
    updated_skipped = {
        name: pages
        for name, pages in knowledge_base["skipped_pages"].items()
        if name not in uploaded_names
    }
    updated_skipped.update(new_skipped)

    knowledge_base["chunks"] = combined_chunks
    knowledge_base["embeddings"] = combined_embeddings
    knowledge_base["doc_stats"] = _compute_doc_stats(combined_chunks)
    knowledge_base["skipped_pages"] = updated_skipped
    _save_index_to_disk()

    return _status_payload()


@app.delete("/api/documents/{filename}")
def remove_document(filename: str) -> dict[str, Any]:
    """Remove a single PDF from the index and update persisted cache."""
    if filename not in knowledge_base["doc_stats"]:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")

    kept_chunks, kept_embeddings = _filter_out_sources({filename})
    knowledge_base["chunks"] = kept_chunks
    knowledge_base["embeddings"] = kept_embeddings
    knowledge_base["doc_stats"] = _compute_doc_stats(kept_chunks)
    knowledge_base["skipped_pages"].pop(filename, None)
    _save_index_to_disk()

    return _status_payload()


@app.post("/api/clear")
def clear_index() -> dict[str, Any]:
    """Reset the knowledge base in memory and remove cached files from disk."""
    knowledge_base["chunks"] = []
    knowledge_base["embeddings"] = np.empty((0, 384), dtype=np.float32)
    knowledge_base["doc_stats"] = {}
    knowledge_base["skipped_pages"] = {}
    _save_index_to_disk()
    return _status_payload()


@app.post("/api/ask")
def ask_question(payload: AskRequest) -> dict[str, Any]:
    """Run hybrid search and generate a cited answer using Gemini 3.5 Flash-Lite."""
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if not knowledge_base["chunks"]:
        raise HTTPException(
            status_code=400,
            detail="No documents are indexed yet. Upload at least one PDF first.",
        )

    # Expand short follow-up queries using recent user context for better retrieval.
    retrieval_query = build_retrieval_query(query, payload.history)

    top_chunks = hybrid_search(
        query=retrieval_query,
        chunks=knowledge_base["chunks"],
        embeddings=knowledge_base["embeddings"],
        top_k=payload.top_k,
    )

    low_confidence = (not top_chunks) or (
        top_chunks[0]["semantic_score"] < LOW_CONFIDENCE_THRESHOLD
    )

    try:
        answer = generate_answer(
            query=query,
            top_chunks=top_chunks,
            strict_mode=payload.strict_mode,
            api_key=payload.api_key or None,
            chat_history=payload.history,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc

    return {
        "answer": answer,
        "matches": top_chunks,
        "strict_mode": payload.strict_mode,
        "low_confidence": low_confidence,
    }


if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
