"""
rag_engine.py — Core Retrieval-Augmented Generation (RAG) Engine
==============================================================
A minimal, dependency-light RAG pipeline built from first principles:
  1. Extract  : Read PDFs page-by-page with PyMuPDF (`fitz`) into ~500-char overlapping chunks.
  2. Index    : Embed chunks into a NumPy matrix using `all-MiniLM-L6-v2`.
  3. Retrieve : Hybrid search combining NumPy cosine similarity + keyword-overlap bonus.
  4. Generate : Grounded answer generation with `gemini-2.5-flash` and `[Source, Page X]` citations.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf as fitz  # PyMuPDF
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables from a local `.env` file (if present).
load_dotenv()

# Ensure Hugging Face has a writable cache directory (handles Windows setups
# where `~/.cache` may have restricted permissions) and disable `hf_xet` /
# symlink warnings for reliable standard HTTPS model downloads on Windows.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
_default_cache = Path.home() / ".cache"
if "HF_HOME" not in os.environ:
    try:
        (_default_cache / "huggingface").mkdir(parents=True, exist_ok=True)
    except OSError:
        _local_hf_cache = Path(__file__).resolve().parent / ".hf_cache"
        _local_hf_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(_local_hf_cache)

from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration Constants
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GENERATION_MODEL_NAME = "gemini-3.5-flash-lite"

# Common English stopwords ignored during keyword-overlap scoring so frequent
# filler words ("the", "is", "what") do not inflate exact-match bonuses.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do",
    "does", "for", "from", "had", "has", "have", "how", "i", "in", "is",
    "it", "its", "of", "on", "or", "that", "the", "their", "them", "there",
    "these", "this", "those", "to", "was", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
}

# Module-level cache so the SentenceTransformer model is loaded only once.
_EMBEDDING_MODEL: SentenceTransformer | None = None


def _get_embedding_model() -> SentenceTransformer:
    """Lazy-load and cache the `all-MiniLM-L6-v2` embedding model."""
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        _EMBEDDING_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _EMBEDDING_MODEL


def _clean_text(text: str) -> str:
    """
    Normalize whitespace from raw PDF page text while keeping content intact.
    Collapses repeated spaces/newlines into single spaces for cleaner chunks.
    """
    return re.sub(r"\s+", " ", text).strip()


def _split_into_chunks(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[str]:
    """
    Split a page's text into ~`chunk_size`-character overlapping slices.

    Why overlap?
    If a key sentence sits right on a boundary, overlapping characters ensure
    that context is preserved across adjacent chunks.
    """
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # If we are not at the end of the text, try snapping `end` backward to
        # the nearest space so we do not split a word right in the middle.
        if end < text_length:
            last_space = text.rfind(" ", start + chunk_size // 2, end)
            if last_space != -1:
                end = last_space

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        # Stop once we reach the end of the page text.
        if end >= text_length:
            break

        # Step forward by (chunk_size - overlap), ensuring forward progress.
        next_start = max(end - overlap, start + 1)
        if next_start < text_length and text[next_start] != " ":
            # Align the overlap start to a word boundary when possible.
            space_after = text.find(" ", next_start, end)
            if space_after != -1:
                next_start = space_after + 1
        start = next_start

    return chunks


# ---------------------------------------------------------------------------
# Step 1: Extract & Chunk PDFs Page by Page
# ---------------------------------------------------------------------------
def _parse_pdfs(
    pdf_files: list[Any],
    chunk_size: int = 500,
    overlap: int = 100,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Shared internal parser returning `(chunks, skipped_pages)` so `extract_chunks`
    stays backward-compatible while `extract_chunks_with_stats` exposes skipped pages.
    """
    all_chunks: list[dict[str, Any]] = []
    skipped_pages: list[dict[str, Any]] = []

    for pdf_file in pdf_files:
        # Handle both local file paths and uploaded binary file-like objects.
        if isinstance(pdf_file, (str, os.PathLike)):
            filename = os.path.basename(os.fspath(pdf_file))
            doc = fitz.open(os.fspath(pdf_file))
        else:
            filename = getattr(pdf_file, "name", "uploaded_document.pdf")
            # Reset pointer in case the file object was read previously.
            if hasattr(pdf_file, "seek"):
                pdf_file.seek(0)
            pdf_bytes = pdf_file.read()
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        empty_page_nums: list[int] = []
        try:
            # Iterate through every page (1-indexed for human-readable citations).
            for page_index in range(len(doc)):
                page_num = page_index + 1
                raw_text = doc[page_index].get_text("text")
                cleaned_text = _clean_text(raw_text)

                if not cleaned_text:
                    # Track blank or scanned image-only pages without selectable text.
                    empty_page_nums.append(page_num)
                    continue

                page_chunks = _split_into_chunks(
                    cleaned_text,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )

                for chunk_text in page_chunks:
                    all_chunks.append(
                        {
                            "text": chunk_text,
                            "source": filename,
                            "page": page_num,
                        }
                    )
        finally:
            doc.close()

        if empty_page_nums:
            skipped_pages.append({"source": filename, "pages": empty_page_nums})

    return all_chunks, skipped_pages


def extract_chunks(
    pdf_files: list[Any],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict[str, Any]]:
    """
    Read each uploaded or local PDF page by page and split into overlapping chunks.

    Args:
        pdf_files: List of file paths (`str`/`Path`) or binary file-like objects.
        chunk_size: Target maximum length of each chunk in characters (~500).
        overlap: Number of overlapping characters between consecutive chunks (~100).

    Returns:
        List of chunk dictionaries:
        `{"text": str, "source": str, "page": int}`
    """
    chunks, _ = _parse_pdfs(pdf_files, chunk_size=chunk_size, overlap=overlap)
    return chunks


def extract_chunks_with_stats(
    pdf_files: list[Any],
    chunk_size: int = 500,
    overlap: int = 100,
) -> dict[str, Any]:
    """
    Same as `extract_chunks()`, but also reports pages that had no selectable
    text (for example, blank or scanned image-only pages).
    """
    chunks, skipped_pages = _parse_pdfs(pdf_files, chunk_size=chunk_size, overlap=overlap)
    return {"chunks": chunks, "skipped_pages": skipped_pages}


# ---------------------------------------------------------------------------
# Step 2: Build Vector Index with Sentence-Transformers & NumPy
# ---------------------------------------------------------------------------
def build_index(chunks: list[dict[str, Any]]) -> np.ndarray:
    """
    Convert all extracted text chunks into a 2D NumPy embedding matrix.

    Args:
        chunks: List of chunk dicts produced by `extract_chunks()`.

    Returns:
        NumPy float32 array of shape `(num_chunks, 384)`.
    """
    if not chunks:
        return np.empty((0, 384), dtype=np.float32)

    model = _get_embedding_model()
    texts = [chunk["text"] for chunk in chunks]

    # Encode all chunk texts into dense semantic vectors.
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


# ---------------------------------------------------------------------------
# Step 3: Hybrid Search (NumPy Cosine Similarity + Keyword-Overlap Bonus)
# ---------------------------------------------------------------------------
def _tokenize_for_keywords(text: str) -> set[str]:
    """
    Extract meaningful lowercase tokens (words and section numbers like `4.2` or `3.1.4`)
    while filtering out common stopwords.
    """
    raw_tokens = re.findall(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*", text.lower())
    return {
        tok
        for tok in raw_tokens
        if tok not in STOPWORDS and (len(tok) > 1 or tok.isdigit())
    }


def hybrid_search(
    query: str,
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    top_k: int = 4,
    keyword_weight: float = 0.25,
) -> list[dict[str, Any]]:
    """
    Retrieve the most relevant chunks using a hybrid score:
      final_score = cosine_similarity + (keyword_weight * keyword_overlap_ratio)

    Why hybrid?
    - Cosine similarity captures semantic meaning (synonyms, paraphrasing).
    - The keyword-overlap bonus boosts exact identifiers, acronyms, and
      section numbers (e.g. "Section 4.2", "ISO-27001", "Form 10-K").

    Args:
        query: User's natural-language question.
        chunks: Indexed chunk dictionaries.
        embeddings: 2D NumPy array from `build_index()`.
        top_k: Number of top-ranked chunks to return (default: 4).
        keyword_weight: Maximum bonus added when all query keywords match.

    Returns:
        Top `top_k` chunk dicts augmented with `score`, `semantic_score`,
        `keyword_score`, and `matched_keywords`.
    """
    if not query.strip() or not chunks or embeddings.size == 0:
        return []

    model = _get_embedding_model()

    # 1. Embed the user query into a 1D vector of shape (384,).
    query_vec = np.asarray(
        model.encode([query], convert_to_numpy=True, show_progress_bar=False)[0],
        dtype=np.float32,
    )

    # 2. Compute cosine similarity manually with NumPy:
    #    cos(theta) = (A . B) / (||A|| * ||B||)
    dot_products = embeddings @ query_vec
    chunk_norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query_vec)
    cosine_scores = dot_products / np.maximum(chunk_norms * query_norm, 1e-10)

    # 3. Compute exact keyword-overlap bonus for each chunk.
    query_tokens = _tokenize_for_keywords(query)
    results: list[dict[str, Any]] = []

    for idx, chunk in enumerate(chunks):
        semantic_score = float(cosine_scores[idx])

        if query_tokens:
            chunk_tokens = _tokenize_for_keywords(chunk["text"])
            matched = sorted(query_tokens & chunk_tokens)
            keyword_overlap = len(matched) / len(query_tokens)
        else:
            matched = []
            keyword_overlap = 0.0

        keyword_bonus = keyword_weight * keyword_overlap
        combined_score = semantic_score + keyword_bonus

        results.append(
            {
                "text": chunk["text"],
                "source": chunk["source"],
                "page": chunk["page"],
                "score": round(combined_score, 4),
                "semantic_score": round(semantic_score, 4),
                "keyword_score": round(keyword_overlap, 4),
                "matched_keywords": matched,
            }
        )

    # 4. Sort descending by final hybrid score and return the top_k matches.
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]


# ---------------------------------------------------------------------------
# Step 4: Grounded Answer Generation with Gemini 3.5 Flash-Lite
# ---------------------------------------------------------------------------
_FOLLOWUP_HINTS = {
    "it", "its", "they", "them", "their", "this", "that", "these", "those",
    "he", "she", "more", "else", "above", "previous", "second", "third",
    "first", "elaborate", "explain", "clarify", "continue",
}


def build_retrieval_query(
    query: str,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    """
    Expand short or referential follow-up questions (e.g. "Explain the second point")
    with the previous user question so `hybrid_search()` still retrieves the right topic.
    """
    cleaned = query.strip()
    if not chat_history:
        return cleaned

    tokens = set(re.findall(r"[a-z0-9]+", cleaned.lower()))
    is_followup = len(tokens) <= 6 or bool(tokens & _FOLLOWUP_HINTS)
    if not is_followup:
        return cleaned

    # Find the most recent prior user question to carry forward topic context.
    for msg in reversed(chat_history):
        if msg.get("role") == "user" and msg.get("content", "").strip():
            prev_query = msg["content"].strip()
            if prev_query.lower() != cleaned.lower():
                return f"{prev_query} {cleaned}"
            break

    return cleaned


def generate_answer(
    query: str,
    top_chunks: list[dict[str, Any]],
    strict_mode: bool = True,
    api_key: str | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    """
    Generate a cited answer using `gemini-3.5-flash-lite` grounded on `top_chunks`.

    Args:
        query: User's question.
        top_chunks: Top matching chunks returned by `hybrid_search()`.
        strict_mode: When True, instructs Gemini to answer ONLY from the
                     retrieved chunks and refuse if facts are missing.
        api_key: Optional Gemini API key override; falls back to `GEMINI_API_KEY`.
        chat_history: Optional recent turns `[{"role": "user"|"assistant", "content": ...}]`
                      used only to resolve follow-up references cleanly.

    Returns:
        Model-generated answer string with `[Source, Page X]` citations.
    """
    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to your `.env` file or enter it in the sidebar."
        )

    if not top_chunks:
        return "I could not find this in the uploaded documents."

    # Format retrieved chunks clearly so Gemini sees exact source & page metadata.
    context_blocks = []
    for i, chunk in enumerate(top_chunks, start=1):
        context_blocks.append(
            f"[Excerpt {i} | Source: {chunk['source']}, Page {chunk['page']}]\n"
            f"{chunk['text']}"
        )
    formatted_context = "\n\n---\n\n".join(context_blocks)

    # Include up to the last 4 messages (2 Q&A turns) so follow-ups make sense.
    history_section = ""
    if chat_history:
        recent_turns = []
        for msg in chat_history[-4:]:
            role_label = "User" if msg.get("role") == "user" else "Assistant"
            content = (msg.get("content") or "").strip()
            if content:
                recent_turns.append(f"{role_label}: {content[:500]}")
        if recent_turns:
            history_section = (
                "Recent Conversation (use ONLY to understand what pronouns or "
                "follow-up references mean — all facts must still come from the "
                "Document Excerpts below):\n"
                + "\n".join(recent_turns)
                + "\n\n"
            )

    if strict_mode:
        system_instruction = (
            "You are a precise, strictly grounded document Q&A assistant.\n"
            "Rules you MUST follow:\n"
            "1. Answer ONLY using facts explicitly stated in the provided Document Excerpts.\n"
            "2. Do NOT use outside knowledge, assumptions, or unstated extrapolation.\n"
            "3. Cite the exact source and page right after EVERY factual claim using "
            "the exact format [Source, Page X], e.g. [policy.pdf, Page 3].\n"
            "4. If the provided excerpts do not contain enough information to answer "
            "the question, respond with exactly:\n"
            "\"I could not find this in the uploaded documents.\""
        )
        temperature = 0.1
    else:
        system_instruction = (
            "You are a helpful document Q&A assistant.\n"
            "Rules:\n"
            "1. Base your answer primarily on the provided Document Excerpts and cite "
            "each document fact in the format [Source, Page X], e.g. [report.pdf, Page 2].\n"
            "2. If helpful context beyond the documents is included, clearly state that "
            "it is general background rather than from the uploaded PDFs."
        )
        temperature = 0.3

    user_prompt = (
        f"{history_section}"
        f"Document Excerpts:\n\n{formatted_context}\n\n"
        f"Question: {query}\n\n"
        "Provide a clear, well-structured answer with [Source, Page X] citations:"
    )

    client = genai.Client(api_key=resolved_key)
    response = client.models.generate_content(
        model=GENERATION_MODEL_NAME,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        ),
    )

    answer_text = (response.text or "").strip()
    if not answer_text:
        return "I could not find this in the uploaded documents."
    return answer_text
