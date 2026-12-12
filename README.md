<div align="center">

# 📑 Grounded Document Q&A Assistant with Citations
### *Minimal, Transparent Hybrid RAG Engine with Pure NumPy Reranking & Page-Level Verification*

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![NumPy](https://img.shields.io/badge/NumPy-Cosine%20Search-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![SentenceTransformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Gemini](https://img.shields.io/badge/Gemini-3.5%20Flash--Lite-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev)
[![PyMuPDF](https://img.shields.io/badge/PDF%20Parser-PyMuPDF-E34F26?style=for-the-badge)](#)
[![Frontend](https://img.shields.io/badge/UI-HTML%20%7C%20CSS%20%7C%20JS-0F172A?style=for-the-badge)](#)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

<p align="center">
  <b>A clean, beginner-friendly, zero-bloat Hybrid RAG web application built without LangChain or ChromaDB—pairing exact keyword + semantic retrieval with clickable <code>[Source, Page X]</code> citations.</b>
</p>

[Key Features](#-key-features) • [Architecture](#-system-architecture) • [4-Step Pipeline](#-4-step-hybrid-rag-pipeline) • [Dashboard Walkthrough](#-dashboard-walkthrough) • [API Endpoints](#-api-endpoints) • [Quickstart](#-quickstart--local-deployment)

---

</div>

## 📌 Executive Summary & Problem Formulation

Standard RAG prototypes often suffer from three common issues:
1. **Heavy Framework Black Boxes**: Wrapping simple vector search inside LangChain or external vector databases makes the retrieval math hard to read, debug, and explain.
2. **Pure Semantic Blind Spots**: Dense embeddings alone can miss exact section numbers, policy codes, or acronyms (e.g., `Section 4.2`, `ISO-27001`), ranking vague paraphrases ahead of exact matches.
3. **Unverifiable LLM Hallucinations**: Without strict grounding instructions and inspectable evidence scores, users cannot verify whether a claim actually came from their documents.

**Grounded Document Q&A Assistant with Citations** solves these problems from first principles in just two clean Python modules (`rag_engine.py` + `server.py`) and a responsive HTML/CSS/JS dashboard—using **PyMuPDF**, **`all-MiniLM-L6-v2`**, pure **NumPy** cosine + keyword reranking, and **Gemini 3.5 Flash-Lite**.

---

## 🚀 Key Features

* **Zero Heavy Frameworks**: No LangChain, no ChromaDB, and no external vector database—everything runs locally with NumPy matrices and disk persistence (`.index_cache/`).
* **Hybrid Search & Reranking**: Combines 384-dimensional cosine similarity with a stopword-filtered keyword-overlap bonus so exact terms and section numbers rank higher.
* **Strict Grounded Mode (Anti-Hallucination)**: Enforces answering *only* from retrieved PDF excerpts with `[Source, Page X]` citations after every fact—or explicitly replying `"I could not find this in the uploaded documents."`
* **Interactive Citations & Confidence Drawer**: Clicking any `[Source, Page X]` badge expands the **Matched Paragraphs & Confidence Scores** drawer, scrolls to that exact excerpt, and highlights it alongside Hybrid, Semantic, and Keyword scores.
* **Follow-Up Question Support**: Carries forward short-term conversation context so follow-ups like *"How many days can carry over?"* resolve accurately.
* **Resilient Document Management**: Drag-and-drop multi-PDF upload, per-document deletion, persistent disk caching across server restarts, scanned/blank-page detection warnings, and low-confidence alerts.
* **Modern Light & Dark UI**: Clean SaaS workspace layout built with vanilla HTML, CSS, and JavaScript—supporting rich Markdown (headings, tables, ordered/unordered lists, code blocks) and one-click answer copying.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Uploaded PDF Documents"] --> B["Step 1: Page-by-Page Extraction (PyMuPDF)"]
    B --> C["~500-Char Overlapping Chunks + Metadata"]
    B -.-> S["Blank / Scanned Page Notice"]

    C --> D["Step 2: all-MiniLM-L6-v2 Embeddings (384-D)"]
    D --> E["NumPy Matrix + Disk Cache (.index_cache)"]

    Q["User Question + Recent Chat History"] --> F["Follow-Up Query Expansion"]
    F --> G["Step 3: Hybrid Search (NumPy Cosine + Keyword Bonus)"]
    E --> G

    G --> H["Top-4 Matched Excerpts + Score Breakdown"]
    H --> I["Step 4: Gemini 3.5 Flash-Lite (Strict / Flexible Mode)"]
    I --> J["Cited Answer with Clickable Source Pills & Evidence Drawer"]
```

---

## 🔬 4-Step Hybrid RAG Pipeline

1. **Step 1 — Page-by-Page Extraction (`extract_chunks` / `extract_chunks_with_stats`)**
   * Reads each PDF page by page with **PyMuPDF (`pymupdf`)** and normalizes whitespace.
   * Splits text into **~500-character overlapping chunks** (~100-character word-aligned overlap) tagged as `{"text": ..., "source": filename, "page": page_num}`.
   * Reports pages with no selectable text (e.g., scanned image-only pages) so users are notified immediately.

2. **Step 2 — Pure NumPy Vector Index (`build_index`)**
   * Encodes all chunks into 384-dimensional embeddings using **`sentence-transformers` (`all-MiniLM-L6-v2`)**.
   * Stores vectors in a lightweight 2D `float32` **NumPy** matrix and persists them to `.index_cache/` (`chunks.json` + `embeddings.npy`).

3. **Step 3 — Hybrid Search & Reranking (`hybrid_search`)**
   * Computes exact cosine similarity manually via NumPy dot products and L2 norms:
     $$\text{cosine\_similarity} = \frac{A \cdot B}{\|A\| \, \|B\|}$$
   * Adds a **keyword-overlap bonus** (`0.25 × matched_query_terms_ratio`) ignoring common stopwords while preserving section numbers like `4.2` or `7.1`.
   * Returns the top `k=4` chunks with `score`, `semantic_score`, `keyword_score`, and `matched_keywords`.

4. **Step 4 — Grounded Answer Generation (`generate_answer`)**
   * Sends the top 4 matched chunks (and optional last 2 conversation turns for follow-up clarity) to **`gemini-3.5-flash-lite`** via `google-genai`.
   * **Strict Grounded Mode** (`temperature=0.1`) restricts responses strictly to retrieved evidence and cites `[Source, Page X]` after every claim.
   * **Flexible Mode** (`temperature=0.3`) prioritizes document facts with citations while allowing clearly labeled general context.

---

## 🖥️ Dashboard Walkthrough

* **Left Sidebar**:
  * **Drag-and-Drop PDF Uploader** with live indexing progress and scanned-page notifications.
  * **Indexed Knowledge Base Stats** (`PDFs`, `Pages`, `Chunks`), per-document list with individual remove (`×`) buttons, and **Clear All**.
  * **Strict Grounded Mode** toggle switch and **Gemini API Key** status (auto-detects `.env` or accepts a session-only key).
* **Main Workspace**:
  * **Top Bar**: Active grounding mode indicator, indexed totals pill, **Clear Chat** button, and **Light / Dark** theme toggle.
  * **Chat Thread**: Rich Markdown formatting, **Copy** button, low-confidence warning badge when semantic similarity falls below `0.25`, clickable `[Source, Page X]` pills, and the collapsible **View Matched Paragraphs & Confidence Scores** evidence drawer.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the HTML/CSS/JS dashboard (`static/index.html`) |
| `GET` | `/api/status` | Returns indexed PDF/page/chunk counts, document list, skipped pages, and `.env` key status |
| `POST` | `/api/upload` | Parses uploaded PDFs page-by-page, computes embeddings, and saves `.index_cache/` |
| `DELETE` | `/api/documents/{filename}` | Removes a single PDF's chunks & vectors from the index and disk cache |
| `POST` | `/api/clear` | Clears the in-memory index and deletes cached files in `.index_cache/` |
| `POST` | `/api/ask` | Runs hybrid search + Gemini 3.5 Flash-Lite generation and returns answer, matches, and `low_confidence` |

---

## 📂 Project Repository Structure

```text
.
├── rag_engine.py          # Core AI logic (PDF chunking, NumPy embeddings, hybrid search, Gemini)
├── server.py              # FastAPI backend + disk index persistence (.index_cache/)
├── static/
│   ├── index.html         # Clean dashboard layout
│   ├── styles.css         # Responsive light/dark theme styling
│   └── app.js             # Drag-and-drop upload, Markdown renderer, clickable citations
├── requirements.txt       # Minimal Python dependencies
├── .env.example           # Template for your GEMINI_API_KEY
├── .gitignore             # Excludes .env, .hf_cache/, .index_cache/, and __pycache__/
├── LICENSE                # MIT License
└── README.md              # Project documentation
```

---

## ⚡ Quickstart & Local Deployment

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Nivetha15122006/grounded-document-qa-citations.git
cd grounded-document-qa-citations

# (Recommended) Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate      # Windows PowerShell
# source venv/bin/activate    # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Your Gemini API Key
Create a `.env` file from `.env.example`:
```bash
cp .env.example .env
```
Open `.env` and add your key from [Google AI Studio](https://aistudio.google.com/):
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

### 3. Run the Application
```bash
python server.py
```
Then open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser *(or view FastAPI Swagger docs at **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**)*.

---

## 💻 Built By

**Nivetha G** — M.Sc. AI & ML, Coimbatore Institute of Technology

* **GitHub**: [@Nivetha15122006](https://github.com/Nivetha15122006)
