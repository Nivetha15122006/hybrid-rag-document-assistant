/* ==========================================================================
   app.js — Grounded Document Q&A Dashboard Client Logic
   ========================================================================== */

const els = {
  sidebar: document.getElementById("sidebar"),
  sidebarBackdrop: document.getElementById("sidebarBackdrop"),
  openSidebarBtn: document.getElementById("openSidebarBtn"),
  closeSidebarBtn: document.getElementById("closeSidebarBtn"),

  dropzone: document.getElementById("dropzone"),
  pdfInput: document.getElementById("pdfInput"),
  uploadStatus: document.getElementById("uploadStatus"),

  statDocs: document.getElementById("statDocs"),
  statPages: document.getElementById("statPages"),
  statChunks: document.getElementById("statChunks"),
  docList: document.getElementById("docList"),
  clearIndexBtn: document.getElementById("clearIndexBtn"),

  strictModeToggle: document.getElementById("strictModeToggle"),
  modePill: document.getElementById("modePill"),
  indexPill: document.getElementById("indexPill"),

  envKeyBadge: document.getElementById("envKeyBadge"),
  manualKeyBox: document.getElementById("manualKeyBox"),
  apiKeyInput: document.getElementById("apiKeyInput"),

  themeToggleBtn: document.getElementById("themeToggleBtn"),
  themeIcon: document.getElementById("themeIcon"),
  clearChatBtn: document.getElementById("clearChatBtn"),

  chatScroll: document.getElementById("chatScroll"),
  emptyState: document.getElementById("emptyState"),
  starterPrompts: document.getElementById("starterPrompts"),
  chatMessages: document.getElementById("chatMessages"),

  askForm: document.getElementById("askForm"),
  queryInput: document.getElementById("queryInput"),
  sendBtn: document.getElementById("sendBtn"),
};

const state = {
  totalChunks: 0,
  hasMessages: false,
  isBusy: false,
  history: [], // [{ role: "user" | "assistant", content: "..." }]
};

// Stores raw answer text by message ID for the Copy button.
const rawAnswerStore = new Map();
let nextMessageId = 1;

// --------------------------------------------------------------------------
// Helpers & Rich Markdown Formatter
// --------------------------------------------------------------------------
function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatInlineMarkdown(escapedText) {
  let out = escapedText;

  // Inline code (`...`)
  out = out.replace(/`([^`\n]+)`/g, "<code>$1</code>");

  // Bold (**...**)
  out = out.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");

  // Italic (*...*)
  out = out.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");

  // Clickable `[Source, Page X]` citation pills
  out = out.replace(
    /\[([^\]\n]+?),\s*Page\s*(\d+)\]/g,
    (_, src, page) => {
      const cleanSrc = src.trim();
      return `<button type="button" class="cite-pill" data-source="${cleanSrc}" data-page="${page}" title="Jump to matched excerpt">[${cleanSrc}, Page ${page}]</button>`;
    }
  );

  return out;
}

function splitTableRow(line) {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split("|").map((cell) => cell.trim());
}

function isTableSeparator(line) {
  const trimmed = line.trim();
  if (!trimmed.includes("|") && !trimmed.includes("-")) return false;
  const cells = splitTableRow(trimmed);
  return cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

function renderTextBlockHtml(escapedSegment) {
  const lines = escapedSegment.split(/\r?\n/);
  const blocks = [];
  let listType = null; // "ul" | "ol" | null

  const closeList = () => {
    if (listType) {
      blocks.push(`</${listType}>`);
      listType = null;
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();

    if (!trimmed) {
      closeList();
      continue;
    }

    // Markdown Table: header row + separator row (`| --- | --- |`)
    if (
      trimmed.includes("|") &&
      i + 1 < lines.length &&
      isTableSeparator(lines[i + 1])
    ) {
      closeList();
      const headers = splitTableRow(trimmed);
      let tableHtml = '<div class="table-wrap"><table><thead><tr>';
      tableHtml += headers
        .map((h) => `<th>${formatInlineMarkdown(h)}</th>`)
        .join("");
      tableHtml += "</tr></thead><tbody>";

      i += 2; // Skip header & separator rows
      while (i < lines.length && lines[i].trim().includes("|")) {
        const rowCells = splitTableRow(lines[i]);
        tableHtml += "<tr>";
        for (let c = 0; c < headers.length; c++) {
          tableHtml += `<td>${formatInlineMarkdown(rowCells[c] || "")}</td>`;
        }
        tableHtml += "</tr>";
        i++;
      }
      i--; // Step back once so the outer loop increments properly
      tableHtml += "</tbody></table></div>";
      blocks.push(tableHtml);
      continue;
    }

    // Headings (#, ##, ###, ####)
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (headingMatch) {
      closeList();
      const level = Math.min(4, Math.max(2, headingMatch[1].length + 1));
      blocks.push(
        `<h${level}>${formatInlineMarkdown(headingMatch[2])}</h${level}>`
      );
      continue;
    }

    // Unordered list (- or *)
    const ulMatch = trimmed.match(/^[-*]\s+(.*)$/);
    if (ulMatch) {
      if (listType !== "ul") {
        closeList();
        blocks.push("<ul>");
        listType = "ul";
      }
      blocks.push(`<li>${formatInlineMarkdown(ulMatch[1])}</li>`);
      continue;
    }

    // Ordered list (1. , 2. , ...)
    const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
    if (olMatch) {
      if (listType !== "ol") {
        closeList();
        blocks.push("<ol>");
        listType = "ol";
      }
      blocks.push(`<li>${formatInlineMarkdown(olMatch[1])}</li>`);
      continue;
    }

    // Regular paragraph
    closeList();
    blocks.push(`<p>${formatInlineMarkdown(trimmed)}</p>`);
  }

  closeList();
  return blocks.join("");
}

/**
 * Safely render Markdown (fenced code, headings, tables, ordered/unordered lists,
 * bold/italic, inline code) and interactive `[Source, Page X]` citation buttons.
 */
function formatAnswerHtml(rawText) {
  const escaped = escapeHtml(rawText);
  const codeBlockRegex = /```[a-zA-Z0-9_-]*\r?\n([\s\S]*?)```/g;
  const parts = [];
  let lastIndex = 0;
  let match;

  while ((match = codeBlockRegex.exec(escaped)) !== null) {
    if (match.index > lastIndex) {
      parts.push(renderTextBlockHtml(escaped.slice(lastIndex, match.index)));
    }
    parts.push(`<pre><code>${match[1].trimEnd()}</code></pre>`);
    lastIndex = codeBlockRegex.lastIndex;
  }

  if (lastIndex < escaped.length) {
    parts.push(renderTextBlockHtml(escaped.slice(lastIndex)));
  }

  return parts.join("") || `<p>${formatInlineMarkdown(escaped)}</p>`;
}

function setUploadStatus(message, type = "info") {
  if (!message) {
    els.uploadStatus.hidden = true;
    els.uploadStatus.textContent = "";
    els.uploadStatus.className = "upload-status";
    return;
  }
  els.uploadStatus.hidden = false;
  els.uploadStatus.textContent = message;
  els.uploadStatus.className = `upload-status ${type}`;
}

function updateComposerState() {
  const ready = state.totalChunks > 0 && !state.isBusy;
  els.queryInput.disabled = state.totalChunks === 0 || state.isBusy;
  els.sendBtn.disabled = !ready || els.queryInput.value.trim().length === 0;
  els.queryInput.placeholder =
    state.totalChunks > 0
      ? "Ask a question or follow-up about your uploaded PDFs..."
      : "Upload a PDF in the sidebar to ask questions...";
}

function syncModeUI() {
  const strict = els.strictModeToggle.checked;
  if (strict) {
    els.modePill.className = "pill pill-strict";
    els.modePill.innerHTML =
      '<span class="pill-dot"></span> Strict Grounded Mode';
  } else {
    els.modePill.className = "pill pill-flex";
    els.modePill.innerHTML = '<span class="pill-dot"></span> Flexible Mode';
  }
}

function applyStatusPayload(data) {
  state.totalChunks = data.total_chunks || 0;

  els.statDocs.textContent = data.total_docs ?? 0;
  els.statPages.textContent = data.total_pages ?? 0;
  els.statChunks.textContent = state.totalChunks;

  if (state.totalChunks > 0) {
    const pdfWord = data.total_docs === 1 ? "PDF" : "PDFs";
    els.indexPill.textContent = `${data.total_docs} ${pdfWord} · ${data.total_pages} pages · ${state.totalChunks} chunks`;
    els.clearIndexBtn.hidden = false;
    els.starterPrompts.hidden = false;
  } else {
    els.indexPill.textContent = "No PDFs indexed";
    els.clearIndexBtn.hidden = true;
    els.starterPrompts.hidden = true;
  }

  // Render indexed document list with per-PDF remove buttons
  if (!data.documents || data.documents.length === 0) {
    els.docList.innerHTML =
      '<div class="doc-empty">No PDFs indexed yet.</div>';
  } else {
    els.docList.innerHTML = data.documents
      .map((doc) => {
        const safeName = escapeHtml(doc.name);
        const skippedNote =
          doc.skipped_pages && doc.skipped_pages.length > 0
            ? ` · ${doc.skipped_pages.length} skipped`
            : "";
        return `
          <div class="doc-item" title="${safeName}">
            <div class="doc-info">
              <span class="doc-name">${safeName}</span>
              <span class="doc-meta">${doc.pages}p &middot; ${doc.chunks}c${skippedNote}</span>
            </div>
            <button
              type="button"
              class="doc-remove-btn"
              data-filename="${safeName}"
              title="Remove ${safeName}"
              aria-label="Remove ${safeName}"
            >&times;</button>
          </div>
        `;
      })
      .join("");
  }

  // API key indicator
  if (data.has_env_api_key) {
    els.envKeyBadge.hidden = false;
    els.manualKeyBox.hidden = true;
  } else {
    els.envKeyBadge.hidden = true;
    els.manualKeyBox.hidden = false;
  }

  updateComposerState();
}

// --------------------------------------------------------------------------
// API Calls
// --------------------------------------------------------------------------
async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) return;
    const data = await res.json();
    applyStatusPayload(data);

    // Show non-blocking notice if restored docs had scanned/empty pages
    const totalSkipped = (data.skipped_pages || []).reduce(
      (acc, item) => acc + item.pages.length,
      0
    );
    if (totalSkipped > 0) {
      setUploadStatus(
        `Note: ${totalSkipped} page(s) had no selectable text (may be scanned images).`,
        "warning"
      );
    }
  } catch {
    // Ignore transient startup checks
  }
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []).filter((f) =>
    f.name.toLowerCase().endsWith(".pdf")
  );
  if (files.length === 0) {
    setUploadStatus("Please select valid PDF (.pdf) files.", "error");
    return;
  }

  const formData = new FormData();
  files.forEach((file) => formData.append("files", file));

  state.isBusy = true;
  updateComposerState();
  setUploadStatus(
    `Reading ${files.length} PDF${files.length > 1 ? "s" : ""} & generating embeddings...`,
    "loading"
  );

  try {
    const res = await fetch("/api/upload", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Failed to process uploaded PDFs.");
    }
    applyStatusPayload(data);

    const uploadedNames = new Set(files.map((f) => f.name));
    const skippedCount = (data.skipped_pages || [])
      .filter((item) => uploadedNames.has(item.source))
      .reduce((acc, item) => acc + item.pages.length, 0);

    if (skippedCount > 0) {
      setUploadStatus(
        `Indexed ${files.length} file(s). Note: ${skippedCount} page(s) had no selectable text (may be scanned images).`,
        "warning"
      );
    } else {
      setUploadStatus(
        `Indexed ${files.length} file${files.length > 1 ? "s" : ""} successfully.`
      );
    }
  } catch (err) {
    setUploadStatus(err.message, "error");
  } finally {
    state.isBusy = false;
    els.pdfInput.value = "";
    updateComposerState();
  }
}

async function removeDocument(filename) {
  if (state.isBusy) return;
  try {
    const res = await fetch(
      `/api/documents/${encodeURIComponent(filename)}`,
      { method: "DELETE" }
    );
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Could not remove document.");
    }
    applyStatusPayload(data);
    setUploadStatus(`Removed ${filename}.`);
  } catch (err) {
    setUploadStatus(err.message, "error");
  }
}

async function clearIndex() {
  try {
    const res = await fetch("/api/clear", { method: "POST" });
    const data = await res.json();
    applyStatusPayload(data);
    setUploadStatus("");
  } catch {
    setUploadStatus("Could not clear index.", "error");
  }
}

function appendUserMessage(query) {
  state.hasMessages = true;
  els.emptyState.hidden = true;
  els.chatMessages.hidden = false;
  els.clearChatBtn.hidden = false;

  const row = document.createElement("div");
  row.className = "msg-row user";
  row.innerHTML = `
    <div class="msg-role">You</div>
    <div class="msg-bubble">${escapeHtml(query)}</div>
  `;
  els.chatMessages.appendChild(row);
  els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
}

function appendThinkingBubble() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.innerHTML = `
    <div class="msg-role">Assistant</div>
    <div class="msg-bubble">
      <div class="thinking-dots">
        <span></span><span></span><span></span>
        Searching chunks &amp; generating cited answer...
      </div>
    </div>
  `;
  els.chatMessages.appendChild(row);
  els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
  return row;
}

function renderEvidenceSection(matches) {
  if (!matches || matches.length === 0) return "";

  const cards = matches
    .map((m, idx) => {
      const pct = Math.max(0, Math.min(100, Math.round(m.score * 100)));
      const safeSource = escapeHtml(m.source);
      const keywordsHtml =
        m.matched_keywords && m.matched_keywords.length > 0
          ? `<div class="keyword-row">Matched terms: ${m.matched_keywords
              .map((kw) => `<span class="kw-tag">${escapeHtml(kw)}</span>`)
              .join("")}</div>`
          : "";

      return `
        <div class="evidence-card" data-source="${safeSource}" data-page="${m.page}">
          <div class="evidence-top">
            <span class="evidence-source">#${idx + 1} &middot; ${safeSource} (Page ${m.page})</span>
            <div class="score-badges">
              <span class="score-badge primary">Hybrid: ${m.score.toFixed(3)}</span>
              <span class="score-badge">Semantic: ${m.semantic_score.toFixed(3)}</span>
              <span class="score-badge">Keyword: ${m.keyword_score.toFixed(2)}</span>
            </div>
          </div>
          <div class="score-track">
            <div class="score-fill" style="width: ${pct}%;"></div>
          </div>
          <p class="evidence-excerpt">"${escapeHtml(m.text)}"</p>
          ${keywordsHtml}
        </div>
      `;
    })
    .join("");

  return `
    <details class="evidence-details">
      <summary class="evidence-summary">
        <span>View Matched Paragraphs &amp; Confidence Scores (${matches.length})</span>
        <span class="evidence-chevron">&#9662;</span>
      </summary>
      <div class="evidence-list">${cards}</div>
    </details>
  `;
}

async function submitQuestion(queryText) {
  const query = queryText.trim();
  if (!query || state.totalChunks === 0 || state.isBusy) return;

  state.isBusy = true;
  els.queryInput.value = "";
  els.queryInput.style.height = "auto";
  updateComposerState();

  const recentHistory = state.history.slice(-4);
  appendUserMessage(query);
  const assistantRow = appendThinkingBubble();

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        strict_mode: els.strictModeToggle.checked,
        top_k: 4,
        api_key: els.apiKeyInput.value.trim() || null,
        history: recentHistory,
      }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Failed to generate answer.");
    }

    const msgId = `msg-${nextMessageId++}`;
    rawAnswerStore.set(msgId, data.answer);

    state.history.push({ role: "user", content: query });
    state.history.push({ role: "assistant", content: data.answer });

    const confidenceBadge = data.low_confidence
      ? '<span class="confidence-warn-badge">Low match confidence &middot; verify excerpts</span>'
      : "";

    assistantRow.innerHTML = `
      <div class="msg-header">
        <div class="msg-header-left">
          <span class="msg-role">Assistant</span>
          ${confidenceBadge}
        </div>
        <button type="button" class="copy-btn" data-msg-id="${msgId}">Copy</button>
      </div>
      <div class="msg-bubble">${formatAnswerHtml(data.answer)}</div>
      ${renderEvidenceSection(data.matches)}
    `;
  } catch (err) {
    assistantRow.innerHTML = `
      <div class="msg-role">Assistant</div>
      <div class="msg-bubble"><p>${escapeHtml(err.message)}</p></div>
    `;
  } finally {
    state.isBusy = false;
    updateComposerState();
    els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
    els.queryInput.focus();
  }
}

// --------------------------------------------------------------------------
// Event Listeners
// --------------------------------------------------------------------------
els.pdfInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) {
    uploadFiles(e.target.files);
  }
});

["dragenter", "dragover"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((evt) => {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
  });
});

els.dropzone.addEventListener("drop", (e) => {
  if (e.dataTransfer?.files?.length) {
    uploadFiles(e.dataTransfer.files);
  }
});

els.docList.addEventListener("click", (e) => {
  const removeBtn = e.target.closest(".doc-remove-btn");
  if (!removeBtn) return;
  const filename = removeBtn.getAttribute("data-filename");
  if (filename) {
    removeDocument(filename);
  }
});

els.clearIndexBtn.addEventListener("click", clearIndex);
els.strictModeToggle.addEventListener("change", syncModeUI);

els.queryInput.addEventListener("input", () => {
  els.queryInput.style.height = "auto";
  els.queryInput.style.height = `${Math.min(els.queryInput.scrollHeight, 140)}px`;
  updateComposerState();
});

els.queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submitQuestion(els.queryInput.value);
  }
});

els.askForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitQuestion(els.queryInput.value);
});

els.starterPrompts.addEventListener("click", (e) => {
  const btn = e.target.closest(".chip-btn");
  if (!btn) return;
  submitQuestion(btn.dataset.prompt || "");
});

// Interactive citation pills + Copy Answer button via event delegation
els.chatMessages.addEventListener("click", async (e) => {
  const copyBtn = e.target.closest(".copy-btn");
  if (copyBtn) {
    const raw = rawAnswerStore.get(copyBtn.dataset.msgId || "") || "";
    if (!raw) return;
    try {
      await navigator.clipboard.writeText(raw);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = raw;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    copyBtn.textContent = "Copied!";
    copyBtn.classList.add("copied");
    setTimeout(() => {
      copyBtn.textContent = "Copy";
      copyBtn.classList.remove("copied");
    }, 1500);
    return;
  }

  const citePill = e.target.closest(".cite-pill");
  if (citePill) {
    const msgRow = citePill.closest(".msg-row.assistant");
    const details = msgRow?.querySelector(".evidence-details");
    if (!details) return;

    details.open = true;
    const targetSrc = citePill.getAttribute("data-source") || "";
    const targetPage = citePill.getAttribute("data-page") || "";

    const cards = Array.from(details.querySelectorAll(".evidence-card"));
    const match =
      cards.find(
        (c) =>
          c.getAttribute("data-source") === targetSrc &&
          c.getAttribute("data-page") === targetPage
      ) ||
      cards.find((c) => c.getAttribute("data-page") === targetPage);

    if (match) {
      match.scrollIntoView({ behavior: "smooth", block: "nearest" });
      match.classList.remove("highlight");
      void match.offsetWidth; // Restart transition cleanly
      match.classList.add("highlight");
      setTimeout(() => match.classList.remove("highlight"), 1800);
    }
  }
});

els.clearChatBtn.addEventListener("click", () => {
  els.chatMessages.innerHTML = "";
  els.chatMessages.hidden = true;
  els.emptyState.hidden = false;
  els.clearChatBtn.hidden = true;
  state.hasMessages = false;
  state.history = [];
  rawAnswerStore.clear();
});

// Theme Toggle
function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  els.themeIcon.innerHTML = theme === "dark" ? "&#9728;" : "&#9790;";
  localStorage.setItem("rag_theme", theme);
}

els.themeToggleBtn.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme") || "light";
  setTheme(current === "light" ? "dark" : "light");
});

// Mobile Sidebar Drawer
function toggleSidebar(open) {
  els.sidebar.classList.toggle("open", open);
  els.sidebarBackdrop.hidden = !open;
}

els.openSidebarBtn.addEventListener("click", () => toggleSidebar(true));
els.closeSidebarBtn.addEventListener("click", () => toggleSidebar(false));
els.sidebarBackdrop.addEventListener("click", () => toggleSidebar(false));

// Initialize on load
setTheme(localStorage.getItem("rag_theme") || "light");
syncModeUI();
fetchStatus();
