/* UI logic for the static public-safe BasisMini Space. Runs fully in the browser. */
(function () {
  "use strict";
  const G = window.BasisGrounding;
  const KB = window.BASIS_KB;
  if (!G || !KB) {
    document.body.innerHTML = "<p style='padding:2rem;color:#fecaca'>Failed to load the knowledge base.</p>";
    return;
  }

  const EXAMPLES = [
    "My background job was cancelled in SM37. What should I check first?",
    "SM59 RFC connection test fails after a password change",
    "Transport import in STMS fails with return code 8",
    "No free work processes and users are waiting in the dispatcher queue",
    "SU53 shows a missing authorization object",
    "HANA memory usage is at 90% and alerts are firing",
  ];

  function escapeHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function inline(text) {
    let out = escapeHtml(text);
    out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    return out;
  }

  // Small, safe markdown renderer for the subset produced by grounding.js.
  function renderMarkdown(md) {
    const lines = String(md ?? "").split("\n");
    const html = [];
    let listType = null;
    const closeList = () => {
      if (listType) {
        html.push(`</${listType}>`);
        listType = null;
      }
    };
    for (const rawLine of lines) {
      const line = rawLine.trimEnd();
      if (!line.trim()) {
        closeList();
        continue;
      }
      if (line.startsWith("### ")) {
        closeList();
        html.push(`<h3>${inline(line.slice(4))}</h3>`);
      } else if (line.startsWith("## ")) {
        closeList();
        html.push(`<h2>${inline(line.slice(3))}</h2>`);
      } else if (line.startsWith("- ")) {
        if (listType !== "ul") {
          closeList();
          html.push("<ul>");
          listType = "ul";
        }
        html.push(`<li>${inline(line.slice(2))}</li>`);
      } else if (/^\d+\.\s/.test(line)) {
        if (listType !== "ol") {
          closeList();
          html.push("<ol>");
          listType = "ol";
        }
        html.push(`<li>${inline(line.replace(/^\d+\.\s/, ""))}</li>`);
      } else {
        closeList();
        html.push(`<p>${inline(line)}</p>`);
      }
    }
    closeList();
    return html.join("\n");
  }

  document.addEventListener("DOMContentLoaded", () => {
    const retriever = new G.Retriever(KB);
    const form = document.getElementById("ask-form");
    const questionEl = document.getElementById("question");
    const exampleEl = document.getElementById("examples");
    const answerEl = document.getElementById("answer");
    const sourcesEl = document.getElementById("sources");
    const statusEl = document.getElementById("status");
    const cardsEl = document.getElementById("cards-overview");
    const errorEl = document.getElementById("error");

    EXAMPLES.forEach((ex, i) => {
      const opt = document.createElement("option");
      opt.value = ex;
      opt.textContent = ex;
      if (i === 0) opt.selected = true;
      exampleEl.appendChild(opt);
    });
    questionEl.value = EXAMPLES[0];

    exampleEl.addEventListener("change", () => {
      if (exampleEl.value) questionEl.value = exampleEl.value;
    });

    cardsEl.innerHTML = renderMarkdown(G.cardsOverview(KB, retriever));

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const q = questionEl.value.trim();
      if (!q) {
        errorEl.textContent = "Please enter a SAP Basis question (include a tcode or error text if you can).";
        errorEl.hidden = false;
        questionEl.focus();
        return;
      }
      errorEl.hidden = true;
      const result = retriever.answer(q);
      answerEl.innerHTML = renderMarkdown(result.answerMarkdown);
      sourcesEl.innerHTML = renderMarkdown(G.formatSourcesMarkdown(result));
      statusEl.innerHTML = renderMarkdown(
        `**Mode:** retrieval-grounded, deterministic (no LLM-generated facts) · **Confidence:** ${result.confidence} · **Index:** ${retriever.curatedCount} curated cards (public-safe mode, runs in your browser)` +
          (result.grounded ? "" : " · **No answer composed — the helper does not guess.**")
      );
      answerEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  });
})();
