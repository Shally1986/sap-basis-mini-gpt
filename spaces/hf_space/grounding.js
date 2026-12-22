/* Client-side BM25 retrieval + deterministic grounded answer composer.
 * Public-safe: uses only the curated cards embedded in window.BASIS_KB (kb_data.js).
 * Mirrors src/basisllm/retrieval.py curated-only mode. No network calls, no LLM.
 */
(function (root) {
  "use strict";

  const STOPWORDS = new Set([
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "between", "both", "but", "by", "can", "could",
    "did", "do", "does", "doing", "done", "for", "from", "had", "has", "have", "having", "he",
    "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
    "me", "more", "most", "my", "no", "nor", "not", "now", "of", "on", "once", "only", "or",
    "other", "our", "out", "over", "own", "please", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "need", "needs", "want", "give", "tell", "explain", "help",
    "troubleshoot", "troubleshooting", "issue", "issues", "problem", "problems",
    "show", "shows", "showing", "seen", "see", "possible", "maybe", "really", "very", "much",
    "many", "everything", "something", "anything", "since", "today", "yesterday", "morning",
    "single", "stands", "stand", "likely", "check", "checks", "checking", "look", "looking",
    "first", "next", "step", "steps",
  ]);

  function tokenize(text) {
    const matches = String(text ?? "").toLowerCase().match(/[a-z0-9]+/g) || [];
    return matches.filter((t) => t.length >= 2 && !STOPWORDS.has(t));
  }

  function uniqueInOrder(tokens) {
    const seen = new Set();
    const out = [];
    for (const t of tokens) {
      if (!seen.has(t)) {
        seen.add(t);
        out.push(t);
      }
    }
    return out;
  }

  function sanitizeMarkdown(text) {
    return String(text ?? "").replace(/<(?=[A-Za-z/!?])/g, "&lt;");
  }

  function pushRepeated(arr, items, times) {
    for (let i = 0; i < times; i++) {
      for (const item of items) arr.push(item);
    }
  }

  function cardSearchTokens(card) {
    const pieces = [];
    pushRepeated(pieces, tokenize(card.title), 3);
    pieces.push(...tokenize(card.category));
    for (const kw of card.keywords || []) pushRepeated(pieces, tokenize(kw), 3);
    for (const tc of card.tcodes || []) pushRepeated(pieces, tokenize(tc), 3);
    for (const q of card.question_examples || []) pushRepeated(pieces, tokenize(q), 2);
    pieces.push(...tokenize(card.summary));
    for (const key of ["likely_causes", "checks", "next_steps", "cautions", "escalate_if"]) {
      for (const item of card[key] || []) pieces.push(...tokenize(item));
    }
    return pieces;
  }

  class BM25Index {
    constructor(docs, k1 = 1.5, b = 0.75) {
      this.k1 = k1;
      this.b = b;
      this.nDocs = docs.length;
      this.docLens = docs.map((d) => d.length);
      this.avgdl = this.nDocs ? this.docLens.reduce((a, b) => a + b, 0) / this.nDocs : 0;
      this.docTfs = docs.map((d) => {
        const tf = new Map();
        for (const t of d) tf.set(t, (tf.get(t) || 0) + 1);
        return tf;
      });
      const df = new Map();
      for (const d of docs) {
        for (const t of new Set(d)) df.set(t, (df.get(t) || 0) + 1);
      }
      this.idf = new Map();
      for (const [term, freq] of df.entries()) {
        this.idf.set(term, Math.log(1.0 + (this.nDocs - freq + 0.5) / (freq + 0.5)));
      }
    }

    score(queryTokens, idx) {
      const tf = this.docTfs[idx];
      const dl = this.docLens[idx];
      let total = 0.0;
      for (const term of queryTokens) {
        const f = tf.get(term);
        if (!f) continue;
        const denom = f + this.k1 * (1.0 - this.b + (this.b * dl) / Math.max(this.avgdl, 1e-9));
        total += (this.idf.get(term) || 0.0) * ((f * (this.k1 + 1.0)) / denom);
      }
      return total;
    }

    search(queryTokens, topK = 5) {
      const unique = uniqueInOrder(queryTokens);
      if (!unique.length || !this.nDocs) return [];
      const scored = [];
      for (let i = 0; i < this.nDocs; i++) {
        const s = this.score(unique, i);
        if (s > 0) scored.push([i, s]);
      }
      scored.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
      return scored.slice(0, topK);
    }
  }

  class Retriever {
    constructor(kb, options = {}) {
      if (!kb || !Array.isArray(kb.cards)) throw new Error("Invalid knowledge base");
      this.kb = kb;
      this.cards = kb.cards;
      this.minScore = options.minScore ?? 4.0;
      this.highScore = options.highScore ?? 10.0;
      this.topK = options.topK ?? 5;
      this.curatedCount = this.cards.length;
      this.docs = this.cards.map((card, i) => {
        const tokens = cardSearchTokens(card);
        return {
          sourceId: String(card.id),
          citation: `[KB-${String(i + 1).padStart(2, "0")}]`,
          title: String(card.title),
          category: String(card.category),
          searchTokens: tokens,
          searchSet: new Set(tokens),
          titleTokens: new Set(tokenize(card.title)),
          card,
        };
      });
      this.index = new BM25Index(this.docs.map((d) => d.searchTokens));
    }

    search(question, topK = null) {
      const qTokens = tokenize(question);
      const uniqueQ = uniqueInOrder(qTokens);
      const k = topK === null ? this.topK : topK;
      const hits = [];
      for (const [idx, score] of this.index.search(qTokens, Math.max(k * 3, 15))) {
        const doc = this.docs[idx];
        const matched = uniqueQ.filter((t) => doc.searchSet.has(t));
        const coverage = matched.length / Math.max(1, uniqueQ.length);
        const titleOverlap = uniqueQ.filter((t) => doc.titleTokens.has(t)).length;
        hits.push({ doc, score, coverage, matchedTerms: matched, titleOverlap });
      }
      hits.sort((a, b) => {
        const sa = a.score * (0.75 + 0.25 * a.coverage);
        const sb = b.score * (0.75 + 0.25 * b.coverage);
        return sb - sa || a.doc.citation.localeCompare(b.doc.citation);
      });
      return hits.slice(0, k);
    }

    _confidence(hit) {
      if (hit.score >= this.highScore && hit.coverage >= 0.34) return "High";
      if (hit.score >= this.minScore && hit.coverage >= 0.2) return "Medium";
      return "Low";
    }

    answer(question, topK = null) {
      question = String(question ?? "").trim().replace(/\s+/g, " ");
      const qTokens = uniqueInOrder(tokenize(question));
      const hits = this.search(question, topK ?? this.topK);
      const valid = hits.filter((h) => h.score >= this.minScore && h.coverage >= 0.2);
      if (!qTokens.length || !valid.length) {
        const closest = hits.length && hits[0].score > 0 ? hits.slice(0, 3) : [];
        return {
          question,
          grounded: false,
          confidence: "None",
          answerMarkdown: this._noMatchMarkdown(question, closest),
          sources: [],
          related: [],
          queryTokens: qTokens,
        };
      }
      const primary = valid[0];
      const related = valid.slice(1, 3).filter((h) => h.score >= 0.72 * primary.score);
      const confidence = this._confidence(primary);
      return {
        question,
        grounded: true,
        confidence,
        answerMarkdown: this._renderCardAnswer(primary, related, confidence),
        sources: [primary, ...related.slice(0, 1)],
        related,
        queryTokens: qTokens,
        primarySource: primary.doc.citation,
      };
    }

    _noMatchMarkdown(question, hits) {
      const lines = [
        "### No reliable match in the curated knowledge base",
        "",
        `I could not find a sufficiently close curated Basis card for: **${question || "(empty question)"}**`,
        "",
        "I will not guess. Try including a transaction code (for example `SM37`, `ST22`, `STMS`, `SM59`, `SU53`), the exact error text, the component (for example background job, spool, transport, RFC, HANA memory) and what you already checked.",
        "",
        "This public demo is intentionally limited to 26 curated cards. Questions outside those topics return no answer.",
      ];
      if (hits.length) {
        lines.push("", "**Closest topics (low confidence — not used as an answer):**");
        for (const h of hits) {
          lines.push(`- ${h.doc.citation} ${h.doc.title} (score ${h.score.toFixed(1)}, coverage ${Math.round(h.coverage * 100)}%)`);
        }
      }
      lines.push("", "**Sources:** none above the confidence threshold.");
      return lines.join("\n");
    }

    _renderCardAnswer(primary, related, confidence) {
      const card = primary.doc.card || {};
      const tcodes = (card.tcodes || []).map((t) => "`" + t + "`").join(", ");
      const lines = [
        `### ${card.title}`,
        "",
        `**Category:** ${card.category}  ·  **Confidence:** ${confidence}  ·  **Grounding:** ${primary.doc.citation}`,
        "",
        String(card.summary).trim(),
        "",
        "**Likely causes**",
        ...(card.likely_causes || []).map((x) => `- ${x}`),
        "",
        "**Checks to run**",
        ...(card.checks || []).map((x, i) => `${i + 1}. ${x}`),
        "",
        "**Next steps**",
        ...(card.next_steps || []).map((x, i) => `${i + 1}. ${x}`),
      ];
      if ((card.cautions || []).length) {
        lines.push("", "**Cautions**", ...card.cautions.map((x) => `- ${x}`));
      }
      if ((card.escalate_if || []).length) {
        lines.push("", "**Escalate if**", ...card.escalate_if.map((x) => `- ${x}`));
      }
      if (tcodes) lines.push("", `**Related transactions:** ${tcodes}`);
      if (related.length) {
        lines.push("", "**Related curated topics**", ...related.map((h) => `- ${h.doc.citation} ${h.doc.title}`));
      }
      const citations = [primary.doc.citation, ...related.map((h) => h.doc.citation)];
      lines.push("", "**Sources:** " + citations.join(" · "));
      return lines.join("\n");
    }
  }

  function formatSourcesMarkdown(result) {
    const sources = result.sources || [];
    if (!sources.length) return "_No sources retrieved above the confidence threshold._";
    const lines = ["### Retrieved sources", ""];
    for (const h of sources) {
      lines.push(`**${h.doc.citation} · ${h.doc.title}**  `);
      lines.push(`*Curated card* · category: ${h.doc.category} · score ${h.score.toFixed(1)} · query coverage ${Math.round(h.coverage * 100)}%`);
      const checks = ((h.doc.card || {}).checks || []).slice(0, 2);
      if (checks.length) {
        lines.push("", `- Top checks: ${checks[0]}`);
        if (checks.length > 1) lines.push(`- ${checks[1]}`);
      }
      lines.push("");
    }
    return lines.join("\n").trim();
  }

  function cardsOverview(resultOrKb, retriever) {
    const kb = resultOrKb;
    const lines = ["### Cards in this public demo", ""];
    retriever.docs.forEach((doc) => {
      lines.push(`- **${doc.citation}** ${doc.title} *(${doc.category})*`);
    });
    return lines.join("\n");
  }

  const api = { STOPWORDS, tokenize, uniqueInOrder, sanitizeMarkdown, cardSearchTokens, BM25Index, Retriever, formatSourcesMarkdown, cardsOverview };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.BasisGrounding = api;
})(typeof window !== "undefined" ? window : globalThis);
