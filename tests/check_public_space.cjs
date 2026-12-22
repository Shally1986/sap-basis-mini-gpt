/* Node parity check for the static public Space JS retrieval engine. */
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const root = path.resolve(__dirname, "..");
const sandbox = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(root, "spaces", "hf_space", "kb_data.js"), "utf8"), sandbox);
global.window = sandbox.window;
const G = require(path.join(root, "spaces", "hf_space", "grounding.js"));
const kb = sandbox.window.BASIS_KB;
if (!kb || kb.cards.length !== 26) throw new Error("KB not loaded or wrong card count");

const retriever = new G.Retriever(kb);
const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const citationById = {};
for (const d of retriever.docs) citationById[d.sourceId] = d.citation;

let curated = 0, top1 = 0, oos = 0, oosOk = 0;
const failures = [];
for (const c of cases) {
  const result = retriever.answer(c.question);
  if (c.type === "curated") {
    curated += 1;
    const ok = result.grounded && result.primarySource === citationById[c.expected] && /\[KB-\d+\]/.test(result.answerMarkdown);
    if (ok) top1 += 1;
    else failures.push({ type: "curated", question: c.question, expected: c.expected, got: result.primarySource || null, confidence: result.confidence });
  } else {
    oos += 1;
    const ok = !result.grounded && result.sources.length === 0 && /No reliable match/.test(result.answerMarkdown);
    if (ok) oosOk += 1;
    else failures.push({ type: "out_of_scope", question: c.question, got: result.primarySource || null });
  }
}
console.log(JSON.stringify({
  curated, top1, top1Accuracy: curated ? top1 / curated : 0,
  oos, oosOk, oosRate: oos ? oosOk / oos : 0,
  failures,
}));
