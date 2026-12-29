// Draws the pipeline from the records that src/rag/trace.py produces.
// The server sends data only; everything is added to the page as text (never
// as HTML), so nothing in the docs or in an answer can run as code here.

// The two rows. Steps with the same number match: a question is loaded, chunked
// and embedded like a page, and then searches the store that indexing filled.
const ROWS = {
  indexing: [
    { id: "load", name: "Load", about: "Read a docs page and make it ready to split." },
    { id: "chunk", name: "Chunk", about: "Cut the page into pieces small enough to be about one thing." },
    { id: "embed", name: "Embed", about: "Turn each chunk's meaning into numbers, so meanings can be compared." },
    { id: "store", name: "Store", about: "Save each chunk's vector, text and link together, ready to be searched." },
  ],
  querying: [
    { id: "question-load", name: "Load", about: "Take the question from the box, instead of a page from a file." },
    { id: "question-chunk", name: "Chunk", about: "Cut the question by the same rule as a page, if it is long." },
    { id: "question-embed", name: "Embed", about: "Turn the question into numbers with the same model as the chunks." },
    { id: "retrieve", name: "Retrieve", about: "Search the store for the chunks closest in meaning. The question itself is not saved." },
    { id: "generate", name: "Generate", about: "Let Claude answer from those chunks only, with citations." },
  ],
};
const FIRST_PAGE = "tutorial/cors.md";
const SHORT_QUESTION = "How do I add CORS?";

const $ = (id) => document.getElementById(id);
const records = {}; // step id -> {state: "busy" | "failed" | "done", record?, error?}
const open = {}; // row -> id of the open step, if any

// Create an element: el("p", {className: "x"}, "text", childElement, ...)
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function link(url, text = url) {
  return el("a", { href: url, target: "_blank", rel: "noreferrer" }, text);
}

// A vector as a row of colored stripes, one per number.
function stripes(values) {
  const canvas = el("canvas", { width: values.length, height: 1 });
  const pen = canvas.getContext("2d");
  const css = getComputedStyle(document.documentElement);
  const strongest = Math.max(...values.map(Math.abs)) || 1;
  values.forEach((value, x) => {
    const rgb = css.getPropertyValue(value < 0 ? "--negative" : "--positive");
    pen.fillStyle = `rgba(${rgb}, ${Math.min(1, (Math.abs(value) / strongest) * 1.8)})`;
    pen.fillRect(x, 0, 1, 1);
  });
  return canvas;
}

const firstNumbers = (values) => `${values.slice(0, 6).join(", ")}, ... (${values.length} numbers)`;

// --- One function per output kind in trace.py -------------------------------

const draw = {
  text: ({ label, text }) => [el("h4", {}, label), el("pre", { tabIndex: 0 }, text)],

  fields: ({ fields }) => {
    const list = el("dl");
    for (const [name, value] of Object.entries(fields)) {
      const isUrl = String(value).startsWith("https://");
      list.append(el("dt", {}, name), el("dd", {}, isUrl ? link(value) : String(value)));
    }
    return [list];
  },

  documents: ({ items }) =>
    items.map(({ label, url, text, score }) =>
      el("details", { className: "doc" },
        el("summary", {}, score === undefined ? label : `${label}  similarity ${score}`),
        el("pre", { tabIndex: 0 }, text),
        ...(url ? [link(url)] : []))),

  vectors: ({ items }) =>
    items.map(({ label, values }) =>
      el("div", { className: "vector" }, el("span", {}, label), stripes(values), el("code", {}, firstNumbers(values)))),

  records: ({ items }) =>
    items.map(({ label, values, text, metadata }) =>
      el("details", { className: "doc" },
        el("summary", {}, el("div", { className: "vector" }, el("span", {}, label), stripes(values))),
        el("h4", {}, "Vector"), el("pre", { tabIndex: 0 }, firstNumbers(values)),
        el("h4", {}, "Text"), el("pre", { tabIndex: 0 }, text),
        el("h4", {}, "Metadata"), ...draw.fields({ fields: metadata }))),

  scores: ({ label, items }) => {
    const rows = items.map(({ label, url, score, kept }) => {
      const bar = el("div");
      bar.style.width = `${Math.max(0, score) * 100}%`;
      return el("div", { className: kept ? "score" : "score out" }, link(url, label), el("div", {}, bar), score.toFixed(3));
    });
    const kept = items.filter((item) => item.kept).length;
    if (kept < items.length) rows.splice(kept, 0, el("div", { className: "cut" }, "Not sent to Claude"));
    return [el("h4", {}, label), ...rows];
  },

  answer: ({ text, sources }) => {
    const box = el("div", { className: "answer" });
    // Odd pieces are code blocks: "```python\n...\n```".
    text.split("```").forEach((piece, i) => {
      if (i % 2) box.append(el("pre", { tabIndex: 0 }, piece.replace(/^\w*\n/, "").trimEnd()));
      else {
        // Citations alone on the line after a code block belong to that code.
        const [caption = ""] = (i && piece.match(/^\s*(?:\[\d+\]\s*)+(?=\n|$)/)) || [];
        const rest = piece.slice(caption.length).trim();
        if (caption) box.append(el("p", { className: "caption" }, "Code from ", ...inline(caption.trim(), sources)));
        if (rest) box.append(el("p", {}, ...inline(rest, sources)));
      }
    });
    if (!sources.length) return [box];
    const list = sources.map((source) => el("li", {}, citation(source), link(source.url)));
    return [box, el("h4", { className: "sources" }, "Sources"), el("ul", { className: "sources" }, ...list)];
  },
};

const citation = ({ number, url }) => Object.assign(link(url, String(number)), { className: "cite", title: url });

// `code`, **bold** and [1] citations inside a paragraph of the answer.
function inline(text, sources) {
  return text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*|(?<!\w)\[\d+\])/).map((part) => {
    if (/^`.+`$/.test(part)) return el("code", {}, part.slice(1, -1));
    if (/^\*\*.+\*\*$/.test(part)) return el("strong", {}, ...inline(part.slice(2, -2), sources));
    const source = sources.find(({ number }) => part === `[${number}]`);
    return source ? citation(source) : part;
  });
}

// --- The same outputs, small enough for a card ------------------------------

const PREVIEW_ROWS = 4;

function preview({ kind, text, items }) {
  if (kind === "text" || kind === "answer") {
    return [el("span", { className: "clip" }, text.replace(/```\w*|\*\*|`/g, "").slice(0, 300))];
  }
  const rows = items.slice(0, PREVIEW_ROWS).map((item) => {
    if (item.values) return stripes(item.values);
    if (item.score !== undefined) {
      return el("span", { className: "line" }, `${item.score.toFixed(2)} ${item.label.replace(/^\[\d+\] /, "")}`);
    }
    const [first, ...rest] = item.text.split("\n");
    // A chunk's first line is often a heading; without the #s it reads better.
    return el("span", { className: "line" }, first.replace(/^#+ /, "").trim() || rest.join(" ").trim());
  });
  const more = items.length - rows.length;
  return more > 0 ? [...rows, el("span", { className: "more" }, `and ${more} more`)] : rows;
}

// --- Page -------------------------------------------------------------------

function card(row, step, number) {
  const { state, record, error } = records[step.id] || {};
  const writing = state === "busy" && step.id === "generate" && asking;
  const node = el("button", { type: "button", className: `card ${state || "busy"}` },
    el("b", {}, el("i", {}, String(number)), step.name),
    el("span", { className: "summary" }, writing ? "Claude is writing..." : error || record?.summary || "Working..."));
  if (record && !error) node.append(el("span", { className: "preview" }, ...preview(record.output)));
  if (record?.waiting) node.classList.add("waiting");
  node.dataset.step = step.id;
  node.setAttribute("aria-expanded", String(open[row] === step.id));
  // A second click closes the step again.
  node.onclick = () => show(row, open[row] === step.id ? null : step.id);
  return node;
}

function drawCards(row) {
  const focused = document.activeElement?.dataset?.step;
  // What the row is about, shown when it is closed.
  const input = row === "indexing" ? $("page").value : $("question").value;
  document.querySelector(`#${row} .now`).textContent = input.slice(0, 120);
  document.querySelector(`#${row} .cards`).replaceChildren(...ROWS[row].map((step, i) => card(row, step, i + 1)));
  if (focused) document.querySelector(`#${row} [data-step="${focused}"]`)?.focus();
}

function drawDetail(row) {
  const box = document.querySelector(`#${row} .detail`);
  const index = ROWS[row].findIndex(({ id }) => id === open[row]);
  if (index < 0) {
    box.dataset.step = "";
    box.replaceChildren(el("p", { className: "hint" }, "Click a step to open its full output and sub-steps."));
    return;
  }
  const step = ROWS[row][index];
  const number = index + 1;
  const { record, error } = records[step.id] || {};
  // Keep the same sub-steps open when only the data changed.
  const wasOpen = box.dataset.step === step.id ? [...box.querySelectorAll(".step")].map((node) => node.open) : [];
  const parts = [el("h3", {}, `${number}. ${step.name}`), el("p", {}, step.about)];
  if (error) parts.push(el("p", { className: "error" }, error));
  else if (!record) parts.push(el("p", {}, "Working..."));
  else {
    const output = (data) => el("div", { className: "output" }, ...draw[data.kind](data));
    const time = record.ms < 1000 ? `${record.ms} ms` : `${(record.ms / 1000).toFixed(1)} s`;
    parts.push(el("h4", {}, "Output ", el("small", {}, `${record.summary}, ${time}`)),
      el("div", { className: "result" }, output(record.output)), el("h4", {}, "Sub-steps"));
    record.steps.forEach((sub, i) =>
      parts.push(el("details", { className: "step", open: wasOpen[i] || false },
        el("summary", {}, el("i", {}, `${number}.${i + 1}`), sub.name),
        el("div", { className: "body" }, el("p", {}, sub.about), ...sub.outputs.map(output)))));
  }
  box.dataset.step = step.id;
  box.replaceChildren(...parts);
}

function show(row, id) {
  open[row] = id;
  drawCards(row);
  drawDetail(row);
}

// Run steps on the server and put their records on the cards. The old output
// stays visible, dimmed, until the new one arrives.
const latest = {}; // row -> number of its newest request; older replies are ignored
async function run(row, ids, url, options) {
  const request = (latest[row] = (latest[row] || 0) + 1);
  for (const id of ids) records[id] = { ...records[id], error: null, state: "busy" };
  drawCards(row);
  let failure = null;
  try {
    const response = await fetch(url, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    if (request !== latest[row]) return false;
    for (const record of data.stages) records[record.stage] = { state: "done", record };
  } catch (error) {
    if (request !== latest[row]) return false;
    failure = error instanceof TypeError ? "The server isn't answering. Is scripts/ui.py running?" : error.message;
    for (const id of ids) records[id] = { ...records[id], state: "failed", error: failure };
  }
  drawCards(row);
  drawDetail(row);
  return !failure;
}

const post = (question) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question }),
});

function followPage() {
  return run("indexing", ROWS.indexing.map(({ id }) => id), `/api/index?source=${encodeURIComponent($("page").value)}`);
}

// Runs every step up to the unsent prompt. Free, so it follows your typing.
function followQuestion() {
  const question = $("question").value;
  if (!question.trim()) return Promise.resolve(false);
  return run("querying", ROWS.querying.map(({ id }) => id), "/api/question", post(question));
}

let asking = false;
async function ask() {
  clearTimeout(typing);
  asking = true;
  const controls = [...$("ask").elements];
  for (const control of controls) control.disabled = true;
  const question = $("question").value;
  if (await followQuestion()) {
    show("querying", "generate");
    await run("querying", ["generate"], "/api/generate", post(question));
  }
  asking = false;
  for (const control of controls) control.disabled = false;
}

function setQuestion(text) {
  $("question").value = text;
  clearTimeout(typing);
  followQuestion();
}

let typing;
$("question").oninput = () => {
  clearTimeout(typing);
  typing = setTimeout(followQuestion, 400);
};
$("question").onkeydown = (event) => {
  // Enter asks, Shift+Enter starts a new line.
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  $("ask").requestSubmit();
};
$("ask").onsubmit = (event) => {
  event.preventDefault();
  if (!asking && $("question").value.trim()) ask();
};
$("short").onclick = () => setQuestion(SHORT_QUESTION);
$("long").onclick = async () => setQuestion((await (await fetch("/long-question.txt")).text()).trim());
$("page").onchange = followPage;

for (const row in ROWS) show(row, null);
followQuestion();
fetch("/api/pages").then((response) => response.json()).then(({ pages }) => {
  $("page").append(...pages.map((page) => el("option", { value: page }, page)));
  $("page").value = pages.includes(FIRST_PAGE) ? FIRST_PAGE : pages[0];
  followPage();
});
