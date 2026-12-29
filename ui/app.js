// The pipeline page: two rows of steps, drawn from the records that
// src/rag/trace.py produces. shared.js has the parts used by both pages.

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

const records = {}; // step id -> {state: "busy" | "failed" | "done", record?, error?}
const open = {}; // row -> id of the open step, if any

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
  if (record?.output.usage && !error) node.append(usageLine(record.output.usage));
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
    const data = await api(url, options);
    if (request !== latest[row]) return false;
    for (const record of data.stages) records[record.stage] = { state: "done", record };
  } catch (error) {
    if (request !== latest[row]) return false;
    failure = error.message;
    for (const id of ids) records[id] = { ...records[id], state: "failed", error: failure };
  }
  drawCards(row);
  drawDetail(row);
  return !failure;
}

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
api("/api/pages").then(({ pages }) => {
  $("page").append(...pages.map((page) => el("option", { value: page }, page)));
  $("page").value = pages.includes(FIRST_PAGE) ? FIRST_PAGE : pages[0];
  followPage();
});
