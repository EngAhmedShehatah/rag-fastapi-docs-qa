// The evaluation page: pick a docs page, pick one of the questions written for
// it (eval/questions.jsonl), and compare Claude's answer with the expected one.

const NOT_IN_DOCS = "not in the docs"; // the choice for questions without a page

// Worked out by the server from a real search (see outlook() in evaluation.py).
const OUTLOOKS = {
  likely_to_fail: { tag: "Likely to fail", why: "Search misses the right page" },
  should_not_know: { tag: "Should say \"I don't know\"", why: "The docs don't answer it" },
};

let questions = []; // {question, kind, sources: [{source, url}], answer, outlook}
const results = new Map(); // question -> {state: "busy" | "failed" | "done", found?, output?, error?}
let selected = null; // the picked question
let asking = false;

const pagesOf = ({ sources }) => (sources.length ? sources.map(({ source }) => source) : [NOT_IN_DOCS]);

function fillPages() {
  const counts = new Map();
  for (const page of questions.flatMap(pagesOf)) counts.set(page, (counts.get(page) || 0) + 1);
  const names = [...counts.keys()].filter((name) => name !== NOT_IN_DOCS).sort();
  if (counts.has(NOT_IN_DOCS)) names.push(NOT_IN_DOCS);
  $("page").append(...names.map((name) => {
    const count = counts.get(name);
    const label = name === NOT_IN_DOCS ? "Questions the docs don't answer" : name;
    const failing = questions.filter((item) => item.outlook === "likely_to_fail" && pagesOf(item).includes(name)).length;
    const note = failing ? `, ${failing} likely to fail` : "";
    return el("option", { value: name }, `${label} (${count} question${count > 1 ? "s" : ""}${note})`);
  }));
}

function pickPage() {
  const page = $("page").value;
  const matching = questions.filter((item) => pagesOf(item).includes(page));
  $("ask").hidden = !page;
  $("questions").replaceChildren(...matching.map((item, i) => {
    const radio = el("input", { type: "radio", name: "question", checked: i === 0 });
    radio.onchange = () => pickQuestion(item);
    const text = el("span", {}, ...inline(item.question, []));
    if (item.outlook) {
      const { tag, why } = OUTLOOKS[item.outlook];
      text.append(el("span", { className: `outlook ${item.outlook}` }, el("b", {}, tag), ` ${why}`));
    }
    return el("label", {}, radio, text);
  }));
  pickQuestion(matching[0] || null);
}

function pickQuestion(item) {
  selected = item;
  drawResult();
}

function drawResult() {
  // Answers stay available while the page is open, so looking back is free.
  const result = selected && results.get(selected.question);
  $("result").hidden = !result;
  if (!result) return;

  const pages = selected.sources.map(({ source, url }) => el("li", {}, link(url, source)));
  $("expected").replaceChildren(
    el("div", { className: "answer" }, el("p", {}, ...inline(selected.answer, []))),
    ...(pages.length ? [el("h3", {}, pages.length > 1 ? "Any of these pages" : "From this page"), el("ul", {}, ...pages)] : []));

  const actual = [];
  if (result.found) actual.push(el("p", { className: result.found.ok ? "check ok" : "check bad" }, result.found.text));
  if (result.state === "failed") actual.push(el("p", { className: "error" }, result.error));
  else if (result.state === "busy") actual.push(el("p", { className: "busy" }, result.found ? "Claude is writing..." : "Searching..."));
  else actual.unshift(el("div", { className: "output" }, ...draw.answer(result.output)));
  $("actual").replaceChildren(...actual);
}

// Did the search find the expected page? (Not whether the answer is right.)
function checkSearch({ sources }, retrieved) {
  if (!sources.length) return null;
  const place = retrieved.findIndex((item) => sources.some(({ source }) => source === item.source)) + 1;
  return place
    ? { ok: true, text: `Search found the expected page: source ${place} of ${retrieved.length}` }
    : { ok: false, text: `Search missed the expected page. It is not among the ${retrieved.length} sources Claude got.` };
}

async function ask(item) {
  const update = (result) => {
    results.set(item.question, result);
    drawResult();
  };
  let found = null;
  asking = true;
  for (const control of [$("page"), ...$("ask").elements]) control.disabled = true;
  update({ state: "busy" });
  try {
    const { stages } = await api("/api/question", post(item.question));
    found = checkSearch(item, stages.find(({ stage }) => stage === "retrieve").output.items);
    update({ state: "busy", found });
    const { stages: [generated] } = await api("/api/generate", post(item.question));
    update({ state: "done", found, output: generated.output });
  } catch (error) {
    update({ state: "failed", found, error: error.message });
  }
  asking = false;
  for (const control of [$("page"), ...$("ask").elements]) control.disabled = false;
}

$("page").onchange = pickPage;
$("ask").onsubmit = (event) => {
  event.preventDefault();
  if (!asking && selected) ask(selected);
};
api("/api/questions").then((data) => {
  questions = data.questions;
  $("page").value = "";
  fillPages();
}).catch((error) => {
  $("problem").textContent = error.message;
  $("problem").hidden = false;
});
