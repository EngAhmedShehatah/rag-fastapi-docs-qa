// Used by both pages: talking to the server, and drawing what it returns.
// The server sends data only; everything is added to the page as text (never
// as HTML), so nothing in the docs or in an answer can run as code here.

const $ = (id) => document.getElementById(id);

// Ask the server for data. Throws an Error with a readable message.
async function api(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("The server isn't answering. Is scripts/ui.py running?");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

const post = (question, more = {}) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question, ...more }),
});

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

  answer: ({ text, sources, usage }) => {
    const box = el("div", { className: "answer" });
    // Odd pieces are code blocks: "```python\n...\n```".
    text.split("```").forEach((piece, i) => {
      if (i % 2) box.append(el("pre", { tabIndex: 0 }, piece.replace(/^\w*\n/, "").trimEnd()));
      else {
        // Citations alone on the line after a code block belong to that code.
        const [caption = ""] = (i && piece.match(/^\s*(?:\[\d+\]\s*)+(?=\n|$)/)) || [];
        const rest = piece.slice(caption.length).trim();
        if (caption) box.append(el("p", { className: "caption" }, "Code from ", ...inline(caption.trim(), sources)));
        box.append(...paragraphs(rest, sources));
      }
    });
    if (!sources.length) return [box, usageLine(usage)];
    const list = sources.map((source) => el("li", {}, citation(source), link(source.url)));
    return [box, el("h4", { className: "sources" }, "Sources"), el("ul", { className: "sources" }, ...list), usageLine(usage)];
  },
};

// What the call to Claude used, under an answer and on the Generate card.
function usageLine({ input_tokens, output_tokens, cost_usd }) {
  const value = (number, unit) => el("span", {}, el("b", {}, number), ` ${unit}`);
  return el("p", { className: "usage" },
    value(input_tokens.toLocaleString("en"), "tokens in"),
    value(output_tokens.toLocaleString("en"), "tokens out"),
    cost_usd === null ? "price unknown" : value(`$${cost_usd.toFixed(4)}`, "cost"));
}

const citation = ({ number, url }) => Object.assign(link(url, String(number)), { className: "cite", title: url });

// Paragraphs, "- " bullets and "1. " numbered lists in the answer.
function paragraphs(text, sources) {
  const blocks = []; // {tag: "p" | "ul" | "ol", items: [{text, value?}]}
  let open = false; // can the next line of plain text join the last block?
  for (const line of text.split("\n")) {
    const [, number, item] = line.match(/^\s*(?:[-*]|(\d+)\.)\s+(.*)$/) || [];
    const last = blocks.at(-1);
    if (item !== undefined) {
      const tag = number ? "ol" : "ul";
      const entry = { text: item, value: Number(number) };
      if (last?.tag === tag) last.items.push(entry);
      else blocks.push({ tag, items: [entry] });
      open = true;
    } else if (!line.trim()) open = false;
    else if (open) last.items.at(-1).text += `\n${line.trim()}`;
    else {
      blocks.push({ tag: "p", items: [{ text: line.trim() }] });
      open = true;
    }
  }
  return blocks.map(({ tag, items }) => tag === "p"
    ? el("p", {}, ...inline(items[0].text, sources))
    // Numbers are kept, because a code block can split a list in two.
    : el(tag, {}, ...items.map(({ text, value }) => el("li", tag === "ol" ? { value } : {}, ...inline(text, sources)))));
}

// `code`, **bold**, *italics* and [1] citations inside a paragraph.
function inline(text, sources) {
  return text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*|(?<![\w*])\*(?=[\w`])[^*\n]+(?<=[\w`.)])\*(?![\w*])|(?<!\w)\[\d+\])/).map((part) => {
    if (/^`.+`$/.test(part)) return el("code", {}, part.slice(1, -1));
    if (/^\*\*.+\*\*$/.test(part)) return el("strong", {}, ...inline(part.slice(2, -2), sources));
    if (/^\*[\w`].*\*$/.test(part)) return el("em", {}, ...inline(part.slice(1, -1), sources));
    const source = sources.find(({ number }) => part === `[${number}]`);
    return source ? citation(source) : part;
  });
}
