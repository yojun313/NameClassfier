"use strict";

const LABELS = ["non-Korean", "Korean", "Western given + Korean surname"];
const EXAMPLES = {
  basic: ["Kim Minsoo", "Min-soo Kim", "Park Ji-hoon", "David Kim", "Grace Lee", "Wei Zhang",
          "Susan Gilbert", "Yuki Tanaka"],
  hard: ["Kim Wilson", "Thomas Ye", "Vladimir Park", "Mirna Kang", "Ron Son", "Jacob Chang",
         "Daniel Minsoo Kim", "Lee Vicki"],
};
const RECENT_KEY = "kp-recent";
const MODEL_KEY = "kp-model";
// Shown before /api/info answers; the server says which of them are loaded.
const MODELS = [
  { id: "qwen3_lora", name: "Qwen3-0.6B + LoRA", short: "Qwen3", output: "probabilities" },
  { id: "svm", name: "Linear SVM", short: "SVM", output: "margins" },
  { id: "charlm", name: "Character n-gram LM", short: "Char LM", output: "probabilities" },
];
const ALL = "all"; // compare the three models side by side
const modelOf = (id) => MODELS.find((m) => m.id === id);
const MAX_FILE_NAMES = 20000;

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c != null) node.append(c);
  return node;
}

// Round half up on the decimal value (0.99715 -> 0.9972), as the reports do.
const fmt = (x, d = 4) => (Math.round(Number(x) * 10 ** d + 1e-9) / 10 ** d).toFixed(d);
const pct = (x) => (x * 100).toFixed(2) + "%";

let info = { max_names: 1000, max_name_length: 120 };
let current = { rows: [], elapsed: 0, models: [] };
let sortKey = null;
let sortDir = 1;
let model = "qwen3_lora"; // a model id, or ALL
let resultsModel = "qwen3_lora";
let unavailable = new Set(); // model ids the server has not loaded
let runToken = 0;

/* ---------- routing ---------- */

function route() {
  const [view, query] = (location.hash.slice(1) || "classify").split("?");
  const name = ["classify", "results", "api"].includes(view) ? view : "classify";
  $$(".view").forEach((v) => (v.hidden = v.id !== "view-" + name));
  $$("nav a[data-view]").forEach((a) => {
    if (a.dataset.view === name) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  if (name === "results") loadResults();
  if (name === "api") renderApi();
  if (name === "classify" && query) {
    const params = new URLSearchParams(query);
    const names = params.get("names");
    const shared = params.get("model");
    const wanted = shared === ALL || modelOf(shared) ? shared : null;
    if (names && (names !== currentShareValue() || (wanted && wanted !== model))) {
      if (wanted) setModel(wanted, false);
      $("#names").value = names.split("|").join("\n");
      updateCount();
      run();
    }
  }
}

/* ---------- model selector ---------- */

function buildSelector(container, group, withAll, onChange) {
  const options = MODELS.map((m) => ({ value: m.id, long: m.name, short: m.short }));
  if (withAll) options.push({ value: ALL, long: "Compare all three", short: "Compare" });
  container.replaceChildren(...options.map((o) => el("label", { class: "seg" },
    el("input", { type: "radio", name: group, value: o.value, onchange: () => onChange(o.value) }),
    el("span", { class: "face" }, el("span", { class: "long", text: o.long }), el("span", { class: "short", text: o.short })))));
}

function syncSelectors() {
  for (const [group, value] of [["model", model], ["results-model", resultsModel]]) {
    $$(`input[name=${group}]`).forEach((input) => {
      input.checked = input.value === value;
      if (group === "model") input.disabled = input.value === ALL ? unavailable.size > 0 : unavailable.has(input.value);
    });
  }
  const svm = model === "svm";
  $("#threshold").disabled = svm;
  $("#threshold-hint").textContent = svm
    ? "No effect for the SVM: it gives margins, not probabilities, so the decision follows the predicted class."
    : model === ALL
      ? "Applies to the two probability models. The SVM decision follows its predicted class."
      : "Lower favors recall. The models were evaluated at 0.50.";
  const down = MODELS.filter((m) => unavailable.has(m.id)).map((m) => m.name);
  $("#model-note").textContent = down.length ? `Not loaded on this server: ${down.join(", ")}.` : "";
}

function setModel(value, rerun = true) {
  model = value;
  if (value !== ALL) resultsModel = value;
  try { localStorage.setItem(MODEL_KEY, value); } catch { /* storage unavailable */ }
  syncSelectors();
  renderResults();
  renderApi();
  if (rerun && current.rows.length) run(null, current.rows.map((r) => r.name));
}

function applyInfo(data) {
  info = data;
  if (!Array.isArray(data.models)) return;
  const loaded = new Set(data.models.filter((m) => m.loaded).map((m) => m.id));
  unavailable = new Set(MODELS.map((m) => m.id).filter((id) => !loaded.has(id)));
  const usable = model === ALL ? unavailable.size === 0 : !unavailable.has(model);
  if (!usable && loaded.size) {
    model = loaded.has(data.default_model) ? data.default_model : [...loaded][0];
    resultsModel = model;
  }
  syncSelectors();
}

/* ---------- classify ---------- */

function readNames() {
  return $("#names").value.split("\n").map((s) => s.replace(/\s+/g, " ").trim()).filter(Boolean);
}
function updateCount() {
  const n = readNames().length;
  $("#count").textContent = n ? `${n.toLocaleString()} name${n === 1 ? "" : "s"}` : "";
}
const policy = () => $("input[name=policy]:checked").value;
const threshold = () => Number($("#threshold").value);
const scoreOf = (p) => (policy() === "include" ? p[1] + p[2] : p[1]);

// Score and decision of one model for one name. Without probabilities (SVM) the decision is
// whether the predicted class counts as Korean, and the threshold plays no part.
function decide(out) {
  if (!out.p) {
    const yes = out.cls === 1 || (out.cls === 2 && policy() === "include");
    return { score: yes ? 1 : 0, yes };
  }
  const score = scoreOf(out.p);
  return { score, yes: score >= threshold() };
}

function setStatus(text, isError = false) {
  const s = $("#status");
  s.textContent = text;
  s.classList.toggle("error", isError);
}

async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : {});
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON error page */ }
  if (!res.ok) {
    const detail = data && (typeof data.detail === "string" ? data.detail : data.detail?.[0]?.msg);
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return data;
}

async function run(event, again) {
  if (event) event.preventDefault();
  const names = again || readNames();
  if (!names.length) { setStatus("Enter at least one name."); $("#names").focus(); return; }
  const tooLong = names.find((n) => n.length > info.max_name_length);
  if (tooLong) { setStatus(`Names are limited to ${info.max_name_length} characters: ${tooLong.slice(0, 40)}…`, true); return; }

  const token = ++runToken; // a newer run (for example after switching the model) replaces this one
  const ids = model === ALL ? MODELS.map((m) => m.id) : [model];
  const button = $("#run");
  button.disabled = true;
  const chunk = Math.max(1, Math.min(info.max_names, 500));
  const rows = [];
  let elapsed = 0;
  try {
    for (let i = 0; i < names.length; i += chunk) {
      if (names.length > chunk) setStatus(`Classifying… ${Math.min(i + chunk, names.length).toLocaleString()} / ${names.length.toLocaleString()}`);
      else setStatus("Classifying…");
      const part = names.slice(i, i + chunk).map((name, j) => ({ i: i + j + 1, name, by: {} }));
      for (const id of ids) {
        const data = await api("/api/classify", { names: part.map((r) => r.name), model: id, policy: "include", threshold: 0.5 });
        if (token !== runToken) return;
        data.results.forEach((r, j) => {
          part[j].name = r.name;
          part[j].by[id] = { cls: r.class, p: r.p, margins: r.margins, words: r.words };
        });
        elapsed += data.elapsed_ms;
      }
      rows.push(...part);
    }
  } catch (err) {
    if (token !== runToken) return;
    setStatus(err.message, true);
    button.disabled = false;
    return;
  }
  button.disabled = false;
  setStatus("");
  current = { rows, elapsed, models: ids };
  sortKey = null;
  render();
  if (!again) saveRecent(names);
  if (names.length <= 30) {
    history.replaceState(null, "", "#classify?names=" + encodeURIComponent(names.join("|")) +
      (model === "qwen3_lora" ? "" : "&model=" + model));
  }
}

function currentShareValue() {
  return current.rows.map((r) => r.name).join("|");
}

function probCell(p) {
  const stack = el("div", { class: "stack", role: "img",
    "aria-label": `P(0) ${fmt(p[0], 3)}, P(1) ${fmt(p[1], 3)}, P(2) ${fmt(p[2], 3)}` });
  p.forEach((v, k) => {
    const seg = el("span", { class: "s" + k });
    seg.style.width = (v * 100).toFixed(2) + "%";
    stack.append(seg);
  });
  return el("td", {}, el("div", { class: "probs" }, stack,
    el("span", { class: "mono", text: p.map((v) => fmt(v, 2)).join(" ") })));
}

// SVM margins: one small bar per class around zero (right of the line = for the class).
const signed = (v, d = 2) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(d);
function marginCell(m) {
  const top = m.indexOf(Math.max(...m));
  return el("td", {}, el("div", { class: "margins", role: "img",
    "aria-label": m.map((v, k) => `margin ${k}: ${v.toFixed(2)}`).join(", ") },
    m.map((v, k) => {
      const bar = el("b", { class: `s${k} ${v < 0 ? "neg" : "pos"}` });
      bar.style.width = (Math.min(Math.abs(v) / 3, 1) * 50).toFixed(1) + "%";
      return el("span", { class: "margin" + (k === top ? " top" : "") },
        el("i", { class: "mbar" }, bar), el("span", { class: "mono", text: signed(v) }));
    })));
}
const valueCell = (values, output) => (output === "margins" ? marginCell(values) : probCell(values));
const valuesHead = (output) => (output === "margins" ? "Margins for 0 · 1 · 2" : "P(0) · P(1) · P(2)");

const FILTERS = {
  single: [["all", "all"], ["yes", "counted as Korean"], ["no", "not counted"],
           ["0", "class 0"], ["1", "class 1"], ["2", "class 2"]],
  compare: [["all", "all"], ["differ", "models disagree"], ["agree", "models agree"]],
};
function setFilterOptions(kind) {
  const select = $("#filter");
  if (select.dataset.kind === kind) return;
  select.dataset.kind = kind;
  select.replaceChildren(...FILTERS[kind].map(([value, text]) => el("option", { value, text })));
}

function visibleRows() {
  const f = $("#filter").value;
  const ids = current.models;
  let rows = current.rows.map((r) => {
    const d = Object.fromEntries(ids.map((id) => [id, decide(r.by[id])]));
    return { ...r, d, cls: r.by[ids[0]].cls, score: d[ids[0]].score, yes: d[ids[0]].yes,
             agree: new Set(ids.map((id) => r.by[id].cls)).size === 1 };
  });
  if (f === "yes") rows = rows.filter((r) => r.yes);
  else if (f === "no") rows = rows.filter((r) => !r.yes);
  else if (f === "differ") rows = rows.filter((r) => !r.agree);
  else if (f === "agree") rows = rows.filter((r) => r.agree);
  else if (["0", "1", "2"].includes(f)) rows = rows.filter((r) => r.cls === Number(f));
  if (sortKey) {
    const key = { name: (r) => r.name.toLowerCase(), class: (r) => r.cls, score: (r) => r.score,
                  agree: (r) => Number(r.agree) }[sortKey];
    rows.sort((a, b) => (key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : 0) * sortDir);
  }
  return rows;
}

function setHead(cells) {
  $("#head").replaceChildren(el("tr", {}, cells.map(([text, cls, sort]) => {
    const th = el("th", { class: cls || "", text });
    if (sort) {
      th.dataset.sort = sort;
      th.setAttribute("aria-sort", sort === sortKey ? (sortDir > 0 ? "ascending" : "descending") : "none");
    }
    return th;
  })));
}

const plural = (n) => `${n.toLocaleString()} name${n === 1 ? "" : "s"}`;

function render() {
  const all = current.rows;
  $("#output").hidden = !all.length;
  if (!all.length) return;
  const compare = current.models.length > 1;
  setFilterOptions(compare ? "compare" : "single");
  const rows = visibleRows();
  const shown = rows.slice(0, 2000);
  const body = $("#rows");
  body.replaceChildren();
  const columns = compare ? renderCompare(shown, body) : renderSingle(shown, body);
  if (rows.length > shown.length) {
    body.append(el("tr", {}, el("td", { colspan: columns, class: "hint",
      text: `Showing the first ${shown.length.toLocaleString()} of ${rows.length.toLocaleString()}. Download the CSV for all rows.` })));
  }
}

function classCell(cls) {
  return el("td", { title: LABELS[cls] }, el("span", { class: `key k${cls}`, text: cls }),
    el("span", { class: "class-text", text: " " + LABELS[cls] }));
}

function renderSingle(shown, body) {
  const all = current.rows;
  const id = current.models[0];
  const m = modelOf(id);
  const yes = all.filter((r) => decide(r.by[id]).yes).length;
  const counts = [0, 0, 0];
  all.forEach((r) => counts[r.by[id].cls]++);
  const rule = m.output === "margins" ? `${policy()} policy, by predicted class`
    : `${policy()} policy, threshold ${fmt(threshold(), 2)}`;
  $("#summary").textContent =
    `${m.name}. ${plural(all.length)}: ${counts[0]} non-Korean, ${counts[1]} Korean, ` +
    `${counts[2]} Western given + Korean surname. ${yes} counted as Korean ` +
    `(${rule}). ${Math.round(current.elapsed)} ms on the server.`;
  setHead([["#", "num col-index"], ["Name", "", "name"], ["Class", "", "class"],
           [valuesHead(m.output), "probs-head"], ["Score", "num", "score"], ["Korean?"]]);
  for (const r of shown) {
    const out = r.by[id];
    const name = el("td", { class: "name", text: r.name });
    if (out.words) {
      name.append(el("span", { class: "words", title: "Per-word score: positive looks Korean",
        text: out.words.map((w) => `${w.word} ${signed(w.score, 1)}`).join(" · ") }));
    }
    body.append(el("tr", {},
      el("td", { class: "num hint col-index", text: r.i }),
      name,
      classCell(out.cls),
      valueCell(out.p || out.margins, m.output),
      el("td", { class: "num", text: out.p ? fmt(r.score, 3) : r.score }),
      el("td", { class: r.yes ? "yes" : "no", text: r.yes ? "yes" : "no" })));
  }
  return 6;
}

// One row per name, one column per model; rows where the classes differ are highlighted.
function renderCompare(shown, body) {
  const all = current.rows;
  const ids = current.models;
  const differ = all.filter((r) => new Set(ids.map((id) => r.by[id].cls)).size > 1).length;
  const yes = ids.map((id) => `${modelOf(id).short} ${all.filter((r) => decide(r.by[id]).yes).length}`);
  $("#summary").textContent =
    `${plural(all.length)}. The three models agree on ${all.length - differ} and differ on ${differ}. ` +
    `Counted as Korean: ${yes.join(", ")} (${policy()} policy, threshold ${fmt(threshold(), 2)} ` +
    `for the probability models). ${Math.round(current.elapsed)} ms on the server.`;
  const narrow = window.matchMedia("(max-width: 760px)").matches;
  setHead([["#", "num col-index"], ["Name", "", "name"],
           ...ids.map((id) => [modelOf(id)[narrow ? "short" : "name"]]), ["Agreement", "", "agree"]]);
  for (const r of shown) {
    body.append(el("tr", { class: r.agree ? "" : "differ" },
      el("td", { class: "num hint col-index", text: r.i }),
      el("td", { class: "name", text: r.name }),
      ids.map((id) => {
        const out = r.by[id], d = r.d[id];
        const detail = out.p ? `P = ${out.p.map((v) => fmt(v, 3)).join(", ")}; score ${fmt(d.score, 3)}`
          : `margins = ${out.margins.map((v) => signed(v)).join(", ")}`;
        return el("td", { title: `${LABELS[out.cls]}. ${detail}` },
          el("span", { class: `key k${out.cls}`, text: out.cls }),
          el("span", { class: "verdict " + (d.yes ? "yes" : "no"), text: d.yes ? "Korean" : "not" }));
      }),
      el("td", { class: r.agree ? "hint" : "differ-flag", text: r.agree ? "agree" : "differ" })));
  }
  return ids.length + 3;
}

function exportRows() {
  const ids = current.models;
  if (ids.length === 1) {
    const id = ids[0];
    return current.rows.map((r) => {
      const out = r.by[id], d = decide(out);
      const values = out.p ? { p0: out.p[0], p1: out.p[1], p2: out.p[2] }
        : { margin0: out.margins[0], margin1: out.margins[1], margin2: out.margins[2] };
      return { name: r.name, model: id, class: out.cls, label: LABELS[out.cls], ...values,
               policy: policy(), threshold: out.p ? threshold() : "", score: d.score, korean: d.yes };
    });
  }
  return current.rows.map((r) => {
    const row = { name: r.name };
    for (const id of ids) {
      const d = decide(r.by[id]);
      row[id + "_class"] = r.by[id].cls;
      row[id + "_score"] = d.score;
      row[id + "_korean"] = d.yes;
    }
    row.agree = new Set(ids.map((id) => r.by[id].cls)).size === 1;
    row.policy = policy();
    row.threshold = threshold();
    return row;
  });
}
function copyText() {
  const ids = current.models;
  return exportRows().map((r) => (ids.length === 1
    ? [r.name, r.class, fmt(r.score, 4), r.korean ? "yes" : "no"]
    : [r.name, ...ids.map((id) => r[id + "_class"]), r.agree ? "agree" : "differ"]).join("\t")).join("\n");
}
function csvCell(v) {
  const s = String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
function download(filename, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = el("a", { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function toCsv(rows) {
  const keys = Object.keys(rows[0]);
  return [keys.join(","), ...rows.map((r) => keys.map((k) => csvCell(r[k])).join(","))].join("\n") + "\n";
}

/* ---------- files ---------- */

function parseCsvLine(line) {
  const out = [];
  let cell = "", quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted) {
      if (ch === '"' && line[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") { out.push(cell); cell = ""; }
    else cell += ch;
  }
  out.push(cell);
  return out;
}

function namesFromFile(text, filename) {
  const lines = text.replace(/^﻿/, "").split(/\r?\n/).filter((l) => l.trim());
  if (!/\.csv$/i.test(filename)) return lines;
  const header = parseCsvLine(lines[0]).map((h) => h.trim().toLowerCase());
  let col = header.findIndex((h) => ["name", "names", "author", "full_name", "fullname", "text"].includes(h));
  const hasHeader = col >= 0;
  if (!hasHeader) col = 0;
  return lines.slice(hasHeader ? 1 : 0).map((l) => (parseCsvLine(l)[col] || "").trim()).filter(Boolean);
}

/* ---------- recent (browser only) ---------- */

function readRecent() {
  try { return JSON.parse(localStorage.getItem(RECENT_KEY)) || []; } catch { return []; }
}
function saveRecent(names) {
  try {
    const list = readRecent().filter((e) => e.names.join("\n") !== names.join("\n"));
    list.unshift({ names: names.slice(0, 200), total: names.length, at: Date.now() });
    localStorage.setItem(RECENT_KEY, JSON.stringify(list.slice(0, 15)));
  } catch { /* storage unavailable */ }
  renderRecent();
}
function renderRecent() {
  const list = readRecent();
  const ol = $("#recent");
  ol.replaceChildren();
  $(".recent").hidden = !list.length;
  for (const e of list) {
    const label = e.names.slice(0, 6).join(", ") + (e.total > 6 ? ` … (${e.total.toLocaleString()} names)` : "");
    const when = new Date(e.at);
    ol.append(el("li", {},
      el("button", { type: "button", title: "Load these names", text: label, onclick: () => {
        $("#names").value = e.names.join("\n");
        updateCount();
        window.scrollTo({ top: 0, behavior: "smooth" });
        $("#names").focus();
      } }),
      el("time", { datetime: when.toISOString(), text: when.toLocaleString([], { dateStyle: "short", timeStyle: "short" }) })));
  }
}

/* ---------- results page ---------- */

let resultsLoaded = false;
let resultData = null;

async function loadResults() {
  if (resultsLoaded) return;
  resultsLoaded = true;
  try {
    resultData = await api("/static/results.json");
  } catch (err) {
    $("#view-results .lede").textContent = "Could not load the results file: " + err.message;
    return;
  }
  renderResults();
}

function renderResults() {
  if (!resultData) return;
  const d = resultData.models[resultsModel], s = d.shared, set = resultData.test_set;
  const margins = d.output === "margins";
  const fill = {
    rows: set.rows.toLocaleString(), per_class: set.per_class.toLocaleString(),
    macro_f1: fmt(s.macro_f1), accuracy: fmt(s.accuracy), recall_include: fmt(s.recall_include),
    errors: d.errors.length.toLocaleString(),
    internal_rows: d.internal.rows.toLocaleString(), internal_macro_f1: fmt(d.internal.macro_f1),
  };
  $$("[data-r]").forEach((n) => (n.textContent = fill[n.dataset.r] ?? ""));
  $("#results-model-note").textContent = `${d.name}, by ${d.author}.` +
    (margins ? " It gives margins, not probabilities." : "");
  $("#binary-title").textContent = margins ? "Binary decision from the predicted class" : "Binary decision at 0.50";
  $("#err-values-head").textContent = valuesHead(d.output);

  const head = (...cells) => el("thead", {}, el("tr", {}, cells.map(([t, c]) => el("th", { class: c || "", text: t }))));
  const tr = (...cells) => el("tr", {}, cells.map(([t, c]) => el("td", { class: c || "", text: t })));

  $("#per-class").replaceChildren(
    head(["Class"], ["Precision", "num"], ["Recall", "num"], ["F1", "num"]),
    el("tbody", {}, [0, 1, 2].map((c) => el("tr", {},
      el("td", {}, el("span", { class: `key k${c}`, text: c }), " ", LABELS[c]),
      el("td", { class: "num", text: fmt(s["precision_class" + c]) }),
      el("td", { class: "num", text: fmt(s["recall_class" + c]) }),
      el("td", { class: "num", text: fmt(s["f1_class" + c]) })))));

  $("#binary").replaceChildren(
    head(["Policy"], ["Precision", "num"], ["Recall", "num"], ["F1", "num"], ["FP", "num"], ["FN", "num"]),
    el("tbody", {}, ["include", "exclude"].map((p) => tr([p === "include" ? "include (1 + 2)" : "exclude (1 only)"],
      [fmt(s["precision_" + p]), "num"], [fmt(s["recall_" + p]), "num"], [fmt(s["f1_" + p]), "num"],
      [s["fp_" + p], "num"], [s["fn_" + p], "num"]))));

  $("#matrix").replaceChildren(
    el("thead", {}, el("tr", {}, el("th"), [0, 1, 2].map((c) => el("th", { text: "pred. " + c })))),
    el("tbody", {}, d.confusion.map((row, t) => el("tr", {}, el("th", { text: "true " + t }),
      row.map((v, p) => el("td", { class: t === p ? "diag" : v >= 20 ? "hot" : "", text: v.toLocaleString() }))))));

  $("#by-kind").replaceChildren(
    head(["Class"], ["Kind"], ["Names", "num"], ["Accuracy", "num"]),
    el("tbody", {}, d.by_kind.map((k) => tr([k.class], [k.kind], [k.rows.toLocaleString(), "num"], [fmt(k.accuracy), "num"]))));

  renderErrors();
}

function renderErrors() {
  if (!resultData) return;
  const d = resultData.models[resultsModel];
  const t = $("#err-true").value, p = $("#err-pred").value, q = $("#err-q").value.trim().toLowerCase();
  const rows = d.errors.filter((e) =>
    (t === "" || e.true === Number(t)) && (p === "" || e.pred === Number(p)) && (!q || e.name.toLowerCase().includes(q)));
  $("#err-count").textContent = `${rows.length} of ${d.errors.length}`;
  $("#errors tbody").replaceChildren(...rows.map((e) => el("tr", {},
    el("td", { class: "name", text: e.name }),
    el("td", {}, el("span", { class: `key k${e.true}`, text: e.true })),
    el("td", {}, el("span", { class: `key k${e.pred}`, text: e.pred })),
    valueCell(e.v, d.output),
    el("td", { class: "hint", text: e.kind + (e.country ? `, ${e.country}` : "") }))));
}

/* ---------- api page ---------- */

function renderApiExamples() {
  const origin = location.origin;
  const post = (id) =>
`curl -s ${origin}/api/classify \\
  -H 'Content-Type: application/json' \\
  -d '{"names": ["Kim Minsoo", "David Kim"], "model": "${id}", "policy": "include", "threshold": 0.5}'`;
  const id = model === ALL ? "qwen3_lora" : model;
  $("#curl-post").textContent = post(id);
  $("#curl-svm").textContent = post("svm").replace(', "threshold": 0.5', "");
  $("#curl-get").textContent = `curl -s '${origin}/api/classify?name=David%20Kim&model=${id === "qwen3_lora" ? "charlm" : id}&policy=exclude'`;
}

async function renderApi() {
  renderApiExamples();
  if (location.hash.slice(1).split("?")[0] !== "api") return;
  try {
    applyInfo(await api("/api/info"));
  } catch { return; }
  $$("[data-i]").forEach((n) => (n.textContent = info[n.dataset.i]));
  const cell = (text, cls) => el("td", { class: cls || "", text: text ?? "" });
  $("#server-models").replaceChildren(
    el("thead", {}, el("tr", {}, ["Model id", "Name", "By", "Output", "Status", "Device", "Load time"].map((t) => el("th", { text: t })),
      el("th", { class: "num", text: "Macro F1" }), el("th", { class: "num", text: "Errors" }))),
    el("tbody", {}, (info.models || []).map((m) => el("tr", {},
      el("td", {}, el("code", { text: m.id })), cell(m.name), cell(m.author), cell(m.output),
      el("td", { title: m.error || "", class: m.loaded ? "" : "differ-flag", text: m.status }),
      cell(m.device), cell(m.loaded_in_seconds == null ? "" : m.loaded_in_seconds + " s"),
      cell(m.metrics ? fmt(m.metrics.macro_f1) : "", "num"), cell(m.metrics ? m.metrics.errors : "", "num")))));
  const rows = [["Default model", info.default_model], ["Names per request", info.max_names],
                ["Characters per name", info.max_name_length], ["App version", info.version]];
  $("#server-info").replaceChildren(...rows.map(([k, v]) => el("tr", {}, el("th", { text: k }), el("td", { text: v ?? "" }))));
}

/* ---------- wiring ---------- */

document.addEventListener("DOMContentLoaded", () => {
  try {
    const saved = localStorage.getItem(MODEL_KEY);
    if (saved === ALL || modelOf(saved)) model = saved;
  } catch { /* storage unavailable */ }
  if (model !== ALL) resultsModel = model;
  buildSelector($("#model-select"), "model", true, (value) => setModel(value));
  buildSelector($("#results-model"), "results-model", false, (value) => setModel(value, false));
  syncSelectors();
  api("/api/info").then(applyInfo).catch(() => {});
  $("#form").addEventListener("submit", run);
  $("#names").addEventListener("input", updateCount);
  $("#names").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run(e);
  });
  $$("[data-example]").forEach((b) => b.addEventListener("click", () => {
    $("#names").value = EXAMPLES[b.dataset.example].join("\n");
    updateCount();
    run();
  }));
  $("#load-file").addEventListener("click", () => $("#file").click());
  $("#file").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    if (file.size > 5 * 1024 * 1024) { setStatus("Files are limited to 5 MB.", true); return; }
    let names = namesFromFile(await file.text(), file.name);
    if (names.length > MAX_FILE_NAMES) {
      setStatus(`The file has ${names.length.toLocaleString()} names; only the first ${MAX_FILE_NAMES.toLocaleString()} were loaded.`);
      names = names.slice(0, MAX_FILE_NAMES);
    } else setStatus(`Loaded ${names.length.toLocaleString()} names from ${file.name}.`);
    $("#names").value = names.join("\n");
    updateCount();
  });

  const rerender = () => { $("#threshold-out").textContent = fmt(threshold(), 2); render(); };
  $("#threshold").addEventListener("input", rerender);
  $$("input[name=policy]").forEach((r) => r.addEventListener("change", rerender));
  $("#filter").addEventListener("change", render);
  $("#head").addEventListener("click", (e) => {
    const th = e.target.closest("th[data-sort]");
    if (!th) return;
    if (sortKey === th.dataset.sort) sortDir = -sortDir;
    else { sortKey = th.dataset.sort; sortDir = sortKey === "score" ? -1 : 1; }
    render();
  });

  $("#dl-csv").addEventListener("click", () => download("name-patterns.csv", toCsv(exportRows()), "text/csv"));
  $("#dl-json").addEventListener("click", () =>
    download("name-patterns.json", JSON.stringify(exportRows(), null, 2) + "\n", "application/json"));
  $("#copy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(copyText()); setStatus("Copied as tab-separated text."); }
    catch { setStatus("The browser did not allow copying.", true); }
  });
  $("#clear-recent").addEventListener("click", () => {
    try { localStorage.removeItem(RECENT_KEY); } catch { /* ignore */ }
    renderRecent();
  });
  ["#err-true", "#err-pred"].forEach((s) => $(s).addEventListener("change", renderErrors));
  $("#err-q").addEventListener("input", renderErrors);

  renderRecent();
  window.addEventListener("hashchange", route);
  route();
});
