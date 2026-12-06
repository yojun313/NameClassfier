"use strict";

const LABELS = ["non-Korean", "Korean", "Western given + Korean surname"];
const EXAMPLES = {
  basic: ["Kim Minsoo", "Min-soo Kim", "Park Ji-hoon", "David Kim", "Grace Lee", "Wei Zhang",
          "Susan Gilbert", "Yuki Tanaka"],
  hard: ["Kim Wilson", "Thomas Ye", "Vladimir Park", "Mirna Kang", "Ron Son", "Jacob Chang",
         "Daniel Minsoo Kim", "Lee Vicki"],
};
const RECENT_KEY = "kp-recent";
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
let current = { rows: [], elapsed: 0 };
let sortKey = null;
let sortDir = 1;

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
    const names = new URLSearchParams(query).get("names");
    if (names && names !== currentShareValue()) {
      $("#names").value = names.split("|").join("\n");
      updateCount();
      run();
    }
  }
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

async function run(event) {
  if (event) event.preventDefault();
  const names = readNames();
  if (!names.length) { setStatus("Enter at least one name."); $("#names").focus(); return; }
  const tooLong = names.find((n) => n.length > info.max_name_length);
  if (tooLong) { setStatus(`Names are limited to ${info.max_name_length} characters: ${tooLong.slice(0, 40)}…`, true); return; }

  const button = $("#run");
  button.disabled = true;
  const chunk = Math.max(1, Math.min(info.max_names, 500));
  const rows = [];
  let elapsed = 0;
  try {
    for (let i = 0; i < names.length; i += chunk) {
      if (names.length > chunk) setStatus(`Classifying… ${Math.min(i + chunk, names.length).toLocaleString()} / ${names.length.toLocaleString()}`);
      else setStatus("Classifying…");
      const data = await api("/api/classify", { names: names.slice(i, i + chunk), policy: "include", threshold: 0.5 });
      rows.push(...data.results.map((r, j) => ({ i: i + j + 1, name: r.name, cls: r.class, p: r.p })));
      elapsed += data.elapsed_ms;
    }
  } catch (err) {
    setStatus(err.message, true);
    button.disabled = false;
    return;
  }
  button.disabled = false;
  setStatus("");
  current = { rows, elapsed };
  sortKey = null;
  render();
  saveRecent(names);
  if (names.length <= 30) history.replaceState(null, "", "#classify?names=" + encodeURIComponent(names.join("|")));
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

function visibleRows() {
  const f = $("#filter").value;
  let rows = current.rows.map((r) => ({ ...r, score: scoreOf(r.p) }));
  rows.forEach((r) => (r.yes = r.score >= threshold()));
  if (f === "yes") rows = rows.filter((r) => r.yes);
  else if (f === "no") rows = rows.filter((r) => !r.yes);
  else if (["0", "1", "2"].includes(f)) rows = rows.filter((r) => r.cls === Number(f));
  if (sortKey) {
    const key = { name: (r) => r.name.toLowerCase(), class: (r) => r.cls, score: (r) => r.score }[sortKey];
    rows.sort((a, b) => (key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : 0) * sortDir);
  }
  return rows;
}

function render() {
  const all = current.rows;
  $("#output").hidden = !all.length;
  if (!all.length) return;
  const yes = all.filter((r) => scoreOf(r.p) >= threshold()).length;
  const counts = [0, 0, 0];
  all.forEach((r) => counts[r.cls]++);
  $("#summary").textContent =
    `${all.length.toLocaleString()} name${all.length === 1 ? "" : "s"}: ${counts[0]} non-Korean, ${counts[1]} Korean, ` +
    `${counts[2]} Western given + Korean surname. ${yes} counted as Korean ` +
    `(${policy()} policy, threshold ${fmt(threshold(), 2)}). ${Math.round(current.elapsed)} ms on the server.`;

  const body = $("#rows");
  body.replaceChildren();
  const rows = visibleRows();
  const shown = rows.slice(0, 2000);
  for (const r of shown) {
    body.append(el("tr", {},
      el("td", { class: "num hint col-index", text: r.i }),
      el("td", { class: "name", text: r.name }),
      el("td", { title: LABELS[r.cls] }, el("span", { class: `key k${r.cls}`, text: r.cls }),
        el("span", { class: "class-text", text: " " + LABELS[r.cls] })),
      probCell(r.p),
      el("td", { class: "num", text: fmt(r.score, 3) }),
      el("td", { class: r.yes ? "yes" : "no", text: r.yes ? "yes" : "no" })));
  }
  if (rows.length > shown.length) {
    body.append(el("tr", {}, el("td", { colspan: 6, class: "hint",
      text: `Showing the first ${shown.length.toLocaleString()} of ${rows.length.toLocaleString()}. Download the CSV for all rows.` })));
  }
  $$("th[data-sort]").forEach((th) => th.setAttribute("aria-sort",
    th.dataset.sort === sortKey ? (sortDir > 0 ? "ascending" : "descending") : "none"));
}

function exportRows() {
  return current.rows.map((r) => {
    const score = scoreOf(r.p);
    return { name: r.name, class: r.cls, label: LABELS[r.cls], p0: r.p[0], p1: r.p[1], p2: r.p[2],
             policy: policy(), threshold: threshold(), score, korean: score >= threshold() };
  });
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
  const d = resultData, s = d.shared;
  const fill = {
    rows: d.test_set.rows.toLocaleString(), per_class: d.test_set.per_class.toLocaleString(),
    macro_f1: fmt(s.macro_f1), accuracy: fmt(s.accuracy), recall_include: fmt(s.recall_include),
    errors: d.errors.length.toLocaleString(),
    internal_rows: d.internal.rows.toLocaleString(), internal_macro_f1: fmt(d.internal.macro_f1),
  };
  $$("[data-r]").forEach((n) => (n.textContent = fill[n.dataset.r] ?? ""));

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
  const t = $("#err-true").value, p = $("#err-pred").value, q = $("#err-q").value.trim().toLowerCase();
  const rows = resultData.errors.filter((e) =>
    (t === "" || e.true === Number(t)) && (p === "" || e.pred === Number(p)) && (!q || e.name.toLowerCase().includes(q)));
  $("#err-count").textContent = `${rows.length} of ${resultData.errors.length}`;
  $("#errors tbody").replaceChildren(...rows.map((e) => el("tr", {},
    el("td", { class: "name", text: e.name }),
    el("td", {}, el("span", { class: `key k${e.true}`, text: e.true })),
    el("td", {}, el("span", { class: `key k${e.pred}`, text: e.pred })),
    probCell(e.p),
    el("td", { class: "hint", text: e.kind + (e.country ? `, ${e.country}` : "") }))));
}

/* ---------- api page ---------- */

async function renderApi() {
  const origin = location.origin;
  $("#curl-post").textContent =
`curl -s ${origin}/api/classify \\
  -H 'Content-Type: application/json' \\
  -d '{"names": ["Kim Minsoo", "David Kim"], "policy": "include", "threshold": 0.5}'`;
  $("#curl-get").textContent = `curl -s '${origin}/api/classify?name=David%20Kim&policy=exclude'`;
  try {
    info = await api("/api/info");
  } catch { return; }
  $$("[data-i]").forEach((n) => (n.textContent = info[n.dataset.i]));
  const rows = [["Model", info.model], ["Device", info.device], ["Load time", info.loaded_in_seconds + " s"],
                ["Names per request", info.max_names], ["App version", info.version]];
  $("#server-info").replaceChildren(...rows.map(([k, v]) => el("tr", {}, el("th", { text: k }), el("td", { text: v ?? "" }))));
}

/* ---------- wiring ---------- */

document.addEventListener("DOMContentLoaded", () => {
  api("/api/info").then((d) => (info = d)).catch(() => {});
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
  $$("th[data-sort]").forEach((th) => th.addEventListener("click", () => {
    if (sortKey === th.dataset.sort) sortDir = -sortDir;
    else { sortKey = th.dataset.sort; sortDir = sortKey === "score" ? -1 : 1; }
    render();
  }));

  $("#dl-csv").addEventListener("click", () => download("name-patterns.csv", toCsv(exportRows()), "text/csv"));
  $("#dl-json").addEventListener("click", () =>
    download("name-patterns.json", JSON.stringify(exportRows(), null, 2) + "\n", "application/json"));
  $("#copy").addEventListener("click", async () => {
    const text = exportRows().map((r) => [r.name, r.class, fmt(r.score, 4), r.korean ? "yes" : "no"].join("\t")).join("\n");
    try { await navigator.clipboard.writeText(text); setStatus("Copied as tab-separated text."); }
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
