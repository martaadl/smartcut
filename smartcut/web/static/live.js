"use strict";

const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString("en-US");
const count = (n) => fmt(n) + (n === 1 ? " product" : " products");
const names = new Intl.DisplayNames(["en"], { type: "language" });
const sentence = (s) => s && s === s.toUpperCase() ? s.charAt(0) + s.slice(1).toLowerCase() : s;
const productTitle = (p) => sentence(p.title || p.family || "Untitled product");
const caption = (p) => [p.brand, sentence(p.colour)].filter(Boolean).join(" · ");
const set = (id, text) => { $(id).textContent = text; };
const node = (tag, className, text) => {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
};
let catalogue;
let current;
let shown = 0;
let pending;

async function api(path, body, signal) {
  const options = {signal};
  if (body) {
    options.method = "POST";
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch("/api/" + path, options);
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Error("SmartCut is offline. Restart the launcher and open the new tab.");
  }
  if (response.status === 401) throw new Error("Open the private link printed in your terminal.");
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Please try again.");
  return data;
}

function error(message) {
  set("error", message);
  $("error").hidden = !message;
}

function photo(src, large = false) {
  const box = node("span", "photo");
  const missing = () => box.replaceChildren(node("span", "missing", "Photo unavailable"));
  if (!src) {
    missing();
    return box;
  }
  const image = document.createElement("img");
  image.alt = "";
  image.loading = large ? "eager" : "lazy";
  image.decoding = "async";
  image.referrerPolicy = "no-referrer";
  const url = new URL(src);
  if (url.hostname === "static.zara.net") url.searchParams.set("w", large ? "850" : "563");
  image.onerror = url.href === src ? missing : () => {
    image.onerror = missing;
    image.src = src;
  };
  image.src = url.href;
  box.append(image);
  return box;
}

function starter(example) {
  const button = node("button", "example");
  let lang = "Saved";
  try { if (example.language) lang = names.of(example.language); } catch { /* Unknown locale */ }
  button.append(photo(example.image),
    node("span", "meta", lang + " · " + count(example.selected)),
    node("strong", "", example.text));
  button.onclick = () => run(example.text);
  return button;
}

function details(p) {
  const included = p.rank <= current.selected;
  $("portrait").replaceChildren(photo(p.image, true));
  set("decision", included ? "Selected" : "Outside the cutoff");
  set("name", productTitle(p));
  set("description", caption(p));
  set("finalRank", "#" + fmt(p.rank));
  set("imageRank", "#" + fmt(p.photo_rank));
  set("jointRank", "#" + fmt(p.joint_rank));
  set("similarity", p.photo_score.toFixed(4));
  set("explain", "SmartCut kept the first " + count(current.selected) + " in the combined ranking.");
  $("details").showModal();
}

function product(p) {
  const button = node("button", "product");
  const frame = photo(p.image);
  frame.append(node("span", "rank", "#" + fmt(p.rank)));
  button.append(frame, node("span", "name", productTitle(p)), node("small", "", caption(p)));
  button.onclick = () => details(p);
  return button;
}

function view(edge) {
  $("list").hidden = edge;
  $("boundary").hidden = !edge;
  $("selected").setAttribute("aria-pressed", String(!edge));
  $("edge").setAttribute("aria-pressed", String(edge));
  if (!edge) return;
  const k = current.selected;
  const inside = current.boundary.filter(p => p.rank <= k);
  const outside = current.boundary.filter(p => p.rank > k);
  set("reason", count(k) + " scored within " + catalogue.margin.toFixed(5) +
    " of the best photo match (" + current.best.toFixed(4) + "). SmartCut takes that many from the combined ranking.");
  set("insideTitle", inside.length === 1 ? "Last product selected" : "Last " + fmt(inside.length) + " selected");
  $("inside").replaceChildren(...inside.map(product));
  set("cutLabel", "K = " + fmt(k));
  set("outsideTitle", outside.length ? "First " + (outside.length === 1 ? "product" : fmt(outside.length)) + " left out" : "All products selected");
  $("outside").replaceChildren(...outside.map(product));
}

function appendPage(page) {
  $("products").append(...page.products.map(product));
  shown += page.products.length;
  set("progress", "Showing " + fmt(shown) + " of " + count(current.selected));
  $("more").hidden = shown >= current.selected;
}

function render(result) {
  current = result;
  const source = {live: "New query", cached: "Query encoded earlier", saved: "Saved query"};
  const timing = result.ms >= 1000 ? (result.ms / 1000).toFixed(2) + " s" : result.ms + " ms";
  set("heading", count(result.selected) + " selected");
  set("stats", "“" + result.text + "” · " + source[result.source] + " · " + timing +
    " · " + fmt(catalogue.count) + " searched");
  $("stats").title = "Server time includes encoding for new text. It excludes image loading.";
  $("products").replaceChildren();
  $("inside").replaceChildren();
  $("outside").replaceChildren();
  shown = 0;
  appendPage(result);
  view(false);
  $("results").hidden = false;
}

function loading(busy, more = false) {
  $("submit").disabled = busy;
  $("more").disabled = busy;
  $("busy").hidden = !busy || more;
  set("more", busy && more ? "Loading…" : "Show more");
}

async function run(text, offset = 0) {
  text = text.trim();
  if (!text) return $("query").focus();
  pending?.abort();
  const request = new AbortController();
  pending = request;
  error("");
  if (!offset) {
    $("query").value = text;
    $("query").blur();
    $("query").scrollLeft = 0;
    $("starters").hidden = true;
    $("results").hidden = true;
    document.body.classList.add("showing");
    window.scrollTo(0, 0);
  }
  loading(true, !!offset);
  try {
    const result = await api("search", {text, offset}, request.signal);
    if (!request.signal.aborted) offset ? appendPage(result) : render(result);
  } catch (e) {
    if (request.signal.aborted) return;
    if (!offset) {
      document.body.classList.remove("showing");
      $("starters").hidden = false;
    }
    error(e.message);
    $("error").scrollIntoView({block: "nearest"});
  } finally {
    if (!request.signal.aborted) loading(false);
  }
}

function filterSaved() {
  const words = $("filter").value.toLowerCase().trim().split(/\s+/);
  const queries = catalogue.saved.filter(q => words.every(w => q.toLowerCase().includes(w)));
  const options = $("options");
  options.replaceChildren();
  options.scrollTop = 0;
  set("libraryText", fmt(queries.length) + " available · Uses the supplied query embeddings");
  if (!queries.length) options.append(node("p", "", "No saved queries match those words."));
  for (const q of queries) {
    const button = node("button", "saved-text", sentence(q));
    button.onclick = () => {
      $("library").close();
      run(q);
    };
    options.append(button);
  }
}

function init(data) {
  catalogue = data;
  set("size", count(data.count));
  set("notice", data.live ? "New queries are sent to Google for embedding. Products are ranked locally." :
    "Saved queries only. Restart with a Gemini API key to search with new text.");
  const small = window.matchMedia("(max-width: 740px)");
  const prompt = $("query").placeholder;
  function placeholder() {
    $("query").placeholder = !data.live ? "Find a saved query" :
      small.matches ? "Describe an item" : prompt;
  }
  small.addEventListener("change", placeholder);
  placeholder();
  set("formula", data.weight.toFixed(2) + " / (" + data.offset + " + photo rank) + " +
    (1 - data.weight).toFixed(2) + " / (" + data.offset + " + joint rank)");
  set("method", "Count the products with photo similarity within " + data.margin.toFixed(5) +
    " of the best photo score. This count, K, tells us how many products to take from the combined ranking. The same margin gives different lengths for different queries.");
  $("examples").replaceChildren(...data.examples.map(starter));
  $("starters").hidden = false;
  $("submit").disabled = false;
  $("search").onsubmit = e => {
    e.preventDefault();
    const text = $("query").value;
    if (!data.live && !data.saved.some(q => q.toLowerCase() === text.trim().toLowerCase())) {
      openSaved(text);
    } else run(text);
  };
  function openSaved(text) {
    $("filter").value = text;
    filterSaved();
    $("library").showModal();
    $("filter").focus();
  }
  $("saved").onclick = () => openSaved("");
  $("filter").oninput = filterSaved;
  $("filter").onkeydown = e => {
    if (e.key === "Enter") {
      e.preventDefault();
      $("options").querySelector("button")?.click();
    }
  };
  $("about").onclick = () => $("info").showModal();
  $("selected").onclick = () => view(false);
  $("edge").onclick = () => view(true);
  $("more").onclick = () => run(current.text, shown);
  $("home").onclick = () => {
    pending?.abort();
    error("");
    loading(false);
    document.body.classList.remove("showing");
    $("query").value = "";
    $("results").hidden = true;
    $("starters").hidden = false;
    $("query").focus();
  };
  for (const dialog of document.querySelectorAll("dialog")) {
    dialog.querySelector(".close").onclick = () => dialog.close();
    dialog.addEventListener("click", e => {
      if (e.target === dialog && !dialog.matches(":hover")) dialog.close();
    });
  }
}

api("status").then(init).catch(e => error(e.message));
