"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const state = {
    status: null,
    queries: [],
    queryTotal: 0,
    selected: null,
    mode: "smartcut",
    runMode: "",
    selectedCount: 0,
    k: 24,
    results: [],
    scores: [],
    cutoff: 0,
    loading: false,
    queryLoading: false,
    filters: { brand: "", section: "", family: "" },
    lastRun: null,
    queryRequest: null,
    retrievalRequest: null,
  };
  const number = new Intl.NumberFormat();
  let languageNames;
  try {
    languageNames = new Intl.DisplayNames(["en"], { type: "language" });
  } catch (_) {
    /* Older browsers use language codes. */
  }

  function valueText(value) {
    if (value === null || value === undefined || value === "") return "";
    if (Array.isArray(value)) return value.map(valueText).filter(Boolean).join(", ");
    if (typeof value === "object") return JSON.stringify(value);
    return String(value);
  }

  function languageLabel(code) {
    if (!code) return "Unknown language";
    try {
      return languageNames ? languageNames.of(code) || code : code.toUpperCase();
    } catch (_) {
      return valueText(code);
    }
  }

  function make(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = valueText(text);
    return element;
  }

  async function api(path, options = {}) {
    const response = await fetch(path, options);
    let payload;
    try {
      payload = await response.json();
    } catch (_) {
      throw new Error(`The server returned an unreadable response (${response.status}).`);
    }
    if (!response.ok)
      throw new Error(
        valueText(payload.error || payload.message) || `Request failed (${response.status}).`,
      );
    return payload;
  }

  function showError(message) {
    $("error-banner").textContent = valueText(message);
    $("error-banner").hidden = !message;
  }

  function updateRetrieveButton() {
    $("retrieve").disabled = !state.selected || !state.status?.ready || state.loading;
    $("retrieve").classList.toggle("loading", state.loading);
    $("retrieve").querySelector("span").textContent = state.loading ? "Retrieving…" : "Retrieve results";
    $("results-grid").setAttribute("aria-busy", String(state.loading));
  }

  async function loadStatus() {
    $("connection").className = "connection";
    $("connection").querySelector("span").textContent = "Connecting";
    $("refresh-status").disabled = true;
    try {
      const status = await api("api/status");
      state.status = status;
      $("connection").className = `connection ${status.ready ? "ready" : "error"}`;
      $("connection").querySelector("span").textContent = status.ready
        ? "Data connected"
        : "Awaiting data";
      $("setup-notice").hidden = !!status.ready;
      $("setup-title").textContent = "The catalog is not ready yet";
      $("setup-message").textContent =
        status.message || "Add the product catalog and prepare its embeddings to start exploring.";
      const countProducts = Number(status.product_count || 0);
      const countQueries = Number(status.query_count || 0);
      $("dataset-summary").textContent =
        `${number.format(countProducts)} products · ${number.format(countQueries)} queries`;
      $("model-name").textContent = [
        valueText(status.model),
        status.dimensions ? `${number.format(status.dimensions)} dimensions` : "",
      ]
        .filter(Boolean)
        .join(" · ");
      const previousLanguage = $("language").value;
      $("language").replaceChildren(make("option", "", "All languages"));
      $("language").firstElementChild.value = "";
      for (const language of status.languages || []) {
        const option = make("option", "", languageLabel(language));
        option.value = language;
        $("language").append(option);
      }
      $("language").value = previousLanguage;
      if (!$("language").value) $("language").value = "";
      $("query-note").querySelector("span").textContent = status.custom_query_available
        ? "Select a query with a supplied embedding to inspect its results."
        : "Uses the supplied query embeddings. New free-text prompts need access to the original encoder.";
      if (status.filters) populateFilters(status.filters);
    } catch (error) {
      $("connection").className = "connection error";
      $("connection").querySelector("span").textContent = "Connection issue";
      $("setup-notice").hidden = false;
      $("setup-title").textContent = "Could not connect to the data service";
      $("setup-message").textContent = error.message;
      $("dataset-summary").textContent = "Data service unavailable";
      state.status = null;
    } finally {
      $("refresh-status").disabled = false;
      updateRetrieveButton();
    }
  }

  async function loadQueries(append = false) {
    if (state.queryRequest) state.queryRequest.abort();
    const controller = new AbortController();
    state.queryRequest = controller;
    state.queryLoading = true;
    $("query-list").classList.add("loading");
    $("query-list").setAttribute("aria-busy", "true");
    $("load-more").disabled = true;
    const params = new URLSearchParams({
      language: $("language").value,
      search: $("query-search").value.trim(),
      limit: "100",
      offset: String(append ? state.queries.length : 0),
    });
    try {
      const payload = await api(`api/queries?${params}`, { signal: controller.signal });
      const incoming = Array.isArray(payload.queries) ? payload.queries : [];
      state.queries = append ? [...state.queries, ...incoming] : incoming;
      state.queryTotal = Number(payload.total ?? state.queries.length);
      renderQueries();
    } catch (error) {
      if (error.name === "AbortError") return;
      if (!append) {
        state.queries = [];
        $("query-list").replaceChildren(
          make("p", "query-empty", `Queries could not be loaded. ${error.message}`),
        );
        $("query-count").textContent = "Queries unavailable";
      }
      $("load-more").hidden = true;
    } finally {
      if (state.queryRequest === controller) {
        state.queryLoading = false;
        $("query-list").classList.remove("loading");
        $("query-list").setAttribute("aria-busy", "false");
        $("load-more").disabled = false;
      }
    }
  }

  function renderQueries() {
    const fragment = document.createDocumentFragment();
    $("query-count").textContent =
      `${number.format(state.queryTotal)} ${state.queryTotal === 1 ? "query" : "queries"}`;
    for (const query of state.queries) {
      const button = make("button", "query-button");
      button.type = "button";
      button.setAttribute("role", "listitem");
      const selected = state.selected && String(state.selected.id) === String(query.id);
      button.classList.toggle("selected", !!selected);
      button.setAttribute("aria-current", selected ? "true" : "false");
      button.append(make("span", "query-text", query.text));
      const meta = make("span", "query-meta");
      meta.append(make("span", "query-language", query.language || "?"));
      if (query.searches !== null && query.searches !== undefined) {
        const searches = Number(query.searches);
        meta.append(
          make("span", "", `${number.format(searches)} ${searches === 1 ? "search" : "searches"}`),
        );
      }
      meta.append(make("span", "query-arrow", "↗"));
      button.append(meta);
      button.addEventListener("click", () => selectQuery(query));
      fragment.append(button);
    }
    if (!state.queries.length)
      fragment.append(
        make(
          "p",
          "query-empty",
          $("query-search").value.trim()
            ? "No dataset queries match this search. Try another word or language."
            : "No queries are available. Check that the query dataset has been prepared.",
        ),
      );
    $("query-list").replaceChildren(fragment);
    $("load-more").hidden = state.queries.length >= state.queryTotal || !state.queries.length;
  }

  function selectQuery(query) {
    state.selected = query;
    renderQueries();
    renderSelection();
    updateRetrieveButton();
    if (state.status?.ready) retrieve();
  }

  function renderSelection() {
    $("selection-summary").hidden = !state.selected;
    if (!state.selected) return;
    $("selected-text").textContent = state.selected.text;
    const pieces = [languageLabel(state.selected.language)];
    if (state.selected.word_count) pieces.push(`${state.selected.word_count} words`);
    if (state.selected.searches !== undefined && state.selected.searches !== null) {
      const count = Number(state.selected.searches);
      pieces.push(`${number.format(count)} recorded ${count === 1 ? "search" : "searches"}`);
    }
    $("selected-meta").textContent = pieces.join(" · ");
  }

  function fingerprint() {
    return JSON.stringify({
      id: state.selected?.id,
      mode: state.mode,
      k: state.k,
      filters: state.filters,
    });
  }

  function markPending() {
    if (state.lastRun && state.lastRun !== fingerprint()) {
      $("run-meta").textContent = "Settings changed · retrieve to update";
      $("run-meta").classList.add("unsent-note");
    }
  }

  function setK(raw) {
    const k = Math.max(1, Math.min(100, Math.round(Number(raw) || 1)));
    state.k = k;
    $("top-k").value = String(k);
    $("top-k-range").value = String(k);
    markPending();
  }

  function populateFilters(filters) {
    const entries = [
      ["brand", "brands", "All brands"],
      ["section", "sections", "All sections"],
      ["family", "families", "All families"],
    ];
    for (const [key, plural, label] of entries) {
      if (!Array.isArray(filters[plural])) continue;
      const select = $(`filter-${key}`);
      const fragment = document.createDocumentFragment();
      const option = make("option", "", label);
      option.value = "";
      fragment.append(option);
      for (const value of filters[plural]) {
        const item = make("option", "", valueText(value));
        item.value = valueText(value);
        fragment.append(item);
      }
      // Preserve the selected filter even if the current response lists only its matching values.
      if (state.filters[key] && !filters[plural].map(valueText).includes(state.filters[key])) {
        const item = make("option", "", state.filters[key]);
        item.value = state.filters[key];
        fragment.append(item);
      }
      select.replaceChildren(fragment);
      select.value = state.filters[key];
    }
  }

  function loadingProducts() {
    const fragment = document.createDocumentFragment();
    for (let i = 0; i < Math.min(state.k, 8); i += 1) {
      const card = make("div", "loading-card");
      card.setAttribute("aria-hidden", "true");
      card.append(
        make("div", "product-image-wrap"),
        make("div", "skeleton-line"),
        make("div", "skeleton-line short"),
      );
      fragment.append(card);
    }
    $("results-grid").replaceChildren(fragment);
  }

  async function retrieve() {
    if (!state.selected || !state.status?.ready) return;
    if (state.retrievalRequest) state.retrievalRequest.abort();
    const controller = new AbortController();
    state.retrievalRequest = controller;
    state.loading = true;
    const requestKey = fingerprint();
    updateRetrieveButton();
    showError("");
    $("empty-state").hidden = true;
    $("score-panel").hidden = true;
    $("results-heading").hidden = true;
    $("run-meta").textContent = "Searching the catalog…";
    $("run-meta").classList.remove("unsent-note");
    loadingProducts();
    try {
      const payload = await api("api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          query_id: String(state.selected.id),
          mode: state.mode,
          k: state.k,
          filters: state.filters,
        }),
      });
      if (state.retrievalRequest !== controller) return;
      state.results = Array.isArray(payload.results) ? payload.results : [];
      state.scores = state.results.map((product) => Number(product.score));
      state.runMode = payload.mode;
      state.selectedCount = payload.selected_count;
      state.cutoff = Math.min(state.selectedCount, state.results.length);
      $("cutoff-note").textContent =
        state.runMode === "smartcut"
          ? "Moving the highlight does not change SmartCut’s decision."
          : "Cosine baseline · manual highlight";
      state.lastRun = requestKey;
      if (payload.filters) populateFilters(payload.filters);
      $("run-meta").replaceChildren();
      const ms = Number(payload.search_ms);
      if (Number.isFinite(ms))
        $("run-meta").append(
          make("strong", "", `${ms < 10 ? ms.toFixed(1) : number.format(Math.round(ms))} ms retrieval`),
        );
      $("run-meta").append(
        make("br"),
        document.createTextNode(
          `${number.format(Number(payload.total_candidates ?? state.results.length))} candidate products`,
        ),
      );
      $("visual-cutoff").max = String(state.results.length);
      $("visual-cutoff").value = String(state.cutoff);
      renderProducts();
      updateCutoff();
      $("score-panel").hidden = !state.results.length;
      $("results-heading").hidden = !state.results.length;
      if (!state.results.length) showNoResults();
      if (requestKey !== fingerprint()) markPending();
    } catch (error) {
      if (error.name === "AbortError") return;
      state.results = [];
      state.scores = [];
      $("results-grid").replaceChildren();
      $("run-meta").textContent = "Retrieval did not complete";
      showError(error.message);
    } finally {
      if (state.retrievalRequest === controller) {
        state.loading = false;
        updateRetrieveButton();
      }
    }
  }

  function showNoResults() {
    $("empty-state").hidden = false;
    $("empty-state").querySelector(".eyebrow").textContent = "NO MATCHING CANDIDATES";
    $("empty-state").querySelector("h3").textContent = "No products in this selection.";
    $("empty-state").querySelector("p").textContent =
      "Try clearing the catalog filters or choosing another dataset query.";
    $("empty-state").querySelector(".empty-footnote").textContent =
      "An empty candidate list does not by itself mean the query has no relevant products.";
  }

  function safeImageUrl(raw) {
    if (!raw) return null;
    try {
      const url = new URL(valueText(raw), window.location.href);
      return ["http:", "https:"].includes(url.protocol) ? url.href : null;
    } catch (_) {
      return null;
    }
  }

  function missingImage() {
    const fallback = make("div", "missing-image");
    const svg = svgNode("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" });
    svg.append(
      svgNode("rect", { x: "3", y: "3", width: "18", height: "18", rx: "2" }),
      svgNode("circle", { cx: "8.5", cy: "8.5", r: "1.5" }),
      svgNode("path", { d: "m21 15-5-5L5 21" }),
    );
    fallback.append(svg, make("span", "", "Image unavailable"));
    return fallback;
  }

  function productImage(product, detail = false) {
    const url = safeImageUrl(product.image_url);
    if (!url) return missingImage();
    const image = make("img", detail ? "" : "product-image");
    image.alt = valueText(product.title) || "Product image";
    image.src = url;
    image.loading = detail ? "eager" : "lazy";
    image.decoding = "async";
    image.referrerPolicy = "no-referrer";
    image.addEventListener("error", () => image.replaceWith(missingImage()), { once: true });
    return image;
  }

  function priceText(price) {
    if (price === undefined || price === null || price === "") return "";
    if (typeof price === "object" && price.amount !== undefined) {
      try {
        if (price.currency)
          return new Intl.NumberFormat(undefined, {
            style: "currency",
            currency: price.currency,
          }).format(price.amount);
      } catch (_) {
        /* Keep the provided amount and currency below. */
      }
      return `${price.amount}${price.currency ? ` ${price.currency}` : ""}`;
    }
    return valueText(price);
  }

  function scoreText(score) {
    const scoreNumber = Number(score);
    return Number.isFinite(scoreNumber)
      ? scoreNumber.toFixed(state.runMode === "smartcut" ? 5 : 3)
      : "—";
  }

  function renderProducts() {
    const fragment = document.createDocumentFragment();
    for (const [index, product] of state.results.entries()) {
      const card = make("article", "product-card");
      card.dataset.index = String(index);
      const button = make("button", "product-button");
      button.type = "button";
      button.setAttribute(
        "aria-label",
        `View product ${product.rank ?? index + 1}: ${valueText(product.title) || "Untitled product"}`,
      );
      const image = make("div", "product-image-wrap");
      image.append(
        productImage(product),
        make("span", "product-rank", `#${product.rank ?? index + 1}`),
        make("span", "product-score", scoreText(product.score)),
      );
      const brand = make("div", "product-brand");
      brand.append(
        make("span", "", product.brand || product.section || ""),
        make("span", "product-price", priceText(product.price)),
      );
      button.append(
        image,
        brand,
        make("h4", "product-title", product.title || product.family || "Untitled product"),
        make(
          "div",
          "product-color",
          [product.color, product.family].map(valueText).filter(Boolean).join(" · "),
        ),
      );
      button.addEventListener("click", () => showProduct(product, index));
      card.append(button);
      fragment.append(card);
    }
    $("results-grid").replaceChildren(fragment);
  }

  function updateCutoff() {
    state.cutoff = Math.max(0, Math.min(state.results.length, Number($("visual-cutoff").value)));
    $("cutoff-value").textContent = `${state.cutoff} / ${state.results.length}`;
    $("results-title").textContent =
      state.runMode === "smartcut"
        ? `SmartCut selected ${number.format(state.selectedCount)} products`
        : `${state.results.length} products ranked by similarity`;
    $("results-subtitle").textContent =
      `Previewing the first ${state.results.length} products · ${state.cutoff} highlighted`;
    for (const card of $("results-grid").querySelectorAll(".product-card"))
      card.classList.toggle("beyond-cutoff", Number(card.dataset.index) >= state.cutoff);
    renderChart();
  }

  function svgNode(tag, attributes = {}, text) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, String(value));
    if (text !== undefined) element.textContent = String(text);
    return element;
  }

  function renderChart() {
    const svg = $("score-chart");
    svg.replaceChildren();
    const points = state.scores
      .map((score, index) => ({ score, index }))
      .filter(({ score }) => Number.isFinite(score));
    if (!points.length) return;
    const width = 800,
      left = 38,
      right = 8,
      top = 13,
      bottom = 88;
    const rawMin = Math.min(...points.map(({ score }) => score));
    const rawMax = Math.max(...points.map(({ score }) => score));
    const padding = Math.max((rawMax - rawMin) * 0.13, 0.006);
    const min = rawMin - padding,
      max = rawMax + padding;
    const x = (index) =>
      state.results.length === 1
        ? (left + width - right) / 2
        : left + (index * (width - left - right)) / (state.results.length - 1);
    const y = (score) => bottom - ((score - min) * (bottom - top)) / (max - min);
    const textStyle = {
      fill: "#a4ae99",
      stroke: "none",
      "font-size": "8",
      "font-family": "-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
    };
    for (const fraction of [0, 0.5, 1]) {
      const score = min + fraction * (max - min),
        lineY = y(score);
      svg.append(
        svgNode("line", {
          x1: left,
          x2: width - right,
          y1: lineY,
          y2: lineY,
          stroke: "#edf0e8",
          "stroke-width": 1,
        }),
        svgNode(
          "text",
          { x: left - 9, y: lineY + 3, "text-anchor": "end", ...textStyle },
          score.toFixed(state.runMode === "smartcut" ? 3 : 2),
        ),
      );
    }
    const linePoints = points.map(({ score, index }) => `${x(index)},${y(score)}`).join(" ");
    const areaPoints = `${x(points[0].index)},${bottom} ${linePoints} ${x(points[points.length - 1].index)},${bottom}`;
    svg.append(
      svgNode("polygon", { points: areaPoints, fill: "#f2f5ed", stroke: "none" }),
      svgNode("polyline", { points: linePoints, fill: "none", stroke: "#cbd5c4", "stroke-width": "2" }),
    );
    const retained = points.filter(({ index }) => index < state.cutoff);
    if (retained.length) {
      const retainedPoints = retained.map(({ score, index }) => `${x(index)},${y(score)}`).join(" ");
      svg.append(
        svgNode("polygon", {
          points: `${x(retained[0].index)},${bottom} ${retainedPoints} ${x(retained[retained.length - 1].index)},${bottom}`,
          fill: "#e5eee3",
          stroke: "none",
        }),
        svgNode("polyline", {
          points: retainedPoints,
          fill: "none",
          stroke: "#4d745a",
          "stroke-width": "2",
        }),
      );
    }
    const boundary =
      state.cutoff === 0
        ? left
        : state.cutoff >= state.results.length
          ? width - right
          : (x(state.cutoff - 1) + x(state.cutoff)) / 2;
    if (state.cutoff < state.results.length)
      svg.append(
        svgNode("line", {
          x1: boundary,
          x2: boundary,
          y1: top - 2,
          y2: bottom,
          stroke: "#9aaa91",
          "stroke-dasharray": "3 4",
          "stroke-width": "1",
        }),
      );
    for (const { score, index } of points) {
      const dot = svgNode("circle", {
        cx: x(index),
        cy: y(score),
        r: points.length > 50 ? "1.5" : "2.3",
        fill: index < state.cutoff ? "#4d745a" : "#cad3c4",
        stroke: "none",
      });
      dot.append(svgNode("title", {}, `Rank ${index + 1}: ${score.toFixed(4)}`));
      svg.append(dot);
    }
    const ticks = [
      ...new Set([0, Math.floor((state.results.length - 1) / 2), state.results.length - 1]),
    ];
    for (const index of ticks)
      svg.append(
        svgNode(
          "text",
          { x: x(index), y: 105, "text-anchor": "middle", ...textStyle },
          String(index + 1),
        ),
      );
    svg.setAttribute(
      "aria-label",
      `${state.results.length} ranking scores, ranging from ${rawMin.toFixed(3)} to ${rawMax.toFixed(3)}. Highlight ends at rank ${state.cutoff}.`,
    );
  }

  function showProduct(product, index) {
    $("detail-image-wrap").replaceChildren(productImage(product, true));
    $("detail-rank").textContent =
      `RANK ${product.rank ?? index + 1} · ${state.runMode === "smartcut" ? "FUSION SCORE" : "COSINE"} ${scoreText(product.score)}`;
    $("detail-title").textContent = product.title || product.family || "Untitled product";
    $("detail-description").textContent =
      valueText(product.description) || "No product description supplied.";
    const fragment = document.createDocumentFragment();
    const metadata = [
      ["Product ID", product.id],
      ["Brand", product.brand],
      ["Section", product.section],
      ["Family", product.family],
      ["Color", product.color],
      ["Price", priceText(product.price)],
      ["Composition", product.composition],
    ];
    for (const [key, value] of metadata) {
      if (!valueText(value)) continue;
      fragment.append(make("dt", "", key), make("dd", "", valueText(value)));
    }
    $("detail-metadata").replaceChildren(fragment);
    $("product-dialog").showModal();
  }

  let searchTimer;
  $("query-search").addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadQueries(), 180);
  });
  $("query-search").addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      clearTimeout(searchTimer);
      loadQueries();
    }
  });
  $("language").addEventListener("change", () => {
    clearTimeout(searchTimer);
    loadQueries();
  });
  $("load-more").addEventListener("click", () => loadQueries(true));
  $("retrieve").addEventListener("click", retrieve);
  $("top-k-range").addEventListener("input", (event) => setK(event.target.value));
  $("top-k").addEventListener("change", (event) => setK(event.target.value));
  $("top-k").addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      setK(event.target.value);
      retrieve();
    }
  });
  $("visual-cutoff").addEventListener("input", updateCutoff);
  for (const button of document.querySelectorAll("[data-mode]")) {
    button.addEventListener("click", () => {
      state.mode = button.dataset.mode;
      for (const modeButton of document.querySelectorAll("[data-mode]")) {
        modeButton.classList.toggle("active", modeButton === button);
        modeButton.setAttribute("aria-pressed", String(modeButton === button));
      }
      markPending();
    });
  }
  for (const key of ["brand", "section", "family"]) {
    $(`filter-${key}`).addEventListener("change", (event) => {
      state.filters[key] = event.target.value;
      $("clear-filters").hidden = !Object.values(state.filters).some(Boolean);
      markPending();
    });
  }
  $("clear-filters").addEventListener("click", () => {
    for (const key of Object.keys(state.filters)) {
      state.filters[key] = "";
      $(`filter-${key}`).value = "";
    }
    $("clear-filters").hidden = true;
    markPending();
  });
  $("refresh-status").addEventListener("click", async () => {
    await loadStatus();
    await loadQueries();
  });
  $("close-dialog").addEventListener("click", () => $("product-dialog").close());
  $("product-dialog").addEventListener("click", (event) => {
    if (event.target !== $("product-dialog")) return;
    const rect = event.target.getBoundingClientRect();
    if (
      event.clientX < rect.left ||
      event.clientX > rect.right ||
      event.clientY < rect.top ||
      event.clientY > rect.bottom
    )
      event.target.close();
  });

  Promise.all([loadStatus(), loadQueries()]);
})();
