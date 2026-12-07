/* ==========================================================================
   Sourcecraft — MSME vendor matching
   Vanilla JS client for the FastAPI search API.
   ========================================================================== */

"use strict";

const dom = {};
const state = {
  busy: false,
  k: 3,
  theme: "light",
  health: null,
  facets: { categories: [], cities: [], states: [] },
  recent: [],
  controller: null,
};

const RECENT_KEY = "sourcecraft.recent.v1";
const ORDER = ["semantic", "category", "location"];
const SIGNAL_META = {
  semantic: { label: "Semantic", cls: "sig-semantic", icon: "sparkle" },
  category: { label: "Category", cls: "sig-category", icon: "squares-four" },
  location: { label: "Location", cls: "sig-location", icon: "map-pin" },
};

let traceCounter = 0;

/* --------------------------------------------------------------------------
   Boot
   -------------------------------------------------------------------------- */

document.addEventListener("DOMContentLoaded", init);

function init() {
  cacheDom();
  state.theme = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
  state.recent = loadRecent();

  bindEvents();
  renderTheme();
  renderRecent();
  autoGrow();
  syncSidebarMode();

  if (typeof mobileQuery.addEventListener === "function") {
    mobileQuery.addEventListener("change", syncSidebarMode);
  } else if (typeof mobileQuery.addListener === "function") {
    mobileQuery.addListener(syncSidebarMode);
  }

  loadHealth();
  loadFacets();
}

function cacheDom() {
  const ids = [
    "sidebar", "brandHome", "sidebarClose", "newSearchBtn", "discoverNav",
    "howItWorksBtn", "clearRecent", "recentList", "statVendors",
    "statCategories", "statCities", "modelName", "readyText", "sidebarScrim",
    "menuBtn", "statusPill", "statusText", "themeToggle", "themeColor",
    "threadScroll", "thread", "hero", "turns", "queryInput", "composerForm",
    "categoryFilter", "locationFilter", "strictToggle", "sendBtn",
    "composerAlert", "composerAlertText", "liveStatus", "howDialog",
    "howItWorksHero",
  ];
  for (const id of ids) {
    dom[id] = document.getElementById(id);
  }
  dom.workspace = document.querySelector(".workspace");
}

const mobileQuery = window.matchMedia("(max-width: 1024px)");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

/* --------------------------------------------------------------------------
   Events
   -------------------------------------------------------------------------- */

function bindEvents() {
  dom.brandHome.addEventListener("click", (event) => {
    event.preventDefault();
    startNewSearch();
  });
  dom.discoverNav.addEventListener("click", (event) => {
    event.preventDefault();
    startNewSearch();
  });
  dom.newSearchBtn.addEventListener("click", startNewSearch);

  dom.menuBtn.addEventListener("click", openSidebar);
  dom.sidebarClose.addEventListener("click", () => closeSidebar());
  dom.sidebarScrim.addEventListener("click", () => closeSidebar());

  // Close the drawer when a navigation target is used.
  dom.howItWorksBtn.addEventListener("click", () => {
    closeSidebar(false);
    openHowDialog();
  });
  dom.howItWorksHero.addEventListener("click", openHowDialog);
  dom.howDialog.addEventListener("click", (event) => {
    if (event.target === dom.howDialog) dom.howDialog.close();
  });
  document.querySelectorAll("[data-close-dialog]").forEach((button) => {
    button.addEventListener("click", () => dom.howDialog.close());
  });

  dom.themeToggle.addEventListener("click", toggleTheme);
  dom.composerForm.addEventListener("submit", onSubmit);
  dom.queryInput.addEventListener("input", () => {
    autoGrow();
    clearAlert();
    dom.queryInput.removeAttribute("aria-invalid");
  });
  dom.queryInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      dom.composerForm.requestSubmit();
    }
  });
  dom.composerForm.addEventListener("click", (event) => {
    const button = event.target.closest("[data-k]");
    if (!button) return;
    setTopK(Number(button.dataset.k));
  });
  dom.categoryFilter.addEventListener("change", clearAlert);
  dom.locationFilter.addEventListener("change", clearAlert);
  dom.strictToggle.addEventListener("change", clearAlert);

  dom.recentList.addEventListener("click", onRecentClick);
  dom.clearRecent.addEventListener("click", clearRecent);

  document.querySelectorAll(".example-card").forEach((button) => {
    button.addEventListener("click", () => {
      submitSearch({
        query: button.dataset.query,
        topK: state.k,
        category: dom.categoryFilter.value,
        location: dom.locationFilter.value,
        strict: dom.strictToggle.checked,
      });
    });
  });

  document.addEventListener("keydown", onDocumentKeydown);
}

function onDocumentKeydown(event) {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    startNewSearch();
    return;
  }
  if (event.key === "Escape") {
    closeSidebar();
  }
}

function onSubmit(event) {
  event.preventDefault();
  submitSearch({
    query: dom.queryInput.value,
    topK: state.k,
    category: dom.categoryFilter.value,
    location: dom.locationFilter.value,
    strict: dom.strictToggle.checked,
  });
}

/* --------------------------------------------------------------------------
   Sidebar + theme
   -------------------------------------------------------------------------- */

function openSidebar() {
  dom.sidebar.classList.add("is-open");
  dom.sidebarScrim.classList.add("is-open");
  dom.menuBtn.setAttribute("aria-expanded", "true");
  if (mobileQuery.matches) {
    dom.sidebar.inert = false;
    dom.workspace.inert = true;
    dom.sidebarScrim.tabIndex = 0;
  }
  window.setTimeout(() => dom.sidebarClose.focus(), 80);
}

function closeSidebar(restoreFocus = true) {
  const wasOpen = dom.sidebar.classList.contains("is-open");
  dom.sidebar.classList.remove("is-open");
  dom.sidebarScrim.classList.remove("is-open");
  dom.menuBtn.setAttribute("aria-expanded", "false");
  dom.sidebarScrim.tabIndex = -1;

  if (mobileQuery.matches) {
    dom.sidebar.inert = true;
    dom.workspace.inert = false;
  }
  if (wasOpen && restoreFocus && mobileQuery.matches) {
    dom.menuBtn.focus();
  }
}

function syncSidebarMode() {
  const mobile = mobileQuery.matches;
  if (!mobile) {
    dom.sidebar.classList.remove("is-open");
    dom.sidebarScrim.classList.remove("is-open");
    dom.menuBtn.setAttribute("aria-expanded", "false");
    dom.sidebar.inert = false;
    dom.workspace.inert = false;
    dom.sidebarScrim.tabIndex = -1;
    return;
  }
  const open = dom.sidebar.classList.contains("is-open");
  dom.sidebar.inert = !open;
  dom.workspace.inert = open;
}

function renderTheme() {
  const dark = state.theme === "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  dom.themeToggle.innerHTML = `<i class="ph ph-${dark ? "sun" : "moon"}" aria-hidden="true"></i>`;
  dom.themeToggle.setAttribute(
    "aria-label",
    dark ? "Switch to light theme" : "Switch to dark theme"
  );
  dom.themeToggle.title = dark ? "Switch to light theme" : "Switch to dark theme";
  dom.themeColor.setAttribute("content", dark ? "#09090b" : "#fafafa");
}

function toggleTheme() {
  state.theme = state.theme === "dark" ? "light" : "dark";
  try {
    localStorage.setItem("sourcecraft.theme", state.theme);
  } catch (error) {
    /* Storage may be unavailable; the theme still works for this session. */
  }
  renderTheme();
  announce(`${state.theme === "dark" ? "Dark" : "Light"} theme enabled.`);
}

function openHowDialog() {
  if (!dom.howDialog.open) dom.howDialog.showModal();
}

/* --------------------------------------------------------------------------
   API load
   -------------------------------------------------------------------------- */

async function loadHealth() {
  try {
    const response = await fetch("/health", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    state.health = data;

    dom.statVendors.textContent = String(data.vendors);
    dom.modelName.textContent = shortModel(data.model);
    dom.readyText.textContent = "Ready";
    setStatus(
      "ok",
      "Index ready",
      `${data.vendors} vendors · ${shortModel(data.model)} · ${data.embedding_dim}-d · ${data.index_type}`
    );
  } catch (error) {
    dom.readyText.textContent = "Offline";
    setStatus("error", "API offline", "Could not reach /health. Start the FastAPI server and refresh.");
  }
}

async function loadFacets() {
  try {
    const response = await fetch("/facets", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    state.facets = {
      categories: Array.isArray(data.categories) ? data.categories : [],
      cities: Array.isArray(data.cities) ? data.cities : [],
      states: Array.isArray(data.states) ? data.states : [],
    };
    dom.statCategories.textContent = String(state.facets.categories.length);
    dom.statCities.textContent = String(state.facets.cities.length);
    fillFacets();
  } catch (error) {
    /* Search still works without filters; leave the selects on "Any". */
  }
}

function fillFacets() {
  const previousCategory = dom.categoryFilter.value;
  const previousLocation = dom.locationFilter.value;

  dom.categoryFilter.innerHTML =
    '<option value="">Any category</option>' +
    state.facets.categories
      .map((category) => `<option value="${esc(category)}">${esc(category)}</option>`)
      .join("");

  dom.locationFilter.innerHTML =
    '<option value="">Any location</option>' +
    `<optgroup label="Cities">${state.facets.cities
      .map((city) => `<option value="${esc(city)}">${esc(city)}</option>`)
      .join("")}</optgroup>` +
    `<optgroup label="States">${state.facets.states
      .map((stateName) => `<option value="${esc(stateName)}">${esc(stateName)}</option>`)
      .join("")}</optgroup>`;

  if (previousCategory) dom.categoryFilter.value = previousCategory;
  if (previousLocation) dom.locationFilter.value = previousLocation;
}

function setStatus(kind, label, title) {
  dom.statusPill.dataset.state = kind;
  dom.statusText.textContent = label;
  dom.statusPill.title = title || label;
}

function shortModel(name) {
  if (!name) return "all-MiniLM-L6-v2";
  const parts = String(name).split("/");
  return parts[parts.length - 1];
}

/* --------------------------------------------------------------------------
   Search flow
   -------------------------------------------------------------------------- */

function submitSearch(filters) {
  if (state.busy) return;

  const query = String(filters.query || "").trim();
  if (!query) {
    showAlert("Describe the part, process, or capability you need.");
    dom.queryInput.setAttribute("aria-invalid", "true");
    dom.queryInput.classList.remove("is-invalid");
    void dom.queryInput.offsetWidth;
    dom.queryInput.classList.add("is-invalid");
    dom.queryInput.focus();
    window.setTimeout(() => dom.queryInput.classList.remove("is-invalid"), 320);
    return;
  }

  const category = filters.category || "";
  const location = filters.location || "";
  const strict = Boolean(filters.strict);

  if (strict && !category && !location) {
    showAlert("Choose a category or location to use strict mode.");
    dom.categoryFilter.focus();
    return;
  }

  runSearch({
    query,
    topK: Number(filters.topK) || state.k,
    category,
    location,
    strict,
  });
}

async function runSearch(filters) {
  if (state.busy) return;
  const query = String(filters.query || "").trim();
  if (!query) return;

  // Sync the composer to the filters this run will use, then read back the
  // effective values (guards against stale localStorage options).
  setTopK(Number(filters.topK) || state.k);
  dom.categoryFilter.value = filters.category || "";
  dom.locationFilter.value = filters.location || "";
  dom.strictToggle.checked = Boolean(filters.strict);
  const category = dom.categoryFilter.value;
  const location = dom.locationFilter.value;
  const strict = Boolean(filters.strict) && Boolean(category || location);
  dom.strictToggle.checked = strict;

  const active = {
    query,
    topK: state.k,
    category,
    location,
    strict,
  };

  closeSidebar(false);
  clearAlert();
  dom.queryInput.value = "";
  dom.queryInput.removeAttribute("aria-invalid");
  autoGrow();
  dom.thread.classList.add("has-turns");
  setBusy(true);

  const userTurn = appendUserTurn(active);
  const content = createAssistantTurn();
  content.innerHTML = renderLoading();
  const animation = animateLoading(content.firstElementChild);
  scrollTurnIntoView(userTurn);
  announce(`Searching the catalogue for: ${query}`);

  const controller = new AbortController();
  state.controller = controller;
  const minimum = delay(reducedMotion.matches ? 300 : 1250);

  try {
    const response = await fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: active.query,
        top_k: active.topK,
        category: active.category || null,
        location: active.location || null,
        strict: active.strict,
      }),
      signal: controller.signal,
    });

    if (!response.ok) {
      let message = `The search service returned HTTP ${response.status}.`;
      try {
        const body = await response.json();
        if (body && typeof body.detail === "string") message = body.detail;
        else if (body && Array.isArray(body.detail)) {
          const parts = body.detail.map((item) => item.msg).filter(Boolean);
          if (parts.length) message = parts.join(" ");
        }
      } catch (error) {
        /* Keep the HTTP fallback message. */
      }
      throw new Error(message);
    }

    const data = await response.json();
    await minimum;
    if (controller.signal.aborted) return;

    animation.finish();
    await delay(reducedMotion.matches ? 0 : 220);
    if (controller.signal.aborted) return;

    renderResponse(content, data, active);
    scrollTurnIntoView(userTurn);
    const trace = data.trace || {};
    addRecent({
      ...active,
      count: data.count,
      ms: trace.total_ms,
      ts: Date.now(),
    });

    if (data.count === 1) {
      announce("Found 1 vendor match.");
    } else if (data.count > 1) {
      announce(`Found ${data.count} vendor matches.`);
    } else {
      announce("No vendors matched those filters. Try relaxing the search.");
    }
  } catch (error) {
    if (error.name === "AbortError") return;
    await minimum;
    if (controller.signal.aborted) return;
    animation.stop();
    renderError(content, error, active);
    scrollTurnIntoView(userTurn);
    announce("The search could not run. Check that the API is running.");
  } finally {
    if (state.controller === controller) {
      state.controller = null;
      setBusy(false);
    }
  }
}

function setBusy(busy) {
  state.busy = busy;
  dom.composerForm.classList.toggle("is-busy", busy);
  dom.sendBtn.disabled = busy;
  dom.sendBtn.classList.toggle("is-loading", busy);
  dom.sendBtn.innerHTML = `<i class="ph ph-${busy ? "circle-notch" : "arrow-up"}" aria-hidden="true"></i>`;
  dom.sendBtn.setAttribute("aria-label", busy ? "Searching vendors" : "Search vendors");
  dom.newSearchBtn.disabled = busy;
  dom.workspace.setAttribute("aria-busy", busy ? "true" : "false");
}

function startNewSearch() {
  if (state.busy) return;
  closeSidebar(false);
  dom.turns.innerHTML = "";
  dom.thread.classList.remove("has-turns");
  dom.threadScroll.scrollTo({
    top: 0,
    behavior: reducedMotion.matches ? "auto" : "smooth",
  });
  dom.queryInput.value = "";
  dom.queryInput.removeAttribute("aria-invalid");
  autoGrow();
  setTopK(3);
  dom.categoryFilter.value = "";
  dom.locationFilter.value = "";
  dom.strictToggle.checked = false;
  clearAlert();
  window.setTimeout(() => dom.queryInput.focus({ preventScroll: true }), 160);
  announce("New search. Describe what you need.");
}

/* --------------------------------------------------------------------------
   Composer helpers
   -------------------------------------------------------------------------- */

function showAlert(message) {
  dom.composerAlertText.textContent = message;
  dom.composerAlert.hidden = false;
  announce(message);
}

function clearAlert() {
  dom.composerAlert.hidden = true;
  dom.composerAlertText.textContent = "";
}

function setTopK(value) {
  const next = [3, 5, 10].includes(Number(value)) ? Number(value) : 3;
  state.k = next;
  dom.composerForm.querySelectorAll("[data-k]").forEach((button) => {
    const active = Number(button.dataset.k) === next;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", active ? "true" : "false");
  });
}

function autoGrow() {
  const input = dom.queryInput;
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 168)}px`;
}

function announce(message) {
  dom.liveStatus.textContent = "";
  window.setTimeout(() => {
    dom.liveStatus.textContent = message;
  }, 60);
}

/* --------------------------------------------------------------------------
   Turn construction
   -------------------------------------------------------------------------- */

function appendUserTurn(filters) {
  const chips = [];
  if (filters.category) {
    chips.push(queryChip("squares-four", filters.category));
  }
  if (filters.location) {
    chips.push(queryChip("map-pin", filters.location));
  }
  if (filters.strict) {
    chips.push(queryChip("funnel", "Strict", "is-strict"));
  }
  if (!filters.category && !filters.location) {
    chips.push(queryChip("sparkle", "Semantic only"));
  }
  chips.push(queryChip("rows", `Top ${filters.topK}`));

  const turn = document.createElement("div");
  turn.className = "turn turn-user";
  turn.innerHTML = `
    <div class="user-wrap">
      <div class="user-bubble"></div>
      <div class="user-chips">${chips.join("")}</div>
    </div>`;
  turn.querySelector(".user-bubble").textContent = filters.query;
  dom.turns.appendChild(turn);
  return turn;
}

function queryChip(icon, label, extraClass = "") {
  return `<span class="query-chip ${extraClass}"><i class="ph ph-${icon}" aria-hidden="true"></i>${esc(label)}</span>`;
}

function createAssistantTurn() {
  const turn = document.createElement("div");
  turn.className = "turn turn-assistant";
  turn.innerHTML = `
    <div class="assistant-avatar" aria-hidden="true"><i class="ph ph-bridge"></i></div>
    <div class="assistant-content"></div>`;
  dom.turns.appendChild(turn);
  return turn.querySelector(".assistant-content");
}

function scrollTurnIntoView(turn) {
  requestAnimationFrame(() => {
    turn.scrollIntoView({
      behavior: reducedMotion.matches ? "auto" : "smooth",
      block: "start",
    });
  });
}

/* --------------------------------------------------------------------------
   Loading animation
   -------------------------------------------------------------------------- */

function renderLoading() {
  const stages = [
    {
      icon: "cpu",
      title: "Encoding brief",
      detail: "all-MiniLM-L6-v2 · 384 dimensions",
    },
    {
      icon: "database",
      title: "Retrieving candidates",
      detail: "FAISS IndexFlatIP · cosine similarity",
    },
    {
      icon: "sliders-horizontal",
      title: "Re-ranking results",
      detail: "Semantic + category + location",
    },
  ];

  return `
    <div class="load-panel">
      <div class="load-head">
        <span class="thinking-dots" aria-hidden="true"><i></i><i></i><i></i></span>
        <span class="load-title">Running search</span>
        <span class="load-elapsed" data-elapsed>0.0s</span>
      </div>
      <ol class="load-stages">
        ${stages
          .map(
            (stage, index) => `
          <li class="load-stage${index === 0 ? " is-active" : ""}" data-stage="${index}">
            <span class="load-stage-icon"><i class="ph ph-${stage.icon}" aria-hidden="true"></i></span>
            <span class="load-stage-copy">
              <strong>${stage.title}</strong>
              <small>${stage.detail}</small>
            </span>
            <span class="load-stage-state">${index === 0 ? "working" : "queued"}</span>
          </li>`
          )
          .join("")}
      </ol>
      <p class="load-foot">
        <i class="ph ph-info" aria-hidden="true"></i>
        <span>Stage timing is indicative. Final timings are measured server-side.</span>
      </p>
    </div>`;
}

function animateLoading(panel) {
  const stages = Array.from(panel.querySelectorAll(".load-stage"));
  const elapsed = panel.querySelector("[data-elapsed]");
  const started = performance.now();
  const timers = [];
  let current = 0;

  function paint() {
    stages.forEach((stage, index) => {
      const active = index === current;
      const done = index < current;
      stage.classList.toggle("is-active", active);
      stage.classList.toggle("is-done", done);

      const label = stage.querySelector(".load-stage-state");
      label.textContent = done ? "done" : active ? "working" : "queued";

      if (done) {
        const icon = stage.querySelector(".load-stage-icon");
        if (icon && !icon.querySelector(".ph-check")) {
          icon.innerHTML = '<i class="ph ph-check" aria-hidden="true"></i>';
        }
      }
    });
  }

  paint();
  timers.push(
    window.setTimeout(() => {
      current = 1;
      paint();
    }, 430)
  );
  timers.push(
    window.setTimeout(() => {
      current = 2;
      paint();
    }, 830)
  );

  const ticker = window.setInterval(() => {
    elapsed.textContent = `${((performance.now() - started) / 1000).toFixed(1)}s`;
  }, 100);

  function clearTimers() {
    timers.forEach((timer) => window.clearTimeout(timer));
    window.clearInterval(ticker);
  }

  return {
    finish() {
      clearTimers();
      current = stages.length;
      paint();
      elapsed.textContent = `${((performance.now() - started) / 1000).toFixed(1)}s`;
    },
    stop: clearTimers,
  };
}

/* --------------------------------------------------------------------------
   Response rendering
   -------------------------------------------------------------------------- */

function renderResponse(content, data, filters) {
  const trace = data.trace || {
    embedding_ms: 0,
    retrieval_ms: 0,
    rerank_ms: 0,
    total_ms: 0,
    candidate_pool: 0,
    matched_candidates: 0,
    weights: { semantic: 1 },
    top_k: filters.topK,
  };
  const count = Number(data.count) || 0;
  const title =
    count === 0
      ? "No vendors matched"
      : `${count} ${count === 1 ? "vendor" : "vendors"} matched`;

  let sub;
  if (count === 0) {
    sub = "No profiles passed this combination. Broaden the brief or relax the active filters.";
  } else if (filters.strict) {
    sub = "Strict filters applied before ranking.";
  } else if (filters.category || filters.location) {
    sub = "Category and location signals applied.";
  } else {
    sub = "Ranked by semantic similarity across the sample catalogue.";
  }

  const resultsHtml =
    count > 0
      ? `<div class="result-list" role="list" aria-label="Ranked vendor matches">
           ${data.results
             .map((hit, index) => renderResult(hit, index, trace))
             .join("")}
         </div>
         <p class="score-note"><i class="ph ph-info" aria-hidden="true"></i><span>Scores are 0–1 cosine similarity blended with filter boosts, not calibrated probabilities.</span></p>`
      : renderEmpty(filters);

  content.innerHTML = `
    <div class="response">
      <h2 class="response-title">${esc(title)}<span class="title-period">.</span></h2>
      <p class="response-sub">${sub}</p>
      ${renderTrace(trace, count, filters)}
      ${resultsHtml}
    </div>`;

  bindTrace(content);
  bindEmptyActions(content, filters);
}

function renderResult(hit, index, trace) {
  const norm = normalizedWeights(trace.weights);
  const parts = [];

  if (hit.semantic_score != null) {
    const weight = norm.semantic || 0;
    parts.push({
      key: "semantic",
      value: Number(hit.semantic_score),
      weight,
      contribution: Math.max(0, Number(hit.semantic_score) * weight),
    });
  }
  if (hit.category_score != null && norm.category != null) {
    const weight = norm.category || 0;
    parts.push({
      key: "category",
      value: Number(hit.category_score),
      weight,
      contribution: Math.max(0, Number(hit.category_score) * weight),
    });
  }
  if (hit.location_score != null && norm.location != null) {
    const weight = norm.location || 0;
    parts.push({
      key: "location",
      value: Number(hit.location_score),
      weight,
      contribution: Math.max(0, Number(hit.location_score) * weight),
    });
  }

  const score = Math.max(0, Math.min(1, Number(hit.score)));
  const caps = splitList(hit.capabilities);
  const shownCaps = caps.slice(0, 4).join(" · ");
  const moreCaps = caps.length > 4 ? ` · +${caps.length - 4} more` : "";
  const certs = splitList(hit.certifications);
  const isTop = index === 0 && hit.rank === 1;

  const segments = parts
    .map((part) => {
      const meta = SIGNAL_META[part.key];
      const width = Math.max(0, Math.min(100, part.contribution * 100));
      return `<span class="breakdown-seg ${meta.cls}" style="width:${width.toFixed(2)}%" title="${meta.label} contributes ${part.contribution.toFixed(2)} to the blended score"></span>`;
    })
    .join("");

  const composition = parts
    .map((part) => {
      const meta = SIGNAL_META[part.key];
      return `${meta.label} ${(part.contribution * 100).toFixed(0)} percent`;
    })
    .join(", ");

  const legend = parts
    .map((part) => {
      const meta = SIGNAL_META[part.key];
      return `<span class="legend-item" title="${meta.label} score ${part.value.toFixed(2)} · effective weight ${part.weight.toFixed(2)}"><i class="sig-dot ${meta.cls}"></i>${meta.label} <b>${part.value.toFixed(2)}</b></span>`;
    })
    .join("");

  return `
    <article class="result-card${isTop ? " is-top" : ""}" role="listitem" style="--i:${index}">
      <div class="rank-col" aria-hidden="true">
        <span class="rank-num">${String(hit.rank).padStart(2, "0")}</span>
        <span class="rank-line"></span>
      </div>
      <div class="result-body">
        <div class="result-head">
          <div class="result-title-wrap">
            <div class="result-meta">
              <span class="cat-badge"><span class="cat-dot"></span>${esc(hit.category)}</span>
              <span class="loc-meta"><i class="ph ph-map-pin"></i>${esc(hit.city)}, ${esc(hit.state)}</span>
              ${isTop ? '<span class="best-fit">Top match</span>' : ""}
            </div>
            <h3 class="result-name">${esc(hit.name)}</h3>
          </div>
          <div class="score-box" role="img" aria-label="Match score ${score.toFixed(2)} out of 1" title="Blended match score (0–1): semantic similarity plus active filter boosts.">
            <span class="score-value">${score.toFixed(2)}</span>
            <span class="score-label">match score</span>
            <span class="score-meter" aria-hidden="true"><span style="width:${(score * 100).toFixed(1)}%"></span></span>
          </div>
        </div>

        <p class="result-desc">${esc(hit.description)}</p>

        ${
          shownCaps
            ? `<div class="cap-row">
                 <span class="field-label">Capabilities</span>
                 <span class="cap-text" title="${esc(caps.join(", "))}">${esc(shownCaps + moreCaps)}</span>
               </div>`
            : ""
        }

        ${
          certs.length
            ? `<div class="cert-row">
                 <span class="field-label">Certified</span>
                 ${certs
                   .map(
                     (cert) =>
                       `<span class="cert-chip"><i class="ph ph-seal-check" aria-hidden="true"></i>${esc(cert)}</span>`
                   )
                   .join("")}
               </div>`
            : ""
        }

        <div class="breakdown">
          <div class="breakdown-bar" role="img" aria-label="Score composition: ${composition} of a ${score.toFixed(2)} blended score.">
            ${segments}
          </div>
          <div class="breakdown-legend">${legend}</div>
        </div>
      </div>
    </article>`;
}

function renderTrace(trace, count, filters) {
  const norm = normalizedWeights(trace.weights);
  const id = `trace-${++traceCounter}`;
  const total = formatMs(trace.total_ms);
  const strictActive = Boolean(filters.strict && (filters.category || filters.location));

  const segments = ORDER.filter((key) => norm[key] != null)
    .map((key) => {
      const meta = SIGNAL_META[key];
      return `<span class="weight-seg ${meta.cls}" style="width:${(norm[key] * 100).toFixed(2)}%"></span>`;
    })
    .join("");

  const chips = ORDER.filter((key) => norm[key] != null)
    .map((key) => {
      const meta = SIGNAL_META[key];
      return `<span class="weight-chip"><i class="sig-dot ${meta.cls}"></i>${meta.label} <b>${norm[key].toFixed(2)}</b></span>`;
    })
    .join("");

  const rerankDetail = strictActive
    ? `${trace.matched_candidates} passed filters`
    : `${trace.matched_candidates} candidates scored`;

  return `
    <div class="trace-card">
      <button class="trace-summary" type="button" aria-expanded="false" aria-controls="${id}">
        <span class="trace-icon"><i class="ph ph-arrows-clockwise" aria-hidden="true"></i></span>
        <span class="trace-main"><strong>${total}</strong><span> · ${trace.candidate_pool} scanned · ${count} shown</span></span>
        <span class="trace-mini">
          <span>embed ${formatMs(trace.embedding_ms)}</span>
          <span>faiss ${formatMs(trace.retrieval_ms)}</span>
          <span>re-rank ${formatMs(trace.rerank_ms)}</span>
        </span>
        ${strictActive ? '<span class="trace-strict"><i class="ph ph-funnel" aria-hidden="true"></i>Strict</span>' : ""}
        <i class="ph ph-caret-down trace-chevron" aria-hidden="true"></i>
      </button>

      <div class="trace-details" id="${id}" hidden>
        <div class="trace-stages">
          <div class="trace-stage">
            <span class="ts-icon"><i class="ph ph-cpu" aria-hidden="true"></i></span>
            <div class="ts-copy">
              <span class="ts-label">Encode</span>
              <span class="ts-value">${formatMs(trace.embedding_ms)}</span>
              <p>1 query → 384-d MiniLM vector</p>
            </div>
          </div>
          <span class="trace-arrow" aria-hidden="true"><i class="ph ph-caret-right"></i></span>
          <div class="trace-stage">
            <span class="ts-icon"><i class="ph ph-database" aria-hidden="true"></i></span>
            <div class="ts-copy">
              <span class="ts-label">Retrieve</span>
              <span class="ts-value">${formatMs(trace.retrieval_ms)}</span>
              <p>${trace.candidate_pool} candidates · cosine IP</p>
            </div>
          </div>
          <span class="trace-arrow" aria-hidden="true"><i class="ph ph-caret-right"></i></span>
          <div class="trace-stage">
            <span class="ts-icon"><i class="ph ph-sliders-horizontal" aria-hidden="true"></i></span>
            <div class="ts-copy">
              <span class="ts-label">Re-rank</span>
              <span class="ts-value">${formatMs(trace.rerank_ms)}</span>
              <p>${rerankDetail}</p>
            </div>
          </div>
        </div>

        <div class="trace-foot">
          <div class="weights">
            <span class="weights-label">Effective weights</span>
            <div class="weight-track">${segments}</div>
            <div class="weight-legend">${chips}</div>
          </div>
          <p class="trace-note">${strictActive ? "Strict mode applies category and location as hard constraints before scoring." : "Category and location are soft boosts; strict mode applies them as hard constraints."} Weights renormalise over the active signals.</p>
        </div>
      </div>
    </div>`;
}

function renderEmpty(filters) {
  const hasFilters = Boolean(filters.category || filters.location);
  const actions = [];

  if (filters.strict) {
    actions.push(
      '<button class="btn-secondary" type="button" data-empty-action="loosen">Turn off strict</button>'
    );
  }
  if (hasFilters) {
    actions.push(
      '<button class="btn-secondary" type="button" data-empty-action="clear">Clear filters</button>'
    );
  }

  return `
    <div class="empty-panel">
      <span class="empty-icon"><i class="ph ph-funnel" aria-hidden="true"></i></span>
      <div class="empty-copy">
        <h3>No vendors passed these constraints.</h3>
        <p>Relax strict mode, clear a filter, or describe the capability more broadly. The catalogue is small and synthetic.</p>
        ${actions.length ? `<div class="empty-actions">${actions.join("")}</div>` : ""}
      </div>
    </div>`;
}

function renderError(content, error, filters) {
  const message =
    error && error.name === "TypeError"
      ? "Could not reach the search service. Make sure the API is running."
      : (error && error.message) || "Something went wrong while searching.";

  content.innerHTML = `
    <div class="error-panel" role="alert">
      <span class="error-icon"><i class="ph ph-warning-circle" aria-hidden="true"></i></span>
      <div class="error-copy">
        <h3>Search couldn't run</h3>
        <p>${esc(message)}</p>
        <p>If you're running the demo locally, start the server with <span class="mono">python3 -m msme_vendors.cli serve</span>, then retry.</p>
        <div class="empty-actions">
          <button class="btn-secondary" type="button" data-retry>
            <i class="ph ph-arrow-counter-clockwise" aria-hidden="true"></i>Retry search
          </button>
        </div>
      </div>
    </div>`;

  const retry = content.querySelector("[data-retry]");
  if (retry) {
    retry.addEventListener("click", () => {
      if (!state.busy) runSearch(filters);
    });
  }
}

function bindTrace(content) {
  const button = content.querySelector(".trace-summary");
  const details = content.querySelector(".trace-details");
  if (!button || !details) return;

  button.addEventListener("click", () => {
    const expanded = button.getAttribute("aria-expanded") === "true";
    button.setAttribute("aria-expanded", expanded ? "false" : "true");
    details.hidden = expanded;
  });
}

function bindEmptyActions(content, filters) {
  content.querySelectorAll("[data-empty-action]").forEach((button) => {
    button.addEventListener("click", () => {
      if (state.busy) return;
      const action = button.dataset.emptyAction;
      let category = filters.category;
      let location = filters.location;
      let strict = filters.strict;

      if (action === "loosen") strict = false;
      if (action === "clear") {
        category = "";
        location = "";
        strict = false;
      }

      dom.categoryFilter.value = category;
      dom.locationFilter.value = location;
      dom.strictToggle.checked = strict;
      submitSearch({
        query: filters.query,
        topK: filters.topK,
        category,
        location,
        strict,
      });
    });
  });
}

/* --------------------------------------------------------------------------
   Recent searches
   -------------------------------------------------------------------------- */

function loadRecent() {
  try {
    const raw = localStorage.getItem(RECENT_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.slice(0, 6) : [];
  } catch (error) {
    return [];
  }
}

function saveRecent() {
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify(state.recent.slice(0, 6)));
  } catch (error) {
    /* Storage may be unavailable; keep the in-memory list. */
  }
}

function addRecent(entry) {
  const same = (item) =>
    item.query === entry.query &&
    item.category === entry.category &&
    item.location === entry.location &&
    item.strict === entry.strict;
  state.recent = [entry, ...state.recent.filter((item) => !same(item))].slice(0, 6);
  saveRecent();
  renderRecent();
}

function renderRecent() {
  if (!state.recent.length) {
    dom.recentList.innerHTML = '<p class="recent-empty">Your searches will appear here.</p>';
    dom.clearRecent.hidden = true;
    return;
  }

  dom.clearRecent.hidden = false;
  dom.recentList.innerHTML = state.recent
    .map((item, index) => {
      const meta = recentMeta(item);
      return `
        <div class="recent-row">
          <button class="recent-main" type="button" data-recent-index="${index}" title="${esc(item.query)}">
            <i class="ph ph-magnifying-glass" aria-hidden="true"></i>
            <span class="recent-copy">
              <span class="recent-query">${esc(item.query)}</span>
              <span class="recent-meta">${esc(meta)}</span>
            </span>
          </button>
          <button class="recent-remove" type="button" data-remove-index="${index}" aria-label="Remove “${esc(item.query)}” from recent searches">
            <i class="ph ph-x" aria-hidden="true"></i>
          </button>
        </div>`;
    })
    .join("");
}

function recentMeta(item) {
  const count = Number(item.count) || 0;
  const bits = [`${count} ${count === 1 ? "match" : "matches"}`];
  if (item.strict) bits.push("strict");
  if (item.location) bits.push(item.location);
  if (item.category) bits.push(item.category);
  return bits.join(" · ");
}

function onRecentClick(event) {
  const remove = event.target.closest("[data-remove-index]");
  if (remove) {
    const index = Number(remove.dataset.removeIndex);
    state.recent.splice(index, 1);
    saveRecent();
    renderRecent();
    announce("Recent search removed.");
    return;
  }

  const main = event.target.closest("[data-recent-index]");
  if (!main || state.busy) return;
  const item = state.recent[Number(main.dataset.recentIndex)];
  if (!item) return;

  closeSidebar();
  submitSearch({
    query: item.query,
    topK: item.topK,
    category: item.category,
    location: item.location,
    strict: item.strict,
  });
}

function clearRecent() {
  state.recent = [];
  saveRecent();
  renderRecent();
  announce("Recent searches cleared.");
}

/* --------------------------------------------------------------------------
   Utilities
   -------------------------------------------------------------------------- */

function normalizedWeights(weights) {
  const entries = Object.entries(weights || {}).filter(([, value]) => Number(value) > 0);
  const total = entries.reduce((sum, [, value]) => sum + Number(value), 0) || 1;
  const result = {};
  for (const [key, value] of entries) {
    result[key] = Number(value) / total;
  }
  return result;
}

function formatMs(value) {
  const ms = Number(value);
  if (!Number.isFinite(ms)) return "—";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  if (ms < 1) return `${ms.toFixed(2)} ms`;
  return `${ms.toFixed(1)} ms`;
}

function splitList(value) {
  return String(value || "")
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

const ESCAPES = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

function esc(value) {
  return String(value == null ? "" : value).replace(/[&<>"']/g, (character) => ESCAPES[character]);
}

function delay(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}
