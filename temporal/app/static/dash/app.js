"use strict";
// The frame: which view is showing, who is signed in, and helpers every view uses.

const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const store = {
  get(k, d = null) { try { const v = localStorage.getItem(k); return v === null ? d : v; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) {} },
};
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k === "html") n.innerHTML = v;
    else if (k.startsWith("on")) n[k] = v; else n.setAttribute(k, v);
  }
  n.append(...kids);
  return n;
};

async function call(path, body) {
  const res = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (res.ok) return (res.headers.get("content-type") || "").includes("json") ? res.json() : res.text();
  let detail = `${res.status}`;
  try { detail = (await res.json()).detail || detail; } catch (e) {}
  const err = new Error(detail);
  err.status = res.status;
  throw err;
}

function paintIcons(root = document) {
  for (const n of root.querySelectorAll("[data-icon]")) {
    if (n.dataset.painted) continue;
    n.insertAdjacentHTML("afterbegin", icon(n.dataset.icon));
    n.dataset.painted = "1";
  }
}

const App = {
  me: { admin: false, email: null, collect: false, consent_version: 0, taskboard: false, panel: false },
  view: null,
  hooks: {},        // view name -> function called each time it is shown
  session: null,    // the last payload of the open play session, for Model and Settings
  onSession: [],    // called with each new payload
};
const RESEARCH = new Set(["data", "results"]);   // researchers only
const PANEL = new Set(["model", "settings"]);     // researchers, or everyone with TEMPORAL_PANEL
const TITLES = { overview: "Overview", play: "Task", about: "Data & consent", generate: "Simulations",
                 data: "Data", results: "Results", model: "Fit", settings: "Task configuration", locked: "Restricted" };

function route() {
  const [name, anchor] = location.hash.replace(/^#\/?/, "").split("/");
  let view = TITLES[name] ? name : "overview";
  if (view === "results" && !App.me.taskboard) view = "overview"; // results live on a local install
  const want = view;
  if ((RESEARCH.has(view) && !App.me.admin) || (PANEL.has(view) && !App.me.panel)) view = "locked";
  App.view = view;
  for (const s of $$("[data-page]")) s.hidden = s.dataset.page !== view;
  for (const a of $$(".nav-item[data-view]")) {
    if (a.dataset.view === want) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  $("#crumb").textContent = "/ " + TITLES[want];
  document.title = `${TITLES[want]} · Modeling motivation`;
  document.body.classList.remove("nav-open");
  if (anchor) document.getElementById(anchor)?.scrollIntoView();
  else window.scrollTo(0, 0);
  App.hooks[view]?.();
}

// The views that show the play session (Model, Settings) say so when there is none.
function showSessionNeeds() {
  for (const box of $$("[data-needs-session]")) {
    const has = !!(App.session && App.session.panel);
    box.hidden = !has;
    let blank = box.previousElementSibling?.classList?.contains("needs-blank") ? box.previousElementSibling : null;
    if (!has && !blank) {
      blank = el("div", { class: "needs-blank" });
      blank.append($("#no-session").content.cloneNode(true));
      paintIcons(blank);
      box.before(blank);
    }
    if (blank) blank.hidden = has;
  }
  for (const b of ["#fit-button", "#export"]) $(b).disabled = !(App.session && App.session.panel);
}
App.onSession.push(showSessionNeeds);

async function loadMe() {
  try { App.me = { ...App.me, ...(await call("/api/me")) }; } catch (e) {}
  const me = App.me;
  $("#nav-research").hidden = !(me.admin || me.panel);
  $("#nav-data").hidden = !me.admin;
  $("#nav-results").hidden = !me.taskboard;
  $("#signin").hidden = me.admin || !me.access;
  $("#signout").hidden = !me.admin || !me.access;
  $("#who").textContent = me.admin ? me.email : "";
  $("#consent-version").textContent = `Consent text, version ${me.consent_version}.`;
  if (me.admin) {
    $("#ov-data").textContent = "Retained";
    $("#ov-data-note").textContent = `Researcher session (${me.email}): records are kept under this identity.`;
  }
}

$("#menu").onclick = () => document.body.classList.toggle("nav-open");
// Collapse the sidebar to an icon rail (wide screens); remembered per browser.
function setCollapsed(on) {
  document.body.classList.toggle("nav-collapsed", on);
  const t = $("#collapse");
  t.title = t.ariaLabel = on ? "Expand sidebar" : "Collapse sidebar";
  t.querySelector("svg")?.remove();
  t.insertAdjacentHTML("afterbegin", icon(on ? "sidebar-expand" : "sidebar-collapse"));
  t.querySelector(".nav-label").textContent = on ? "Expand" : "Collapse";
  store.set("temporal-nav-collapsed", on ? "1" : "0");
}
$("#collapse").onclick = () => setCollapsed(!document.body.classList.contains("nav-collapsed"));
$("#scrim").onclick = () => document.body.classList.remove("nav-open");
window.addEventListener("hashchange", route);

(async () => {
  paintIcons();
  setCollapsed(store.get("temporal-nav-collapsed") === "1");
  await loadMe();
  showSessionNeeds();
  route();
  window.dispatchEvent(new Event("app-ready"));
})();
