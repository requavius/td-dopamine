"use strict";
// Play: the task. The browser only draws screens and times them; every rule is the
// server's. A reaction time runs from the moment a screen is painted to the key press.

const FLASH_MS = 600; // as long as the desktop app shows "correct" / "wrong"
const task = $("#task");

let token = null;     // this page's session; a new one each time a session starts
let seq = null;       // the screen the server is showing
let screen = null;
let shownAt = 0;      // when the current screen was painted, for reaction times
let busy = false;
let keyHandler = null;
let countdownTimer = null; // the countdown on the decision on screen, if it has one
let saved = false;

const secs = () => (performance.now() - shownAt) / 1000;

// Wait until the screen is actually on the display before starting its clock.
function painted(fn) { requestAnimationFrame(() => requestAnimationFrame(() => { shownAt = performance.now(); fn && fn(); })); }

function setScreen(...nodes) {
  if (keyHandler) document.removeEventListener("keydown", keyHandler);
  keyHandler = null;
  clearTimeout(countdownTimer);
  countdownTimer = null;
  task.replaceChildren(...nodes);
  paintIcons(task);
}
// Keys count only while the task is on screen, not from another view.
function listen(fn) {
  keyHandler = e => { if (App.view === "play" && !e.target.closest?.("input, select, textarea")) fn(e); };
  document.addEventListener("keydown", keyHandler);
}

function setStatus(who, isSaved) {
  saved = isSaved;
  $("#play-who").textContent = who || "";
  const lab = $("#play-saving");
  lab.hidden = who === null;
  lab.textContent = isSaved ? "recording" : "not recorded";
  lab.className = "Label " + (isSaved ? "success" : "attention");
  $("#nav-live").hidden = !token;
  $("#quit").hidden = !token;
}

// ---------------------------------------------------------------- start

function drawStart() {
  token = null; seq = null; screen = "start";
  setStatus(null, false);
  App.session = null;
  App.onSession.forEach(f => f(null));
  showDdmCard();

  const error = el("p", { class: "error" });
  const kids = [el("h2", {}, "Mental-arithmetic sets"),
    el("ul", {},
      el("li", {}, "Questions come in short sets."),
      el("li", {}, "After an error you choose whether to retry it; after each set, whether to start the next."),
      el("li", {}, "You may stop at any point.")),
  ];
  const choices = el("div", { class: "choices" });
  if (App.me.admin) {
    choices.append(el("button", { class: "btn btn-primary btn-lg", onclick: () => begin({ researcher: true }, error) },
      el("span", { "data-icon": "play" }), `Start as ${App.me.email} (recorded)`));
    choices.append(el("button", { class: "btn btn-lg", onclick: () => begin({}, error) }, "Start as guest (not recorded)"));
  } else if (App.me.collect) {
    const email = el("input", { class: "form-control", type: "email", placeholder: "you@example.com",
                                autocomplete: "email", "aria-label": "email address", style: "width:100%" });
    email.value = store.get("temporal-email", "");
    const agree = el("input", { type: "checkbox" });
    const go = () => email.value.trim() ? begin({ email: email.value, consent: agree.checked }, error)
                                        : (error.textContent = "Please enter your email address.");
    email.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
    choices.append(el("div", { class: "choice" }, el("h3", {}, "Enrol by email"),
      el("p", {}, "Sessions are recorded under your address and continue across visits."),
      email,
      el("label", { class: "check" }, agree, el("span", { html: 'I have read <a href="#/about">Data &amp; consent</a> and agree to participate.' })),
      el("button", { class: "btn btn-primary", onclick: go }, "Start")));
    choices.append(el("button", { class: "btn", onclick: () => begin({}, error) }, "Start as guest (not recorded)"));
  } else {
    choices.append(el("button", { class: "btn btn-primary btn-lg", onclick: () => begin({}, error) },
      el("span", { "data-icon": "play" }), "Start"));
    kids.push(el("p", { class: "muted", html: 'Guest session: nothing is retained, and the session is deleted when the page closes. <a href="#/about">Data &amp; consent</a>' }));
  }
  setScreen(el("div", { class: "start" }, ...kids, choices, error));
}

async function begin(body, errorLine) {
  if (busy) return;
  busy = true;
  errorLine.textContent = "";
  try {
    const data = await call("/api/open", body);
    token = data.token;
    if (body.email) store.set("temporal-email", data.email);
    setStatus(data.email ? data.email : "guest", data.saved);
    busy = false;
    await apply(data);
  } catch (e) {
    errorLine.textContent = e.message;
  } finally { busy = false; }
}

// ---------------------------------------------------------------- the task

async function apply(data) {
  if (!data) return;
  updatePanel(data);
  const view = data.view;
  if (view.seq === seq && !data.flashes.length) return; // same screen: keep its clock
  seq = view.seq;
  screen = null; // nothing to answer while a flash is up
  for (const f of data.flashes) {
    setScreen(el("div", { class: "bigflash " + f.kind }, f.text));
    await new Promise(r => setTimeout(r, FLASH_MS));
  }
  if (view.screen === "question") drawQuestion(view);
  else if (view.screen === "decision") drawDecision(view);
  else if (view.screen === "summary") drawSummary(view);
  else if (view.screen === "closed") ended(view.abandoned ? "Session closed." : "Session ended. Record saved.");
}

function drawQuestion(view) {
  const input = el("input", { class: "answer", inputmode: "numeric", autocomplete: "off", "aria-label": "your answer" });
  setScreen(
    el("div", { class: "header" }, view.header || ""),
    el("div", { class: "problem" }, view.text),
    input,
    el("p", { class: "hint" }, "Enter to submit, Esc to skip."),
    el("button", { class: "btn", onclick: skip }, el("kbd", {}, "esc"), "Skip"),
  );
  input.addEventListener("keydown", e => {
    if (e.key === "Enter") { e.preventDefault(); answer(input.value); }
    else if (e.key === "Escape") { e.preventDefault(); skip(); }
  });
  input.focus();
  painted(() => { screen = "question"; if (!ddmFrame) ddmFrame = requestAnimationFrame(drawModel); });
}

function drawDecision(view) {
  const yes = el("button", { class: "btn btn-primary btn-lg", onclick: () => decide(1) }, el("kbd", {}, "1"), view.yes);
  const no = el("button", { class: "btn btn-lg", onclick: () => decide(0) }, el("kbd", {}, "2"), view.no);
  const clock = view.deadline ? el("div", { class: "countdown" }, view.deadline.toFixed(1) + " s") : null;
  setScreen(el("div", { class: "prompt" }, view.prompt), el("div", { class: "row", style: "justify-content:center" }, yes, no),
            ...(clock ? [clock] : []));
  listen(e => { if (e.key === "1") decide(1); else if (e.key === "2") decide(0); });
  // Timed from the paint, as the RT is. When it runs out the prompt closes undecided.
  const count = () => {
    const left = view.deadline - secs();
    if (left <= 0) { decide(null); return; }
    clock.textContent = left.toFixed(1) + " s";
    countdownTimer = setTimeout(count, 100);
  };
  painted(() => {
    screen = "decision";
    if (clock) count();
    if (!ddmFrame) ddmFrame = requestAnimationFrame(drawModel);
  });
}

// The end of a set played with feedback hidden: how each question went, then the total.
function drawSummary(view) {
  const rows = view.rows.map(r => el("div", { class: r.outcome }, r.text));
  setScreen(el("div", { class: "header" }, "end of set"),
            el("div", { class: "summary" }, ...rows),
            el("div", { class: "total" }, view.total),
            el("button", { class: "btn btn-primary btn-lg", onclick: proceed }, el("kbd", {}, "enter"), "Continue"));
  listen(e => { if (e.key === "Enter") proceed(); });
  painted(() => { screen = "summary"; });
}

function ended(message) {
  screen = "closed";
  token = null;
  $("#nav-live").hidden = true;
  $("#quit").hidden = true;
  if (message === "Session ended. Record saved." && !saved) message = "Session ended. Nothing was retained.";
  setScreen(el("p", { class: "note" }, message),
            el("button", { class: "btn btn-primary", style: "margin-top:16px", onclick: drawStart }, "New session"));
}

async function send(path, extra) {
  if (busy || !token) return;
  busy = true;
  const rt = secs();
  frozenAt = rt;
  screen = null;
  try { await apply(await call(path, { token, seq, rt, ...extra })); }
  catch (e) {
    ended(e.status === 409 ? "Session superseded (open in another tab or device)."
                           : "Error: " + e.message);
  }
  finally { busy = false; }
}
function answer(raw) { if (screen === "question") send("/api/answer", { raw }); }
// Quit: timed like any response, from the paint of the screen on display. The server
// records it as "I'm done" on a start prompt and as leaving anywhere else.
function quit() { if (screen && screen !== "closed" && screen !== "start") send("/api/quit"); }
$("#quit").onclick = e => { e.currentTarget.blur(); quit(); };
function skip() { if (screen === "question") send("/api/skip"); }
function decide(go) { if (screen === "decision") send("/api/decide", { go }); }
function proceed() { if (screen === "summary") send("/api/continue"); }

// Leaving the page is closing the window: logged with what was on screen and for how long.
window.addEventListener("pagehide", () => {
  if (!token || seq === null || screen === "closed") return;
  const body = JSON.stringify({ token, seq, rt: secs() });
  navigator.sendBeacon("/api/close", new Blob([body], { type: "application/json" }));
  screen = "closed";
});
window.addEventListener("pageshow", e => { if (e.persisted) location.reload(); });

// ---------------------------------------------------------------- Model and Settings

function updatePanel(data) {
  App.session = data;
  App.onSession.forEach(f => f(data));
  showDdmCard();
  if (!data.panel) return;
  for (const input of $$("[data-set]")) {
    if (input === document.activeElement) continue; // don't pull a control out from under a drag
    const v = data.settings[input.dataset.set];
    if (input.type === "checkbox") input.checked = v;
    else if (input.type === "radio") input.checked = input.value === String(v) || Number(input.value) === v;
    else input.value = v;
  }
  for (const span of $$("[data-val]")) span.textContent = Number(data.settings[span.dataset.val]).toFixed(2);
  renderLevers(data);
  $("#stats").textContent = data.stats;
  $("#now").textContent = data.now;
  $("#controller").textContent = data.controller;
  $("#fit").textContent = data.fit || "no fit yet";
  renderEstimate(data.estimate);
  $("#fit-button").disabled = data.fitting;
  showModel(data.model);
}

function bindSetting(input) {
  input.addEventListener("change", async () => {
    const name = input.dataset.set;
    const value = input.type === "checkbox" ? input.checked : name === "forced" ? input.value : Number(input.value);
    input.blur();
    try { updatePanel(await call("/api/settings", { token, settings: { [name]: value } })); } catch (e) {}
  });
}
$$("[data-set]").forEach(bindSetting);

// The controller's six-parameter estimate (planning.AppController): MAP and posterior SD.
const PARAM_ROLE = { f: "reward sensitivity", k: "effort cost", "γ": "discount factor", bound: "decision bound",
                     T0: "non-decision time (s)", "λ": "bound kept under a redo deadline" };
function renderEstimate(e) {
  if (!e) return;
  $("#est-kind").textContent = e.fitted ? `MAP from ${e.rows} decisions` : `prior (fit starts at 40 decisions; ${e.rows} so far)`;
  $("#est-kind").className = "Label " + (e.fitted ? "success" : "attention");
  $("#est-table").innerHTML = `<tr><th>Parameter</th><th>Role</th><th class="num">Estimate</th><th class="num">Posterior SD</th></tr>`
    + e.params.map(p => `<tr><td><code>${esc(p.name)}</code></td><td class="muted">${esc(PARAM_ROLE[p.name] || "")}</td>
      <td class="num">${p.mean.toFixed(3)}</td><td class="num">${p.sd == null ? "" : p.sd.toFixed(3)}</td></tr>`).join("");
  $("#est-note").textContent = e.note;
}

// What each lever is set to now, in words.
const LEVER_NOW = {
  lever_target: s => `p = ${s.target.toFixed(2)}`,
  lever_stages: s => `${s.stages} questions`,
  lever_score: s => s.show_score ? "shown" : "hidden",
  lever_feedback: s => s.feedback ? "on" : "off",
  lever_review: s => `${s.review.toFixed(2)}${s.return_skipped ? " incl. skips" : ""}`,
  lever_redos: s => s.show_choice ? (s.end_redos && !s.feedback ? "after score" : "mid-set")
                                   : s.forced === "repeat" ? "forced repeat" : "off",
  lever_countdown: s => !s.show_choice ? "n/a" : s.countdown ? `${s.countdown} s` : "none",
};

// The controller's switches: one per setting it may change, with what it is now.
function renderLevers(data) {
  const box = $("#levers"), s = data.settings, on = !!s.controller;
  if (!box.dataset.built && data.levers) {
    box.replaceChildren(...data.levers.map(l => {
      const input = el("input", { type: "checkbox", "data-set": l.name });
      bindSetting(input);
      return el("label", { class: "Box-row flex", style: "cursor:pointer;margin:0" }, input,
        el("span", { style: "flex:1" }, el("b", {}, l.label), el("br"), el("span", { class: "muted", style: "font-size:12px" }, l.about)),
        el("span", { class: "Label", "data-now": l.name }));
    }));
    box.dataset.built = "1";
  }
  for (const input of box.querySelectorAll("input[data-set]")) {
    if (input !== document.activeElement) input.checked = !!s[input.dataset.set];
    input.disabled = !on;
  }
  for (const lab of box.querySelectorAll("[data-now]")) {
    lab.textContent = LEVER_NOW[lab.dataset.now]?.(s) || "";
    lab.className = "Label " + (on && s[lab.dataset.now] ? "accent" : "");
  }
  for (const mark of $$("[data-lever]")) mark.hidden = !(on && s[mark.dataset.lever]);
  const free = (data.levers || []).filter(l => s[l.name]).length;
  $("#ctl-status").innerHTML = on
    ? `<b>On</b>, ${free} of ${(data.levers || []).length} factors free. ${esc(data.controller)}`
    : "<b>Off.</b> Configuration fixed by hand.";
}
$("#fit-button").onclick = async () => { try { updatePanel(await call("/api/fit", { token })); } catch (e) {} };
// Fetched rather than navigated to, so the page never looks like it is being left.
$("#export").onclick = async () => {
  if (!token) return;
  const res = await fetch("/api/export?token=" + encodeURIComponent(token));
  if (!res.ok) return;
  const url = URL.createObjectURL(await res.blob());
  el("a", { href: url, download: "decisions.csv" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

// Fits and controller plans finish in the background; pick up their results.
setInterval(async () => {
  if (!token || document.hidden || !App.session?.panel) return;
  if (!["model", "settings"].includes(App.view) && $("#ddm-card").hidden) return;
  try { updatePanel(await call("/api/state?token=" + encodeURIComponent(token))); } catch (e) {}
}, 3000);

// ---------------------------------------------------------------- the live accumulator

const ddm = $("#ddm");
const ddmCard = $("#ddm-card");
const showDdm = $("#show-ddm");
const ddmText = $("#ddm-text");
let model = null;  // the server's view of the decision on screen (or the last one)
let paths = [];    // sample paths drawn in this browser; the server's generator is never touched
let ddmFrame = null;
let frozenAt = 0;  // where a question's clock stopped when it was answered or skipped
const PATHS = 24, PATH_DT = 0.01;

function gauss() { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }

// Each path to its bound or the deadline: [[t, x], ...] and the side it ended on.
function samplePaths(m) {
  const out = [], sd = m.sigma * Math.sqrt(PATH_DT);
  for (let i = 0; i < PATHS; i++) {
    let x = 0, t = m.t0, side = 0;
    const pts = [[t, 0]];
    while (t < m.t_dur && !side) {
      t += PATH_DT;
      x += m.drift * PATH_DT + sd * gauss();
      if (Math.abs(x) >= m.bound) { side = Math.sign(x); x = side * m.bound; }
      pts.push([t, x]);
    }
    out.push({ pts, side, end: t });
  }
  return out;
}

// Paths toward the one "give up" bound, in seconds; model time is seconds / patience.
function giveUpPaths(m) {
  const out = [], dtm = PATH_DT / m.patience, sd = m.sigma * Math.sqrt(dtm);
  for (let i = 0; i < PATHS; i++) {
    let x = 0, t = 0, side = 0;
    const pts = [[0, 0]];
    while (t < m.t_dur && !side) {
      t += PATH_DT;
      x += m.drift * dtm + sd * gauss();
      if (x >= m.bound) { side = 1; x = m.bound; }
      pts.push([t, Math.max(x, -m.bound)]);
    }
    out.push({ pts, side, end: t });
  }
  return out;
}

function showModel(m) {
  if (!m) return;
  const fresh = !model || m.seq !== model.seq || m.node !== model.node;
  if (fresh) paths = m.node === "question" ? giveUpPaths(m) : samplePaths(m);
  model = m;
  const pct = x => (100 * x).toFixed(0) + "%";
  if (m.node === "question") {
    ddmText.textContent = [
      `quit process:  V ${m.value.toFixed(2)}  C ${m.cost.toFixed(2)}  p(correct) ${m.p_right.toFixed(2)}`,
      `f ${m.f.toFixed(2)}  k ${m.k.toFixed(2)}  patience ${m.patience.toFixed(1)}s  ->  drift ${m.drift.toFixed(3)}`,
      `P(quit, absent an answer) ${pct(m.p_ever)}`,
      m.note,
    ].join("\n");
    if (!ddmFrame) ddmFrame = requestAnimationFrame(drawModel);
    return;
  }
  const label = m.node === "start" ? "start decision" : "redo decision";
  ddmText.textContent = [
    `${label}:  V ${m.value.toFixed(2)}  C ${m.cost.toFixed(2)}`,
    `f ${m.f.toFixed(2)}  k ${m.k.toFixed(2)}  T0 ${m.t0.toFixed(2)}s  ->  drift ${m.drift.toFixed(2)}`,
    `predicted: ${m.yes} ${pct(m.p_go)}  ${m.no} ${pct(m.p_no)}  undecided by ${m.t_dur}s ${pct(m.p_undecided)}`,
    !m.decided ? "deciding..." : m.go === null ? "deadline reached: no redo"
      : `observed: ${m.go ? m.yes : m.no}, RT ${m.rt.toFixed(2)}s`
        + (m.rt > m.t_dur ? " (past the deadline: undecided in the fit)" : ""),
    m.note,
  ].join("\n");
  if (!ddmFrame) ddmFrame = requestAnimationFrame(drawModel);
}

// Seconds since the decision screen appeared, or the RT once it is made.
function ddmClock() {
  if (!model) return 0;
  if (model.node === "question") return screen === "question" && seq === model.seq ? secs() : frozenAt;
  if (model.go !== null) return model.rt;
  if (model.decided) return model.t_dur; // the countdown ran out
  if (screen === "decision" && seq === model.seq) return secs();
  return 0;
}

function drawModel() {
  ddmFrame = null;
  if (!model || ddmCard.hidden || App.view !== "play") return;
  if (model.node === "question") return drawGiveUp();
  const m = model, css = getComputedStyle(document.documentElement);
  const col = n => css.getPropertyValue(n).trim();
  const dpr = window.devicePixelRatio || 1;
  const W = ddm.clientWidth, H = ddm.clientHeight;
  if (ddm.width !== Math.round(W * dpr) || ddm.height !== Math.round(H * dpr)) {
    ddm.width = Math.round(W * dpr); ddm.height = Math.round(H * dpr);
  }
  const g = ddm.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);

  const L = 46, R = 12, strip = 54, top = 6 + strip, bot = H - 22 - strip;
  const X = t => L + (W - L - R) * Math.min(t, m.t_dur) / m.t_dur;
  const Y = x => top + (bot - top) * (m.bound - x) / (2 * m.bound);
  const now = Math.min(ddmClock(), m.t_dur);
  g.font = "12px " + col("--font");
  g.lineCap = "round";

  // Non-decision time.
  g.fillStyle = col("--line");
  g.globalAlpha = 0.5;
  g.fillRect(X(0), top, X(m.t0) - X(0), bot - top);
  g.globalAlpha = 1;

  // Predicted RT densities, outward from each bound, on one scale.
  const peak = Math.max(1e-9, ...m.top, ...m.bottom);
  const density = (pdf, y0, dir, colour) => {
    g.beginPath();
    g.moveTo(X(0), y0);
    pdf.forEach((p, i) => g.lineTo(X((i + 0.5) * m.bin), y0 - dir * (strip - 8) * p / peak));
    g.lineTo(X(m.t_dur), y0);
    g.closePath();
    g.fillStyle = colour; g.globalAlpha = 0.25; g.fill();
    g.globalAlpha = 1; g.strokeStyle = colour; g.lineWidth = 1.5; g.stroke();
  };
  density(m.top, Y(m.bound), 1, col("--good"));
  density(m.bottom, Y(-m.bound), -1, col("--bad"));

  // Sample paths, as far as the clock has got.
  g.lineWidth = 1;
  let go = 0, no = 0;
  for (const p of paths) {
    g.beginPath();
    let last = null;
    for (const [t, x] of p.pts) {
      if (t > now) break;
      last = [t, x];
      g.lineTo(X(t), Y(x));
    }
    g.strokeStyle = col("--muted"); g.globalAlpha = 0.35; g.stroke(); g.globalAlpha = 1;
    if (last && p.side && p.end <= now) {
      p.side > 0 ? go++ : no++;
      g.fillStyle = p.side > 0 ? col("--good") : col("--bad");
      g.beginPath(); g.arc(X(p.end), Y(p.side * m.bound), 2.5, 0, 2 * Math.PI); g.fill();
    }
  }

  // Mean drift from the start point.
  const tHit = m.drift === 0 ? Infinity : m.t0 + m.bound / Math.abs(m.drift);
  const tEnd = Math.min(tHit, m.t_dur);
  g.setLineDash([6, 5]); g.strokeStyle = col("--ink"); g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(X(m.t0), Y(0)); g.lineTo(X(tEnd), Y(m.drift * (tEnd - m.t0))); g.stroke();
  g.setLineDash([]);

  // Bounds, start line and axis.
  g.strokeStyle = col("--ink"); g.lineWidth = 2;
  for (const b of [m.bound, -m.bound]) { g.beginPath(); g.moveTo(X(0), Y(b)); g.lineTo(X(m.t_dur), Y(b)); g.stroke(); }
  g.lineWidth = 1; g.setLineDash([2, 4]);
  g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(m.t_dur), Y(0)); g.stroke(); g.setLineDash([]);
  g.fillStyle = col("--muted"); g.textAlign = "center";
  for (let t = 0; t <= m.t_dur; t++) g.fillText(t + "s", X(t), H - 6);
  g.textAlign = "right";
  g.fillText("+" + m.bound, L - 6, Y(m.bound) + 4);
  g.fillText("0", L - 6, Y(0) + 4);
  g.fillText("−" + m.bound, L - 6, Y(-m.bound) + 4);
  g.textAlign = "left";
  g.fillStyle = col("--good"); g.fillText(m.yes + "  " + (100 * m.p_go).toFixed(0) + "%", X(0) + 4, Y(m.bound) - strip + 12);
  g.fillStyle = col("--bad"); g.fillText(m.no + "  " + (100 * m.p_no).toFixed(0) + "%", X(0) + 4, Y(-m.bound) + strip - 4);
  g.fillStyle = col("--muted"); g.textAlign = "right";
  g.fillText(`paths absorbed: ${go} upper / ${no} lower of ${paths.length}`, X(m.t_dur), Y(0) - 6);

  // The person's clock, and their choice once made.
  g.strokeStyle = col("--accent"); g.lineWidth = 2;
  g.beginPath(); g.moveTo(X(now), top - strip + 4); g.lineTo(X(now), bot + strip - 4); g.stroke();
  if (m.go !== null) {
    const y = m.rt > m.t_dur ? Y(0) : Y(m.go ? m.bound : -m.bound);
    g.fillStyle = col("--accent");
    g.beginPath(); g.arc(X(m.rt), y, 6, 0, 2 * Math.PI); g.fill();
    g.textAlign = m.rt > m.t_dur / 2 ? "right" : "left";
    g.fillText("observed", X(m.rt) + (m.rt > m.t_dur / 2 ? -10 : 10), y - 8);
  }

  if (!m.decided && screen === "decision" && now < m.t_dur) ddmFrame = requestAnimationFrame(drawModel);
}

// The question on screen: paths toward giving up, the predicted give-up times, the clock.
function drawGiveUp() {
  const m = model, css = getComputedStyle(document.documentElement);
  const col = n => css.getPropertyValue(n).trim();
  const dpr = window.devicePixelRatio || 1;
  const W = ddm.clientWidth, H = ddm.clientHeight;
  if (ddm.width !== Math.round(W * dpr) || ddm.height !== Math.round(H * dpr)) {
    ddm.width = Math.round(W * dpr); ddm.height = Math.round(H * dpr);
  }
  const g = ddm.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const L = 46, R = 12, strip = 60, top = 6 + strip, bot = H - 22;
  const X = t => L + (W - L - R) * Math.min(t, m.t_dur) / m.t_dur;
  const Y = x => top + (bot - top) * (m.bound - x) / (2 * m.bound);
  const now = Math.min(ddmClock(), m.t_dur);
  g.font = "12px " + col("--font");
  g.lineCap = "round";

  // When they would give up, as predicted: the density above the bound.
  const peak = Math.max(1e-9, ...m.density);
  g.beginPath(); g.moveTo(X(0), Y(m.bound));
  m.density.forEach((p, i) => g.lineTo(X((i + 1) * m.bin), Y(m.bound) - (strip - 10) * p / peak));
  g.lineTo(X(m.t_dur), Y(m.bound)); g.closePath();
  g.fillStyle = col("--bad"); g.globalAlpha = 0.25; g.fill();
  g.globalAlpha = 1; g.strokeStyle = col("--bad"); g.lineWidth = 1.5; g.stroke();

  // Paths, as far as the clock has got.
  let quit = 0;
  g.lineWidth = 1;
  for (const p of paths) {
    g.beginPath();
    for (const [t, x] of p.pts) { if (t > now) break; g.lineTo(X(t), Y(x)); }
    g.strokeStyle = col("--muted"); g.globalAlpha = 0.35; g.stroke(); g.globalAlpha = 1;
    if (p.side && p.end <= now) {
      quit++;
      g.fillStyle = col("--bad");
      g.beginPath(); g.arc(X(p.end), Y(m.bound), 2.5, 0, 2 * Math.PI); g.fill();
    }
  }

  // Mean drift, the bound and the axis.
  const tHit = m.drift > 0 ? m.bound * m.patience / m.drift : m.t_dur;
  const tEnd = Math.min(tHit, m.t_dur);
  g.setLineDash([6, 5]); g.strokeStyle = col("--ink"); g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(tEnd), Y(Math.max(-m.bound, m.drift * tEnd / m.patience))); g.stroke();
  g.setLineDash([]);
  g.strokeStyle = col("--ink"); g.lineWidth = 2;
  g.beginPath(); g.moveTo(X(0), Y(m.bound)); g.lineTo(X(m.t_dur), Y(m.bound)); g.stroke();
  g.lineWidth = 1; g.setLineDash([2, 4]);
  g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(m.t_dur), Y(0)); g.stroke(); g.setLineDash([]);
  g.fillStyle = col("--muted"); g.textAlign = "center";
  const step = m.t_dur > 30 ? 10 : m.t_dur > 12 ? 5 : 2;
  for (let t = 0; t <= m.t_dur; t += step) g.fillText(t + "s", X(t), H - 6);
  g.textAlign = "right";
  g.fillText("+" + m.bound, L - 6, Y(m.bound) + 4);
  g.fillText("0", L - 6, Y(0) + 4);
  g.textAlign = "left"; g.fillStyle = col("--bad");
  g.fillText("quit", X(0) + 4, Y(m.bound) - strip + 12);

  // The person's clock, and the chance of having given up by now.
  const i = Math.min(m.survival.length - 1, Math.max(0, Math.round(now / m.bin) - 1));
  const by = now > 0 ? 1 - m.survival[i] : 0;
  g.strokeStyle = col("--accent"); g.lineWidth = 2;
  g.beginPath(); g.moveTo(X(now), top - strip + 4); g.lineTo(X(now), bot); g.stroke();
  g.fillStyle = col("--muted"); g.textAlign = "right";
  g.fillText(`P(quit by t) ${(100 * by).toFixed(0)}% · paths absorbed ${quit} of ${paths.length}`, X(m.t_dur), Y(-m.bound) - 6);

  if (screen === "question" && seq === m.seq && now < m.t_dur) ddmFrame = requestAnimationFrame(drawModel);
}

// Beside the task, for a researcher who ticked the box in Model. Remembered per browser.
function showDdmCard() {
  const on = !!(App.session?.panel) && showDdm.checked;
  ddmCard.hidden = !on;
  $("#play-wrap").classList.toggle("with-ddm", on);
  if (on && !ddmFrame) ddmFrame = requestAnimationFrame(drawModel);
}
showDdm.checked = store.get("temporal-show-ddm") === "1";
showDdm.addEventListener("change", () => {
  store.set("temporal-show-ddm", showDdm.checked ? "1" : "0");
  showDdmCard();
});
window.addEventListener("resize", () => { if (!ddmFrame) ddmFrame = requestAnimationFrame(drawModel); });
App.hooks.play = () => {
  if (!ddmFrame) ddmFrame = requestAnimationFrame(drawModel);
  if (screen === "question") task.querySelector("input.answer")?.focus();
};

window.addEventListener("app-ready", () => drawStart());
