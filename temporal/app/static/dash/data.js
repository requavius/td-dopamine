"use strict";
// Data: the signed-in researcher's own record, read-only (app/record.py).

let DATA = null, dataSession = null;

function stat(k, v, note = "") {
  return `<div class="Box" style="margin:0"><div class="stat"><div class="k">${esc(k)}</div>
    <div class="v">${esc(v ?? "n/a")}</div>${note ? `<div class="note-text">${esc(note)}</div>` : ""}</div></div>`;
}

function renderData() {
  const s = DATA.summary;
  $("#data-empty").hidden = s.events > 0;
  $("#data-body").hidden = !s.events;
  $("#data-range").textContent = s.events ? `${s.first} to ${s.last}` : "";
  if (!s.events) return;
  $("#data-stats").innerHTML = [
    stat("Sessions", s.sessions),
    stat("Sets", s.sets),
    stat("Questions", s.questions, `${s.skips} skipped`),
    stat("Accuracy", s.accuracy == null ? null : `${Math.round(100 * s.accuracy)}%`, "of answered questions"),
    stat("Start decisions", s.start_decisions, `${s.stops} stops`),
    stat("Redo decisions", s.redo_decisions),
    stat("Median start RT", s.start_rt == null ? null : `${s.start_rt} s`),
  ].join("");
  $("#data-sessions").innerHTML = `<tr><th>#</th><th>Started</th><th class="num">Minutes</th><th class="num">Sets</th>
      <th class="num">Questions</th><th class="num">Correct</th><th class="num">Skips</th><th class="num">Redos taken</th>
      <th class="num">Median start RT</th><th class="num">Median answer RT</th><th>Ended</th></tr>`
    + DATA.sessions.slice().reverse().map(r => `<tr data-session="${r.session}" style="cursor:pointer${r.session === dataSession ? ";background:var(--accent-subtle)" : ""}">
      <td>${r.session}</td><td>${esc(r.start)}</td><td class="num">${r.minutes ?? ""}</td><td class="num">${r.sets}</td>
      <td class="num">${r.questions}</td><td class="num">${r.correct}</td><td class="num">${r.skips}</td>
      <td class="num">${r.redos_taken} / ${r.redos_offered}</td>
      <td class="num">${r.start_rt == null ? "" : r.start_rt + " s"}</td><td class="num">${r.answer_rt == null ? "" : r.answer_rt + " s"}</td>
      <td class="muted">${esc(r.ended)}</td></tr>`).join("");
  renderRows();
}

function renderRows() {
  const kind = $("#data-kind").value;
  const rows = DATA.rows.filter(r => (dataSession == null || r.session === dataSession) && (!kind || r.event === kind));
  $("#data-filter").textContent = dataSession == null ? "" : `session ${dataSession}`;
  $("#data-clear").hidden = dataSession == null;
  $("#data-rows").innerHTML = `<tr><th>Time</th><th class="num">Session</th><th class="num">Set</th><th>Event</th><th>Detail</th><th class="num">Seconds</th></tr>`
    + (rows.length ? rows.map(r => `<tr><td class="muted" style="white-space:nowrap">${esc(r.time)}</td><td class="num">${r.session ?? ""}</td>
      <td class="num">${r.set ?? ""}</td><td style="white-space:nowrap">${esc(r.event)}</td><td>${esc(r.detail)}</td>
      <td class="num">${r.rt == null ? "" : r.rt.toFixed(2)}</td></tr>`).join("")
      : `<tr><td colspan="6" class="muted">No events match.</td></tr>`);
}

async function loadData() {
  try { DATA = await call("/api/admin/data"); renderData(); }
  catch (e) {
    $("#data-empty").hidden = false; $("#data-body").hidden = true;
    $("#data-empty").querySelector("p").textContent = "Couldn't read the record: " + e.message;
  }
}

$("#data-sessions").addEventListener("click", e => {
  const tr = e.target.closest("tr[data-session]");
  if (!tr) return;
  const s = +tr.dataset.session;
  dataSession = dataSession === s ? null : s;
  renderData();
});
$("#data-kind").addEventListener("change", renderRows);
$("#data-clear").onclick = () => { dataSession = null; renderData(); };
$("#data-refresh").onclick = loadData;
App.hooks.data = loadData;
