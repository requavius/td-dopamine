"use strict";
// Runs and Results: the taskboard (taskboard/board.py), reached through the app at
// /api/admin/board/..., which lets only signed-in researchers through.

const TB = "/api/admin/board";
const LIVE = ["syncing", "starting", "running", "stopping"];
const post = (url, body = {}) => call(TB + url, body);
let S = null, CAT = [], dragging = null, logId = null;

function dur(s) {
  if (s == null || !isFinite(s)) return "";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60;
  return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(x).padStart(2, "0")}s` : `${x}s`;
}
const ago = t => { const s = Date.now() / 1000 - t; return s < 3600 ? `${Math.round(s / 60)} min ago` : s < 86400 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} d ago`; };
const size = b => b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(0)} KB` : `${(b / 1048576).toFixed(1)} MB`;
const branchOf = repo => (S?.checkouts.find(c => c.path === repo) || {}).branch || repo;
const hostOpts = (any = true) => (any ? `<option value="any">any computer</option>` : "") + S.hosts.map(h => `<option value="${esc(h.name)}">${esc(h.name)}</option>`).join("");
const checkoutOpts = () => S.checkouts.map(c => `<option value="${esc(c.path)}">${esc(c.branch)}${c.path === S.root ? "" : " · " + esc(c.path.split("/").at(-1))}</option>`).join("");

// ---------------------------------------------------------------- the form

const entry = () => CAT.find(e => e.module === $("#script").value);
const flagsOf = e => (e?.options || []).filter(o => o.flags[0].startsWith("-"));
const hasTag = () => flagsOf(entry()).some(o => o.flags.includes("--tag"));

async function loadCatalog() {
  const repo = $("#repo").value;
  store.set("tb-repo", repo);
  CAT = await call(`${TB}/catalog?repo=${encodeURIComponent(repo)}`);
  const keep = store.get("tb-script", "");
  // Grouped by the question each answers, in plain words; scripts without a description last.
  const groups = new Map();
  for (const e of CAT) {
    const g = e.group || "Other";
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(e);
  }
  const order = [...groups.keys()].sort((a, b) => (a === "Other") - (b === "Other"));
  $("#script").innerHTML = order.map(g => `<optgroup label="${esc(g)}">` + groups.get(g).map(e =>
    `<option value="${esc(e.module)}">${esc(e.measures || e.module)}</option>`).join("") + "</optgroup>").join("");
  if (CAT.some(e => e.module === keep)) $("#script").value = keep;
  pickScript(false);
}

function pickScript(fill = true) {
  const e = entry();
  store.set("tb-script", $("#script").value);
  if (!e) return;
  $("#usage").innerHTML = e.usage.map(u => `<span class="chip" data-use="${esc(localCommand(u))}" title="use this command">${esc(localCommand(u))}</span>`).join("");
  $("#opts").innerHTML = e.options.map(o => `<tr><td><span class="chip" data-flag="${esc(o.flags[0])}" title="add to the command">${esc(o.flags.join(", "))}</span></td>
    <td class="muted">${o.sub ? `<i>${esc(o.sub)}</i> ` : ""}${esc(o.help || "")}${o.choices ? ` <span class="mono">{${esc(o.choices.join(", "))}}</span>` : ""}${o.default != null ? ` <span class="mono">default ${esc(o.default.length > 40 ? o.default.slice(0, 40) + "…" : o.default)}</span>` : ""}</td></tr>`).join("");
  $("#optsbox").querySelector("summary").textContent = `Options (${e.options.length})`;
  $("#script-note").innerHTML = `<code>${esc(e.module)}</code>` + (e.saved ? " · analysis of saved results, no simulation" : "")
    + (e.measures && e.summary ? ` · ${esc(e.summary)}` : "");
  if (fill || !$("#command").value) $("#command").value = localCommand(e.usage[0]);
  const flags = flagsOf(e).filter(o => !o.action && o.flags[0] !== "--tag");
  $("#splitFlag").innerHTML = flags.map(o => `<option>${esc(o.flags[0])}</option>`).join("") || `<option value="">(no options to split)</option>`;
  const best = flags.find(o => /[,-]/.test(o.default || "") || e.usage.some(u => new RegExp(`${o.flags[0]}[ =]\\S*[,-]`).test(u)));
  if (best) $("#splitFlag").value = best.flags[0];
  const replot = e.options.some(o => o.flags.includes("--replot"));
  $("#after").value = replot ? `uv run python -m ${e.module} --replot` : "";
  $("#afterOn").checked = replot;
  pickSplitFlag();
}

// A usage line as it should run here: the server's own --tag is dropped (the default tags
// the files "local").
function localCommand(u) { return u.replace(/\s--tag\s+server\b/, ""); }

function flagValue(cmd, flag) {
  const m = cmd.match(new RegExp(`(?:^|\\s)${flag}(?:=|\\s+)(\\S+)`));
  return m ? m[1] : null;
}
function setFlag(cmd, flag, value) {
  const re = new RegExp(`(^|\\s)${flag}(=|\\s+)\\S+`);
  return re.test(cmd) ? cmd.replace(re, `$1${flag}$2${value}`) : `${cmd} ${flag} ${value}`;
}

function pickSplitFlag() {
  const e = entry(), flag = $("#splitFlag").value, o = flagsOf(e).find(o => o.flags[0] === flag);
  let v = flagValue($("#command").value, flag) ?? o?.default ?? "";
  const items = v.split(",");
  const consecutive = items.length > 2 && items.every((x, i) => /^\d+$/.test(x) && +x === +items[0] + i);
  const rangey = e?.usage.some(u => new RegExp(`${flag}[ =]\\d+-\\d+`).test(u)) || /\d+-\d+/.test(o?.help || "");
  if (consecutive && rangey) v = `${items[0]}-${items.at(-1)}`;
  $("#values").value = v;
  preview();
}

function expand(s) {
  s = s.trim();
  const m = s.match(/^(\d+)-(\d+)$/);
  if (m) { const a = +m[1], b = +m[2]; return { items: Array.from({ length: Math.max(0, b - a + 1) }, (_, i) => String(a + i)), range: true }; }
  return { items: s.split(",").map(x => x.trim()).filter(Boolean), range: false };
}
function chunks(items, weights) {  // contiguous pieces, sized by weight
  const total = weights.reduce((a, b) => a + b, 0) || 1;
  let start = 0, acc = 0;
  return weights.map((w, i) => { acc += w; const end = i === weights.length - 1 ? items.length : Math.round(items.length * acc / total); const c = items.slice(start, end); start = end; return c; });
}

function plan() {  // the runs the form would add
  const cmd = $("#command").value.trim(), name = $("#name").value.trim(), host = $("#hostsel").value;
  if (!cmd) return { tasks: [] };
  const copies = Math.max(1, +$("#count").value || 1);
  if (!$("#splitOn").checked) {
    return { tasks: Array.from({ length: copies }, (_, i) => ({ command: cmd, host, name: name && copies > 1 ? `${name} #${i + 1}` : name })) };
  }
  const flag = $("#splitFlag").value, { items, range } = expand($("#values").value);
  if (!flag || !items.length) return { tasks: [], error: "no values to split" };
  const fmt = c => range ? `${c[0]}-${c.at(-1)}` : c.join(",");
  const base = hasTag() ? setFlag(cmd, "--tag", "{host}") : cmd;
  let pieces;
  if ($("input[name=mode]:checked").value === "hosts") {
    const hs = $$("#splitHosts input:checked").map(i => S.hosts.find(h => h.name === i.value)).filter(Boolean);
    if (!hs.length) return { tasks: [], error: "select at least one host" };
    pieces = chunks(items, hs.map(h => h.capacity)).map((c, i) => ({ c, host: hs[i].name }));
  } else {
    const n = Math.min(items.length, Math.max(2, +$("#pieces").value || 2));
    pieces = chunks(items, Array(n).fill(1)).map(c => ({ c, host }));
  }
  const label = name || entry()?.module.split(".").at(-1) || "run";
  const tasks = pieces.filter(p => p.c.length).map(p => ({ command: setFlag(base, flag, fmt(p.c)), host: p.host,
    name: `${label} ${flag.replace(/^-+/, "")} ${fmt(p.c)}` }));
  const group = { name: `${label} split by ${flag}`, after: $("#afterOn").checked ? $("#after").value : "", after_host: $("#afterHost").value };
  return { tasks, group };
}

function preview() {
  if (!S) return;
  const p = plan();
  $("#tagnote").textContent = $("#splitOn").checked && hasTag()
    ? `--tag becomes {host}: each piece's computer tag (${S.hosts.map(h => `${h.name} → ${h.tag || h.name}`).join(", ")}), numbered if two pieces land on one computer.` : "";
  $("#formerr").textContent = p.error || "";
  $("#preview").innerHTML = p.tasks.length > 1 || $("#splitOn").checked
    ? p.tasks.map(t => `<div><b>${esc(t.host)}</b> &nbsp;${esc(t.command)}</div>`).join("") : "";
}

function renderFormHosts() {
  $("#host-row").hidden = S.hosts.length <= 1;
  const keep = $("#hostsel").value || store.get("tb-host", "any");
  $("#hostsel").innerHTML = hostOpts();
  $("#hostsel").value = S.hosts.some(h => h.name === keep) ? keep : "any";
  const ah = $("#afterHost").value || S.hosts.find(h => !h.ssh)?.name || "any";
  $("#afterHost").innerHTML = hostOpts();
  $("#afterHost").value = ah;
  const checked = new Set($$("#splitHosts input:checked").map(i => i.value));
  const first = !$("#splitHosts input");
  $("#splitHosts").innerHTML = S.hosts.map(h => `<label class="check"><input type="checkbox" value="${esc(h.name)}" ${first ? (h.online !== false && !h.paused ? "checked" : "") : checked.has(h.name) ? "checked" : ""}> ${esc(h.name)} (${h.capacity})</label>`).join("");
}

function renderCheckouts() {
  $("#repo-row").hidden = S.checkouts.length <= 1;
  const keep = $("#repo").value || store.get("tb-repo", S.root);
  const opts = checkoutOpts();
  if ($("#repo").dataset.opts !== opts) {
    $("#repo").innerHTML = opts;
    $("#repo").dataset.opts = opts;
    $("#repo").value = S.checkouts.some(c => c.path === keep) ? keep : S.root;
  }
  const rk = $("#res-repo").value || $("#repo").value;
  if ($("#res-repo").dataset.opts !== opts) {
    $("#res-repo").innerHTML = opts;
    $("#res-repo").dataset.opts = opts;
    $("#res-repo").value = S.checkouts.some(c => c.path === rk) ? rk : S.root;
  }
}

$("#repo").addEventListener("change", loadCatalog);
$("#script").addEventListener("change", () => pickScript(true));
$("#splitFlag").addEventListener("change", pickSplitFlag);
$("#splitOn").addEventListener("change", () => { $("#split").hidden = !$("#splitOn").checked; pickSplitFlag(); });
$("#new").addEventListener("input", preview);
$("#new").addEventListener("change", preview);
$("#new").addEventListener("click", e => {
  const d = e.target.dataset;
  if (d.use) { $("#command").value = d.use; pickSplitFlag(); }
  if (d.flag) { const c = $("#command"); if (!new RegExp(`(^|\\s)${d.flag}(\\s|=|$)`).test(c.value)) c.value = `${c.value} ${d.flag} `; c.focus(); preview(); }
});
$("#new").addEventListener("submit", async e => {
  e.preventDefault();
  const p = plan();
  if (!p.tasks.length) { $("#formerr").textContent = p.error || "empty command"; return; }
  const busyNow = S.tasks.filter(t => (LIVE.includes(t.status) || t.status === "queued") && t.repo === $("#repo").value);
  const dup = p.tasks.find(n => busyNow.some(t => t.command === n.command));
  const hand = p.tasks.find(n => S.external.some(x => !x.ended && x.command === n.command));
  if (dup && !confirm(`"${dup.command}" is already queued or running from this checkout. Queue a duplicate?`)) return;
  if (hand && !confirm(`"${hand.command}" is already running (started from a terminal). Queue a duplicate?`)) return;
  store.set("tb-host", $("#hostsel").value);
  try {
    await post("/tasks", { repo: $("#repo").value, tasks: p.tasks, group: $("#splitOn").checked ? p.group : null,
      slots: +$("#slots").value || 0, sync: true, fetch: true });
  } catch (err) { $("#formerr").textContent = err.message; return; }
  $("#name").value = ""; $("#count").value = 1; $("#splitOn").checked = false; $("#split").hidden = true;
  refresh();
});

// ---------------------------------------------------------------- the board

function meter(label, pct, text, hot) {
  return `<span>${label}</span><div class="Progress ${hot ? "hot" : ""}"><i style="width:${pct}%"></i></div><span>${text}</span>`;
}
function hostHead(h) {
  const st = h.stats || {}, cores = st.cores || h.capacity;
  const load = st.load != null ? Math.min(100, 100 * st.load / cores) : 0;
  const mem = st.mem_total && st.mem_avail != null ? 100 * (1 - st.mem_avail / st.mem_total) : null;
  const slots = h.capacity ? Math.min(100, 100 * h.used / h.capacity) : 0;
  const dot = h.online == null ? "" : h.online ? "on" : "off";
  const name = h.ssh ? h.name : "Local host";
  let m = meter("workers allocated", slots, `${h.used} / ${h.capacity}`, h.used > h.capacity);
  if (st.load != null) m += meter("CPU load", load, `${Math.round(load)}%`, load > 90);
  if (mem != null) m += meter("memory", mem, `${((st.mem_total - st.mem_avail) / 1024).toFixed(1)} / ${(st.mem_total / 1024).toFixed(0)} GB`, mem > 90);
  if (st.gpu) m += meter("GPU", st.gpu[0], `${st.gpu[0]}%`);
  return `<div class="Box-header" style="display:block">
    <div class="row"><span class="dot ${dot}"></span><h3 style="flex:1">${esc(name)}</h3>
      ${h.paused ? '<span class="Label attention">paused</span>' : ""}</div>
    <div class="note-text">${esc(h.label || "")}</div>
    ${h.online === false ? `<div class="note-text" style="color:var(--danger)">unreachable: ${esc(h.error)}</div>` : ""}
    <div class="meters">${m}</div>
    <div class="row" style="margin-top:8px;font-size:12px">
      <span class="muted" title="Queued runs start only while this many workers are free">Worker limit</span>
      <input class="form-control" style="height:28px;width:64px" type="number" min="0" value="${h.capacity}" data-cap="${esc(h.name)}">
      <button type="button" class="btn btn-sm" data-pause="${esc(h.name)}" title="${h.paused ? "Resume starting queued runs" : "Hold queued runs; running ones continue"}">${h.paused ? "Resume queue" : "Pause queue"}</button>
      ${h.ssh ? `<button type="button" class="btn btn-sm" data-sync="${esc(h.name)}" title="rsync the selected checkout to ${esc(h.dir)}">Sync code</button>` : ""}
      <span class="muted">${esc(h.sync || "")}</span>
    </div></div>`;
}

const STATUS = { running: "accent", starting: "accent", syncing: "accent", stopping: "attention", queued: "",
                 done: "success", failed: "danger", lost: "danger", stopped: "" };
function progressBlock(p, live, done, started, end, eta, status) {
  if (!live && !p) return "";
  const pct = p ? 100 * p[0] / p[1] : 0;
  const nums = p ? (p[1] === 100 ? `${p[0]}%` : `${p[0]} / ${p[1]} · ${pct.toFixed(0)}%`) : status;
  return `<div class="prog"><div class="Progress ${live && !p ? "ind" : ""}"><i style="width:${done ? 100 : pct}%"></i></div>
    <div class="nums"><span>${nums}</span><span>${started ? dur(end - started) : ""}${eta != null ? ` · ~${dur(eta)} left` : ""}</span></div></div>`;
}

function card(t) {
  const live = LIVE.includes(t.status), fin = !live && t.status !== "queued";
  const where = t.assigned && t.assigned !== t.host && live ? ` on ${esc(t.assigned)}` : "";
  const g = t.group && S.groups[t.group];
  const tags = [t.repo !== S.root ? `checkout ${branchOf(t.repo)}` : "", t.commit ? `commit ${t.commit}${t.changed?.length ? " + uncommitted" : ""}` : "", g ? `split: ${g.name}` : "", t.slots ? `${t.slots} workers` : "all workers", t.attempt > 1 ? `attempt ${t.attempt}` : ""].filter(Boolean);
  const last = (t.tail || []).at(-1);
  return `<div class="card ${fin ? "fin" : ""}" draggable="true" data-id="${t.id}">
    <div class="top"><span class="name" title="${esc(t.name)}">${esc(t.name)}</span>
      <span class="Label ${STATUS[t.status] ?? ""}">${t.status}${where}${(t.status === "failed" || t.status === "lost") && t.exit != null ? ` (${t.exit})` : ""}</span></div>
    <div class="cmd" title="${esc(t.ran || t.command)}">${esc(t.ran || t.command)}</div>
    <div class="tags">${tags.map(x => `<span class="Label">${esc(x)}</span>`).join("")}</div>
    ${progressBlock(t.progress, live, t.status === "done", t.started, fin ? t.ended : S.now, t.eta, t.status)}
    ${last && live ? `<div class="last" title="${esc(last)}">${esc(last)}</div>` : ""}
    ${t.note ? `<div class="warn">${esc(t.note)}</div>` : ""}
    ${t.changed?.length ? `<div class="warn" title="${esc(t.changed.join("\n"))}">uncommitted changes: ${esc(t.changed.slice(0, 3).join(", "))}${t.changed.length > 3 ? ", …" : ""}; not reproducible from the repository</div>` : ""}
    ${t.waiting ? `<div class="note-text">waiting: ${esc(t.waiting)}</div>` : ""}
    <div class="actions">
      ${t.rid ? `<button type="button" class="btn btn-sm" data-log="${t.id}">Log</button>` : ""}
      ${live || t.status === "queued" ? `<button type="button" class="btn btn-sm btn-danger" data-stop="${t.id}">${t.status === "queued" ? "Cancel" : "Stop"}</button>` : ""}
      ${t.status === "queued" ? `<button type="button" class="btn btn-sm" data-top="${t.id}">Run next</button>` : ""}
      ${fin ? `<button type="button" class="btn btn-sm" data-retry="${t.id}">Run again</button><button type="button" class="btn btn-sm" data-remove="${t.id}">Remove</button>` : ""}
      ${S.hosts.length > 1 ? `<select class="form-control" data-move="${t.id}"><option value="">move to…</option>${hostOpts()}</select>` : ""}
    </div></div>`;
}

function extCard(x) {
  const live = !x.ended, last = (x.tail || []).at(-1);
  const tags = [S.checkouts.length > 1 && x.repo ? `checkout ${branchOf(x.repo)}` : "", `${x.workers} workers`].filter(Boolean);
  return `<div class="card ${live ? "" : "fin"}" draggable="${live}" data-ext="${esc(x.key)}">
    <div class="top"><span class="name">${esc(x.command.replace(/^uv run python -m /, "").replace(/^experiments\./, ""))}</span>
      <span class="Label ${live ? (x.stopping ? "attention" : "done") : ""}">${live ? (x.stopping ? "stopping" : "external") : "ended"}</span></div>
    <div class="cmd" title="${esc(x.command)} (in ${esc(x.cwd)})">${esc(x.command)}</div>
    <div class="tags">${tags.map(t => `<span class="Label">${esc(t)}</span>`).join("")}</div>
    ${progressBlock(x.progress, live, false, x.started, x.ended || S.now, x.eta, x.log ? "running" : "running (output not in a file, no progress)")}
    ${last && live ? `<div class="last" title="${esc(last)}">${esc(last)}</div>` : ""}
    ${live ? `<div class="actions">
      ${x.log ? `<button type="button" class="btn btn-sm" data-xlog="${esc(x.key)}">Log</button>` : ""}
      ${x.stopping ? "" : `<button type="button" class="btn btn-sm btn-danger" data-xstop="${esc(x.key)}">Stop</button>
      ${S.hosts.length > 1 ? `<select class="form-control" data-xmove="${esc(x.key)}"><option value="">move to…</option>${hostOpts()}</select>` : ""}`}</div>` : ""}
  </div>`;
}

function column(key, head, tasks, ext) {
  const active = tasks.filter(t => LIVE.includes(t.status));
  const queued = tasks.filter(t => t.status === "queued");
  const fin = tasks.filter(t => !LIVE.includes(t.status) && t.status !== "queued").sort((a, b) => (b.ended || 0) - (a.ended || 0));
  const xl = ext.filter(x => !x.ended), xf = ext.filter(x => x.ended);
  const part = (label, html) => html ? `<div class="group">${label}</div>` + html : "";
  const body = tasks.length || ext.length
    ? part("Running", xl.map(extCard).join("") + active.map(card).join("")) + part("Queued", queued.map(card).join(""))
      + part("Finished", xf.map(extCard).join("") + fin.map(card).join(""))
    : `<div class="empty">${key === "any" ? "Runs for any host wait here for free workers." : "No runs."}</div>`;
  return `<section class="Box col" data-host="${esc(key)}" style="margin:0">${head}<div class="list">${body}</div></section>`;
}

function render() {
  if (!S) return;
  if (document.activeElement?.matches?.("#board select, #board input")) return;  // don't yank a control mid-use
  const byHost = k => S.tasks.filter(t => (LIVE.includes(t.status) || (t.status !== "queued" && t.assigned)) ? t.assigned === k : t.host === k);
  const anyTasks = byHost("any");
  const anyHead = `<div class="Box-header"><span class="dot"></span><h3>Any host</h3></div>`;
  $("#board").innerHTML = (S.hosts.length > 1 || anyTasks.length ? column("any", anyHead, anyTasks, []) : "")
    + S.hosts.map(h => column(h.name, hostHead(h), byHost(h.name), S.external.filter(x => x.host === h.name))).join("");
  const n = s => S.tasks.filter(t => s.includes(t.status)).length, hand = S.external.filter(x => !x.ended).length;
  $("#runs-sum").textContent = `${n(LIVE)} running · ${n(["queued"])} queued · ${n(["done"])} done · ${n(["failed", "lost"])} failed` + (hand ? ` · ${hand} external` : "");
  const running = n(LIVE) + hand;
  $("#nav-runs").hidden = !running;
  $("#nav-runs").textContent = running;
}

async function refresh() {
  if (!App.me.admin || !App.me.taskboard) return;
  try { S = await call(TB + "/state"); $("#runs-offline").hidden = true; }
  catch (e) {
    $("#runs-offline").hidden = false;
    $("#runs-offline-text").textContent = e.status === 503 ? "Taskboard not running." : "Taskboard unreachable: " + e.message;
    return;
  }
  renderCheckouts();
  if (!CAT.length) { renderFormHosts(); await loadCatalog(); }
  else if (!document.activeElement?.closest?.("#new")) renderFormHosts();
  render();
  preview();
}

function confirmMove(id, host) {
  const t = S.tasks.find(t => t.id === id);
  if (!t || (LIVE.includes(t.status) && t.assigned === host)) return;
  if (LIVE.includes(t.status) && !confirm(`"${t.name}" is ${t.status} on ${t.assigned}. Moving it stops it there and starts it from the beginning on ${host === "any" ? "the first free computer" : host}. Go ahead?`)) return;
  post(`/tasks/${id}/move`, { host }).then(refresh);
}
function confirmExtMove(key, host) {
  const x = S.external.find(x => x.key === key);
  if (!x || x.host === host) return;
  if (!confirm(`"${x.command}" was started by hand on ${x.host}. Moving it stops it there and starts it again on ${host === "any" ? "the first free computer" : host}, with --tag set to that computer's tag. Go ahead?`)) return;
  post(`/external/${encodeURIComponent(key)}/move`, { host }).then(refresh);
}

$("#board").addEventListener("click", e => {
  const d = e.target.closest("button")?.dataset || {};
  if (d.log) openLog(d.log, S.tasks.find(t => t.id === d.log));
  else if (d.xlog) openLog(d.xlog, S.external.find(x => x.key === d.xlog));
  else if (d.stop) { const t = S.tasks.find(t => t.id === d.stop);
    if (t.status === "queued" || confirm(`Stop "${t.name}" on ${t.assigned}?`)) post(`/tasks/${d.stop}/stop`).then(refresh); }
  else if (d.xstop) { const x = S.external.find(x => x.key === d.xstop);
    if (confirm(`Stop "${x.command}" on ${x.host}? It was started outside this dashboard.`)) post(`/external/${encodeURIComponent(d.xstop)}/stop`).then(refresh); }
  else if (d.top) post(`/tasks/${d.top}/top`).then(refresh);
  else if (d.retry) { const t = S.tasks.find(t => t.id === d.retry); post(`/tasks/${d.retry}/move`, { host: t.host }).then(refresh); }
  else if (d.remove) post(`/tasks/${d.remove}/remove`).then(refresh);
  else if (d.pause) { const h = S.hosts.find(h => h.name === d.pause); post(`/hosts/${d.pause}`, { paused: !h.paused }).then(refresh); }
  else if (d.sync) post(`/hosts/${d.sync}/sync`, { repo: $("#repo").value }).then(refresh);
});
$("#board").addEventListener("change", e => {
  const d = e.target.dataset, v = e.target.value;
  if (d.move && v) { e.target.blur(); confirmMove(d.move, v); }
  if (d.xmove && v) { e.target.blur(); confirmExtMove(d.xmove, v); }
  if (d.cap) { e.target.blur(); post(`/hosts/${d.cap}`, { capacity: +v }).then(refresh); }
});
$("#board").addEventListener("dragstart", e => { const c = e.target.closest(".card"); if (c) { dragging = c.dataset.id ? { id: c.dataset.id } : { ext: c.dataset.ext }; e.dataTransfer.effectAllowed = "move"; } });
$("#board").addEventListener("dragover", e => { const col = e.target.closest(".col"); if (dragging && col) { e.preventDefault(); $$(".col.drop").forEach(c => c !== col && c.classList.remove("drop")); col.classList.add("drop"); } });
$("#board").addEventListener("dragleave", e => { const col = e.target.closest(".col"); if (col && !col.contains(e.relatedTarget)) col.classList.remove("drop"); });
$("#board").addEventListener("drop", e => {
  e.preventDefault();
  const col = e.target.closest(".col");
  $$(".col.drop").forEach(c => c.classList.remove("drop"));
  if (dragging && col) dragging.id ? confirmMove(dragging.id, col.dataset.host) : confirmExtMove(dragging.ext, col.dataset.host);
  dragging = null;
});
$("#board").addEventListener("dragend", () => { dragging = null; $$(".col.drop").forEach(c => c.classList.remove("drop")); });
$("#runs-clear").addEventListener("click", () => post("/tasks/clear").then(refresh));

async function openLog(id, x) {
  logId = id;
  $("#logtitle").textContent = `${x.name || x.command} · ${x.assigned || x.host || ""}`;
  $("#logtext").textContent = "loading…";
  $("#logbox").showModal();
  await pullLog(true);
}
async function pullLog(first) {
  if (!logId || !$("#logbox").open) return;
  const pre = $("#logtext"), atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
  try { pre.textContent = await call(`${TB}/log?id=${encodeURIComponent(logId)}`); } catch (e) { pre.textContent = e.message; }
  if ($("#follow").checked && (first || atEnd)) pre.scrollTop = pre.scrollHeight;
}
$("#logclose").addEventListener("click", () => $("#logbox").close());
$("#logbox").addEventListener("close", () => { logId = null; });

// ---------------------------------------------------------------- Results

async function loadResults() {
  if (!S) await refresh();
  if (!S) { $("#res-list").innerHTML = `<div class="blankslate"><h3>Taskboard not reachable</h3></div>`; return; }
  const repo = $("#res-repo").value || S.root;
  let rows;
  try { rows = await call(`${TB}/results?repo=${encodeURIComponent(repo)}`); }
  catch (e) { $("#res-list").innerHTML = `<div class="blankslate"><h3>Couldn't list results</h3><p>${esc(e.message)}</p></div>`; return; }
  if (!rows.length) { $("#res-list").innerHTML = `<div class="blankslate">${icon("file-directory")}<h3>No results</h3><p>Nothing in results/ for this checkout.</p></div>`; return; }
  $("#res-list").innerHTML = `<table class="data"><tr><th>Directory</th><th>Files</th><th class="num">Size</th><th>Modified</th><th></th></tr>`
    + rows.map(r => `<tr><td>${icon("file-directory", "muted")} <b>${esc(r.name)}</b></td>
      <td class="muted mono" title="${esc(r.files.join("\n"))}">${esc(r.files.slice(0, 4).join(", "))}${r.files.length > 4 ? ` +${r.files.length - 4}` : ""}</td>
      <td class="num">${size(r.bytes)}</td><td class="muted">${ago(r.mtime)}</td>
      <td style="text-align:right"><a class="btn btn-sm" href="${TB}/results/zip?repo=${encodeURIComponent(repo)}&name=${encodeURIComponent(r.name)}">${icon("download")}Download</a></td></tr>`).join("")
    + `</table>`;
}
$("#res-repo").addEventListener("change", loadResults);

// On the website: how to install, and what can be measured. On a local install: the board.
async function showGenerate() {
  const local = App.me.taskboard && App.me.admin;
  $("#gen-local").hidden = !local;
  $("#runs-clear").hidden = !local;
  $("#gen-install").hidden = local;
  if (local) return refresh();
  $("#runs-sum").textContent = "";
  if ($("#gen-catalog").dataset.done) return;
  try {
    const groups = (await call("/api/measures")).groups;
    $("#gen-catalog").innerHTML = groups.map(g => `<div class="Box-row"><div class="field-label">${esc(g.name)}</div>
      <ul style="margin:0;padding-left:1.4em">${g.items.map(i => `<li>${esc(i.measures)}${i.saved ? ' <span class="Label">analysis only</span>' : ""}</li>`).join("")}</ul></div>`).join("");
    $("#gen-catalog").dataset.done = "1";
  } catch (e) { $("#gen-catalog").innerHTML = `<div class="blankslate">Catalogue unavailable: ${esc(e.message)}</div>`; }
}
$("#install-copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("#install-cmd").value); $("#install-copy").lastChild.textContent = "Copied"; }
  catch (e) { $("#install-cmd").select(); }
};
App.hooks.generate = showGenerate;
App.hooks.results = loadResults;
setInterval(() => { if (App.me.taskboard && App.me.admin && !document.hidden && App.view === "generate") refresh(); }, 2000);
setInterval(() => { if (App.me.taskboard && App.me.admin && !document.hidden && App.view !== "generate") refresh(); }, 15000);
setInterval(() => pullLog(false), 3000);
