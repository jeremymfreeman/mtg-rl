// Scry in phase-rs's browser client: asks scripts/play_server.py for the AI seat's moves and shows what Scry
// was thinking in a panel over the game. ui/serve.mjs injects this module into the client's AI controller at
// serve time (nothing in engine/phase is edited). The built-in AI stays as the fallback: if the server is off,
// answers with an error, or the engine refuses Scry's moves, the seat plays on with the built-in AI.

const SERVER = "/scry"; // proxied to the Python server by ui/serve.mjs
const SETTINGS_KEY = "scry.settings";
const HISTORY = 40;

const settings = Object.assign(
  { brain: "scry", think: 0, hideOthers: false, collapsed: false, x: null, y: null },
  JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? "{}"),
);
const view = {
  status: "idle", // idle | thinking | waiting | offline | builtin
  note: "",
  iteration: null,
  current: null, // the last decision with more than one option
  value: null,
  values: [],
  before: [], // the earlier checkpoint's chance to win at the same decisions
  beforeIteration: null,
  agreed: 0, // decisions where the earlier checkpoint's first choice was the move Scry made
  compared: 0,
  past: [],
  turn: 0,
};
let refused = { key: null, actions: [] }; // moves the engine refused for the decision with this key
let panel = null;

function save() {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
}

// ---------------------------------------------------------------------------------------------------------
// Called from the AI controller (see the transform in ui/serve.mjs).

/** The move for the AI seat's pending decision: Scry's, or the built-in AI's when Scry can't give one. */
export async function scryPropose({ adapter, playerId, waitingFor, tactical, builtin }) {
  ensurePanel();
  if (settings.brain !== "scry") {
    setStatus("builtin", "built-in AI is playing");
    return builtin();
  }
  // `tactical` is the controller's recovery path after repeated failures: leave it to the engine.
  if (tactical || !adapter?.exportPersistenceState) {
    setStatus("builtin", "built-in AI took this decision");
    return builtin();
  }
  const key = JSON.stringify(waitingFor ?? null);
  try {
    setStatus("thinking");
    const state = await adapter.exportPersistenceState();
    const res = await fetch(`${SERVER}/act`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        state,
        player: playerId,
        think: settings.think,
        rejected: refused.key === key ? refused.actions : [],
      }),
    });
    if (!res.ok) throw new Error(`server answered ${res.status}`);
    const reply = await res.json();
    if (reply.status === "wait") {
      // A decision both players owe (mulligans): Scry decides once the earlier seat has. The controller
      // drops this attempt and asks again when the prompt changes.
      setStatus("waiting", "waiting for your decision");
      return new Promise(() => {});
    }
    if (reply.status !== "ok") throw new Error(reply.error ?? reply.reason ?? reply.status);
    record(reply.thinking);
    setStatus("idle");
    return { token: "scry", actor: reply.actor, action: reply.action, scry: true, key };
  } catch (error) {
    setStatus("offline", `${error?.message ?? error}; built-in AI took this decision`);
    return builtin();
  }
}

/** Submit a proposal: Scry's as an ordinary action for its seat, the built-in AI's the engine's own way. */
export async function scrySubmit(proposal, dispatchAction, dispatchAiActionProposal) {
  if (!proposal?.scry) return dispatchAiActionProposal(proposal);
  try {
    await dispatchAction(proposal.action, proposal.actor);
  } catch (error) {
    const action = JSON.stringify(proposal.action);
    refused = { key: proposal.key, actions: refused.key === proposal.key ? [...refused.actions, action] : [action] };
    throw error; // the controller counts it and asks again; Scry is then told what was refused
  }
  return { status: "applied" };
}

// ---------------------------------------------------------------------------------------------------------
// What the panel shows.

function record(t) {
  if (!t) return;
  if (t.turn < view.turn) {
    view.past = [];
    view.values = [];
    view.before = [];
    view.agreed = 0;
    view.compared = 0;
    view.current = null;
  }
  view.turn = t.turn;
  view.value = t.value;
  view.values.push(t.value);
  if (view.values.length > 400) view.values.shift();
  view.before.push(t.before?.value ?? view.before.at(-1) ?? null);
  if (view.before.length > 400) view.before.shift();
  if (t.before) {
    view.beforeIteration = t.before.iteration;
    view.compared += 1;
    if (t.before.same) view.agreed += 1;
  }
  if (!t.forced) {
    // The same choice again in the same turn (passing at each step, mostly) is one line with a count.
    const last = view.current;
    t.times = last && last.turn === t.turn && last.final === t.final && !t.steps?.length ? last.times + 1 : 1;
    if (last && t.times === 1) view.past.unshift(last);
    view.past.length = Math.min(view.past.length, HISTORY);
    view.current = t;
  }
  render();
}

function setStatus(status, note = "") {
  view.status = status;
  view.note = note;
  render();
}

async function loadStatus() {
  try {
    const res = await fetch(`${SERVER}/status`);
    if (res.ok) view.iteration = (await res.json()).iteration ?? null;
  } catch {
    /* the server isn't up; the next decision reports it */
  }
  render();
}

const CSS = `
#scry-panel { position: fixed; z-index: 2147483000; width: 312px; max-height: 86vh; display: flex;
  flex-direction: column; background: #11141a; color: #e8ebf0; border: 1px solid #343b47;
  border-radius: 10px; box-shadow: 0 8px 28px rgba(0, 0, 0, 0.5); font: 12px/1.4 system-ui, sans-serif;
  user-select: none; }
#scry-panel.collapsed { width: auto; }
#scry-panel .head { display: flex; align-items: center; gap: 8px; padding: 8px 10px; cursor: move;
  border-bottom: 1px solid #2a303a; }
#scry-panel.collapsed .head { border-bottom: 0; }
#scry-panel .name { font-weight: 600; font-size: 13px; }
#scry-panel .iter, #scry-panel .muted { color: #98a2b0; }
#scry-panel .dot { width: 8px; height: 8px; border-radius: 50%; background: #5b6472; flex: none; }
#scry-panel .dot.thinking { background: #f0b429; animation: scry-pulse 0.9s infinite; }
#scry-panel .dot.idle { background: #3ecf8e; }
#scry-panel .dot.offline { background: #ef5b5b; }
#scry-panel .dot.builtin, #scry-panel .dot.waiting { background: #6aa5f8; }
@keyframes scry-pulse { 50% { opacity: 0.35; } }
#scry-panel .grow { flex: 1; }
#scry-panel button { background: #262c36; color: inherit; border: 1px solid #3a4250; border-radius: 6px;
  padding: 2px 8px; font: inherit; cursor: pointer; }
#scry-panel button.on { background: #3b5bdb; border-color: #5c7cfa; }
#scry-panel .body { overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 10px; }
#scry-panel .win { display: flex; align-items: flex-end; gap: 10px; }
#scry-panel .win b { font-size: 26px; line-height: 1; font-variant-numeric: tabular-nums; }
#scry-panel svg { flex: 1; height: 34px; }
#scry-panel .title { color: #98a2b0; text-transform: uppercase; letter-spacing: 0.04em; font-size: 10px; }
#scry-panel .row { position: relative; display: flex; gap: 8px; padding: 3px 6px; border-radius: 5px;
  overflow: hidden; }
#scry-panel .row .bar { position: absolute; inset: 0 auto 0 0; background: rgba(92, 124, 250, 0.22); }
#scry-panel .row.chosen .bar { background: rgba(62, 207, 142, 0.3); }
#scry-panel .row span { position: relative; }
#scry-panel .row .label { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#scry-panel .row.chosen .label { font-weight: 600; }
#scry-panel .row .num { font-variant-numeric: tabular-nums; color: #c5ccd6; }
#scry-panel .past { display: flex; justify-content: space-between; gap: 8px; color: #c5ccd6; }
#scry-panel .past span:first-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#scry-panel .controls { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; padding: 8px 10px;
  border-top: 1px solid #2a303a; }
#scry-panel .note { color: #f0b429; }
#scry-panel .before { margin-top: 6px; padding: 5px 6px; border-radius: 5px; background: #1a1f28;
  border-left: 3px solid #5b6472; color: #c5ccd6; }
#scry-panel .before.differs { border-left-color: #f0b429; }
#scry-panel .before b { color: #e8ebf0; font-weight: 600; }
#scry-panel .before .tag { color: #f0b429; }
#scry-panel .key { display: flex; gap: 10px; color: #98a2b0; font-size: 10px; }
#scry-panel .key i { display: inline-block; width: 10px; height: 2px; vertical-align: middle; margin-right: 4px; }
`;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c != null));
  return node;
}

const pct = (p) => `${Math.round(100 * p)}%`;

function ensurePanel() {
  if (panel?.isConnected) return;
  if (!document.getElementById("scry-style")) {
    document.head.append(el("style", { id: "scry-style", text: CSS }));
  }
  panel = el("div", { id: "scry-panel" });
  document.body.append(panel);
  place();
  loadStatus();
  render();
}

function place() {
  // By default it sits in the game log's column, under the log's header and tabs.
  const x = settings.x ?? window.innerWidth - 318;
  const y = settings.y ?? 118;
  panel.style.left = `${Math.max(0, Math.min(x, window.innerWidth - 60))}px`;
  panel.style.top = `${Math.max(0, Math.min(y, window.innerHeight - 40))}px`;
}

function startDrag(event) {
  if (event.target.closest("button")) return;
  const box = panel.getBoundingClientRect();
  const dx = event.clientX - box.left;
  const dy = event.clientY - box.top;
  const move = (e) => {
    settings.x = e.clientX - dx;
    settings.y = e.clientY - dy;
    place();
  };
  const up = () => {
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", up);
    save();
  };
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up);
}

function sparkline() {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 100 34");
  svg.setAttribute("preserveAspectRatio", "none");
  const mid = document.createElementNS(NS, "line");
  for (const [k, v] of Object.entries({ x1: 0, x2: 100, y1: 17, y2: 17, stroke: "#3a4250", "stroke-dasharray": "2 2" })) {
    mid.setAttribute(k, v);
  }
  svg.append(mid);
  const draw = (all, stroke, width) => {
    const values = all.slice(-120);
    const first = values.findIndex((v) => v != null);
    if (first < 0 || values.length - first < 2) return;
    const line = document.createElementNS(NS, "polyline");
    const points = values
      .map((v, i) => (i < first ? null : `${(100 * i) / (values.length - 1)},${(32 * (1 - v) + 1).toFixed(1)}`))
      .filter(Boolean);
    line.setAttribute("points", points.join(" "));
    line.setAttribute("fill", "none");
    line.setAttribute("stroke", stroke);
    line.setAttribute("stroke-width", width);
    line.setAttribute("vector-effect", "non-scaling-stroke");
    svg.append(line);
  };
  draw(view.before, "#8a93a3", "1");
  draw(view.values, "#3ecf8e", "1.5");
  return svg;
}

function optionRows(options, searched) {
  const shown = settings.hideOthers ? options.filter((o) => o.chosen) : options;
  const visits = Math.max(1, ...options.map((o) => o.visits ?? 0));
  return shown.map((o) => {
    const share = searched && o.visits != null ? o.visits / visits : o.p;
    return el(
      "div",
      { class: `row${o.chosen ? " chosen" : ""}`, title: o.label },
      el("span", { class: "bar", style: `width:${Math.round(100 * share)}%` }),
      el("span", { class: "label", text: o.label }),
      searched && o.visits != null ? el("span", { class: "num muted", text: `${o.visits}×` }) : null,
      el("span", { class: "num", text: pct(o.p) }),
    );
  });
}

function decisionBlock(t) {
  const searched = Boolean(t.search);
  const where = `Turn ${t.turn} · ${t.kind.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase()}`;
  const again = t.times > 1 ? ` · ${t.times} times` : "";
  const block = el("div", {}, el("div", { class: "title", text: `${where} · ${t.count} options${again}` }));
  block.append(...optionRows(t.options ?? [], searched));
  for (const step of t.steps ?? []) {
    block.append(el("div", { class: "title", text: "then" }), ...optionRows(step.options, searched));
  }
  if (t.steps?.length) block.append(el("div", { class: "muted", text: `Declared: ${t.final}` }));
  if (t.before) {
    const b = t.before;
    const who = b.iteration ? `Iteration ${b.iteration}` : "Before training";
    block.append(
      el(
        "div",
        { class: `before${b.same ? "" : " differs"}`, title: "The same decision, asked of the model from before reinforcement learning" },
        el("div", {}, el("span", { class: "muted", text: `${who}: ` }), el("b", { text: b.label }), el("span", { text: ` ${pct(b.p)}` })),
        el(
          "div",
          {},
          b.same ? el("span", { class: "muted", text: "same move" }) : el("span", { class: "tag", text: `different move (gave Scry's ${pct(b.p_chosen)})` }),
          el("span", { class: "muted", text: ` · thought it would win ${pct(b.value)}` }),
        ),
      ),
    );
  }
  if (t.search) {
    const s = t.search;
    block.append(
      el("div", {
        class: "muted",
        text: `Searched ${s.sims} futures in ${s.seconds}s: ${s.changed ? "changed the move" : "agreed with the network"} (win ${pct(s.value)})`,
      }),
    );
  }
  return block;
}

function toggle(label, on, click) {
  return el("button", { class: on ? "on" : "", text: label, onclick: click });
}

function render() {
  if (!panel) return;
  panel.className = settings.collapsed ? "collapsed" : "";
  const head = el(
    "div",
    { class: "head", onpointerdown: startDrag },
    el("span", { class: `dot ${view.status}` }),
    el("span", { class: "name", text: "Scry" }),
    view.iteration != null ? el("span", { class: "iter", text: `iteration ${view.iteration}` }) : null,
    settings.collapsed && view.value != null ? el("span", { text: `win ${pct(view.value)}` }) : null,
    el("span", { class: "grow" }),
    el("button", {
      text: settings.collapsed ? "+" : "–",
      title: settings.collapsed ? "Show" : "Hide",
      onclick: () => {
        settings.collapsed = !settings.collapsed;
        save();
        render();
      },
    }),
  );
  panel.replaceChildren(head);
  if (settings.collapsed) return;

  const body = el("div", { class: "body" });
  body.append(
    el(
      "div",
      { class: "win" },
      el("div", {}, el("div", { class: "title", text: "Scry's chance to win" }), el("b", { text: view.value == null ? "–" : pct(view.value) })),
      sparkline(),
    ),
  );
  if (view.compared) {
    const who = view.beforeIteration ? `iteration ${view.beforeIteration}` : "before training";
    body.append(
      el(
        "div",
        { class: "key" },
        el("span", {}, el("i", { style: "background:#3ecf8e" }), `iteration ${view.iteration ?? "now"}`),
        el("span", {}, el("i", { style: "background:#8a93a3" }), who),
        el("span", { class: "grow" }),
        el("span", { text: `${view.compared - view.agreed} of ${view.compared} moves changed by training` }),
      ),
    );
  }
  if (view.status === "thinking") body.append(el("div", { class: "muted", text: "Thinking…" }));
  if (view.note) body.append(el("div", { class: "note", text: view.note }));
  if (view.current) body.append(decisionBlock(view.current));
  else if (!view.note) body.append(el("div", { class: "muted", text: "Scry's decisions will show here as it plays." }));
  if (view.past.length) {
    const past = el("div", {}, el("div", { class: "title", text: "Earlier" }));
    for (const t of view.past) {
      const chosen = (t.options ?? []).find((o) => o.chosen);
      past.append(
        el(
          "div",
          { class: "past", title: t.final },
          el("span", { text: `T${t.turn} ${t.final}${t.times > 1 ? ` ×${t.times}` : ""}` }),
          el("span", { class: "muted", text: `${chosen ? pct(chosen.p) : ""} · win ${pct(t.value)}` }),
        ),
      );
    }
    body.append(past);
  }

  const set = (key, value) => () => {
    settings[key] = value;
    save();
    if (key === "brain") setStatus(value === "scry" ? "idle" : "builtin", value === "scry" ? "" : "built-in AI is playing");
    else render();
  };
  const controls = el(
    "div",
    { class: "controls" },
    el("span", { class: "muted", text: "Opponent" }),
    toggle("Scry", settings.brain === "scry", set("brain", "scry")),
    toggle("Built-in AI", settings.brain === "builtin", set("brain", "builtin")),
    el("span", { class: "muted", text: "Think" }),
    toggle("Instant", settings.think === 0, set("think", 0)),
    toggle("3s", settings.think === 3, set("think", 3)),
    toggle("8s", settings.think === 8, set("think", 8)),
    toggle(settings.hideOthers ? "Options hidden" : "Options shown", !settings.hideOthers, set("hideOthers", !settings.hideOthers)),
  );
  panel.append(body, controls);
}
