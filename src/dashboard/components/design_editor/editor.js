// Interactive experimental-design editor: degradation curves with the sampling schedule on top.
// Python owns the design: every user action is sent as one `edit` trigger (payloads documented in
// src/dashboard/state.py, apply_design_edit) and is also applied locally at once, so the plot
// responds before the rerun with the authoritative state arrives.
//
// A schedule is a multiset of state nodes per temperature: a node listed k times has k replicate
// runs. Click toggles a sample, Shift-click adds a replicate, Alt-click removes one.
const LIGHT = ["#86b6ef", "#2a78d6", "#0d366b"];   // ordinal blue, cold → hot (light surface)
const DARK  = ["#184f95", "#3987e5", "#cde2fb"];   // same ramp, re-stepped for a dark surface
const fmtT = T => `${+(+T).toFixed(1)} °C`;
const hex = h => { const n = parseInt(h.slice(1), 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; };
function ramp(stops, v) {
  v = Math.min(1, Math.max(0, v));
  const s = v * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(s)), f = s - k;
  const a = hex(stops[k]), b = hex(stops[k + 1]);
  return `rgb(${a.map((x, j) => Math.round(x + (b[j] - x) * f)).join(",")})`;
}
function isDark(el) {
  const p = document.createElement("span"); p.style.color = "var(--bg)"; el.appendChild(p);
  const m = getComputedStyle(p).color.match(/[\d.]+/g); p.remove();
  if (!m) return false;
  const [r, g, b] = m.map(Number);
  return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255 < 0.5;
}
function niceTicks(lo, hi, n) {
  const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw))), r = raw / p;
  const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * p, out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * step; v += step) out.push(+v.toFixed(10));
  return out;
}
const uniformNodes = (N, n) => {
  n = Math.max(1, Math.min(n, N));
  if (n === 1) return [0];
  return [...new Set(Array.from({length: n}, (_, k) => Math.round(k * (N - 1) / (n - 1))))];
};
const counts = sel => { const m = new Map(); sel.forEach(i => m.set(i, (m.get(i) || 0) + 1)); return m; };

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const root = parentElement.querySelector(".sp-root");
  if (!root || !data) return;
  const S = root.__s || (root.__s = { focus: "all", nU: null, hover: null, drag: null, ro: null });
  S.d = JSON.parse(JSON.stringify(data));
  if (S.nU == null) S.nU = data.n_default;
  const d = S.d, N = d.n_state, tn = d.t_nodes, unit = d.unit ? ` [${d.unit}]` : "";
  const onCurves = () => d.curves.filter(c => c.on);
  const curve = T => d.curves.find(c => c.T === T);
  if (S.focus !== "all" && !onCurves().some(c => c.T === S.focus)) S.focus = "all";
  const targets = () => S.focus === "all" ? onCurves().map(c => c.T) : [S.focus];
  const send = p => setTriggerValue("edit", p);
  const setSel = (T, sel) => { const c = curve(T); if (c) c.sel = [...sel].sort((a, b) => a - b); };

  const dark = isDark(root);
  const Ts = d.curves.map(c => c.T), tmin = Math.min(...Ts), tmax = Math.max(...Ts);
  const color = T => ramp(dark ? DARK : LIGHT, tmax > tmin ? (T - tmin) / (tmax - tmin) : 1);

  root.innerHTML = `
    <div class="bar" role="toolbar" aria-label="Temperatures">
      <span class="lbl">Temperatures</span>
      ${d.curves.map(c => `
        <button class="chip ${c.on ? "on" : "off"}" data-t="${c.T}" aria-pressed="${c.on}"
                title="${c.on ? "Exclude" : "Include"} ${fmtT(c.T)}">
          <i class="sw" style="--c:${color(c.T)}"></i><span class="name">${fmtT(c.T)}</span>
          <span class="del" data-del="${c.T}" title="Remove ${fmtT(c.T)} from the list">×</span>
        </button>`).join("")}
      <input class="addT" type="number" step="0.5" placeholder="°C" aria-label="New temperature in °C">
      <button class="act addB">+ Add</button>
    </div>
    <div class="bar" role="toolbar" aria-label="Sampling">
      <span class="lbl">Edit samples of</span>
      <select class="focus" aria-label="Curve whose samples are edited">
        <option value="all">all included curves</option>
        ${onCurves().map(c => `<option value="${c.T}" ${S.focus === c.T ? "selected" : ""}>${fmtT(c.T)}</option>`).join("")}
      </select>
      <button class="act" data-act="uniform">Uniform</button>
      <input class="nU" type="number" min="1" max="${N}" value="${S.nU}" aria-label="Number of uniform samples"
             title="Samples per temperature for Uniform, and for temperatures added with + Add">
      <span class="muted">pts</span>
      <button class="act" data-act="clear">Clear</button>
      <button class="act" data-act="copy" ${S.focus === "all" ? 'disabled title="Pick one temperature first"' : 'title="Give every included temperature this schedule"'}>Copy to all</button>
      <span class="hint">Click: add / remove · Shift-click: +1 replicate · Alt-click: −1 · Drag: add a window · Alt-drag: remove</span>
    </div>
    <div class="plot"><svg></svg><div class="tip" hidden></div></div>
    <div class="foot"></div>`;

  const svg = root.querySelector("svg"), tip = root.querySelector(".tip"), plot = root.querySelector(".plot");

  // ── toolbar ────────────────────────────────────────────────────────────────────────────────
  root.querySelectorAll(".chip").forEach(b => b.onclick = e => {
    const T = +b.dataset.t;
    if (e.target.closest(".del")) {
      d.curves = d.curves.filter(c => c.T !== T);
      send({ op: "delete_temp", T });
    } else {
      const c = curve(T); c.on = !c.on;
      send({ op: "toggle_temp", T });
    }
    b.classList.toggle("on"); b.classList.toggle("off");
    draw();
  });
  const addT = root.querySelector(".addT");
  // a new temperature gets the uniform schedule of the "Uniform … pts" box
  const add = () => { const T = parseFloat(addT.value); if (Number.isFinite(T)) send({ op: "add_temp", T, n: S.nU }); };
  root.querySelector(".addB").onclick = add;
  addT.onkeydown = e => { if (e.key === "Enter") add(); };
  root.querySelector(".focus").onchange = e => {
    S.focus = e.target.value === "all" ? "all" : +e.target.value;
    root.querySelector('[data-act="copy"]').disabled = S.focus === "all";
    draw();
  };
  root.querySelector(".nU").onchange = e => { S.nU = Math.max(1, Math.min(N, parseInt(e.target.value) || 1)); e.target.value = S.nU; };
  root.querySelectorAll("[data-act]").forEach(b => b.onclick = () => {
    const act = b.dataset.act, Ts = targets();
    if (act === "uniform") { Ts.forEach(T => setSel(T, uniformNodes(N, S.nU))); send({ op: "uniform", Ts, n: S.nU }); }
    if (act === "clear")   { Ts.forEach(T => setSel(T, [])); send({ op: "clear", Ts }); }
    if (act === "copy" && S.focus !== "all") {
      const src = curve(S.focus).sel; onCurves().forEach(c => setSel(c.T, src)); send({ op: "copy", T: S.focus });
    }
    draw();
  });

  // ── chart ──────────────────────────────────────────────────────────────────────────────────
  const M = { l: 58, r: 46, t: 10 }, PH = 290, ROW = 18;
  let G = null;                                           // geometry of the last draw

  function draw() {
    const on = onCurves(), W = Math.max(420, plot.clientWidth || 900), pw = W - M.l - M.r;
    const stripTop = M.t + PH + 52, H = stripTop + Math.max(1, on.length) * ROW + 6;
    const ys = on.flatMap(c => c.y);
    let lo = Math.min(d.L0, ...ys), hi = Math.max(d.C0, ...ys);
    const pad = 0.04 * (hi - lo || 1); lo -= pad; hi += pad;
    const X = t => M.l + t / d.t_h * pw, Y = y => M.t + (hi - y) / (hi - lo) * PH;
    G = { on, W, pw, stripTop, H, X, Y };

    const dim = c => S.focus !== "all" && c.T !== S.focus;
    const path = c => "M" + d.t.map((t, i) => `${X(t).toFixed(1)},${Y(c.y[i]).toFixed(1)}`).join("L");
    const yt = niceTicks(lo, hi, 5), xt = niceTicks(0, d.t_h, 8);
    let s = "";
    yt.forEach(v => s += `<line x1="${M.l}" x2="${M.l + pw}" y1="${Y(v)}" y2="${Y(v)}" style="stroke:var(--faint)"/>
                          <text class="m" x="${M.l - 8}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`);
    xt.forEach(v => s += `<line x1="${X(v)}" x2="${X(v)}" y1="${M.t + PH}" y2="${M.t + PH + 4}" style="stroke:var(--muted)"/>
                          <text class="m" x="${X(v)}" y="${M.t + PH + 17}" text-anchor="middle">${v}</text>`);
    s += `<line x1="${M.l}" x2="${M.l + pw}" y1="${M.t + PH}" y2="${M.t + PH}" style="stroke:var(--muted)"/>
          <text class="m" x="${M.l + pw}" y="${M.t + PH + 32}" text-anchor="end">time t${unit}</text>
          <text class="m" transform="translate(14 ${M.t + PH / 2}) rotate(-90)" text-anchor="middle">measured y(t)</text>`;
    [[d.C0, "C₀"], [d.L0, "L₀"]].forEach(([v, name]) =>
      s += `<line x1="${M.l}" x2="${M.l + pw}" y1="${Y(v)}" y2="${Y(v)}" style="stroke:var(--muted)" stroke-dasharray="4 3"/>
            <text class="m" x="${M.l + pw + 6}" y="${Y(v) + 4}">${name}</text>`);
    on.forEach(c =>
      s += `<path d="${path(c)}" fill="none" stroke="${color(c.T)}" stroke-width="2" opacity="${dim(c) ? .22 : 1}"/>`);
    on.forEach(c => counts(c.sel).forEach((k, i) => {
      const x = X(tn[i]), y = Y(c.yn[i]), r = 4.5 + 1.3 * Math.min(k - 1, 6);
      s += `<circle cx="${x}" cy="${y}" r="${r}" fill="${color(c.T)}" style="stroke:var(--bg)"
                    stroke-width="1.5" opacity="${dim(c) ? .3 : 1}"/>`;
      if (k > 1) s += `<text class="cnt" x="${x + r + 2}" y="${y - r + 2}" opacity="${dim(c) ? .3 : 1}">×${k}</text>`;
    }));

    // sampling-schedule strip: one row per included temperature
    s += `<text x="${M.l}" y="${stripTop - 16}" font-weight="600">Sampling schedule</text>`;
    on.forEach((c, k) => {
      const y = stripTop + k * ROW;
      s += `<text class="m" x="${M.l - 8}" y="${y + 4}" text-anchor="end">${fmtT(c.T)}</text>
            <line x1="${M.l}" x2="${M.l + pw}" y1="${y}" y2="${y}" style="stroke:var(--faint)"/>`;
      tn.forEach(t => s += `<line x1="${X(t)}" x2="${X(t)}" y1="${y - 2}" y2="${y + 2}" style="stroke:var(--faint)"/>`);
      counts(c.sel).forEach((n, i) => {
        s += `<rect x="${X(tn[i]) - 2}" y="${y - 6}" width="4" height="12" rx="1.5" fill="${color(c.T)}" opacity="${dim(c) ? .3 : 1}"/>`;
        if (n > 1) s += `<text class="cnt" x="${X(tn[i]) + 4}" y="${y - 3}">${n}</text>`;
      });
    });
    if (!on.length) s += `<text class="m" x="${M.l}" y="${stripTop + 4}">No temperature included — click a chip above.</text>`;
    s += `<g class="hov"></g><rect class="band" visible="false" style="fill:var(--faint)" height="0" width="0"/>`;

    svg.setAttribute("width", W); svg.setAttribute("height", H); svg.innerHTML = s;

    const total = on.reduce((a, c) => a + c.sel.length, 0);
    root.querySelector(".foot").textContent =
      `${total} runs on ${on.length} temperature${on.length === 1 ? "" : "s"} · ` +
      `curves: ${d.kinetics} · ` +
      `sampling times snap to the ${N}-node state grid (Δt = ${(d.t_h / (N - 1)).toPrecision(3)}${d.unit ? " " + d.unit : ""}).`;
  }

  // ── hit-testing & pointer interaction ──────────────────────────────────────────────────────
  const xy = e => { const r = svg.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const nodeAt = mx => Math.min(N - 1, Math.max(0, Math.round((mx - M.l) / G.pw * (N - 1))));
  const rowAt = my => { const k = Math.round((my - G.stripTop) / ROW); return k >= 0 && k < G.on.length ? k : -1; };
  function hit(mx, my) {
    if (!G || mx < M.l - 6 || mx > M.l + G.pw + 6) return null;
    if (my > G.stripTop - ROW / 2 - 2) {
      const k = rowAt(my);
      return k < 0 ? null : { T: G.on[k].T, i: nodeAt(mx) };
    }
    if (my < M.t || my > M.t + PH) return null;
    if (S.focus !== "all") return { T: S.focus, i: nodeAt(mx) };
    const i0 = nodeAt(mx); let best = null;
    G.on.forEach(c => { for (let i = Math.max(0, i0 - 4); i <= Math.min(N - 1, i0 + 4); i++) {
      const dd = Math.hypot(G.X(tn[i]) - mx, G.Y(c.yn[i]) - my);
      if (dd < 22 && (!best || dd < best.dd)) best = { T: c.T, i, dd };
    }});
    return best;
  }
  function showHover(h, mx, my) {
    const g = svg.querySelector(".hov");
    if (!h) { g.innerHTML = ""; tip.hidden = true; return; }
    const c = curve(h.T), k = G.on.indexOf(c), x = G.X(tn[h.i]), n = c.sel.filter(i => i === h.i).length, col = color(c.T);
    g.innerHTML = `<line x1="${x}" x2="${x}" y1="${M.t}" y2="${M.t + PH}" style="stroke:var(--faint)"/>
      <circle cx="${x}" cy="${G.Y(c.yn[h.i])}" r="9" fill="none" stroke="${col}" stroke-width="2"/>
      <rect x="${x - 4}" y="${G.stripTop + k * ROW - 8}" width="8" height="16" rx="2" fill="none" stroke="${col}" stroke-width="1.5"/>`;
    tip.innerHTML = `<b>${fmtT(c.T)}</b> <span class="k">·</span> t = ${tn[h.i].toPrecision(3)} <span class="k">·</span> y = ${c.yn[h.i].toPrecision(4)}<br>
                     <span class="k">${n ? `${n} run${n > 1 ? "s" : ""} — click to remove, Shift-click +1, Alt-click −1` : "click to add a sample"}</span>`;
    tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = `${Math.min(mx + 14, G.W - tw - 4)}px`; tip.style.top = `${Math.max(0, my - 46)}px`;
  }
  function band(x0, x1) {
    const r = svg.querySelector(".band"), a = Math.max(M.l, Math.min(x0, x1)), b = Math.min(M.l + G.pw, Math.max(x0, x1));
    r.setAttribute("x", a); r.setAttribute("width", Math.max(0, b - a));
    r.setAttribute("y", M.t); r.setAttribute("height", G.H - M.t);
  }
  svg.onpointerdown = e => {
    if (e.button !== 0) return;
    const [mx, my] = xy(e), k = my > G.stripTop - ROW / 2 - 2 ? rowAt(my) : -1;
    S.drag = { x0: mx, row: k >= 0 ? G.on[k].T : null, moved: false };
    svg.setPointerCapture(e.pointerId);
  };
  svg.onpointermove = e => {
    const [mx, my] = xy(e);
    if (S.drag) {
      if (Math.abs(mx - S.drag.x0) > 5) S.drag.moved = true;
      if (S.drag.moved) { showHover(null); band(S.drag.x0, mx); return; }
    }
    showHover(hit(mx, my), mx, my);
  };
  svg.onpointerleave = () => { if (!S.drag) showHover(null); };
  svg.onpointerup = e => {
    const [mx, my] = xy(e), dr = S.drag; S.drag = null;
    if (!dr || !G) return;
    if (dr.moved) {
      const a = Math.min(dr.x0, mx), b = Math.max(dr.x0, mx);
      const i0 = Math.max(0, Math.ceil((a - M.l) / G.pw * (N - 1))), i1 = Math.min(N - 1, Math.floor((b - M.l) / G.pw * (N - 1)));
      const Ts = dr.row != null ? [dr.row] : targets(), mode = e.altKey ? "remove" : "add";
      if (i0 <= i1 && Ts.length) {
        Ts.forEach(T => { const c = curve(T), inR = i => i >= i0 && i <= i1;
          const missing = Array.from({length: i1 - i0 + 1}, (_, j) => i0 + j).filter(i => !c.sel.includes(i));
          setSel(T, mode === "add" ? [...c.sel, ...missing] : c.sel.filter(i => !inR(i))); });
        send({ op: "range", Ts, i0, i1, mode });
      }
      draw();
      return;
    }
    const h = hit(mx, my);
    if (!h) return;
    const c = curve(h.T), has = c.sel.includes(h.i);
    if (e.shiftKey) {
      setSel(h.T, [...c.sel, h.i]); send({ op: "add_run", T: h.T, i: h.i });
    } else if (e.altKey) {
      if (has) { const j = c.sel.indexOf(h.i); setSel(h.T, c.sel.filter((_, q) => q !== j)); send({ op: "remove_run", T: h.T, i: h.i }); }
    } else {
      setSel(h.T, has ? c.sel.filter(i => i !== h.i) : [...c.sel, h.i]);
      send({ op: "toggle_sample", T: h.T, i: h.i });
    }
    draw(); showHover(h, mx, my);
  };

  draw();
  if (S.ro) S.ro.disconnect();
  let lastW = plot.clientWidth;
  S.ro = new ResizeObserver(() => { if (plot.clientWidth !== lastW) { lastW = plot.clientWidth; draw(); } });
  S.ro.observe(plot);
  return () => { if (S.ro) { S.ro.disconnect(); S.ro = null; } };
}
