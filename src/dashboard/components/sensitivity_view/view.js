// Sensitivity view: the current design on top (as in the design editor), one sensitivity measure of
// one parameter below, on the same time axis. The vertical slider picks the parameter, the
// horizontal one the measure (sensitivity function → … → percentage influence). Display only:
// every (measure, parameter) curve is in `data`, so sliders and hover never rerun the script.
const LIGHT = ["#86b6ef", "#2a78d6", "#0d366b"];   // ordinal blue, cold → hot (as the editor)
const DARK  = ["#184f95", "#3987e5", "#cde2fb"];
// parameter hues in fixed order (as the old share bars), stepped per surface
const CATEGORICAL = {
  light: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
  dark:  ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"] };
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
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw))), r = raw / p;
  const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * p, out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * step; v += step) out.push(+v.toFixed(12));
  return out;
}
const tick = v => v === 0 ? "0" : (Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3) ? v.toExponential(1) : `${+v.toPrecision(6)}`;
const val = v => v == null ? "–" : (Math.abs(v) >= 1e4 || (v !== 0 && Math.abs(v) < 1e-3)) ? v.toExponential(2) : `${+v.toPrecision(4)}`;

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".sv-root");
  if (!root || !data) return;
  const S = root.__s || (root.__s = { param: null, measure: null, shared: true, ro: null });
  const d = data, nt = d.t.length, unit = d.unit ? ` [${d.unit}]` : "";
  const P = d.params, Ms = d.measures;
  const usable = m => !m.why;
  if (!P.some(p => p.key === S.param)) S.param = P.length ? P[0].key : null;
  if (!Ms.some(m => m.id === S.measure && usable(m))) S.measure = (Ms.find(usable) || Ms[0]).id;

  const dark = isDark(root);
  const temps = d.temps, lo = Math.min(...temps), hi = Math.max(...temps);
  const colorOf = T => ramp(dark ? DARK : LIGHT, hi > lo ? (T - lo) / (hi - lo) : 1);
  // rows of every curve array: the included temperatures, then the storage temperature (dashed)
  const rows = temps.map(T => ({ T, label: fmtT(T), color: colorOf(T), dash: false }));
  if (d.storage != null) rows.push({ T: d.storage, label: `storage ${fmtT(d.storage)}`, color: "var(--fg)", dash: true });
  const pal = CATEGORICAL[dark ? "dark" : "light"];
  const pcolor = key => { const p = P.find(q => q.key === key); return pal[(p ? p.ci : 0) % pal.length]; };
  const B = d.bars, nb = B.edges.length - 1;

  root.innerHTML = `
    <div class="grid">
      <div class="cell"><svg class="top"></svg></div>
      <div class="legend"></div>
      <div class="cell"><svg class="bot"></svg></div>
      <div class="sl vs" role="slider" tabindex="0" aria-orientation="vertical" aria-label="Parameter"></div>
      <div class="cell"><svg class="bars"></svg></div>
      <div></div>
      <div class="hs"><div class="sl in" role="slider" tabindex="0" aria-orientation="horizontal" aria-label="Measure"></div></div>
      <div class="opts"><label><input type="checkbox" class="shared"> same y-scale for every parameter</label></div>
    </div>
    <div class="desc"></div>
    <div class="tip" hidden></div>`;
  const svgT = root.querySelector("svg.top"), svgB = root.querySelector("svg.bot"), svgC = root.querySelector("svg.bars");
  const vs = root.querySelector(".vs"), hs = root.querySelector(".hs .in"), tip = root.querySelector(".tip");
  const shared = root.querySelector(".shared");
  hs.style.cssText = "position:relative;height:100%;margin:0 14px 0 64px";

  // ── legend ───────────────────────────────────────────────────────────────────────────────
  root.querySelector(".legend").innerHTML =
    `<div class="row cap">Temperature</div>` +
    rows.map(r => `<div class="row"><i class="ln ${r.dash ? "dash" : ""}" style="--c:${r.color}"></i>${r.label}</div>`).join("") +
    (d.runs.length ? `<div class="row"><i class="dot"></i><span class="k">runs (size: replicates)</span></div>` : "") +
    (d.pred ? `<div class="row"><span style="width:18px;text-align:center">◆</span><span class="k">prediction target</span></div>` : "");

  // ── geometry ─────────────────────────────────────────────────────────────────────────────
  const M = { l: 64, r: 14 }, TOP = { t: 26, h: 190, b: 12 }, BOT = { t: 26, h: 200, b: 12 },
        BARS = { t: 30, row: 30, gap: 7, b: 38 };
  const barsH = () => rows.length * (BARS.row + BARS.gap) - BARS.gap;
  let G = null;
  const measure = () => Ms.find(m => m.id === S.measure);
  const param = () => P.find(p => p.key === S.param);

  const path = (ys, X, Y) => {           // polyline, broken at gaps (null)
    let s = "", pen = false;
    ys.forEach((y, i) => {
      if (y == null) { pen = false; return; }
      s += (pen ? "L" : "M") + `${X(d.t[i]).toFixed(1)},${Y(y).toFixed(1)}`; pen = true;
    });
    return s;
  };
  const span = arrs => {
    let a = Infinity, b = -Infinity;
    arrs.forEach(r => r.forEach(v => { if (v != null) { if (v < a) a = v; if (v > b) b = v; } }));
    return [a, b];
  };
  function frame(X, Y, top, ph, yt, fmtY, opt) {
    let s = "";
    yt.forEach(v => s += `<line x1="${M.l}" x2="${M.l + G.pw}" y1="${Y(v)}" y2="${Y(v)}" style="stroke:var(--faint)"/>
                          <text class="m" x="${M.l - 8}" y="${Y(v) + 4}" text-anchor="end">${fmtY(v)}</text>`);
    const base = top + ph;
    if (d.H > d.t_h * (1 + 1e-9)) {        // beyond the study window, as in the editor
      const x0 = X(d.t_h);
      s += `<rect x="${x0}" y="${top}" width="${M.l + G.pw - x0}" height="${ph}" style="fill:var(--faint)" opacity=".45"/>`;
      if (opt.labels) s += `<text class="m" x="${x0 + 6}" y="${top + 13}">beyond the study</text>`;
    }
    G.xt.forEach(v => {
      s += `<line x1="${X(v)}" x2="${X(v)}" y1="${base}" y2="${base + 4}" style="stroke:var(--muted)"/>`;
      if (opt.labels) s += `<text class="m" x="${X(v)}" y="${base + 17}" text-anchor="middle">${tick(v)}</text>`;
    });
    s += `<line x1="${M.l}" x2="${M.l + G.pw}" y1="${base}" y2="${base}" style="stroke:var(--muted)"/>`;
    if (opt.labels) s += `<text class="m" x="${M.l + G.pw}" y="${base + 32}" text-anchor="end">time t${unit}</text>`;
    s += `<text class="m" transform="translate(13 ${top + ph / 2}) rotate(-90)" text-anchor="middle">${opt.ytitle}</text>`;
    return s;
  }
  const rDot = n => 4.5 + 1.3 * Math.min(n - 1, 6);

  // ── top: the design ──────────────────────────────────────────────────────────────────────
  function drawTop() {
    const ys = d.y.flat().concat(d.pred ? [d.pred.y] : []);
    let [a, b] = span([ys]); a = Math.min(a, d.L0); b = Math.max(b, d.C0);
    const pad = 0.05 * (b - a || 1); a -= pad; b += pad;
    const X = G.X, Y = y => TOP.t + (b - y) / (b - a) * TOP.h;
    G.Yt = Y;
    let s = `<text class="ttl" x="${M.l}" y="15">Current design</text>
             <text class="sub" x="${M.l + 104}" y="15">measured y(t) at the sidebar's parameters, runs on the curves</text>`;
    s += frame(X, Y, TOP.t, TOP.h, niceTicks(a, b, 4), tick, { labels: false, ytitle: "y(t)" });
    [[d.C0, "C₀"], [d.L0, "L₀"]].forEach(([v, name]) =>
      s += `<line x1="${M.l}" x2="${M.l + G.pw}" y1="${Y(v)}" y2="${Y(v)}" style="stroke:var(--muted)" stroke-dasharray="4 3" opacity=".7"/>
            <text class="m" x="${M.l + G.pw - 4}" y="${Y(v) - 4}" text-anchor="end">${name}</text>`);
    rows.forEach((r, k) => s += `<path d="${path(d.y[k], X, Y)}" fill="none" stroke="${r.color}" stroke-width="2" ${r.dash ? 'stroke-dasharray="6 4"' : ""}/>`);
    d.runs.forEach(u => {
      const x = X(u.t), y = Y(u.y), rr = rDot(u.n);
      s += `<circle cx="${x}" cy="${y}" r="${rr}" fill="${colorOf(u.T)}" style="stroke:var(--bg)" stroke-width="1.5"/>`;
      if (u.n > 1) s += `<text class="cnt" x="${x + rr + 2}" y="${y - rr + 2}">×${u.n}</text>`;
    });
    if (d.pred) {
      const px = X(d.pred.t), py = Y(d.pred.y);
      s += `<path d="M${px},${py - 7}L${px + 7},${py}L${px},${py + 7}L${px - 7},${py}Z" style="fill:var(--fg);stroke:var(--bg)" stroke-width="1.5"><title>prediction target: ŷ = ${val(d.pred.y)} at t = ${val(d.pred.t)}, ${fmtT(d.pred.T)}</title></path>`;
    }
    s += `<g class="hov"></g>`;
    svgT.setAttribute("width", G.W); svgT.setAttribute("height", TOP.t + TOP.h + TOP.b); svgT.innerHTML = s;
  }

  // ── bottom: one measure of one parameter ─────────────────────────────────────────────────
  function drawBottom() {
    const m = measure(), p = param(), X = G.X;
    const cur = p && m.curves[p.key], bound = m.bound;
    let a, b;
    if (m.percent) { a = 0; b = 100; }
    else {
      const pool = S.shared ? Object.values(m.curves).flat() : (cur || []);
      [a, b] = span(pool.concat(bound || []));
      if (!isFinite(a)) { a = -1; b = 1; }
      a = Math.min(a, 0); b = Math.max(b, 0);
      const pad = 0.06 * (b - a || 1); a -= pad; b += pad;
    }
    const Y = y => BOT.t + (b - y) / (b - a) * BOT.h;
    G.Yb = Y;
    const title = p ? m.titles[p.key] || m.label : m.label;
    let s = `<text class="ttl" x="${M.l}" y="15">${title}</text>`;
    s += frame(X, Y, BOT.t, BOT.h, m.percent ? [0, 25, 50, 75, 100] : niceTicks(a, b, 4),
               m.percent ? v => `${v}%` : tick, { labels: false, ytitle: m.axis });
    if (!m.percent) s += `<line x1="${M.l}" x2="${M.l + G.pw}" y1="${Y(0)}" y2="${Y(0)}" style="stroke:var(--muted)" opacity=".6"/>`;
    const msg = m.why || (p && m.missing[p.key]) || (!p ? "No parameter to show." : null);
    if (msg) {
      s += `<text class="msg" x="${M.l + G.pw / 2}" y="${BOT.t + BOT.h / 2}" text-anchor="middle">${msg}</text>`;
    } else {
      if (bound) rows.forEach((r, k) => s += `<path d="${path(bound[k], X, Y)}" fill="none" stroke="${r.color}" stroke-width="1.25" stroke-dasharray="2 3" opacity=".75"/>`);
      rows.forEach((r, k) => s += `<path d="${path(cur[k], X, Y)}" fill="none" stroke="${r.color}" stroke-width="2" ${r.dash ? 'stroke-dasharray="6 4"' : ""}/>`);
      const rv = m.runs[p.key] || [];
      d.runs.forEach((u, i) => {
        if (rv[i] == null) return;
        const x = X(u.t), y = Y(rv[i]);
        s += `<circle cx="${x}" cy="${y}" r="${rDot(u.n)}" fill="${colorOf(u.T)}" style="stroke:var(--bg)" stroke-width="1.5"/>`;
      });
    }
    s += `<g class="hov"></g>`;
    svgB.setAttribute("width", G.W); svgB.setAttribute("height", BOT.t + BOT.h + BOT.b); svgB.innerHTML = s;
    root.querySelector(".desc").innerHTML = m.desc + (bound && !msg ? " Dotted: the SD √V of the prediction, which bounds every effect." : "");
  }

  // ── third panel: the composition of the influences, one 100%-stacked strip per temperature ──
  const cumBars = () => S.measure === "cum";
  function drawBars() {
    const X = G.X, Pi = cumBars() ? B.cum : B.point, sel = B.keys.includes(S.param) ? S.param : null;
    const name = k => P.find(p => p.key === k).name;
    let s = `<text class="ttl" x="${M.l}" y="15">Composition of the influences ${cumBars() ? "over [0, t]" : "at each time"}</text>`;
    const sub = `100%-stacked, one strip per temperature${sel ? `; highlighted: ${name(sel)}` : ""}`;
    s += `<text class="sub" x="${M.l + G.pw}" y="15" text-anchor="end">${sub}</text>`;
    const ph = barsH();
    s += frame(X, () => 0, BARS.t, ph, [], tick, { labels: true, ytitle: "" });
    rows.forEach((r, k) => {
      const y0 = BARS.t + k * (BARS.row + BARS.gap);
      const lab = r.dash ? `<tspan x="${M.l - 8}" dy="-0.2em">storage</tspan><tspan x="${M.l - 8}" dy="1.15em">${fmtT(r.T)}</tspan>` : r.label;
      s += `<text class="m" x="${M.l - 8}" y="${y0 + BARS.row / 2 + 4}" text-anchor="end">${lab}</text>`;
      for (let b = 0; b < nb; b++) {
        const sh = Pi[k][b];
        if (!sh || sh.some(v => v == null)) continue;
        const pad = 0.1 * (B.edges[b + 1] - B.edges[b]);
        const xa = X(B.edges[b] + pad), w = Math.max(0.5, X(B.edges[b + 1] - pad) - xa);
        let acc = 0;
        sh.forEach((v, j) => {
          const hgt = v / 100 * BARS.row, key = B.keys[j];
          if (hgt > 0) s += `<rect x="${xa}" y="${y0 + BARS.row - (acc + v) / 100 * BARS.row}" width="${w}" height="${hgt}" fill="${pcolor(key)}"
                               style="stroke:var(--bg)" stroke-width=".6" opacity="${sel && key !== sel ? .5 : 1}"/>`;
          acc += v;
        });
      }
    });
    s += `<g class="hov"></g>`;
    svgC.setAttribute("width", G.W); svgC.setAttribute("height", BARS.t + ph + BARS.b); svgC.innerHTML = s;
  }
  const drawLower = () => { drawBottom(); drawBars(); };

  // ── sliders ──────────────────────────────────────────────────────────────────────────────
  // one stop per item; the thumb sits on the selected one; click, drag or arrow keys move it,
  // skipping disabled stops
  function slider(el, items, vertical, cap) {
    const n = items.length, pos = i => n === 1 ? 50 : 100 * i / (n - 1);
    const len = vertical ? BOT.h - 24 : null;
    el.innerHTML = `<div class="cap">${cap}</div><div class="track"></div>` +
      items.map((it, i) => `<div class="stop ${i === 0 ? "first" : ""} ${i === n - 1 ? "last" : ""} ${it.off ? "off" : ""}"
                                 data-i="${i}" title="${it.tip || ""}">${it.html || it.label}</div>`).join("") + `<div class="thumb"></div>`;
    const track = el.querySelector(".track"), thumb = el.querySelector(".thumb");
    const off = vertical ? BOT.t + 12 : 0;            // vertical: aligned with the plot area
    if (vertical) {
      el.style.height = `${BOT.t + BOT.h + BOT.b}px`;
      track.style.top = `${off}px`; track.style.height = `${len}px`;
    } else { track.style.left = "0"; track.style.right = "0"; }
    const place = (node, i) => { if (vertical) node.style.top = `${off + pos(i) / 100 * len}px`; else node.style.left = `${pos(i)}%`; };
    el.querySelectorAll(".stop").forEach(s => place(s, +s.dataset.i));
    const update = () => {
      const i = items.findIndex(it => it.on());
      el.querySelectorAll(".stop").forEach(s => s.classList.toggle("on", +s.dataset.i === i));
      place(thumb, Math.max(0, i));
      el.setAttribute("aria-valuemin", 0); el.setAttribute("aria-valuemax", n - 1);
      el.setAttribute("aria-valuenow", i); el.setAttribute("aria-valuetext", i >= 0 ? items[i].label : "");
    };
    const pick = i => { if (i >= 0 && i < n && !items[i].off) { items[i].pick(); update(); drawLower(); } };
    const nearest = e => {
      const r = el.getBoundingClientRect();
      const f = vertical ? (e.clientY - r.top - off) / len : (e.clientX - r.left) / r.width;
      let best = -1, bd = Infinity;
      items.forEach((it, i) => { const dd = Math.abs(f - pos(i) / 100); if (!it.off && dd < bd) { bd = dd; best = i; } });
      return best;
    };
    el.onpointerdown = e => { el.setPointerCapture(e.pointerId); el.__drag = true; pick(nearest(e)); el.focus(); e.preventDefault(); };
    el.onpointermove = e => { if (el.__drag) { const i = nearest(e); if (!items[i]?.on()) pick(i); } };
    el.onpointerup = el.onpointercancel = () => { el.__drag = false; };
    el.onkeydown = e => {
      const i = items.findIndex(it => it.on()), step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
      let j = e.key === "Home" ? -1 : e.key === "End" ? n : i;
      const dir = step || (e.key === "Home" ? 1 : e.key === "End" ? -1 : 0);
      if (!dir) return;
      e.preventDefault();
      for (j += dir; j >= 0 && j < n; j += dir) if (!items[j].off) { pick(j); break; }
    };
    update();
  }

  // ── hover: one time, both panels ─────────────────────────────────────────────────────────
  function hover(e) {
    if (!G) return;
    const svg = e.currentTarget, r = svg.getBoundingClientRect(), mx = e.clientX - r.left;
    if (mx < M.l || mx > M.l + G.pw) return unhover();
    const i = Math.max(0, Math.min(nt - 1, Math.round((mx - M.l) / G.pw * (nt - 1))));
    const x = G.X(d.t[i]), m = measure(), p = param(), cur = p && !m.why ? m.curves[p.key] : null;
    const mark = (g, top, h, Y, arr) => {
      let s = `<line x1="${x}" x2="${x}" y1="${top}" y2="${top + h}" style="stroke:var(--muted)" opacity=".6"/>`;
      if (arr) rows.forEach((rw, k) => { const v = arr[k][i]; if (v != null) s += `<circle cx="${x}" cy="${Y(v)}" r="3.5" fill="${rw.color}" style="stroke:var(--bg)" stroke-width="1"/>`; });
      g.innerHTML = s;
    };
    mark(svgT.querySelector(".hov"), TOP.t, TOP.h, G.Yt, d.y);
    mark(svgB.querySelector(".hov"), BOT.t, BOT.h, G.Yb, cur);
    mark(svgC.querySelector(".hov"), BARS.t, barsH(), null, null);
    if (svg === svgC) return barTip(e, d.t[i]);
    const unitM = m.percent ? "%" : "";
    tip.innerHTML = `<b>t = ${val(d.t[i])}${d.unit ? " " + d.unit : ""}</b>
      <table><tr><th></th><th>y</th><th>${cur ? m.shorts[p.key] : ""}</th></tr>` +
      rows.map((rw, k) => `<tr><td><i class="sw" style="--c:${rw.color}"></i>${rw.label}</td><td>${val(d.y[k][i])}</td>
                           <td>${cur ? (cur[k][i] == null ? "–" : (m.percent ? cur[k][i].toFixed(1) : val(cur[k][i])) + unitM) : ""}</td></tr>`).join("") +
      `</table>`;
    tip.hidden = false;
    const rr = root.getBoundingClientRect(), px = e.clientX - rr.left, py = e.clientY - rr.top;
    const tw = tip.offsetWidth;
    tip.style.left = `${px + 16 + tw > rr.width ? px - tw - 16 : px + 16}px`;
    tip.style.top = `${Math.max(0, py - 20)}px`;
  }
  // over the bars: the composition of the strip under the pointer, in the bin of the pointer
  function barTip(e, t) {
    const r = svgC.getBoundingClientRect(), my = e.clientY - r.top;
    const k = Math.floor((my - BARS.t + BARS.gap / 2) / (BARS.row + BARS.gap));
    let b = B.edges.findIndex((x, j) => j < nb && t >= x && t <= B.edges[j + 1]);
    if (k < 0 || k >= rows.length || b < 0) { tip.hidden = true; return; }
    const sh = (cumBars() ? B.cum : B.point)[k][b], rw = rows[k];
    const when = cumBars() ? `over [0, ${val(B.edges[b + 1])}]` : `t ∈ [${val(B.edges[b])}, ${val(B.edges[b + 1])}]`;
    tip.innerHTML = `<b>${rw.label}</b> <span class="k">· influence ${when}</span><table>` +
      (sh && !sh.some(v => v == null)
        ? B.keys.map((key, j) => ({ key, v: sh[j] })).sort((a, c) => c.v - a.v).map(({ key, v }) =>
            `<tr><td><i class="sw sqr" style="--c:${pcolor(key)}"></i>${P.find(p => p.key === key).name}</td><td>${v.toFixed(1)}%</td></tr>`).join("")
        : `<tr><td class="k">no parameter has any effect yet</td></tr>`) + `</table>`;
    tip.hidden = false;
    const rr = root.getBoundingClientRect(), px = e.clientX - rr.left, py = e.clientY - rr.top, tw = tip.offsetWidth;
    tip.style.left = `${px + 16 + tw > rr.width ? px - tw - 16 : px + 16}px`;
    tip.style.top = `${Math.max(0, py - 20)}px`;
  }
  function unhover() {
    tip.hidden = true;
    root.querySelectorAll(".hov").forEach(g => g.innerHTML = "");
  }
  [svgT, svgB, svgC].forEach(s => { s.onpointermove = hover; s.onpointerleave = unhover; });

  shared.checked = S.shared;
  shared.onchange = () => { S.shared = shared.checked; drawBottom(); };

  function draw() {
    const cell = svgT.parentElement, W = Math.max(380, cell.clientWidth || 800), pw = W - M.l - M.r;
    G = { W, pw, X: t => M.l + t / d.H * pw, xt: niceTicks(0, d.H, Math.max(3, Math.round(pw / 90))) };
    drawTop(); drawBottom(); drawBars();
  }
  slider(vs, P.map(p => ({ label: p.name, html: `<i class="sq" style="--c:${pal[p.ci % pal.length]}"></i>${p.name}`, on: () => S.param === p.key, pick: () => { S.param = p.key; } })), true, "Parameter");
  slider(hs, Ms.map(m => ({ label: m.label, off: !!m.why, tip: m.why || m.desc.replace(/<[^>]+>/g, ""),
                            on: () => S.measure === m.id, pick: () => { S.measure = m.id; } })), false, "Measure");
  draw();

  if (S.ro) S.ro.disconnect();
  let lastW = svgT.parentElement.clientWidth;
  S.ro = new ResizeObserver(() => { const w = svgT.parentElement.clientWidth; if (w !== lastW) { lastW = w; draw(); } });
  S.ro.observe(svgT.parentElement);
  return () => { if (S.ro) { S.ro.disconnect(); S.ro = null; } };
}
