"""Figures (Altair): correlation heatmaps, degradation curves and design maps.

Temperature is an ordered quantity, so it is drawn with one ordinal blue ramp, cold → hot, the same
ramp the design editor uses; light and dark surfaces get their own steps of it.
"""

import altair as alt
import numpy as np
import pandas as pd

RAMP = {"light": ["#86b6ef", "#2a78d6", "#0d366b"], "dark": ["#184f95", "#3987e5", "#cde2fb"]}
INK = {"light": {"text": "#191919", "muted": "#666666", "grid": "#e7e7e7", "fill": "#84b9f3"},
       "dark": {"text": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "fill": "#1757ac"}}


def _ramp(stops, v):
    v = min(1.0, max(0.0, float(v)))
    s = v * (len(stops) - 1)
    k = min(len(stops) - 2, int(np.floor(s)))
    f = s - k
    a = [int(stops[k][j:j + 2], 16) for j in (1, 3, 5)]
    b = [int(stops[k + 1][j:j + 2], 16) for j in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * f):02x}" for x, y in zip(a, b))


def temperature_colors(temps, mode="light"):
    """{T: hex} on the ordinal ramp over the range of `temps`."""
    lo, hi = min(temps), max(temps)
    return {T: _ramp(RAMP[mode], (T - lo) / (hi - lo) if hi > lo else 1.0) for T in temps}


def fmt_T(T):
    return f"{float(T):g} °C"


# ── correlation heatmaps ──────────────────────────────────────────────────────────────────────
# diverging blue ↔ red with a neutral grey midpoint, its own steps per surface
DIVERGING = {"light": ["#257de0", "#efefef", "#ec4647"], "dark": ["#338ced", "#383838", "#eb6263"]}


def correlation_heatmap(C, names, *, title, subtitle="", mode="light"):
    """One correlation matrix as an annotated heatmap, colour fixed on [−1, 1]."""
    ink = INK[mode]
    k = len(names)
    rows = [{"row": names[i], "col": names[j], "rho": float(C[i, j]) if np.isfinite(C[i, j])
             else None, "pair": f"ρ({names[i]}, {names[j]})", "i": i, "j": j}
            for i in range(k) for j in range(k)]
    df = pd.DataFrame(rows)
    df["label"] = df["rho"].map(lambda v: "nan" if v is None or pd.isna(v) else f"{v:.2f}")
    df["strong"] = df["rho"].abs() > 0.55
    x = alt.X("col:N", sort=list(names), title=None,
              axis=alt.Axis(orient="top", labelAngle=0, ticks=False, domain=False,
                            labelColor=ink["text"], labelFontSize=12))
    y = alt.Y("row:N", sort=list(names), title=None,
              axis=alt.Axis(ticks=False, domain=False, labelColor=ink["text"], labelFontSize=12))
    base = alt.Chart(df).encode(x=x, y=y)
    cells = base.mark_rect(stroke=ink["grid"] if mode == "light" else "#191919",
                           strokeWidth=2).encode(
        color=alt.Color("rho:Q", legend=None,
                        scale=alt.Scale(domain=[-1, 0, 1], range=DIVERGING[mode])),
        tooltip=[alt.Tooltip("pair:N", title="pair"), alt.Tooltip("rho:Q", title="ρ", format="+.3f")])
    text = base.mark_text(fontSize=11).encode(
        text="label:N",
        color=alt.condition("datum.strong", alt.value("#ffffff"), alt.value(ink["text"])))
    return (alt.layer(cells, text)
            .properties(height=max(220, 40 * k),
                        title=alt.TitleParams(title, subtitle=subtitle, anchor="start",
                                              color=ink["text"], subtitleColor=ink["muted"],
                                              fontSize=13, subtitleFontSize=11))
            .configure_view(strokeWidth=0))


# ── degradation curves ────────────────────────────────────────────────────────────────────────
def curves_chart(t, Y, temps, *, runs, storage=None, t_h=None, pred=None,
                 t_label="t", mode="light"):
    """Measured y(t) per temperature with the design's runs on top.

    temps: temperatures of the rows of Y (the included ones);
    runs: {(T, t, y): number of runs} plotted on the curves; storage: (T, y on t) of the storage
    temperature; pred: (t_pred, y_pred) for the prediction point; t_h: end of the study (rule)."""
    ink = INK[mode]
    colors = temperature_colors(list(temps), mode)
    inc = pd.DataFrame([{"t": float(ti), "y": float(Y[k, j]), "T": float(T),
                         "temperature": fmt_T(T)}
                        for k, T in enumerate(temps) for j, ti in enumerate(t)])
    dom = [fmt_T(T) for T in temps]
    tscale = alt.Scale(domain=dom, range=[colors[T] for T in temps])
    color = alt.Color("temperature:N", sort=dom, title="Temperature", scale=tscale)
    x = alt.X("t:Q", title=t_label, scale=alt.Scale(domain=[0, float(t[-1])], nice=False))
    y = alt.Y("y:Q", title="measured y(t)", scale=alt.Scale(zero=False))
    layers = []
    layers.append(alt.Chart(inc).mark_line(strokeWidth=2).encode(x=x, y=y, color=color))
    if storage is not None:
        Ts, ys = storage
        sto = pd.DataFrame({"t": t, "y": ys, "label": f"storage {fmt_T(Ts)}"})
        layers.append(alt.Chart(sto).mark_line(strokeDash=[2, 3], strokeWidth=2,
                                               color=ink["text"])
                      .encode(x=x, y=y, tooltip=["label:N"]))
    if runs:
        pts = pd.DataFrame([{"t": ti, "y": yv, "temperature": fmt_T(T), "runs": k}
                            for (T, ti, yv), k in runs.items()])
        if len(pts):
            layers.append(alt.Chart(pts).mark_circle(opacity=1, stroke=ink["text"] if mode == "dark"
                                                     else "white", strokeWidth=1.5)
                          .encode(x=x, y=y, color=color,
                                  size=alt.Size("runs:Q", title="runs",
                                                scale=alt.Scale(range=[50, 300], domainMin=1,
                                                                zero=False),
                                                legend=alt.Legend(format="d", tickMinStep=1)),
                                  tooltip=["temperature:N", alt.Tooltip("t:Q", format=".3g"),
                                           alt.Tooltip("y:Q", format=".4g"), "runs:Q"]))
    if t_h is not None and t_h < t[-1]:
        layers.append(alt.Chart(pd.DataFrame({"t": [t_h], "label": ["end of study"]}))
                      .mark_rule(color=ink["grid"], strokeWidth=2).encode(x="t:Q"))
    if pred is not None:
        layers.append(alt.Chart(pd.DataFrame({"t": [pred[0]], "y": [pred[1]],
                                              "what": ["prediction"]}))
                      .mark_point(shape="diamond", size=140, filled=True, color=ink["text"])
                      .encode(x="t:Q", y="y:Q", tooltip=["what:N",
                                                         alt.Tooltip("t:Q", format=".3g"),
                                                         alt.Tooltip("y:Q", format=".4g")]))
    # hover: vertical rule + values of every included curve at the nearest time
    hover = alt.selection_point(fields=["t"], nearest=True, on="pointerover", empty=False,
                                clear="pointerout")
    wide = inc.pivot_table(index="t", columns="temperature", values="y").reset_index()
    tips = [alt.Tooltip("t:Q", format=".3g")] + [alt.Tooltip(f"{c}:Q", format=".4g") for c in dom]
    layers.append(alt.Chart(wide).mark_rule(color=ink["muted"])
                  .encode(x="t:Q", opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
                          tooltip=tips).add_params(hover))
    layers.append(alt.Chart(inc).mark_point(filled=True, size=40)
                  .encode(x=x, y=y, color=color,
                          opacity=alt.condition(hover, alt.value(1), alt.value(0)))
                  .transform_filter(hover))
    return alt.layer(*layers).properties(height=420).resolve_scale(color="shared")


# ── design maps ───────────────────────────────────────────────────────────────────────────────
def design_map(rows, *, t_h, t_label="t", mode="light", columns=3):
    """Small multiples of designs: temperature vs sampling time, bubble area ∝ number of runs
    (one run = the smallest bubble, replicated points labelled). rows: dicts with design, T, t,
    runs."""
    ink = INK[mode]
    df = pd.DataFrame(rows)
    Tlo, Thi = float(df["T"].min()), float(df["T"].max())
    pad = max(2.5, 0.08 * (Thi - Tlo))
    x = alt.X("t:Q", title=t_label, scale=alt.Scale(domain=[-0.04 * t_h, 1.04 * t_h], nice=False))
    y = alt.Y("T:Q", title="temperature [°C]", scale=alt.Scale(domain=[Tlo - pad, Thi + pad]))
    tip = ["design:N", alt.Tooltip("T:Q", title="T [°C]"), alt.Tooltip("t:Q", format=".3g"),
           "runs:Q"]
    base = alt.Chart().encode(x=x, y=y, tooltip=tip)
    top = max(2, int(df["runs"].max()))
    bubbles = base.mark_circle(color=ink["fill"], opacity=1, stroke=ink["text"],
                               strokeWidth=0.5).encode(
        size=alt.Size("runs:Q", legend=None,
                      scale=alt.Scale(domain=[1, top], range=[70, min(1100, 70 + 90 * (top - 1))])))
    # numbers only on replicated points: a bare bubble is one run
    labels = (base.mark_text(color=ink["text"], fontSize=10, fontWeight=600)
              .encode(text="runs:Q").transform_filter("datum.runs > 1"))
    return (alt.layer(bubbles, labels, data=df).properties(width=230, height=190)
            .facet(facet=alt.Facet("design:N", title=None,
                                   sort=list(dict.fromkeys(df["design"]))), columns=columns))


# ── local sensitivity analysis ────────────────────────────────────────────────────────────────
# one-hue sequential ramp for shares in [0, 1]: near zero recedes towards the surface
SEQUENTIAL = {"light": ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"],
              "dark": ["#0e3d7e", "#1b64be", "#519ced", "#cce3fd"]}
BASELINE = {"light": "#c2c2c2", "dark": "#474747"}
BAR = {"light": "#257de0", "dark": "#338ced"}


def _thin(n, n_max):
    """Indices of at most ~n_max of n points, first and last kept."""
    step = max(1, (n - 1) // max(1, n_max - 1))
    return np.unique(np.r_[np.arange(0, n, step), n - 1])


def sensitivity_panels(t, E, temps, names, *, storage=None, runs=None, y_title, t_label="t",
                       t_h=None, shared=True, mode="light", columns=3, width=194, height=150,
                       n_max=121):
    """Small multiples of the effects e_j(t; T), one panel per parameter (column of E), one line
    per temperature, sized to fit the main column (legends on top).

    E: (len(temps) [+1], nt, P), the last row being the storage curve when `storage` (its
    temperature) is given; drawn dotted in the text ink, with its own legend entry. runs:
    [(T, t, n_runs, effects (P,))], dots on the curves. shared: one y-scale for every panel, so the
    panels compare."""
    ink = INK[mode]
    colors = temperature_colors(list(temps), mode) if temps else {}
    dom = [fmt_T(T) for T in temps]
    sto = f"storage {fmt_T(storage)}" if storage is not None else None
    keep = _thin(len(t), n_max)
    tk = np.asarray(t, float)[keep]
    rows = []
    for j, name in enumerate(names):
        rows.append({"kind": "zero", "parameter": name, "t": 0.0, "e": 0.0})
        if t_h is not None and t_h < t[-1]:
            rows.append({"kind": "end", "parameter": name, "t": float(t_h), "e": 0.0})
        for k, T in enumerate(temps):
            rows += [{"kind": "line", "parameter": name, "temperature": fmt_T(T), "t": float(ti),
                      "e": float(v)} for ti, v in zip(tk, E[k, keep, j])]
        if storage is not None:
            rows += [{"kind": "storage", "parameter": name, "t": float(ti), "e": float(v),
                      "temperature": sto}
                     for ti, v in zip(tk, E[-1, keep, j])]
        for (T, ti, n_runs, eff) in runs or []:
            rows.append({"kind": "run", "parameter": name, "temperature": fmt_T(T),
                         "t": float(ti), "e": float(eff[j]), "runs": int(n_runs)})
        # one row per time with every temperature's effect: the hover rule's tooltip (columns
        # c0, c1, … rather than temperature labels, which may contain a dot)
        for i, ti in zip(keep, tk):
            row = {"kind": "wide", "parameter": name, "t": float(ti)}
            row.update({f"c{k}": float(E[k, i, j]) for k in range(len(temps))})
            if storage is not None:
                row["cs"] = float(E[-1, i, j])
            rows.append(row)
    df = pd.DataFrame(rows)
    x = alt.X("t:Q", title=t_label, scale=alt.Scale(domain=[0, float(t[-1])], nice=False))
    y = alt.Y("e:Q", title=y_title, axis=alt.Axis(format=".3~g"))
    cdom = dom + ([sto] if sto else [])
    color = alt.Color("temperature:N", sort=cdom, title="Temperature",
                      scale=alt.Scale(domain=cdom, range=[colors[T] for T in temps]
                                      + ([ink["text"]] if sto else [])))
    is_ = lambda kind: alt.datum.kind == kind                       # noqa: E731
    layers = [alt.Chart().mark_rule(color=BASELINE[mode], strokeWidth=1)
              .encode(y="e:Q").transform_filter(is_("zero"))]
    if "end" in set(df["kind"]):
        layers.append(alt.Chart().mark_rule(color=ink["grid"], strokeWidth=2)
                      .encode(x="t:Q").transform_filter(is_("end")))
    layers.append(alt.Chart().mark_line(strokeWidth=2).encode(x=x, y=y, color=color)
                  .transform_filter(is_("line")))
    if storage is not None:
        layers.append(alt.Chart().mark_line(strokeDash=[2, 3], strokeWidth=2)
                      .encode(x=x, y=y, color=color).transform_filter(is_("storage")))
    if runs:
        replicated = max(n for _, _, n, _ in runs) > 1
        layers.append(alt.Chart().mark_circle(opacity=1, strokeWidth=1.5,
                                              stroke=ink["text"] if mode == "dark" else "white")
                      .encode(x=x, y=y, color=color,
                              size=alt.Size("runs:Q", title="replicates",
                                            scale=alt.Scale(range=[36, 160], domainMin=1,
                                                            zero=False),
                                            legend=alt.Legend(format="d", tickMinStep=1)
                                            if replicated else None),
                              tooltip=["parameter:N", "temperature:N",
                                       alt.Tooltip("t:Q", format=".3g"),
                                       alt.Tooltip("e:Q", title="effect", format=".3g"), "runs:Q"])
                      .transform_filter(is_("run")))
    hover = alt.selection_point(fields=["t"], nearest=True, on="pointerover", empty=False,
                                clear="pointerout")
    tips = ([alt.Tooltip("parameter:N"), alt.Tooltip("t:Q", format=".3g")]
            + [alt.Tooltip(f"c{k}:Q", title=dom[k], format=".3g") for k in range(len(temps))]
            + ([alt.Tooltip("cs:Q", title=sto, format=".3g")] if sto else []))
    layers.append(alt.Chart().mark_rule(color=ink["muted"])
                  .encode(x="t:Q", opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
                          tooltip=tips)
                  .add_params(hover).transform_filter(is_("wide")))
    layers.append(alt.Chart().mark_point(filled=True, size=40)
                  .encode(x=x, y=y, color=color,
                          opacity=alt.condition(hover, alt.value(1), alt.value(0)))
                  .transform_filter(is_("line")).transform_filter(hover))
    chart = (alt.layer(*layers, data=df).properties(width=width, height=height)
             .facet(facet=alt.Facet("parameter:N", sort=list(names), title=None,
                                    header=alt.Header(labelColor=ink["text"], labelFontSize=13,
                                                      labelFontWeight="bold", labelAnchor="start")),
                    columns=columns, spacing=12))
    return (chart.resolve_scale(y="shared" if shared else "independent")
            .configure_legend(orient="top", direction="horizontal", titleOrient="left",
                              labelColor=ink["text"], titleColor=ink["text"]))


def dominance_heatmap(edges, Pi, labels, names, *, t_label="t", what="share", mode="light",
                      columns=2, width=280):
    """Which parameter dominates when: Pi (len(labels), nbins, P) shares in [0, 1] on the time bins
    [edges[b], edges[b+1]], one panel per temperature (labels), parameters as rows. Undefined
    shares (NaN: no parameter has any effect yet) are left blank. Cells are stroked in their own
    colour, so adjacent bins do not show hairline seams."""
    ink = INK[mode]
    rows = [{"temperature": lab, "parameter": names[j], "t0": float(edges[b]),
             "t1": float(edges[b + 1]), "share": float(Pi[k, b, j])}
            for k, lab in enumerate(labels) for b in range(Pi.shape[1]) for j in range(len(names))
            if np.isfinite(Pi[k, b, j])]
    df = pd.DataFrame(rows, columns=["temperature", "parameter", "t0", "t1", "share"])
    x = alt.X("t0:Q", title=t_label,
              scale=alt.Scale(domain=[float(edges[0]), float(edges[-1])], nice=False))
    scale = alt.Scale(domain=[0, 1], range=SEQUENTIAL[mode])
    cells = alt.Chart().mark_rect(strokeWidth=0.6).encode(
        x=x, x2="t1:Q",
        y=alt.Y("parameter:N", sort=list(names), title=None,
                axis=alt.Axis(ticks=False, domain=False, labelColor=ink["text"],
                              labelFontSize=12)),
        color=alt.Color("share:Q", title=what, scale=scale,
                        legend=alt.Legend(format=".0%", gradientLength=160)),
        stroke=alt.Stroke("share:Q", scale=scale, legend=None),
        tooltip=["temperature:N", "parameter:N",
                 alt.Tooltip("t0:Q", title="from t", format=".3g"),
                 alt.Tooltip("t1:Q", title="to t", format=".3g"),
                 alt.Tooltip("share:Q", title=what, format=".1%")])
    return (alt.layer(cells, data=df).properties(width=width, height=max(90, 24 * len(names)))
            .facet(facet=alt.Facet("temperature:N", sort=list(labels), title=None,
                                   header=alt.Header(labelColor=ink["text"], labelFontSize=12,
                                                     labelFontWeight="bold", labelAnchor="start")),
                   columns=columns, spacing=12)
            .configure_view(strokeWidth=0)
            .configure_legend(orient="top", titleOrient="left", labelColor=ink["muted"],
                              titleColor=ink["text"]))


def ranked_bars(names, values, *, title, subtitle="", fmt=".1%", signed=False,
                sign_labels=("negative", "positive"), mode="light"):
    """Ranked horizontal bars, largest first, the value at the tip. One hue; signed: bars of |v|,
    ranked by magnitude, labelled with the signed value and coloured by sign (the two poles of the
    diverging pair, named by sign_labels)."""
    ink = INK[mode]
    v = np.array([float(x) for x in values])
    df = pd.DataFrame({"parameter": list(names), "value": v, "size": np.abs(v) if signed else v,
                       "sign": np.where(v < 0, sign_labels[0], sign_labels[1])})
    df = df[np.isfinite(df["size"])].sort_values("size", ascending=False)
    order = list(df["parameter"])
    top = float(df["size"].max()) if len(df) else 0.0
    y = alt.Y("parameter:N", sort=order, title=None,
              axis=alt.Axis(ticks=False, domain=False, labelColor=ink["text"], labelFontSize=12))
    x = alt.X("size:Q", title=None,
              axis=alt.Axis(format=".3~g" if signed else fmt, grid=True, gridColor=ink["grid"],
                            labelColor=ink["muted"], tickCount=4),
              scale=alt.Scale(domain=[0, max(top * 1.25, 1e-300)], nice=False))
    base = alt.Chart(df).encode(y=y, x=x)
    color = (alt.Color("sign:N", title=None,
                       scale=alt.Scale(domain=list(sign_labels),
                                       range=[DIVERGING[mode][0], DIVERGING[mode][2]]),
                       legend=alt.Legend(orient="bottom", labelColor=ink["muted"]))
             if signed else alt.value(BAR[mode]))
    bars = base.mark_bar(size=18, cornerRadiusEnd=4).encode(
        color=color, tooltip=["parameter:N", alt.Tooltip("value:Q", format=fmt)])
    labels = base.mark_text(align="left", dx=5, color=ink["text"], fontSize=11).encode(
        text=alt.Text("value:Q", format=fmt))
    return (alt.layer(bars, labels)
            .properties(height=alt.Step(28),
                        title=alt.TitleParams(title, subtitle=subtitle, anchor="start",
                                              color=ink["text"], subtitleColor=ink["muted"],
                                              fontSize=13, subtitleFontSize=11))
            .configure_view(strokeWidth=0))
