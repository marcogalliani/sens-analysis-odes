"""Figures (Altair): correlation heatmaps, design maps, sensitivity panels, share bars.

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
BASELINE = {"light": "#c2c2c2", "dark": "#474747"}
# categorical hues in fixed order (one per parameter), each stepped for its surface; validated
# for adjacent pairs (stacked bars) in both modes
CATEGORICAL = {"light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                         "#6a4ce2", "#ec4647"],
               "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23",
                        "#9887ef", "#eb6263"]}
SURFACE = {"light": "#ffffff", "dark": "#0e1117"}      # Streamlit's page background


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


def share_bars(edges, Pi, labels, names, colors, *, t_label="t", what="share", mode="light",
               columns=2, width=320):
    """Compositional bars of which parameter dominates when: Pi (len(labels), nbins, P) shares
    adding up to 1 on the time bins [edges[b], edges[b+1]], one 100%-stacked bar per bin, one panel
    per temperature (labels). colors: {parameter name: hex}, fixed per parameter (never by rank).
    Undefined shares (NaN: no parameter has any effect yet) leave the bin empty. Bars are separated
    by a gap and segments by a hairline of the surface colour."""
    ink = INK[mode]
    pad = 0.1 * np.diff(edges)
    rows = []
    for k, lab in enumerate(labels):
        for b in range(Pi.shape[1]):
            if not np.isfinite(Pi[k, b]).all():
                continue
            top = np.cumsum(Pi[k, b])                    # stacked in the fixed parameter order
            rows += [{"temperature": lab, "parameter": names[j],
                      "t0": float(edges[b] + pad[b]), "t1": float(edges[b + 1] - pad[b]),
                      "from": float(edges[b]), "to": float(edges[b + 1]),
                      "y0": float(top[j] - Pi[k, b, j]), "y1": float(top[j]),
                      "share": float(Pi[k, b, j])} for j in range(len(names))]
    df = pd.DataFrame(rows, columns=["temperature", "parameter", "t0", "t1", "from", "to", "y0",
                                     "y1", "share"])
    x = alt.X("t0:Q", title=t_label,
              scale=alt.Scale(domain=[float(edges[0]), float(edges[-1])], nice=False),
              axis=alt.Axis(labelColor=ink["muted"], titleColor=ink["muted"], grid=False))
    y = alt.Y("y0:Q", title=what, scale=alt.Scale(domain=[0, 1], nice=False),
              axis=alt.Axis(format=".0%", tickCount=4, grid=True, gridColor=ink["grid"],
                            labelColor=ink["muted"], titleColor=ink["muted"]))
    bars = alt.Chart().mark_rect(stroke=SURFACE[mode], strokeWidth=0.75).encode(
        x=x, x2="t1:Q", y=y, y2="y1:Q",
        color=alt.Color("parameter:N", sort=list(names), title="Parameter",
                        scale=alt.Scale(domain=list(names), range=[colors[n] for n in names])),
        tooltip=["temperature:N", "parameter:N",
                 alt.Tooltip("from:Q", title="from t", format=".3g"),
                 alt.Tooltip("to:Q", title="to t", format=".3g"),
                 alt.Tooltip("share:Q", title=what, format=".1%")])
    return (alt.layer(bars, data=df).properties(width=width, height=150)
            .facet(facet=alt.Facet("temperature:N", sort=list(labels), title=None,
                                   header=alt.Header(labelColor=ink["text"], labelFontSize=12,
                                                     labelFontWeight="bold", labelAnchor="start")),
                   columns=columns, spacing=14)
            .configure_view(strokeWidth=0)
            .configure_legend(orient="top", direction="horizontal", titleOrient="left",
                              labelColor=ink["text"], titleColor=ink["text"]))
