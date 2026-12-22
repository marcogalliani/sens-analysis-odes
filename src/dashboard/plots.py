"""Figures (Altair): correlation heatmaps and design maps (the sensitivity view is a component).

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
