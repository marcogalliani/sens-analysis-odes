"""Shelf-life tab: the curves extrapolated beyond the study and the storage prediction."""

from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

from ...model import R_GAS
from .. import cache, state
from ..plots import curves_chart, fmt_T
from ..widgets import seed
from .common import theme

ABOUT = """
**Shelf life.** The curves of the editor extrapolated beyond the study window. The **storage
curve** (dotted, unless the storage temperature is in the study) is at the prediction target of
the sidebar; the diamond is the predicted value at the prediction time, the quantity whose variance
the c-optimal design minimises. The table gives the Arrhenius rate $k(T)$ and the value of each
curve at the end of the study.
"""


def render(ctx):
    d = state.store()
    P = f"p:{ctx.preset.key}:curves_"
    unit = f" [{ctx.unit}]" if ctx.unit else ""
    c1, c3 = st.columns([1, 2], vertical_alignment="bottom")
    seed(P + "horizon", float(max(ctx.grid.t_h, ctx.t_pred)))
    horizon = c1.number_input(f"Plot up to t{unit}", min_value=1e-6, format="%g",
                              key=P + "horizon")
    seed(P + "storage", True)
    show_sto = c3.toggle(f"Storage curve ({fmt_T(ctx.T_pred)}) and prediction", key=P + "storage")

    temps = [T for T in d["pool"] if T in d["on"]]
    if not temps:
        st.info("No temperatures in the study: add one in the Edit tab.")
        return
    # the storage temperature gets its own curve unless it is already one of the plotted ones
    extra = [ctx.T_pred] if show_sto and ctx.T_pred not in temps else []
    t, Y = cache.curves(*ctx.model_args, tuple(temps + extra), float(horizon))
    Y, Y_sto = (Y[:len(temps)], Y[-1]) if extra else (Y, None)

    grid = ctx.grid
    sched = state.current_schedule()
    y_nodes = cache.editor_curves(*ctx.model_args, tuple(temps), *ctx.grid_args)[2]
    runs = Counter()
    for k, T in enumerate(temps):
        for i in grid.snap(sched.get(T, [])):
            runs[(T, grid.node_times([i])[0], float(y_nodes[k, i]))] += 1

    pred = None
    if show_sto and ctx.t_pred <= horizon:
        y_pred, _ = cache.prediction(*ctx.model_args, ctx.t_pred, ctx.T_pred, tuple(ctx.keys))
        pred = (ctx.t_pred, y_pred)
    st.altair_chart(curves_chart(t, Y, temps, runs=dict(runs),
                                 storage=(ctx.T_pred, Y_sto) if extra else None,
                                 t_h=grid.t_h, pred=pred, t_label=ctx.t_label("t"),
                                 mode=theme()),
                    width="stretch")
    if pred is not None:
        st.caption(f"Prediction at t = {ctx.t_pred:g}{unit}, {fmt_T(ctx.T_pred)}: "
                   f"ŷ = {pred[1]:.4g}.")

    m, n, L0, C0, ic, Ea, kref = ctx.knobs
    rate_col = f"k(T) [1/{ctx.unit or 'time'}]"
    rows = []
    for k, T in enumerate(temps + extra):
        yk = Y[k] if k < len(temps) else Y_sto
        k_T = kref * np.exp(-Ea / R_GAS * (1 / (T + 273.15) - 1 / (ctx.T_star + 273.15)))
        rows.append({"temperature": fmt_T(T) + (" (storage)" if k >= len(temps) else ""),
                     rate_col: k_T,
                     f"y at end of study (t = {grid.t_h:g})": float(np.interp(grid.t_h, t, yk))
                     if grid.t_h <= horizon else None})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={rate_col: st.column_config.NumberColumn(format="%.4g")})
