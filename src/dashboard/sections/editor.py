"""Design tab: the design library, the interactive design editor and, below it, the optimal design.

The editor draws the degradation curve of every temperature over the study window, with the
sampling runs on top: it is also the curve visualisation of the model at the sidebar's parameters.
Beyond the study it extends the curves to the prediction time and marks the prediction target
(the storage curve and the predicted value), which used to be the Shelf life tab.
"""

import numpy as np
import pandas as pd
import streamlit as st

from ...design import describe, tkey
from ...model import R_GAS
from .. import cache, state
from ..components.design_editor import design_editor, payload
from ..plots import fmt_T
from . import optimal
from .common import current_design
from .correlations import current_log_lam, evaluate, kref_at_reference

ABOUT = """
**Design.** Include or exclude temperatures with the chips, click the curves to add or remove
samples (Shift-click adds a replicate, Alt-click removes one), drag to fill a time window. The
*Uniform … pts* box also sets the samples of a temperature added with *+ Add*. Sampling times snap
to the state grid of the sidebar. The curves are the model at the sidebar's parameters; their
kinetics are fixed by $\\ln A$ and $E_a$ (or by $k_1, k_2$), so editing the design never changes
them; only the reference temperature where $k_\\mathrm{ref}$ is reported follows the design.
Designs can be saved to and loaded from a library, which starts with the preset's benchmark
designs; loading one replaces the temperatures of the editor by its own (*Undo load* restores
them). Beyond the study window the curves are extended to the **prediction target** of the sidebar: the diamond is the predicted value at the storage condition, the
quantity whose variance the c-optimal designs minimise, on the dashed storage curve unless the
storage temperature is in the study. The *Rates* table gives the Arrhenius rate $k(T)$ and the
value of each curve at the end of the study.
"""


def _library_bar(ctx, runs):
    P = f"p:{ctx.preset.key}:"
    lib = state.library()
    names = list(lib)
    c1, c2, c3, c4, c5, c6, c7, c8 = st.columns([2, 0.7, 0.7, 1.8, 0.7, 0.8, 1.1, 0.9],
                                                vertical_alignment="bottom")
    if names:
        if st.session_state.get(P + "lib_sel") not in names:
            st.session_state[P + "lib_sel"] = names[0]
        sel = c1.selectbox("Library", names, key=P + "lib_sel",
                           format_func=lambda k: f"{k} ({lib[k]['kind']})")
        c2.button("Load", on_click=state.load_named, args=(sel,), width="stretch",
                  help="Make this design the current one (undoable).")
        c3.button("Delete", on_click=state.delete_named, args=(sel,), width="stretch")
    else:
        c1.caption("Library: empty. Save the current design, or compute an optimal one.")
    c4.text_input("Save the current design as", key=P + "save_name", placeholder="name")
    c5.button("Save", width="stretch",
              on_click=lambda: state.save_current(st.session_state.get(P + "save_name")))
    c6.button("Undo load", on_click=state.undo, disabled=not state.store().get("undo"),
              width="stretch", help="Restore the design replaced by the last load or apply.")
    with c7.popover(f"{len(runs)} runs", icon=":material/table:", width="stretch",
                    help="The current design as a table."):
        st.dataframe(pd.DataFrame(describe(runs, ctx.grid, ctx.unit)), hide_index=True,
                     width=640)
    return c8


def _rates(ctx, temps, t, Y, storage):
    """Rows of the Rates table: k(T) and y at the end of the study, per included temperature and
    for the storage temperature when it is not one of them."""
    *_, Ea, kref = ctx.knobs
    rate_col = f"k(T) [1/{ctx.unit or 'time'}]"
    curves = [(fmt_T(T), T, y) for T, y in zip(temps, Y)]
    if storage:
        curves.append((fmt_T(storage[0]) + " (storage)", *storage))
    rows = []
    for label, T, y in curves:
        k_T = kref * np.exp(-Ea / R_GAS * (1 / (T + 273.15) - 1 / (ctx.T_star + 273.15)))
        rows.append({"temperature": label, rate_col: k_T,
                     f"y at end of study (t = {ctx.grid.t_h:g})":
                         float(np.interp(ctx.grid.t_h, t, y))})
    return pd.DataFrame(rows), {rate_col: st.column_config.NumberColumn(format="%.4g")}


def _editor(ctx, rates_slot):
    d = state.store()
    pool = list(d["pool"])
    m, n, L0, C0, ic, Ea, kref = ctx.knobs
    T_ref, k_ref, decor = kref_at_reference(ctx, evaluate(ctx, current_log_lam(ctx)))
    kinetics = (f"k_ref = {k_ref:.3g} at T_ref = {T_ref:.1f} °C "
                + ("(decorrelates k_ref from Ea)" if decor else "(design mean)"))
    # the storage temperature gets its own (dashed) curve unless it is an included one
    T_sto = tkey(ctx.T_pred)
    extra = () if T_sto in d["on"] else (T_sto,)
    t_end = max(ctx.grid.t_h, ctx.t_pred)
    t, Y = cache.extended_curves(*ctx.model_args, tuple(pool) + extra, ctx.grid.t_h, t_end)
    curves, storage = (Y[:len(pool)], (T_sto, Y[-1])) if extra else (Y, None)
    if pool:
        y_nodes = cache.editor_curves(*ctx.model_args, tuple(pool), *ctx.grid_args)[2]
    else:   # still drawn: its “+ Add” box is how temperatures come back
        st.info("No temperatures yet: type one in the editor's “+ Add” box.")
        y_nodes = np.zeros((0, ctx.grid.n_state))
    y_pred = cache.prediction(*ctx.model_args, ctx.t_pred, ctx.T_pred, tuple(ctx.keys))[0]
    nodes = {T: ctx.grid.snap(d["samples"].get(T, [])) for T in pool}
    design_editor(payload(t, curves, y_nodes, pool=pool, on=d["on"], nodes=nodes,
                          grid=ctx.grid, C0=C0, L0=L0, kinetics=kinetics,
                          n_default=state.n_default(), unit=ctx.unit, storage=storage,
                          pred=(ctx.t_pred, ctx.T_pred, y_pred)),
                  key="design_editor", on_edit=state.on_editor_edit)
    on = [k for k, T in enumerate(pool) if T in d["on"]]
    with rates_slot.popover("Rates", icon=":material/speed:", width="stretch",
                            help="Arrhenius rate k(T) and value at the end of the study of each "
                                 "included temperature and of the storage temperature."):
        df, fmt = _rates(ctx, [pool[k] for k in on], t, curves[on], storage)
        st.dataframe(df, hide_index=True, width=520, column_config=fmt)


def render(ctx):
    runs, _ = current_design(ctx)
    rates_slot = _library_bar(ctx, runs)
    _editor(ctx, rates_slot)
    st.markdown("##### Optimal design")
    optimal.render(ctx)
