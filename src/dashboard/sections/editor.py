"""Edit tab: the design library and the interactive design editor.

The editor draws the degradation curve of every temperature over the study window, with the
sampling runs on top: it is also the curve visualisation of the model at the sidebar's parameters.
Nothing is placed below it, so the correlations of the design follow right under the editor.
"""

import numpy as np
import pandas as pd
import streamlit as st

from ...design import describe
from .. import cache, state
from ..components.design_editor import design_editor, payload
from .common import current_design
from .correlations import current_log_lam, evaluate, kref_at_reference

ABOUT = """
**Edit.** Include or exclude temperatures with the chips, click the curves to add or remove
samples (Shift-click adds a replicate, Alt-click removes one), drag to fill a time window. The
*Uniform … pts* box also sets the samples of a temperature added with *+ Add*. Sampling times snap
to the state grid of the sidebar. The curves are the model at the sidebar's parameters; their
kinetics are fixed by $\\ln A$ and $E_a$ (or by $k_1, k_2$), so editing the design never changes
them; only the reference temperature where $k_\\mathrm{ref}$ is reported follows the design.
Designs can be saved to and loaded from a library, which starts with the preset's benchmark
designs.
"""


def _library_bar(ctx, runs):
    P = f"p:{ctx.preset.key}:"
    lib = state.library()
    names = list(lib)
    c1, c2, c3, c4, c5, c6, c7 = st.columns([2, 0.7, 0.7, 1.8, 0.7, 0.8, 1.2],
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


def render(ctx):
    runs, _ = current_design(ctx)
    _library_bar(ctx, runs)
    d = state.store()
    pool = list(d["pool"])
    m, n, L0, C0, ic, Ea, kref = ctx.knobs
    T_ref, k_ref, optimal = kref_at_reference(ctx, evaluate(ctx, current_log_lam(ctx)))
    kinetics = (f"k_ref = {k_ref:.3g} at T_ref = {T_ref:.1f} °C "
                + ("(decorrelates k_ref from Ea)" if optimal else "(design mean)"))
    if pool:
        t_fine, curves, y_nodes = cache.editor_curves(*ctx.model_args, tuple(pool),
                                                      *ctx.grid_args)
    else:   # still drawn: its “+ Add” box is how temperatures come back
        st.info("No temperatures yet: type one in the editor's “+ Add” box.")
        t_fine = ctx.grid.fine()[0]
        curves, y_nodes = np.zeros((0, len(t_fine))), np.zeros((0, ctx.grid.n_state))
    nodes = {T: ctx.grid.snap(d["samples"].get(T, [])) for T in pool}
    design_editor(payload(t_fine, curves, y_nodes, pool=pool, on=d["on"], nodes=nodes,
                          grid=ctx.grid, C0=C0, L0=L0, kinetics=kinetics,
                          n_default=state.n_default(), unit=ctx.unit),
                  key="design_editor", on_edit=state.on_editor_edit)
