"""Optimal & compare tab: the optimal design, then the efficiencies of the current design and of
the library designs."""

import streamlit as st

from .. import state
from ..plots import design_map
from . import optimal
from .common import current_design, efficiency_df, map_rows, signature, theme

ABOUT = """
**Compare designs.** Efficiencies relative to the best design in the table, read as ratios of
numbers of runs: D-eff $= (\\det M/\\det M_\\mathrm{best})^{1/p}$,
A-eff $= \\operatorname{tr}\\Sigma_\\mathrm{best}/\\operatorname{tr}\\Sigma$,
c-eff $= \\operatorname{Var}_\\mathrm{best}/\\operatorname{Var}$. The prediction SD is
$\\sigma\\sqrt{g^\\top M^{-1} g}$.
"""


def render(ctx):
    # optimal first: a design it computes is saved to the library before the selection below is
    # built, so it is compared in the same run
    st.markdown("##### Optimal design")
    optimal.render(ctx)
    st.markdown("##### Compare designs")
    _compare(ctx)


def _compare(ctx):
    ss, lib = st.session_state, state.library()
    P = f"p:{ctx.preset.key}:"
    options = ["current"] + list(lib)
    # keep the selection valid when designs are deleted, and select newly created ones
    known = ss.get("_cmp_known:" + P, [])
    cur = [o for o in ss.get(P + "cmp", options) if o in options]
    ss[P + "cmp"] = cur + [o for o in options if o not in known and o not in cur]
    ss["_cmp_known:" + P] = options
    sel = st.multiselect("Designs to compare", options, key=P + "cmp")
    if not sel:
        st.info("Pick at least one design.")
        return
    designs = {}
    for name in sel:
        sched = state.current_schedule() if name == "current" else lib[name]["samples"]
        designs[name] = list(state.runs(sched, ctx.grid))
    _, Tbar = current_design(ctx)
    df, fmt = efficiency_df(ctx, designs, Tbar)
    st.dataframe(df, hide_index=True, width="stretch", column_config=fmt)
    stale = [n for n in sel if n != "current"
             and lib[n]["sig"] not in (None, signature(ctx), signature(ctx, "csim"))]
    st.caption("Efficiencies are relative to the best design in this table (1 = best). The "
               f"prediction is at t = {ctx.t_pred:g} {ctx.unit}, {ctx.T_pred:g} °C, with "
               f"σ = {ctx.sigma:g}."
               + (f" Optimal designs computed at another operating point: {', '.join(stale)}."
                  if stale else ""))
    rows = map_rows(designs, ctx.grid)
    if rows:
        st.altair_chart(design_map(rows, t_h=ctx.grid.t_h, t_label=ctx.t_label("t"),
                                   mode=theme()))
