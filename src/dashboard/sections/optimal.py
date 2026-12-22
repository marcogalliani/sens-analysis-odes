"""Optimal design, at the top of the Optimal & compare tab: a locally optimal exact design at the
current parameters."""

from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

from ...design import CRITERIA, describe, schedule_from_runs
from .. import cache, state
from ..plots import design_map
from ..widgets import seed
from .common import current_design, efficiency_df, map_rows, signature, theme

ABOUT = """
**Optimal design.** A locally optimal exact design at the current parameters, by point exchange
(modified Fedorov algorithm, as in `docs/examples/opt_designs.R`), for a fixed number of runs
chosen from a candidate grid of temperatures × state nodes. Criteria, all on the NLS Fisher
information $M = \\sum s s^\\top$, $s = \\partial y/\\partial \\ln\\theta$ (the Cramér–Rao bound):
- **D**: max $\\det M$, joint confidence volume of the free parameters;
- **A**: min $\\operatorname{tr} M^{-1}$, summed relative variances (log-parameters);
- **c**: min $g^\\top M^{-1} g$, the variance of the prediction at the storage condition,
  $g = \\partial y(t_\\mathrm{pred}, T_\\mathrm{pred})/\\partial\\ln\\theta$;
- **decorrelation**: min mean $\\rho^2$; it ignores precision, so check the other columns;
- **c by simulation**: min the variance of the prediction over parameter draws instead of
  $g^\\top M^{-1} g$. The log-parameters are drawn from the multivariate $t_\\nu$ of the NLS
  estimates, centred at the current values with covariance $\\sigma^2 M^{-1}$ and
  $\\nu = $ runs $-$ free parameters (AccelStab's hybrid frequentist-Bayesian draws). The ODE is
  solved at the storage temperature for every draw. The covariance is still linearised; the
  simulation adds the nonlinear propagation to the prediction, which depends on $\\sigma$ (sidebar
  → Prediction) and grows when the design leaves a direction of the parameters poorly determined.
  The search starts from the delta-method c-optimal design. Each move is screened by
  $g^\\top M^{-1} g$, and only the best few are simulated, all with the same draws (common random
  numbers). The result is checked on independent draws.

A and decorrelation depend on how the rate is reported (sidebar → Model): with k1, k2 they
reproduce the R example; D and c do not, when every parameter is free. The result is saved to the
library; use it as the current design to see its correlations.
"""


def _form(ctx, P):
    o = ctx.preset.oed
    defaults = {"crit": o["crit"], "budget": int(o["budget"]), "max_temps": int(o["max_temps"]),
                "max_rep": int(o["max_rep"]), "source": "range", "Tlo": float(o["Tlo"]),
                "Thi": float(o["Thi"]), "Tstep": float(o["Tstep"]), "every": int(o["every"])}
    for k, v in defaults.items():
        seed(P + "oed_" + k, v)
    with st.form(P + "oed_form", border=False):
        c1, c2, c3, c4 = st.columns([2.4, 1, 1, 1])
        c1.selectbox("Criterion", list(CRITERIA), format_func=CRITERIA.get, key=P + "oed_crit")
        c2.number_input("Runs (total)", min_value=1, max_value=5000, step=1, key=P + "oed_budget")
        c3.number_input("Max temperatures", min_value=1, max_value=100, step=1,
                        key=P + "oed_max_temps",
                        help="Upper bound on the number of storage temperatures (separate "
                             "experiments) the design may use.")
        c4.number_input("Max runs per point", min_value=0, max_value=5000, step=1,
                        key=P + "oed_max_rep",
                        help="Replicates allowed at one (temperature, time); 0 = unlimited, as "
                             "in the R example. Time 0 is one candidate shared by all "
                             "temperatures and may hold this many runs per temperature.")
        c5, c6, c7, c8, c9 = st.columns([2.4, 0.8, 0.8, 0.8, 1], vertical_alignment="bottom")
        c5.radio("Candidate temperatures", ["range", "current"], horizontal=True,
                 key=P + "oed_source",
                 format_func={"range": "a range", "current": "the included ones"}.get)
        c6.number_input("from [°C]", step=1.0, key=P + "oed_Tlo")
        c7.number_input("to [°C]", step=1.0, key=P + "oed_Thi")
        c8.number_input("step [°C]", min_value=0.1, step=0.5, key=P + "oed_Tstep")
        c9.number_input("times: every k-th node", min_value=1, max_value=200, step=1,
                        key=P + "oed_every",
                        help=f"Candidate sampling times are every k-th state node, from t = 0 "
                             f"(Δt = {ctx.grid.dt:.4g} {ctx.unit} per node).")
        return st.form_submit_button("Compute optimal design", type="primary")


def _compute(ctx, P):
    """Validate the form, run the exchange algorithm, store and save the result."""
    ss = st.session_state
    if ss[P + "oed_source"] == "current":
        cand = tuple(sorted(state.store()["on"]))
    else:
        lo, hi = sorted((ss[P + "oed_Tlo"], ss[P + "oed_Thi"]))
        cand = tuple(float(T) for T in
                     np.unique(np.round(np.arange(lo, hi + 1e-9, ss[P + "oed_Tstep"]), 1)))
    cand_nodes = tuple(range(0, ctx.grid.n_state, int(ss[P + "oed_every"])))
    crit, budget, free = ss[P + "oed_crit"], int(ss[P + "oed_budget"]), ctx.free
    if len(free) < 2:
        return st.warning("Leave at least two parameters free.")
    if not cand:
        return st.warning("No candidate temperatures.")
    if len(cand) > 41:
        return st.warning(f"{len(cand)} candidate temperatures: use a coarser step (at most 41).")
    if "Ea" in free and min(ss[P + "oed_max_temps"], len(cand)) < 2:
        return st.warning("Ea needs at least two temperatures: raise Max temperatures or fix Ea.")
    if budget < len(free):
        return st.warning(f"{budget} runs cannot identify {len(free)} free parameters.")
    if crit == "csim" and ctx.sigma <= 0:
        return st.warning("The simulated prediction variance needs a noise SD σ > 0 (sidebar → "
                          "Prediction).")
    if crit == "csim" and budget - len(free) <= 2:
        return st.warning(f"The t draws need ν = runs − free parameters > 2: use more than "
                          f"{len(free) + 2} runs.")
    _, Tbar = current_design(ctx)
    mode, ref = cache.info_model_spec(ctx, Tbar)
    args = (*ctx.model_args, *ctx.grid_args, tuple(ctx.keys), tuple(free), mode, ref, cand,
            cand_nodes)
    limits = (budget, int(ss[P + "oed_max_temps"]), int(ss[P + "oed_max_rep"]))
    with st.spinner("Searching designs…"):
        best = cache.optimal(*args, "c" if crit == "csim" else crit, *limits, ctx.t_pred,
                             ctx.T_pred)
    res = {"sig": signature(ctx, crit), "runs": best, "crit": crit, "name": f"{crit}-optimal"}
    if crit == "csim":
        state.save_schedule("c-optimal", schedule_from_runs(best, ctx.grid), "optimal",
                            signature(ctx))
        bar = st.progress(0.0, text="Simulating from the delta-method c-optimal design…")
        runs, n_draws, n_steps = cache.optimal_sim(
            *args, *limits, ctx.t_pred, ctx.T_pred, ctx.sigma, ctx.n_draws, best,
            progress=lambda f, text: bar.progress(min(max(f, 0.0), 1.0), text=text))
        bar.empty()
        res.update(runs=runs, start=best, name="c-optimal (simulation)", draws=n_draws,
                   steps=n_steps, nu=budget - len(free))
    ss[f"oed:{ctx.preset.key}"] = res
    state.save_schedule(res["name"], schedule_from_runs(res["runs"], ctx.grid), "optimal",
                        res["sig"])


def render(ctx):
    P = f"p:{ctx.preset.key}:"
    st.caption("Locally optimal at the current parameters, with the NLS Fisher information of the "
               "free parameters (the ones not held fixed in the sidebar).")
    if _form(ctx, P):
        _compute(ctx, P)
    res = st.session_state.get(f"oed:{ctx.preset.key}")
    if not res:
        return
    if res["sig"] != signature(ctx, res["crit"]):
        st.info("The operating point, grid, free parameters or prediction target"
                + (", σ or the draws" if res["crit"] == "csim" else "")
                + " changed since this design was computed: compute it again.")
    current, Tbar = current_design(ctx)
    st.markdown(f"**Result**: {CRITERIA[res['crit']]}")
    designs = {"current": current}
    if res["crit"] == "csim":
        designs["c-optimal"] = res["start"]
    designs[res["name"]] = res["runs"]
    df, fmt = efficiency_df(ctx, designs, Tbar)
    if res["crit"] == "csim":
        mode, ref = cache.info_model_spec(ctx, Tbar)
        with st.spinner("Checking on independent draws…"):
            sd = cache.simulated_sd(*ctx.model_args, *ctx.grid_args, tuple(ctx.keys),
                                    tuple(ctx.free), mode, ref, ctx.t_pred, ctx.T_pred,
                                    ctx.sigma, ctx.n_draws,
                                    tuple((k, tuple(v)) for k, v in designs.items()))
        df["SD prediction (simulated)"] = [sd.get(k, np.nan) for k in df["design"]]
        fmt["SD prediction (simulated)"] = st.column_config.NumberColumn(format="%.4g")
    st.dataframe(df, hide_index=True, width="stretch", column_config=fmt)
    if res["crit"] == "csim":
        moved = sum((Counter(res["start"]) - Counter(res["runs"])).values())
        st.caption(
            f"SD prediction: delta method, σ√(gᵀM⁻¹g). Simulated: SD of the prediction at "
            f"t = {ctx.t_pred:g}{' ' + ctx.unit if ctx.unit else ''}, {ctx.T_pred:g} °C over "
            f"{cache.SIM_CHECK * res['draws']} t draws (ν = runs − p of each design), "
            f"independent of the {res['draws']} draws of the search (ν = {res['nu']}, "
            f"{res['steps']} RK4 steps). {moved} of {len(res['runs'])} runs moved from the "
            f"delta-method c-optimal design.")
    c1, c2 = st.columns([1.2, 2])
    with c1:
        st.dataframe(pd.DataFrame(describe(res["runs"], ctx.grid, ctx.unit)), hide_index=True,
                     width="stretch")
        b1, b2 = st.columns(2)
        b1.button("Use as current design", type="primary", width="stretch",
                  on_click=state.load_design, args=(schedule_from_runs(res["runs"], ctx.grid),),
                  help="Replace the design in the editor (undoable); the correlations below "
                       "follow.")
        b2.button("Undo", on_click=state.undo, disabled=not state.store().get("undo"),
                  width="stretch")
    with c2:
        shown = {res["name"]: list(res["runs"])}
        if res["crit"] == "csim":
            shown = {"c-optimal": list(res["start"]), **shown}
        st.altair_chart(design_map(map_rows(shown, ctx.grid), t_h=ctx.grid.t_h,
                                   t_label=ctx.t_label("t"), mode=theme(), columns=1))
