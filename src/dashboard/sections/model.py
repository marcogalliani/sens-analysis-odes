"""Model section: the equations of the model chosen in the sidebar.

The LaTeX lives in the preset (Preset.equations): per rate parameterisation, the rate law as it
is estimated and the definition of the reported parameters. This module picks the entries for the
current choices and adds what only the app knows: the reference values chosen for the current
design (T_ref, α_r, α_s, T_r) and the estimated parameter vector.
"""

import numpy as np
import streamlit as st

from ...model import R_GAS
from ...reparam import ln_A
from .correlations import current_log_lam, evaluate, reference_text

# the rate parameters as reported under each parameterisation (LaTeX)
REPORTED = {"lnA": {"kref": "k_1", "Ea": "k_2"}, "plain": {"kref": "A"}, "single": {"kref": "r"}, "two": {"kref": "r"}}


def _sym(ctx, key):
    """LaTeX symbol of a parameter (no $), following the preset's names."""
    return ctx.preset.latex.get(key, ctx.par.plabel.get(key, key)).strip("$")


def _reference(ctx):
    """(rate mode used, evaluation or None). The reference points are chosen on the current
    design, by the same (cached) evaluation as the correlations below; with nothing to re-express
    (k_ref fixed, or m and n both fixed) single/two fall back to k_ref."""
    if ctx.error:
        return ctx.rate_mode, None
    ev = evaluate(ctx, current_log_lam(ctx))
    return (ev.res.mode if ev.res is not None else ctx.rate_mode), ev


def _values(ctx, ev):
    """Plain-text caption with the numerical values of the reported rate parameters."""
    m, n, L0, C0, ic, Ea, kref = ctx.knobs
    if ctx.rate_mode == "lnA":
        return f"k1 = {ln_A(kref, Ea, ctx.T_star):.4g}, k2 = {Ea / R_GAS:.5g} K."
    if ctx.rate_mode == "plain":
        per = f" per {ctx.unit[:-1] if ctx.unit.endswith('s') else ctx.unit}" if ctx.unit else ""
        return (f"A = {np.exp(ln_A(kref, Ea, ctx.T_star)):.4g}{per} (ln A = "
                f"{ln_A(kref, Ea, ctx.T_star):.4g}), Ea = {Ea / 1e3:.4g} kJ/mol.")
    return reference_text(ctx, ev)


def render(ctx):
    eq = ctx.preset.equations
    mode, ev = _reference(ctx)
    for line in eq["model"][mode]:                  # the rate law as estimated (+ solution)
        st.latex(line)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown("**Observation and initial condition**")
        st.latex(eq["observation"])
        st.latex(eq["ic"][ctx.ic_mode])
        if ctx.ic_mode == "eps":
            st.caption(f"ε = {ctx.values['ic']:.3g}")
    with c2:
        st.markdown("**Parameters**")
        for line in eq["reported"][mode]:
            st.latex(line)
        st.caption(_values(ctx, ev))
        st.latex(eq["sliders"])
        st.caption("k(T) as set by the Parameters sliders; T in kelvin.")
    with c3:
        st.markdown("**Estimated parameters**")
        rep = REPORTED.get(mode, {})
        st.latex(r"\theta = (" + ",\\ ".join(rep.get(k, _sym(ctx, k)) for k in ctx.free) + ")")
        fixed = [rep.get(k, _sym(ctx, k)) for k in ctx.keys if k not in ctx.free]
        if fixed:
            st.latex(r"\text{fixed: }" + ",\\ ".join(fixed))
        if mode != ctx.rate_mode:
            why = "k_ref is fixed" if "kref" not in ctx.free else "m and n are fixed"
            st.caption(f"Nothing to re-express ({why}): shown with k_ref at its reference temperature.")
        elif eq.get("notes", {}).get(mode):
            st.caption(eq["notes"][mode])
