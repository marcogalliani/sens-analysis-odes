"""Correlation explorer: local correlations of the NLS and of the two tracking estimators, for the
current design. Recomputed after every edit of the design (cached per design)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from ...design import data_temps, per_temperature
from ...estimators import ESTIMATORS
from ...model import recentre_kref
from .. import cache
from ..plots import correlation_heatmap
from ..widgets import bounded_slider
from .common import current_design, theme

ABOUT = """
Three estimators of the same parameters, evaluated on the current design, side by side
(derivations in the module docstrings of `src/estimators/`):

- **NLS** fits the exact ODE solution, $\\Sigma_0 = \\sigma^2 (S^\\top S)^{-1}$: the Cramér–Rao
  bound.
- **Generalized profiling** smooths the data with the ODE as a penalty in an inner problem and
  fits the plain data misfit of the smoothed trajectory outside.
- **Penalized outer** keeps the penalty in the outer objective too (envelope-theorem sandwich).

Both tracking estimators are M-estimators (the smoothed trajectory depends on the data), so their
covariance is a sandwich; profiling is *not* an NLS problem at finite λ.

- The heatmaps follow every change of the design.
- $\\sigma^2$ is a common factor of all three covariances and cancels out of the correlations.
- $\\operatorname{tr}\\Sigma/\\operatorname{tr}\\Sigma_0$ under each panel's title is the
  efficiency loss against the bound.
- The rate parameter is reported as chosen in the sidebar (Model). $k_\\mathrm{ref}$ is the rate
  constant at the reference temperature $T_\\mathrm{ref}$ that zeroes
  $\\rho(k_\\mathrm{ref}, E_a)$ for NLS on the current design; a reference conversion also
  decorrelates the rate from m and n; k1 = ln A, k2 = Ea/R is the uncentred AccelStab form, where
  $\\rho(k_1, k_2) \\to 1$. Fixed parameters are held at their reported value; with $k_\\mathrm{ref}$
  or $E_a$ fixed there is no correlation to zero and $T_\\mathrm{ref}$ is the design's mean
  temperature $\\bar T$. The table under the heatmaps gives the reference points.
- Replicates enter as repeated rows of the observation operator.
"""

def _problem(runs, dtemps, free):
    """Why the correlations cannot be computed for this design, or None."""
    if not runs:
        return "The design has no runs: add samples in the editor."
    if len(free) < 2:
        return "Leave at least two parameters free to form a correlation matrix."
    if len(runs) < len(free):
        return (f"{len(runs)} runs cannot identify {len(free)} free parameters: add samples or "
                "fix some parameters.")
    if "Ea" in free and len(dtemps) < 2:
        return ("Ea is only identifiable with data at two or more temperatures: sample another "
                "temperature or fix Ea.")
    return None


TITLES = {"NLS": ("NLS", "exact ODE solution: the Cramér–Rao bound"),
          "profiling": ("Generalized profiling", "penalty in the inner problem only"),
          "penalized": ("Penalized outer", "penalty in the outer objective too")}


def rate_value(ctx, ref):
    """Value of the reported rate at the reference (ln α_r, ln(1−α_s), T): k(T)·α_rᵐ(1−α_s)ⁿ."""
    m, n, L0, C0, ic, Ea, kref = ctx.knobs
    a, b, T = ref
    return float(recentre_kref(kref, Ea, ctx.T_star, T) * np.exp(m * a + n * b))


def kref_at_reference(ctx, ev):
    """(T_ref [°C], k(T_ref), optimal): k_ref at the temperature that zeroes ρ(k_ref, Ea) for NLS
    on the current design, or at the design's mean temperature T̄ when that is not defined (design
    not identifiable, k_ref or Ea fixed: optimal = False)."""
    res = None if ev is None else ev.res
    if res is not None and res.T_k is not None and np.isfinite(res.T_k):
        T, optimal = res.T_k, True
    else:
        T, optimal = (ev.Tbar if ev is not None else ctx.T_star), False
    return T, rate_value(ctx, (0.0, 0.0, T)), optimal


def _per(ctx):
    u = ctx.unit
    return f" per {u[:-1] if u.endswith('s') else u}" if u else ""


def kref_text(ctx, ev):
    """Caption of the rate sliders: k_ref at the reference temperature of the current design."""
    T, k, optimal = kref_at_reference(ctx, ev)
    where = ("the temperature that decorrelates k_ref from Ea for NLS on the current design"
             if optimal else "the mean temperature of the design (no optimal T_ref: "
             + ("the design cannot identify the parameters" if ev is None or ev.res is None
                else "k_ref or Ea is fixed") + ")")
    return f"⇔ k_ref = k(T_ref) = {k:.4g}{_per(ctx)} at T_ref = {T:.1f} °C, {where}."


def reference_text(ctx, ev, value=True):
    """Caption of the reference values chosen for the reported rate parameter (value: also give
    k_ref, which the sidebar already shows under the rate sliders)."""
    if ctx.rate_mode == "lnA":
        return "No reference point: k1 = ln A and k2 = Ea/R."
    if ctx.rate_mode == "plain":
        return "No reference point: A and Ea of k(T) = A·exp(−Ea/RT)."
    if ev is None or ev.res is None:
        return "Reference values: shown once the design can identify the parameters."
    res = ev.res
    if res.ref is None:                              # k_ref or Ea fixed
        why = "k_ref is fixed" if "kref" not in ctx.free else "Ea is fixed"
        return (f"T_ref = T̄ = {ev.Tbar:.1f} °C, the mean temperature of the design ({why}: "
                "no correlation to zero).")
    a, b, T = res.ref
    if res.mode == "k":
        out = (f"T_ref = {T:.1f} °C" + (f", k_ref = {rate_value(ctx, res.ref):.4g}" if value
                                        else "")
               + ": T_ref zeroes ρ(k_ref, Ea) for NLS on the current design.")
        if ctx.rate_mode != "k":
            out += " The shape parameters are fixed, so there is no reference conversion."
        return out
    def listed(keys):
        names = [ctx.name(k) for k in keys if k in ctx.free]
        return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]

    shape = listed(("m", "n"))
    if res.mode == "single":
        how = "automatic" if ctx.alpha_r is None else "set by hand"
        refs = f"α_r = {np.exp(a):.3g} ({how})"
        why = (f"α_r decorrelates r from {shape} (least squares), " if ctx.alpha_r is None
               else "") + "T_r zeroes ρ(r, Ea)"
    else:
        refs = (f"α_s = {-np.expm1(b):.3g}" if "m" not in ctx.keys    # m constant: α_r moot
                else f"α_r = {np.exp(a):.3g}, α_s = {-np.expm1(b):.3g}")
        why = "chosen to zero the correlations of r with " + listed(("m", "n", "Ea"))
    note = "" if "Ea" in ctx.free else " With Ea fixed, T_r = T̄."
    return (f"{refs}, T_r = {T:.1f} °C, r = {rate_value(ctx, res.ref):.4g}: {why}, for NLS on "
            f"the current design.{note}")


def _reference_table(ctx, res):
    """Reference points of the reported rate as a DataFrame (None without a reference): the one
    used for all three panels and, when automatic, each estimator's own choice."""
    if res.ref is None:
        return None
    mode = res.mode
    rate = "k_ref" if mode == "k" else "r"
    T_col = "T_ref [°C]" if mode == "k" else "T_r [°C]"

    def row(label, ref):
        a, b, T_r = ref
        out = {"reference": label}
        if mode == "single":
            out["α_r"] = np.exp(a)
        elif mode == "two":
            if "m" in ctx.keys:                      # with m constant α_r has no effect
                out["α_r"] = np.exp(a)
            out["α_s"] = -np.expm1(b)
        out[T_col] = T_r
        out[rate] = rate_value(ctx, ref)
        return out

    if res.own is None:                              # α_r set by hand, T_r from NLS
        rows = [row("used: α_r set by hand, T_r on NLS", res.ref)]
    else:
        rows = [row("used: NLS choice, for all three panels", res.ref),
                row("profiling's own choice", res.own[1]),
                row("penalized's own choice", res.own[2])]
    return pd.DataFrame(rows)


@dataclass
class Evaluation:
    """The correlations of the current design, or why they cannot be computed."""
    runs: tuple
    temps: tuple
    dtemps: list
    Tbar: float
    kref_c: float               # k_ref re-centred at T̄
    problem: str | None
    args: tuple | None = None   # arguments of cache.correlations
    res: object = None          # estimators.CorrelationResult


def current_log_lam(ctx):
    """log₁₀ λ of the slider, also before the slider is drawn in this run (the model section
    above the correlations reads the rate reference from the same, cached, evaluation)."""
    return float(st.session_state.get(f"p:{ctx.preset.key}:log_lam", ctx.preset.log_lam.default))


def evaluate(ctx, log_lam):
    """Correlations of the current design at λ = 10**log_lam (cached per design)."""
    runs, Tbar = current_design(ctx)
    temps, obs = per_temperature(runs)
    dtemps = data_temps(runs)
    m, n, L0, C0, ic, Ea, kref = ctx.knobs
    kref_c = recentre_kref(kref, Ea, ctx.T_star, Tbar)
    ev = Evaluation(runs, temps, dtemps, Tbar, kref_c, _problem(runs, dtemps, list(ctx.free)))
    if ev.problem:
        return ev
    knobs_c = tuple(float(v) for v in ctx.knobs[:6]) + (float(kref_c),)
    ev.args = (ctx.par_key, ctx.ic_mode, knobs_c, Tbar, temps, obs, *ctx.grid_args,
               10.0 ** log_lam, tuple(ctx.keys), tuple(ctx.free), ctx.rate_mode, ctx.alpha_r)
    with st.spinner("Computing covariances…"):
        ev.res = cache.correlations(*ev.args)
    return ev


def render(ctx):
    ss, P = st.session_state, f"p:{ctx.preset.key}:"
    free = list(ctx.free)
    c0, _ = st.columns([1.6, 3], vertical_alignment="top")
    with c0:
        log_lam = bounded_slider(ctx.preset.log_lam, P + "log_lam",
                                 edit=ss.get("p:edit_ranges", False),
                                 help="Weight of the ODE penalty in the inner objective.")
    lam = 10.0 ** log_lam
    ev = evaluate(ctx, log_lam)
    if ev.problem:
        st.warning(ev.problem)
        return
    if ctx.rate_mode in ("single", "two") and "kref" not in free:
        st.info("k_ref is held fixed, so there is no rate parameter to re-express: showing the "
                "k_ref parameterisation.")
    elif ctx.rate_mode in ("single", "two") and not ({"m", "n"} & set(free)):
        st.info("m and n are both fixed, so the reference conversion has no effect: showing "
                "k_ref at its reference temperature.")
    res, runs, temps = ev.res, ev.runs, ev.temps
    names = [ctx.name(k, res.ref, res.mode) for k in res.free]
    st.caption(f"λ = {lam:.3g} · {len(runs)} runs on {len(temps)} temperatures")

    for col, est, C, e in zip(st.columns(3, gap="medium"), ESTIMATORS, res.corrs, res.eff):
        title, what = TITLES[est]
        sub = what + ("" if est == "NLS" else f", λ = {lam:.3g}") + f" · tr Σ/tr Σ₀ = {e:.2f}"
        col.altair_chart(correlation_heatmap(C, names, title=title, subtitle=sub, mode=theme()),
                         width="stretch")
    st.caption("Colour: ρ from −1 (blue) through 0 (grey) to +1 (red). Hover a cell for its "
               "pair.")

    table = _reference_table(ctx, res)
    if table is not None:
        st.markdown("**Reference points of the rate parameter "
                    + ("k_ref" if res.mode == "k" else "r") + "**")
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.4g")
                                    for c in table.columns if c != "reference"})
        st.caption(("T_ref zeroes ρ(k_ref, Ea)" if res.mode == "k" else
                    "T_r zeroes ρ(r, Ea), α_r and α_s the correlations of r with m and n")
                   + ", on the estimator's covariance. One reference is used for every panel, "
                   "so they compare the same parameter.")
