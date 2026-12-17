"""Local sensitivity analysis: which parameter moves the trajectories, and where along them.

The measures are defined in src/sensitivity.py. Sensitivities are computed with k_ref at the
preset's fixed T* (so they are cached independently of the design) and re-expressed in the
parameterisation the estimators report (sidebar → Model), with the reference points of the same
cached evaluation as the correlations. The runs of the current design are overlaid; their
sensitivities are the rows of the NLS information (same state nodes, same integration grid), which
also give the covariance of the 1 SD perturbation. Two figures: the sensitivity curves, and the
shares of the squared sensitivities over time as compositional (100%-stacked) bars per
temperature.
"""

from collections import Counter

import numpy as np
import streamlit as st

from ... import sensitivity as lsa
from ...reparam import ln_A
from .. import cache, state
from ..plots import CATEGORICAL, fmt_T, sensitivity_panels, share_bars
from ..widgets import seed
from .common import current_design, theme
from .correlations import current_log_lam, evaluate, reference_text

ABOUT = r"""
**Which parameter moves the trajectory, and where.** Everything here is a derivative at the
parameters of the sidebar, so no prior on $\theta$ is needed (unlike the variance-based global
analysis of `docs/sens-analysis/sb_gsa.R`). The parameters are those the estimators report
(sidebar → Model). For the output $v$ (the measured $y$, or the conversion $\alpha$) at temperature
$T$, the **sensitivity functions** $s_j(t;T) = \partial v(t;T)/\partial\ln\theta_j$ are central
differences of the ODE solution. Dots in the panels are the runs of the design.

**Sensitivity functions.** $s_j$ is the first-order change of $v$ per unit change of
$\ln\theta_j$, i.e. per relative change of $\theta_j$ alone ($0.01\,s_j$ for +1%). For
$k_1 = \ln A$ the curve is $\partial v/\partial k_1 = \partial v/\partial\ln A$, the same relative
sensitivity, now to $A$.
- **Share** $\pi_j(t;T) = s_j^2/\sum_k s_k^2$: which parameter dominates at each time. A ratio,
  it does not depend on the size of the (equal, relative) perturbation. The shares add up to 1, so
  they are drawn as compositional (100%-stacked) bars, one bar per time interval and one panel per
  temperature.
- **Cumulative** integrates each square over $[0, t]$ first:
  $\Pi_j(t;T) = \int_0^t s_j^2\,d\tau \big/ \int_0^t \sum_k s_k^2\,d\tau$. This is the share over
  the trajectory so far, the derivative-based counterpart of the generalised (time-integrated)
  Sobol' index. It settles where the pointwise share jumps because every effect is small.

**1 SD of the NLS estimates.** On the current design the log-estimates have covariance
$\Sigma = \sigma^2 M^{-1}$, with $\sigma$ from the sidebar. They are strongly correlated, so they
cannot be perturbed one at a time. The linearised prediction
$\hat v = v + s^\top(\ln\hat\theta - \ln\theta)$ has variance $V = s^\top \Sigma s$: the panel
*all parameters* shows its SD $\sqrt V$.
- The **effect** $e_j = (\Sigma s)_j/\sigma_j$ is the expected change of $v$ when $\hat\theta_j$ is
  one SD off and the other estimates follow it through their correlations. It never exceeds
  $\sqrt V$. It does not change when another parameter is re-expressed (e.g. the reference of
  the rate). Parameters held fixed have no uncertainty and are left out.
- Its squares do not add up to $V$: correlated parameters explain the same variance. So the share
  bars always show the shares of the sensitivity functions, the composition that does add up to
  1; choosing 1 SD changes the curves only.

**Caveats.** The effects are first-order. A large perturbation, such as 1 SD of a poorly
identified parameter, can leave the linear range, and the actual change then differs.

A sensitivity function is a derivative *at fixed values of the others*, so it depends
on how the others are expressed. With $k_\mathrm{ref}$ at $T_\mathrm{ref}$, $E_a$ is perturbed at
fixed $k(T_\mathrm{ref})$: its effect vanishes at $T = T_\mathrm{ref}$ and changes sign across it.
$T_\mathrm{ref}$ is chosen to zero $\rho(k_\mathrm{ref}, E_a)$ on the current design, so it moves
when the design changes, and the ranking of $k_\mathrm{ref}$ and $E_a$ moves with it. A warning
appears when $T_\mathrm{ref}$ leaves the studied temperatures. With the uncentred
$k_1 = \ln A$, $k_2 = E_a/R$, either is a large lever on the rate at every temperature, and the
two act against each other.
"""

OUTPUTS = {"y": "measured y", "x": "conversion α"}
PERTURBATIONS = {"rel": "sensitivity functions ∂v/∂ln θ", "sd": "1 SD of the NLS estimates"}
SHARE_MODES = {"point": "at each time", "cum": "cumulative over [0, t]"}
N_BARS = 40                  # time intervals of the share bars
N_PLOT = 801                 # output points of the trajectories
HORIZON_MAX = 10             # 'Plot up to t' ≤ HORIZON_MAX · max(t_h, t_pred)
RESOLUTION_TOL = 0.01        # relative change of the run sensitivities when the RK4 step is halved


def _scales(ctx, keys, mode):
    """Factors turning the reported ∂v/∂ln θ_j into the plotted sensitivity functions: 1 for every
    log-parameter, except k1 = ln A (AccelStab mode), plotted as ∂v/∂k1 = ∂v/∂ln A = (∂v/∂ln k1)/k1
    (a relative change of a logarithm would depend on the unit of time)."""
    w = np.ones(len(keys))
    if mode == "lnA" and "kref" in keys:
        k1 = ln_A(ctx.theta[0], ctx.theta[1], ctx.T_star)
        w[keys.index("kref")] = 1.0 / (k1 if abs(k1) > 1e-12 else 1e-12)
    return w


def _controls(ctx, P):
    ss = st.session_state
    unit = f" [{ctx.unit}]" if ctx.unit else ""
    t_h = float(ctx.grid.t_h)
    H_max = HORIZON_MAX * max(t_h, float(ctx.t_pred))
    for k, v in (("output", "y"), ("perturb", "rel"), ("horizon", t_h), ("storage", True),
                 ("shared", True), ("shares", "point")):
        seed(P + k, v)
    # the horizon follows the study duration until the user picks another one
    if ss.get(P + "horizon_th") != t_h:
        if ss.get(P + "horizon_th") is None or ss[P + "horizon"] == ss[P + "horizon_th"]:
            ss[P + "horizon"] = t_h
        ss[P + "horizon_th"] = t_h
    ss[P + "horizon"] = min(float(ss[P + "horizon"]), H_max)
    c1, c2, c3, c4, c5 = st.columns([0.9, 1.4, 0.9, 1.5, 1.3])
    output = c1.radio("Output", list(OUTPUTS), format_func=OUTPUTS.get, key=P + "output",
                      help="y = C0 − (C0 − L0)·α is what is measured. α is the state of the ODE: "
                           "C0 and L0 have no effect on it.")
    how = c2.radio("Curves", list(PERTURBATIONS), format_func=PERTURBATIONS.get,
                   key=P + "perturb",
                   help="Sensitivity functions: the change of the output per relative change of "
                        "each parameter alone. "
                        "1 SD: the uncertainty of the NLS estimates on the current design (σ from "
                        "the sidebar), with their correlations. Applies to the curves; the "
                        "share bars always use the sensitivity functions, whose shares add up "
                        "to 1.")
    H = c3.number_input(f"Plot up to t{unit}", min_value=1e-6, max_value=H_max, format="%g",
                        key=P + "horizon",
                        help="Charts and window measures cover [0, t]; it follows the study "
                             f"duration until changed. At most {HORIZON_MAX}× the longer of the "
                             "study duration and the prediction time.")
    show_sto = c4.toggle(f"Storage curve ({fmt_T(ctx.T_pred)})", key=P + "storage",
                         help="Add the storage temperature of the sidebar (dotted), unless it is "
                              "already one of the study's.")
    shared = c4.toggle("Same y-scale for every parameter", key=P + "shared",
                       help="On: the panels compare the parameters. Off: each panel shows the "
                            "shape of its own effect.")
    share_mode = c5.radio("Shares", list(SHARE_MODES), format_func=SHARE_MODES.get,
                          key=P + "shares",
                          help="At each time: e_j² over the total at that time. Cumulative: both "
                               "integrated over [0, t] first.")
    return output, how, float(H), show_sto, shared, share_mode


def _substeps(ctx, H):
    """RK4 steps between output points, so the plotted window is integrated at least as finely as
    the estimators' grid, whatever its length."""
    grid = ctx.grid
    dt = grid.t_h / ((grid.n_state - 1) * grid.refine)
    return max(1, int(np.ceil(H / (N_PLOT - 1) / dt - 1e-9)))


def _run_sens(ctx, runs, keys, output, substeps=1):
    """Sensitivities (∂v/∂ln θ_base) at every run of the design (replicates repeated), on the
    integration grid of the estimators (`substeps` times finer): (len(runs), P)."""
    if not runs:
        return np.zeros((0, len(keys)))
    grid = ctx.grid
    run_T = sorted({T for T, _ in runs})
    t_f, _ = grid.fine()
    _, _, S = cache.trajectory_sens(*ctx.model_args, tuple(run_T), float(grid.t_h), tuple(keys),
                                    output, len(t_f), substeps)
    return np.array([S[run_T.index(T), i * grid.refine] for T, i in runs])


def _covariance(ctx, runs, S_runs, free):
    """(Σ, None): the NLS covariance of the free reported log-parameters, or (None, why not)."""
    if not free:
        return None, "Every parameter is held fixed, so none is uncertain."
    if ctx.sigma <= 0:
        return None, "σ = 0 in the sidebar: the estimates have no uncertainty."
    if not runs:
        return None, "The design has no runs."
    Sigma = lsa.nls_covariance(S_runs, ctx.sigma)
    if Sigma is None:
        return None, (f"The {len(runs)} runs of the current design cannot identify the "
                      f"{len(free)} free parameters (singular information).")
    return Sigma, None


def render(ctx):
    P = f"p:{ctx.preset.key}:sa_"
    temps = sorted(state.store()["on"])
    if not temps:
        st.info("No temperatures in the study: add one in the Design tab.")
        return
    output, how, H, show_sto, shared, share_mode = _controls(ctx, P)

    ev = evaluate(ctx, current_log_lam(ctx))
    mode, ref, T_to = lsa.reporting(ctx.rate_mode, ev.res, ev.Tbar)
    if ref is not None and not np.isfinite(ref).all():
        st.warning("The correlations are degenerate at these parameter values, so the rate "
                   "parameter has no finite reference point: the sensitivities use k_ref at the "
                   f"design's mean temperature T̄ = {ev.Tbar:.1f} °C.")
        mode, ref, T_to = "k", None, ev.Tbar
    keys, free = list(ctx.keys), list(ctx.free)

    def reexpress(S):
        return lsa.reported(S, keys, ctx.theta, ctx.T_star, mode, ref, T_to)

    runs, _ = current_design(ctx)
    S_runs_y = _run_sens(ctx, runs, keys, "y")
    fi = [keys.index(k) for k in free]
    Sigma = None
    if how == "sd":
        Sigma, why = _covariance(ctx, runs, reexpress(S_runs_y)[:, fi], free)
        if Sigma is None:
            st.warning(f"1 SD needs the NLS covariance of the current design. {why} "
                       "Showing the sensitivity functions instead.")
            how = "rel"
    w_sens = _scales(ctx, keys, mode)
    if how == "rel":
        show = [k for k in keys if not (output == "x" and k in ("L0", "C0"))]
        cols = [keys.index(k) for k in show]

        def measure(S):
            return reexpress(S)[..., cols] * w_sens[cols], None
    else:
        show = free

        def measure(S):
            return lsa.correlated_effects(reexpress(S)[..., fi], Sigma)
    names_of = lambda k: ctx.name(k, ref, mode)                    # noqa: E731
    names = [names_of(k) for k in show]

    extra = [ctx.T_pred] if show_sto and ctx.T_pred not in temps else []
    t, _, S = cache.trajectory_sens(*ctx.model_args, tuple(temps + extra), H, tuple(keys), output,
                                    N_PLOT, _substeps(ctx, H))
    E, V = measure(S)
    labels = [fmt_T(T) for T in temps] + [f"storage {fmt_T(T)}" for T in extra]

    S_runs = S_runs_y if output == "y" else _run_sens(ctx, runs, keys, output)
    E_runs, V_runs = measure(S_runs) if runs else (np.zeros((0, len(show))), None)

    # warnings: under-resolved kinetics, a rate reference far from the data, no effect at all
    if runs:
        fine = _run_sens(ctx, runs, keys, "y", substeps=2)
        change = np.abs(S_runs_y - fine).max() / max(np.abs(fine).max(), 1e-300)
        if change > RESOLUTION_TOL:
            st.warning(f"At these parameter values the estimators' integration grid (refine = "
                       f"{ctx.grid.refine}) does not resolve the kinetics: the sensitivities at "
                       f"the runs change by {change:.0%} when its step is halved. The results "
                       "near fast transients, the correlations and the 1 SD measures are "
                       "unreliable.")
    if ref is not None and mode in ("k", "single", "two"):
        T_r = float(ref[2])
        if not min(temps) - 0.5 <= T_r <= max(temps) + 0.5:
            st.warning(f"The rate's reference temperature, T_ref = {T_r:.1f} °C, lies outside the "
                       f"included temperatures ({fmt_T(min(temps))} to {fmt_T(max(temps))}). It "
                       "zeroes ρ(k_ref, Ea) on the current design and moves with it. So far from "
                       "the data, a change of Ea at fixed k(T_ref) is a large change of the rate "
                       "at every included temperature, and the ranking of the rate parameters "
                       "in the sensitivity functions and the share bars reflects the reference "
                       "rather than the kinetics. The 1 SD curves do not depend on it.")
    V_study = None if V is None else V[:len(temps)]
    if not np.isfinite(lsa.shares(E[:len(temps)], V_study)).any():
        st.info(f"No parameter has any effect on the output over [0, {H:g}]: the reaction has "
                "not started or is already complete at every included temperature.")

    v_name = "y" if output == "y" else "α"
    rate = reference_text(ctx, ev)
    if ev.res is None and ctx.rate_mode not in ("lnA", "plain"):
        rate += f" Sensitivities use k_ref at the design's mean temperature T̄ = {ev.Tbar:.1f} °C."
    if how == "rel" and mode == "lnA" and "kref" in show:
        rate += " For k1 = ln A the curve is ∂v/∂k1 = ∂v/∂ln A."
    st.caption(("Sensitivity functions" if how == "rel" else "Effects of 1 SD of each estimate")
               + f", in the parameterisation of the estimators. {rate} {len(runs)} runs on "
               f"{len(set(T for T, _ in runs))} temperatures.")

    # panels: one per parameter (and, for 1 SD, first the SD of the prediction)
    panel_E, panel_names, panel_runs = E, names, E_runs
    if how == "sd":
        panel_names = [f"all parameters (SD of {v_name}̂)"] + names
        panel_E = np.concatenate([np.sqrt(V)[..., None], E], axis=-1)
        if runs:
            panel_runs = np.concatenate([np.sqrt(V_runs)[:, None], E_runs], axis=1)
    dots = []
    for (T, i), n in sorted(Counter(runs).items()):
        t_r = ctx.grid.node_times([i])[0]
        if t_r <= H * (1 + 1e-9):
            dots.append((T, t_r, n, panel_runs[runs.index((T, i))]))
    st.markdown(f"**Sensitivity functions** ∂{v_name}/∂ln θ_j: change of {v_name} per relative "
                "change of each parameter alone" if how == "rel" else
                f"**Effect of each parameter along the trajectories**: first-order Δ{v_name} for "
                "its estimate 1 SD off, the others following")
    st.altair_chart(sensitivity_panels(t, panel_E, temps, panel_names,
                                       storage=extra[0] if extra else None, runs=dots,
                                       y_title=f"∂{v_name}/∂ln θ" if how == "rel"
                                       else f"Δ{v_name} for 1 SD", t_label=ctx.t_label("t"),
                                       t_h=ctx.grid.t_h, shared=shared, mode=theme()))
    parts = ["One panel per parameter, one line per included temperature (colours run from the "
             "cold to the hot end of the ramp)"]
    if how == "sd":
        parts.append("the first panel is the SD √V of the prediction, which bounds every effect")
    if extra:
        parts.append(f"dotted: the storage temperature {fmt_T(extra[0])}")
    if dots:
        parts.append("dots: the runs of the design"
                     + (" (size: replicates)" if max(d[2] for d in dots) > 1 else ""))
    if H > ctx.grid.t_h:
        parts.append("grey rule: end of the study")
    st.caption("; ".join(parts) + ". Hover for every temperature's value at a time.")

    # compositional bars: shares of the squared sensitivity functions (they add up to 1),
    # whatever the curves show
    rel = [k for k in keys if not (output == "x" and k in ("L0", "C0"))]
    rc = [keys.index(k) for k in rel]
    S_sh = reexpress(S)[..., rc] * w_sens[rc]
    rel_names = [names_of(k) for k in rel]
    palette = CATEGORICAL[theme()]
    colors = {names_of(k): palette[keys.index(k) % len(palette)] for k in rel}
    idx = np.unique(np.linspace(0, len(t) - 1, N_BARS + 1).round().astype(int))
    if share_mode == "point":
        Pi = lsa.shares(S_sh[:, (idx[:-1] + idx[1:]) // 2])
        share_what = "share"
    else:
        Pi = lsa.cumulative_shares(t, S_sh)[:, idx[1:]]
        share_what = "share over [0, t]"
    st.markdown("**Which parameter dominates, and when**: " + {
        "point": "share s_j²/Σ s_k² of the squared sensitivity functions, at each time",
        "cum": "share of the squared sensitivity functions integrated over [0, t]"}[share_mode])
    st.altair_chart(share_bars(t[idx], Pi, labels, rel_names, colors, t_label=ctx.t_label("t"),
                               what=share_what, mode=theme()))
    st.caption("One bar per time interval, one panel per temperature"
               + (f" (the last is the storage temperature {fmt_T(extra[0])})" if extra else "")
               + ": the segments are the parameters' shares of the squared sensitivities, "
               + ("at the middle of the interval" if share_mode == "point"
                  else "accumulated from t = 0 to the end of the interval")
               + ", and add up to 100%. No bar: no parameter has any effect yet."
               + (" The bars use the sensitivity functions, also when the curves show 1 SD: "
                  "the variance explained by correlated estimates does not add up to 100%."
                  if how == "sd" else ""))
