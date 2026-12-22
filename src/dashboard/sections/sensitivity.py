"""Local sensitivity analysis: which parameter moves the trajectories, and where along them.

The measures are defined in src/sensitivity.py. Sensitivities are computed with k_ref at the
preset's fixed T* (so they are cached independently of the design) and re-expressed in the
parameterisation the estimators report (sidebar → Model), with the reference points of the same
cached evaluation as the correlations. The runs of the current design are overlaid; their
sensitivities are the rows of the NLS information (same state nodes, same integration grid), which
also give the covariance of the 1 SD perturbation.

One figure (components/sensitivity_view), three panels on one time axis: the current design, as in
the design editor; one measure of one parameter; the composition of the influences of all
parameters as 100%-stacked bars, one strip per temperature. A vertical slider picks the parameter
(highlighted in the bars), a horizontal one the measure: sensitivity function, 1 SD effect,
percentage influence at each time, percentage influence over [0, t] (the bars follow: at each time,
or over [0, t] at the last stop).
"""

import numpy as np
import streamlit as st

from ... import sensitivity as lsa
from ...reparam import ln_A
from .. import cache, state
from ..components.sensitivity_view import num, sensitivity_view
from ..plots import fmt_T
from ..widgets import seed
from .common import current_design
from .correlations import current_log_lam, evaluate, reference_text

ABOUT = r"""
**Which parameter moves the trajectory, and where.** Everything here is a derivative at the
parameters of the sidebar, so no prior on $\theta$ is needed (unlike the variance-based global
analysis of `docs/sens-analysis/sb_gsa.R`). The parameters are those the estimators report
(sidebar → Model).

**The figure.** The top panel is the current design, as in the design editor: the measured
$y(t)$ of every included temperature with the runs on the curves (size: replicates). The bottom
panel shows one measure of one parameter on the same time axis, one line per temperature, and
its value at the runs. The **vertical slider** picks the parameter, the **horizontal slider** the
measure, from the raw sensitivity function to the percentage influence. Hover either panel to read
every temperature at a time. The third panel is the **composition** of the influences of all
parameters, one 100%-stacked bar per time interval and one strip per temperature, the selected
parameter highlighted; it shows the influence at each time, or over $[0, t]$ when the horizontal
slider is at its last stop. Hover a bar for its composition. *Same y-scale for every parameter* keeps the bottom axis fixed while
the parameter changes, so magnitudes compare; the influences are always on $[0, 100\%]$.

For the output $v$ (the measured $y$, or the conversion $\alpha$) at temperature $T$:
- **Sensitivity function** $s_j(t;T) = \partial v(t;T)/\partial\ln\theta_j$, central differences
  of the ODE solution: the first-order change of $v$ per relative change of $\theta_j$ alone
  ($0.01\,s_j$ for +1%). For $k_1 = \ln A$ the curve is $\partial v/\partial k_1 =
  \partial v/\partial\ln A$, the same relative sensitivity, now to $A$.
- **1 SD effect.** On the current design the log-estimates have covariance
  $\Sigma = \sigma^2 M^{-1}$, with $\sigma$ from the sidebar. They are strongly correlated, so they
  cannot be perturbed one at a time. The effect $e_j = (\Sigma s)_j/\sigma_j$ is the expected
  change of $v$ when $\hat\theta_j$ is one SD off and the other estimates follow it through their
  correlations. It never exceeds the SD $\sqrt V$, $V = s^\top \Sigma s$, of the linearised
  prediction (dotted), and does not change when another parameter is re-expressed (e.g. the
  reference of the rate). Parameters held fixed have no uncertainty, hence no effect; through
  their correlations $C_0$ and $L_0$ do have one on $\alpha$.
- **% influence at t**: $\pi_j(t;T) = s_j^2/\sum_k s_k^2$, which parameter dominates at each time.
  A ratio, it does not depend on the size of the (equal, relative) perturbation, and the
  influences of all parameters add up to 100%. It is undefined (a gap) where no parameter has any
  effect.
- **% influence over [0, t]** integrates each square first:
  $\Pi_j(t;T) = \int_0^t s_j^2\,d\tau \big/ \int_0^t \sum_k s_k^2\,d\tau$, the influence on the
  trajectory so far, the derivative-based counterpart of the generalised (time-integrated)
  Sobol' index. It settles where the influence at $t$ jumps because every effect is small.
  The influences use the sensitivity functions, not the 1 SD effects, whose squares do not add up
  to $V$: correlated parameters explain the same variance.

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
N_PLOT = 801                 # output points of the trajectories
N_SEND = 401                 # of which at most this many are drawn
N_BARS = 40                  # time intervals of the compositional bars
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
    for k, v in (("output", "y"), ("horizon", t_h), ("storage", True)):
        seed(P + k, v)
    # the horizon follows the study duration until the user picks another one
    if ss.get(P + "horizon_th") != t_h:
        if ss.get(P + "horizon_th") is None or ss[P + "horizon"] == ss[P + "horizon_th"]:
            ss[P + "horizon"] = t_h
        ss[P + "horizon_th"] = t_h
    ss[P + "horizon"] = min(float(ss[P + "horizon"]), H_max)
    c1, c2, c3 = st.columns([1, 1, 1.4], vertical_alignment="bottom")
    output = c1.radio("Output", list(OUTPUTS), format_func=OUTPUTS.get, key=P + "output",
                      horizontal=True,
                      help="y = C0 − (C0 − L0)·α is what is measured. α is the state of the ODE: "
                           "C0 and L0 have no effect on it. The design panel always shows y.")
    H = c2.number_input(f"Plot up to t{unit}", min_value=1e-6, max_value=H_max, format="%g",
                        key=P + "horizon",
                        help="Both panels cover [0, t]; it follows the study duration until "
                             f"changed. At most {HORIZON_MAX}× the longer of the study duration "
                             "and the prediction time.")
    show_sto = c3.toggle(f"Storage curve ({fmt_T(ctx.T_pred)})", key=P + "storage",
                         help="Add the storage temperature of the sidebar (dashed), unless it is "
                              "already one of the study's.")
    return output, float(H), show_sto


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


def _measures(*, t, keys, params, names, v, E_rel, rel, E_sd, V, sd_keys, sd_why, E_runs_rel,
              E_runs_sd, run_temp, run_t, lnA_key):
    """The measures of the horizontal slider, left to right: [{id, label, axis, desc, why,
    titles, shorts, curves, runs, missing, percent, bound}], curves {key: (rows, nt)} on the
    plotting times t, runs {key: value per dot}. E_runs_*: (dots, ·) rows of the drawn runs,
    run_temp / run_t: their temperature rows and times."""
    n_dots = len(run_t)

    def per_key(E, ks, runs_E):
        curves = {k: E[..., ks.index(k)] for k in ks}
        runs = {k: runs_E[:, ks.index(k)] if n_dots else np.zeros(0) for k in ks}
        return curves, runs

    no_alpha = {k: f"{names[k]} has no effect on α (only on y = C0 − (C0 − L0)·α)."
                for k in params if k not in rel}
    d_sens = (lambda k: f"∂{v}/∂k1" if k == lnA_key else f"∂{v}/∂ln {names[k]}")
    Pi = 100 * lsa.shares(E_rel)
    Pi_cum = 100 * lsa.cumulative_shares(t, E_rel)
    Pi_runs = 100 * lsa.shares(E_runs_rel) if n_dots else None
    # cumulative shares at the runs: the curve of the run's temperature at the run's time
    cum_runs = (np.array([[np.interp(tr, t, Pi_cum[r, :, j]) for j in range(len(rel))]
                          for r, tr in zip(run_temp, run_t)]) if n_dots else None)

    out = []
    c, r = per_key(E_rel, rel, E_runs_rel)
    out.append(dict(
        id="sens", label="Sensitivity function", axis=f"∂{v}/∂ln θ", percent=False,
        titles={k: f"Sensitivity function {d_sens(k)}" for k in rel},
        shorts={k: d_sens(k) for k in rel}, curves=c, runs=r, missing=no_alpha, why=None,
        desc=f"Change of {v} per relative change of the parameter alone (×0.01 for +1%), the "
             "others held at the sidebar's values."))
    if E_sd is not None:
        c, r = per_key(E_sd, sd_keys, E_runs_sd)
        missing = {k: f"{names[k]} is held fixed: no uncertainty, no 1 SD effect."
                   for k in params if k not in sd_keys}
    else:
        c, r, missing = {}, {}, {}
    out.append(dict(
        id="sd", label="1 SD effect", axis=f"Δ{v} for 1 SD", percent=False, why=sd_why,
        titles={k: f"Effect of 1 SD of the NLS estimate of {names[k]} on {v}" for k in sd_keys},
        shorts={k: f"Δ{v}" for k in sd_keys}, curves=c, runs=r, missing=missing,
        bound=None if V is None else np.sqrt(V),
        desc=f"First-order change of {v} when the NLS estimate is one SD off on the current design "
             "and the other estimates follow it through their correlations (σ from the sidebar)."))
    c, r = per_key(Pi, rel, Pi_runs)
    out.append(dict(
        id="share", label="% influence at t", axis="influence [%]", percent=True, why=None,
        titles={k: f"Influence of {names[k]} at each time: s²/Σ s² [%]" for k in rel},
        shorts={k: "influence" for k in rel}, curves=c, runs=r, missing=no_alpha,
        desc="Share of the parameter in the squared sensitivity functions at each time: the "
             "influences of all parameters add up to 100%. Gaps: no parameter has any effect."))
    c, r = per_key(Pi_cum, rel, cum_runs)
    out.append(dict(
        id="cum", label="% influence over [0, t]", axis="influence over [0, t] [%]", percent=True,
        why=None, titles={k: f"Cumulative influence of {names[k]} over [0, t] [%]" for k in rel},
        shorts={k: "influence [0, t]" for k in rel}, curves=c, runs=r, missing=no_alpha,
        desc="Share of the parameter in the squared sensitivity functions integrated over [0, t]: "
             "the influence on the trajectory so far, which settles where the influence at t "
             "jumps because every effect is small."))
    return out


def render(ctx):
    P = f"p:{ctx.preset.key}:sa_"
    temps = sorted(state.store()["on"])
    if not temps:
        st.info("No temperatures in the study: add one in the Design tab.")
        return
    output, H, show_sto = _controls(ctx, P)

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
    Sigma, sd_why = _covariance(ctx, runs, reexpress(S_runs_y)[:, fi], free)
    if sd_why:
        sd_why = "Needs the NLS covariance of the current design. " + sd_why

    # sensitivity functions (k1 = ln A plotted as ∂v/∂k1) of the parameters acting on the output;
    # 1 SD effects of the free ones (L0, C0 act on α through their correlations)
    w_sens = _scales(ctx, keys, mode)
    rel = [k for k in keys if not (output == "x" and k in ("L0", "C0"))]
    rc = [keys.index(k) for k in rel]
    sd_keys = free if Sigma is not None else []
    params = [k for k in keys if k in rel or k in sd_keys]
    names = {k: ctx.name(k, ref, mode) for k in keys}

    extra = [ctx.T_pred] if show_sto and ctx.T_pred not in temps else []
    T_all = tuple(temps + extra)
    sub = _substeps(ctx, H)
    t, _, S = cache.trajectory_sens(*ctx.model_args, T_all, H, tuple(keys), output, N_PLOT, sub)
    Y = cache.trajectory_sens(*ctx.model_args, T_all, H, tuple(keys), "y", N_PLOT, sub)[1]
    S_rep = reexpress(S)
    E_rel = S_rep[..., rc] * w_sens[rc]
    E_sd, V = lsa.correlated_effects(S_rep[..., fi], Sigma) if Sigma is not None else (None, None)

    S_runs = S_runs_y if output == "y" else _run_sens(ctx, runs, keys, output)
    S_runs_rep = reexpress(S_runs) if runs else None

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
                       "in the sensitivity functions and the influences reflects the reference "
                       "rather than the kinetics. The 1 SD effects do not depend on it.")
    if not np.isfinite(lsa.shares(E_rel[:len(temps)])).any():
        st.info(f"No parameter has any effect on the output over [0, {H:g}]: the reaction has "
                "not started or is already complete at every included temperature.")

    # the distinct runs within [0, H]: one dot each, sized by its replicates
    y_nodes = cache.editor_curves(*ctx.model_args, tuple(temps), *ctx.grid_args)[2]
    dots, run_rows, run_t = [], [], []
    for (T, i) in sorted(set(runs)):
        t_r = float(ctx.grid.node_times([i])[0])
        if t_r <= H * (1 + 1e-9):
            dots.append({"T": T, "t": t_r, "n": runs.count((T, i)),
                         "y": float(y_nodes[temps.index(T), i])})
            run_rows.append(runs.index((T, i)))
            run_t.append(t_r)
    run_rows = np.array(run_rows, int)
    # the cumulative influence of a run is read on its temperature's curve
    run_temp = np.array([temps.index(d["T"]) for d in dots], int)

    S_dots = S_runs_rep[run_rows] if len(run_rows) else np.zeros((0, len(keys)))
    E_runs_rel = S_dots[:, rc] * w_sens[rc]
    E_runs_sd = lsa.correlated_effects(S_dots[:, fi], Sigma)[0] if Sigma is not None else None
    measures = _measures(t=t, keys=keys, params=params, names=names,
                         v="y" if output == "y" else "α", E_rel=E_rel, rel=rel, E_sd=E_sd, V=V,
                         sd_keys=sd_keys, sd_why=sd_why, E_runs_rel=E_runs_rel,
                         E_runs_sd=E_runs_sd, run_temp=run_temp, run_t=run_t,
                         lnA_key="kref" if mode == "lnA" else None)

    # compositional bars: the influences of all parameters, one bar per time interval, at its
    # middle (influence at t) or accumulated to its end (influence over [0, t])
    idx = np.unique(np.linspace(0, len(t) - 1, N_BARS + 1).round().astype(int))
    bars = {"keys": rel, "edges": num(t[idx], 7),
            "point": num(100 * lsa.shares(E_rel[:, (idx[:-1] + idx[1:]) // 2]), 4),
            "cum": num(100 * lsa.cumulative_shares(t, E_rel)[:, idx[1:]], 4)}

    # thin for transport (the run values come from the full grid)
    keep = np.unique(np.r_[np.linspace(0, len(t) - 1, min(len(t), N_SEND)).round().astype(int)])
    for m in measures:
        m["curves"] = {k: num(c[:, keep]) for k, c in m["curves"].items()}
        m["runs"] = {k: num(r) for k, r in m["runs"].items()}
        m["bound"] = None if m.get("bound") is None else num(m["bound"][:, keep])
    y_pred = cache.prediction(*ctx.model_args, ctx.t_pred, ctx.T_pred, tuple(keys))[0]
    sensitivity_view({
        "t": num(t[keep], 7), "H": float(H), "t_h": float(ctx.grid.t_h), "unit": ctx.unit,
        "temps": [float(T) for T in temps], "storage": float(extra[0]) if extra else None,
        "y": num(Y[:, keep]), "C0": float(ctx.knobs[3]), "L0": float(ctx.knobs[2]),
        "runs": dots,
        "pred": ({"t": float(ctx.t_pred), "T": float(ctx.T_pred), "y": float(y_pred)}
                 if ctx.t_pred <= H * (1 + 1e-9) else None),
        "params": [{"key": k, "name": names[k], "ci": keys.index(k)} for k in params],
        "measures": measures, "bars": bars,
    }, key=f"sensitivity_view_{ctx.preset.key}")

    rate = reference_text(ctx, ev)
    if ev.res is None and ctx.rate_mode not in ("lnA", "plain"):
        rate += f" Sensitivities use k_ref at the design's mean temperature T̄ = {ev.Tbar:.1f} °C."
    st.caption(f"Parameters in the parameterisation of the estimators. {rate} {len(runs)} runs on "
               f"{len(set(T for T, _ in runs))} temperatures"
               + (f"; dashed: the storage temperature {fmt_T(extra[0])}" if extra else "")
               + (f"; grey band: beyond the study (t > {ctx.grid.t_h:g})"
                  if H > ctx.grid.t_h else "")
               + ". Hover for every temperature's values at a time.")
