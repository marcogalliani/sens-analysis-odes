"""Local sensitivity analysis: which parameter moves the trajectories, and where along them.

The measures are defined in src/sensitivity.py. Sensitivities are computed with k_ref at the
preset's fixed T* (so they are cached independently of the design) and re-expressed in the
parameterisation the estimators report (sidebar → Model), with the reference points of the same
cached evaluation as the correlations. The runs of the current design are overlaid; their
sensitivities are the rows of the NLS information (same state nodes, same integration grid), which
also give the covariance of the 1 SD perturbation.
"""

from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

from ... import sensitivity as lsa
from ...reparam import ln_A
from .. import cache, state
from ..plots import dominance_heatmap, fmt_T, ranked_bars, sensitivity_panels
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

**+1% of each parameter.** The **effect** $e_j = 0.01\,s_j$ is the first-order change of $v$ when
$\theta_j$ alone is increased by 1%. For $k_1 = \ln A$ it is $k_1 + 0.01$, i.e. +1% of $A$: a
relative change of a logarithm would depend on the unit of time.
- **Share** $\pi_j(t;T) = e_j^2/\sum_k e_k^2$: which parameter dominates at each point. The
  shares add up to 1.
- **Cumulative** integrates each square over $[0, t]$ first:
  $\Pi_j(t;T) = \int_0^t e_j^2\,d\tau \big/ \int_0^t \sum_k e_k^2\,d\tau$. This is the share over
  the trajectory so far, the derivative-based counterpart of the generalised (time-integrated)
  Sobol' index. It settles where the pointwise share jumps because every effect is small.
- At the runs of the design (output $y$) the shares are $\operatorname{diag}M/\operatorname{tr}M$,
  $M$ the NLS information.

**1 SD of the NLS estimates.** On the current design the log-estimates have covariance
$\Sigma = \sigma^2 M^{-1}$, with $\sigma$ from the sidebar. They are strongly correlated, so they
cannot be perturbed one at a time. The linearised prediction
$\hat v = v + s^\top(\ln\hat\theta - \ln\theta)$ has variance $V = s^\top \Sigma s$: the panel
*all parameters* shows its SD $\sqrt V$.
- The **effect** $e_j = (\Sigma s)_j/\sigma_j$ is the expected change of $v$ when $\hat\theta_j$ is
  one SD off and the other estimates follow it through their correlations. It never exceeds
  $\sqrt V$.
- The **variance explained**
  $e_j^2/V = \operatorname{corr}(\hat v, \ln\hat\theta_j)^2$ is the first-order Sobol' index of
  the linearised model with correlated Gaussian inputs (Kucherenko et al., 2012). Correlated
  parameters explain the same variance, so these indices do not add up to 1. The cumulative
  version is $\int_0^t e_j^2 \big/ \int_0^t V$.

  These measures do not change when another parameter is re-expressed (e.g. the reference of the
  rate). Parameters held fixed have no uncertainty and are left out. At the runs, every free
  parameter explains the same $1/p$ of the variance of the fitted values (an identity of least
  squares), so the run measures are given for +1% only.

**Tables.** *Along the trajectory*: the share (or variance explained) over the plotted window,
for all included temperatures together and for each one; the same at the runs (+1%); the RMS
effect $\delta_j = \sqrt{\overline{e_j^2}}$ (Brun et al., 2001); the largest effect and where it
occurs. *Stability outputs*: the effect on the prediction $\hat y(t_\mathrm{pred})$ at the storage
condition of the sidebar.

**Caveats.** The effects are first-order. A large perturbation, such as 1 SD of a poorly
identified parameter, can leave the linear range, and the actual change then differs.

With +1%, the effect of a parameter is a derivative *at fixed values of the others*, so it depends
on how the others are expressed. With $k_\mathrm{ref}$ at $T_\mathrm{ref}$, $E_a$ is perturbed at
fixed $k(T_\mathrm{ref})$: its effect vanishes at $T = T_\mathrm{ref}$ and changes sign across it.
$T_\mathrm{ref}$ is chosen to zero $\rho(k_\mathrm{ref}, E_a)$ on the current design, so it moves
when the design changes, and the +1% ranking of $k_\mathrm{ref}$ and $E_a$ moves with it. A warning
appears when $T_\mathrm{ref}$ leaves the studied temperatures. With the uncentred
$k_1 = \ln A$, $k_2 = E_a/R$, +1% of either is a large change of the rate at every temperature,
and the two act against each other.
"""

OUTPUTS = {"y": "measured y", "x": "conversion α"}
PERTURBATIONS = {"rel": "+1% of each parameter", "sd": "1 SD of the NLS estimates"}
SHARE_MODES = {"point": "at each time", "cum": "cumulative over [0, t]"}
N_BINS = 80                  # time bins of the heatmap
N_PLOT = 801                 # output points of the trajectories
HORIZON_MAX = 10             # 'Plot up to t' ≤ HORIZON_MAX · max(t_h, t_pred)
RESOLUTION_TOL = 0.01        # relative change of the run sensitivities when the RK4 step is halved


def _plus_one_percent(ctx, keys, mode):
    """w_j of +1%: 0.01 for every log-parameter, except k1 = ln A (AccelStab mode), whose log-step
    is 0.01/|k1| so that k1 itself moves by 0.01, i.e. A by 1%."""
    w = np.full(len(keys), lsa.PERTURBATION)
    if mode == "lnA" and "kref" in keys:
        w[keys.index("kref")] /= max(abs(ln_A(ctx.theta[0], ctx.theta[1], ctx.T_star)), 1e-12)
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
    how = c2.radio("Perturbation", list(PERTURBATIONS), format_func=PERTURBATIONS.get,
                   key=P + "perturb",
                   help="+1%: every parameter changed by the same relative amount, one at a time. "
                        "1 SD: the uncertainty of the NLS estimates on the current design (σ from "
                        "the sidebar), with their correlations.")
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


def _trajectory_table(ctx, how, names, show, labels, sm, sm_all, share_runs, rms_runs, has_runs):
    word = "share" if how == "rel" else "explained"
    rows = []
    for j, (k, name) in enumerate(zip(show, names)):
        row = {"parameter": name}
        if how == "rel":
            row["estimated"] = "yes" if k in ctx.free else "held fixed"
        row[f"{word}, all T"] = sm["share"][j]
        for kT, lab in enumerate(labels):
            row[f"{word}, {lab}"] = sm_all["share_T"][kT, j]
        if has_runs:
            row[f"{word} at the runs"] = share_runs[j]
        row["RMS effect"] = sm["rms"][j]
        if has_runs:
            row["RMS at the runs"] = rms_runs[j]
        row["largest effect"] = sm["peak"][j]
        row["where"] = f"{labels[sm['peak_T'][j]]}, t = {sm['peak_t'][j]:.3g}"
        rows.append(row)
    df = pd.DataFrame(rows)
    cfg = {c: st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0)
           for c in df.columns if c.startswith(word)}
    cfg.update({c: st.column_config.NumberColumn(format="%.3g")
                for c in ("RMS effect", "RMS at the runs", "largest effect")})
    return df, cfg


def _stability(ctx, how, keys, names_of, reexpress, w_rel, Sigma, free):
    """(table, column config, caption, bar names, bar values, SD ŷ or None) of the effects on the
    prediction ŷ at the storage condition. keys: every parameter for +1%, the free ones for 1 SD
    (in the order of Sigma)."""
    unit = f" {ctx.unit}" if ctx.unit else ""
    all_keys = list(ctx.keys)
    y_pred, g = cache.prediction(*ctx.model_args, ctx.t_pred, ctx.T_pred, tuple(all_keys))
    g = reexpress(g)
    where = (f"At the storage condition {fmt_T(ctx.T_pred)}: "
             f"ŷ(t = {ctx.t_pred:g}{unit}) = {y_pred:.4g}.")
    col = f"Δŷ at t = {ctx.t_pred:g}{unit}"
    if how == "rel":
        bar_names = [names_of(k) for k in all_keys]
        bar_values = w_rel * g
        df = pd.DataFrame({"parameter": bar_names,
                           "estimated": ["yes" if k in ctx.free else "held fixed"
                                         for k in all_keys],
                           col + " (first order)": bar_values})
        return df, {}, where, bar_names, bar_values, None
    gf = g[[all_keys.index(k) for k in free]]
    e, V = lsa.correlated_effects(gf, Sigma)
    sd = float(np.sqrt(V))
    alone = np.sqrt(np.diag(Sigma)) * gf
    sd_alone = float(np.sqrt(np.sum(alone ** 2)))
    bar_names = [names_of(k) for k in free]
    df = pd.DataFrame({"parameter": bar_names,
                       col + ", others following": e,
                       "variance explained": e ** 2 / V if V > 0 else np.full(len(e), np.nan),
                       col + ", alone (σ_j·g_j)": alone})
    cfg = {"variance explained": st.column_config.ProgressColumn(
        format="percent", min_value=0.0, max_value=1.0)}
    where += (f" With the NLS covariance of the current design, SD ŷ = {sd:.3g}. Treating the "
              f"estimates as independent would give {sd_alone:.3g}.")
    return df, cfg, where, bar_names, e, sd


def render(ctx):
    P = f"p:{ctx.preset.key}:sa_"
    temps = sorted(state.store()["on"])
    if not temps:
        st.info("No temperatures in the study: add one in the Edit tab.")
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
                       "Showing +1% instead.")
            how = "rel"
    w_rel = _plus_one_percent(ctx, keys, mode)
    if how == "rel":
        show = [k for k in keys if not (output == "x" and k in ("L0", "C0"))]
        cols = [keys.index(k) for k in show]

        def measure(S):
            return reexpress(S)[..., cols] * w_rel[cols], None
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
    E_study, V_study = E[:len(temps)], None if V is None else V[:len(temps)]
    labels = [fmt_T(T) for T in temps] + [f"storage {fmt_T(T)}" for T in extra]

    S_runs = S_runs_y if output == "y" else _run_sens(ctx, runs, keys, output)
    E_runs, V_runs = measure(S_runs) if runs else (np.zeros((0, len(show))), None)
    has_runs = bool(runs) and how == "rel"
    share_runs, rms_runs = lsa.run_summary(E_runs) if has_runs else (None, None)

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
    if how == "rel" and ref is not None and mode in ("k", "single", "two"):
        T_r = float(ref[2])
        if not min(temps) - 0.5 <= T_r <= max(temps) + 0.5:
            st.warning(f"The rate's reference temperature, T_ref = {T_r:.1f} °C, lies outside the "
                       f"included temperatures ({fmt_T(min(temps))} to {fmt_T(max(temps))}). It "
                       "zeroes ρ(k_ref, Ea) on the current design and moves with it. So far from "
                       "the data, +1% of Ea at fixed k(T_ref) is a large change of the rate at "
                       "every included temperature, and the ranking of the rate parameters "
                       "reflects the reference rather than the kinetics. The 1 SD measures do "
                       "not depend on it.")
    if not np.isfinite(lsa.shares(E_study, V_study)).any():
        st.info(f"No parameter has any effect on the output over [0, {H:g}]: the reaction has "
                "not started or is already complete at every included temperature.")

    what = "+1%" if how == "rel" else "1 SD"
    v_name = "y" if output == "y" else "α"
    rate = reference_text(ctx, ev)
    if ev.res is None and ctx.rate_mode not in ("lnA", "plain"):
        rate += f" Sensitivities use k_ref at the design's mean temperature T̄ = {ev.Tbar:.1f} °C."
    if how == "rel" and mode == "lnA" and "kref" in show:
        rate += " +1% of k1 means k1 + 0.01, i.e. +1% of A."
    st.caption(f"Effects of {what} of each parameter, in the parameterisation of the estimators. "
               f"{rate} {len(runs)} runs on {len(set(T for T, _ in runs))} temperatures.")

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
    st.markdown(f"**Effect of each parameter along the trajectories**: first-order Δ{v_name} for "
                + ("+1% of the parameter" if how == "rel" else
                   "its estimate 1 SD off, the others following"))
    st.altair_chart(sensitivity_panels(t, panel_E, temps, panel_names,
                                       storage=extra[0] if extra else None, runs=dots,
                                       y_title=f"Δ{v_name} for {what}", t_label=ctx.t_label("t"),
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

    # heatmap
    idx = np.unique(np.linspace(0, len(t) - 1, N_BINS + 1).round().astype(int))
    word = "share" if how == "rel" else "variance explained"
    if share_mode == "point":
        mid = (idx[:-1] + idx[1:]) // 2
        Pi = lsa.shares(E[:, mid], None if V is None else V[:, mid])
        share_what = word
    else:
        Pi = lsa.cumulative_shares(t, E, V)[:, idx[1:]]
        share_what = f"{word} over [0, t]"
    st.markdown("**Which parameter dominates, and when**: " + {
        ("rel", "point"): "share e_j²/Σ e_k² at each time",
        ("rel", "cum"): "share of the squared effects integrated over [0, t]",
        ("sd", "point"): "variance of the prediction explained, e_j²/V, at each time",
        ("sd", "cum"): "variance explained over [0, t], ∫e_j²/∫V"}[how, share_mode])
    st.altair_chart(dominance_heatmap(t[idx], Pi, labels, names, t_label=ctx.t_label("t"),
                                      what=share_what, mode=theme()))
    st.caption("The stronger the colour (scale above), the more of the "
               + ("squared effect" if how == "rel" else "variance")
               + " the parameter accounts for; blank: no parameter has any effect yet."
               + ("" if how == "rel" else " Correlated parameters explain the same variance, so "
                  "a column does not add up to 100%."))

    # ranked summaries
    sm = lsa.summary(t, E_study, V_study)
    sm_all = lsa.summary(t, E, V)
    df_s, cfg_s, where, bar_names, bar_values, sd_pred = _stability(
        ctx, how, keys if how == "rel" else free, names_of, reexpress, w_rel, Sigma, free)
    unit = f" {ctx.unit}" if ctx.unit else ""
    pred_at = f"at {fmt_T(ctx.T_pred)}, t = {ctx.t_pred:g}{unit}"
    c1, c2, c3 = st.columns(3, gap="medium")
    c1.altair_chart(ranked_bars(names, sm["share"],
                                title=("Share" if how == "rel" else "Variance explained")
                                + " over the plotted window",
                                subtitle=f"all included temperatures, 0 ≤ t ≤ {H:g}",
                                mode=theme()), width="stretch")
    bars_pred = ranked_bars(bar_names, bar_values, signed=True, fmt=".3g",
                            title="Change of the prediction ŷ", subtitle=pred_at,
                            sign_labels=("lowers ŷ", "raises ŷ"), mode=theme())
    if how == "rel":
        if runs:
            c2.altair_chart(ranked_bars(names, share_runs, title="Share at the runs of the design",
                                        subtitle=f"{len(runs)} runs (replicates counted)",
                                        mode=theme()), width="stretch")
        else:
            c2.info("The design has no runs: add samples in the editor to see the share at the "
                    "runs.")
        c3.altair_chart(bars_pred, width="stretch")
    else:
        c2.altair_chart(bars_pred, width="stretch")
        c3.metric(f"SD of ŷ {pred_at}", f"{sd_pred:.3g}",
                  help="√(gᵀΣg): the delta-method SD of the prediction with the NLS covariance "
                       "of the current design, correlations included.")

    df, cfg = _trajectory_table(ctx, how, names, show, labels, sm, sm_all, share_runs, rms_runs,
                                has_runs)
    st.markdown(f"**Along the trajectory** ({v_name}, {what})")
    st.dataframe(df, hide_index=True, width="stretch", column_config=cfg)
    note = [f"Effects in units of {v_name}, over 0 ≤ t ≤ {H:g}. RMS over the window and the "
            "included temperatures" + (", and over the runs (replicates counted)." if has_runs
                                       else ".")]
    if has_runs:
        note.append("The share at the runs is " + (
            "diag M / tr M of the NLS information." if output == "y" else
            "the kinetic block of the NLS information, diag / trace: C0 and L0 have no effect on "
            "α."))
    if how == "sd":
        note.append(f"SD of {v_name}̂, RMS over the window: {sm['sd_rms']:.3g}.")
        if output == "y":
            note.append(f"At the runs every free parameter explains 1/{len(free)} of the variance "
                        "of the fitted values, an identity of least squares.")
    st.caption(" ".join(note))

    st.markdown(f"**Stability outputs** (y at the storage condition, {what})")
    cfg_s.update({c: st.column_config.NumberColumn(format="%.3g") for c in df_s.columns
                  if c.startswith("Δŷ")})
    st.dataframe(df_s, hide_index=True, width="stretch", column_config=cfg_s)
    st.caption(where)
