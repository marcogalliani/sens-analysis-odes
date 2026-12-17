"""Local sensitivity analysis: which parameter moves the trajectory, and where along it.

Everything is a first derivative at the current θ, so no prior on the parameters is needed (contrast
the variance-based global analysis of docs/sens-analysis/sb_gsa.R). For an output v (the measured y,
or the conversion α) at temperature T and time t, with the sensitivities s_j = ∂v/∂ln θ_j of
model.sensitivities, two kinds of perturbation.

The same small change of every parameter (+1%: w_j = 0.01),

    effect      e_j(t; T) = w_j·s_j(t; T)              first-order change of v, ln θ_j moved by w_j
    share       π_j(t; T) = e_j² / Σ_k e_k²             which parameter dominates at (T, t)
    cumulative  Π_j(τ; T) = ∫₀^τ e_j² dt / ∫₀^τ Σ_k e_k² dt   the share over [0, τ]
    RMS effect  δ_j = √(mean of e_j² over the window)    (Brun et al. 2001, δ^msqr)

The shares add up to 1. Π_j over a window is the derivative-based counterpart of the generalised
(time-integrated) index of sb_gsa.R, and as a function of τ it is "history aware": it does not jump
around where every sensitivity is small.

The uncertainty of the estimates (1 SD): the log-estimates have covariance Σ (NLS: σ²M⁻¹), which
is far from diagonal, so they cannot be perturbed one at a time. The linearised prediction
v̂ = v + sᵀ(ln θ̂ − ln θ) has variance V = sᵀΣs, and

    effect      e_j = (Σs)_j / σ_j = E[Δv | Δln θ_j = σ_j]   θ̂_j one SD off, the other estimates
                                                         following it through their correlations
    index       e_j² / V = corr(v̂, ln θ̂_j)² ∈ [0, 1]   the part of Var v̂ that θ̂_j accounts for

The index is the first-order Sobol' index of a linear model with correlated Gaussian inputs
(Kucherenko, Tarantola & Annoni 2012); cumulative and window versions integrate e_j² and V
separately, as above. With correlated estimates the indices do not add up to 1 (correlated
parameters account for the same variance); with independent ones e_j = σ_j·s_j and the index is
the share π_j. Unlike σ_j·s_j, the index of a parameter does not change when another parameter is
re-expressed (the rate, reparam.RATE_MODES), and |e_j| ≤ √V.

Sensitivities are computed with k_ref at a fixed base temperature and re-expressed in the reported
parameterisation (reparam.rate_jacobian) as S·A, A = ∂ln θ_base/∂ln θ_reported, exactly as the
estimators' information is.
"""

import numpy as np

from .reparam import rate_jacobian

PERTURBATION = 0.01          # size of the "+1%" perturbation of every log-parameter


def reported(S, keys, theta, T_base_C, mode="k", ref=None, T_to_C=None):
    """Sensitivities S[..., keys] w.r.t. ln θ_base (k_ref = θ[0] = k(T_base_C)) re-expressed
    w.r.t. the reported log-parameters (reparam.RATE_MODES): S·A."""
    return np.asarray(S, float) @ rate_jacobian(list(keys), theta, T_base_C, mode, ref, T_to_C)


def reporting(rate_mode, res, Tbar_C):
    """(mode, ref, T_to) for `reported`, the parameterisation the correlations report: the rate
    mode, its reference (ln α_r, ln(1−α_s), T_r) from the NLS correlations `res`
    (estimators.correlation_matrices, None when they cannot be computed) and, for k_ref without
    an optimal reference temperature (no correlations, k_ref or Ea fixed), the temperature it is
    reported at, the design's mean T̄."""
    if rate_mode in ("lnA", "plain"):
        return rate_mode, None, None
    if res is not None and res.ref is not None:
        return res.mode, res.ref, None
    return "k", None, Tbar_C


def trapezoid_weights(t):
    """Weights ω of the trapezoid rule on the nodes t: ∫f dt ≈ Σ ω_i f(t_i)."""
    t = np.asarray(t, float)
    if len(t) < 2:
        return np.zeros(len(t))
    dt = np.diff(t)
    return 0.5 * (np.r_[dt, 0.0] + np.r_[0.0, dt])


def _ratio(num, den):
    """num / den[..., None], NaN where the denominator is (numerically) zero: a share is undefined
    where no parameter has any effect (e.g. α at t = 0 with a known initial condition)."""
    den = np.asarray(den, float)
    tiny = 1e-24 * max(float(np.nanmax(den, initial=0.0)), 1e-300)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den[..., None]
    return np.where((den > tiny)[..., None], out, np.nan)


def shares(E, V=None):
    """e²/total along the last axis (parameters): the share π = e²/Σ e² (V None), or the index
    e²/V of the correlated effects of correlated_effects."""
    E2 = np.asarray(E, float) ** 2
    return _ratio(E2, E2.sum(-1) if V is None else np.asarray(V, float))


def _cumulative(t, F):
    """∫₀^τ F dt by the trapezoid rule at every node τ of t, time on axis −2 of F (…, nt, P)."""
    seg = 0.5 * (F[..., 1:, :] + F[..., :-1, :]) * np.diff(t)[:, None]
    return np.concatenate([np.zeros_like(F[..., :1, :]), np.cumsum(seg, axis=-2)], axis=-2)


def cumulative_shares(t, E, V=None):
    """Π(τ) = ∫₀^τ e² / ∫₀^τ total at every node τ of t (total: Σ e², or V); E has time on
    axis −2 (…, nt, P), V is (…, nt)."""
    t = np.asarray(t, float)
    cum = _cumulative(t, np.asarray(E, float) ** 2)
    den = cum.sum(-1) if V is None else _cumulative(t, np.asarray(V, float)[..., None])[..., 0]
    return _ratio(cum, den)


def window_integrals(t, E):
    """∫₀^H e_j² dt per temperature and parameter (nT, P), H = t[-1]."""
    return np.einsum("i,tip->tp", trapezoid_weights(t), np.asarray(E, float) ** 2)


def summary(t, E, V=None):
    """Measures of the effects E (nT, nt, P) over the window [0, t[-1]] and every temperature:

      share_T     (nT, P)  Π_j over the window, per temperature (the index, with V)
      share       (P,)     Π_j over the window and all temperatures together
      rms         (P,)     δ_j = √(Σ_T ∫ e_j² dt / (nT·H))
      peak        (P,)     the signed effect of largest |e_j|, and where: peak_T (temperature
                           index), peak_t (time)
      sd_rms      float    with V only: the RMS of √V, the SD of v̂, over the window
    """
    t, E = np.asarray(t, float), np.asarray(E, float)
    I = window_integrals(t, E)
    nT, nt, P = E.shape
    H = float(t[-1] - t[0]) if nt > 1 else 0.0
    den = (I.sum(-1) if V is None
           else np.einsum("i,ti->t", trapezoid_weights(t), np.asarray(V, float)))
    flat = np.abs(E).reshape(nT * nt, P).argmax(0)
    iT, it = np.divmod(flat, nt)
    out = {
        "share_T": _ratio(I, den),
        "share": _ratio(I.sum(0), den.sum()),
        "rms": np.sqrt(I.sum(0) / (nT * H)) if H > 0 else np.full(P, np.nan),
        "peak": E[iT, it, np.arange(P)],
        "peak_T": iT,
        "peak_t": t[it],
    }
    if V is not None:
        out["sd_rms"] = float(np.sqrt(den.sum() / (nT * H))) if H > 0 else np.nan
    return out


def correlated_effects(S, Sigma):
    """(E, V) of correlated uncertain estimates, for an output with sensitivities S (…, P) to the
    log-parameters of the covariance Sigma (P, P): e_j = (Σs)_j/σ_j, the expected change of the
    output when ln θ̂_j is one SD off and the other estimates follow it, and V = sᵀΣs, the variance
    of the linearised prediction."""
    S, Sigma = np.asarray(S, float), np.asarray(Sigma, float)
    sd = np.sqrt(np.clip(np.diag(Sigma), 0.0, None))
    U = S @ Sigma
    with np.errstate(invalid="ignore", divide="ignore"):
        E = np.where(sd > 0, U / np.where(sd > 0, sd, 1.0), np.nan)
    return E, np.clip(np.einsum("...i,...i->...", S, U), 0.0, None)


def nls_covariance(S_runs, sigma, rcond=1e-12):
    """Σ = σ²(SᵀS)⁻¹, the NLS covariance of the log-parameters, from the sensitivities of the
    measured y at the runs (one row per run, replicates repeated). None when the information SᵀS
    is singular relative to its largest eigenvalue: the design cannot identify the parameters."""
    S = np.asarray(S_runs, float)
    if S.ndim != 2 or S.shape[1] == 0 or S.shape[0] < S.shape[1] or not np.isfinite(S).all():
        return None
    M = S.T @ S
    ev = np.linalg.eigvalsh(M)
    if ev[0] <= rcond * max(ev[-1], 1e-300):
        return None
    Sigma = float(sigma) ** 2 * np.linalg.inv(M)
    return 0.5 * (Sigma + Sigma.T)


def run_summary(E_runs):
    """(share, rms) over the runs of a design, one row of effects per run (replicates repeated):
    Brun et al.'s measures at the observations. With w = 1 the RMS is √(M_jj/N), M the NLS
    information, and the shares are diag M / tr M."""
    E2 = np.asarray(E_runs, float) ** 2
    if not len(E2):
        P = E2.shape[-1] if E2.ndim == 2 else 0
        return np.full(P, np.nan), np.full(P, np.nan)
    return _ratio(E2.sum(0), E2.sum()), np.sqrt(E2.mean(0))
