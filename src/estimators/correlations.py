"""Local correlation matrices of the three estimators for one design."""

from dataclasses import dataclass

import numpy as np

from ..numerics import corr
from ..reparam import choose_reference, rate_jacobian, restricted_cov
from .nls import fisher_bm
from .tracking import blocks, penalized_bm, profiling_bm

ESTIMATORS = ("NLS", "profiling", "penalized")


@dataclass
class CorrelationResult:
    corrs: list          # correlation matrices, in ESTIMATORS order
    covs: list           # covariances of the free (reported) log-parameters, σ² factored out
    eff: list            # tr Σ / tr Σ_NLS: efficiency loss against the Cramér–Rao bound
    free: list           # free parameters (slot keys)
    mode: str            # rate mode used: as asked, or "k" when single/two has nothing to
                         # re-express (k_ref fixed, or m and n both fixed)
    ref: tuple | None    # rate reference (ln α_r, ln(1−α_s), T_r) used, None if none; in mode
                         # "k" (0, 0, T_ref)
    own: list | None     # each estimator's own automatic reference, for comparison
    T_k: float | None    # the T_ref that zeroes ρ(k_ref, Ea) for NLS, whatever the mode


def correlation_matrices(par, theta, temps_C, Tref_C, grid, obs, lam, keys, free,
                         rate_mode="k", alpha_r=None):
    """Correlations of the NLS, profiling and penalized estimators of the `free` parameters.

    θ has k_ref = θ[0] = k(Tref_C), Tref_C the design's mean temperature T̄. obs holds one tuple of
    observed state nodes per temperature in temps_C (replicates repeated). keys are all estimable
    parameters: the information is built for them and restricted to `free` after re-expressing the
    rate (reparam.RATE_MODES; alpha_r None = automatic reference; with nothing to re-express,
    single/two fall back to k_ref at its automatic T_ref). One reference is used for all
    three estimators (chosen on NLS, the bound) so they compare the same parameter; each estimator's
    own automatic choice is returned too — at finite λ the tracking estimators draw on a different
    part of the curve, so their centre differs."""
    keys, free = list(keys), list(free)
    args = (par, theta, temps_C, Tref_C, grid, obs, keys)
    blk = blocks(*args)                      # shared by both tracking sandwiches
    BM = [fisher_bm(*args), profiling_bm(*args, lam, blk=blk), penalized_bm(*args, lam, blk=blk)]
    base = [restricted_cov(B, M, np.eye(len(keys)), keys, free) for B, M in BM]
    k_ref = choose_reference(base[0], free, theta, "k", None, Tref_C)
    mode = rate_mode
    ref = choose_reference(base[0], free, theta, mode, alpha_r, Tref_C)
    if ref is None and mode in ("single", "two"):
        mode, ref = "k", k_ref
    manual = mode == "single" and alpha_r is not None
    own = ([choose_reference(C, free, theta, mode, None, Tref_C) for C in base]
           if ref is not None and not manual else None)
    A = rate_jacobian(keys, theta, Tref_C, mode, ref)
    covs = [restricted_cov(B, M, A, keys, free) for B, M in BM]
    eff = [float(np.trace(C) / np.trace(covs[0])) for C in covs]
    return CorrelationResult([corr(C) for C in covs], covs, eff, free, mode, ref, own,
                             None if k_ref is None else k_ref[2])
