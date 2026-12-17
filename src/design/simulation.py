"""c-optimality by simulation: the variance of the prediction over parameter draws.

The delta method scores a design by Var ŷ ≈ σ² gᵀM⁻¹g, linear in the parameters. Here instead the
parameters are drawn from the local NLS sampling distribution of the design, as in AccelStab's
"hybrid frequentist-Bayesian" prediction intervals,

    ln θ = ln θ₀ + δ,    δ ~ t_ν(0, Σ),    Σ = σ²M⁻¹,    ν = runs − free parameters,

the ODE is solved at the storage temperature for every draw, and the criterion is the sample
variance of y(t_pred, T_pred). The covariance is still the linearised (Cramér–Rao) one; what the
simulation adds is the nonlinear propagation of that uncertainty to the prediction (and the heavier
tails of the t). Draws are taken in the log-parameters, which keeps every parameter positive; the
rate re-expressions (reparam) and the parameters held fixed enter through the Jacobian A of the
InfoModel, δ_base = A_free·δ_reported, so the rate mode does not change the draws.

Speed: the same standardised draws (common random numbers) are used for every design, so the
criterion is a deterministic, smooth function of the design and two designs are compared without
Monte Carlo noise in their difference; the draws are scrambled Sobol points (quasi-Monte Carlo),
which estimate the variance of a smooth prediction far more accurately than as many pseudo-random
draws; all draws of a batch of designs are integrated together in one vectorised RK4
(model.solve.final_states, with a fast path for the SB rate law); and the number of RK4 steps is
calibrated once, as the smallest that changes the variance by less than a relative 1e-3 when
doubled, below the Monte Carlo error of the draws.
"""

import numpy as np
from scipy.stats import chi2, norm, qmc

from ..model.solve import final_states


def standard_draws(n_free, df, n_draws, seed=0):
    """(Z, W): Z (D, n_free) standard normal and W (D,) the t-scale √(ν/χ²_ν) (1 for ν = None,
    Gaussian draws), from D = n_draws rounded up to a power of 2 scrambled Sobol points. δ = W·L z
    is then t_ν(0, LLᵀ)."""
    m = max(1, int(np.ceil(np.log2(max(int(n_draws), 2)))))
    u = qmc.Sobol(n_free + 1, scramble=True, seed=seed).random_base2(m)
    u = np.clip(u, 1e-12, 1 - 1e-12)
    Z = norm.ppf(u[:, :n_free])
    W = np.ones(len(u)) if df is None else np.sqrt(df / chi2.ppf(u[:, n_free], df))
    return Z, W


class PredictionDraws:
    """Simulated prediction variance of designs, with fixed draws (common random numbers).

    par, theta: the model and θ₀ with k_ref = θ[0] at T_base_C; keys: the estimable parameters
    (the rows of the base information); n_free: the free parameters drawn; df: ν of the t draws
    (None: Gaussian); sigma: the measurement noise SD (Σ = σ²M⁻¹, so the result depends on σ, not
    only through a factor σ²)."""

    def __init__(self, par, theta, keys, t_pred, T_pred_C, T_base_C, sigma, n_free, df,
                 n_draws=1024, seed=0, n_steps=64):
        self.par = par
        self.theta = np.asarray(theta, float)
        self.cols = [par.pkeys.index(k) for k in keys]
        self.t_pred = max(float(t_pred), 0.0)
        self.Tk, self.Tref = float(T_pred_C) + 273.15, float(T_base_C) + 273.15
        self.sigma = float(sigma)
        self.df = df
        self.Z, self.W = standard_draws(n_free, df, n_draws, seed)
        self.n_steps = int(n_steps)

    @property
    def n_draws(self):
        return len(self.W)

    def predict(self, delta):
        """y(t_pred, T_pred) for log-offsets delta (..., len(keys)) of θ₀."""
        shape = delta.shape[:-1]
        d = delta.reshape(-1, delta.shape[-1])
        thetas = np.repeat(self.theta[:, None], len(d), axis=1)
        thetas[self.cols] *= np.exp(d.T)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x = final_states(self.par, thetas, np.full(len(d), self.Tk), self.Tref, self.t_pred,
                             self.n_steps)
            a, c = self.par.obs(thetas)
            return (a + c * x).reshape(shape)

    def offsets(self, Mf, Af):
        """Log-offsets (B, D, len(keys)) of the draws for designs with free-parameter information
        Mf (B, F, F) and Jacobians Af (B, P, F); NaN for a singular design."""
        Mf, Af = np.asarray(Mf, float), np.asarray(Af, float)
        B, F = Mf.shape[0], Mf.shape[-1]
        L = np.full((B, F, F), np.nan)
        for b in range(B):
            try:
                Lm = np.linalg.cholesky(Mf[b])                 # M = Lm Lmᵀ ⇒ Σ^½ = σ Lm⁻ᵀ
                L[b] = self.sigma * np.linalg.inv(Lm).T
            except np.linalg.LinAlgError:
                pass
        dz = self.W[:, None] * self.Z                          # (D, F)
        rep = np.einsum("df,bgf->bdg", dz, L)                  # Σ^½ z, reported coordinates
        return np.einsum("bdf,bpf->bdp", rep, Af)              # base log-parameters

    def variance(self, Mf, Af):
        """Simulated Var ŷ (B,) of each design; inf for a singular design or a non-finite draw."""
        delta = self.offsets(Mf, Af)
        out = np.full(len(delta), np.inf)
        ok = np.isfinite(delta).all(axis=(1, 2))
        if ok.any():
            y = self.predict(delta[ok])
            v = np.var(y, axis=1, ddof=1)
            out[ok] = np.where(np.isfinite(y).all(axis=1), v, np.inf)
        return out

    def calibrate(self, Mf, Af, tol=1e-3, start=16, max_steps=4096):
        """Set n_steps to the smallest power-of-2 multiple of `start` whose variance (for the
        designs Mf, Af) changes by less than a relative `tol` when the steps are doubled.
        Returns n_steps."""
        if self.t_pred == 0:
            self.n_steps = 1
            return 1
        delta = self.offsets(Mf, Af)
        delta = delta[np.isfinite(delta).all(axis=(1, 2))]
        if not len(delta):
            return self.n_steps
        self.n_steps = int(start)
        v = np.var(self.predict(delta), axis=-1, ddof=1)
        while self.n_steps < max_steps:
            self.n_steps *= 2
            v2 = np.var(self.predict(delta), axis=-1, ddof=1)
            if np.all(np.abs(v2 - v) <= tol * np.abs(v2)):
                self.n_steps //= 2                              # the coarser one already passed
                break
            v = v2
        return self.n_steps


def design_information(S, temps_C, runs_idx, model):
    """(Mf (1, F, F), Af (1, P, F)) of a design [(temperature index, node), …] in the reported
    free parameters, as criteria.design_metrics builds it; None for an empty design."""
    if not runs_idx:
        return None
    s = np.array([S[ti, i] for ti, i in runs_idx])
    used = sorted({ti for ti, i in runs_idx if i > 0})
    Tbar = float(np.mean([temps_C[ti] for ti in used])) if used else float(model.T_base)
    Mf, _ = model.transform((s.T @ s)[None], [Tbar])
    return Mf, model.jacobian([Tbar])
