"""Optimality criteria and design summaries under the NLS information.

Designs are locally optimal at the current θ. The kinetics are fixed by k_ref = k(T*) at a fixed
internal T* and Ea, so a design change never changes the system; estimation then reports the rate in
the chosen parameterisation (reparam.RATE_MODES). Candidate designs are scored with k_ref centred at
each design's own T̄, a closed-form proxy of the reference temperature that zeroes ρ(k_ref, Ea). The D- and
c-criteria are invariant to that choice when all parameters are free (det A is a constant, and the
prediction does not depend on how θ is written); the A- and decorrelation criteria, and anything
with a parameter held fixed, are not, and are evaluated in the reported parameterisation.
"""

from dataclasses import dataclass

import numpy as np

from ..numerics import corr
from ..reparam import rate_jacobian_batch

CRITERIA = {
    "D": "D-optimal — max det M (smallest joint confidence volume)",
    "A": "A-optimal — min tr Σ (smallest summed relative variances)",
    "c": "c-optimal — min Var of the prediction at the storage condition",
    "csim": "c-optimal by simulation — min Var of the prediction over parameter draws",
    "decor": "Decorrelation — min mean ρ² over parameter pairs",
}


@dataclass(frozen=True)
class InfoModel:
    """How base information (log-parameters `keys`, k_ref at T_base) becomes the information about
    the free REPORTED parameters (rate re-expressed by `mode`/`ref`, then restricted to `free`)."""
    keys: tuple
    free: tuple
    theta: tuple
    T_base: float
    mode: str = "k"
    ref: tuple | None = None

    def transform(self, Ms, Tbars, g=None):
        """(Mf, gf) for a batch of base information matrices Ms (B, P, P) of designs with mean
        temperatures Tbars, and the prediction gradient g (P,) re-expressed the same way."""
        Ms = np.asarray(Ms, float)
        A = rate_jacobian_batch(list(self.keys), np.asarray(self.theta, float), self.T_base,
                                Tbars, self.mode, self.ref)
        fi = [self.keys.index(k) for k in self.free]
        Mf = (np.transpose(A, (0, 2, 1)) @ Ms @ A)[:, fi][:, :, fi]
        gf = None if g is None else np.einsum("bji,j->bi", A, np.asarray(g, float))[:, fi]
        return Mf, gf

    def jacobian(self, Tbars):
        """A_free (B, P, F) = ∂ln θ_base/∂ln θ_reported restricted to the free reported
        parameters: maps a step of the free reported parameters to the base log-parameters."""
        A = rate_jacobian_batch(list(self.keys), np.asarray(self.theta, float), self.T_base,
                                Tbars, self.mode, self.ref)
        return A[:, :, [self.keys.index(k) for k in self.free]]


def criterion(Mf, crit, gf=None):
    """Value to MINIMISE for a batch of free-parameter information matrices; inf if singular.
    D: −log det M.  A: tr M⁻¹.  c: gᵀM⁻¹g.  decor: mean squared off-diagonal correlation."""
    sign, logdet = np.linalg.slogdet(Mf)
    bad = (sign <= 0) | ~np.isfinite(logdet)
    if crit == "D":
        v = -logdet
    else:
        F = Mf.shape[-1]
        safe = np.where(bad[:, None, None], np.eye(F), Mf)
        if crit == "c":
            v = np.einsum("bi,bi->b", gf, np.linalg.solve(safe, gf[..., None])[..., 0])
        else:
            Sig = np.linalg.inv(safe)
            if crit == "A":
                v = np.trace(Sig, axis1=1, axis2=2)
            else:
                sd = np.sqrt(np.clip(np.diagonal(Sig, axis1=1, axis2=2), 1e-300, None))
                R = Sig / (sd[:, :, None] * sd[:, None, :])
                v = (np.sum(R ** 2, axis=(1, 2)) - F) / max(F * (F - 1), 1)
    return np.where(bad, np.inf, v)


def design_metrics(S, temps_C, runs_idx, model, g=None):
    """Summary of a design [(temperature index into S, node), …] under the NLS information, or None
    for an empty design. cvar is gᵀM⁻¹g (multiply by σ² for the prediction variance)."""
    if not runs_idx:
        return None
    s = np.array([S[ti, i] for ti, i in runs_idx])
    used = sorted({ti for ti, i in runs_idx if i > 0})
    Tbar = float(np.mean([temps_C[ti] for ti in used])) if used else float(model.T_base)
    Mf, gf = model.transform((s.T @ s)[None], [Tbar], g)
    out = {"runs": len(runs_idx), "temps": len(used), "Tbar": Tbar, "logdet": -np.inf,
           "trace": np.inf, "cvar": np.inf if g is not None else np.nan,
           "max_rho": np.nan, "rms_rho": np.nan}
    sign, logdet = np.linalg.slogdet(Mf[0])
    if sign <= 0 or not np.isfinite(logdet):
        return out
    Sig = np.linalg.inv(Mf[0])
    C = corr(Sig)
    od = C[~np.eye(len(model.free), dtype=bool)]
    out.update(logdet=float(logdet), trace=float(np.trace(Sig)),
               max_rho=float(np.abs(od).max()) if od.size else 0.0,
               rms_rho=float(np.sqrt(np.mean(od ** 2))) if od.size else 0.0)
    if g is not None:
        out["cvar"] = float(gf[0] @ Sig @ gf[0])
    return out


def efficiency_table(metrics, n_free, sigma=None):
    """Rows comparing designs {name: design_metrics}. Efficiencies are relative to the best design
    in the table for each criterion (1 = best), and read as ratios of numbers of runs:
    D-efficiency (det M / det M_best)^(1/p), A-efficiency tr Σ_best / tr Σ, c-efficiency
    Var_best / Var. With no free parameter only the size of each design is reported."""
    valid = {k: v for k, v in metrics.items() if v is not None}
    best_D = max((v["logdet"] for v in valid.values()), default=-np.inf)
    best_A = min((v["trace"] for v in valid.values()), default=np.inf)
    best_c = min((v["cvar"] for v in valid.values() if np.isfinite(v["cvar"])), default=np.nan)
    rows = []
    for name, v in metrics.items():
        if v is None:
            rows.append({"design": name, "runs": 0})
            continue
        row = {"design": name, "runs": v["runs"], "temperatures": v["temps"],
               "T̄ [°C]": round(v["Tbar"], 1)}
        if not n_free:                       # every parameter held fixed: nothing to compare
            rows.append(row)
            continue
        row["D-eff"] = (float(np.exp((v["logdet"] - best_D) / n_free))
                        if np.isfinite(best_D) and np.isfinite(v["logdet"]) else 0.0)
        row["A-eff"] = float(best_A / v["trace"]) if np.isfinite(v["trace"]) else 0.0
        if np.isfinite(best_c):
            row["c-eff"] = float(best_c / v["cvar"]) if np.isfinite(v["cvar"]) else 0.0
            if sigma is not None:
                row["SD prediction"] = float(sigma * np.sqrt(v["cvar"]))
        row["max |ρ|"] = v["max_rho"]
        row["rms ρ"] = v["rms_rho"]
        rows.append(row)
    return rows
