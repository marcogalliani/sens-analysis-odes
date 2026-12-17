"""Local (asymptotic) covariances of three estimators of the ODE parameters.

  NLS        nls.fisher_bm             NLS on the exact solution, the Cramér–Rao bound (no λ)
  profiling  tracking.profiling_bm     generalized profiling: penalty only in the inner problem
  penalized  tracking.penalized_bm     penalized outer objective (envelope-theorem sandwich)

Each returns the (bread, meat) pair (B, M) of Σ = B⁻¹ M B⁻¹ with σ² factored out; only
correlations and ratios are reported, so the noise level cancels and λ is the knob that separates
the estimators.
"""

from .correlations import ESTIMATORS, CorrelationResult, correlation_matrices
from .nls import fisher_bm, outputs
from .tracking import blocks, penalized_bm, profiling_bm

__all__ = ["ESTIMATORS", "CorrelationResult", "blocks", "correlation_matrices", "fisher_bm",
           "outputs", "penalized_bm", "profiling_bm"]
