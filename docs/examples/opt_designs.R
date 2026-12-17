#' Optimal design computation
#' - D-optimal: optimize w.r.t. to the determinant of the parameter covariance
#' - A-optimal: optimize w.r.t. to the trace of the parameter covariance
#' - c-optimal: optimize w.r.t. to the variance of a specific qty
#'      (e.g., predicition at a given time)

library(minpack.lm)
library(AccelStab)
library(mvtnorm)
library(parallel)

true_params <- list(c0 = 100, k1 = 45, k2 = 12900, k3 = 3, sd = 5)

pred_t <- 3 # Time to calculate the prediction: 3 years
pred_K <- 5 + 273.15 # Temperature Kelvin for the prediction
LSL <- 50 # Lower Specification

simul <- 10^4
# For drawing the parameters: "Hybrid frequentist-Bayesian"
draw <- 10^4

# Calculate the true concentration:
sb_solution <- function(time, temp, params){
  # time: vector of times at which we're evaluating the solution
  # temp: vector of temperature at which we're evaluating the solution (in K)
  # params: list of parameters of the SB model. It has to contain (c0,k1,k2,k3)
  with(params,
  c0 - c0 * (1 - ((1 - k3) * (1 / (1 - k3) - time * exp(k1 - k2 / temp)))^(1 / (1 - k3)))
  )
}

#' Utility to compute the jacobian of the Sestak-Berggren solution
#' with respect to the ODE parameters
sb_jacobian <- function(time, temp, params) {
  with(params,
  {
    a <- 1 / (1 - k3)
    e <- exp(k1 - k2 / temp)
    u <- 1 - (1 - k3) * time * e
    f <- c0 * u^a
    cbind(
      c0 = u^a,
      k1 = -c0 * time * e * u^(a - 1),
      k2 = c0 * time * e * u^(a - 1) / temp,
      k3 = f * (a^2 * log(u) + a * time * e / u)
    )
  })
}

# Compute to first-order NLS covariance: Hessian computed via Gauss-Newton approximation
# WARNING: The formula is the same used by vcov applied to the nls.lm fit object.
sb_nls_cov <- function(params, DOE, sigma) {
  J <- sb_jacobian(DOE$time, DOE$K, params)
  qrJ <- qr(J)
  if (qrJ$rank < ncol(J)) stop("Design cannot identify all 4 parameters")
  V <- matrix(0, ncol(J), ncol(J))
  V[qrJ$pivot, qrJ$pivot] <- chol2inv(qr.R(qrJ))
  V <- sigma^2 * V
  dimnames(V) <- list(colnames(J), colnames(J))
  V
}
# Compute the variance of the prediction at a given (pred_t, pred_K) time points 
# for a given design
var_pt_prediction <- function(params, DOE, sigma, pred_t, pred_K){
    g <- t(sb_jacobian(pred_t, pred_K, params))
    V <- sb_nls_cov(params, DOE, sigma)

    drop(t(g) %*% V %*% g)
}

# Setup
# --------------------
#' WARNING: all criteria are evaluated at the true parameters, i.e. we compute
#' *locally* optimal designs. In practice the parameters are unknown; this is
#' only for illustration.
theta <- true_params[c("c0", "k1", "k2", "k3")]
sigma <- true_params$sd

N <- 28 # Number of runs: same as DOE1 and DOE2 in Simul_CompareDesigns.R

# Candidate set: the points the optimizer can choose from (with replicates).
# Same region as DOE1/DOE2: 5-35C, monthly pulls up to 6 months.
# At time 0 the response is c0 whatever the temperature, so we keep a single
# time-0 point (its temperature label is irrelevant).
cand <- rbind(
  data.frame(Celsius = 5, time = 0),
  expand.grid(Celsius = seq(5, 35, by = 5), time = (1:6) / 12)
)
cand$K <- cand$Celsius + 273.15

# Design criteria (all to be minimized)
# --------------------
#' D-optimality: log-determinant of the parameter covariance.
#' Invariant to a rescaling of the parameters.
crit_D <- function(params, DOE, sigma) {
  as.numeric(determinant(sb_nls_cov(params, DOE, sigma))$modulus)
}

#' A-optimality: trace of the parameter covariance.
#' The parameters live on very different scales (Var(k2) is ~1e5 times larger
#' than the other variances), so the raw trace is essentially Var(k2). By
#' default we sum the relative variances Var(theta_j) / theta_j^2 instead.
#' Use scale = FALSE for the raw trace.
crit_A <- function(params, DOE, sigma, scale = TRUE) {
  v <- diag(sb_nls_cov(params, DOE, sigma))
  if (scale) v <- v / unlist(params)^2
  sum(v)
}

#' c-optimality: variance of the prediction at (pred_t, pred_K).
crit_c <- function(params, DOE, sigma) {
  var_pt_prediction(params, DOE, sigma, pred_t, pred_K)
}

# Exchange algorithm
# --------------------
#' Exact optimal design with N runs chosen from `cand`, by point exchange
#' (modified Fedorov algorithm, Cook & Nachtsheim 1980):
#' start from N random candidates, then replace one run at a time with the
#' candidate that decreases the criterion the most, until a full pass brings
#' no improvement. Several random starts guard against local optima.
#' Designs that cannot identify all 4 parameters get criterion Inf.
#' start: optional list of starting designs (row indices of `cand`), used on
#' top of the n_start random ones.
optimal_design <- function(crit, params, sigma, cand, N, n_start = 20,
                           max_pass = 50, start = list(), verbose = FALSE) {
  # Same rank check as in sb_nls_cov
  identifiable <- function(idx) {
    qr(sb_jacobian(cand$time[idx], cand$K[idx], params))$rank == length(params)
  }
  eval_idx <- function(idx) {
    if (!identifiable(idx)) return(Inf)
    crit(params, cand[idx, ], sigma)
  }

  # Random starting designs that identify all the parameters
  for (s in seq_len(n_start)) {
    repeat {
      idx <- sample(nrow(cand), N, replace = TRUE)
      if (identifiable(idx)) break
    }
    start <- c(start, list(idx))
  }

  best <- list(value = Inf)
  for (s in seq_along(start)) {
    idx <- start[[s]]
    value <- eval_idx(idx)

    for (pass in seq_len(max_pass)) {
      if (verbose) message(sprintf("start %d, pass %d: %.5g", s, pass, value))
      improved <- FALSE
      for (i in seq_len(N)) {
        values <- vapply(seq_len(nrow(cand)), function(j) {
          idx[i] <- j
          eval_idx(idx)
        }, numeric(1))
        j <- which.min(values)
        if (values[j] < value - 1e-10 * abs(value)) {
          idx[i] <- j
          value <- values[j]
          improved <- TRUE
        }
      }
      if (!improved) break
    }

    if (value < best$value) best <- list(idx = idx, value = value)
  }

  DOE <- cand[sort(best$idx), ]
  rownames(DOE) <- NULL
  list(DOE = DOE, value = best$value, idx = best$idx)
}

# Number of runs per (temperature, month)
design_table <- function(DOE) {
  with(DOE, table(Celsius, months = round(12 * time)))
}

set.seed(123)

# D-optimal design
# --------------------
opt_D <- optimal_design(crit_D, theta, sigma, cand, N)
design_table(opt_D$DOE)

# A-optimal design
# --------------------
opt_A <- optimal_design(crit_A, theta, sigma, cand, N)
design_table(opt_A$DOE)

# c-optimal design
# --------------------
opt_c <- optimal_design(crit_c, theta, sigma, cand, N)
design_table(opt_c$DOE)

# Comparison with the designs of Simul_CompareDesigns.R
# --------------------
DOE1 <- expand.grid(Celsius = c(5, 15, 25, 35), time = c(0:6) / 12)
DOE2 <- expand.grid(Celsius = c(15, 25, 30, 35), time = c(0:6) / 12)
DOE1$K <- DOE1$Celsius + 273.15
DOE2$K <- DOE2$Celsius + 273.15

all_designs <- list(DOE1 = DOE1, DOE2 = DOE2,
  D_opt = opt_D$DOE, A_opt = opt_A$DOE, c_opt = opt_c$DOE)
criteria <- list(D = crit_D, A = crit_A, c = crit_c)

crit_values <- sapply(criteria, function(crit) {
  sapply(all_designs, function(DOE) crit(theta, DOE, sigma))
})

#' Efficiency w.r.t. the best design found for each criterion (1 = optimal).
#' D-efficiency is (det V* / det V)^(1/p), so it reads as a ratio of numbers
#' of runs, like the A- and c-efficiencies.
p <- length(theta)
best <- apply(crit_values, 2, min)
efficiency <- cbind(
  D = exp((best["D"] - crit_values[, "D"]) / p),
  A = best["A"] / crit_values[, "A"],
  c = best["c"] / crit_values[, "c"]
)
round(efficiency, 3)

# SD of the prediction at 3 years 5C (compare with Simul_CompareDesigns.R)
round(sqrt(crit_values[, "c"]), 3)

# Plot the optimal designs: symbol size ~ number of runs
plot_design <- function(DOE, main) {
  n <- aggregate(list(n = DOE$time), DOE[c("Celsius", "time")], length)
  plot(12 * n$time, n$Celsius, pch = 21, bg = "grey80", cex = 1 + sqrt(n$n),
    xlim = c(-0.5, 6.5), ylim = range(cand$Celsius) + c(-2.5, 2.5),
    xlab = "Time (months)", ylab = "Temperature (C)", main = main)
  text(12 * n$time, n$Celsius, n$n, cex = 0.8)
}
par(mfrow = c(1, 3))
plot_design(opt_D$DOE, "D-optimal")
plot_design(opt_A$DOE, "A-optimal")
plot_design(opt_c$DOE, "c-optimal")
par(mfrow = c(1, 1))