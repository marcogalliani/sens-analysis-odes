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

# c-optimal design by simulation
# --------------------
#' Same goal as crit_c (variance of the prediction at (pred_t, pred_K)), but the
#' variance is estimated as in Simul_CompareDesigns.R instead of by the delta
#' method: simulate data sets on the design, fit the SB model by NLS, and take
#' the empirical variance of the predictions. No linearization involved.
#'
#' Common random numbers: the noise is drawn once and reused for every design,
#' so the criterion is a deterministic function of the design and the exchange
#' algorithm can compare designs without Monte Carlo noise in the differences.
#' The noise is attached to (candidate point, replicate), not to the run order:
#' the r-th run at candidate j always gets the same noise. Otherwise the search
#' can lower the criterion by just reshuffling which noise goes to which point,
#' i.e. by fitting the noise sample instead of improving the design.
#' The design found is then checked on independent noise.
n_sim_opt <- 1000 # Simulated data sets per criterion evaluation
n_start_sim <- 2 # Random starts, on top of the delta-method c-optimal design
# One exchange pass costs 28 x 43 = 1204 evaluations x n_sim_opt NLS fits

#' Predictions at (pred_t, pred_K) obtained as in Simul_CompareDesigns.R.
#' eps: standard normal noise, nrow(DOE) x (number of simulated data sets).
sim_predictions <- function(eps, params, DOE, sigma) {
  DOE$true <- sb_solution(DOE$time, DOE$K, params)
  apply(eps, 2, function(e) {
    DOE$y <- DOE$true + sigma * e
    #' WARNING: as in Simul_CompareDesigns.R, the initial guess is the true
    #' vector of parameters (only possible in a simulated setting)
    fit <- minpack.lm::nls.lm(par = params, DOE = DOE,
      fn = function(params, DOE){DOE$y - sb_solution(DOE$time, DOE$K, params)},
      jac = function(params, DOE){-sb_jacobian(DOE$time, DOE$K, params)},
      lower = c(0, 0, 0, 0))
    sb_solution(pred_t, pred_K, as.list(coef(fit)))
  })
}

# Parallel execution: the simulated data sets are split across the workers
n.cores <- max(1, detectCores() - 1)
cl <- makeCluster(n.cores)
invisible(clusterEvalQ(cl, library(minpack.lm)))
clusterExport(cl, c("sb_solution", "sb_jacobian", "pred_t", "pred_K"))

# eps: noise matrix, runs x data sets. Its columns are split in one block per
# worker.
par_predictions <- function(params, DOE, sigma, eps) {
  blocks <- cut(seq_len(ncol(eps)), length(cl), labels = FALSE)
  eps_blocks <- lapply(split(seq_len(ncol(eps)), blocks),
    function(cols) eps[, cols, drop = FALSE])
  unlist(parLapply(cl, eps_blocks, sim_predictions,
    params = params, DOE = DOE, sigma = sigma), use.names = FALSE)
}

# eps_opt[j, r, s]: noise of the r-th run at candidate j, in data set s
eps_opt <- array(rnorm(nrow(cand) * N * n_sim_opt), c(nrow(cand), N, n_sim_opt))
crit_c_sim <- function(params, DOE, sigma) {
  j <- match(paste(DOE$Celsius, DOE$time), paste(cand$Celsius, cand$time))
  r <- ave(j, j, FUN = seq_along) # replicate number of each run at its point
  s <- rep(seq_len(n_sim_opt), each = nrow(DOE))
  eps <- matrix(eps_opt[cbind(j, r, s)], nrow(DOE), n_sim_opt)
  var(par_predictions(params, DOE, sigma, eps))
}

# Takes several minutes: start from the delta-method c-optimal design and from
# n_start_sim random designs
opt_c_sim <- optimal_design(crit_c_sim, theta, sigma, cand, N,
  n_start = n_start_sim, start = list(opt_c$idx), verbose = TRUE)

# Do the designs coincide?
design_table(opt_c$DOE)
design_table(opt_c_sim$DOE)
# Number of runs to move to go from one design to the other
n_moved <- sum(abs(tabulate(opt_c$idx, nrow(cand)) -
  tabulate(opt_c_sim$idx, nrow(cand)))) / 2
n_moved

#' Check on independent noise, with simul data sets as in Simul_CompareDesigns.R
#' (same noise for all the designs, so that they are compared on the same data)
eps_val <- matrix(rnorm(N * simul), N, simul)
all_designs$c_opt_sim <- opt_c_sim$DOE
pred_val <- sapply(all_designs, function(DOE) {
  par_predictions(theta, DOE, sigma, eps_val)
})
stopCluster(cl)

# Variance of the prediction: delta method vs simulation, for every design
round(cbind(
  delta = sapply(all_designs, function(DOE) crit_c(theta, DOE, sigma)),
  simulation = apply(pred_val, 2, var)
), 3)

# Simulation variance ratio c_opt_sim / c_opt, with a paired bootstrap 95% CI
# (< 1 means the simulation-based design is better)
var_ratio <- function(b) var(pred_val[b, "c_opt_sim"]) / var(pred_val[b, "c_opt"])
boot_ratio <- replicate(2000, var_ratio(sample(simul, replace = TRUE)))
round(c(ratio = var_ratio(seq_len(simul)),
  quantile(boot_ratio, c(0.025, 0.975))), 4)

par(mfrow = c(1, 2))
plot_design(opt_c$DOE, "c-optimal (delta method)")
plot_design(opt_c_sim$DOE, "c-optimal (simulation)")
par(mfrow = c(1, 1))
