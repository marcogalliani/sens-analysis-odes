# Global sensitivity analysis of the reparametrised Sestak-Berggren model
# Variance-based (Sobol') indices of the degradation over the accelerated
# stability design of Simul_CompareDesigns.R (time in years, temperature in K)

# Model:
#   d alpha / dt = K(T) * g(alpha),  alpha(0) = alpha0
#   K(T) = k_ref * exp(-Ea / R * (1 / T - 1 / T_ref))
#   g(alpha) = (alpha / alpha_ref)^m * ((1 - alpha) / (1 - alpha_ref))^n
#   y = C0 - (C0 - L0) * alpha    (observed response, from C0 down to L0)
# k_ref is the rate d alpha / dt at T_ref and alpha = alpha_ref.
# The model of Simul_CompareDesigns.R is the case m = 0, L0 = 0, with
#   n = k3, Ea = R * k2, k_ref = exp(k1 - k2 / T_ref) * (1 - alpha_ref)^k3
#
# Uncertain inputs (independent priors): log10_kref, Ea, m, n, C0, L0
# Fixed constants: T_ref, alpha_ref, alpha0
#
# Outputs:
#   1. alpha and y at every point of the design (pointwise indices)
#   2. alpha and y integrated over time, per temperature and over the design:
#      S_i = int V_i(t) dt / int Var[Y(t)] dt (generalised indices)
#   3. log10 of the time to reach alpha_crit at the storage temperature
#
# Estimators, with AB_i = A with column i taken from B (N * (k + 2) model runs):
#   first order: V_i = mean(yB * (yAB_i - yA))     (Saltelli et al. 2010)
#   total:       VT_i = mean((yA - yAB_i)^2) / 2   (Jansen 1999)
# 95% confidence intervals by bootstrap over the N rows.
# C0 and L0 do not enter alpha: their indices for alpha show the Monte Carlo noise.

library(ggplot2)

seed <- 20261211
set.seed(seed)

# Setup
# -----
# Design (DOE1 of Simul_CompareDesigns.R)
DOE <- expand.grid(Celsius = c(5, 15, 25, 35), time = c(0:6) / 12)
DOE$K <- DOE$Celsius + 273.15

store_K <- 5 + 273.15 # Storage temperature (Kelvin)
pred_t <- 3 # Shelf-life claim (years) at store_K
LSL <- 50 # Lower Specification
alpha_crit <- 0.05 # Conversion that defines the shelf-life output

# Fixed constants
fixed <- list()
# Temperature of k_ref (Kelvin): fixed, not tied to the design, so that the
# prior on k_ref stays the same when comparing designs
fixed$T_ref <- 25 + 273.15
fixed$alpha_ref <- 0.4 # conversion of k_ref
fixed$alpha0 <- 1e-3 # initial conversion (> 0, otherwise alpha stays at 0 when m > 0)

R_gas <- 8.314462618e-3 # kJ / (mol K)

# Priors: one quantile function per input, mapping U(0, 1) onto the prior
priors <- list()
# Rate at T_ref = 25 C and alpha_ref, in 1 / year, from 0.1 to 10.
# Lower bound: the product is stored refrigerated, so at 25 C it would fall
# below the LSL within pred_t years; whatever m, n, C0 and L0, this needs
# log10_kref > -1. Upper bound: 5% lost in about 2 days at 25 C.
#' WARNING: the shelf-life claim (above the LSL for pred_t years at store_K)
#' bounds the rate at store_K, i.e. k_ref and Ea jointly: it cannot be put in
#' independent priors. The prior checks below report how often it holds
priors$log10_kref <- function(u) qunif(u, -1, 1)
# kJ / mol: ICH mean kinetic temperature uses 83, Simul_CompareDesigns.R 107
priors$Ea <- function(u) qunif(u, 50, 150)
# 0: n-th order decay; between 0 and 1: autocatalytic (sigmoidal) decay
#' WARNING: for m > 1 the time spent near alpha0 grows like alpha0^(1 - m),
#' so the results would hinge on the arbitrary alpha0
priors$m <- function(u) qunif(u, 0, 1)
# Reaction order: 0 linear, 1 exponential, 3 in Simul_CompareDesigns.R
priors$n <- function(u) qunif(u, 0, 4)
# Response at t = 0, estimated too: +-10% around 100 of Simul_CompareDesigns.R
priors$C0 <- function(u) qunif(u, 90, 110)
# Residual response at alpha = 1, below the LSL (0 in Simul_CompareDesigns.R)
priors$L0 <- function(u) qunif(u, 0, 40)

# True parameters of Simul_CompareDesigns.R (k1 = 45, k2 = 12900, k3 = 3) in
# this parametrisation, to check where they fall in the priors
true_params <- list()
true_params$log10_kref <- (45 - 12900 / fixed$T_ref + 3 * log1p(-fixed$alpha_ref)) / log(10)
true_params$Ea <- 12900 * R_gas
true_params$m <- 0
true_params$n <- 3
true_params$C0 <- 100
true_params$L0 <- 0

# Monte Carlo settings
N <- 2^11 # base sample size: N * (k + 2) model runs
n_boot <- 200 # bootstrap replicates for the confidence intervals
n_quad <- 4000 # quadrature nodes for theta(alpha)
check_ode <- TRUE # compare the solver with deSolve::lsoda on a few draws
save_figs <- TRUE
out_dir <- "gsa_output"

stopifnot(fixed$alpha0 > 0, alpha_crit > fixed$alpha0, all(DOE$time >= 0))

temp_lev <- paste(sort(unique(DOE$Celsius)), "°C")
DOE$temp <- factor(paste(DOE$Celsius, "°C"), levels = temp_lev)

col_par <- c(log10_kref = "#257de0", Ea = "#d1495b", m = "#edae49",
             n = "#00798c", C0 = "#7b3294", L0 = "#7a7a7a")
col_idx <- c("first order (S)" = "#9ecae1", "total (ST)" = "#0e3d7e")
col_draws <- "#257de0"
col_true <- "#191919"
col_ref <- "#666666"

theme_set(
  theme_minimal(base_size = 11) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(colour = "grey92", linewidth = 0.3),
      strip.text = element_text(face = "bold", hjust = 0),
      legend.position = "top",
      plot.title.position = "plot"
    )
)

# Model
# -----
#' K(T) does not depend on alpha, so in the reduced time theta = K(T) * t the
#' ODE becomes d alpha / d theta = g(alpha), free of T, k_ref and Ea. Its
#' solution is the inverse of theta(alpha) = int_{alpha0}^{alpha} da / g(a).
#' theta(alpha) is computed once per (m, n) by quadrature and inverted at every
#' point of the design. This is much faster than an ODE solver and stays
#' accurate when alpha sits near alpha0 for a long time and then jumps.

#' Quadrature nodes, equally spaced in z = logit(alpha) from alpha0 to 1 - 1e-10.
#' In z the integrand is alpha (1 - alpha) / g(alpha), whose log is linear in z
#' at both ends: it is interpolated linearly between nodes and integrated exactly
z_grid <- seq(qlogis(fixed$alpha0), qlogis(1 - 1e-10), length.out = n_quad)
log_a <- plogis(z_grid, log.p = TRUE) # log(alpha)
log_1ma <- plogis(z_grid, lower.tail = FALSE, log.p = TRUE) # log(1 - alpha)

theta_curve <- function(m, n) {
  # theta(alpha) at the nodes z_grid
  lf <- (1 - m) * log_a + (1 - n) * log_1ma +
    m * log(fixed$alpha_ref) + n * log1p(-fixed$alpha_ref)
  d <- diff(lf)
  r <- ifelse(abs(d) < 1e-8, 1 + d / 2, expm1(d) / d)
  c(0, cumsum((z_grid[2] - z_grid[1]) * exp(lf[-n_quad]) * r))
}

log_rate <- function(temp, params) {
  # log K(T); temp in K, params has (log10_kref, Ea)
  log(10) * params$log10_kref - params$Ea / R_gas * (1 / temp - 1 / fixed$T_ref)
}

run_model <- function(P, design = DOE) {
  # P: matrix of inputs, one draw per row
  # design: data frame with time (years) and K (Kelvin)
  # Returns alpha at every point of the design (draws x points) and the log10
  # of the time (years) to reach alpha_crit at store_K
  pos <- design$time > 0
  alpha <- matrix(fixed$alpha0, nrow(P), nrow(design))
  log10_tcrit <- numeric(nrow(P))
  for (j in seq_len(nrow(P))) {
    p <- as.list(P[j, ])
    log_theta <- log(theta_curve(p$m, p$n)[-1]) # increasing
    # alpha at theta = K(T) * t, interpolating logit(alpha) linearly in log(theta)
    log_kt <- log(design$time[pos]) + log_rate(design$K[pos], p)
    alpha[j, pos] <- plogis(approx(log_theta, z_grid[-1], xout = log_kt,
                                   rule = 2, ties = "ordered")$y)
    log_theta_crit <- approx(z_grid[-1], log_theta, xout = qlogis(alpha_crit),
                             rule = 2)$y
    log10_tcrit[j] <- (log_theta_crit - log_rate(store_K, p)) / log(10)
  }
  list(alpha = alpha, log10_tcrit = log10_tcrit)
}

sb_response <- function(alpha, P) {
  # Observed response; C0 and L0 recycled by row (one value per draw)
  P[, "C0"] - (P[, "C0"] - P[, "L0"]) * alpha
}

# Sampling: matrices A, B and AB_i
# --------------------------------
k <- length(priors)
# Scrambled Sobol' sequence if qrng is installed, pseudo-random numbers otherwise
U <- if (requireNamespace("qrng", quietly = TRUE)) {
  qrng::sobol(N, 2 * k, randomize = "digital.shift", seed = seed)
} else {
  message("qrng not installed: pseudo-random sampling instead of a Sobol' sequence")
  matrix(runif(N * 2 * k), N, 2 * k)
}

to_params <- function(U) {
  P <- sapply(1:k, function(i) priors[[i]](U[, i]))
  colnames(P) <- names(priors)
  P
}

PA <- to_params(U[, 1:k])
PB <- to_params(U[, k + 1:k])
PAB <- lapply(1:k, function(i) {
  P <- PA
  P[, i] <- PB[, i]
  P
})
P_true <- matrix(unlist(true_params[names(priors)]), nrow = 1,
                 dimnames = list(NULL, names(priors)))

# Run the model
# -------------
t0 <- Sys.time()
outA <- run_model(PA)
outB <- run_model(PB)
outAB <- lapply(PAB, run_model)
cat(sprintf("%d model runs in %.1f s\n", N * (k + 2),
            as.numeric(difftime(Sys.time(), t0, units = "secs"))))

# Check the solver against deSolve::lsoda
# ---------------------------------------
if (check_ode && requireNamespace("deSolve", quietly = TRUE)) {
  rhs <- function(t, a, p) {
    a <- min(max(a, 1e-300), 1 - 1e-15)
    list(exp(p$log_k) * (a / fixed$alpha_ref)^p$m *
           ((1 - a) / (1 - fixed$alpha_ref))^p$n)
  }
  # half of the draws among those that degrade within the study at the hottest T
  hot_end <- which(DOE$K == max(DOE$K) & DOE$time == max(DOE$time))
  moving <- which(outA$alpha[, hot_end] > 0.05)
  rows <- c(moving[sample.int(length(moving), min(3, length(moving)))],
            sample.int(N, 3))
  cat("\nSolver vs deSolve::lsoda, max |alpha - alpha_ode| over the design\n")
  for (j in rows) {
    p <- as.list(PA[j, ])
    err <- sapply(unique(DOE$K), function(K) {
      i <- which(DOE$K == K)
      tt <- sort(unique(c(0, DOE$time[i])))
      p$log_k <- log_rate(K, p)
      ode <- deSolve::lsoda(fixed$alpha0, tt, rhs, p, rtol = 1e-10, atol = 1e-14)
      max(abs(ode[match(DOE$time[i], tt), 2] - outA$alpha[j, i]))
    })
    cat(sprintf("  m = %4.2f  n = %4.2f  alpha(end, %g C) = %.3f  max diff = %.1e\n",
                p$m, p$n, max(DOE$Celsius), outA$alpha[j, hot_end], max(err)))
  }
}

# Prior predictive checks
# -----------------------
last <- which(DOE$time == max(DOE$time))
q_end <- sapply(last, function(i) {
  quantile(outA$alpha[, i], c(0.05, 0.25, 0.5, 0.75, 0.95))
})
colnames(q_end) <- as.character(DOE$temp[last])
cat("\nPrior predictive alpha at", 12 * max(DOE$time), "months (quantiles over draws)\n")
print(round(q_end, 3))

cat(sprintf("\nPrior predictive time (years) to alpha = %g at %g C\n",
            alpha_crit, store_K - 273.15))
print(signif(quantile(10^outA$log10_tcrit, c(0.05, 0.25, 0.5, 0.75, 0.95)), 3))

true_tcrit <- run_model(P_true)$log10_tcrit
cat("\nTrue parameters of Simul_CompareDesigns.R: value and prior probability below it\n")
print(round(rbind(value = unlist(true_params[names(priors)]),
                  prior_cdf = colMeans(PA < P_true[rep(1, N), ])), 3))
cat(sprintf("  time to alpha = %g at %g C: %.2f years\n",
            alpha_crit, store_K - 273.15, 10^true_tcrit))

# Information behind the prior on k_ref: the shelf-life claim (above the LSL
# for pred_t years at store_K) and refrigerated storage (below it at 25 C)
claim <- data.frame(time = pred_t, K = c(store_K, 25 + 273.15))
y_claim <- sb_response(run_model(PA, claim)$alpha, PA)
cat(sprintf(paste("\nDraws above the LSL after %g years at %g C: %.0f%%;",
                  "below it at 25 C: %.0f%%; both: %.0f%%\n"),
            pred_t, store_K - 273.15, 100 * mean(y_claim[, 1] >= LSL),
            100 * mean(y_claim[, 2] < LSL),
            100 * mean(y_claim[, 1] >= LSL & y_claim[, 2] < LSL)))

# Sobol' indices
# --------------
col_var <- function(M) colSums(sweep(M, 2, colMeans(M))^2) / (nrow(M) - 1)

sobol_parts <- function(yA, yB, yAB, idx = 1:nrow(yA)) {
  # yA, yB: N x q outputs; yAB: list of k N x q outputs; idx: rows to use
  # Returns the variance V and the partial variances Vi, VTi of every column.
  # Centring does not change the expectation of the estimators, but makes the
  # first-order one much less noisy when the mean is large compared with the spread
  f0 <- colMeans(rbind(yA[idx, , drop = FALSE], yB[idx, , drop = FALSE]))
  yA <- sweep(yA[idx, , drop = FALSE], 2, f0)
  yB <- sweep(yB[idx, , drop = FALSE], 2, f0)
  Vi <- VTi <- matrix(0, ncol(yA), k, dimnames = list(NULL, names(priors)))
  for (i in 1:k) {
    yABi <- sweep(yAB[[i]][idx, , drop = FALSE], 2, f0)
    Vi[, i] <- colMeans(yB * (yABi - yA))
    VTi[, i] <- colMeans((yA - yABi)^2) / 2
  }
  list(V = col_var(rbind(yA, yB)), Vi = Vi, VTi = VTi)
}

# Trapezoid weights in time, per temperature
w_time <- ave(DOE$time, DOE$K, FUN = function(t) {
  o <- order(t)
  dt <- diff(t[o])
  ((c(dt, 0) + c(0, dt)) / 2)[order(o)]
})

generalised <- function(pp) {
  # Time-integrated indices per temperature and over the whole design
  groups <- c(split(1:nrow(DOE), DOE$temp), list(all = 1:nrow(DOE)))
  do.call(rbind, lapply(names(groups), function(g) {
    i <- groups[[g]]
    den <- sum(w_time[i] * pp$V[i])
    data.frame(temperature = g, parameter = names(priors),
               S = colSums(w_time[i] * pp$Vi[i, , drop = FALSE]) / den,
               ST = colSums(w_time[i] * pp$VTi[i, , drop = FALSE]) / den)
  }))
}

scalar <- function(pp) {
  data.frame(temperature = paste(store_K - 273.15, "°C"), parameter = names(priors),
             S = pp$Vi[1, ] / pp$V, ST = pp$VTi[1, ] / pp$V)
}

estimate <- function(Y, summarise) {
  # Point estimates and 95% bootstrap intervals
  est <- summarise(sobol_parts(Y$A, Y$B, Y$AB))
  boot <- replicate(n_boot, {
    s <- summarise(sobol_parts(Y$A, Y$B, Y$AB, sample.int(N, replace = TRUE)))
    cbind(s$S, s$ST)
  })
  est$S_lo <- apply(boot[, 1, ], 1, quantile, 0.025)
  est$S_hi <- apply(boot[, 1, ], 1, quantile, 0.975)
  est$ST_lo <- apply(boot[, 2, ], 1, quantile, 0.025)
  est$ST_hi <- apply(boot[, 2, ], 1, quantile, 0.975)
  est
}

pointwise <- function(Y, label) {
  # Indices at every point of the design where the output varies
  # (alpha = alpha0 at t = 0 for every draw)
  pp <- sobol_parts(Y$A, Y$B, Y$AB)
  i <- which(pp$V > 1e-12 * max(pp$V))
  out <- expand.grid(point = i, parameter = names(priors),
                     index = names(col_idx), stringsAsFactors = FALSE)
  out$value <- c(pp$Vi[i, ] / pp$V[i], pp$VTi[i, ] / pp$V[i])
  cbind(output = label, DOE[out$point, c("Celsius", "temp", "time")], out[-1])
}

Y <- list()
Y$alpha <- list(A = outA$alpha, B = outB$alpha, AB = lapply(outAB, `[[`, "alpha"))
Y$y <- list(A = sb_response(outA$alpha, PA), B = sb_response(outB$alpha, PB),
            AB = Map(function(o, P) sb_response(o$alpha, P), outAB, PAB))
Y$tcrit <- list(A = matrix(outA$log10_tcrit), B = matrix(outB$log10_tcrit),
                AB = lapply(outAB, function(o) matrix(o$log10_tcrit)))

set.seed(seed + 1) # bootstrap draws do not depend on check_ode
gen <- rbind(cbind(output = "alpha", estimate(Y$alpha, generalised)),
             cbind(output = "y", estimate(Y$y, generalised)))
shelf <- cbind(output = sprintf("log10 t(alpha = %g)", alpha_crit),
               estimate(Y$tcrit, scalar))
pw <- rbind(pointwise(Y$alpha, "alpha"), pointwise(Y$y, "y"))
pw$parameter <- factor(pw$parameter, levels = names(priors))

cols <- c("parameter", "S", "S_lo", "S_hi", "ST", "ST_lo", "ST_hi")
cat("\nTime-integrated Sobol' indices for alpha (whole design)\n")
print(subset(gen, output == "alpha" & temperature == "all")[, cols],
      digits = 2, row.names = FALSE)
cat(sprintf("Sum of first-order indices: %.3f (1 = additive model)\n",
            sum(subset(gen, output == "alpha" & temperature == "all")$S)))
cat(sprintf("\nSobol' indices for the log10 time to alpha = %g at %g C\n",
            alpha_crit, store_K - 273.15))
print(shelf[, cols], digits = 2, row.names = FALSE)

dir.create(out_dir, showWarnings = FALSE)
write.csv(rbind(gen, shelf), file.path(out_dir, "sobol_generalised_and_shelf_life.csv"),
          row.names = FALSE)
write.csv(pw, file.path(out_dir, "sobol_pointwise.csv"), row.names = FALSE)

# Fig 1: prior predictive response over the design window
# --------------------------------------------------------
grid <- expand.grid(Celsius = sort(unique(DOE$Celsius)),
                    time = seq(0, max(DOE$time), length.out = 61))
grid$K <- grid$Celsius + 273.15
grid$temp <- factor(paste(grid$Celsius, "°C"), levels = temp_lev)

y_grid <- sb_response(run_model(PA, grid)$alpha, PA)
q <- apply(y_grid, 2, quantile, c(0.05, 0.25, 0.5, 0.75, 0.95))
band <- cbind(grid, q05 = q[1, ], q25 = q[2, ], q50 = q[3, ], q75 = q[4, ], q95 = q[5, ])
show <- sample.int(N, 30)
lines <- cbind(grid[rep(1:nrow(grid), each = length(show)), ],
               draw_id = show, y = as.vector(y_grid[show, ]))
truth <- cbind(grid, y = drop(sb_response(run_model(P_true, grid)$alpha, P_true)))

p1 <- ggplot(band, aes(time)) +
  geom_hline(yintercept = LSL, linetype = "dotted", colour = col_ref) +
  geom_ribbon(aes(ymin = q05, ymax = q95), fill = "grey88") +
  geom_ribbon(aes(ymin = q25, ymax = q75), fill = "grey72") +
  geom_line(data = lines, aes(y = y, group = draw_id), colour = col_draws,
            alpha = 0.35, linewidth = 0.3) +
  geom_line(aes(y = q50), linewidth = 0.8) +
  geom_line(data = truth, aes(y = y), colour = col_true, linetype = "dashed",
            linewidth = 0.8) +
  facet_wrap(~ temp, nrow = 1) +
  coord_cartesian(ylim = c(0, 110)) +
  labs(
    title = "Prior predictive response over the design window",
    subtitle = paste0("Median, 50% and 90% bands over ", N, " draws; blue: 30 draws; ",
                      "dashed: true curve of Simul_CompareDesigns.R; dotted: LSL"),
    x = "Time (years)", y = "Concentration"
  )

# Fig 2: pointwise indices over time
# ----------------------------------
p2 <- ggplot(pw, aes(time, value, colour = parameter)) +
  geom_line(linewidth = 0.7) +
  geom_point(size = 1) +
  facet_grid(output + index ~ temp) +
  scale_colour_manual(name = NULL, values = col_par) +
  guides(colour = guide_legend(nrow = 1)) +
  coord_cartesian(ylim = c(-0.05, 1.05)) +
  labs(title = "Sobol' indices at the points of the design",
       x = "Time (years)", y = "Sobol' index")

# Fig 3-4: time-integrated and shelf-life indices
# -----------------------------------------------
plot_indices <- function(d, title) {
  d <- rbind(
    data.frame(d[, c("output", "temperature", "parameter")], index = names(col_idx)[1],
               value = d$S, lo = d$S_lo, hi = d$S_hi),
    data.frame(d[, c("output", "temperature", "parameter")], index = names(col_idx)[2],
               value = d$ST, lo = d$ST_lo, hi = d$ST_hi)
  )
  d$temperature <- factor(d$temperature, levels = unique(d$temperature))
  d$parameter <- factor(d$parameter, levels = names(priors))
  ggplot(d, aes(parameter, value, fill = index)) +
    geom_col(position = position_dodge(0.8), width = 0.75) +
    geom_errorbar(aes(ymin = lo, ymax = hi), position = position_dodge(0.8),
                  width = 0.25) +
    facet_grid(output ~ temperature) +
    scale_fill_manual(name = NULL, values = col_idx) +
    labs(title = title, subtitle = "Bars: 95% bootstrap intervals", x = NULL,
         y = "Sobol' index") +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
}
p3 <- plot_indices(gen, "Sobol' indices integrated over time")
p4 <- plot_indices(shelf, sprintf("Sobol' indices of the log10 time to alpha = %g at %g °C",
                                  alpha_crit, store_K - 273.15))

# Fig 5: shelf life against each input
# ------------------------------------
sc <- data.frame(parameter = factor(rep(names(priors), each = N), levels = names(priors)),
                 value = as.vector(PA), log10_tcrit = outA$log10_tcrit)
p5 <- ggplot(sc, aes(value, log10_tcrit)) +
  geom_point(size = 0.4, alpha = 0.3) +
  geom_hline(yintercept = true_tcrit, colour = col_true, linetype = "dashed") +
  facet_wrap(~ parameter, scales = "free_x", nrow = 1) +
  labs(title = sprintf("log10 time (years) to alpha = %g at %g °C against each input (sample A)",
                       alpha_crit, store_K - 273.15),
       subtitle = "Dashed: true parameters of Simul_CompareDesigns.R",
       x = NULL, y = "log10 time (years)")

# Show / save the figures
# -----------------------
figs <- list(
  "01_prior_predictive" = list(p = p1, w = 11, h = 3.8),
  "02_pointwise_indices" = list(p = p2, w = 11, h = 9),
  "03_generalised_indices" = list(p = p3, w = 11, h = 6),
  "04_shelf_life_indices" = list(p = p4, w = 6, h = 4.5),
  "05_shelf_life_scatter" = list(p = p5, w = 13, h = 3.6)
)
if (interactive()) for (f in figs) print(f$p)
if (save_figs) {
  for (nm in names(figs)) {
    ggsave(file.path(out_dir, paste0(nm, ".png")), figs[[nm]]$p,
           width = figs[[nm]]$w, height = figs[[nm]]$h, dpi = 150, bg = "white")
  }
  cat("\nTables and figures written to", out_dir, "\n")
}
