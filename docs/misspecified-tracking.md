# The tracking estimator under a perturbed ODE: targets, bias and intervals

**Scope.** This note covers the tracking (penalised) estimator of `sb_correlation.py` and
`ode_correlation.py` when the data come from a perturbed version of the penalty ODE,
$\dot x=f(x;\theta^*)+u(t)$, where the deviation $u$ is unknown and of no interest in itself. It covers:

- what the data can and cannot identify;
- what the estimator targets as a function of $\lambda$;
- what happens to the deviation and to the trajectory;
- how the covariance formulas change;
- how to build intervals for the trajectory;
- what can be diagnosed or corrected after a fit.

**Caveats.**

1. **The analysis is local.** Covariances are first order in the noise, and biases are first order in the
   deviation $u$. Second-order terms are named where they matter.
2. **$\theta$ means dynamics parameters.** Unless stated otherwise, $\theta$ is a parameter that enters only the
   dynamics, so $\partial e/\partial\theta=0$. In SB these are $k_{\mathrm{ref}},E_a,m,n$; in
   `ode_correlation.py` all parameters are of this kind. Observation parameters ($L_0,C_0$) are in §9.
3. **The numbers in §10 come from scratch scripts that are not in the repository.**
4. **Not all of this is published.** §11 separates the published parts from those I found no source
   for. The literature search was limited.

---

## 0. Summary

1. **$\theta^*$ is not identified.** Every $\theta'$ reproduces the true trajectory, with the forcing
   $u'=\dot x^\dagger-f(x^\dagger;\theta')$. The data identify the trajectory, but not how it splits into a
   parameter and a deviation (§2.1).
2. **No estimator is unbiased for $\theta^*$ under every deviation.** Every estimator that is consistent
   when $u=0$ passes the parameter-like part of the deviation entirely into $\theta$. The objective, any
   penalty on $u$ and the optimisation strategy only decide which member of the family $(\theta',u')$ is
   reported (§2.2).
3. **The tracking estimator targets $\bar\theta_\lambda$, which depends on $\lambda$ and on the design.**
   - The estimate is exactly the least-deviation parameter of its own fitted trajectory,
     $\hat\theta_\lambda=\tilde\theta(\hat x_\lambda)$ (§3.2).
   - As $\lambda\to0$, $\bar\theta_\lambda\to\tilde\theta$, the least-deviation parameter, when every grid
     state is observed. As $\lambda\to\infty$, $\bar\theta_\lambda\to\theta_{\mathrm{NLS}}$ (§3.5).
4. **The bias splits in two:** $\bar\theta_\lambda-\theta^*=(\tilde\theta-\theta^*)+(\bar\theta_\lambda-\tilde\theta)$.
   - Both terms are regressions on the parameter directions through $G^{-1}$.
   - The first regresses the ODE residuals of the true trajectory.
   - The second regresses the change in residuals caused by the trajectory bias.
   - In closed form, the first-order bias is $W r_u$ (§3.3–3.4).
5. **The deviation cannot be recovered.** By construction, the fitted forcing is orthogonal to the
   parameter directions. It is a shrunken version of the remainder, never $u$ itself (§4).
6. **The trajectory is identified but biased.**
   - By construction, $\hat x$ solves the model ODE at $\hat\theta$ driven by the fitted forcing.
   - Its expectation lies between the true trajectory and the model solution at $\bar\theta_\lambda$:
     $\bar x_\lambda-x^\dagger\approx\Gamma_\lambda\,(x(\bar\theta_\lambda)-x^\dagger)$.
   - This is ordinary smoothing bias. It vanishes as $\lambda\to0$ in the directions the data see (§5).
7. **The covariances keep their sandwich form**, evaluated at the pseudo-true point with the full Hessian.
   The code's formula is the answer for $u=0$ (§6).
8. **Intervals for the trajectory.** The Bayesian covariance $\sigma^2[H^{-1}]_{xx}$:
   - includes the uncertainty in $\theta$;
   - adds the squared bias expected under random forcing;
   - covers the true trajectory on average over time, provided $\lambda$ is calibrated to the size of
     the deviation.

   There is no comparable guarantee for $\theta^*$ (§7).
9. **Diagnostics work in one direction only.**
   - After a fit you can detect that a deviation exists and that different targets disagree. That gives
     a lower bound on the bias of at least one estimator.
   - You cannot detect that a bias is absent, and you cannot estimate the bias relative to $\theta^*$.
   - The bias relative to an identified target such as $\tilde\theta$ can be corrected, at a cost in
     variance (§8).

---

## 1. Setting and notation

### 1.1 Symbols

| symbol | meaning |
|---|---|
| $x$ | trajectory on the time grid, all experiments stacked; a free unknown of the estimator |
| $y$ | data (discrete, random) |
| $\theta\in\mathbb R^p$ | parameters |
| $f(x;\theta)$ | right-hand side of the model ODE |
| $\Phi(x_{i-1};\theta)$ | one grid step of the model ODE (RK4 with substeps in the code) |
| $h(x,\theta)$ | observation model: $O\,(a(\theta)\mathbf 1+c(\theta)x)$ in SB, $Ox$ in `ode_correlation.py` |
| $e(x,\theta)=h(x,\theta)-y$ | data residuals |
| $r(x,\theta)$ | ODE residuals, per experiment: $r_0=x_0-x_{ic}(\theta)$, $r_i=x_i-\Phi(x_{i-1};\theta)$ |
| $J=\tfrac12\lVert e\rVert^2+\tfrac\lambda2\lVert r\rVert^2$ | tracking objective, with penalty weight $\lambda$ |
| $\sigma^2$ | noise variance |
| $u(t)$ | deviation of the generating ODE from the model |
| $x^\dagger$ | true trajectory on the grid: solution of $\dot x=f(x;\theta^*)+u(t)$, $x(0)=x_{ic}(\theta^*)$ |
| $y^\dagger=h(x^\dagger,\theta^*)$ | noise-free data; $y=y^\dagger+\varepsilon$ with $E\,\varepsilon=0$, $\mathrm{Cov}\,\varepsilon=\sigma^2I$ |
| $x(\theta)$ | model solution on the grid, $r(x(\theta),\theta)=0$. Note that $x^*=x(\theta^*)$ is not what the data measure |
| $r_u=r(x^\dagger,\theta^*)$ | ODE residuals of the true trajectory at $\theta^*$; zero if and only if $u=0$ on the grid |
| $(\hat x,\hat\theta)$ | estimate: minimiser of $J(\cdot\,;y)$ |
| $(\bar x_\lambda,\bar\theta_\lambda)$ | pseudo-true point: minimiser of $J(\cdot\,;y^\dagger)$ |
| $\bar e,\ \bar r$ | residuals at the pseudo-true point, with $y=y^\dagger$ |
| $\hat e,\ \hat r$ | residuals at the fit |
| $\hat u$ | fitted forcing, $\hat u\approx\dot{\hat x}-f(\hat x;\hat\theta)$ |
| $\tilde\theta(x)=\arg\min_\theta\tfrac12\lVert r(x,\theta)\rVert^2$ | least-deviation map, with uniform weights over grid steps |
| $\tilde\theta=\tilde\theta(x^\dagger)$ | least-deviation parameter |
| $\theta_{\mathrm{NLS}}=\arg\min_\theta\lVert h(x(\theta),\theta)-y^\dagger\rVert^2$ | NLS pseudo-true value |
| $b_x=\bar x_\lambda-x^\dagger$ | trajectory bias |
| $\rho=r_u+\frac{\partial r}{\partial\theta}(\bar\theta_\lambda-\theta^*)\approx r(x^\dagger,\bar\theta_\lambda)$ | remainder: the part of the deviation that $\theta$ does not absorb |

### 1.2 Derivative matrices

Each section states the point at which these matrices are evaluated.

| symbol | definition |
|---|---|
| $\partial e,\ \partial r$ | joint Jacobians $[\partial e/\partial x\ \ \partial e/\partial\theta]$ and $[\partial r/\partial x\ \ \partial r/\partial\theta]$ |
| $J_{xx},J_{x\theta},J_{\theta\theta}$ | first-derivative blocks, e.g. $J_{xx}=(\frac{\partial e}{\partial x})^{\top}\frac{\partial e}{\partial x}+\lambda(\frac{\partial r}{\partial x})^{\top}\frac{\partial r}{\partial x}$, $J_{x\theta}=(\frac{\partial e}{\partial x})^{\top}\frac{\partial e}{\partial \theta}+\lambda(\frac{\partial r}{\partial x})^{\top}\frac{\partial r}{\partial \theta}$ |
| $H=\partial e^\top\partial e+\lambda\,\partial r^\top\partial r$ | joint matrix with those blocks |
| $[H^{-1}]_{xx}$, $[H^{-1}]_{\theta x}$, $[H^{-1}]_{x\cdot}$ | blocks and rows **of the inverse** (not inverses of blocks) |
| $B=J_{\theta\theta}-J_{\theta x}J_{xx}^{-1}J_{x\theta}$ | Schur complement |
| $Z=\frac{\partial e}{\partial\theta}-\frac{\partial e}{\partial x}J_{xx}^{-1}J_{x\theta}$ | the code's $A$ equals $-Z^\top$ |
| $\mathbf S=\frac{d\,h(x(\theta),\theta)}{d\theta}=\frac{\partial e}{\partial\theta}-\frac{\partial e}{\partial x}\big(\frac{\partial r}{\partial x}\big)^{-1}\frac{\partial r}{\partial\theta}$ | NLS sensitivity |
| $W=B^{-1}Z^\top\frac{\partial e}{\partial x}\big(\frac{\partial r}{\partial x}\big)^{-1}$ | maps $r_u$ to the first-order bias of $\theta$ |
| $G=(\frac{\partial r}{\partial\theta})^{\top}\frac{\partial r}{\partial\theta}$ | Gram matrix of the parameter directions, in residual space |
| $M=\big((\frac{\partial r}{\partial x})^{\top}\frac{\partial r}{\partial x}\big)^{-1}(\frac{\partial e}{\partial x})^{\top}\frac{\partial e}{\partial x}$, $\ \Gamma_\lambda=(I+M/\lambda)^{-1}$ | trajectory shrinkage |
| $\frac{\partial\hat x}{\partial\theta}=-J_{xx}^{-1}J_{x\theta}$ | how the state fit moves with $\theta$, data held fixed |

Two facts are used throughout:

- **$\partial r/\partial x$ is invertible with determinant 1.** It is unit lower block-bidiagonal: identity
  blocks on the diagonal and $-\partial\Phi/\partial x$ below it.
- **One-step approximations.** $r_{u,i}\approx\Delta t\,u(t_i)$ and
  $\partial r_i/\partial\theta\approx-\Delta t\,\frac{\partial f}{\partial\theta}(x_{i-1};\theta)$. Hence
  $G\approx\Delta t^2\sum_i(\frac{\partial f}{\partial\theta})^{\top}\frac{\partial f}{\partial\theta}$ and
  $(\frac{\partial r}{\partial\theta})^{\top}r_u\approx-\Delta t^2\sum_i(\frac{\partial f}{\partial\theta})^{\top}u(t_i)$.

---

## 2. What the data cannot separate

### 2.1 Two parameter–deviation pairs that give the same data

For any $\theta'$, define $u'(t)=\dot x^\dagger(t)-f(x^\dagger(t);\theta')$. The pair $(\theta',u')$ generates the
same trajectory $x^\dagger$ as $(\theta^*,u)$, so it gives the same $y^\dagger$ and the same distribution of
$y$. If $u$ is unrestricted, the pair $(\theta^*,u)$ is therefore not identified. Only $x^\dagger$ is identified,
and only in the components the data observe.

### 2.2 The parameter-like part of a deviation always goes into θ

Let $\hat\theta(y)$ be any estimator that is consistent when $u=0$. That is, noise-free data from the model
give back the parameter: $\hat\theta\big(h(x(\theta),\theta)\big)=\theta$ for every $\theta$.

**(a) Exact statement.** Suppose the deviation is what a parameter change $c$ would produce,
$u=f(x;\theta^*+c)-f(x;\theta^*)$. Then $x^\dagger=x(\theta^*+c)$ and $y^\dagger=h(x(\theta^*+c),\theta^*+c)$, so
$\hat\theta(y^\dagger)=\theta^*+c$. The bias is $c$, for every such estimator.

**(b) First-order statement.** Differentiate the consistency identity in $\theta$: $D\mathbf S=I$, where
$D=\partial\hat\theta/\partial y$ is evaluated at noise-free model data. For a small general deviation,
$\hat\theta(y^\dagger)-\theta^*\approx D\,(y^\dagger-y^*)$, with $y^*=h(x^*,\theta^*)$. Every component of
$y^\dagger-y^*$ in the range of $\mathbf S$ maps one to one into $\theta$. What $D$ does with the other
components depends on the estimator.

**Consequences.**

- **The estimation method cannot remove the bias.** No objective, penalty on $u$ ($L^2$, $H^1$, or penalties
  built from $\partial f/\partial\theta$) or optimisation order makes an estimator unbiased for $\theta^*$
  under every $u$. These choices only decide which pair $(\theta',u')$ is reported.
- **Reparameterisation cannot either.** It changes which combinations of parameters carry the bias, not
  what is identified (§4.4).
- **The only levers come from outside the data:** an assumption that restricts $u$ to a class, or
  information on $\theta^*$, e.g. a prior or a separate experiment.

---

## 3. The target of the tracking estimator

### 3.1 Pseudo-true point

$$
E[\hat\theta]=\bar\theta_\lambda+\tfrac12\sigma^2\sum_k\frac{\partial^2\hat\theta}{\partial y_k^2}+o(\sigma^2).
$$

The first term is the target induced by the deviation. The second is the usual curvature bias from the
noise, which is present even at $u=0$. In the SB check (§10.2) the noise term is an order of magnitude smaller
than the deviation term.

### 3.2 The estimate is the least-deviation parameter of its own trajectory

For fixed $x$, $\theta$ enters $J$ only through the penalty, because $\partial e/\partial\theta=0$. The joint
minimiser therefore minimises $\lVert r(\hat x,\theta)\rVert^2$ over $\theta$ at $x=\hat x$:

$$
\hat\theta_\lambda=\tilde\theta(\hat x_\lambda),\qquad \bar\theta_\lambda=\tilde\theta(\bar x_\lambda). \tag{3.1}
$$

This holds exactly, for every $\lambda$ and every data set. An equivalent statement is
$(\partial r/\partial\theta)^\top\hat r=0$ (§4.2).

### 3.3 First-order bias

Set $y=y^\dagger$ and expand the stationarity conditions $\partial J/\partial x=0$, $\partial J/\partial\theta=0$
around $(x^\dagger,\theta^*)$.

- **Gradient.** At that point $e=0$ and $r=r_u$, so the gradient is $\lambda\,\partial r^\top r_u$.
- **Hessian.** The Hessian is $H$ plus $\lambda\sum_i r_{u,i}\,\partial^2 r_i$. The extra term multiplies a
  shift that is already $O(u)$, so it is second order and is dropped.

The result is

$$
H\begin{bmatrix}b_x\\ \bar\theta_\lambda-\theta^*\end{bmatrix}\approx-\lambda\,\partial r^\top r_u . \tag{3.2}
$$

**Closed form** (proof in Appendix A):

$$
\bar\theta_\lambda-\theta^*\approx W\,r_u,\qquad W\Big(-\frac{\partial r}{\partial\theta}\Big)=I . \tag{3.3}
$$

The second property is §2.2(b) for this estimator. A residual of parameter-like form,
$-\frac{\partial r}{\partial\theta}c$, produces a bias of exactly $c$.

**Implicit form through $G$.** With $\partial e/\partial\theta=0$, we have
$J_{\theta x}=\lambda(\frac{\partial r}{\partial\theta})^{\top}\frac{\partial r}{\partial x}$ and
$J_{\theta\theta}=\lambda G$. The $\theta$-rows of (3.2) then read
$\lambda(\frac{\partial r}{\partial\theta})^{\top}\frac{\partial r}{\partial x}b_x+\lambda G(\bar\theta_\lambda-\theta^*)=-\lambda(\frac{\partial r}{\partial\theta})^{\top}r_u$,
so

$$
\bar\theta_\lambda-\theta^*\approx-G^{-1}\Big(\frac{\partial r}{\partial\theta}\Big)^{\!\top}r_u\;-\;G^{-1}\Big(\frac{\partial r}{\partial\theta}\Big)^{\!\top}\frac{\partial r}{\partial x}\,b_x . \tag{3.4}
$$

(3.4) is the linearisation of (3.1): the least-deviation regression applied to the biased trajectory
$\bar x_\lambda=x^\dagger+b_x$.

### 3.4 The least-deviation parameter and the bias decomposition

Linearise $r(x^\dagger,\theta)\approx r_u+\frac{\partial r}{\partial\theta}(\theta-\theta^*)$ inside the definition of
$\tilde\theta$:

$$
\tilde\theta-\theta^*\approx-G^{-1}\Big(\frac{\partial r}{\partial\theta}\Big)^{\!\top}r_u\approx\Big(\int\Big(\frac{\partial f}{\partial\theta}\Big)^{\!\top}\frac{\partial f}{\partial\theta}\,dt\Big)^{-1}\int\Big(\frac{\partial f}{\partial\theta}\Big)^{\!\top}u\,dt, \tag{3.5}
$$

with the integrals taken along $x^\dagger$ and summed over experiments. This is the first term of (3.4), so

$$
\bar\theta_\lambda-\theta^*=(\tilde\theta-\theta^*)+(\bar\theta_\lambda-\tilde\theta),\qquad
\bar\theta_\lambda-\tilde\theta\approx-G^{-1}\Big(\frac{\partial r}{\partial\theta}\Big)^{\!\top}\frac{\partial r}{\partial x}\,b_x . \tag{3.6}
$$

- **$\tilde\theta-\theta^*$** is the deviation regressed on the parameter directions
  $g_j=\partial f/\partial\theta_j$ in rate space. It does not depend on $\lambda$, on the observation times
  or on $\sigma$, and it contains the whole parameter-like part of the deviation.
- **$\bar\theta_\lambda-\tilde\theta$** is the change in ODE residuals caused by the trajectory bias,
  $\frac{\partial r}{\partial x}b_x$, regressed on the parameter directions. It depends on $\lambda$ and on the
  design through $b_x$ (§5).

**$\tilde\theta$ is a family, not a single number.** It depends on:
- the weight $w(t)$ in the integral;
- the grid;
- the time window;
- the experiments included.

The continuous weighted version, $\tilde\theta_w=\arg\min_\theta\int w\,\lVert\dot x^\dagger-f(x^\dagger;\theta)\rVert^2dt$,
is the map $\psi(f)$ of Bhaumik & Ghosal (2015). The discrete version used here has uniform weights over grid
steps, so it depends on the grid.

### 3.5 Limits in λ

- **$\lambda\to0$.** The minimisers of $J$ tend to the following limit: among the trajectories that minimise
  $\lVert e\rVert^2$, i.e. that pass through the observed values, take the pair $(x,\theta)$ with the least
  $\lVert r\rVert^2$.
  - If every grid state is observed, then $\bar x_\lambda\to x^\dagger$, $b_x\to0$ and
    $\bar\theta_\lambda\to\tilde\theta$.
  - With sparse observations, the limit is the least-deviation parameter in which the unobserved states are
    chosen jointly with $\theta$.
- **$\lambda\to\infty$.** The fit enforces $r\to0$, so $x=x(\theta)$ and $J$ reduces to the NLS objective. Then
  $\bar\theta_\lambda\to\theta_{\mathrm{NLS}}$ and $b_x\to x(\theta_{\mathrm{NLS}})-x^\dagger$.
- **In between**, $\bar\theta_\lambda$ moves along a path from $\tilde\theta$ to $\theta_{\mathrm{NLS}}$ (numbers in
  §10.1). All three targets share the parameter-like part (§2.2); they differ only through the remainder.

---

## 4. What happens to the deviation

### 4.1 How the true residual splits

From (3.3), $r_u=-\frac{\partial r}{\partial\theta}(\bar\theta_\lambda-\theta^*)+\rho$.

- **The first piece** is a parameter change. It is absorbed entirely into $\theta$, as the bias
  $\bar\theta_\lambda-\theta^*$, and produces no trajectory bias.
- **The second piece** satisfies
  $W\rho=Wr_u+W\frac{\partial r}{\partial\theta}Wr_u=Wr_u-Wr_u=0$. It produces no $\theta$ bias; all of it is
  left for the trajectory and the fitted forcing.

**The split is oblique.** It depends on $\lambda$ and on the design through $W$, and it is not the orthogonal
projection onto the span of $\partial r/\partial\theta$. In particular, the orthogonal complement of
$\mathrm{span}\{\partial f/\partial\theta_j\}$ is *not* the class of deviations that leave this estimator unbiased.

### 4.2 The fitted forcing

At the fit, $\theta$-stationarity with $\partial e/\partial\theta=0$ gives

$$
\Big(\frac{\partial r}{\partial\theta}\Big)^{\!\top}\hat r=0\quad\text{exactly},\qquad
\int\Big(\frac{\partial f}{\partial\theta}(\hat x;\hat\theta)\Big)^{\!\top}\hat u\,dt\approx0 .
$$

For noise-free data, using §5.2,
$\bar r\approx\rho+\frac{\partial r}{\partial x}b_x=\big(I-\frac{\partial r}{\partial x}\Gamma_\lambda(\frac{\partial r}{\partial x})^{-1}\big)\rho$.

- As $\lambda\to\infty$, $\bar r\to0$: NLS has no forcing.
- As $\lambda\to0$, with every state observed, $\bar r\to\rho=r(x^\dagger,\tilde\theta)$.

$\hat u$ therefore never estimates $u$. By construction it has no parameter-like component, and it is the
remainder filtered by the trajectory shrinkage.

### 4.3 What changes the split and what does not

By §2.2, nothing estimated from the data alone recovers the parameter-like part. Case by case:

- **An extra penalty on the parameter-like component of $r$** is inactive, because the fit already sets that
  component to zero (§4.2).
- **Smoothness penalties on $u$ ($H^1$)** change the target only when their length scale is comparable with
  the time scale of $\partial f/\partial\theta$. They do not fight confounding, because $\partial f/\partial\theta$
  is itself smooth. The $H^1$ seminorm also leaves constant deviations unpenalised.
- **Nested optimisation** ($x$ inside $\theta$) of the same $J$ has the same minimiser. Changing the outer
  criterion, as generalised profiling does, changes the target, but the new estimator is still subject to
  §2.2.
- **Restricting $u$ to a class** works only if the class excludes the parameter-like directions. That is an
  assumption about $u$ which the data cannot check (§8.3). §10.3 gives an example: forcing shared across
  temperatures.
- **A prior on $\theta$** does change the split, because it puts a price on moving $\theta$.

### 4.4 Reparameterisation

A reparameterisation $\theta\mapsto\phi(\theta)$ changes which combinations carry the bias, not the
identifiability of §2. In SB, take the reference-point rate of `docs/rate-reparameterisation.md`:

- $E_a,m,n$ and their biases are unchanged.
- The bias of the rate shrinks together with its sd.
- The worst-case bias per unit deviation, relative to the sd, grows (§10.4).

---

## 5. The trajectory

### 5.1 Representation

$$
\hat x_i=\Phi(\hat x_{i-1};\hat\theta)+\hat r_i,\qquad \hat x_0=x_{ic}(\hat\theta)+\hat r_0 .
$$

So $\hat x$ is the model solution at $\hat\theta$ driven by the fitted forcing. This holds by definition of
$\hat r$, for every $\lambda$, so it is a tautology. The informative part is that the *sum* is identified,
while the *split* into $\hat\theta$ and $\hat u$ is fixed by $\lambda$ and the stationarity conditions
(§3–4).

### 5.2 Bias

Take the $x$-rows of (3.2) with $\partial e/\partial\theta=0$, so that
$J_{x\theta}=\lambda(\frac{\partial r}{\partial x})^{\top}\frac{\partial r}{\partial\theta}$:

$$
J_{xx}\,b_x=-\lambda\Big(\frac{\partial r}{\partial x}\Big)^{\!\top}\Big[r_u+\frac{\partial r}{\partial\theta}(\bar\theta_\lambda-\theta^*)\Big]=-\lambda\Big(\frac{\partial r}{\partial x}\Big)^{\!\top}\rho .
$$

Linearise $r(x,\bar\theta_\lambda)\approx\rho+\frac{\partial r}{\partial x}(x-x^\dagger)$. The model solution
$x(\bar\theta_\lambda)$ makes this vanish, so $\rho\approx-\frac{\partial r}{\partial x}(x(\bar\theta_\lambda)-x^\dagger)$.
Substitute, factor
$J_{xx}=\lambda(\frac{\partial r}{\partial x})^{\top}\frac{\partial r}{\partial x}(I+M/\lambda)$, and cancel:

$$
b_x\approx\Gamma_\lambda\,\big(x(\bar\theta_\lambda)-x^\dagger\big). \tag{5.1}
$$

$M$ is similar to the positive semidefinite matrix
$(\frac{\partial r}{\partial x})^{-\top}(\frac{\partial e}{\partial x})^{\top}\frac{\partial e}{\partial x}(\frac{\partial r}{\partial x})^{-1}$.
Its eigenvalues are therefore $\mu\ge0$, and those of $\Gamma_\lambda$ are $1/(1+\mu/\lambda)\in(0,1]$.

What (5.1) says:

- **$E[\hat x]$ lies between $x^\dagger$ and the model solution at the biased parameter.**
- **The trajectory is unbiased only if $\rho=0$**, i.e. only if $x^\dagger$ is a model solution, which means
  the deviation is parameter-like. In that case $\theta$ absorbs all of it and the trajectory is exact.
- **Limits in $\lambda$.**
  - As $\lambda\to\infty$, $\Gamma_\lambda\to I$ and the state carries the full gap.
  - As $\lambda\to0$, $\Gamma_\lambda\to0$ in the directions the data see. In the directions they do not
    see, e.g. between observation times, the eigenvalue is 1 and the state follows the model.
- **At the observation times, the bias of the fitted curve is exactly $\bar e=h(\bar x,\bar\theta)-y^\dagger$.**

### 5.3 Contrast with θ

**The trajectory is identified, so its bias is ordinary smoothing bias.** The penalty vanishes only on model
solutions, just as a cubic spline is unbiased only for linear functions. $\lambda$ trades this bias against
variance. With denser data and $\lambda\to0$ at a suitable rate, the usual nonparametric argument suggests the
bias vanishes; this has not been proven here for tracking.

**$\theta^*$ is not identified, so no $\lambda$ removes its bias.** The $\lambda$-path runs between two biased
targets.

In addition, a second-order noise-induced bias $\tfrac12\sigma^2\sum_k\partial^2\hat x/\partial y_k^2$ is present
even at $u=0$.

---

## 6. Covariances under the deviation

### 6.1 Expansion around the pseudo-true point

The stationarity conditions are $(\frac{\partial e}{\partial x})^{\top}e+\lambda(\frac{\partial r}{\partial x})^{\top}r=0$
and $(\frac{\partial e}{\partial\theta})^{\top}e+\lambda(\frac{\partial r}{\partial\theta})^{\top}r=0$. The data $y$
enter only through $e$: $\partial e/\partial y=-I$, while $\partial e/\partial x$, $\partial e/\partial\theta$ and
$r$ do not depend on $y$. Expanding at $(\bar x_\lambda,\bar\theta_\lambda;y^\dagger)$ to first order in
$\varepsilon$:

$$
\bar H\begin{bmatrix}\hat x-\bar x_\lambda\\ \hat\theta-\bar\theta_\lambda\end{bmatrix}\approx\partial e^\top\varepsilon,\qquad
\bar H=\partial e^\top\partial e+\lambda\,\partial r^\top\partial r+\sum_k\bar e_k\frac{\partial^2e_k}{\partial(x,\theta)^2}+\lambda\sum_i\bar r_i\frac{\partial^2r_i}{\partial(x,\theta)^2},
$$

$$
\mathrm{Cov}\begin{bmatrix}\hat x\\ \hat\theta\end{bmatrix}\approx\sigma^2\bar H^{-1}\partial e^\top\partial e\,\bar H^{-1},\qquad
\mathrm{Cov}(\hat\theta)\approx\sigma^2\bar B^{-1}\bar Z^\top\bar Z\bar B^{-1},
$$

where $\bar B$ and $\bar Z$ are built from the blocks of $\bar H$, as at $u=0$.

### 6.2 What differs from the code

- **Unchanged:** the form of the formula and the middle matrix $\sigma^2\partial e^\top\partial e$. The noise
  enters linearly and only through $e$.
- **(a) The evaluation point moves** from $(x^*,\theta^*)$ to $(\bar x_\lambda,\bar\theta_\lambda)$.
- **(b) The Hessian gains curvature terms weighted by the residuals.**
  - At $u=0$, $\bar e=0$ and $\bar r=0$ exactly. The first-derivative blocks are then the exact Hessian, not
    an approximation.
  - Under the deviation, the extra terms are $O(u)$.
  - In `ode_correlation.py`, $e=Ox-y$ is linear and does not depend on $\theta$, so only the
    $\lambda\sum_i\bar r_i\,\partial^2r_i$ terms appear.
- **Both corrections scale with $u$, not with $\sigma$.** The relative error of the covariance does not depend
  on $\sigma$, whereas bias/sd grows like $u/\sigma$. Numbers in §10.1.

### 6.3 Practical consequences

- **After a fit:** evaluating at $(\hat x,\hat\theta)$, which estimates the pseudo-true point, takes care of (a).
  For (b), use the full Hessian at the fit.
- **At design time** (`sb_correlation.py`, before any data): neither correction can be computed without
  choosing a $u$. The code's numbers are the $u=0$ answer.
- **An estimated noise variance is inflated.** $\hat\sigma^2=\lVert\hat e\rVert^2/(n-\mathrm{edf})$ absorbs the
  systematic misfit $\lVert\bar e\rVert^2$. The inflation is larger for large $\lambda$, where the state follows
  the data less closely.
- **The covariance is around $\bar\theta_\lambda$, not $\theta^*$.** Around $\theta^*$ the mean squared error is
  $\mathrm{Cov}(\hat\theta)+(\bar\theta_\lambda-\theta^*)(\bar\theta_\lambda-\theta^*)^\top$. If $r_u$ is instead
  treated as random with covariance $Q$, the bias becomes extra variance, $WQW^\top$.

### 6.4 Covariance of the trajectory

The $x$-rows of the block inverse are
$[H^{-1}]_{x\cdot}=\big[J_{xx}^{-1}+J_{xx}^{-1}J_{x\theta}B^{-1}J_{\theta x}J_{xx}^{-1}\ ,\ -J_{xx}^{-1}J_{x\theta}B^{-1}\big]$.
Multiply by $\partial e^\top$ and collect terms using
$Z^\top=(\frac{\partial e}{\partial\theta})^{\top}-J_{\theta x}J_{xx}^{-1}(\frac{\partial e}{\partial x})^{\top}$:

$$
\frac{\partial\hat x}{\partial y}=J_{xx}^{-1}\Big(\frac{\partial e}{\partial x}\Big)^{\!\top}+\frac{\partial\hat x}{\partial\theta}B^{-1}Z^\top,\qquad
\mathrm{Cov}(\hat x)=\sigma^2\frac{\partial\hat x}{\partial y}\Big(\frac{\partial\hat x}{\partial y}\Big)^{\!\top}.
$$

The first term is the noise in the state fit with $\theta$ held fixed. The second is the error of $\hat\theta$,
$B^{-1}Z^\top\varepsilon$, propagated to the state. $\mathrm{Cov}(\hat x)$ therefore already contains the
uncertainty in $\theta$. Under the deviation, use the blocks of $\bar H$.

---

## 7. Intervals for the trajectory

### 7.1 What the sandwich interval covers

The interval $\hat x_t\pm z\,s_t$, with $s_t^2=[\mathrm{Cov}(\hat x)]_{tt}$, covers $\bar x_t$. Its coverage of
$x^\dagger_t$ is $P(\lvert N(b_t/s_t,1)\rvert\le z)$. At nominal 95%:

| $b_t/s_t$ | 0.5 | 1 | 2 |
|---|---|---|---|
| coverage | 92% | 83% | 48% |

### 7.2 Bayesian covariance

**Model.** The ODE residuals are random, $r(x,\theta)\sim N(0,(\sigma^2/\lambda)I)$, independent of
$\varepsilon$, and $\theta$ has a flat prior. Since $\det(\partial r/\partial x)=1$, $J/\sigma^2$ is the negative log
posterior up to a constant. The Laplace posterior covariance is $\sigma^2H^{-1}$; under the deviation, use the full
Hessian.

**Identity.** Write $H^{-1}=H^{-1}HH^{-1}$ and expand $H$:

$$
\sigma^2H^{-1}=\underbrace{\sigma^2H^{-1}\partial e^\top\partial e\,H^{-1}}_{\text{sandwich}}+\sigma^2\lambda\,H^{-1}\partial r^\top\partial r\,H^{-1}. \tag{7.1}
$$

From (3.2), the joint bias is $-\lambda H^{-1}\partial r^\top r_u$. If $r_u$ has mean $0$ and covariance
$(\sigma^2/\lambda)I$, the expected squared bias is
$\lambda^2H^{-1}\partial r^\top(\sigma^2/\lambda)\,\partial r\,H^{-1}$, which is the second term. So the Bayesian
covariance is the variance plus the squared bias expected under that model.

**$x$-block.**

$$
\sigma^2[H^{-1}]_{xx}=\sigma^2J_{xx}^{-1}+\frac{\partial\hat x}{\partial\theta}\,\sigma^2B^{-1}\Big(\frac{\partial\hat x}{\partial\theta}\Big)^{\!\top}. \tag{7.2}
$$

The second term is the uncertainty in $\theta$, by the law of total variance. Using $\sigma^2J_{xx}^{-1}$ alone,
i.e. the posterior of $x$ with $\theta$ fixed at $\hat\theta$, drops that term. This is the plug-in problem
(Kass & Steffey 1989).

### 7.3 One-number example

Take $J=\tfrac12(x-y)^2+\tfrac\lambda2(x-m)^2$ with $y=x^\dagger+\varepsilon$, and let $d=x^\dagger-m$ be the
deviation. Then $\hat x=(y+\lambda m)/(1+\lambda)$ and $\hat x-x^\dagger=(\varepsilon-\lambda d)/(1+\lambda)$.

- **$d$ fixed:** the bias is $-\lambda d/(1+\lambda)$ and the variance is $\sigma^2/(1+\lambda)^2$. This is the
  sandwich.
- **$d\sim N(0,\sigma^2/\lambda)$:** $E(\hat x-x^\dagger)^2=\sigma^2/(1+\lambda)=\sigma^2H^{-1}$. This is the
  Bayesian covariance.

Coverage of $x^\dagger$ at nominal 95% for $\lambda=1$, with the deviation measured in prior sds,
$k=d/(\sigma/\sqrt\lambda)$:

| true deviation $k$ | 0 | 1 | 2 | 3 | average over $k\sim N(0,1)$ |
|---|---|---|---|---|---|
| sandwich interval | 95% | 83% | 48% | 15% | 83% |
| Bayesian interval | 99.4% | 96% | 78% | 41% | 95% (exact) |

### 7.4 When the Bayesian interval is right

- **On average across time, not at every time point** (Nychka 1988; Marra & Wood 2012). Each grid point has its
  own deviation, so averaging over grid points plays the role of averaging over $k$.
- **Only if $\lambda$ is calibrated.** $\sigma^2/\lambda$ must match the per-step size of the remainder. A
  large hand-set $\lambda$ (e.g. $\lambda=100\approx$ NLS) makes the interval collapse to the sandwich.
- **It is conservative when $u\approx0$.**
- **Only the remainder enters.** The trajectory bias annihilates the parameter-like directions (§5.2), so the
  confounded part does not inflate the interval for the trajectory.
- **Under the deviation, compute it at the fit with the full Hessian.**

### 7.5 Estimating λ

Under the random-residual model of §7.2, with $n$ data, $n_x$ states and $p$ parameters, apply the Laplace
approximation over $(x,\theta)$ with a flat prior on $\theta$.

- **Integrand.** The negative log of the integrand is
  $J/\sigma^2+\tfrac n2\log(2\pi\sigma^2)+\tfrac{n_x}2\log(2\pi\sigma^2/\lambda)$.
- **Laplace step.** The Hessian of that expression is $H/\sigma^2$, in $n_x+p$ dimensions.

Together these give

$$
-2\log p(y\mid\lambda)\approx\frac{2J(\hat x,\hat\theta)}{\sigma^2}+\log\det H-n_x\log\lambda+(n-p)\log\sigma^2+\text{const}.
$$

Minimise this over $\lambda$. If $\sigma^2$ is unknown, minimise over it as well; the minimiser is
$\hat\sigma^2=2J(\hat x,\hat\theta)/(n-p)$. This criterion has not been checked numerically. GCV is an
alternative.

**Grid dependence.** The code's $\lambda$ has no $\Delta t$ factor. Since $r_i\approx\Delta t\,u(t_i)$, the model
$r_i\sim N(0,\sigma^2/\lambda)$ means that $u(t_i)$ has variance $\sigma^2/(\lambda\Delta t^2)$. The same $\lambda$
is therefore a different prior on $u$ on a different grid.

### 7.6 Alternatives

- **Worst-case bias** (Armstrong & Kolesár 2018, 2020).
  - Write $b_t=w_t^\top r_u$, where $w_t^\top$ is row $t$ of $-\lambda[H^{-1}]_{x\cdot}\partial r^\top$.
  - If $\lVert r_u\rVert\le\delta$, then $\lvert b_t\rvert\le\delta\lVert w_t\rVert$, and the interval is
    $\hat x_t\pm c_\alpha(\delta\lVert w_t\rVert/s_t)\,s_t$. Here $c_\alpha(\beta)$ is the $1-\alpha$ quantile of
    $\lvert N(\beta,1)\rvert$. The interval $z\,s_t+\delta\lVert w_t\rVert$ is a simpler, conservative version.
  - Since $w_t^\top\partial r/\partial\theta=0$, $\delta$ only needs to bound the part of the deviation orthogonal
    to the parameter directions.
  - The data cannot determine $\delta$ honestly (Low 1997). State it as an assumption, or report the intervals
    as a function of $\delta$.
- **Undersmoothing.** Use a smaller $\lambda$ and the plain sandwich interval. At bias/sd $=0.2$ the coverage
  is already 94.5% at nominal 95%.
- **Bias correction** (Hall 1992; Calonico, Cattaneo & Farrell 2018). Estimate $b$ from the fits at two values
  of $\lambda$ and subtract it. The corrected estimate is still linear in $y$, so recompute its covariance with
  the same machinery; do not reuse the old one.
- **Simultaneous bands.** Replace $z$ by the $1-\alpha$ quantile of $\max_t\lvert Z_t\rvert$, with
  $Z\sim N(0,\mathrm{Corr}(\hat x))$ (Krivobokova, Kneib & Claeskens 2010).

### 7.7 Not for θ

The $\theta\theta$-block of (7.1), $\sigma^2B^{-1}=\sigma^2B^{-1}Z^\top ZB^{-1}+E[\text{squared }\theta\text{ bias}]$, is
the mean squared error under random residuals. For a deterministic deviation it gives no coverage guarantee for
$\theta^*$, for two reasons:

- $\theta$ has few components, so there is nothing to average over.
- Its bias contains the parameter-like part, which no quantity computed from the data can calibrate (§8).

---

## 8. Diagnosis and correction after the fit

### 8.1 What cannot be diagnosed: the bias relative to θ*

**Even an exactly known $x^\dagger$ does not determine $\theta^*$** (§2.1).

**Projecting the fitted forcing onto $\partial f/\partial\theta$ gives zero by construction** (§4.2). The
parameter-like part, which is what causes the bias, is exactly what the fit removes from the forcing.

### 8.2 What can be diagnosed

**(a) Whether a deviation exists.** The remainder is identified.
- Compare $\lambda\lVert\hat r\rVert^2/\sigma^2$, or the autocorrelation of $\hat e$, with their distribution
  under $u=0$.
- Regress $\hat u$ on $\hat x$ to look for missing terms in $f$ (Hooker 2009).

**(b) Whether the targets disagree.** Both checks below use a single fit.

- **Weighted projections.** One Gauss–Newton step of the $w$-weighted least-deviation criterion, starting from
  $\hat\theta$ with $\hat x$ held fixed, gives
  $$
  \delta\theta_w\approx\Big(\int w\Big(\frac{\partial f}{\partial\theta}\Big)^{\!\top}\frac{\partial f}{\partial\theta}dt\Big)^{-1}\int w\Big(\frac{\partial f}{\partial\theta}\Big)^{\!\top}\hat u\,dt .
  $$
  - $w\equiv1$ gives $0$.
  - $w$ equal to one temperature or one time window gives the parameter that subset prefers.
  - If the matrix is singular, restrict to the identified combinations. For example, a single temperature
    identifies only $k(T)$.
- **Sensitivity to $\lambda$.** Differentiating the stationarity conditions in $\lambda$ gives
  $H\,d(\hat x,\hat\theta)/d\lambda=-\partial r^\top\hat r$. Then use
  $(\frac{\partial r}{\partial\theta})^{\top}\hat r=0$ and
  $\lambda(\frac{\partial r}{\partial x})^{\top}\hat r=-(\frac{\partial e}{\partial x})^{\top}\hat e$:
  $$
  \frac{d\hat\theta}{d\lambda}=\frac1\lambda[H^{-1}]_{\theta x}\Big(\frac{\partial e}{\partial x}\Big)^{\!\top}\hat e=-\frac1\lambda B^{-1}J_{\theta x}J_{xx}^{-1}\Big(\frac{\partial e}{\partial x}\Big)^{\!\top}\hat e .
  $$
- **Reading the result.** Under $u=0$ both quantities have mean about zero, and their sd follows from the same
  linearisation. If two targets $\theta_a$ and $\theta_b$ differ beyond noise, then
  $\max(\lvert\theta_a-\theta^*\rvert,\lvert\theta_b-\theta^*\rvert)\ge\tfrac12\lvert\theta_a-\theta_b\rvert$.

**(c) The bias relative to an identified target:** see §8.4.

### 8.3 The blind spot

Suppose the deviation is purely parameter-like. Then every estimator, weighting and $\lambda$ returns
$\theta^*+c$, so $\hat u\approx0$, $\delta\theta_w\approx0$ and $d\hat\theta/d\lambda\approx0$, while the bias $c$ can
be anything. A diagnostic that fires shows that some estimator is biased. A silent one shows nothing.

### 8.4 Correcting toward θ̃

By (3.6), $\bar\theta_\lambda-\tilde\theta$ is identified, so it can be estimated and removed. By (3.1), doing so
is the same as removing the trajectory bias. Three ways:

- **Refit with a smaller $\lambda$.** The $\lambda$-path is the path toward $\tilde\theta$.
- **Single-fit approximation:** $\hat\theta(0)\approx\hat\theta_\lambda-\lambda\,d\hat\theta/d\lambda$. This is first
  order in $\lambda$ and unreliable where the path bends.
- **For a weight $w\neq1$:** weighted gradient matching on an undersmoothed $\hat x$. Gradient matching on
  $\hat x_\lambda$ itself with uniform weights just returns $\hat\theta_\lambda$, by (3.1).

**What this buys:** a target that depends neither on $\lambda$ nor on the design.

**What it does not buy:**
- $\tilde\theta-\theta^*$ remains.
- $\tilde\theta$ depends on $w$ at the same order in $u$ as the correction itself.
- The variance increases.

---

## 9. Observation parameters

When $\theta$ includes parameters of $h$ ($L_0,C_0$ in SB), four things change:

- **$W(-\partial r/\partial\theta)=I-B^{-1}Z^\top\partial e/\partial\theta$** (Appendix A). In the columns of the
  observation parameters, a parameter-like residual is no longer mapped one to one. The dynamics columns still
  give the identity.
- **(3.1) no longer holds,** because $\theta$ also enters the data term. Stationarity now reads
  $(\frac{\partial r}{\partial\theta})^{\top}\hat r=-(\frac{\partial e}{\partial\theta})^{\top}\hat e/\lambda$.
- **The state also compensates for the biased observation map.** The $x$-rows become
  $J_{xx}b_x=-\lambda(\frac{\partial r}{\partial x})^{\top}\rho-(\frac{\partial e}{\partial x})^{\top}\frac{\partial e}{\partial\theta}(\bar\theta_\lambda-\theta^*)$.
- **Report intervals for the fitted mean $h(\hat x,\hat\theta)$ rather than for the state.** Use the joint
  covariance and the joint bias with $\partial h=[\partial h/\partial x\ \ \partial h/\partial\theta]$.

---

## 10. Numerical checks (SB)

**Setup:**
- parameterisation `"y"`;
- $(k_{\mathrm{ref}},E_a,m,n,L_0,C_0,Y_0)=(2.5,\ 50\text{ kJ/mol},\ 0.7,\ 1.3,\ 0.2,\ 1.0,\ 0.96)$, with
  $k_{\mathrm{ref}},E_a,m,n$ free on the log scale;
- temperatures 5, 25 and 40 °C;
- a 20-point grid over a horizon of 8;
- 8 observations per temperature unless stated otherwise;
- $\sigma=0.01$;
- $u(t)=\text{amp}\cdot\sin(1.5t)$, the same at every temperature.

Values are in $\ln\theta$.

### 10.1 Covariance error and the λ-path

The table gives the relative error of $\mathrm{Cov}(\hat\theta)$ (Frobenius norm) against the exact map
$d\hat\theta/dy$, obtained by re-solving the estimator.

| amp | $\lambda$ | $\ln\bar\theta_\lambda-\ln\theta^*$ ($k_{\mathrm{ref}},E_a,m,n$) | full $\bar H$ at the pseudo-true point | first-derivative blocks at the pseudo-true point | code (at $x^*,\theta^*$) |
|---|---|---|---|---|---|
| 0 | 1 | 0 | 3e-5 | 1e-7 | 1e-7 |
| 0.02 | 1 | (0.147, −0.014, 0.164, 0.050) | 2e-4 | 4.6% | 11% |
| 0.05 | 1 | (0.311, −0.040, 0.314, 0.109) | 7e-4 | 9.3% | 22% |
| 0.05 | 0.1 | (0.425, −0.042, 0.375, 0.155) | 1e-3 | 15% | 36% |

The full-$\bar H$ column shows finite-difference error only: it is $3\times10^{-5}$ already at $u=0$.

### 10.2 Bias composition (amp 0.02, λ = 1)

| term | $k_{\mathrm{ref}}$ | $E_a$ | $m$ | $n$ |
|---|---|---|---|---|
| first order, $Wr_u$ | +0.150 | −0.014 | +0.188 | +0.051 |
| exact deviation-induced | +0.147 | −0.014 | +0.164 | +0.050 |
| noise-induced, $\tfrac12\sigma^2\sum_k\partial^2\hat\theta/\partial y_k^2$ | +0.017 | +0.002 | +0.002 | +0.004 |
| sd (sandwich at $u=0$) | 0.171 | 0.027 | 0.132 | 0.081 |
| bias / sd | 0.86 | −0.51 | 1.24 | 0.62 |

At amp 0.002, the first-order and exact biases agree to about 1%.

### 10.3 Restricted class (20 observations per temperature, λ = 1, amp 0.02)

Here the forcing is unpenalised and lies in a B-spline basis shared across temperatures.

| forcing class | bias ($k_{\mathrm{ref}},E_a,m,n$) | sd |
|---|---|---|
| none (standard fit) | (0.075, 0.004, 0.076, 0.039) | (0.126, 0.015, 0.095, 0.056) |
| 8 splines (true $u$ in the class) | (0.0005, 0.0000, 0.0006, 0.0002) | (0.189, 0.021, 0.189, 0.089) |
| 4 splines (true $u$ not in the class) | (−0.025, 0.014, −0.055, 0.012) | (0.182, 0.019, 0.184, 0.087) |

**Why it works:** the class (forcing independent of temperature) excludes the parameter directions, which do
depend on temperature. That is an assumption on $u$, not a result.

**When it pays:** for $k_{\mathrm{ref}}$, the restricted class has the lower RMSE only when $\sigma\lesssim0.005$.

### 10.4 Reparameterisation (amp 0.02, λ = 1)

The references were chosen with `choose_reference`, applied to the penalised estimator's covariance.

| rate parameter | bias | sd | bias/sd | worst-case bias per unit deviation, /sd |
|---|---|---|---|---|
| $\ln k_{\mathrm{ref}}$ at $\bar T$ | +0.147 | 0.171 | 0.86 | 145 |
| $\ln r$, single reference ($\alpha_r=0.21$, $T_r=9.2$ °C) | −0.033 | 0.033 | 1.02 | 199 |
| $\ln r$, two references ($\alpha_r=0.37$, $\alpha_s=0.52$, $T_r=11.6$ °C) | −0.0046 | 0.018 | 0.26 | 235 |
| $\ln E_a,\ \ln m,\ \ln n$ (every parameterisation) | −0.014, +0.164, +0.050 | 0.027, 0.132, 0.081 | −0.51, 1.24, 0.62 | — |

### 10.5 Not yet checked numerically

- the identity (3.1);
- the decomposition (3.6);
- the trajectory bias (5.1);
- the coverage of the intervals in §7;
- the $\lambda$ criterion of §7.5;
- the diagnostics of §8.2.

---

## 11. Literature status

**Published:**

- **Least-deviation parameter as the target under misspecification, for two-step estimators:** Bhaumik &
  Ghosal (2015), eq. (2.7), $\psi(f)=\arg\min_\eta\int\lVert f'-F(t,f,\eta)\rVert^2w\,dt$: "the map ψ extends the
  definition of the parameter θ beyond the model".
- **Forcing functions as a lack-of-fit diagnostic, and their confounding with parameters:** Hooker (2009). Hooker
  & Ellner (2015) estimate $\theta$ first, by gradient matching with zero forcing, and only then the forcing,
  "to ensure the identifiability of parameters".
- **Tracking:** Brunel & Clairon (arXiv 1410.7554), Remark 2.4, provide no theory under misspecification. Clairon
  & Brunel (2018) prove consistency for the well-specified case.
- **Generalised profiling:** Qi & Zhao (2010) give asymptotics for the well-specified case with $\lambda\to\infty$.
- **Output-space pseudo-true values:** White (1982) for NLS; Tuo & Wu ($L^2$ calibration of computer models).
- **Intervals for the trajectory:** standard smoothing results, applied here by analogy and not checked for ODE
  tracking: Wahba (1983), Nychka (1988), Marra & Wood (2012), Armstrong & Kolesár (2018, 2020), Low (1997),
  Hall (1992), Calonico, Cattaneo & Farrell (2018), Krivobokova, Kneib & Claeskens (2010), Kass & Steffey (1989).

**Not found:**

- a definition of the own $\lambda$- and design-dependent pseudo-true value of generalised profiling or tracking;
- the characterisation $D\mathbf S=I$ (§2.2);
- the identity (3.1) and the decomposition (3.6);
- the trajectory bias (5.1) for tracking.

**Search caveat.** The search was limited. Theses and the JRSSB discussion of Ramsay et al. (2007) were not
checked. The smoothing references are cited from memory; check them before citing.

---

## 12. Open items

1. **Coverage experiment.** Monte Carlo coverage of $x^\dagger$ by the sandwich, Bayesian and worst-case
   intervals, per time point and averaged over time. Run it with $\lambda$ fixed and with $\lambda$ chosen by
   §7.5.
2. **Check the formulas of §10.5 over a $\lambda$ sweep.** Include the bias–variance curve of correcting toward
   $\tilde\theta$.
3. **Diagnostics.** Compute the diagnostics of §8.2 with their sd, and compare the half-spread bound with the
   known bias. Use a purely parameter-like $u$ to show the blind spot.
4. **Noise-variance inflation.** How much $\hat\sigma^2$ is inflated, as a function of $\lambda$.
5. **Full Hessian.** Coverage of the intervals for $\theta$ with the first-derivative blocks vs the full Hessian at
   the fit.
6. **Missing document.** The module docstrings cite `docs/param-covariance.md`, which does not exist. The
   derivation for $u=0$ could go there.

---

## References

- Armstrong, T. B. & Kolesár, M. (2018). Optimal inference in a class of regression models. *Econometrica* 86, 655–683.
- Armstrong, T. B. & Kolesár, M. (2020). Simple and honest confidence intervals in nonparametric regression. *Quantitative Economics* 11, 1–39.
- Bhaumik, P. & Ghosal, S. (2015). Bayesian two-step estimation in differential equation models. *Electronic Journal of Statistics* 9, 3124–3154. [arXiv:1411.0793](https://arxiv.org/abs/1411.0793)
- Brunel, N. J.-B. & Clairon, Q. (2014). A tracking approach to parameter estimation in linear ordinary differential equations. [arXiv:1410.7554](https://arxiv.org/abs/1410.7554v1)
- Calonico, S., Cattaneo, M. D. & Farrell, M. H. (2018). On the effect of bias estimation on coverage accuracy in nonparametric inference. *JASA* 113, 767–779.
- Clairon, Q. & Brunel, N. J.-B. (2018). Optimal control and additive perturbations help in estimating ill-posed and uncertain dynamical systems. *JASA* 113, 1195–1209.
- Hall, P. (1992). Effect of bias estimation on coverage accuracy of bootstrap confidence intervals for a probability density. *Annals of Statistics* 20, 675–694.
- Hooker, G. (2009). Forcing function diagnostics for nonlinear dynamics. *Biometrics* 65, 928–936.
- Hooker, G. & Ellner, S. P. (2015). Goodness of fit in nonlinear dynamics: misspecified rates or misspecified states? *Annals of Applied Statistics* 9, 754–776. [arXiv:1312.0294](https://arxiv.org/abs/1312.0294)
- Kass, R. E. & Steffey, D. (1989). Approximate Bayesian inference in conditionally independent hierarchical models. *JASA* 84, 717–726.
- Krivobokova, T., Kneib, T. & Claeskens, G. (2010). Simultaneous confidence bands for penalized spline estimators. *JASA* 105, 852–863.
- Low, M. G. (1997). On nonparametric confidence intervals. *Annals of Statistics* 25, 2547–2554.
- Marra, G. & Wood, S. N. (2012). Coverage properties of confidence intervals for generalized additive model components. *Scandinavian Journal of Statistics* 39, 53–74.
- Nychka, D. (1988). Bayesian confidence intervals for smoothing splines. *JASA* 83, 1134–1143.
- Qi, X. & Zhao, H. (2010). Asymptotic efficiency and finite-sample properties of the generalized profiling estimation of parameters in ordinary differential equations. *Annals of Statistics* 38, 435–481. [arXiv:0903.3400](https://arxiv.org/abs/0903.3400)
- Ramsay, J. O., Hooker, G., Campbell, D. & Cao, J. (2007). Parameter estimation for differential equations: a generalized smoothing approach. *JRSS B* 69, 741–796.
- Tuo, R. & Wu, C. F. J. (2015). Efficient calibration for imperfect computer models. *Annals of Statistics* 43, 2331–2352. [arXiv:1507.07280](https://arxiv.org/abs/1507.07280)
- Wahba, G. (1983). Bayesian "confidence intervals" for the cross-validated smoothing spline. *JRSS B* 45, 133–150.
- White, H. (1982). Maximum likelihood estimation of misspecified models. *Econometrica* 50, 1–25.

---

## Appendix A. The bias map W

**Closed form.** The $\theta$-rows of $H^{-1}$ are $B^{-1}[-J_{\theta x}J_{xx}^{-1},\ I]$, so (3.2) gives

$$
\bar\theta_\lambda-\theta^*\approx-B^{-1}\Big[\lambda\Big(\frac{\partial r}{\partial\theta}\Big)^{\!\top}-J_{\theta x}\,\lambda J_{xx}^{-1}\Big(\frac{\partial r}{\partial x}\Big)^{\!\top}\Big]r_u .
$$

From the definitions of $J_{\theta x}$ and $J_{xx}$:

$$
\lambda\Big(\frac{\partial r}{\partial\theta}\Big)^{\!\top}=\Big[J_{\theta x}-\Big(\frac{\partial e}{\partial\theta}\Big)^{\!\top}\frac{\partial e}{\partial x}\Big]\Big(\frac{\partial r}{\partial x}\Big)^{-1},\qquad
\lambda J_{xx}^{-1}\Big(\frac{\partial r}{\partial x}\Big)^{\!\top}=\Big[I-J_{xx}^{-1}\Big(\frac{\partial e}{\partial x}\Big)^{\!\top}\frac{\partial e}{\partial x}\Big]\Big(\frac{\partial r}{\partial x}\Big)^{-1}.
$$

Substituting, the bracket becomes
$-\big[(\frac{\partial e}{\partial\theta})^{\top}-J_{\theta x}J_{xx}^{-1}(\frac{\partial e}{\partial x})^{\top}\big]\frac{\partial e}{\partial x}(\frac{\partial r}{\partial x})^{-1}=-Z^\top\frac{\partial e}{\partial x}(\frac{\partial r}{\partial x})^{-1}$.
Hence $\bar\theta_\lambda-\theta^*\approx B^{-1}Z^\top\frac{\partial e}{\partial x}(\frac{\partial r}{\partial x})^{-1}r_u=Wr_u$.

**$Z^\top\mathbf S=B$.** Let $P=(\frac{\partial r}{\partial x})^{-1}\frac{\partial r}{\partial\theta}$, so that
$\mathbf S=\frac{\partial e}{\partial\theta}-\frac{\partial e}{\partial x}P$. Expanding the blocks, and using
$\frac{\partial r}{\partial\theta}-\frac{\partial r}{\partial x}P=0$:

$$
J_{x\theta}-J_{xx}P=\Big(\frac{\partial e}{\partial x}\Big)^{\!\top}\mathbf S,\qquad
J_{\theta\theta}-J_{\theta x}P=\Big(\frac{\partial e}{\partial\theta}\Big)^{\!\top}\mathbf S .
$$

Therefore

$$
Z^\top\mathbf S=\Big(\frac{\partial e}{\partial\theta}\Big)^{\!\top}\mathbf S-J_{\theta x}J_{xx}^{-1}\Big(\frac{\partial e}{\partial x}\Big)^{\!\top}\mathbf S
=J_{\theta\theta}-J_{\theta x}P-J_{\theta x}J_{xx}^{-1}(J_{x\theta}-J_{xx}P)=B .
$$

**$W(-\partial r/\partial\theta)$.**

$$
W\Big(-\frac{\partial r}{\partial\theta}\Big)=-B^{-1}Z^\top\frac{\partial e}{\partial x}P=B^{-1}Z^\top\Big(\mathbf S-\frac{\partial e}{\partial\theta}\Big)=I-B^{-1}Z^\top\frac{\partial e}{\partial\theta}.
$$

For a dynamics parameter $j$, column $j$ of $\partial e/\partial\theta$ is zero, so column $j$ of
$W(-\partial r/\partial\theta)$ is the unit vector $e_j$. This holds even when observation parameters are also free.
