# Decorrelating the rate parameter of an ODE model by reparameterisation

**Scope.** This note records a method for removing the correlation between the rate parameter of a kinetic
ODE and its other parameters (activation energy, reaction orders), and its application to the
Šesták–Berggren (SB) model in `sb_correlation.py`. It covers the derivation, how the reference
points are selected, the numerical results at the app's default operating point, the relation to the
tracking estimators, and the literature behind each step.

**Two caveats.**

1. **Everything here is local** (asymptotic, delta-method). Reparameterising never changes the
   information in the data. It only changes which combinations of parameters are reported as separate,
   and therefore their correlations.
2. **Not all of this is published.** Section 10 separates the established parts, with references,
   from the parts I found no published source for. The references were checked against abstracts,
   catalogue records and citing papers; only Box (1960) was read in full. Check page and section
   numbers against the originals before citing.

---

## 1. Setting and notation

| symbol | meaning |
|---|---|
| $\alpha(t;\theta)$ | conversion, exact solution of the ODE |
| $f(\alpha,\theta)$ | rate law (right-hand side of the ODE) |
| $\theta=(A,E,m,n,L_0,C_0)$ | parameters |
| $y$ | measured quantity |
| $\psi_j(\alpha)$ | "covariate" of parameter $j$ (§1.3) |
| $S_j(t)$ | sensitivity of the solution to $\ln\theta_j$ (§1.4) |
| $K(t,s)$ | propagation factor of the sensitivity equation |
| $\mathbf S$ | NLS data Jacobian (one row per sample, one column per parameter) |
| $\boldsymbol\Sigma$, $\mathcal I$ | NLS covariance and information, $\boldsymbol\Sigma=\sigma^2\mathcal I^{-1}$, $\mathcal I=\mathbf S^\top\mathbf S$ |
| $\mathbf P$ | Jacobian of a change of parameters |
| $\mathbf x$ | *app only*: the tracking estimator's discretised state vector (a free unknown; §8) |

### 1.1 Model and observations (α-space, "reaction just started")

$$
\frac{d\alpha}{dt}=f(\alpha,\theta)=A\,e^{-E/RT}\,\alpha^{m}(1-\alpha)^{n},\qquad \alpha(0)=\varepsilon\ \text{(known)},
$$

$$
y_T(t_i)=C_0-(C_0-L_0)\,\alpha_T(t_i)+\text{noise},\qquad \text{noise}\sim\mathcal N(0,\sigma^2)\ \text{i.i.d.}
$$

NLS fits $\theta$ to the exact ODE solution. The model output is nonlinear in $\theta$, and nothing below
assumes otherwise. The SB form is from Šesták & Berggren (1971). Its use in kinetics is reviewed by
Šimon (2011) and Vyazovkin et al. (2011), and in pharmaceutical stability by Clénet (2018) and AccelStab.

### 1.2 Log-parameters

Sensitivities are taken with respect to $\ln\theta_j$: $\partial/\partial\ln\theta_j=\theta_j\,\partial/\partial\theta_j$, so
$\mathbf S_{\log}=\mathbf S_{\text{plain}}\mathbf D$ and $\boldsymbol\Sigma_{\log}=\mathbf D^{-1}\boldsymbol\Sigma_{\text{plain}}\mathbf D^{-1}$, with $\mathbf D=\operatorname{diag}(\theta)$.

- **Correlations are unchanged** by this diagonal rescaling.
- **What it buys:** the columns become dimensionless, standard deviations become relative errors, and
  sums of variances (the A-criterion, $\operatorname{tr}\boldsymbol\Sigma$) can be compared across
  parameters with different units.
- **Limitation:** it requires strictly positive parameters.

### 1.3 Direct derivatives of the rate law

$$
\ln f=\ln A-\frac{E}{RT}+m\ln\alpha+n\ln(1-\alpha)
\quad\Longrightarrow\quad
\frac{\partial f}{\partial\ln\theta_j}=f\,\psi_j,\qquad
\psi_A=1,\ \ \psi_E=-\frac{E}{RT},\ \ \psi_m=m\ln\alpha,\ \ \psi_n=n\ln(1-\alpha).
$$

These derivatives are taken at fixed $\alpha$ and $T$. Note that $\psi_m<0$ and $\psi_n<0$ for every $\alpha\in(0,1)$.

### 1.4 Sensitivity equation (Bard 1974)

With $S_j(t)=\partial\alpha(t;\theta)/\partial\ln\theta_j$:

$$
\frac{dS_j}{dt}=\frac{\partial f}{\partial\alpha}S_j+f\,\psi_j,\qquad S_j(0)=0
\qquad\Longrightarrow\qquad
S_j(t)=\int_0^tK(t,s)\,f(\alpha(s))\,\psi_j(\alpha(s))\,ds,\quad
K(t,s)=\exp\!\Big(\int_s^t\tfrac{\partial f}{\partial\alpha}d\tau\Big)>0 .
$$

Every parameter goes through the **same linear filter** $\mathcal K[g]=\int_0^tK\,f\,g\,ds$:
$S_j=\mathcal K[\psi_j]$, and $S_A=\mathcal K[1]>0$. The data Jacobian has entries
$-(C_0-L_0)S_j(t_i)$ for $j\in\{A,E,m,n\}$, $C_0(1-\alpha)$ for $C_0$, and $L_0\alpha$ for $L_0$. The $C_0$
and $L_0$ columns are *not* filtered covariates; this matters in §5.

*Checked:* the sensitivities from the variational equation agree with the app's finite differences
to within $6\times10^{-4}$ (relative).

### 1.5 One master curve for all temperatures

With $\alpha(0)=\varepsilon$ fixed, the isothermal solutions are exactly $\alpha(t;T)=F\big(k(T)\,t;\,m,n\big)$.
The curves at different temperatures are the same curve on a different clock: the 5 °C and 37 °C
curves coincide to $6\times10^{-15}$ on the rescaled clock. Temperature therefore identifies $E$, while
everything that separates the rate from $m,n$ comes from the shape of one curve. A non-isothermal
programme $T(t)$ gives $\alpha=F(\int k\,dt)$, which is still a change of clock, so it does not break this
structure either.

---

## 2. Why the rate is correlated with $m$ and $n$

Split $\ln\alpha(s)=\bar\ell+\delta(s)$. Because $\mathcal K$ is linear:

$$
S_m=\underbrace{m\bar\ell\,S_A}_{\text{mean part}}+\underbrace{m\,\mathcal K[\delta]}_{\text{fluctuation part}},
\qquad m\bar\ell=\frac{\langle S_m,S_A\rangle}{\langle S_A,S_A\rangle}\ \ (\Rightarrow\ \mathcal K[\delta]\perp S_A).
$$

With only the rate and $m$ estimated, $\rho(A,m)=-\cos(S_m,S_A)$ and

$$
\cos^2(S_m,S_A)=\frac{1}{1+\kappa^2},\qquad
\kappa=\frac{\|m\,\mathcal K[\delta]\|}{\|m\bar\ell\,S_A\|}.
$$

A change $\Delta\ln m=\epsilon$ multiplies the rate by $e^{m\epsilon\bar\ell}\cdot e^{m\epsilon\delta(s)}$. The first
factor is indistinguishable from a change of $\ln A$; only the second can be told apart, and $\kappa$
measures its size.

- **The sign of $\ln\alpha$** does not make the correlation high by itself. Together with $w\ge0$
  (§5.1), it makes the mean part **unavoidable**: $\bar\ell<0$ for every design.
- **How high the correlation is** depends on $\kappa$. At the default design (§6):

| step | $\lvert\rho(\text{rate},m)\rvert$ |
|---|---|
| spread of $\ln\alpha$ under the trajectory weights, unfiltered: CV $=1.73/2.30=0.75$, $1/\sqrt{1+\mathrm{CV}^2}$ | 0.80 |
| + the filter $\mathcal K$ averages out the fluctuation: $\kappa=0.27$ (exact two-parameter value) | 0.966 |
| + the other parameters absorb part of the remaining fluctuation (marginal value in the full covariance) | 0.983 |

**Design cannot fix this efficiently** (NLS covariance, 60 samples, at most 6 temperatures, log-parameter SDs per unit $\sigma$):

| design | $\rho(k,m)$ | $\rho(k,n)$ | $\rho(m,n)$ | SD $\ln m$ | SD $\ln n$ |
|---|---|---|---|---|---|
| uniform 6×10 | 0.98 | 0.93 | 0.88 | 3.2 | 4.2 |
| D-optimal | 0.99 | 0.91 | 0.87 | 2.4 | 3.6 |
| A-optimal | 0.97 | 0.85 | 0.79 | 2.1 | 3.1 |
| decorrelation-optimal | 0.14 | 0.54 | 0.50 | 8.6 | 9.4 |
| optimised for $\rho(k,m)^2+\rho(k,n)^2$ only | 0.00 | 0.00 | 0.94 | 5.6 | 6.5 |
| D-optimal, horizon $t=24$ | 0.99 | 0.92 | 0.88 | 2.8 | 3.6 |

- Designs that maximise information leave $\rho\approx0.98$.
- Designs that remove the correlation do it by discarding information about $m$ and $n$.

Box (1960, p. 815) makes the general point: association between estimates sometimes arises "from the
nature of the response function itself, and no design can yield estimates that are not heavily associated".

---

## 3. The general method (any parametrised first-order ODE model)

### 3.0 Setting

$$
\dot x=f(x,t;\theta),\qquad x(0)=x_0(\theta),\qquad
y_i=h\big(x(t_i),\theta\big)+\varepsilon_i,\quad \varepsilon_i\sim\mathcal N(0,\boldsymbol\Sigma_\varepsilon)\ \text{independent},
$$

with state $x\in\mathbb R^d$ and parameters $\theta\in\mathbb R^p$, split into two blocks:

| block | role | SB example (§4) |
|---|---|---|
| $\theta_{\mathcal N}\in\mathbb R^q$ | parameters to be **redefined** (the nuisance), typically a rate scale | $A$ |
| $\theta_{\mathcal S}$ | all other parameters, **kept** with their meaning | $E,m,n,L_0,C_0$ |

**Sensitivities** (Bard 1974). $\mathbf S(t)=\partial x/\partial\theta\in\mathbb R^{d\times p}$ solves the variational equation

$$
\dot{\mathbf S}=f_x\,\mathbf S+f_\theta,\qquad \mathbf S(0)=\partial x_0/\partial\theta ,
$$

and the data Jacobian has rows $\mathbf J_i=h_x\big(x(t_i)\big)\mathbf S(t_i)+h_\theta$.

**Covariance.** For NLS / maximum likelihood, $\mathcal I=\sum_i\mathbf J_i^\top\boldsymbol\Sigma_\varepsilon^{-1}\mathbf J_i$ and $\boldsymbol\Sigma=\mathcal I^{-1}$, the
Cramér–Rao bound. For other M-estimators, such as the tracking estimators of §8, $\boldsymbol\Sigma$ is a sandwich
$\mathbf B^{-1}\mathbf M\mathbf B^{-1}$. Everything below uses only $\boldsymbol\Sigma$, and the bread and meat transform in the same way.

**Coordinates.** The derivation is written in plain parameters. Log-parameters (§1.2) are an optional
choice: replace $\theta$ by $\ln\theta$ throughout. They are convenient when parameters are positive and span
orders of magnitude, when the rate law is multiplicative (Arrhenius, power laws), so that a rate scale is
naturally handled through its logarithm, and because standard deviations become relative errors. Nothing
below *requires* them:

- a separate monotone transformation of each parameter has a diagonal Jacobian, so it leaves every
  correlation unchanged (up to sign);
- in particular $\operatorname{Cov}(\ln\hat\theta'_{\mathcal N},\ln\hat\theta_j)\approx\operatorname{Cov}(\hat\theta'_{\mathcal N},\hat\theta_j)/(\theta'_{\mathcal N}\theta_j)$, so the decorrelating
  reparameterisation is the same in plain and in log coordinates;
- only its coefficients are expressed differently ($c^{\log}_j=c^{\text{plain}}_j\,\theta_j/\theta_{\mathcal N}$ for scalar $\theta_{\mathcal N}$).

### Step 1: choose which parameters to redefine
Decide which parameters may change meaning ($\theta_{\mathcal N}$); all the others ($\theta_{\mathcal S}$) are kept. This step is not
optional:

- any covariance can be diagonalised by infinitely many linear maps (eigenvectors, Cholesky,
  $\boldsymbol\Sigma^{-1/2}$ times any rotation);
- unit-determinant maps leave $\det\boldsymbol\Sigma$ unchanged.

Without a target, "optimal decorrelation" is ill-posed, and decorrelation never creates information.
*Reference:* the interest/nuisance split of Cox & Reid (1987): their nuisance $\lambda$ is $\theta_{\mathcal N}$, their
interest parameter $\psi$ is $\theta_{\mathcal S}$.

### Step 2: general reparameterisation of the nuisance
Replace $\theta_{\mathcal N}$ by an arbitrary smooth function that is invertible in $\theta_{\mathcal N}$:

$$
\theta'_{\mathcal N}=g(\theta_{\mathcal N},\theta_{\mathcal S}),\qquad \det\frac{\partial g}{\partial\theta_{\mathcal N}}\neq0 .
$$

The reparameterised ODE is whatever results from substituting $\theta_{\mathcal N}=g^{-1}(\theta'_{\mathcal N},\theta_{\mathcal S})$:

$$
\dot x=f\big(x,t;\,g^{-1}(\theta'_{\mathcal N},\theta_{\mathcal S}),\theta_{\mathcal S}\big),
$$

and no functional form is imposed. *Reference:* Cox & Reid (1987), new nuisance $\eta(\psi,\lambda)$.

### Step 3: local covariance fixes the gradient, and the gradient has an optimum

**(i) Only the first derivatives of $g$ matter.** Collect the new parameters in $\phi=(\theta'_{\mathcal N},\theta_{\mathcal S})$, a smooth
function of $\theta$. By the delta method, the covariance of their estimates is, to first order,

$$
\boldsymbol\Sigma_\phi\approx\mathbf P\,\boldsymbol\Sigma\,\mathbf P^\top,\qquad \mathbf P=\frac{\partial\phi}{\partial\theta}\Big|_{\hat\theta}.
$$

Two choices of $g$ with the same first derivatives at $\hat\theta$ give the same local covariance. Higher
derivatives matter only in Step 4.

**(ii) The structure of $\mathbf P$.** The rows of $\theta_{\mathcal S}$ are rows of the identity; only the $q$ rows of $\theta'_{\mathcal N}$ are new.
Expanding $g$ to first order around $\hat\theta$ gives the total differential, i.e. the first-order change of $\theta'_{\mathcal N}$
caused by small changes $d\theta_{\mathcal N}$, $d\theta_{\mathcal S}$:

$$
d\theta'_{\mathcal N}=\mathbf Q\,d\theta_{\mathcal N}+\tilde{\mathbf C}\,d\theta_{\mathcal S},\qquad
\mathbf Q=\frac{\partial g}{\partial\theta_{\mathcal N}}\Big|_{\hat\theta}\ (q\times q,\ \text{invertible}),\qquad
\tilde{\mathbf C}=\frac{\partial g}{\partial\theta_{\mathcal S}}\Big|_{\hat\theta}.
$$

Taking the small changes to be the estimation errors ($d\theta\approx\hat\theta-\theta$), this linear relation is what
turns $\boldsymbol\Sigma$ into $\boldsymbol\Sigma_\phi$ in (i).

**(iii) $\mathbf Q$ can be set to the identity.** Replacing $\theta'_{\mathcal N}$ by $\mathbf Q^{-1}\theta'_{\mathcal N}$ is an invertible linear map within the
$\theta'_{\mathcal N}$ block. It changes $\operatorname{Cov}(\hat\theta'_{\mathcal N},\hat\theta_{\mathcal S})$ into $\mathbf Q^{-1}\operatorname{Cov}(\hat\theta'_{\mathcal N},\hat\theta_{\mathcal S})$, so whether that cross-covariance
is zero is unaffected. (For scalar $\theta_{\mathcal N}$ it is just a rescaling, which leaves correlations unchanged.) Set
$\mathbf Q=\mathbf I$ and $\mathbf C=\mathbf Q^{-1}\tilde{\mathbf C}$:

$$
d\theta'_{\mathcal N}=d\theta_{\mathcal N}+\mathbf C\,d\theta_{\mathcal S} .
$$

This normalisation is what makes "minimum variance" meaningful below. Without it, the covariance of
$\hat\theta'_{\mathcal N}$ could be made as small as desired simply by shrinking $\mathbf Q$.

**(iv) This is not a restriction on the form of $g$.** Every smooth invertible $g$ produces some matrix $\mathbf C$,
and every $\mathbf C$ is produced by some $g$ (for example $g=\theta_{\mathcal N}+\mathbf C(\theta_{\mathcal S}-\hat\theta_{\mathcal S})$). Locally, $\mathbf C$ is the *only*
thing the choice of reparameterisation can change, so optimising over $\mathbf C$ is optimising over all
reparameterisations of $\theta_{\mathcal N}$ that keep $\theta_{\mathcal S}$.

**(v) The optimum.** By (ii)–(iii), $\hat\theta'_{\mathcal N}\approx\text{const}+\hat\theta_{\mathcal N}+\mathbf C\hat\theta_{\mathcal S}$. Covariance is bilinear, so

$$
\operatorname{Cov}(\hat\theta'_{\mathcal N})=\boldsymbol\Sigma_{\mathcal N\mathcal N}+\mathbf C\boldsymbol\Sigma_{\mathcal S\mathcal N}+\boldsymbol\Sigma_{\mathcal N\mathcal S}\mathbf C^\top+\mathbf C\boldsymbol\Sigma_{\mathcal S\mathcal S}\mathbf C^\top,
\qquad
\operatorname{Cov}(\hat\theta'_{\mathcal N},\hat\theta_{\mathcal S})=\boldsymbol\Sigma_{\mathcal N\mathcal S}+\mathbf C\boldsymbol\Sigma_{\mathcal S\mathcal S}.
$$

Completing the square, with $\mathbf C^\star=-\boldsymbol\Sigma_{\mathcal N\mathcal S}\boldsymbol\Sigma_{\mathcal S\mathcal S}^{-1}$:

$$
\operatorname{Cov}(\hat\theta'_{\mathcal N})=(\mathbf C-\mathbf C^\star)\,\boldsymbol\Sigma_{\mathcal S\mathcal S}\,(\mathbf C-\mathbf C^\star)^\top+\underbrace{\big(\boldsymbol\Sigma_{\mathcal N\mathcal N}-\boldsymbol\Sigma_{\mathcal N\mathcal S}\boldsymbol\Sigma_{\mathcal S\mathcal S}^{-1}\boldsymbol\Sigma_{\mathcal S\mathcal N}\big)}_{\text{Schur complement}},
\qquad
\operatorname{Cov}(\hat\theta'_{\mathcal N},\hat\theta_{\mathcal S})=(\mathbf C-\mathbf C^\star)\,\boldsymbol\Sigma_{\mathcal S\mathcal S}.
$$

The first term is positive semi-definite and vanishes only at $\mathbf C=\mathbf C^\star$, and $\boldsymbol\Sigma_{\mathcal S\mathcal S}$ is invertible. Therefore:

$$
\boxed{\ \mathbf C^\star=-\boldsymbol\Sigma_{\mathcal N\mathcal S}\boldsymbol\Sigma_{\mathcal S\mathcal S}^{-1}\quad\text{is the unique }\mathbf C\text{ with }\operatorname{Cov}(\hat\theta'_{\mathcal N},\hat\theta_{\mathcal S})=0,\ \text{and it minimises }\operatorname{Cov}(\hat\theta'_{\mathcal N})\text{ (Loewner order)}\ }
$$

Because $\theta_{\mathcal S}$ contains every other parameter, the block-inverse identities give two more forms of the same
result:

$$
\mathbf C^\star=\mathcal I_{\mathcal N\mathcal N}^{-1}\,\mathcal I_{\mathcal N\mathcal S},\qquad
\operatorname{Cov}_{\min}(\hat\theta'_{\mathcal N})=\boldsymbol\Sigma_{\mathcal N\mathcal N}-\boldsymbol\Sigma_{\mathcal N\mathcal S}\boldsymbol\Sigma_{\mathcal S\mathcal S}^{-1}\boldsymbol\Sigma_{\mathcal S\mathcal N}=\mathcal I_{\mathcal N\mathcal N}^{-1}.
$$

- **Zero cross-covariance and minimum covariance are the same condition.** "Minimum in the Loewner
  order" means every linear combination of $\theta'_{\mathcal N}$ has the smallest possible variance. For scalar $\theta_{\mathcal N}$ this is
  the statement $\nabla_{\mathbf c}\operatorname{Var}(\hat\theta'_{\mathcal N})=2\operatorname{Cov}(\hat\theta'_{\mathcal N},\hat\theta_{\mathcal S})$. Intuitively: if $\hat\theta'_{\mathcal N}$ were still correlated with some
  $\hat\theta_j$, subtracting a suitable multiple of $\hat\theta_j$ would lower its variance.
- **It is also information-orthogonality.** Locally $\theta_{\mathcal N}=\theta'_{\mathcal N}-\mathbf C\theta_{\mathcal S}$, so by the chain rule the data-Jacobian
  columns of $\theta_{\mathcal S}$ in the new parameters are $\mathbf J'_{\mathcal S}=\mathbf J_{\mathcal S}-\mathbf J_{\mathcal N}\mathbf C$, while $\mathbf J'_{\mathcal N}=\mathbf J_{\mathcal N}$. The condition
  $\mathbf J_{\mathcal N}^\top\boldsymbol\Sigma_\varepsilon^{-1}\mathbf J'_{\mathcal S}=0$ (a block-diagonal information matrix) gives exactly $\mathbf C=\mathcal I_{\mathcal N\mathcal N}^{-1}\mathcal I_{\mathcal N\mathcal S}=\mathbf C^\star$. This is the
  Cox–Reid condition $i_{\lambda\lambda}\,\partial\lambda/\partial\psi=-i_{\lambda\psi}$ (along curves of constant $\theta'_{\mathcal N}$) evaluated at a point. With
  every other parameter in $\theta_{\mathcal S}$, information-orthogonality and zero cross-covariance coincide.
- **$\mathbf C^\star$ is the best linear predictor** of $\hat\theta_{\mathcal N}$ from $\hat\theta_{\mathcal S}$, i.e. a partial regression: $\hat\theta'_{\mathcal N}$ is the part
  of $\hat\theta_{\mathcal N}$ that $\hat\theta_{\mathcal S}$ cannot predict.
- **Hard lower bound.** $\operatorname{Cov}_{\min}(\hat\theta'_{\mathcal N})=\mathcal I_{\mathcal N\mathcal N}^{-1}$ is the precision $\theta_{\mathcal N}$ would have if every other parameter
  were known. No re-labelling of $\theta_{\mathcal N}$ can do better.

*References:* Jeffreys (1961) defines orthogonal parameters; Huzurbazar (1950) studies when they exist;
Cox & Reid (1987) give the construction, which is always achievable locally. Shen, Li & Tong (2025)
extend it to vector interest parameters. The delta method and partial regression are standard.

### Step 4: choose a representative among reparameterisations with the same gradient
Many functions $g$ share the gradient $\mathbf C^\star$, and therefore the same local covariance. They are the same
statistical model (same likelihood, same fitted trajectories) with differently labelled parameters, and
they differ only beyond first order.

**Example.** $g=\theta_{\mathcal N}+\mathbf C^\star\theta_{\mathcal S}+\tfrac12(\theta_{\mathcal S}-\hat\theta_{\mathcal S})^\top\mathbf K(\theta_{\mathcal S}-\hat\theta_{\mathcal S})$ has the same gradient for every matrix $\mathbf K$,
but it gives a different reparameterised ODE and a different likelihood geometry away from $\hat\theta$.

**A natural representative for rate-scale models.** Many kinetic, growth and pharmacokinetic models
have the form

$$
f(x,t;\theta)=k\,\varphi(x,t;\theta_{\mathcal S}),\qquad \theta_{\mathcal N}=k>0\ \text{a rate scale}.
$$

Express the scale at a **reference state** $(x_r,t_r)$, including any covariates such as temperature:

$$
k'=k\,\varphi(x_r,t_r;\theta_{\mathcal S}),\qquad
\dot x=k'\,\frac{\varphi(x,t;\theta_{\mathcal S})}{\varphi(x_r,t_r;\theta_{\mathcal S})} .
$$

For scalar $\varphi$, $k'$ is the rate at the reference state. In log coordinates its gradient is

$$
d\ln k'=d\ln k+\sum_j c_j(x_r,t_r)\,d\ln\theta_j,\qquad c_j(x_r,t_r)=\frac{\partial\ln\varphi(x_r,t_r;\theta_{\mathcal S})}{\partial\ln\theta_j}.
$$

The sensitivities transform exactly by the chain rule, $\mathbf S'_j=\mathbf S_j-c_j\,\mathbf S_k$ (log coordinates). Re-centring is
the same as subtracting a multiple of the rate column.

**Constraint: the representative may not reach every component of $\mathbf C^\star$.** $\varphi$ depends only on the
parameters that enter the vector field. Parameters that enter only the initial condition or the
observation map $h$ (in SB, $L_0$ and $C_0$) have $c_j=0$ in this family, whatever the reference. Let $\mathcal R\subseteq\mathcal S$ be
the parameters whose coefficients the family can set. The best member of the family solves the
problem of Step 3 (v) with $c_j=0$ imposed for $j\notin\mathcal R$. Repeating the completion of the square over $\mathcal R$
only gives

$$
\mathbf c^\star_{\mathcal R}=-\boldsymbol\Sigma_{\mathcal R\mathcal R}^{-1}\boldsymbol\Sigma_{\mathcal R\mathcal N},\qquad
\operatorname{Var}_{\min,\mathcal R}=\Sigma_{\mathcal N\mathcal N}-\boldsymbol\Sigma_{\mathcal N\mathcal R}\boldsymbol\Sigma_{\mathcal R\mathcal R}^{-1}\boldsymbol\Sigma_{\mathcal R\mathcal N}\ \ \ge\ \mathcal I_{\mathcal N\mathcal N}^{-1}.
$$

So $k'$ is uncorrelated with the parameters in $\mathcal R$ and has the smallest variance the family allows. It
generally remains correlated with those outside $\mathcal R$. Under this constraint, information-orthogonality
and zero cross-covariance no longer coincide:

- **(a) information-orthogonal on $\mathcal R$:** $\mathbf c_{(a)}=\mathcal I_{\mathcal N\mathcal N}^{-1}\mathcal I_{\mathcal N\mathcal R}$ (the old columns, ignoring the coupling through the
  parameters outside $\mathcal R$);
- **(b) zero cross-covariance with $\mathcal R$:** $\mathbf c^\star_{\mathcal R}$ above. It is criterion (a) applied to the *efficient*
  information, with the parameters outside $\mathcal R$ profiled out:
$$
\mathcal I^{\text{eff}}=\mathcal I_{[\mathcal N\mathcal R][\mathcal N\mathcal R]}-\mathcal I_{[\mathcal N\mathcal R],\bar{\mathcal R}}\,\mathcal I_{\bar{\mathcal R}\bar{\mathcal R}}^{-1}\,\mathcal I_{\bar{\mathcal R},[\mathcal N\mathcal R]},\qquad \bar{\mathcal R}=\mathcal S\setminus\mathcal R .
$$

**Log-linear class.** If $\ln\varphi=\sum_{j\in\mathcal R}\theta_j\,z_j(x,t)$, with known covariates $z_j$ (Arrhenius: $z=-1/RT$;
power laws: $z=\ln x$; SB: $z=\ln\alpha,\ln(1-\alpha)$), then $c_j=\theta_j\,z_j^{\text{ref}}$, and the reparameterisation is
Box's centring $z_j\to z_j-z_j^{\text{ref}}$ (Box 1960; Schwaab & Pinto 2007, 2008). With one reference value per
covariate, any $\mathbf c_{\mathcal R}$ of the right signs is reachable. With a single reference *state* shared by all covariates,
only a curve of gradients is reachable; this is the "one versus two references" issue of §5.
"Linear" here is a property of the **vector field at a fixed state**. The solution $x(t;\theta)$, and hence the model
output, stays nonlinear in every coordinate system.

**Why this representative is natural.**

- It keeps the functional form of $f$, up to a normalising constant.
- The new parameter has a physical meaning: the rate at a reference state.
- For the log-linear class, the map is affine in $(\ln k,\theta_{\mathcal R})$, the coordinates in which $\ln\varphi$ is linear at
  fixed state, so the sensitivity relation $\mathbf S'_j=\mathbf S_j-z_j^{\text{ref}}\,\mathbf S_{\ln k}$ has the same coefficients at every $\theta$.
  Bates–Watts curvature measures are invariant under affine reparameterisations. The reference-state
  form therefore has exactly the parameter-effects curvature of $(\ln k,\theta_{\mathcal S})$: it adds none and removes
  none. The linearity of $\ln\varphi$ does **not** imply that this curvature is small, because the output depends
  on $\theta$ through the ODE solution. It has to be measured (§11).

**Second-order criteria** for choosing among same-gradient reparameterisations in general:

- **Parameter-effects vs intrinsic curvature** (Bates & Watts 1980, 1981, 1988 §7). Writing $\theta=u(\phi)$ for the
  map back and $\eta(\theta)$ for the model output:
$$
\frac{\partial^2\eta}{\partial\phi\partial\phi^\top}=\mathbf H^\top\frac{\partial^2\eta}{\partial\theta\partial\theta^\top}\mathbf H+\sum_k\frac{\partial\eta}{\partial\theta_k}\frac{\partial^2\theta_k}{\partial\phi\partial\phi^\top},\qquad \mathbf H=\frac{\partial\theta}{\partial\phi}.
$$
  The second term lies in the tangent plane, so the second derivatives of $u$ (free once $\mathbf H$ is fixed)
  change only the **parameter-effects** curvature: banana-shaped contours, Box's "curved ridge",
  Gauss–Newton overshoot, poor Wald intervals. **Intrinsic** curvature is a property of the model and the
  design and cannot be removed. Criterion: the smallest RMS parameter-effects curvature
  (R: `MASS::rms.curv`). Bates & Watts (1981) show how to choose a reparameterisation with zero local
  parameter-effects curvature.
- **Bias and skewness of each estimate:** M.J. Box (1971), Hougaard (1982). These are turned into
  "close-to-linear" guidelines, including expected-value parameterisations, by Ratkowsky (1983, 1990).
- **Stable parameters** (Ross 1970, 1990): parameterisations under which estimates are nearly
  uncorrelated and stable, chosen for convergence and reliable dispersion matrices.
- **Global orthogonality** (Cox & Reid 1987): require orthogonality over a neighbourhood, not just at the
  estimate. The solution of their differential equation singles out a form. Existence is guaranteed
  only for a scalar interest parameter.

Caveats:

- Bates–Watts curvature is defined for NLS, i.e. the geometry of the expectation surface. For other
  M-estimators (e.g. the tracking estimators) the analogue involves third derivatives of the objective.
- Second-order criteria concern finite-sample and global behaviour; they do not change the local
  covariance fixed in Step 3.

---

## 4. Application to the Šesták–Berggren model

**In the notation of §3:** state $x=\alpha$ (scalar); redefined $\theta_{\mathcal N}=A$; kept $\theta_{\mathcal S}=(E,m,n,L_0,C_0)$; log coordinates;
rate-scale form $f=A\,\varphi$ with $\varphi=e^{-E/RT}\alpha^m(1-\alpha)^n$. The reference-state family can reach $\mathcal R=\{E,m,n\}$ but
not $L_0,C_0$, which enter only the observation map. The optimal member of the family is therefore
$\mathbf c^\star_{\mathcal R}=-\boldsymbol\Sigma_{\mathcal R\mathcal R}^{-1}\boldsymbol\Sigma_{\mathcal R A}$. The new rate parameter is called $r$ ($=k'$).

At fixed $(\alpha,T)$ the SB log-rate is linear in $(\ln A;E,m,n)$ (the solution $\alpha_T(t;\theta)$ is not), with covariates $1,\,-1/RT,\,\ln\alpha,\,\ln(1-\alpha)$:

$$
A\,e^{-E/RT}\alpha^m(1-\alpha)^n=A\exp\!\big(E\,x_1+m\,x_2+n\,x_3\big),\qquad x_1=-\tfrac1{RT},\ x_2=\ln\alpha,\ x_3=\ln(1-\alpha).
$$

Box (1960, §6) gives the representative for a scale factor multiplying $e^{\theta x}$: re-express the scale at the
mean of the covariate, $\phi_0=\theta_0e^{\theta_1\bar x}$, so that $\theta_0e^{\theta_1x}=\phi_0e^{\phi_1(x-\bar x)}$. He applies it to Arrhenius
with $x=1/T$ in §7. Applying it to all three covariates gives the **rate at a reference point**:

$$
\boxed{\ \frac{d\alpha}{dt}=r\,\exp\!\Big[-\frac ER\Big(\frac1T-\frac1{T_r}\Big)\Big]\Big(\frac{\alpha}{\alpha_r}\Big)^m\Big(\frac{1-\alpha}{1-\alpha_s}\Big)^n,
\qquad r=A\,e^{-E/RT_r}\alpha_r^{\,m}(1-\alpha_s)^n\ }
$$

- **Interpretation:** with $\alpha_s=\alpha_r$, $r$ is the rate at $(T_r,\alpha_r)$. With temperature only, $r=k(T_r)$, which is
  the classic reference-temperature Arrhenius form (Box 1960; Himmelblau 1970; Pritchard & Bacon 1978;
  Watts 1994; Schwaab & Pinto 2007, 2008). Schwaab & Pinto (2008, power-function models) apply the same
  optimal-reference idea to power-law terms $x^n$, the closest precedent for $\alpha_r$.
- **Mapping to Step 3:**
$$
c_E=-\frac{E}{RT_r},\qquad c_m=m\ln\alpha_r,\qquad c_n=n\ln(1-\alpha_s)
\quad\Longleftrightarrow\quad
T_r=-\frac{E}{R\,c_E},\ \ \alpha_r=e^{c_m/m},\ \ 1-\alpha_s=e^{c_n/n}.
$$
  The reference-point family is exactly the family of gradients over $\mathcal R=\{E,m,n\}$, so choosing Box's
  form loses nothing locally. It is a physical reference only if every $c_j<0$.
- **Why Box's form is the natural representative:** at fixed $(\alpha,T)$, $\ln f$ is affine in $(\ln A,E,m,n)$, and
  re-centring keeps it affine. The ODE therefore stays in the SB family, and $r$ has a physical meaning. The
  map $(\ln A,E,m,n)\mapsto(\ln r,E,m,n)$ is affine, so the parameter-effects curvature equals that of $(\ln A,E,m,n)$:
  none is added or removed. Since $\alpha_T(t;\theta)$ is nonlinear in the parameters, whether that curvature is
  small is a separate question (not yet measured: §11).
- **Effect on the sensitivities** (exact, because $\mathcal K$ is linear):
$$
S'_r=S_A,\qquad S'_j=S_j-c_jS_A=\mathcal K[\psi_j-c_j],\qquad
\psi_m-c_m=m\ln\tfrac{\alpha}{\alpha_r},\ \ \psi_n-c_n=n\ln\tfrac{1-\alpha}{1-\alpha_s},\ \ \psi_E-c_E=-\tfrac ER\big(\tfrac1T-\tfrac1{T_r}\big).
$$
  Centring the covariate is exactly subtracting a multiple of the rate column.
- **What does not change:** $\operatorname{Var}\hat m$, $\operatorname{Var}\hat n$, $\operatorname{Var}\hat E$, $\rho(m,n)$, every prediction, and the fit.

---

## 5. Selecting the reference points

### 5.1 Information-orthogonal references: trajectory-weighted means
Insert $S_j=\mathcal K[\psi_j]$ into $c_j=\langle S_j,S_A\rangle/\langle S_A,S_A\rangle$ and swap the sum over samples with the
integral over time:

$$
\langle S_j,S_A\rangle=\sum_T\int_0^{t_h}\psi_j(\alpha_T(s))\,w_T(s)\,ds,\qquad
w_T(s)=f_T(s)\sum_{i:\,t_i\ge s}K_T(t_i,s)\,S_A^T(t_i)\ \ge0 .
$$

$$
\frac1{T_r}=\frac{\sum_TW_T/T}{\sum_TW_T}\ (W_T=\textstyle\int w_T),\qquad
\ln\alpha_r=\frac{\sum_T\int w_T\ln\alpha_T}{\sum_T\int w_T},\qquad
\ln(1-\alpha_s)=\frac{\sum_T\int w_T\ln(1-\alpha_T)}{\sum_T\int w_T}.
$$

- **What they are:** a weighted harmonic-type mean of temperature, and weighted geometric means of
  $\alpha$ and $1-\alpha$, **along the trajectory**. An instant $s$ collects weight from every later sample.
- **Size of the effect:** on the 17.8 °C curve, the trajectory-weighted geometric mean of $\alpha$ is 0.11,
  against 0.76 averaged over that curve's own samples.
- **Box versus here:** Box (1960) uses the plain mean of $1/T$ over runs, one $T$ per run. AccelStab's
  `reparameterisation = TRUE` uses `Kref <- mean(dat$K)`, the mean of the Kelvin temperatures, for
  temperature only.
- **Why one conversion cannot serve both terms.** By the weighted inequality between geometric and
  arithmetic means:
$$
\alpha_r+(1-\alpha_s)=\mathrm{GM}_w(\alpha)+\mathrm{GM}_w(1-\alpha)\le\mathrm{AM}_w(\alpha)+\mathrm{AM}_w(1-\alpha)=1,
$$
  with equality only for constant $\alpha$. Hence $\alpha_s>\alpha_r$.

### 5.2 Zero marginal correlation (app: "two references")
$\mathbf c^\star_{\mathcal R}=-\boldsymbol\Sigma_{\mathcal R\mathcal R}^{-1}\boldsymbol\Sigma_{\mathcal R A}$ over $\mathcal R=\{E,m,n\}$ (criterion (b) of §3, Step 4), then the mapping of §4. It
differs from §5.1 (criterion (a)) because the $C_0$ and $L_0$ columns cannot be centred.

### 5.3 Single reference (app: "r(α_r)")
Impose $\alpha_s=\alpha_r$, so that $r$ is the rate at one conversion. For each $\alpha_r$, $c_E$ is solved in closed form from
$\operatorname{Cov}(\ln\hat r,\ln\hat E)=0$, which gives $T_r$. A one-dimensional search on a logit grid then picks the $\alpha_r$
minimising $\rho(r,m)^2+\rho(r,n)^2$. Alternatively $\alpha_r$ can be set by hand, with $T_r$ still solved.

**Why $T_r$ must be chosen together with $\alpha_r$.** Re-expressing the rate at $\alpha_r$ while keeping the
design-mean temperature $\bar T$ raised $\rho(r,E)$ from 0.07 to 0.53. $\bar T$ decouples $k$ from $E$, but it is not
the right centre for a rate measured at onset conversion.

### 5.4 Which covariance chooses the references
The app chooses one reference on the NLS covariance (the Cramér–Rao bound) and applies it to all three
estimators, so that the panels compare the same parameter. Each estimator's own best $\alpha_r$ is reported
in a caption; see §8 for why they differ at finite $\lambda$.

---

## 6. Results at the default operating point

**Operating point.** α-space, $\alpha(0)=\varepsilon=10^{-3}$, $m=0.7$, $n=1.3$, $L_0=0.2$, $C_0=1$, $E=50$ kJ/mol,
$k_\text{ref}=2.5$ at $T^*=21$ °C. Six temperatures from 5 to 37 °C, 10 uniform samples each on a 40-node grid,
$t_h=8$. All of $(k,E,m,n,L_0,C_0)$ estimated. NLS unless stated otherwise.

| rate parameter | $\alpha_r$ | $\alpha_s$ | $T_r$ | $\rho(\cdot,m)$ | $\rho(\cdot,n)$ | $\rho(\cdot,E)$ | $\rho(\cdot,L_0)$ | $\rho(\cdot,C_0)$ |
|---|---|---|---|---|---|---|---|---|
| $k_\text{ref}$ at $\bar T=21$ °C | – | – | – | +0.98 | +0.93 | +0.07 | −0.43 | −0.31 |
| single reference (auto) | 0.053 | = $\alpha_r$ | 11.5 °C | −0.14 | +0.19 | 0.00 | −0.10 | +0.52 |
| (a) information-orthogonal | 0.100 | 0.310 | 12.8 °C | −0.38 | −0.43 | 0.00 | +0.56 | +0.49 |
| (b) two references, zero marginal $\rho$ | 0.100 | 0.267 | 12.6 °C | 0.00 | 0.00 | 0.00 | +0.33 | +0.43 |

| | SD of the log rate parameter |
|---|---|
| $\ln k_\text{ref}$ | 6.71 |
| optimal over $\{E,m,n\}$ | 0.70 |
| optimal over all five other parameters ($=1/\sqrt{\mathcal I_{AA}}$) | 0.54 |

- **$\rho(m,n)=0.88$ in every parameterisation.** What the curve pins down is the location of the
  maximum rate, $p=m/(m+n)$ (SD $\ln p\approx1.3$), not the overall order $m+n$ (SD $\approx3.1$).
- **$\rho(r,C_0)$ rises to about 0.4–0.5.** The onset rate trades off against $C_0$, because the onset is
  where $y$ starts to drop away from $C_0$. This is a real confounding, not a parameterisation artefact.

---

## 7. What reparameterisation does not do

It changes only the meaning and precision of the rate parameter. The information about $E$, $m$ and $n$
is the same in every parameterisation of the rate.

- **To pin the shape down**, the data have to carry more information: better relative precision at
  low and high conversion (the constant-$\sigma$ noise model gives the onset and the tail little signal),
  direct rate measurements (e.g. calorimetry), fixing $m$ or $n$ from mechanism, or a prior.
- **If the goal is a prediction** (e.g. shelf life), the right criterion is the delta-method variance of
  that quantity. It does not depend on the parameterisation at all.

---

## 8. Tracking estimators, NLS and gradient matching

The state $\mathbf x$ is a free unknown:

$$
\hat{\mathbf x}(\theta)=\arg\min_{\mathbf x}\tfrac12\|\mathbf O(a+c\,\mathbf x)-\mathbf Y\|^2+\tfrac\lambda2\|\mathbf r(\mathbf x,\theta)\|^2,
\qquad r_i=x_i-\Phi(x_{i-1};\theta).
$$

- **$\lambda\to\infty$:** $\mathbf r=0$ is forced, so $\hat{\mathbf x}$ is the ODE solution and the outer objective is the
  SSE of the exact solution. That is **NLS**, for both tracking estimators.
- **$\lambda\to0$:** $\hat{\mathbf x}$ is pinned to the data. The penalized outer objective
  $\tilde H\approx\lambda\|\mathbf r(\hat{\mathbf x}_\text{data},\theta)\|^2$ is **gradient matching** (GM: Varah 1982; Poyton et al.
  2006; Brunel 2008). Generalized profiling instead loses identification, because $\mathrm{SSE}(\hat{\mathbf x}_\theta)\to0$
  for every $\theta$ (Ramsay et al. 2007).
- **GM uses the same covariates, locally.** In GM, $\partial r_i/\partial\ln\theta_j\approx-\Delta t\,f\,\psi_j$ at each node, with no filter
  $\mathcal K$ and weights $\propto f^2$. Only if the residual were written on $\ln(d\alpha/dt)$ would GM be an exact linear
  regression in $(\ln A,E,m,n)$. That is the *only* setting where the "centre the covariates of a linear
  regression" picture holds literally. Isoconversional SB fits that regress Friedman intercepts on $\ln\alpha$
  and $\ln(1-\alpha)$ are of this type (Friedman 1964; Vyazovkin et al. 2011).
- **NLS uses the same covariates, propagated** through $\mathcal K$, with the weights $w(s)$ of §5.1.

Largest difference in any correlation, penalized estimator ("pen") vs explicit GM and NLS:

| | dense data: $\lvert\rho_\text{pen}-\rho_\text{GM}\rvert$ | dense data: $\lvert\rho_\text{pen}-\rho_\text{NLS}\rvert$ | 10/40 nodes observed: $\lvert\rho_\text{pen}-\rho_\text{GM}\rvert$ | 10/40 nodes observed: $\lvert\rho_\text{pen}-\rho_\text{NLS}\rvert$ |
|---|---|---|---|---|
| $\lambda=10^{-6}$ | 0.0002 | 0.93 | 0.0000 | 0.66 |
| $\lambda=1$ | 0.99 | 1.14 | 0.42 | 0.64 |
| $\lambda=10^{6}$ | 0.93 | 0.0000 | 0.66 | 0.0000 |

**Consequence for the reference conversion.** Each estimator's own best single $\alpha_r$ moves with $\lambda$:

- penalized: 0.057, the NLS value, for $\lambda\ge10^4$; about 0.69 for $\lambda\le10^{-2}$;
- generalized profiling at $\lambda=1$: about 0.3.

Local weighting centres the rate on the fast part of the reaction; forward propagation shifts the
centre to early, low-conversion times. The automatic single-$\alpha_r$ search is not monotone in $\lambda$,
which suggests several local minima. So at the app default $\lambda=1$, the NLS-chosen reference leaves
$\rho(r,m)$ around −0.9 for the tracking estimators.

---

## 9. Implementation in `sb_correlation.py`

| piece | where |
|---|---|
| sidebar control "Rate parameter": `k_ref` / single reference (auto or manual $\alpha_r$) / two references | `_main`, `RATE_MODES`, key `rate_mode` |
| estimator bread and meat $(B,M)$ over all estimable parameters | `_fisher_bm`, `_profiling_bm`, `_sandwich_bm` |
| parameter map $\mathbf A=\partial\ln\theta/\partial\ln\theta'$ (rate row: $-m\ln\alpha_r$, $-n\ln(1-\alpha_s)$, Arrhenius term to $T_r$) | `rate_jacobian`, `_ea_coef` |
| transform $(B,M)\to(\mathbf A^\top B\mathbf A,\mathbf A^\top M\mathbf A)$, *then* drop fixed parameters (so "fix the rate" means fixing $r$) | `_restricted_cov` |
| reference selection (§5.2, §5.3; $T_r$ always zeroes $\rho(r,E)$) | `choose_reference` |
| correlations, $\operatorname{tr}\boldsymbol\Sigma/\operatorname{tr}\boldsymbol\Sigma_0$, reference used, each estimator's own choice | `compute(..., rate_mode, alpha_r)` |
| optimal-design criteria in the same parameterisation ($k^*$ at $T^*$ → $r$ at $T_r$) | `_estimation_info(..., ref, mn)` |
| physics vs estimation: the slider sets $k$ at $T^*$; estimation re-centres at $\bar T$ (temperatures with data) | `recentre_kref` |

**Checks performed:**

- the `k_ref` mode reproduces the earlier results to $5\times10^{-15}$;
- the two-reference mode gives NLS $\rho(r,m)=\rho(r,n)=\rho(r,E)=0$ exactly;
- a brute-force minimisation of $\operatorname{Var}(\ln\hat r)$ over $\mathbf c$ returns $\mathbf c^\star$ to 4 decimals, and the reparameterisation leaves
  $\det\boldsymbol\Sigma$ unchanged ($\det(\mathbf P\boldsymbol\Sigma\mathbf P^\top)/\det\boldsymbol\Sigma=1.000000$);
- manual $\alpha_r$ matches $\mathbf P\boldsymbol\Sigma\mathbf P^\top$ to $10^{-14}$;
- all three estimators coincide as $\lambda\to\infty$ (to about $10^{-6}$);
- the optimal-design information matches the heatmaps to $10^{-9}$, also with $T^*\ne\bar T$;
- the fixed-parameter edge cases fall back correctly.

---

## 10. Literature status

**Established, with references:**

- local nuisance-parameter orthogonalisation (Jeffreys; Huzurbazar; Cox & Reid);
- the delta method and partial-regression form of $\mathbf c^\star$;
- reference-temperature Arrhenius reparameterisation (Box; Himmelblau; Pritchard & Bacon; Watts;
  Schwaab & Pinto);
- optimal references for power-law terms (Schwaab & Pinto 2008);
- second-order criteria for choosing parameterisations (Bates & Watts; M.J. Box; Hougaard; Ratkowsky; Ross);
- sensitivity equations (Bard);
- gradient matching and generalized profiling (Varah; Poyton et al.; Brunel; Ramsay et al.).

**SB-specific prior work found:**

- AccelStab's `reparameterisation = TRUE` centres only the Arrhenius term, at `mean(dat$K)`; the order
  exponent `k3` is untouched;
- arXiv 1510.02250 notes the compensation between $m$, $p$ and $A$ but fixes $n=1$ instead;
- isoconversional SB fits (*Thermochim. Acta* 2024; arXiv 2112.05339) regress on $\ln\alpha$ and $\ln(1-\alpha)$
  without centring;
- Clénet (2018) does not treat parameter correlation.

**Not found in the literature (to my knowledge):**

- reference conversions $\alpha_r,\alpha_s$ for the SB model;
- the joint choice of $(T_r,\alpha_r,\alpha_s)$ by zero marginal correlation;
- the trajectory weights $w(s)\ge0$ for NLS;
- the weighted AM–GM argument for $\alpha_s>\alpha_r$;
- the mean/fluctuation ($\kappa$) analysis;
- the $\lambda\to0$ (GM) versus $\lambda\to\infty$ (NLS) comparison for these correlations.

The full pipeline (keep → general reparameterisation → local gradient → representative) is a synthesis
of established pieces, not a single published method.

**Read before claiming novelty:** Militký & Šesták (1992), whose full text was not checked.

**Suggested wording for a write-up:**

> We decorrelate the rate parameter by local nuisance-parameter orthogonalisation (Jeffreys 1961;
> Huzurbazar 1950; Cox & Reid 1987). All other parameters are kept, and the rate is redefined through a
> general smooth reparameterisation. The local covariance fixes only its gradient; the optimal gradient
> simultaneously zeroes the correlations and minimises the variance of the rate parameter. Within the
> reference-point family, which can absorb only the parameters of the rate law $(E,m,n)$, the optimum is
> $\mathbf c^\star_{\mathcal R}=-\boldsymbol\Sigma_{\mathcal R\mathcal R}^{-1}\boldsymbol\Sigma_{\mathcal R A}$. Among the parameterisations with this gradient, we use the reference-point form of
> Box (1960) and Schwaab & Pinto (2007, 2008), extended from temperature to the conversion terms. It
> keeps the Šesták–Berggren structure and gives the rate a physical meaning. Being affine in
> $(\ln A,E,m,n)$, it leaves the parameter-effects curvature of that parameterisation unchanged
> (Bates & Watts 1988).

---

## 11. Open items

- **Curvature not yet measured.** Compute the RMS parameter-effects and intrinsic curvature
  (Bates & Watts) for the $k_\text{ref}$ and $r(\alpha_r,T_r)$ parameterisations, to check that Box's form
  actually lowers the parameter-effects curvature.
- **Per-estimator references for the tracking estimators,** and second-order measures of their
  objectives (Bates–Watts curvature is defined for NLS only).
- **Read Militký & Šesták (1992)** and Ross (1990) in full before claiming novelty.

---

## References

- AccelStab R package, `step1_down` (CRAN; source on rdrr.io).
- Bard, Y. (1974). *Nonlinear Parameter Estimation.* Academic Press.
- Bates, D.M. & Watts, D.G. (1980). Relative curvature measures of nonlinearity. *J. R. Stat. Soc. B.*
- Bates, D.M. & Watts, D.G. (1981). Parameter transformations for improved approximate confidence regions in nonlinear least squares. *Ann. Statist.* 9(6).
- Bates, D.M. & Watts, D.G. (1988). *Nonlinear Regression Analysis and Its Applications.* Wiley. doi:10.1002/9780470316757
- Box, G.E.P. (1960). Fitting empirical data. *Ann. N.Y. Acad. Sci.* 86(3), 792–816. doi:10.1111/j.1749-6632.1960.tb42843.x
- Box, M.J. (1971). Bias in nonlinear estimation (with discussion). *J. R. Stat. Soc. B* 33(2), 171–201. doi:10.1111/j.2517-6161.1971.tb00871.x
- Brun, R., Reichert, P. & Künsch, H.R. (2001). Practical identifiability analysis of large environmental simulation models. *Water Resour. Res.* 37(4), 1015–1030. doi:10.1029/2000WR900350
- Brunel, N.J-B. (2008). Parameter estimation of ODE's via nonparametric estimators. *Electron. J. Stat.* 2, 1242–1267. doi:10.1214/07-EJS132
- Clénet, D. (2018). Accurate prediction of vaccine stability under real storage conditions and during temperature excursions. *Eur. J. Pharm. Biopharm.* 125, 76–84. doi:10.1016/j.ejpb.2018.01.005
- Cox, D.R. & Reid, N. (1987). Parameter orthogonality and approximate conditional inference. *J. R. Stat. Soc. B* 49(1), 1–39.
- Friedman, H.L. (1964). Kinetics of thermal degradation of char-forming plastics from thermogravimetry. *J. Polym. Sci. C* 6(1), 183–195.
- Himmelblau, D.M. (1970). *Process Analysis by Statistical Methods.* Wiley.
- Hougaard, P. (1982). Parametrizations of non-linear models. *J. R. Stat. Soc. B* 44, 244–252.
- Huzurbazar, V.S. (1950). Probability distributions and orthogonal parameters. *Proc. Camb. Phil. Soc.* 46, 281–284. doi:10.1017/S0305004100025743
- Jeffreys, H. (1961). *Theory of Probability*, 3rd ed. Oxford University Press.
- Málek, J. (1992). The kinetic analysis of non-isothermal data. *Thermochim. Acta* 200, 257–269. doi:10.1016/0040-6031(92)85118-F
- Militký, J. & Šesták, J. (1992). Building and statistical interpretation of non-isothermal kinetic models. *Thermochim. Acta.* doi:10.1016/0040-6031(92)85183-V
- Poyton, A.A., Varziri, M.S., McAuley, K.B., McLellan, P.J. & Ramsay, J.O. (2006). Parameter estimation in continuous-time dynamic models using principal differential analysis. *Comput. Chem. Eng.* 30, 698–708.
- Pritchard, D.J. & Bacon, D.W. (1978). Prospects for reducing correlations among parameter estimates in kinetic models. *Chem. Eng. Sci.* 33(11), 1539–1543. doi:10.1016/0009-2509(78)85205-1
- Ramsay, J.O., Hooker, G., Campbell, D. & Cao, J. (2007). Parameter estimation for differential equations: a generalized smoothing approach. *J. R. Stat. Soc. B* 69(5), 741–796. doi:10.1111/j.1467-9868.2007.00610.x
- Ratkowsky, D.A. (1983). *Nonlinear Regression Modeling: A Unified Practical Approach.* Marcel Dekker.
- Ratkowsky, D.A. (1990). *Handbook of Nonlinear Regression Models.* Marcel Dekker.
- Ross, G.J.S. (1970). The efficient use of function minimization in non-linear maximum-likelihood estimation. *Applied Statistics* 19(3), 205–221. doi:10.2307/2346325
- Ross, G.J.S. (1990). *Nonlinear Estimation.* Springer.
- Schwaab, M. & Pinto, J.C. (2007). Optimum reference temperature for reparameterization of the Arrhenius equation. Part 1. *Chem. Eng. Sci.* 62, 2750–2764.
- Schwaab, M., Lemos, L.P. & Pinto, J.C. (2008). Optimum reference temperature for reparameterization of the Arrhenius equation. Part 2. *Chem. Eng. Sci.* 63, 2895–2906.
- Schwaab, M. & Pinto, J.C. (2008). Optimum reparameterization of power function models. *Chem. Eng. Sci.* doi:10.1016/j.ces.2008.07.005
- Šesták, J. & Berggren, G. (1971). Study of the kinetics of the mechanism of solid-state reactions at increasing temperatures. *Thermochim. Acta* 3(1), 1–12. doi:10.1016/0040-6031(71)85051-7
- Shen, Li & Tong (2025). A note on parameter orthogonality for multi-parameter distributions. arXiv:2501.08093.
- Šimon, P. (2011). Forty years of the Šesták–Berggren equation. *Thermochim. Acta* 520, 156–157. doi:10.1016/j.tca.2011.03.030
- Varah, J.M. (1982). A spline least squares method for numerical parameter estimation in differential equations. *SIAM J. Sci. Stat. Comput.* 3(1), 28–46. doi:10.1137/0903003
- Vyazovkin, S., Burnham, A.K., Criado, J.M., Pérez-Maqueda, L.A., Popescu, C. & Sbirrazzuoli, N. (2011). ICTAC Kinetics Committee recommendations for performing kinetic computations on thermal analysis data. *Thermochim. Acta* 520, 1–19. doi:10.1016/j.tca.2011.03.034
- Waterman, K.C. et al. (2007). Improved protocol and data analysis for accelerated shelf-life estimation of solid dosage forms. *Pharm. Res.* 24(4), 780–790. doi:10.1007/s11095-006-9201-4
- Watts, D.G. (1994). Estimating parameters in nonlinear rate equations. *Can. J. Chem. Eng.* 72(4), 701–710. doi:10.1002/cjce.5450720420
