# Bayesian PPL, Dynamic Multinomial NUTS, ADVI/Pathfinder, SMC & PSIS-LOO

> **Crate:** `so-bayes` (built on `so-core`, `so-special`, `so-linalg`, `so-autodiff`, `so-optim`, `so-dist`)
> **Specification:** [so-bayes.md](../../specifications/domain/so-bayes.md)
> **Status:** Implemented (Wave 5B)

---

## 1. Problem Statement & Architecture

Modern Bayesian inference couples three mathematically distinct layers: (i) an unconstrained diffeomorphic change-of-variables compilation of constrained probabilistic models into static reverse-mode autodiff tapes, (ii) geometry-aware posterior exploration and approximation engines (dynamic multinomial NUTS, static HMC, slice/adaptive-MH, ADVI, Pathfinder, Laplace, and adaptive-tempering SMC), and (iii) convergence and predictive evaluation diagnostics (rank-normalized $\hat{R}$, FFT-accelerated ESS, PSIS-LOO, WAIC, Bayesian Stacking, and Bayes factors).

`so-bayes` composes every numerical primitive from StatOxide's `kernel` tier without duplicating math or introducing C/C++ FFI: `so-autodiff` compiles zero-allocation static tapes with fused likelihood nodes and exact Forward-over-Reverse Hessians; `so-dist` provides exact symbolic bijectors and normalized log-densities; `so-linalg` provides SPD Cholesky and spectral nearest-PSD factorizations; `so-special` provides FFT autocovariance, `norm_ppf`, `logsumexp`, and `softplus`; and `so-optim` supplies `L-BFGS` and simplex-projected `FISTA`.

---

## 2. Mathematical Derivations & Numerical Stability

### 2.1 Unconstrained Bijector Compilation & Tempered Graph Decomposition (`model.rs`)

Given constrained latent parameters $\theta = T(z)$ mapped smoothly from unconstrained Euclidean coordinates $z \in \mathbb{R}^d$ via block-diagonal bijectors $T = (T_1, \dots, T_B)$ (`Identity`, `Exp`, `Interval`, `Ordered`, `Simplex`, `CholeskyCorr`), the exact change-of-variables log-posterior is:
$$\ln p(z \mid y) = \underbrace{\ln p_\Theta(T(z)) + \sum_{b=1}^B \ln \left|\det J_{T_b}(z_b)\right|}_{\ln p_{\text{prior}}(z)} + \underbrace{\ln p(y \mid T(z)) + \sum_k \phi_k(T(z))}_{\ln p_{\text{lik}}(z)}.$$

Because `so_autodiff::GraphBuilder::compile(&self, root)` borrows immutably and preserves parameter indices across dead-code elimination, `ModelBuilder::compile()` emits three synchronized static tapes from one shared DAG:
1. `joint_graph`: $\ln p(z \mid y)$ for NUTS, HMC, ADVI, Pathfinder, and Laplace.
2. `prior_graph`: $\ln p_{\text{prior}}(z)$ including all exact log-determinant Jacobians.
3. `lik_graph`: $\ln p_{\text{lik}}(z)$ for exact SMC tempering $\ln p_\beta(z) = \ln p_{\text{prior}}(z) + \beta \ln p_{\text{lik}}(z)$ and exact tempered gradients $\nabla_z \ln p_\beta(z) = \nabla_z \ln p_{\text{prior}}(z) + \beta \nabla_z \ln p_{\text{lik}}(z)$.

Fused likelihood nodes (`normal_logpdf_sum` via Welford sufficient statistics $(\bar{y}, S_{yy})$, `linear_normal_logpdf_sum`, and `linear_bernoulli_logit_logpmf_sum`) collapse $N$-observation likelihoods into single tape nodes during sampling, while structured `CompiledObsTerm` records evaluate exact pointwise $\ell_{s,i} = \ln p(y_i \mid z^{(s)})$ post-sampling for PSIS-LOO/WAIC and prior/posterior predictive simulation.

### 2.2 Iterative Dynamic Multinomial NUTS & Stan Windowed Metric Adaptation (`mcmc.rs`)

1. **Euclidean Hamiltonian Dynamics & Zero-Solve Dense Metric:** Augment $z = q \in \mathbb{R}^d$ with auxiliary momentum $p \sim \mathcal{N}(0, M)$ where the inverse mass matrix $\Sigma = M^{-1} \approx \operatorname{Cov}(z \mid y)$ is `Unit` ($I_d$), `Diagonal` ($\operatorname{diag}(v)$), or `Dense` ($\Sigma = L_\Sigma L_\Sigma^\top$). The Hamiltonian is:
   $$H(q, p) = -\ln p(q \mid y) + \frac{1}{2} p^\top \Sigma p.$$
   Drawing $\xi \sim \mathcal{N}(0, I_d)$ and solving the single upper-triangular system $L_\Sigma^\top p = \xi$ guarantees $\operatorname{Cov}(p) = L_\Sigma^{-\top} L_\Sigma^{-1} = \Sigma^{-1} = M$ and $K(p) = \frac{1}{2}\|\xi\|_2^2$. Every leapfrog step then computes velocity $v = \Sigma p$ with a plain matrix-vector product and zero linear solves or heap allocations.
2. **Non-Recursive Iterative Subtree Doubling & Stan 2.24 Generalized U-Turn Check:** Rather than recursive `build_tree`, each $2^d$-leaf subtree is traversed iteratively using a pre-allocated stack of depth `max_treedepth` storing only momentum summaries $(p_{\text{first}}, p_{\text{last}}, \rho = \sum p_s)$. Whenever binary carries complete a power-of-2 subtree merge of adjacent spans $(L, R)$, we enforce the time-reversible Stan 2.24 generalized U-turn criterion (Betancourt 2017):
   $$v(p_{L,\text{first}})^\top (\rho_L + \rho_R) \le 0 \;\;\lor\;\; v(p_{R,\text{last}})^\top (\rho_L + \rho_R) \le 0,$$
   plus the two time-reversal-symmetric cross-subtree checks on $(p_{L,\text{first}}, p_{R,\text{first}}, \rho_L + p_{R,\text{first}})$ and $(p_{L,\text{last}}, p_{R,\text{last}}, p_{L,\text{last}} + \rho_R)$.
   - Within each new subtree, online weighted reservoir sampling selects a leaf with exact multinomial probability $\propto \exp(H_0 - H_k)$.
   - Across outer doubling iterations, Betancourt's biased progressive transition accepts the new valid subtree proposal with probability $\min(1, \exp(\ln W_{\text{new}} - \ln W_{\text{old}}))$, preferring distant points while preserving exact detailed balance.
   - Any non-finite state or $\Delta H = H_k - H_0 > \Delta H_{\max}$ (default `1000.0`) aborts the subtree immediately without accepting it and flags `diverging = true`.
3. **Nesterov Dual Averaging & Stan 3-Stage Windowed Welford Shrinkage:** Step size $\epsilon$ is initialized by Hoffman–Gelman Algorithm 4 (`find_reasonable_epsilon`) and tuned during warmup via dual averaging ($\gamma = 0.05, t_0 = 10, \kappa = 0.75$) targeting $\delta = \text{target\_accept}$. Slow metric windows (`75` initial fast buffer, expanding slow windows `25 -> 50 -> 100 -> ...`, `50` terminal fast buffer) accumulate online Welford sample variances/covariances and apply Stan shrinkage:
   $$\widehat{\Sigma}_{\text{reg}} = \frac{n}{n + 5} \widehat{\Sigma}_{\text{sample}} + \frac{5}{n + 5} \cdot 10^{-3} I_d,$$
   with spectral `SymEigSolver::nearest_psd` fallback for dense Cholesky stability, resetting dual averaging at each window boundary and freezing $(\epsilon, M^{-1})$ before sampling.

### 2.3 Variational Inference, Multi-Path Pathfinder & Exact Laplace (`vi.rs`)

1. **Mean-Field & Full-Rank ADVI:** Parameterize $q_\phi(z) = \mathcal{N}(\mu, L L^\top)$ with positive diagonal $L_{ii} = e^{\omega_i}$ (diagonal for `MeanField`, packed lower triangle for `FullRank`). Under reparameterization $z(\epsilon) = \mu + L\epsilon$, $\epsilon \sim \mathcal{N}(0, I_d)$ with antithetic pairs $(\epsilon, -\epsilon)$:
   $$\mathcal{L}(\phi) = \mathbb{E}_\epsilon[\ln p(\mu + L\epsilon)] + \sum_{i=1}^d \omega_i + \frac{d}{2}(1 + \ln(2\pi)),$$
   $$\nabla_\mu \mathcal{L} = \mathbb{E}[g], \qquad \frac{\partial \mathcal{L}}{\partial L_{ij}} = \mathbb{E}[g_i \epsilon_j]\;(i > j), \qquad \frac{\partial \mathcal{L}}{\partial \omega_i} = \mathbb{E}[g_i \epsilon_i] e^{\omega_i} + 1,$$
   where $g = \nabla_z \ln p(z)$. Global $\ell_2$ gradient clipping prevents Adam divergence on steep tails.
2. **Multi-Path Pathfinder (Zhang et al. 2022):** Each parallel path runs L-BFGS on $f(z) = -\ln p(z)$ retaining the last $J$ curvature pairs $(s_j, y_j)$ ($s_j^\top y_j > 10^{-12}\|s_j\|\|y_j\|$) and reconstructs the exact SPD inverse-Hessian $\Sigma_l$ from scaled initial diagonal $\gamma I_d$ via sequential rank-2 BFGS updates. Each iterate yields quasi-Newton center $\mu_l = z_l - \Sigma_l g_l$ and Gaussian $q_l = \mathcal{N}(\mu_l, \Sigma_l)$ scored by common-random-number Monte Carlo ELBO. Winning Gaussians $\{q^{(p)}\}_{p=1}^P$ across paths are combined via exact mixture density $\ln q_{\text{mix}}(z) = \operatorname{logsumexp}_p \ln q^{(p)}(z) - \ln P$, smoothed with [`psis_smooth_log_weights`] (reporting Pareto $\hat{k}$), and resampled systematically.
3. **Laplace Approximation:** Finds unconstrained MAP $\hat{z}$ via `so_optim::minimize_lbfgs`, evaluates exact Hessian $H = \nabla^2 \ln p(\hat{z})$ via Forward-over-Reverse HVP (`CompiledGraph::eval_hessian`), forms SPD-stabilized precision $P = -H$, covariance $\Sigma = P^{-1}$, and exact Laplace log marginal likelihood:
   $$\ln \hat{Z}_{\text{Laplace}} = \ln p(\hat{z}) + \frac{d}{2}\ln(2\pi) - \frac{1}{2}\ln |P|.$$

### 2.4 Adaptive-Tempering Sequential Monte Carlo (`smc.rs`)

Initialized from exact ancestral prior draws $z_i^{(0)} \sim p_{\text{prior}}(z)$ at $\beta_0 = 0$, each stage $t$ chooses $\Delta\beta_t \in (0, 1 - \beta_{t-1}]$ by 60-step bisection so the log-space Effective Sample Size of incremental weights $w_i \propto \exp(\Delta\beta_t \ell_i)$ equals $\alpha_{\text{ESS}} N$:
$$\ln \tilde{w}_i = \Delta\beta_t \ell_i - \operatorname{logsumexp}_j(\Delta\beta_t \ell_j), \qquad \text{ESS}(\Delta\beta_t) = \exp\!\bigl(-\operatorname{logsumexp}_i(2 \ln \tilde{w}_i)\bigr).$$
Because $\frac{1}{N}\sum_{i=1}^N e^{\Delta\beta_t \ell_i}$ is an unbiased estimator of $Z_{\beta_t}/Z_{\beta_{t-1}}$ and $Z_0 = 1$, the telescoping log-sum accumulates an unbiased marginal-likelihood estimator:
$$\ln \hat{Z}_c = \sum_{t=1}^T \left[\operatorname{logsumexp}_i(\Delta\beta_t \ell_i) - \ln N\right], \qquad \ln \hat{Z} = \operatorname{logsumexp}_c(\ln \hat{Z}_c) - \ln C.$$
Pre-resampling weighted covariance $\hat{\Sigma}_w$ scales the systematic-resampled rejuvenation kernel (`RandomWalkMh` with $2.38/\sqrt{d}$ adaptive multiplier or tempered `Hmc` using $\nabla \ln p_0 + \beta \nabla \ln p_{\text{lik}}$).

### 2.5 `ArviZ`-Grade Diagnostics, Zhang–Stephens PSIS-LOO & Stacking (`diagnostics.rs`)

1. **Rank-Normalized Split-$\hat{R}$ & FFT Bulk/Tail ESS (Vehtari et al. 2021):** Split $M$ chains into $m = 2M$ half-chains of length $n = \lfloor N/2 \rfloor$ ($S = mn$). Map pooled average ranks $r_i \in [1, S]$ via Blom normal scores $z_i = \Phi^{-1}\bigl(\frac{r_i - 3/8}{S + 1/4}\bigr)$ using `so_special::norm_ppf`. Compute split-$\hat{R}$ on both rank-normalized draws (bulk) and rank-normalized folded draws $|x - \operatorname{median}(x)|$ (tail), reporting $\hat{R} = \max(\hat{R}_{\text{bulk}}, \hat{R}_{\text{tail}})$.
   For ESS, per-chain autocovariances $\text{acov}_j$ are computed in $O(n \log n)$ via `so_special::autocovariance_fft`, rescaled by $\frac{n}{n - 1}$ so $\bar{c}_0 = W$, combined into the multi-chain variogram $\hat{\rho}_t = 1 - \frac{W - \bar{c}_t}{\widehat{\operatorname{var}}^+}$, and truncated with Geyer's initial positive + initial monotone sequence on consecutive pairs $P_k = \hat{\rho}_{2k} + \hat{\rho}_{2k+1}$, giving $\hat{\tau} = \max(-1 + 2\sum_k P_k, 1/\log_{10} S)$ and $\text{ESS} = S / \hat{\tau}$. Tail-ESS evaluates the minimum ESS across the 5% and 95% quantile indicator chains.
2. **PSIS-LOO & Zhang–Stephens (2009) GPD Tail Smoothing:** For observation $i$, let max-shifted raw log importance ratios be $\tilde{r}_s = -\ell_{s,i} - \max_u(-\ell_{u,i}) \le 0$ and select tail size $M = \min(\lfloor S/5 \rfloor, \lceil 3\sqrt{S / R_{\text{eff}}} \rceil)$. Defining the threshold `cutoff` as the largest non-tail value and working on relative linear exceedances $x_j = \operatorname{expm1}(\tilde{r}_{(S - M + j)} - \text{cutoff}) \ge 0$ completely prevents underflow even when $\text{cutoff} \ll -700$.
   Under the standard GPD density $p(x \mid k, \sigma) = \sigma^{-1}(1 + k x / \sigma)^{-1/k - 1}$, substitute $b = -k / \sigma < 1 / x_{(M-1)}$ so $1 - b x_i > 0$ everywhere. Maximizing over $k$ yields the closed-form profile estimators:
   $$k^*(b) = \frac{1}{M}\sum_{j=0}^{M-1} \ln(1 - b x_j), \qquad \sigma^*(b) = -\frac{k^*(b)}{b}, \qquad \ell_{\text{prof}}(b) = -M\bigl(\ln \sigma^*(b) + k^*(b) + 1\bigr).$$
   Evaluating $\ell_{\text{prof}}$ over the Zhang–Stephens quadrature grid $b_r = \frac{1}{x_{(M-1)}} + \frac{1 - \sqrt{m / (r - 0.5)}}{3 x^*}$ ($m = 30 + \lfloor\sqrt{M}\rfloor$, $x^*$ the lower quartile) gives posterior-mean $\hat{b}$, empirical-Bayes $(\hat{k}_0, \hat{\sigma})$, and Vehtari weakly informative shrinkage $\hat{k} = \frac{M \hat{k}_0 + 5}{M + 10}$. Tail log-weights are replaced by expected GPD quantiles capped at `0.0`: $\min(\text{cutoff} + \ln(1 + q_j), 0.0)$, then normalized to compute $\widehat{\text{elpd}}_{\text{loo}, i} = \operatorname{logsumexp}_s(\ln \tilde{w}_{s,i} + \ell_{s,i})$.
3. **Bayesian Stacking (Yao et al. 2018):** Shift each observation's candidate scores by $m_i = \max_k \widehat{\text{elpd}}_{k,i}$ so $a_{i,k} = \exp(\widehat{\text{elpd}}_{k,i} - m_i) \in (0, 1]$, and minimize the strictly convex negative log predictive score $-\frac{1}{N}\sum_{i=1}^N \ln\bigl(\sum_{k=1}^K w_k a_{i,k}\bigr)$ over the simplex $w \in \Delta^{K-1}$ via `so_optim::minimize_fista` with exact Duchi simplex projection (`project_simplex_in_place`).

---

## 3. Complexity & Performance Summary

| Operation | Time Complexity | Memory / Allocation Behavior |
| :--- | :--- | :--- |
| NUTS leapfrog step (`CompiledBayesModel`) | $O(\lvert G \rvert + d^2)$ (`Dense`) or $O(\lvert G \rvert + d)$ (`Diag`/`Unit`) | **Zero heap allocations** (`EvalWorkspace` + `NutsWorkspace` reused) |
| Exact Laplace Hessian (`eval_hessian`) | $O(d \cdot \lvert G \rvert)$ Forward-over-Reverse HVP | Single pre-allocated `EvalWorkspace` |
| ADVI iteration (`MeanField` / `FullRank`) | $O(M(\lvert G \rvert + d))$ / $O(M(\lvert G \rvert + d^2))$ | Pre-allocated gradient & Adam buffers |
| SMC stage (tempering + rejuvenation) | $O(N \log(1/\epsilon_{\text{bisect}}) + N K \lvert G \rvert)$ | Parallelized across chains via Rayon |
| Bulk / Tail ESS (`autocovariance_fft`) | $O(M N \log N)$ | FFT-backed; exact multi-chain variogram |
| PSIS-LOO (`N` obs, `S` draws) | $O(N S \log S + N M^{3/2})$ | Shifted relative exceedances; overflow/underflow-free |
| Bayesian Stacking (`K` models, `N` obs) | $O(T_{\text{FISTA}} (N K + K \log K))$ | Adaptive-restart FISTA + exact simplex projection |
