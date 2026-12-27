# ADR-008 · `so-bayes` Algorithmic Leap: Fisher-Divergence Adaptation, Pre-Validated Autodiff GEMV, WALNUTS, MCLMC, Sparse Marginal Laplace &amp; Formula PPL

**Status:** Accepted (Wave A4; Slice `A4a` implemented, Slices `A4b`–`A4c` planned)

## Context

Prior to Wave A4, `so-bayes` provided Stan-style dynamic multinomial NUTS, static HMC, Slice, Adaptive Metropolis, Mean-Field/Full-Rank ADVI, Pathfinder, dense Laplace, SMC, and `ArviZ`-grade diagnostics, backed by `so-autodiff` and `so-linalg`. Four concrete user-facing limitations remained:

1. **Sample-only Welford adaptation &amp; redundant GEMV matrix re-scans (`nuts_logreg_d100`):**
   - `so-bayes` NUTS/HMC used sample-only `WelfordCov` (`init_buf = 75`, first slow window `25`), discarding exact score vectors $g_t = \nabla_z \ln p(z_t)$ already evaluated on every transition. On correlated high-dimensional targets ($N = 2000, P = 100, d = 101$, AR(1) $\rho = 0.45$), sample-only Welford fails to see stiff directions ($\lambda_r(\Sigma) \ll 1$), inflating leapfrog tree depth.
   - `so-autodiff` fused GLM nodes (`LinearBernoulliLogitLogpmfSum`, `LinearNormalLogpdfSum`) validate and freeze the design matrix $X$ at graph compilation time, yet every leapfrog step invoked `so_linalg::mat_vec_mul_into` (forward) and `so_linalg::mat_vec_update` (reverse), each re-scanning every immutable entry of $X$ for finiteness and ordinary range—doubling L3 memory traffic ($4\times$ instead of $2\times$ per leapfrog step).
2. **Funnel geometry &amp; high-dimensional kinetic scaling:**
   - Standard NUTS diverges on centered funnel geometries (e.g., centered Eight Schools, 10-D Neal's Funnel, hierarchical mixed models) unless step size collapses globally, and scales as $O(d^{5/4})$ on smooth high-dimensional targets where Microcanonical Langevin Monte Carlo (MCLMC) achieves $O(d^{1/4})$ scaling.
3. **Dense-only Laplace approximation ($O(d^3)$):**
   - `fit_laplace` materialized dense $d \times d$ Hessians, making Template Model Builder (TMB)-style marginal Laplace inference for GLMMs and Gaussian Markov Random Fields (GMRFs) with $d_u \ge 10^4$ latent random effects infeasible.
4. **Manual PPL indexing &amp; calibration tooling:**
   - Callers lacked a `brms`/`Bambi`-style formula frontend (`BayesFormulaModel`) with centered fixed effects, auto-scaled weakly informative priors, and automatic non-centered parameterization (NCP) for `(1 + x | g)`, as well as streaming columnar posterior traces and formal Simulation-Based Calibration (`sbc_check`), `loo_pit`, and ESS-adjusted Benjamini–Hochberg calibration gates.

---

## Engineering Decision Checklist

| Question | Decision |
| :--- | :--- |
| **1. Concrete user operation difficult or wrong today?** | (a) Sample-only Welford + redundant GEMV matrix re-scans hurt high-$d$ NUTS throughput; (b) standard NUTS struggles on centered funnels and scales as $O(d^{5/4})$ vs MCLMC $O(d^{1/4})$; (c) dense Laplace cannot scale to $d_u = 10^4$ latent GLMM/GMRF variables; (d) users lack a `brms`/`Bambi` formula frontend, zero-copy columnar trace buffers, and formal SBC/LOO-PIT/BH-FDR calibration gates. |
| **2. Simplest solution using current code?** | Wrap `linearspan::blas::gemv_panel_into` in a type-safe `PrevalidatedMat` in `so-linalg::view` (used by `so-autodiff` fused GLM ops and `LowRank` metrics); extend `EuclideanMetric` in `so-bayes::mcmc` with `FisherDiag` and $O(dk)$ `LowRank`; add `sample_walnuts` and `sample_mclmc`; add `LogDensity::constrain_into` and contiguous parameter-major trace storage; in subsequent slices extend `so-autodiff::CompiledGraph` with reverse-marked sparsity/coloring + `Dual2` and wrap `linearspan-sparse`'s `SymbolicSparseCholesky`/`SparseCholesky`/`SparseSelInv` in `so-linalg::sparse`. Zero new crates or external dependencies. |
| **3. Work or code disappearing for callers?** | Eliminates manual `ModelBuilder` indexing, manual NCP Cholesky boilerplate for `(1 + x \| g)`, dense $O(d_u^3)$ Laplace workarounds, per-draw nested `Vec` allocation during sampling, and ad-hoc fixed-tolerance MCMC checks. |
| **4. Immediate consumers sharing the implementation?** | `so-linalg::PrevalidatedMat` serves `so-autodiff` and `so-bayes` (and any iterative solver multiplying immutable design matrices). Planned `so-autodiff` sparse Hessian coloring and `so-linalg::sparse` 3-phase `SparseCholesky`/`SelInv` serve `so-bayes` (TMB Laplace), future sparse mixed/spatial models in `so-panel`/`so-reg`, `statoxide`, `so-py`, and companion `r-statoxide`. |
| **5. Time, memory &amp; maintenance costs?** | Pre-validated GEMV cuts fused-GLM leapfrog L3 reads in half with $O(N + P)$ per-step vector checks. `FisherDiag` uses $O(d)$ warmup memory and `LowRank { max_rank }` uses $O(d \cdot m_{\max})$ warmup ring-buffer scratch ($< 150\text{ KiB}$ at $d = 101, m_{\max} = 80$) with $O(dk)$ hot velocity/momentum ops. Planned Sparse Marginal Laplace reduces $d_u = 10^4$ GLMM/AR(1) memory from $800\text{ MiB}$ dense to $< 5\text{ MiB}$ CSC and outer-gradient work from $O(d_u)$ to $2C + 1$ graph sweeps ($7$ sweeps for AR(1)). |
| **6. Independent references, invariants &amp; failure cases in CI?** | 15-digit high-precision reference fixtures F1–F2, external ecosystem oracles (`nutpie`/`PyMC`/`ArviZ`, R `lme4::glmer`/`glmmTMB`/`brms`/`TMB`), ESS-adjusted BH-FDR ($q = 0.001$), 4 transformation invariances (I1–I4), and 7 explicit `SoError` refusal tests (N1–N7). |
| **7. Evolution without forcing caller migration?** | `MassMatrixKind` adds `FisherDiag` and `LowRank { max_rank }`; `InferenceData` retains all existing public fields and accessors while adding zero-copy contiguous parameter-major slices (`param_slice`, `param_slice_at`, `param_major_draws`, `mclmc_diagnostics`); `WalnutsConfig`, `MclmcConfig`, `MclmcDiagnostics`, and planned `BayesFormulaModel` / `fit_marginal_laplace` isolate internal representations behind typed structs. |

---

## Decision

### 1. Pre-Validated Autodiff GEMV &amp; Fisher-Divergence Mass Matrix Adaptation

#### 1.1 Pre-Validated Immutable Matrix GEMV (`so-linalg` + `so-autodiff`)

`so_linalg::PrevalidatedMat` encapsulates an immutable dense matrix (`RowMajor` or `ColMajor`) whose entries are verified **once** at construction for finiteness (returning `SoError::NonFiniteInput` on any `NaN`/`±Inf`) and classified for IEEE-754 ordinary range ($|x| = 0$ or $|x| \in [2^{-280}, 2^{280})$).

On every GEMV (`mat_vec_mul_into`, `mat_vec_update`, `mat_vec_t_update`):
- Validate `alpha`, `beta`, input vector `v` ($O(\text{ncols})$), and `out` when `beta != 0` ($O(\text{nrows})$) for finiteness and ordinary range.
- When the matrix and all call operands are ordinary, dispatch directly to `linearspan::blas::gemv_panel_into` (avoiding the redundant $O(N P)$ matrix re-scan) and validate output finiteness in $O(\text{nrows})$.
- When any operand lies outside the ordinary range (subnormals or extreme magnitudes), fall back seamlessly to `so_linalg::mat_vec_update` with full exact range replay.
- `so-autodiff::CompiledGraph` stores design matrices of `LinearNormalLogpdfSum` and `LinearBernoulliLogitLogpmfSum` as `PrevalidatedMat` entries, preserving 0-ULP parity on ordinary inputs and full numerical safety on extreme inputs.

#### 1.2 Exact Fisher-Divergence Diagonal &amp; Low-Rank+Diagonal Metrics (`so-bayes`)

Matching `EuclideanMetric`'s parameterization $K(p) = \frac{1}{2} p^\top M^{-1} p$ ($M^{-1} \approx \operatorname{Cov}(z)$, velocity $v = M^{-1} p$, momentum $p \sim \mathcal{N}(0, M)$), given $m \ge 2$ window draws $Z = [z_1, \dots, z_m] \in \mathbb{R}^{d \times m}$ and exact score vectors $G = [g_1, \dots, g_m] \in \mathbb{R}^{d \times m}$ ($g_t = \nabla_z \ln p(z_t)$):

1. **Scale-Equivariant Diagonal Fisher Metric (`MassMatrixKind::FisherDiag`, new default for NUTS/HMC):**
   With Bessel sample standard deviations $s_{z,j} = \sqrt{\frac{1}{m - 1}\sum_{t=1}^m (z_{t,j} - \bar{z}_j)^2}$ and $s_{g,j} = \sqrt{\frac{1}{m - 1}\sum_{t=1}^m (g_{t,j} - \bar{g}_j)^2}$ (anchored to $z_{0,j}, g_{0,j}$ for shift invariance), minimizing symmetric Fisher divergence $\sum_{j=1}^d \bigl(\Sigma_{jj}/d_j + d_j (\Sigma^{-1})_{jj}\bigr)$ yields $d_j^\star = s_{z,j} / s_{g,j}$.
   To preserve strict per-coordinate scale equivariance across arbitrary scales ($10^{-40}..10^{+40}$), prevent premature clipping on highly anisotropic early windows ($\sigma_{\max}/\sigma_{\min} > 10^3$), and avoid runaway variance growth on flat/constant-gradient coordinates, let $g_{\max,j} = \max_t |g_{t,j}|$ and $s_{g,j}^{\text{eff}} = 0$ if $s_{g,j} \le 64\,\varepsilon_{\text{mach}}\, g_{\max,j}$ else $s_{g,j}$:
   - If $s_{z,j} > 0$:
     - If $s_{g,j}^{\text{eff}} == 0$ (flat/constant-gradient direction): fall back to scale-equivariant sample variance $d_j = \operatorname{clamp}(s_{z,j}^2,\; 10^{-200},\; 10^{200})$ (zero per-window runaway).
     - Else if $s_{z,j} s_{g,j}^{\text{eff}} \ge 10^{-30}$: compute directly without premature squaring $d_j = \operatorname{clamp}(s_{z,j} / s_{g,j}^{\text{eff}},\; 10^{-200},\; 10^{200})$.
     - Else: cap via $d_j = \operatorname{clamp}\bigl(\min((10^{30} s_{z,j}) s_{z,j},\; s_{z,j} / s_{g,j}^{\text{eff}}),\; 10^{-200},\; 10^{200}\bigr)$.
     Under $z_j \mapsto c_j z_j$ ($g_j \mapsto c_j^{-1} g_j$), $d_j \mapsto c_j^2 d_j$ holds to $< 10^{-14}$ relative error across $c_j \in [10^{-40}, 10^{40}]$.
   - If $s_{z,j} == 0$: if $s_{g,j}^{\text{eff}} > 0$, set $d_j = \operatorname{clamp}((1 / s_{g,j}^{\text{eff}})^2, 10^{-200}, 10^{200})$; otherwise retain $d_{j,\text{prev}}$ (initially $1.0$).

2. **Low-Rank + Diagonal Riemannian Fisher Metric (`MassMatrixKind::LowRank { max_rank }`):**
   Form $D = \operatorname{diag}(d_1, \dots, d_d)$ from Step 1 and whitened matrices ($m \ge 3$):
   $$\tilde{Z} = \frac{1}{\sqrt{m - 1}} D^{-1/2} (Z - \bar{z}\mathbf{1}^\top), \qquad \tilde{G} = \frac{1}{\sqrt{m - 1}} D^{1/2} (G - \bar{g}\mathbf{1}^\top) \in \mathbb{R}^{d \times m}.$$
   - Extract an orthonormal subspace basis $Q \in \mathbb{R}^{d \times r}$ ($r \le \min(d, 2m)$, $Q^\top Q = I_r$) of $W = [\tilde{Z}, \tilde{G}]$ via sequential `so_linalg::SvdSolver::factor_thin_with_par` in $O(d m^2)$ (zero $O(d^3)$ operations), enforcing canonical column signs (first entry with $|v_i| > 10^{-12}$ positive).
   - Project onto $Q$ with shrinkage $\alpha = \frac{5}{m + 5} \in (0, 1)$ toward $I_r$:
     $$\tilde{A}_z = (1 - \alpha)(Q^\top \tilde{Z})(Q^\top \tilde{Z})^\top + \alpha I_r \succ 0, \qquad \tilde{A}_g = (1 - \alpha)(Q^\top \tilde{G})(Q^\top \tilde{G})^\top + \alpha I_r \succ 0.$$
   - Solve the $r \times r$ Riccati geometric mean $S \tilde{A}_g S = \tilde{A}_z$ in closed form: Cholesky $\tilde{A}_g = L_g L_g^\top$, symmetric eigendecomposition $B = L_g^\top \tilde{A}_z L_g = V \Omega V^\top$, $X = L_g^{-\top} V$, $S^\star = X \Omega^{1/2} X^\top = W_S \operatorname{diag}(\sigma_1, \dots, \sigma_r) W_S^\top$.
   - Rank eigenvalues by $|\ln \sigma_i|$ descending (capturing both elongated $\sigma_i \gg 1$ and stiff $\sigma_i \ll 1$ directions), retain top $k = \min(\texttt{max\_rank}, r)$ with $|\ln \sigma_i| > 10^{-3}$, and set $U = Q W_{S, [:, 1:k]} \in \mathbb{R}^{d \times k}$ (canonical column signs, stored as `PrevalidatedMat`), $\gamma_i = \sigma_i - 1 > -1$, and $\beta_i = \sigma_i^{-1/2} - 1$:
     $$M^{-1} = D^{1/2}\bigl(I_d + U \operatorname{diag}(\gamma) U^\top\bigr) D^{1/2}, \qquad M^{1/2} = D^{-1/2}\bigl(I_d + U \operatorname{diag}(\beta) U^\top\bigr).$$
   - Zero-allocation $O(dk)$ hot operations using pre-allocated `tmp_k` scratch:
     - `velocity_into(p, v)`: $w \leftarrow D^{1/2} p$; $\text{tmp}_k \leftarrow \gamma \odot (U^\top w)$; $v \leftarrow D^{1/2}(w + U\,\text{tmp}_k)$.
     - `sample_momentum_into(rng, p)`: $\xi \sim \mathcal{N}(0, I_d)$; $\text{tmp}_k \leftarrow \beta \odot (U^\top \xi)$; $p \leftarrow D^{-1/2}(\xi + U\,\text{tmp}_k)$.

3. **Warmup Schedule, $\epsilon$ Coupling &amp; `SoRng` Determinism:**
   - For `FisherDiag` and `LowRank`, shorten `init_buf` from `75` to `20` when `n_warmup >= 100` (`base_win = 20` doubling `[20..40), [40..80), [80..160), [160..n_warmup-50)`, `term_buf = 50`; proportional $10\% / 80\% / 10\%$ fallback for `20 <= n_warmup < 100`). `LowRank` maintains a rolling ring buffer of at most $m_{\max} = \max(2 \cdot \texttt{max\_rank}, 80)$ `(q, grad)` pairs.
   - At each window boundary, rescale $\bar{\epsilon}$ by $\epsilon_0 = \bar{\epsilon} \cdot \operatorname{median}_j \sqrt{d_{j,\text{old}} / d_{j,\text{new}}}$, run bounded ($\le 8$ step) local `find_reasonable_epsilon` refinement around $\epsilon_0$, and reset `DualAveraging`.
   - Per-chain streams remain isolated via `SoRng::seed(seed).split_streams(n_chains)` with sequential per-chain linear algebra for bit-identical `1T == 4T` determinism.

---

### 2. WALNUTS &amp; MCLMC Geometry and Reversibility

#### 2.1 WALNUTS (`sample_walnuts` / `WalnutsConfig` — Bou-Rabee, Carpenter, Kleppe &amp; Liu 2024)

Hard greedy step-halving triggers break detailed balance across steep curvature transitions and 1-ULP threshold boundaries. `sample_walnuts` implements an exact $C^\infty$ randomized micro-step kernel embedded inside dynamic multinomial NUTS:

- Macro-step $\epsilon_0 > 0$, dyadic micro-step levels $\ell \in \{0, 1, \dots, L_{\max}\}$ ($2^\ell$ leapfrog micro-steps of size $h_\ell = 2^{-\ell} \epsilon_0$; defaults $L_{\max} = 8$, $\tau_{\text{micro}} = 0.25$, $p_{\max} = 0.85$).
- Smooth rational stopping probability (zero transcendental calls, strictly in $(0, p_{\max}]$ for all finite $e \ge 0$):
  $$\alpha(e) = \frac{p_{\max}}{1 + (e / \tau_{\text{micro}})^4}, \qquad \mathcal{E}_\ell(z) = \bigl|H(\Phi_\ell(z)) - H(z)\bigr|.$$
- Forward level draw tests $\ell = 0, 1, \dots, L_{\max}$, stopping at $\ell < L_{\max}$ with probability $\alpha(\mathcal{E}_\ell(z))$ and stopping unconditionally at $\ell = L_{\max}$ if $\mathcal{E}_{L_{\max}}(z) \le \Delta H_{\max}$ (otherwise marking the trajectory divergent).
- **Zero-overhead fast path ($\ell = 0$):** By symplectic reversibility $S(\Phi_\ell(S(\Phi_\ell(z)))) = z$, $\mathcal{E}_\ell(S(z')) = \mathcal{E}_\ell(z)$ identically. Thus $\ell = 0$ yields $\ln P(0 \mid S(z')) - \ln P(0 \mid z) \equiv 0$ with zero backward evaluations; only when $\ell \ge 1$ are coarser backward levels $k = 0, \dots, \ell - 1$ evaluated from $S(z') = (q', -p')$.
- **Telescoping multinomial tree log-weight:** Along both trajectory frontiers, each macro-step updates the cumulative log-weight additively:
  $$\ln W_{\text{next}} = \ln W_{\text{curr}} - \bigl(H(z') - H(z)\bigr) + \ln P\bigl(\ell \mid S(z')\bigr) - \ln P(\ell \mid z).$$
  All trial buffers live inside a pre-allocated `WalnutsWorkspace` (zero heap allocations per step).

#### 2.2 MCLMC (`sample_mclmc` / `MclmcConfig` — Robnik, De Luca, Silverstein &amp; Seljak 2023)

- **Dimension &amp; Sundman Measure Guard ($d \ge 2$ mandatory):** In preconditioned arc-length coordinates $\tilde{q} = D^{-1/2} q$, $\tilde{g} = D^{1/2} \nabla_q \ln p(q)$, $\mathrm{d}\tilde{q}/\mathrm{d}s = u \in \mathbb{S}^{d-1}$, Liouville surface measure combined with Sundman time-rescaling requires exact $c = d - 1$. Because $\mathbb{S}^0$ is disconnected and $d - 1 = 0$ for $d < 2$, `sample_mclmc` rejects `dim < 2` with `SoError::InvalidInput`.
- **Overflow-Free, Cancellation-Free Isokinetic ESH Kick ($\delta_{\text{step}} = \epsilon / 2$):**
  For $\|\tilde{g}\|_2 > 0$, let $e = \tilde{g} / \|\tilde{g}\|_2$, $\delta = \frac{\epsilon}{2} \frac{\|\tilde{g}\|_2}{d - 1} \ge 0$, $u_\parallel = \operatorname{clamp}(u^\top e, -1, 1)$, $u_\perp = u - u_\parallel e$, $\rho_\perp^2 = \|u_\perp\|_2^2$. Compute $(1 + u_\parallel, 1 - u_\parallel)$ without cancellation via $1 + u_\parallel = \rho_\perp^2 / (1 - u_\parallel)$ when $u_\parallel < 0$ (returning fixed point $(-e, -(d-1)\delta)$ when $\rho_\perp^2 == 0$ and $u_\parallel < 0$). With $e^{-\delta} \in (0, 1]$:
  $$\text{denom} = (1 + u_\parallel) + (1 - u_\parallel) e^{-2\delta}, \qquad u_{\text{new}} = \frac{2 e^{-\delta} u_\perp + \bigl((1 + u_\parallel) - (1 - u_\parallel) e^{-2\delta}\bigr) e}{\text{denom}} \quad (\text{renormalized to } \|u_{\text{new}}\|_2 = 1),$$
  $$\Delta K = (d - 1)\bigl(\delta + \ln(0.5 \cdot \text{denom})\bigr).$$
  One ESH leapfrog step executes Kick($\epsilon / 2$) $\to$ Drift $\tilde{q} \leftarrow \tilde{q} + \epsilon u_1$ $\to$ Kick($\epsilon / 2$) with virtual energy error $\Delta E = (\ell_{\text{old}} - \ell_{\text{new}}) + (\Delta K_1 + \Delta K_2)$.
- **Haar-Preserving Partial Refreshment &amp; Warmup Tuning:**
  After each step, draw $\xi \sim \mathcal{N}(0, I_d)$ and set $u \leftarrow (u + \nu \xi) / \|u + \nu \xi\|_2$ with dimension-scaled $\nu = \sqrt{(e^{2\epsilon / L} - 1) / d}$. Warmup adapts diagonal Fisher preconditioner $D$, step size $\epsilon$ targeting $\text{eevpd} = \operatorname{Var}(\Delta E) / d = \tau_{\text{eevpd}}$ (default `5e-4`), and momentum decoherence length $L = \max(\sqrt{d}\,\widehat{\text{SD}}(\tilde{q}), \epsilon)$.
- **Explicit Unadjusted Caveat &amp; Refusal Contract:**
  MCLMC is unadjusted ($O(\epsilon^2)$ discretization bias, no MH correction). `InferenceData::mclmc_diagnostics` always records `MclmcDiagnostics { unadjusted: true, eevpd, l_adapted, step_size }`. If any chain's post-warmup `eevpd` is non-finite or exceeds `max_eevpd` (default `0.05`), `sample_mclmc` fails with `SoError::ConvergenceFailure`.

---

### 3. TMB-Grade Sparse Marginal Laplace (Planned — Slice `A4b`)

For partitioned parameters $x = (\theta, u) \in \mathbb{R}^{d_\theta + d_u}$ ($d_u$ up to $10^5$):

1. **Two-Pass Reverse-Marked Hybrid SmallSet / Bloom-Filter Sparsity &amp; Powell–Toint Symmetric Star Coloring (`so-autodiff`):**
   - **Pass 1 (Reverse Live-Nonlinear Mark):** Mark `needs_dep[w] = true` only for arguments of live nodes with $\nabla^2 \phi_v \not\equiv 0$ and their ancestors, avoiding global unions over top-level linear observation sums.
   - **Pass 2 (Local Second-Partial Propagation):** Propagate latent dependency sets with inline sorted small sets up to 64 indices, promoting wider nonlinear nodes to a 512-bit 3-hash Bloom filter (zero false negatives: $\mathcal{P}_{\text{true}} \subseteq \mathcal{P}_{\text{detected}}$), emitting pairs strictly by local $\nabla^2 \phi_v$ (e.g., `Mul`/`Dot` emits only cross-pairs; `Div` omits $D[a] \times D[a]$).
   - **Powell–Toint Direct Symmetric Star Coloring:** Decreasing-degree vertex coloring ensuring distance-1 separation plus symmetric edge isolation ($C = q$ for `(1 + ... | g)`, $C = 2$ for arrowhead, $C = 3$ for AR(1), $C = 6$ for 2D 5-point grids).
2. **`so-linalg::sparse` 3-Phase Sparse Cholesky &amp; Selected Inverse (`SelInv`):**
   - Wrap `linearspan-sparse`'s `SymbolicSparseCholesky`, `SparseCholesky`, and `SparseSelInv` with two wrapper guards: (i) scatter colored HVPs into a fixed lower-triangle CSC structural pattern retaining explicit `0.0`s for `refactor_into`, and (ii) never read `log_det`, `solve_into`, or `selected_inverse_into` after a failed non-SPD `refactor_into` trial.
   - Upstream `linearspan-sparse` follow-ups to file in Slice `A4b`: (i) relax off-diagonal subnormal flush errors on long chordal fill decay chains (`> 330` hops) in `selinv_fma`, and (ii) expose public `SparseSelInv::from_symbolic(&SymbolicSparseCholesky)`.
3. **Exact $O(C \cdot |G|)$ Implicit Outer Gradient via Static `Dual2` + `SelInv` (`so-bayes::fit_marginal_laplace`):**
   - Inner safeguarded Sparse-Newton solves $\nabla_u \ell(\theta, \hat{u}) = 0$ to $\|r_u\|_\infty \le 10^{-10}$ plus one polish step.
   - Stack `#[repr(C)] Copy` `Dual2 { val, d1, d2, d12 }` forward-over-reverse pass contracts $\bar{Z} = \operatorname{SelInv}(H_{uu})$ across only $C$ colored sweeps to produce both $t_\theta = \frac{1}{2}\operatorname{tr}(H_{uu}^{-1} \partial_\theta H_{uu})$ and $g^{(3)}_u = \frac{1}{2}\operatorname{tr}(H_{uu}^{-1} \partial_u H_{uu})$ simultaneously.
   - One sparse adjoint solve $H_{uu} v = g^{(3)}_u - r_u$ and one cross-HVP yield $\nabla_\theta \tilde{\ell}_{\text{LA}}(\theta) = \nabla_\theta \ell(\theta, \hat{u}) - t_\theta - (\nabla^2_{\theta u} \ell) v$, optimized via `so-optim` L-BFGS.

---

### 4. Formula PPL Frontend, Columnar Traces &amp; Calibration Suite

#### 4.1 Streaming Contiguous Columnar Trace Buffers (Implemented — Slice `A4a`)

- `LogDensity::constrain_into(&self, z: &[f64], out: &mut [f64]) -> SoResult<()>` and `LogDensityEval::constrain_into` write constrained draws directly into pre-allocated per-chain scratch buffers with zero per-draw `Vec` allocations during sampling.
- `InferenceData` stores contiguous parameter-major `[n_params][n_chains][n_draws]` (`param_major_draws`) and `[unconstrained_dim][n_chains][n_draws]` (`param_major_unconstrained`) buffers alongside existing public fields for full backwards compatibility, exposing zero-copy `param_slice`, `param_slice_at`, `param_major_draws`, and `param_major_unconstrained` views for direct matrix diagnostics and Arrow export.

#### 4.2 `BayesFormulaModel` &amp; Calibration Diagnostics (Planned — Slice `A4c`)

- **`BayesFormulaModel`:** Lowers `so_formula::Formula::materialize_with_aux` (`Gaussian`, `StudentT`, `Bernoulli`, `Binomial`, `Poisson`, `NegativeBinomial`) with strict [ADR-005](ADR-005-typed-weights-and-missing-policy.md) missing/infinity/integer hygiene, internally centered fixed effects, auto-scaled weakly informative priors (`brms`/`Bambi` parity), and automatic non-centered parameterization (`RandomEffectsParam::{NonCentered, Centered}`) preserving 0-ULP `NCP == CP` marginal Laplace identity while remaining nonsingular at $\tau \to 0$.
- **Calibration suite:** `sbc_check` (Talts et al. 2018; Säilynoja, Bürkner &amp; Vehtari 2022 exact simultaneous Binomial ECDF-difference envelope), continuous and randomized-discrete `loo_pit` (Gabry et al. 2019; Czado–Gneiting–Held 2009), and `ess_adjusted_bh_test` ($q = 0.001$ across posterior means and second moments with mandatory $\max \hat{R} \le 1.05$ and $\min \text{ESS}_{\text{bulk}} \ge \texttt{min\_ess}$ anti-inflation floor).

---

## Verification, Reference Fixtures &amp; Rollout

See [Verification &amp; Oracles](../architecture/verification-and-oracles.md) and [Benchmarks Roadmap](../roadmap/benchmarks.md).

### 15-Digit Reference Fixtures

- **Fixture F1 (`FisherDiag` &amp; `LowRank(k=2)`, $d = 4, m = 4$, tol $\le 10^{-13}$):**
  With $Z = [[1,-1,2,-2], [0.2,0.4,-0.2,-0.4], [10,-10,5,-5], [0.5,-0.5,-0.5,0.5]]$, $\text{Prec} = [[0.5,-0.3,0,0], [-0.3,10,0,0], [0,0,0.02,-0.01], [0,0,-0.01,2]]$, $G = -\text{Prec}\, Z$, and $p = [1.0, -2.0, 0.5, 1.5]$:
  - `d_diag = [2.009669677645352, 0.1003771226456991, 50.48187773461522, 0.5113099925649136]`
  - `sigma_top2 = [1.075917733522541, 0.9308351783861033]`
  - `v = M^{-1} p = [1.944645115447655, -0.1549103264932965, 25.01495861604715, 0.7888040791346738]`, `K(p) = 7.972575597579915`.
- **Fixture F2 (TMB Sparse Marginal Laplace, $d_\theta = 3, d_u = 4$ Poisson-Log + AR(1), tol $\le 10^{-11}$, Slice `A4b`):**
  With `x = [1.0, 0.5, 1.5, 0.8]`, `y = [3.0, 1.0, 5.0, 2.0]`, $\theta = (\beta_0, \ln\tau, \operatorname{artanh}\rho) = (0.4, 0.25, 0.5)$:
  - `u_hat = [0.48227699711619034, 0.27764175563254082, 0.71538374887606881, 0.3461849655201764]`
  - `log_det_H_uu = 5.7273697865386049`, `tilde_ell_LA = 2.6984119388121760`
  - `grad_theta_LA = [0.29442704215860865, 1.4370440910766746, -0.39137531730035436]`.

### Mandatory Invariances &amp; Negative/Refusal Tests

- **Invariances:**
  - **I1 (Extreme Per-Coordinate Scale Equivariance):** Rescaling $z_j \mapsto 10^{s_j} z_j$ ($s_j \in [-40, +40]$) scales `FisherDiag` $d_j \mapsto 10^{2 s_j} d_j$ (`rel_err <= 1e-14`) and leaves `LowRank` preconditioned spectrum invariant (`<= 1e-12`).
  - **I2 (`NCP == CP` Marginal Laplace Identity, Slice `A4b`/`A4c`):** Identical maximized $\tilde{\ell}_{\text{LA}}(\hat{\theta})$ (`<= 1e-9`) while `NonCentered` remains nonsingular at $\tau = 10^{-15}$.
  - **I3 (`1T == 4T` Bit-Determinism):** `sample_nuts` (`FisherDiag`/`LowRank`), `sample_walnuts`, `sample_mclmc`, and planned `sbc_check` produce bit-identical draws and ranks under `RAYON_NUM_THREADS=1` vs `4`.
  - **I4 (Latent Permutation Invariance of Sparse Laplace, Slice `A4b`):** Permuting $u \mapsto P u$ leaves colored $\ln\det H_{uu}$, $\tilde{\ell}_{\text{LA}}$, and $\nabla_\theta \tilde{\ell}_{\text{LA}}$ invariant to `<= 1e-13`.
- **Negative / Refusal Cases:**
  - **N1:** `sample_mclmc` with `dim < 2` $\to$ `SoError::InvalidInput`.
  - **N2:** `sample_mclmc` exceeding `max_eevpd` $\to$ `SoError::ConvergenceFailure`.
  - **N3 (Slice `A4b`):** `fit_marginal_laplace` on non-stabilizable indefinite latent Hessian $\to$ `SoError::SingularMatrix` / `SoError::ConvergenceFailure`.
  - **N4 (Slice `A4c`):** `ess_adjusted_bh_test` on biased or stuck low-ESS chains $\to$ calibration failure.
  - **N5:** `FisherDiag` / `LowRank` with zero-gradient ($g_{t,j} \equiv 0$) and stuck ($z_{t,j} \equiv c$) coordinates $\to$ finite positive metric without `NaN`/`Inf` or panic.
  - **N6 (Slice `A4c`):** `BayesFormulaModel` with `±Inf`, `MissingPolicy::Propagate`, `i64` $> 2^{53}$, negative Poisson counts, or out-of-range Bernoulli outcomes $\to$ `SoError::NonFiniteInput` / `SoError::InvalidInput`.
  - **N7 (Slice `A4c`):** `sbc_check` / `loo_pit` on misspecified overdispersed model $\to$ ECDF uniformity $p < 0.001$.

### Vertical Rollout Slices

1. **Slice `A4a` (Implemented):** `ADR-008`, `so-linalg::PrevalidatedMat`, `so-autodiff` pre-validated fused GLM GEMV, `MassMatrixKind::{FisherDiag, LowRank}`, `sample_walnuts`/`WalnutsConfig`, `sample_mclmc`/`MclmcConfig`/`MclmcDiagnostics`, `LogDensity::constrain_into` + flat parameter-major `InferenceData` buffers, and Layer-1 benchmarks.
2. **Slice `A4b` (Planned):** `so-linalg::sparse` 3-phase `SparseCholesky`/`SelInv`, `so-autodiff` reverse-marked sparsity + Powell–Toint symmetric star coloring + static `Dual2`, and `fit_marginal_laplace` with Python/R bindings and `lme4`/`glmmTMB` oracles.
3. **Slice `A4c` (Planned):** `BayesFormulaModel`, zero-copy Arrow `to_arviz()` / `{nanoarrow}` export, `sbc_check`, `loo_pit`, and `ess_adjusted_bh_test`.

## Related Decisions

- [ADR-001 · First-Principles Statistical Workspace](ADR-001-first-principles-statistical-workspace.md)
- [ADR-003 · Composable Inference](ADR-003-composable-inference.md)
- [ADR-004 · LinearSpan Core](ADR-004-linearspan.md)
- [ADR-005 · Typed Weights and Missing-Data Policy](ADR-005-typed-weights-and-missing-policy.md)
