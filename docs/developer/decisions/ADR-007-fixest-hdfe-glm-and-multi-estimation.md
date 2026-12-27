# ADR-007 · `fixest` / `pyfixest` Parity: HDFE GLM / PPML / NegBin, Varying Slopes, Multi-Estimation Grammar &amp; Randomization Inference

**Status:** Accepted (Wave A3)

## Context

StatOxide already provides high-dimensional fixed-effects linear panel estimation (`FeOlsModel`, `PreparedFeOls`), instrumental variables (`IvModel`), event-study estimators (`SunAbraham`, `BorusyakImputation`), typed weights and missing-data lineage ([ADR-005](ADR-005-typed-weights-and-missing-policy.md)), and post-estimation / multi-model publication tables ([ADR-006](ADR-006-post-estimation-and-model-tables.md)). However, users migrating econometric workflows from R `fixest` and Python `pyfixest` still encounter four major gaps:

1. **No nonlinear HDFE GLM / PPML / Negative Binomial estimators.** Fitting fixed-effects Poisson / PPML (Silva &amp; Tenreyro 2006), Logit, Probit, or NB2 models currently forces callers to materialize dense $N \times K_{\text{fe}}$ indicator matrices ($O(N K_{\text{fe}}^2)$ time and memory) and manually filter boundary-separated or continuous-separated observations (Correia, Guimarães &amp; Zylkin 2020).
2. **HDFE kernel limitations and leverage-adjusted VCOV bias.** `HdfeSpec::prepare` currently performs multi-pass $O(N^2 G)$ worst-case singleton scans on deep cascades, lacks an in-place active-sample weight updater for inner IRLS loops, and lacks continuous varying slopes (`fe[z]` / `fe[[z]]`) with exact zero-slope and cross-FE collinearity DoF accounting. Separately, `FeOlsModel` and `IvModel` previously accepted `HC2`/`HC3`/`HC4` with absorbed fixed effects using demeaned-design leverage $\tilde{h}_{ii} < h_{ii}^{\text{full}}$, yielding severely anti-conservative standard errors.
3. **No multi-estimation formula grammar or inline `i()` / `sunab()` syntax.** Running multi-LHS regressions (`y1 + y2 ~ ...`), stepwise covariate/FE expansions (`sw`, `sw0`, `csw`, `csw0`), sample splits (`split` / `fsplit`), interaction indicators (`i(...)`), or Sun–Abraham event studies (`sunab(...)`) with shared HDFE demeaning and direct `etable` integration currently requires ad-hoc caller loops.
4. **No fast FWL randomization inference (`ritest`).** Permutation inference for treatment effects in linear and HDFE models currently requires full $O(B N p^2)$ refit loops rather than an $O(B N)$ FWL residualized engine.

---

## Decision

### 1. HDFE GLM / PPML / Negative Binomial (`crates/so-panel/src/feglm.rs`)

#### 1.1 Estimand, Sample Lineage &amp; Concentrated HDFE-IRLS

- **Supported models:**
  - `FePoissonModel` (PPML: `GlmFamily::Poisson` + `GlmLink::Log`, accepting **non-negative real** $y_i \ge 0$ per Silva &amp; Tenreyro 2006; rejecting $y_i < 0$ with `SoError::InvalidInput`).
  - `FeGlmModel` (reusing `so_reg::{GlmFamily, GlmLink, ScaleMethod}` with zero duplicated link or deviance math).
  - `FeNegBinModel` (profiled NB2 MLE over $\phi = \ln \alpha = -\ln \theta$, $\operatorname{Var}(Y_i \mid \mu_i) = \mu_i + \alpha \mu_i^2 = \mu_i + \mu_i^2 / \theta$, $y_i \ge 0$).
- **Sample pipeline ([ADR-005](ADR-005-typed-weights-and-missing-policy.md)):**
  1. Reject `MissingPolicy::Propagate` (`SoError::InvalidInput`) and reject any `±Inf` in `y`, `X`, `offset`, or `weights` unconditionally (`SoError::NonFiniteInput` even under `Omit`). Listwise-omit `NaN` rows under `Omit` (`kept_rows`, `n_obs_retained`).
  2. Exclude zero-weight dead rows ($w_i = 0$), preserving 0-ULP zero-weight padding invariance.
  3. Run **Separation Detection + 2-Core XOR Singleton Pruning** (§1.2) to obtain the active sample $\mathcal{A}$ ($n_{\text{act}} = |\mathcal{A}|$), recording `active_mask: Vec<bool>` (length `n_obs_input`), `separated_rows: Vec<usize>` (sorted original indices), `n_separated_dropped`, and `n_singletons_dropped`.
  4. Effective sample size &amp; DoF on $\mathcal{A}$:
     - $n_{\text{eff}} = \sum_{i \in \mathcal{A}} w_i$ (`u64`-checked) for `Weights::Frequency`, and $n_{\text{eff}} = n_{\text{act}}$ for `Uniform`/`Analytic`/`Sampling`.
     - $K_{\text{fe}} = \operatorname{rank}(D_{\mathcal{A}})$ (`HdfeResult::absorbed_dof` on $\mathcal{A}$).
     - $r = \operatorname{rank}((\tilde{W}^\star)^{1/2} \tilde{X}^\star)$ ($r = 0 \to$ `SoError::SingularMatrix`).
     - $\text{df}_{\text{resid}} = n_{\text{eff}} - r - K_{\text{fe}}$ (requiring $\text{df}_{\text{resid}} > 0$, else `SoError::InsufficientObservations`).
     - Pivoted collinear slope columns ($r < p$, common after CGZ separation removes a separator column's support) set `aliased[j] = true`, `coef = 0.0`, `se = 0.0`.
- **Subspace-consistent $t = 0$ initialization &amp; concentrated FWL IRLS step (zero inner $\alpha$ solve):**
  - Let $w_i^{\text{obs}} > 0$ be equilibrated active observation weights and $\bar{y}_w = \sum_{i \in \mathcal{A}} w_i^{\text{obs}} y_i / \sum_{i \in \mathcal{A}} w_i^{\text{obs}}$.
  - **Initialization ($t = 0$):** To guarantee $\eta^{(t)} - o \in \operatorname{col}([X, D])$ on every damped step $\lambda = 2^{-m}$ from iteration 0, initialize $\beta^{(0)} = \mathbf{0}_p$ and $\eta^{(0)} = o + P_{D, w^{\text{obs}}}(g(\mu_{\text{raw}}^{(0)}) - o)$, falling back to constant $\eta_i^{(0)} = o_i + g(\bar{y}_w) \in o + \operatorname{col}(D)$ if any row violates `is_valid_eta_pair`.
  - **IRLS step $t$:** With $\mu_i^{(t)} = g^{-1}(\eta_i^{(t)})$, $\mu'_i = (g^{-1})'(\eta_i^{(t)})$, $V_i = V(\mu_i^{(t)})$:
    $$\tilde{w}_i^{(t)} = w_i^{\text{obs}} \max\!\left(\frac{(\mu'_i)^2}{\max(V_i, 10^{-300})},\; 10^{-14}\right), \qquad \nu_i^{(t)} = (\eta_i^{(t)} - o_i) + \frac{y_i - \mu_i^{(t)}}{\mu'_i}.$$
  - Update weights in-place on the already-compacted `HdfeResult` via `HdfeResult::demean_active_with_weights` (zero re-hashing/re-peeling per IRLS step, inner CG tolerance $\min(10^{-11}, 0.01 \varepsilon_{\text{irls}})$) to obtain $\tilde{\nu}^{(t)} = M_{D, \tilde{W}^{(t)}} \nu^{(t)}$ and $\tilde{X}^{(t)} = M_{D, \tilde{W}^{(t)}} X$.
  - Solve $\beta_{\text{cand}} = \arg\min_\beta \|(\tilde{W}^{(t)})^{1/2}(\tilde{\nu}^{(t)} - \tilde{X}^{(t)} \beta)\|_2^2$ via column-equilibrated `ColPivQrSolver` (with fast equilibrated Cholesky $p \times p$ Gram step when $\kappa < 10^8$).
  - **Exact FWL linear-predictor update (Stammann 2018; CGZ 2020):** Since $\nu^{(t)} - (X \beta_{\text{cand}} + D \alpha_{\text{cand}}) = \tilde{\nu}^{(t)} - \tilde{X}^{(t)} \beta_{\text{cand}}$, recover $\eta_{\text{cand}}$ directly without solving for $\alpha_{\text{cand}}$:
    $$\eta_{\text{cand}} = o + \nu^{(t)} - \bigl(\tilde{\nu}^{(t)} - \tilde{X}^{(t)} \beta_{\text{cand}}\bigr), \qquad \Delta \eta^{(t)} = \eta_{\text{cand}} - \eta^{(t)}.$$
  - **Monotone deviance step-halving &amp; triple stop rule:** Backtrack $\lambda = 2^{-m}$ ($m = 0..=25$) along $\eta_{\text{try}} = \eta^{(t)} + \lambda \Delta \eta^{(t)}$, $\beta_{\text{try}} = (1 - \lambda)\beta^{(t)} + \lambda \beta_{\text{cand}}$ requiring valid $\eta_{\text{try}}$ domain and $D(\eta_{\text{try}}) \le D(\eta^{(t)}) + 10^{-12}\max(|D(\eta^{(t)})|, 1)$. Converge only when all three hold:
    $$\frac{|D^{(t)} - D^{(t+1)}|}{|D^{(t+1)}| + 0.1} \le \varepsilon_{\text{irls}}, \qquad \frac{\|\Delta \beta\|_\infty}{\|\beta^{(t+1)}\|_\infty + 1} \le \varepsilon_{\text{irls}}, \qquad \frac{\|\Delta \eta\|_\infty}{\|\eta^{(t+1)}\|_\infty + 1} \le \sqrt{\varepsilon_{\text{irls}}}$$
    (defaults: $\varepsilon_{\text{irls}} = 10^{-9}$, `max_iter = 50`; non-convergence returns `Err(SoError::ConvergenceFailure)`). Store `fe_fitted[i] = eta[i] - o[i] - (X * beta)[i]` on $\mathcal{A}$.
- **Deviance, pseudo-$R^2$ &amp; dispersion:**
  - Report `null_deviance` / `ll_null` (intercept-only $\eta_{0,i} = \alpha_0 + o_i$ on $\mathcal{A}$) $\implies$ `mcfadden_r2 = 1 - ll / ll_null`, AND `fe_null_deviance` / `ll_fe_null` (FE-only $p = 0$ fit on $\mathcal{A}$) $\implies$ `within_pseudo_r2 = 1 - ll / ll_fe_null`, plus weighted `squared_cor = Cor_w(y_A, mu_A)^2`.
  - Dispersion $\hat{\phi}$: `1.0` for `Binomial`/`Poisson`/`NegativeBinomial` under `ScaleMethod::Auto` (`is_fixed_dispersion = true`, $z$-inference); $\chi^2_{\text{Pearson}} / \text{df}_{\text{resid}}$ (or $D / \text{df}_{\text{resid}}$) for estimated-dispersion families (`is_fixed_dispersion = false`, Student-$t_{\text{df}_t}$ inference).
- **`Weights × PanelVcovSpec` &amp; EIM sandwich contract:**
  - Bread is **Expected Fisher Information** $A^{-1} = (\tilde{X}^{\star\top} \tilde{W}^\star \tilde{X}^\star)^+$ (matching R `fixest`, `pyfixest`, R `sandwich::vcovHC`, and `so_reg::GlmModel`). By exact Schur-complement block inversion at $D^\top s = 0$, the concentrated active score $s_i = w_i^{\text{obs}} \tilde{x}_i^\star \frac{(y_i - \hat{\mu}_i)\mu'_i}{V(\hat{\mu}_i)}$ reproduces the full-dummy EIM sandwich (`HC0`, `HC1` factor $n_{\text{eff}}/\text{df}_{\text{resid}}$, `CRV1` factor $\frac{G}{G-1}\frac{n_{\text{eff}}-1}{n_{\text{eff}} - r - K_{\text{fe,nonnested}}}$, and `DriscollKraay`) to 15 digits.
  - **Mandatory refusals:**
    1. `Weights::Sampling + Homoskedastic` $\to$ `SoError::InvalidInput`.
    2. `Weights::Analytic + is_fixed_dispersion + Homoskedastic` $\to$ `SoError::InvalidInput` (preserves $w \mapsto c w$ invariance when $\phi = 1$ is fixed).
    3. `absorbed_dof > 0` + `HC2 | HC3 | HC4` $\to$ `SoError::UnsupportedOperation`.
    4. `PanelVcovSpec::Hac` when `WeightKind ∈ {Frequency, Sampling}`, `has_zero_weight`, `has_interior_omission`, OR `n_singletons_dropped > 0 || n_separated_dropped > 0` drops interior rows $\to$ `SoError::InvalidInput` / `SoError::UnsupportedOperation`.
  - **`Frequency` `HC0`/`HC1` replication identity:** Pass scores through `compute_panel_vcov_weighted` (`WeightKind::Frequency`) so row $i$ contributes $w_i (s_i^{\text{unit}})(s_i^{\text{unit}})^\top$ (linear in $w_i$, not $w_i^2$) in `HC0`/`HC1` and $(w_i s_i^{\text{unit}})$ inside cluster sums.

#### 1.2 Correia–Guimarães–Zylkin (2020) Separation Detection (`SeparationCheck::{None, FeOnly, FeAndReLu}`)

1. **Stage 1 — Exact boundary-FE + 2-core cascade ($O(N G + \sum_g K_g)$):**
   - Log-link count models (`Poisson`, `QuasiPoisson`, `NegBin`): peel any FE level $(g, k)$ with active outcome sum $\sum_{i \in (g,k) \cap \mathcal{A}} y_i = 0$ ($\hat{\alpha}_{g,k} \to -\infty$).
   - `Binomial` / `QuasiBinomial`: peel any FE level $(g, k)$ where all active $y_i = 0$ or all active $y_i = 1$ ($\hat{\alpha}_{g,k} \to \pm\infty$).
   - Couple in one monotone queue with 2-core XOR singleton peeling (when `drop_singletons == true`) until fixed point.
2. **Stage 2 — CGZ (2020) iterative ReLU linear-cone detector (`FeAndReLu`, default for log-link count models when $\mathcal{A}_0 = \{y_i = 0\} \ne \emptyset$):**
   - Requires zero external LP dependency (uses 1 weighted HDFE + QR projection): set $w_i^{\text{ir}} = K_{\text{pen}} w_i^{\text{obs}}$ on $\mathcal{A}_+ = \{y_i > 0\}$ ($K_{\text{pen}} = \varepsilon_{\text{sep}}^{-2} = 10^{10}$, $\varepsilon_{\text{sep}} = 10^{-5}$, overflow-clamped) and $w_i^{\text{ir}} = w_i^{\text{obs}}$ on $\mathcal{A}_0$. Initialize $\bar{u}_i^{(0)} = \mathbf{1}\{y_i = 0\}$. Iterate $k = 1..=100$:
     - Project $\hat{u}^{(k)} = P_{[X, D], W^{\text{ir}}} \bar{u}^{(k-1)} = \bar{u}^{(k-1)} - (\tilde{u}^{(k-1)} - \tilde{X}_{\text{ir}} \hat{\gamma}^{(k)})$.
     - If $\max_{i \in \mathcal{A}_0} \hat{u}_i^{(k)} < \varepsilon_{\text{sep}}$: certify 0 separated rows and exit.
     - If $\max_{i \in \mathcal{A}_+} |\hat{u}_i^{(k)}| \le \varepsilon_{\text{sep}}$ and $\min_{i \in \mathcal{A}_0} \hat{u}_i^{(k)} \ge -\varepsilon_{\text{sep}}$: certify all $i \in \mathcal{A}_0$ with $\hat{u}_i^{(k)} \ge \varepsilon_{\text{sep}}$ as separated, drop them, re-run Stage 1 once, and exit.
     - Else set $\bar{u}_i^{(k)} = 0$ on $\mathcal{A}_+$ and $\max(\hat{u}_i^{(k)}, 0)$ on $\mathcal{A}_0$.
3. **Slope-subspace separation guard in Binomial / general `FeGlmModel`:** If after Stage 1 FE pruning IRLS exhibits $\max_{i \in \mathcal{A}} |\eta_i - o_i| > 30$ with relative Fisher eigenvalue collapse ($\lambda_{\min}(D_0^{-1/2} H^\star D_0^{-1/2}) \le 10^{-6}$), return `Err(SoError::NumericalInstability("complete or quasi-complete separation in slope regressors"))`.

#### 1.3 `FeNegBinModel` (Shared `so-reg` NB2 Primitives &amp; Poisson-Limit Boundary Guard)

- **Zero duplicated special-function math:** Expose a shared `pub` helper in `so-reg` wrapping `Nb2DispCache`, `nb2_a_terms`, `nb2_f0_small`, and `nb2_f1_small` to evaluate $(\Delta \ell_{\text{NB2}-\text{Pois}}, \partial \ell / \partial \phi, \partial^2 \ell / \partial \phi^2)$ cancellation-free across small integer counts and $\alpha = e^\phi \to 0^+$.
- **Step 0 overdispersion boundary test:** Fit `FePoissonModel` once on $\mathcal{A}$ to obtain $(\hat{\beta}^{(0)}, \hat{\eta}^{(0)}, \hat{\mu}^{(0)})$, then evaluate the exact boundary score:
  $$S_0 = \left.\frac{\partial \ell}{\partial \alpha}\right|_{\alpha = 0^+} = \frac{1}{2} \sum_{i \in \mathcal{A}} w_i^{\text{obs}} \bigl((y_i - \hat{\mu}_i^{(0)})^2 - y_i\bigr).$$
  If $S_0 \le 0$ (or profile optimization hits $\phi \le -28.0$ with $\Delta \ell_{\text{NB2}-\text{Pois}} \le 10^{-10}$), return a clean boundary diagnostic (`poisson_boundary = true`, `alpha = 0.0`, `theta = f64::INFINITY`, `theta_std_error = None`, and exact PPML $(\hat{\beta}, \hat{V}_\beta, \ell)$) with zero `NaN`s.
- **Alternating profile MLE &amp; Lawless (1987) Fisher orthogonality:**
  - Initialize $\alpha^{(0)} = \operatorname{clamp}\!\left(\frac{\sum w_i^{\text{obs}}((y_i - \hat{\mu}_i^{(0)})^2 - \hat{\mu}_i^{(0)})}{\sum w_i^{\text{obs}} (\hat{\mu}_i^{(0)})^2}, 0.05, 50.0\right)$, $\phi^{(0)} = \ln \alpha^{(0)}$.
  - Alternate warm-started HDFE-IRLS at fixed $\alpha = e^\phi$ with damped 1D Newton + bracketed safeguard on $\phi \in [-28, 12]$ maximizing $\ell_{\text{NB2}}(\hat{\mu}, e^\phi)$ until $|\Delta \ell| / (|\ell| + 0.1) \le \varepsilon$ and $|\Delta \phi| \le \varepsilon$.
  - By Lawless (1987) Fisher orthogonality ($\mathbb{E}[-\partial^2 \ell_i / \partial \eta_i \partial \theta] = 0$), the concentrated covariance $(\tilde{X}^\top \hat{W}_{\text{NB2}} \tilde{X})^+$ with $\hat{w}_i = w_i^{\text{obs}} \frac{\hat{\mu}_i}{1 + \hat{\alpha}\hat{\mu}_i}$ matches full-dummy NB2 MLE to 15 digits. Report `theta_std_error = Some(theta * (-d2_ell_dphi2).powf(-0.5))` for `Uniform`/`Frequency`, and `None` for `Analytic`/`Sampling` (preserving exact $w \mapsto c w$ invariance).

---

### 2. `so-linalg::hdfe` Structural Upgrades (`crates/so-linalg/src/hdfe.rs`)

#### 2.1 Unified `(rem_count: u64, xor_row: usize)` $O(N G + \sum_g K_g)$ 2-Core XOR Peeling

- **Unified multiplicity rule ([ADR-005](ADR-005-typed-weights-and-missing-policy.md)):** Pre-exclude $w_i = 0$ (`active_mask[i] = false`). Set $m_i = \text{exact integer } w_i \ge 1$ for `WeightKind::Frequency` and $m_i = 1$ for `Uniform`/`Analytic`/`Sampling`. Accumulate `rem_count[g][k] = sum m_i` (`checked_add`) and `xor_row[g][k] = xor i` across active rows.
- **Equivalence guarantee:** Because $m_i \in \mathbb{Z}_{\ge 1}$ for all active rows, $\sum_{i \in \mathcal{A}_{g,k}} m_i = 1 \iff |\mathcal{A}_{g,k}| = 1 \land m_{i^\star} = 1$, in which case `xor_row[g][k] == i*` in $O(1)$ without CSR adjacency lists. Popping `(g, k)` with `rem_count == 1` marks `active_mask[i*] = false` and updates `rem_count[h][kh] -= m_{i*}`, `xor_row[h][kh] ^= i*` across $h = 0..G$, pushing newly exposed `rem_count == 1` levels. By Tarski's fixed-point theorem on the monotone 2-core operator $\Phi(S) = \{i \in S : \forall g,\; \sum_{j \in S, c_g(j) = c_g(i)} m_j \ge 2\}$, any pop order converges to the exact unique greatest fixed point $S^\star$ bit-identically to Correia (2015) multi-pass scans while reducing worst-case cascade complexity from $O(N^2 G)$ to $O(N G + \sum_g K_g)$. For slope-only FE `fe[[z]]` (`include_intercept == false`), a `rem_count == 1` level peels $i^\star$ iff $\max_s |z_{g,s}[i^\star]| > 0$.

#### 2.2 Zero-Rehash Active Weight Updating (`HdfeResult::demean_active_with_weights`)

- `HdfeResult::demean_active_with_weights` updates observation weights in-place on the already-compacted active HDFE graph (reusing `active_weights`, `group_inv_weights`, and varying-slope orthonormal basis buffers, with power-of-two internal weight equilibration and optional CG tolerance override), eliminating all label hashing and singleton re-peeling across IRLS iterations.

#### 2.3 Continuous Varying Slopes (`HdfeSlopeSpec`) &amp; Exact DoF Counting

- **Scale-invariant per-group orthonormal basis:** Normalize each continuous slope vector on $\mathcal{A}$ by $\hat{z}_i = z_i / \|z_{\mathcal{A}}\|_\infty$ ($\|z_{\mathcal{A}}\|_\infty = 0 \implies 0$ slope DoF everywhere; preserving exact scale equivariance across $[10^{-250}, 10^{+250}]$).
  - For `fe[z]` (`include_intercept = true`): center within group $k$, $\dot{\hat{z}}_i = \hat{z}_i - \bar{\hat{z}}_k$, $S_{\dot{z}\dot{z}, k} = \sum_{i \in \mathcal{I}_{g,k}} w_i \dot{\hat{z}}_i^2$. Group $k$ contributes `+1` slope DoF iff $S_{\dot{z}\dot{z}, k} > 10^{-24} W_k$; otherwise (all-zero `z == 0` or within-group constant `z == c_k`), group $k$ contributes `0` slope DoF and reduces to group-mean demeaning.
  - For `fe[[z]]` (`include_intercept = false`): group $k$ contributes `+1` slope DoF iff $S_{\hat{z}\hat{z}, k} = \sum_{i \in \mathcal{I}_{g,k}} w_i \hat{z}_i^2 > 10^{-24} W_k$; else `0` DoF.
  - For multi-slope `fe[z1, z2, ...]`: per-group twice-is-enough weighted modified Gram–Schmidt stores $r_k \le m_g + \mathbf{1}\{\text{include\_intercept}\}$ $W_k$-orthonormal columns so every dimension projector $M_g$ remains strictly $W$-self-adjoint and idempotent.
- **Cross-dimension collinearity DoF rule:**
  - For each active slope $z$ on dimension $g$ and another intercept dimension $h \ne g$ (or another dimension $h < g$ carrying a proportional active slope $z$), within each connected component $c$ of $(g, h)$, deduct `1` DoF whenever every $g$-level in $c$ carries an active slope for $z$ and either: (a) $h$ has an intercept, $z$ is constant within every $h$-level of $c$ ($\max_{i \in c} |\hat{z}_i - \bar{\hat{z}}_{h, c_h(i)}| \le 10^{-12} \|\hat{z}_c\|_\infty$), and $z$ is non-constant across $c$ (for `include_intercept = true`) or non-zero across $c$ (for `include_intercept = false`); or (b) $h$ also has a proportional active slope across $c$. For example, `firm[t_trend] + year` on a connected $4 \times 6$ panel has exact rank `12` (`(4 + 6 - 1) + 4 - 1 = 12`).

#### 2.4 Absorbed-FE `HC2` / `HC3` / `HC4` Refusal Contract

- **Mathematical justification:** By orthogonal projection decomposition $P_{[X, D], W} = P_{D, W} + P_{M_{D, W} X, W}$, the true full-model leverage is $h_{ii}^{\text{full}} = (P_{D, W})_{ii} + \tilde{h}_{ii}$. Because $(P_{D, W})_{ii} \ge w_i / W_{g, c_g(i)} > 0$ (e.g., $1/T = 0.5$ when $T = 2$), substituting demeaned leverage $\tilde{h}_{ii}$ inflates $1 - h_{ii}$ by up to $2\times$, understating `HC3` variance $(1 - h_{ii})^{-2}$ by up to $4\times$ ($2\times$ anti-conservative SEs), while computing exact $(P_{D, W})_{ii}$ for multi-way FEs requires $O(N K_{\text{fe}})$ dense inverse work.
- **Contract:** Refuse `PanelVcovSpec::{HC2, HC3, HC4}` whenever `absorbed_dof > 0` across `FeOlsModel`, `PreparedFeOls`, `FeOlsFit::{recompute_vcov, with_vcov}`, `IvModel`, `FeGlmModel`, `FePoissonModel`, and `FeNegBinModel` with `Err(SoError::UnsupportedOperation)`, directing callers to `HC0`, `HC1`, or `Clustered` covariance (matching R `fixest` and Stata `reghdfe`). `HC2`/`HC3`/`HC4` remain fully supported when `absorbed_dof == 0` (no absorbed fixed effects).

---

### 3. Multi-Estimation Formula Grammar (`so-formula` + `so-panel`) &amp; `ritest`

#### 3.1 Single- &amp; Multi-Model Formula Grammar (`so-formula`)

- **Single-model extensions (`Formula::parse`):**
  - `FixedEffectTerm { vars: Vec<String>, include_intercept: bool, slope_vars: Vec<String> }`: parses `firm^year` (`:` alias), `firm[z1, z2]` (`include_intercept = true`), and `firm[[z1, z2]]` (`include_intercept = false`; main RHS `default_intercept = !fe_terms.iter().any(|fe| fe.include_intercept)`).
  - `i(factor_var, [var], [ref=...], [keep=...], [drop=...])`: treatment/indicator interaction omitting `ref` (if supplied), emitting `factor_var::<lvl>` or `factor_var::<lvl>:var`, with exact `so-autodiff::Dual` differentiation wrt continuous `var` in `FormulaEncoding::transform_dual_wrt`.
  - `sunab(cohort, period, [ref_p = -1], [ref_c = ...], [att = false])`:
    - **Never-treated disambiguation:** Units with `cohort == ref_c` (when `ref_c` is specified) or `cohort < min(period)` or `cohort > max(period)` are never-treated controls; if `cohort == min(period)` without explicit `ref_c = Some(min(period))`, return `SoError::InvalidInput`. If no never-treated units exist, drop $t \ge g_{\max}$ and use $g_{\max}$ pre-adoption as control.
    - **Observed-cell-only 2-stage IW aggregation:** Materialize indicators only for observed active $(g, e)$ cells with $e \notin \mathcal{E}_{\text{ref}}$, fit `FeOlsModel` alongside any controls, and apply sparse active-weighted cohort-share matrix $M_{\text{IW}}$ ($\hat{\beta}_{\text{IW}} = M_{\text{IW}} \hat{\beta}_1$, $\hat{V}_{\text{IW}} = M_{\text{IW}} \hat{V}_1 M_{\text{IW}}^\top$, stored on `FeOlsFit` for refit-free `.with_vcov()`).
- **Multi-estimation (`Formula::parse_multi` $\to$ `MultiFormula` &amp; `FixestMulti<F: TabularFit>`):**
  - **LHS:** `y1 + y2 ~ ...`, `c(y1, y2) ~ ...`, or `sw(y1, y2) ~ ...` (`I(y1 + y2) ~ ...` remains scalar arithmetic sum).
  - **Stepwise RHS &amp; FE:** `sw(a, b)` $\to [a, b]$; `sw0(a, b)` $\to [\emptyset, a, b]$; `csw(a, b)` $\to [a, a + b]$; `csw0(a, b)` $\to [\emptyset, a, a + b]$. At most 1 stepwise macro in main RHS and 1 in `|` FE (`SoError::FormulaError` if nested or duplicated). Empty FE branch $\emptyset$ enables `has_intercept = true` unless `0 +`/`- 1` is explicit.
  - **Sample splits:** `split = Some(col)` (each sorted non-missing level of `col`) and `fsplit = Some(col)` (`"Full sample"` plus each sorted level).
  - **Cartesian order &amp; exact `kept_rows`-bucketed shared demeaning:** Expand in `(split) × (fe_branch) × (lhs) × (rhs_branch)` order. Within each `(split, fe_branch, exact_kept_rows_mask)` bucket on `FeOlsModel`, prepare `HdfeResult` once and batch-demean the deduplicated union of outcome and regressor columns in a single `hdfe.demean_slices` call, guaranteeing bit-identity with standalone `fit_formula` even under `MissingPolicy::Omit` with ragged per-column `NaN`s.
  - `FixestMulti<F: TabularFit>` exposes `.to_model_table() -> SoResult<ModelTable>` and `.etable(TableFormat) -> SoResult<String>` directly into [ADR-006](ADR-006-post-estimation-and-model-tables.md) `so-core::table`.

#### 3.2 Randomization Inference (`crates/so-panel/src/ritest.rs`)

- **Hypothesis &amp; permutation schemes:** Test $H_0: \beta_d = \beta_{d,0}$ (default `0.0`) with `B >= 19` permutations via `SoRng::seed(seed)` under `RiPermutationScheme::{Unrestricted, WithinStrata { strata }, Cluster { clusters }, WithinStrataAndCluster { strata, clusters }}`.
  - **Mandatory guards:** Refuse compressed `Weights::Frequency` (`SoError::UnsupportedOperation`); refuse `Cluster` permutation when target $d$ is not constant within every active cluster (`SoError::InvalidInput`); refuse `WithinStrata` when $d$ has zero within-stratum variation across all strata (`SoError::InvalidInput`).
- **Fast $O(B \cdot n_{\text{act}})$ FWL residualized-regressor engine:**
  - Precompute once: weighted QR orthonormal basis $Q_{-d}$ of $\tilde{X}_{-d}$ and null residualized outcome $e_y = M_{[X_{-d}, D_{\text{fe}}], W}(y - \beta_{d,0} d)$.
  - For deterministic `1T == 4T` Rayon batches of permuted vectors $d^{(b)}$: demean through `hdfe.for_each_demeaned_slice` (`0` HDFE passes when `Uniform` + 1-way `WithinStrata == fe_0`) and project out $Q_{-d}$ to obtain $e_d^{(b)} = M_{[X_{-d}, D_{\text{fe}}], W} d^{(b)}$.
  - Evaluate $\hat{\beta}_d^{(b)} - \beta_{d,0} = \frac{(e_d^{(b)})^\top W e_y}{(e_d^{(b)})^\top W e_d^{(b)}}$ (`RiStatKind::Coef`, `randomization-c`) or studentized 1D sandwich/cluster $t$-stat using $u^{(b)} = e_y - (\hat{\beta}_d^{(b)} - \beta_{d,0}) e_d^{(b)}$ (`RiStatKind::TStat`, `randomization-t`). Skip/record degenerate draws with $(e_d^{(b)})^\top W e_d^{(b)} \le 10^{-24} \|d\|_W^2$ (`B_valid == 0` $\to$ `SoError::SingularMatrix`).
  - **Tie-safe finite-sample $p$-value:** With $\tau_{\text{tie}} = 64 \varepsilon_{\text{mach}} \max(|T_{\text{obs}}|, 1.0)$, $c = \sum_{b=1}^{B_{\text{valid}}} \mathbf{1}\{|T_b| \ge |T_{\text{obs}}| - \tau_{\text{tie}}\}$, $\hat{p} = \frac{1 + c}{B_{\text{valid}} + 1}$, $\mathrm{SE}_{\text{MC}}(\hat{p}) = \sqrt{\hat{p}(1 - \hat{p}) / (B_{\text{valid}} + 1)}$, and $(1 - \alpha)$ CI.

---

### 4. Engineering Decision Record (Shared Abstraction Governance)

| # | Question | Decision |
| :---: | :--- | :--- |
| 1 | Concrete user operation difficult or wrong today? | Callers cannot fit HDFE Poisson/PPML, Logit/Probit, or NB2 models without dense $N \times K_{\text{fe}}$ dummy expansion ($O(N K_{\text{fe}}^2)$); `HdfeSpec::prepare` performs $O(N^2 G)$ worst-case singleton cascades and lacks continuous varying slopes `fe[z]`; `FeOlsModel`/`IvModel` silently accepted `HC2`/`HC3`/`HC4` under absorbed FEs using biased demeaned leverage $\tilde{h}_{ii} < h_{ii}^{\text{full}}$; multi-model `sw`/`csw`/`sunab` tables and `ritest` require manual user loops and redundant HDFE demeaning. |
| 2 | Simplest solution using current code? | Zero new crates and zero new external dependencies: upgrade `so-linalg::hdfe` in-place (2-core XOR peeling, `demean_active_with_weights`, `HdfeSlopeSpec`), reuse `so-reg::{GlmFamily, GlmLink}` + shared NB2 cancellation-free helpers in `so-panel::feglm`, add `parse_multi`/`i()`/`sunab()` to `so-formula`, and connect `FixestMulti<F: TabularFit>` directly to `so-core::table::ModelTable`. |
| 3 | What work or code disappears for the caller? | Eliminates manual dummy expansion, manual zero-outcome separation filtering, repeated HDFE demeaning across multi-LHS/`sw`/`csw` specs, custom cohort-share `sunab` Delta-method aggregation, and slow $O(B N p^2)$ full-refit permutation loops. |
| 4 | Immediate consumers sharing the implementation? | `so-linalg::hdfe` (`FeOlsModel`, `IvModel`, `BorusyakImputation`, `FeGlmModel`, `FePoissonModel`, `FeNegBinModel`, `ritest`), `so-formula` + `so-core::table` (`FixestMulti`, `etable`), `so-infer::post` (`TabularFit`, `DifferentiablePredictor`), `statoxide`, `so-py`, and companion `r-statoxide`. |
| 5 | Time, memory, and maintenance costs? | Pre-measurement estimate: 2-core XOR peeling runs in $O(N G + \sum_g K_g)$ time and $16 \sum_g K_g$ bytes (zero CSR adjacency graph); HDFE-IRLS runs in $T_{\text{irls}}$ weighted $(p + 1)$-column CG projections with $O(N p + \sum_g K_g)$ memory; `ritest` runs in $O(B N)$ after 1 setup QR. Measured `1T`/`4T` and `RowMajor`/`ColMajor` timings are recorded in `crates/so-bench/src/suites/linalg.rs` and `benches/bench_wave_a3.py` as slices land. |
| 6 | Independent CI reference, invariant, and failure cases? | Live `pyfixest`, `statsmodels.GLM`, and R `MASS::glm.nb` + `sandwich::vcovHC` (`fixest` when available), plus the 15-digit offline fixtures (§5.1), 4 invariance tests, and 8 negative/refusal tests (§5.2). |
| 7 | How can implementation evolve without caller migration? | Inner HDFE linear solvers (CG vs LSMR/preconditioned CG), CGZ ReLU batching, and `FixestMulti` demeaning-cache bucketing stay private behind `HdfeSpec`, `FeGlmConfig`, and `FixestMulti`. |

---

### 5. Reference Fixtures, Tolerances &amp; Mandatory Verification Suite

#### 5.1 Compact 15-Digit Reference Fixtures

1. **Fixture A — 2-Way PPML + Separation (`N = 14`, `4 firms × 3 years`, firm 3 all-zero separated $\to n_{\text{act}} = 12, K_{\text{fe}} = 5, \text{df}_{\text{resid}} = 5$):**
   - `firm = [0,0,0, 1,1,1, 2,2,2, 0,1,2, 3,3]`, `year = [0,1,2, 0,1,2, 0,1,2, 0,1,2, 0,1]`
   - `x1 = [0.5,-0.2,1.1,-0.7,0.4,0.9,1.3,-0.5,0.2,-0.1,0.8,-0.4, 2.0,-1.5]`
   - `x2 = [1.0,0.3,-0.5,0.2,1.4,-0.8,-0.3,0.7,1.2,0.6,-0.9,0.5, 0.5,0.5]`
   - `y  = [2,1,5, 0,3,4, 6,1,2, 1,2,3, 0,0]`
   - Tolerance (`rtol = 1e-10, atol = 1e-11`): `n_separated_dropped = 2` (`separated_rows = [12, 13]`), $\hat{\beta} = [1.099729028611996,\; 0.142066513255790]$, `deviance = 2.961170632661381`, `ll = -16.594861944220007`, `se_homoskedastic = [0.454007463739631, 0.324879659546578]`, `se_hc0 = [0.279327255123001, 0.176908398240350]`, `se_hc1 = [0.432731921524677, 0.274065311861720]`, `se_crv1_firm = [0.495013068282381, 0.382514609565597]`.
2. **Fixture B — 2-Way Logit, Probit, NB2 &amp; Varying Slopes (`N = 24`, `firm = repeat(0..4, 6)`, `year = tile(0..6, 4)`):**
   - `x1 = [0.8,-0.5,1.2,-0.3,0.4,-0.9, -1.1,0.6,-0.2,0.9,0.3,-0.4, 0.5,1.3,-0.8,0.1,-0.6,0.7, -0.4,0.2,0.7,-1.0,1.1,-0.3]`
   - `x2 = [-0.3,0.9,0.2,-0.7,1.0,-0.4, 0.6,-0.4,1.1,-0.5,0.1,0.8, -0.9,0.4,0.8,-0.2,0.5,-0.6, 1.2,-0.6,-0.1,0.7,-0.8,0.3]`
   - `y_bin = [1,0,1,1,0,0, 0,1,1,0,1,0, 1,1,0,0,1,0, 0,0,1,1,1,0]` (`year == 5` all-zero separated $\to n_{\text{act}} = 20$):
     - **Logit (`rtol = 1e-9`):** $\hat{\beta} = [0.591559787515954, -1.203596266872954]$, `dev = 21.764374818806680`, `ll = -10.882187409403340`, `se_iid = [0.932526318662671, 1.065991650073793]`, `se_hc0 = [0.918774564250271, 1.096911472066094]`, `se_crv1_firm = [0.827325607009339, 1.626783327133961]`.
     - **Probit (`rtol = 1e-9`):** $\hat{\beta} = [0.360418746305325, -0.738182686298960]$, `dev = 21.657121962880620`, `ll = -10.828560981440312`, `se_hc0 (EIM, R sandwich) = [0.562618318272313, 0.646499984422225]`, `se_crv1_firm = [0.531822737031876, 0.938136963708398]`.
   - `y_nb = [14,0,28,9,1,0, 0,19,1,2,22,0, 8,35,0,0,11,1, 1,0,25,6,17,0]` (`FeNegBinModel` vs R `MASS::glm.nb`, `rtol = 1e-7`):
     - $\hat{\beta} = [1.285136474369478, -0.422790923182396]$, $\hat{\theta} = 0.878890913864794$ ($\hat{\alpha} = 1.137797631338168$), `ll = -61.658485595860576`, `se_iid = [0.487582863687971, 0.532925998636098]`.
   - **Varying slopes (`z = [1.0,-0.5,0.8,-1.2,0.4,-0.3, -0.7,1.3,0.2,-0.9,0.6,0.5, 0.5,-1.1,1.4,-0.3,0.2,-0.8, 0,0,0,0,0,0]`, firm 3 all-zero; `rtol = 1e-11`):**
     - `y_nb ~ x1 + x2 | firm[z]`: `absorbed_dof = 7` (`df_resid = 15`), $\hat{\beta} = [10.316630276002010, 2.342393930585009]$, `se_iid = [4.172108252349777, 3.759027335446767]`.
     - `y_nb ~ x1 | firm[year_num] + year`: `absorbed_dof = 12` (`df_resid = 11`), `se_iid(x1) = 3.296673374770370`.
3. **Fixture C — `sunab` (`N = 30`, `6 units × 5 periods`, cohorts `[0,0,2,2,3,3]`, `ref_p = -1, ref_c = 0`, `CRV1` by `unit`, `rtol = 1e-11`):**
   - `y_sa = [1.0,1.5,2.1,2.4,3.0, 0.8,1.2,1.9,2.5,2.8, 1.2,1.6,4.2,5.1,5.9, 0.9,1.4,3.8,4.7,5.4, 1.1,1.7,2.2,5.3,6.2, 1.3,1.5,2.4,5.0,6.0]`
   - Event times `[-3, -2, 0, 1, 2]`: `est = [0.0, -0.025, 2.125, 2.6, 2.6]`, `se = [0.0, 0.104283268073071, 0.169666628144377, 0.151754445617602, 0.159963231069260]`.

#### 5.2 Mandatory Invariance &amp; Negative/Refusal Tests

- **Invariances:**
  - **I1 (`Analytic`/`Sampling` scale invariance):** Scaling $w \mapsto 8.0 w$ (0-ULP) and $w \mapsto 7.5 w$ ($\le 10^{-12}$) leaves $(\hat{\beta}, \hat{V}_{\text{sandwich}}, \hat{\mu}, R^2_{\text{within}})$ invariant across `FePoissonModel`, `FeGlmModel`, `FeNegBinModel` (with `theta_std_error == None`), and `ritest`.
  - **I2 (`Frequency` exact row-replication identity):** Fitting `FePoissonModel`, `FeGlmModel(Logit)`, `FeNegBinModel`, and `FeOlsModel` (`firm[z]`) with integer `Weights::Frequency` (including `w_i = 0` dead rows) matches the physically expanded unit-row dataset across `coefficients`, `std_errors` (`Homoskedastic`, `HC0`, `HC1`, `Clustered`), `log_likelihood`, `deviance`, `n_singletons_dropped`, and `absorbed_dof` to $\le 10^{-12}$.
  - **I3 (FE-shift &amp; varying-slope scale equivariance):** Adding arbitrary group shifts $X_j \mapsto X_j + D \gamma + D_z \delta$ leaves `FeOlsModel` $\hat{\beta}$ invariant ($\le 10^{-11}$); rescaling slope variable $z \mapsto 10^{\pm 140} z$ in `firm[z]` leaves demeaned residuals, `absorbed_dof`, and $\hat{\beta}$ invariant ($\le 10^{-10}$).
  - **I4 (`FixestMulti` vs standalone bit-identity):** Every model in `FixestMulti` (`y1 + y2 ~ x1 + sw0(x2, x3) | csw0(f1, f2)` with `fsplit`, under both `Raise` and `Omit` with ragged per-column `NaN`s) matches standalone fits to $< 10^{-14}$; `1T == 4T` Rayon bit-identity on XOR peeling, `FixestMulti`, and `ritest`.
- **Negative / refusal tests:**
  - **N1:** `FeOlsModel` / `IvModel` / `FeGlmModel` / `FePoissonModel` / `FeNegBinModel` (and `.with_vcov()`) with `absorbed_dof > 0` + `HC2`/`HC3`/`HC4` $\to$ `SoError::UnsupportedOperation`.
  - **N2:** CGZ continuous-separator dataset `df_cgz` (`z = [0..0, 1, 1], y = [>0, 0, 0]`) $\to$ CGZ `FeAndReLu` drops the 2 separated rows and marks `z` aliased instead of diverging.
  - **N3:** Slope-separated binary `FeGlmModel(Binomial, Logit)` (no FE separation, linear predictor separates $y \in \{0, 1\}$) $\to$ `SoError::NumericalInstability`.
  - **N4:** Equidispersed/underdispersed count data ($S_0 \le 0$) in `FeNegBinModel` $\to$ `poisson_boundary == true`, `theta == inf`, `theta_std_error == None` (zero `NaN`s).
  - **N5:** `Weights::Sampling + Homoskedastic` and `Weights::Analytic + FePoissonModel/FeNegBinModel/Binomial + Homoskedastic` $\to$ `SoError::InvalidInput`.
  - **N6:** `ritest` with `Cluster` permutation on within-cluster-varying $d$, or `ritest` with `Weights::Frequency` $\to$ `SoError::InvalidInput` / `SoError::UnsupportedOperation`.
  - **N7:** `sunab(cohort, period)` where `cohort == min(period)` without explicit `ref_c` $\to$ `SoError::InvalidInput`; nested `sw(a, sw(b, c))` $\to$ `SoError::FormulaError`.
  - **N8:** Any `±Inf` in `y`, `X`, `z_slope`, `offset`, or `weights` under `MissingPolicy::Omit` $\to$ `SoError::NonFiniteInput`; `MissingPolicy::Propagate` $\to$ `SoError::InvalidInput`.

---

## Alternatives Considered &amp; Rejected

1. **CSR adjacency-list 2-core peeling:** Rejected because storing CSR edges requires $O(N G)$ extra edge memory and sorting/counting passes; the `(rem_count: u64, xor_row: usize)` XOR peeling algorithm achieves the exact same $O(N G + \sum_g K_g)$ time with zero adjacency lists while unifying `Weights::Frequency` multiplicity.
2. **External LP solver dependency for CGZ separation detection:** Rejected because Correia, Guimarães &amp; Zylkin's (2020) iterative ReLU linear-cone projection requires zero external LP crates and reuses `so-linalg`'s existing weighted HDFE + QR solvers.
3. **Keeping demeaned-leverage `HC2`/`HC3`/`HC4` under absorbed fixed effects:** Rejected because omitting $(P_{D, W})_{ii}$ produces up to $4\times$ understated `HC3` variance on short panels, violating StatOxide's strict numerical/statistical honesty policy.
4. **Re-preparing `HdfeSpec` on every IRLS iteration:** Rejected because re-hashing group IDs and re-peeling singletons inside every IRLS step wastes $O(N G)$ work per iteration; `HdfeResult::demean_active_with_weights` updates weights in-place on the already-compacted active graph.

## Consequences

- `so-linalg::hdfe` gains linear-time 2-core XOR peeling, in-place active weight updating, and continuous varying slopes (`HdfeSlopeSpec`) with exact DoF accounting while keeping plain intercept-only HDFE paths zero-overhead.
- Callers previously passing `HC2`/`HC3`/`HC4` with absorbed fixed effects (`absorbed_dof > 0`) now receive an explicit `SoError::UnsupportedOperation` error explaining the leverage bias and directing them to `HC0`, `HC1`, or `Clustered` covariance; unabsorbed (`absorbed_dof == 0`) calls continue to support `HC2`/`HC3`/`HC4`.
- All additions remain within existing crates (`so-linalg`, `so-formula`, `so-reg`, `so-panel`, `statoxide`, `so-py`, `so-bench`) with zero new workspace crates or external dependencies, preserving the acyclic topology in [tools/policy.toml](../../../tools/policy.toml).

## Implementation &amp; Wave Impact

1. **Slice `A3a` — `ADR-007` + `so-linalg::hdfe` Upgrades + Absorbed-FE `HC2`/`HC3`/`HC4` Refusal:**
   - Land `ADR-007`, unified `(rem_count: u64, xor_row: usize)` $O(N G + \sum_g K_g)$ 2-core XOR peeling, `HdfeResult::demean_active_with_weights` zero-rehash weight updater, continuous varying slopes (`HdfeSlopeSpec` + exact all-zero and cross-FE collinearity DoF counting), absorbed-FE `HC2`/`HC3`/`HC4` refusal in `so-panel`, Grunfeld oracle migration, and Layer-1 HDFE peeling/varying-slope benchmarks in `crates/so-bench/src/suites/linalg.rs`.
2. **Slice `A3b` — HDFE GLM / PPML / NegBin (`crates/so-panel/src/feglm.rs`) + CGZ Separation + Surfaces &amp; Rivals:**
   - Expose shared NB2 cancellation-free helper from `so-reg`; implement `FeGlmModel`, `FePoissonModel`, `FeNegBinModel` + 2-stage CGZ (`FeAndReLu`) separation detector + `TabularFit` / `DifferentiablePredictor`; wire `statoxide`, `so-py` (`fit_fe_glm`, `fit_fe_poisson`, `fit_fe_negbin`), companion `r-statoxide`, 15-digit external oracles, and Layer-1/Layer-2 `pyfixest` rival benchmarks.
3. **Slice `A3c` — Multi-Estimation Grammar (`so-formula` + `FixestMulti`) + `sunab`/`i()` + `ritest` + Surfaces:**
   - Land `FixedEffectTerm` varying-slope parsing (`fe[z]`, `fe[[z]]`, `fe1^fe2`), `i()`, `sunab()`, `Formula::parse_multi` (`sw`/`sw0`/`csw`/`csw0`, multi-LHS), `FixestMulti` (`kept_rows`-bucketed union demeaning + `.etable()`), and `ritest` (`SoRng` + $O(B N)$ FWL residualized engine) across Rust, `so-py`, and companion `r-statoxide` with full 6-gate verification.

---

[Architecture Decision Records](README.md) &bull; [Architecture Overview](../architecture/overview.md)
