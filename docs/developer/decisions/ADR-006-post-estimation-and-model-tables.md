# ADR-006 · Post-Estimation Inference (`so-infer::post`) &amp; Multi-Model Tables (`so-core::table`)

**Status:** Accepted (Wave A2)

## Context

Prior to Wave A2, StatOxide offered single-model summaries (`SummaryTable`) and raw design-column marginal effects on `GlmFit` (`GlmFit::average_marginal_effects`, `GlmFit::marginal_effects_at_means`), but lacked:

1. **Formula-aware, model-agnostic post-estimation** across regression, panel, and survival estimators (`predictions`, `comparisons`, `slopes`, `hypotheses` with TOST equivalence, and counterfactual `datagrid` construction). Raw design-column marginal effects ignore formula-level interactions (`x:z`, `x:cat`), nonlinear inline expressions (`I(x^2)`, `log(x)`), polynomials (`poly(x, d)`), splines (`bs`, `ns`), standardization (`scale(x)`), and offsets (`offset(...)`), while `GlmLink::inv_link` clamps probabilities to `[1e-15, 1 - 1e-15]` for IRLS numerical stability—creating artificial derivative kinks in extreme tails.
2. **Exact automatic differentiation for post-estimation Jacobians.** External post-estimation ecosystems (`marginaleffects`, `statsmodels`) rely on step-size-sensitive finite-difference Jacobians, which lose precision on extreme covariate scales and fail silently at non-differentiable kinks. StatOxide already provides exact `Dual` and `HyperDual` arithmetic in `so-autodiff` and composable influence-function / resampling / posterior inference in `so-infer`.
3. **Multi-model publication tables (`etable`).** Callers comparing nested specifications, fixed-effects structures, or alternative covariance estimators across models had no canonical parameter-alignment engine or deterministic, properly escaped renderers for console, Markdown, LaTeX (`booktabs`), HTML, and Typst.

## Decision

### 1. Exact Mathematical Formulation (`so-infer::post`)

#### 1.1 Evaluation Domain, Predictor-Only Formula Encoding &amp; ADR-005 Weighted Averaging

Let a full-rank fitted model carry parameter estimate $\hat{\theta} \in \mathbb{R}^p$, canonical parameter names $(\texttt{name}_1, \dots, \texttt{name}_p)$, symmetric positive-semidefinite covariance $\hat{V}_\theta \in \mathbb{R}^{p \times p}$ with active `VcovKind`, `WeightKind`, optional finite-sample degrees of freedom $\nu$, and scalar prediction map $f(\theta; x_i, o_i)$ on `PredictScale` $\in \{\texttt{Response}\text{ (default)}, \texttt{Link}\}$.

1. **Predictor-only out-of-sample encoding:**
   - When evaluating `newdata` or a `datagrid` through a fitted `FormulaEncoding`, clone a **predictor-only** encoding (`lhs = None`, `fe_specs = []`, `iv_instruments = None`, `random_effects = []`, `iv_endog = None` except on `IvFit`, and `offsets = []` if an explicit offset override is supplied).
   - Default to `MissingPolicy::Raise` on explicit `newdata` and `datagrid` (`MissingPolicy::Omit` is allowed only when explicitly requested; `MissingPolicy::Propagate` is rejected with `SoError::InvalidInput`). Unreferenced `y`, fixed-effect, or excluded-instrument columns in `newdata` never drop rows or fail on unseen FE levels.
   - Any `±Inf` in any referenced input column, `datagrid` override, or `Weights` slice **unconditionally** fails with `SoError::NonFiniteInput` under all `MissingPolicy` modes ([ADR-005](ADR-005-typed-weights-and-missing-policy.md)).
2. **ADR-005 active set &amp; power-of-two equilibrated group weights (dead-row exclusion):**
   - Let $\mathcal{R} \subseteq \{0, \dots, n_{\text{raw}} - 1\}$ ($n_{\text{ret}} = |\mathcal{R}| \ge 1$) be the listwise-retained rows and slice weights via `Weights::select_rows(&kept_rows)`.
   - Define the strictly positive active set $\mathcal{A} = \{i \in \{0, \dots, n_{\text{ret}} - 1\} : w_i > 0\}$ ($n_{\text{act}} = |\mathcal{A}| \ge 1$). **Dead rows ($w_i = 0$) are strictly excluded** from all `avg_*` aggregations, `by`-group partitions, `datagrid` summaries, and `avg_*` zero-denominator domain checks, guaranteeing 0-ULP zero-weight padding invariance.
   - For overall active set $G = \mathcal{A}$ (`by = None`) or deterministic lexicographically sorted active subgroup $G_b = \{i \in \mathcal{A} : \text{group}(i) = b\}$ (`by = Some(cols)`), define power-of-two equilibrated normalized weights ($e_G = \lfloor \log_2 \max_{r \in G} w_r \rfloor$, $w_i^{\text{eq}} = 2^{-e_G} w_i$):
     $$\tilde{w}_{i, G} = \frac{w_i^{\text{eq}}}{\sum_{r \in G} w_r^{\text{eq}}}, \qquad \sum_{i \in G} \tilde{w}_{i, G} = 1.$$
     Under `Uniform`, $\tilde{w}_{i,G} = 1 / |G|$; under `Frequency`, $\tilde{w}_{i,G} = w_i / N_{f,G}$ (exact integer row-replication identity); under `Analytic` and `Sampling`, $\tilde{w}_{i,G} = w_i / W_{1,G}$ (Hájek weighted mean, 0-ULP invariant under $w \mapsto 2^k w$ and $\le 10^{-13}$ under $w \mapsto c w$, $c > 0$).
3. **`datagrid` construction (`GridMode`):**
   - **`GridMode::MeanOrMode` (default):** Cartesian product of user-overridden columns (preserving user order); unspecified numeric columns (`F64`, and numeric regressor `I64` promoted to `OwnedColumn::F64`) are held at their active weighted mean $\bar{x}_j = \sum_{i \in \mathcal{A}} \tilde{w}_{i,\mathcal{A}} x_{ij}$, while categorical/group `I64`, `Bool`, and `Categorical` columns take the active weighted mode with deterministic tie-breaking by smallest integer / `false` / first dictionary level.
   - **`GridMode::Balanced`:** Cartesian product across all categorical/boolean predictors' observed levels plus user overrides, holding remaining continuous numeric predictors at their active weighted means.
   - **`GridMode::Counterfactual`:** Kronecker replication of the retained observed sample ($n_{\text{ret}} \times |\text{grid}|$ rows), overriding only the grid-specified columns per combination while preserving each unit's empirical joint distribution of remaining covariates and carrying replicated observation weights.

#### 1.2 Estimands &amp; Exact Domain Guards (`predictions`, `comparisons`, `slopes`)

1. **Predictions (`predictions` / `avg_predictions`):**
   $$\psi_i^{\text{pred}}(\theta) = f(\theta; x_i, o_i), \qquad \bar{\psi}_G^{\text{pred}}(\theta) = \sum_{i \in G} \tilde{w}_{i,G} f(\theta; x_i, o_i).$$
   - **Unclamped inverse-link invariant (`GlmFit` / `BinaryChoiceFit`):** `GlmLink::inv_link` clamps probabilities to `[1e-15, 1 - 1e-15]` for IRLS working weights. `DifferentiablePredictor` must evaluate **exact unclamped** inverse links in `Dual` / `HyperDual` (`Dual::expit`, `Dual::norm_cdf`, `exp`, `-(-eta.exp()).exp_m1()`, `recip`, etc.) so extreme-tail predictions and derivatives have zero artificial clamp kink.
2. **Comparisons (`comparisons` / `avg_comparisons`):**
   For contrast pair $(x_{1i}, o_{1i})$ vs $(x_{0i}, o_{0i})$ (`VariableContrast`: `UnitStep` $x_i + 1$ vs $x_i$ default for numeric; `Delta(δ)` with $\delta \ne 0$; `Counterfactual { low, high }`; `Sd` $x_i + s_x / 2$ vs $x_i - s_x / 2$; `Iqr` $Q_{0.75}$ vs $Q_{0.25}$; `MinMax`; `FactorReference` default for `Categorical`/`Bool`; `FactorPairwise`; `FactorSequential`), let $p_{1i}(\theta) = f(\theta; x_{1i}, o_{1i})$ and $p_{0i}(\theta) = f(\theta; x_{0i}, o_{0i})$.
   Support both unit-average $\sum_{i \in G} \tilde{w}_{i,G} h(p_{1i}, p_{0i})$ and marginal-of-averages (`*Avg`, epidemiological g-computation) $h(\bar{p}_{1,G}, \bar{p}_{0,G})$, evaluated via `so_autodiff::Dual`:
   - `Difference`: $p_1 - p_0$ (domain $\mathbb{R}^2$; unit-average $\equiv$ marginal).
   - `Ratio` / `RatioAvg`: $p_1 / p_0$ — refuse $p_0 == 0.0$ with `SoError::InvalidInput` (non-finite quotient $\to$ `SoError::NumericalInstability`).
   - `LnRatio` / `LnRatioAvg`: $\ln(p_1 / p_0)$ (evaluated cancellation-free via `((p1 - p0) / p0).ln_1p()` when $|p_1 - p_0| < 0.5 p_0$) — refuse $p_1 \le 0$ or $p_0 \le 0$ with `SoError::InvalidInput`.
   - `Lift` / `LiftAvg`: $(p_1 - p_0) / p_0$ — refuse $p_0 == 0.0$ with `SoError::InvalidInput`.
   - `OddsRatio` / `OddsRatioAvg`: $\exp(\operatorname{logit}(p_1) - \operatorname{logit}(p_0))$ and `LnOddsRatio` / `LnOddsRatioAvg`: $\operatorname{logit}(p_1) - \operatorname{logit}(p_0)$ — refuse $p_1 \notin (0, 1)$ or $p_0 \notin (0, 1)$ strictly with `SoError::InvalidInput`.
   - `Custom`: `Arc<dyn Fn(Dual, Dual) -> SoResult<Dual> + Send + Sync>` in Rust (and AST expression over `p1, p0` on language surfaces), rejecting non-finite `val` or `deriv`.
3. **Slopes &amp; elasticities (`slopes` / `avg_slopes`):**
   Strictly defined for continuous numeric variables (`Categorical`, `Bool`, and `FormulaEncoding::categorical_levels` variables are refused with `SoError::InvalidInput` directing callers to `comparisons()`, with zero silent method switching). Let $y_i(\theta) = f(\theta; x_i, o_i)$ and $s_{ik}(\theta) = \partial f(\theta; x_i, o_i) / \partial x_{ik}$:
   - **`DyDx`:** $\psi_{ik} = s_{ik}$, $\nabla_\theta \psi_{ik} = \nabla_\theta s_{ik}$ (domain: smooth $f$ at $x_i$).
   - **`DyEx` ($\partial y / \partial \ln |x|$):** $\psi_{ik} = x_{ik} s_{ik}$, $\nabla_\theta \psi_{ik} = x_{ik} \nabla_\theta s_{ik}$ — refuse $x_{ik} == 0.0$ on any evaluated row ($w_i > 0$ in `avg_slopes`) with `SoError::InvalidInput`.
   - **`EyDx` ($\partial \ln |y| / \partial x$):** $\psi_{ik} = s_{ik} / y_i$, $\nabla_\theta \psi_{ik} = (\nabla_\theta s_{ik} - \psi_{ik} \nabla_\theta y_i) / y_i$ — refuse $y_i(\hat{\theta}) == 0.0$ with `SoError::InvalidInput` (overflow $\to$ `SoError::NumericalInstability`).
   - **`EyEx` ($\partial \ln |y| / \partial \ln |x|$):** $\psi_{ik} = x_{ik} s_{ik} / y_i$, $\nabla_\theta \psi_{ik} = x_{ik} (\nabla_\theta s_{ik} - (s_{ik} / y_i) \nabla_\theta y_i) / y_i$ — refuse $x_{ik} == 0.0$ or $y_i(\hat{\theta}) == 0.0$ with `SoError::InvalidInput` (overflow $\to$ `SoError::NumericalInstability`).

#### 1.3 Exact `so-autodiff` Jacobians &amp; Single-Index $O(Np)$ Fast Path

- **Formula differentiation (`FormulaEncoding::transform_dual_wrt` in `so-formula`):** Seed target continuous variable `var_name` as `Dual::variable(x_{ik})` and all other numeric columns as `Dual::constant`, propagating exact `Dual` derivatives through `ArithExpr`, `Center`, `Scale` (including $-512$ exponent equilibration on extreme scales), `PolyState` (raw and Forsythe three-term orthogonal recurrence), `BSplineBasis` (exact de Boor derivative recurrence with interior-knot multiplicity kink guards), `NaturalSplineBasis` (interior projected B-spline derivative + boundary linear slope), multi-way interactions via the `Dual` product rule, and `offset(...)`. Emits `DualDesignEval { x, dx, col_names, offset, doffset, kept_rows }` in a single pass independent of $p$.
- **Single-index `HyperDual` fast path ($O(Np)$ time, $O(N)$ scratch, zero $N \times p$ Jacobian allocation):**
  For $\eta_i = \phi(x_i)^\top \beta + o_i$ and $\dot{\eta}_{ik} = \phi'_k(x_i)^\top \beta + o'_k(x_i)$, evaluate the model's unclamped link map on `HyperDual::new(eta_i, 1.0, 1.0, 0.0)` to obtain $(\mu_i, \mu'_i, \mu''_i)$ simultaneously. Then for `avg_slopes` (`DyDx`):
  $$J_{\beta, G} = \sum_{i \in G} \tilde{w}_{i,G} \bigl(\mu''_i \dot{\eta}_{ik} \phi(x_i)^\top + \mu'_i \phi'_k(x_i)^\top\bigr) = X_G^\top u + (dX_{k,G})^\top v$$
  where $u_i = \tilde{w}_{i,G} \mu''_i \dot{\eta}_{ik}$ and $v_i = \tilde{w}_{i,G} \mu'_i$—two `so-linalg` GEMVs with zero $N \times p$ Jacobian allocation.
- **Delta-method covariance:** $\hat{V}_{\text{post}} = J_\theta \hat{V}_\theta J_\theta^\top$ (symmetrized via `so_linalg::symmetrize`). Default reference law is `InferenceDist::Normal` ($z$-statistics and $\Phi^{-1}(1 - \alpha/2)$ CIs, matching R `marginaleffects`); opt-in `InferenceDist::StudentT(ν)` uses $t_\nu$ critical values.

#### 1.4 Composable `so-infer` Influence-Function, `UpstreamPullback` &amp; Three-Paradigm Coupling

For any `Sample`-backed `ComposablePostStage` (`OlsStage`, `LogitStage`, `PreparedFeOls`) with training `Rows` $F$ and unit parameter influence $\iota_r^{(\theta)} = \mathbf{1}\{r \in F\} \hat{\phi}_\theta(Z_r) / m_F$ ([ADR-003](ADR-003-composable-inference.md)):

1. **`VarianceScope::Conditional` (default — matches R `marginaleffects`, `statsmodels`, and Stata `margins` default):**
   Treats covariates $X_G$ as fixed design points. Pulls back $J_{\theta, G} \in \mathbb{R}^p$ into a root-aligned `so_infer::Estimate` with point value $\bar{\psi}_G(\hat{\theta})$ and signed unit contributions on root unit $r \in \{0, \dots, N_{\text{root}} - 1\}$:
   $$c_r^{\text{cond}} = J_{\theta, G} \, \iota_r^{(\theta)}.$$
   This preserves exact equivalence with delta-method `HC0`, `CR0`, `HAC`, and `DriscollKraay` covariances while enabling cross-model/cross-subset `Estimate` contrasts (`try_sub`, `try_div` with `DenominatorCheck`) and deduplicating `StageIdentity` in `EvidenceReport`.
2. **`VarianceScope::Unconditional` (opt-in — superpopulation expectation $\mathbb{E}_P[\psi(\theta_0; X) \mid X \in \mathcal{G}]$, matching Stata `vce(unconditional)`):**
   Requires evaluation rows $G$ to be observed `Rows` on the same root `Sample` (refuses synthetic `datagrid` with `SoError::InvalidInput`, and refuses compressed `Weights::Frequency` with `SoError::UnsupportedOperation` because compressed $w_i > 1$ rows would square $w_i^2$ in `HC0`). Reuses `so_infer::Estimate::weighted_mean` directly:
   $$c_r^{\text{uncond}} = J_{\theta, G} \, \iota_r^{(\theta)} + \sum_{i \in G : r(i) = r} \tilde{w}_{i,G}\bigl(\psi_i(\hat{\theta}) - \bar{\psi}_G(\hat{\theta})\bigr),$$
   composed as `emp_est.try_add_upstream(&stage.pullback_param_gradient(&J_G)?)?`. Under `Uniform` weights, the empirical term equals $\frac{1}{n_G}(\psi_i(\hat{\theta}) - \bar{\psi}_G(\hat{\theta}))$.
3. **Paired `ResamplingPlan` &amp; Bayesian `PosteriorDrawPlan`:**
   - Given `BootstrapJointEstimate` parameter draws $\theta^{*(b)}$ (and LOO/LOCO jackknife vectors $\theta^{(-u)}$) on a nominal `ResamplingPlan`, evaluate $\bar{\psi}_G(\theta^{*(b)})$ (fixed $X_G$ under `Conditional`, or plan-multiplicity weighted $\tilde{w}_i^{*(b)} \psi_i(\theta^{*(b)})$ under `Unconditional`) to emit `BootstrapEstimate` (exact paired BCa on `IidUnits`/`OneWayCluster`; automatic BCa refusal on `TimeBlock`/`PanelTimeBlock`).
   - Given $(C, D)$ parameter draws $\theta^{(c, d)}$ on a nominal `PosteriorDrawPlan`, evaluate $\bar{\psi}_G(\theta^{(c, d)})$ to emit `PosteriorEstimate` (split-$\hat{R}$, Bulk/Tail ESS, MCSE, ETI/HDI, `EvidenceReport`).

#### 1.5 Nonlinear `hypotheses()` Engine &amp; TOST Equivalence

- **Safe recursive-descent AST (max depth `64`, max tokens `4096`, zero `eval`/regex):**
  - Constraint syntax: `expr ( "=" expr )? EOF`. Discrepancy $r(\theta) = \text{lhs}(\theta) - \text{rhs}(\theta)$ (default `rhs = 0.0`).
  - Operator precedence: `+`/`-` $<$ `*`/`/` $<$ unary `+`/`-` $<$ right-associative `^` $<$ primary (`NUMBER`, `(Intercept)`, `(expr)`, `func(expr)`, bare `PARAM_IDENT` allowing `:` such as `treat:age`, or backticked `` `C(reg)[T.w]` ``).
  - Parameter resolution: exact match in `param_names` first; if unmatched, 1-based positional alias `b1..b{p}` maps to index `0..p-1`; `b0`, `b{>p}`, or unknown names return `SoError::InvalidInput` listing valid parameter names.
  - Smooth `Dual` unary catalog: `exp`, `expm1`, `log`/`ln` ($u > 0$), `log1p` ($u > -1$), `sqrt` ($u > 0$, or $u = 0$ with $\dot{u} = 0$), `expit`/`plogis`, `logit`/`qlogis` ($u \in (0, 1)$), `softplus`, `norm_cdf`/`pnorm`, `sin`, `cos`, `tan`, `tanh`, `atan`, `abs` (refused at $u == 0$ when $\nabla u \ne 0$). Discontinuous `sign`/`floor`/`ceil`/`round`/`trunc`/`ifelse` are refused unconditionally at parse time (`SoError::InvalidInput`).
- **Exact `Dual` Jacobian &amp; multivariate Wald test:**
  For $q \ge 1$ constraints $r(\hat{\theta}) \in \mathbb{R}^q$, evaluate $J_r \in \mathbb{R}^{q \times p}$ via $p$ forward `Dual` passes. Form $V_r = J_r \hat{V}_\theta J_r^\top$ and factor via equilibrated SPD Cholesky (`so_linalg::invert_symmetric_spd`). **If $\nabla r_k(\hat{\theta}) = 0$ or $\operatorname{rank}(V_r) < q$, return `SoError::SingularMatrix`** (never silently substitute a pseudoinverse).
  - Univariate row $k$: $z_k = r_k(\hat{\theta}) / \sqrt{(V_r)_{kk}}$ ($p = \operatorname{erfc}(|z_k| / \sqrt{2})$ or $2 S_{t_\nu}(|t_k|)$).
  - Joint test: $W = r(\hat{\theta})^\top V_r^{-1} r(\hat{\theta}) \sim \chi^2_q$ (or $F = W / q \sim F_{q, \nu}$ under `StudentT(ν)`).
- **Schuirmann TOST equivalence (`equivalence = (low, high)` with finite `low < high`):**
  $$t_{\text{inf}} = \frac{\hat{\delta} - \delta_{\text{low}}}{\mathrm{SE}}, \quad p_{\text{non\_inf}} = S_{\text{ref}}(t_{\text{inf}}), \qquad t_{\text{sup}} = \frac{\hat{\delta} - \delta_{\text{high}}}{\mathrm{SE}}, \quad p_{\text{non\_sup}} = S_{\text{ref}}(-t_{\text{sup}}), \qquad p_{\text{equiv}} = \max(p_{\text{non\_inf}}, p_{\text{non\_sup}}),$$
  computed strictly via tail-safe survival functions (`norm_sf` / `StudentT::sf`), never `1.0 - cdf`.

---

### 2. Narrow Caller-First Trait Architecture &amp; `ModelTable` (`etable`)

#### 2.1 Policy-Compliant Crate Placement

All additions preserve the strict acyclic `kernel` $\to$ `domain` $\to$ `surface` topology in [tools/policy.toml](../../../tools/policy.toml):

- **`so-core::table` (`TabularFit`, `ModelColumn`, `ModelTable`, `etable`):** Uses only `so-core` types (`CoefficientRow`, `FitDiagnostics`, `VcovKind`, `WeightKind`, `IndexMap`, `SoResult`), preserving `zero_workspace_deps = ["so-core", "so-special"]`, `#![forbid(unsafe_code)]`, and `no_build_rs`.
- **`so-formula` (`+ so-autodiff` kernel dependency):** Adds `DualDesignEval`, `FormulaEncoding::predictor_only`, and `FormulaEncoding::transform_dual_wrt` (`so-formula -> so-autodiff -> {so-core, so-special, so-linalg}`, 100% acyclic `kernel`).
- **`so-infer::post` (`+ indexmap, so-autodiff, so-dist, so-formula` kernel dependencies):** Owns `DifferentiablePredictor`, `ComposablePostStage`, `HypothesisTarget`, `predictions`, `comparisons`, `slopes`, `hypotheses`, and `datagrid` (topological order `so-core < so-special < so-linalg < so-optim < so-autodiff < so-dist < so-formula < so-infer`, 100% acyclic `kernel`, `#![forbid(unsafe_code)]`, `no_build_rs`).

#### 2.2 Minimal Narrow Traits &amp; `ModelTable` (`etable`) Specification

1. **`so_core::TabularFit`:**
   - `model_label(&self) -> String`
   - `outcome_name(&self) -> Option<String>` (default `None`)
   - `coefficient_rows(&self) -> Vec<CoefficientRow>`
   - `vcov_kind(&self) -> VcovKind`
   - `fit_diagnostics(&self) -> FitDiagnostics`
   - `absorbed_fixed_effects(&self) -> Vec<(String, usize)>` (default empty)
   - `extra_gof_metrics(&self) -> Vec<(String, f64)>` (default empty)
2. **`ModelTable` (`etable`) rules:**
   - Requires $M \ge 1$ models (`SoError::InvalidInput` on empty input). Aligns rows by canonical parameter name in deterministic first-seen order (`InterceptPosition::{First (default), Last, AsSeen}`), with `keep`, `drop`, and `rename` support.
   - Displays point estimates with configurable `StarPreset` (`RStats`: `*** 0.001, ** 0.01, * 0.05, . 0.10`; `Econometrics`: `*** 0.01, ** 0.05, * 0.10`; `None`) and explicit footer legend, plus sub-row `UncertaintyDisplay` (`StdError` `(se)` default, `Statistic` `[t]`, `ConfInt` `[lo, hi]`, `PValue` `(p=...)`).
   - Refit-free VCOV switching via `.with_vcov(...)` on domain fits (`LinearFit::with_vcov`, `GlmFit::with_vcov`, `FeOlsFit::with_vcov`) and `etable(..., vcov=...)` on Python/R surfaces.
   - Fixed-effects block (`Yes` / `No` or `Yes (G)` via `FixedEffectsDisplay`) plus canonical `FitDiagnostics` footer block (`Std. Errors`, `Observations`, `Effective N`, `Weights`, `R2`, `Adj. R2`, domain `extra_gof_metrics` such as `Within R2`, `Pseudo R2`, `First-Stage F`, `Concordance`, `Log-Likelihood`, `AIC`, `BIC`, and a `Converged` alert row whenever any model has `converged == false`).
   - **Five deterministic escaped renderers (`TableFormat`):**
     - `Console` (`Display`): Unicode-character-width (`chars().count()`) aligned columns with `=` and `-` rules.
     - `Markdown`: GFM pipe table escaping `\`, `|`, `` ` ``, `*` (in labels/notes), `_`, `<`, `>`, `[`, `]`, and whitespace control chars (`\n`, `\r`, `\t`).
     - `Latex`: `booktabs` (`\toprule` / `\midrule` / `\bottomrule`) escaping all 10 TeX specials (`\`, `&`, `%`, `$`, `#`, `_`, `{`, `}`, `~`, `^`) plus `[` / `]` (`{[}` / `{]}`) to prevent `\\[dimen]` injection.
     - `Html`: Semantic `<table>` escaping `&`, `<`, `>`, `"`, `'` (zero inline scripts, XSS-safe).
     - `Typst`: `#table(...)` escaping `\`, `#`, `*`, `_`, `` ` ``, `$`, `@`, `<`, `>`, `[`, `]`, `/`, `~` inside `[...]` content cells (preventing `//`/`/*` comments and non-breaking-space tilde corruption).
3. **`so_infer::post::DifferentiablePredictor` &amp; `ComposablePostStage`:**
   - `DifferentiablePredictor`: `param_names`, `params`, `vcov`, `vcov_kind`, `weight_kind`, `residual_df`, `is_full_rank`, `formula_encoding`, `eval_predictions_and_grad`, `eval_weighted_avg_prediction_and_grad` (defaulting to batch reduction, overridden by `SingleIndexPredictor` zero-alloc GEMV), and `eval_slopes_and_grad`. `PostResult` also implements `HypothesisTarget` so `hypotheses(&avg_preds, "b1 = b2")` works directly.
   - `ComposablePostStage: DifferentiablePredictor`: `stage_identity`, `training_rows`, and `pullback_param_gradient(&self, j_theta: &[f64]) -> SoResult<Estimate>`.

#### 2.3 Engineering Decision Record (Shared Abstraction Governance)

| # | Question | Decision |
| :---: | :--- | :--- |
| 1 | Concrete user operation difficult or wrong today? | Callers cannot run formula-aware counterfactual predictions, ratio/odds-ratio comparisons, interaction/spline-aware slopes/elasticities, nonlinear parameter Wald/TOST tests, or multi-model `etable` across Rust/Python/R; `GlmFit::average_marginal_effects` operates only on raw design columns $X_j$ with IRLS-clamped `1e-15` tails, while external tools rely on step-size-fragile finite-difference Jacobians. |
| 2 | Simplest solution using current code? | Zero new crates and zero new external dependencies: add `TabularFit` + `ModelTable` in `so-core::table`, `FormulaEncoding::transform_dual_wrt` in `so-formula`, and `so-infer::post` over `so-autodiff::{Dual, HyperDual}` + `so-infer::{Estimate, ResamplingPlan, PosteriorDrawPlan}`, delegating `GlmFit::{average_marginal_effects, marginal_effects_at_means}` to `so-infer::post`. |
| 3 | What work or code disappears for the caller? | Eliminates manual counterfactual table materialization, finite-difference step tuning, hand-derived interaction/spline/quotient Jacobians, stacked multi-stage M-estimation covariance code, custom LaTeX/Typst/Markdown table scripts, and duplicated GLM marginal-effect Jacobian loops in `so-reg`. |
| 4 | Immediate consumers sharing the implementation? | `so-reg` (`LinearFit`, `GlmFit`, `BinaryChoiceFit`, `OlsStage`, `LogitStage`), `so-panel` (`FeOlsFit`, `PreparedFeOls`, `IvFit`), `so-survival` (`CoxPhFit`), `so-bayes` (`PosteriorDrawPlan`), `statoxide`, `so-py` (`statoxide.post`, `etable`), companion `r-statoxide`, and planned Wave A3/Wave B models (`FeGlmModel`, `GAM`, `GLMM`, `SurveyDesign`). |
| 5 | Time, memory, and maintenance costs? | Pre-measurement estimate: single-index `avg_predictions`/`avg_slopes` execute in 2–4 BLAS-2 GEMVs plus one `Dual`/`HyperDual` vector pass = $O(Np)$ time and $O(N + p^2)$ scratch (~24–32 MiB at $N = 10^6, p = 20$, zero $N \times p$ Jacobian allocation); unit-level SEs stream in $\le 1024$-row L2 chunks; `hypotheses()` runs in $O(q p \lvert \text{AST} \rvert + q^3)$. Measured `1T`/`4T` and dual-layout timings are recorded in `so-bench` and `benches/bench_wave_a2.py` as slices land. |
| 6 | Independent CI reference, invariant, and failure cases? | Live `statsmodels` + R `stats`/`sandwich` + 50-digit analytical/mpmath references (plus optional R `marginaleffects`/`fixest::etable` parity scripts); covariate-scaling, ADR-005 weight-scaling/replication/zero-weight-padding, OLS unconditional-mean, and Schuirmann TOST invariances; 10 boundary/refusal categories (§3) and 8 mandatory negative tests (§4). |
| 7 | How can implementation evolve without caller migration? | Request builders, chunk sizes, and `PostResult` internals stay encapsulated; `DifferentiablePredictor` batch methods permit future batched/GPU backend acceleration without breaking public signatures. |

---

### 3. Explicit Failure &amp; Boundary Matrix

| Case | Trigger Condition | Required Behavior |
| :--- | :--- | :--- |
| **Non-finite data / weights** | Any `±Inf` in `newdata`, `datagrid`, or `Weights` (even under `MissingPolicy::Omit`); `NaN` under `MissingPolicy::Raise` (default on `newdata`/`datagrid`) | `Err(SoError::NonFiniteInput { name, index })` (`Propagate` $\to$ `Err(SoError::InvalidInput)`; all rows omitted $\to$ `Err(SoError::InsufficientObservations)`) |
| **Counterfactual transform domain escape** | Finite `x` or shifted `x + δ` triggers `log(<= 0)`, `sqrt(< 0)`, `1 / 0` in `FormulaEncoding` | `Err(SoError::InvalidInput)` / `Err(SoError::NonFiniteInput)` even under `Omit` |
| **Non-differentiable / discontinuous transforms** | `slopes()` on `Categorical`/`Bool`; `abs(u)` at $u = 0$ ($\dot{u} \ne 0$); `sqrt(u)` or $u^p$ ($p < 1$) at $u = 0$ ($\dot{u} \ne 0$); `bs(..., degree=1)` at interior knot (or knot multiplicity $\ge$ degree); `sign`/`floor`/`ceil`/`round`/`trunc`/`ifelse` in `hypotheses()` | `Err(SoError::InvalidInput)` naming transform, variable, and row/column |
| **Zero-denominator / log-domain elasticities** | Active row ($w_i > 0$ in `avg_*`, any retained row in unit `slopes`) has $x_{ik} == 0.0$ in `EyEx`/`DyEx`, or $\hat{y}_i == 0.0$ in `EyEx`/`EyDx` | `Err(SoError::InvalidInput)` (subnormal quotient overflow $\to$ `Err(SoError::NumericalInstability)`) |
| **Comparison transform domain violations** | $p_0 == 0$ in `Ratio`/`Lift`; $p_1 \le 0$ or $p_0 \le 0$ in `LnRatio`; $p_1 \notin (0, 1)$ or $p_0 \notin (0, 1)$ in `OddsRatio`/`LnOddsRatio` | `Err(SoError::InvalidInput)` (overflow $\to$ `Err(SoError::NumericalInstability)`) |
| **Singular Jacobian ($\nabla g(\hat{\theta}) = 0$)** | `"b1 - b1 = 0"`, `"b1^2 = 0"` at $\hat{b}_1 = 0$, or linearly dependent joint constraints ($\operatorname{rank}(J_g \hat{V}_\theta J_g^\top) < q$) | `Err(SoError::SingularMatrix)` (never pseudoinverse) |
| **Rank-deficient model / non-PSD VCOV** | `!model.is_full_rank()` ($\text{rank} < p$ aliased fit) or non-PSD / asymmetric / non-finite $\hat{V}_\theta$ | `Err(SoError::SingularMatrix)` / `Err(SoError::NonFiniteInput)` (never emit fake `SE = 0` on aliased terms) |
| **`Sampling` weights + classical VCOV** | `model.weight_kind() == WeightKind::Sampling && model.vcov_kind() == VcovKind::Homoskedastic` | `Err(SoError::InvalidInput)` (ADR-005 defense-in-depth) |
| **Absorbed FE level predictions &amp; `Unconditional` misuse** | `FeOlsFit` (`absorbed_dof > 0`) queried on `PredictScale::Response` `predictions()`; `VarianceScope::Unconditional` on synthetic `datagrid` or compressed `Weights::Frequency` | `FeOlsFit` `Response` &amp; `Frequency` $\to$ `Err(SoError::UnsupportedOperation)`; `datagrid + Unconditional` $\to$ `Err(SoError::InvalidInput)` |
| **`hypotheses()` parser / name / TOST errors** | Malformed syntax $\to$ `SoError::FormulaError`; unknown parameter / `b0` / `b{>p}` / div-by-zero / TOST `low >= high` $\to$ `SoError::InvalidInput` | Explicit 1-based column position or valid parameter list |

---

### 4. Reference Fixture, Tolerances &amp; Mandatory Verification Suite

#### 4.1 Compact 12-Row, 4-Cluster Reference Dataset

Cross-verified across Python `statsmodels` and R `stats` + `sandwich` to 15 significant digits:

```text
id      = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
cluster = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4,  4,  4]
treat   = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  1,  0]  (as f64)
x       = [1.0, 1.5, 2.0, 2.5, 1.2, 2.2, 3.0, 1.8, 2.8, 3.5, 1.4, 2.4]
y_lin   = [2.1, 4.3, 3.8, 7.2, 2.5, 6.1, 5.9, 5.0, 5.4, 9.8, 4.1, 4.7]
y_bin   = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
```

1. **OLS (`y_lin ~ treat * x + I(x^2)`, `VcovKind::HC0`) — tolerance `rtol = 1e-12, atol = 1e-13`:**
   - `avg_slopes(fit, "x", DyDx)`: `estimate = 2.298791471687860`, `se_cond_hc0 = 0.028037199540300`
   - `avg_comparisons(fit, "treat", Counterfactual { low: 0.0, high: 1.0 }, Difference)`: `estimate = 1.829727623385494`, `se_cond_hc0 = 0.044071581394128`
   - `avg_predictions_estimates(ols_stage, VarianceScope::Unconditional)` `HC0` SE: `0.574229556304213` (matches `so_stats::mean(y_lin)` `HC0` SE to `< 1e-15`).
2. **Binomial Logit GLM (`y_bin ~ treat * x`, IRLS `tol = 1e-14`, Classical Fisher `Homoskedastic` &amp; `CR0`) — tolerance `rtol = 1e-10, atol = 1e-11`:**
   - Fitted $\hat{\beta} = [-3.502661837386265,\; 1.454287081377016,\; 1.676034808409750,\; -0.321631582611338]$
   - `avg_predictions` (`Response`): `estimate = 0.583333333333333`, `se = 0.124820135653439`
   - `avg_comparisons("treat", 0 -> 1, Difference)`: `estimate = 0.156157702654830`, `se = 0.251178599998969`
   - `avg_comparisons("treat", 0 -> 1, RatioAvg)`: `estimate = 1.311441208467493`, `se = 0.586880577653774`
   - `avg_slopes("x", DyDx)`: `estimate = 0.282096909238735`, `se_fisher = 0.149336010838875`, `se_cr0_cond = 0.118725954870747`, `se_cr0_uncond = 0.111079859994642`
   - `avg_slopes("x", DyDx, by = "treat")`:
     - `treat = 0`: `estimate = 0.300954243555841`, `se = 0.117030383665519`
     - `treat = 1`: `estimate = 0.263239574921629`, `se = 0.274788765840555`
   - `avg_slopes("x", EyEx)`: `estimate = 1.104668804576920`, `se = 0.774365001647054`
   - `predictions` on `datagrid(MeanOrMode, treat = [0.0, 1.0])` ($\bar{x} = 2.1083333333333334$):
     - `row 0 (treat=0)`: `estimate = 0.507743934973756`, `se = 0.240964729467955`
     - `row 1 (treat=1)`: `estimate = 0.691503712734479`, `se = 0.211257583111077`
   - `hypotheses(glm_fit, ..., equivalence = (-3.5, 3.5))`:
     - `"treat + 2 * treat:x = 0"`: `est = 0.811023916154343`, `se = 1.359608389631176`, `z = 0.596512879987708`, `p = 0.550832652049839`, `p_equiv = 0.023978018692961`
     - `"exp(x) - 1 = 0"`: `est = 4.344322638644466`, `se = 7.597892332152955`, `z = 0.571779968539440`, `p = 0.567471049738452`, `p_equiv = 0.544241745436095`
     - `"treat / x = -1"`: `est = 1.867695034780853`, `se = 2.378378886198848`, `z = 0.785280699226953`, `p = 0.432289009509144`, `p_equiv = 0.246258855057184`
3. **External oracle commands:**
   - Python (`benches/.venv/bin/python`): `statsmodels.formula.api.{ols, glm}` (`get_margeff`, `get_prediction`, `t_test`, `wald_test`).
   - R (`Rscript`): `marginaleffects::{avg_predictions, avg_comparisons, avg_slopes, hypotheses, datagrid}` (`vcov = sandwich::vcovHC(..., "HC0")` / `~cluster`) and `fixest::etable(m1, m2, tex = TRUE)`.

#### 4.2 Mandatory Invariance &amp; Negative Tests

- **Invariances (`<= 1e-13`, `0` ULP on dyadic `8.0`):**
  - **I1 (Predictor scale equivariance):** Scaling $x \mapsto 8.0 x$ (and $7.5 x$) scales `avg_slopes("x", DyDx)` by $1 / 8.0$ ($1 / 7.5$) while keeping `EyEx`, `DyEx`, `avg_predictions`, and `Sd`/`Iqr`/`MinMax` `avg_comparisons` invariant.
  - **I2 (ADR-005 weight invariances):** `Analytic`/`Sampling` $w \mapsto 8.0 w$ (0-ULP) and $w \mapsto 10^{100} w$ invariance; `Frequency` exact integer row-replication identity; appending `w_i = 0` dead rows (even with $x_{ik} = 0$ on the dead row) leaves `avg_slopes(..., EyEx)` invariant.
  - **I3 (OLS unconditional mean identity):** On any OLS fit with an intercept over full training `Rows`, `avg_predictions_estimates(..., VarianceScope::Unconditional)` matches `so_stats::mean_estimate(y)` in point estimate, `HC0` SE, and `CR0` SE to `< 1e-13`.
  - **I4 (Schuirmann TOST identity):** Across $\alpha \in \{0.01, 0.05, 0.10\}$, $p_{\text{equiv}} < \alpha \iff \text{CI}_{1 - 2\alpha} \subset (\delta_{\text{low}}, \delta_{\text{high}})$.
- **Negative / refusal tests:**
  - **N1:** `slopes(..., EyEx)` and `slopes(..., DyEx)` with active $x_{ik} = 0.0$ $\to$ `SoError::InvalidInput`.
  - **N2:** `slopes(..., EyEx)` and `slopes(..., EyDx)` with active $\hat{y}_i = 0.0$ $\to$ `SoError::InvalidInput`.
  - **N3:** `hypotheses(fit, "b1^2 = 0")` at $\hat{b}_1 = 0.0$ and redundant `hypotheses(fit, &["b1 = 0", "2 * b1 = 0"])` $\to$ `SoError::SingularMatrix`.
  - **N4:** Collinear rank-deficient `LinearFit` ($\text{rank} < p$) passed to `avg_slopes` / `hypotheses` $\to$ `SoError::SingularMatrix`.
  - **N5:** `slopes` on `y ~ abs(x)` at $x_i = 0.0$, and `slopes` on categorical `region` $\to$ `SoError::InvalidInput`.
  - **N6:** `NaN` or `±Inf` in `newdata` / `datagrid` (including `±Inf` under `MissingPolicy::Omit`) $\to$ `SoError::NonFiniteInput`.
  - **N7:** `Weights::Sampling` + `VcovKind::Homoskedastic` $\to$ `SoError::InvalidInput`.
  - **N8:** Unknown parameter `"treatt = 0"` or `"b0 = 0"` in `hypotheses()` $\to$ `SoError::InvalidInput`.

---

## Alternatives Considered &amp; Rejected

1. **Finite-difference Jacobians for slopes and nonlinear hypotheses:** Rejected because step-size selection degrades under extreme scales ($10^{-140}$ to $10^{140}$), introduces cancellation error on splines/polynomials, and silently masks kinks (`abs(0)`). Forward-mode `so-autodiff::{Dual, HyperDual}` provides machine-precision exact derivatives and explicit kink detection at lower cost.
2. **Monolithic `FittedModel` trait in `so-core`:** Rejected because `so-core` enforces zero workspace dependencies and incompatible model families should only opt into narrow caller-first traits (`TabularFit` for table rendering, `DifferentiablePredictor` for post-estimation).
3. **Pseudoinverse fallback for singular hypothesis Jacobians or rank-deficient fits:** Rejected because silently substituting a Moore–Penrose pseudoinverse emits invalid Wald statistics and misleading `SE = 0` rows instead of failing loudly with `SoError::SingularMatrix`.
4. **Unescaped string concatenation in `ModelTable` renderers:** Rejected because formula-generated parameter names contain `_`, `:`, `^`, `*`, `|`, `[`, `]`, and user labels may contain `%`, `$`, `&`, `<`, `>`, which corrupt LaTeX/Typst builds or introduce HTML injection.

## Consequences

- `so-formula` gains one acyclic kernel dependency (`so-autodiff`) to propagate exact `Dual` derivatives through all stateful transforms, interactions, splines, and offsets; `so-core` retains zero workspace dependencies.
- `GlmFit::average_marginal_effects` and `GlmFit::marginal_effects_at_means` in `so-reg` will be replaced by thin delegations to `so-infer::post` in Slice `A2b`, eliminating duplicated marginal-effect Jacobian loops and removing the `1e-15` link-clamping kink from tail marginal effects.
- External kernel-only plugins using `so-infer` remain unaffected because `DifferentiablePredictor` and `ComposablePostStage` extend `so-infer` additively without altering `Sample`, `Rows`, `Estimate`, or `UpstreamPullback`.

## Implementation &amp; Wave Impact

1. **Slice `A2a` — ADR-006 + `so-core::table` + `so-formula` `Dual` Design Differentiation + Cross-Surface `etable`:**
   - Land ADR-006, `crates/so-core/src/table.rs` (`TabularFit`, `ModelColumn`, `ModelTable`, `etable`, and all 5 escaped renderers), and `DualDesignEval` + `FormulaEncoding::transform_dual_wrt` in `crates/so-formula`.
   - Implement `TabularFit` on `so-reg`, `so-panel` (including `FeOlsFit::with_vcov`), and `so-survival` fits; re-export in `statoxide`; expose `statoxide.etable` in `so-py` and `so_etable` in companion `r-statoxide`; add escaping, exact `Dual`, and `so-bench` coverage.
2. **Slice `A2b` — `so-infer::post` + `GlmFit` Deduplication + Cross-Surface `statoxide.post` / `r-statoxide` + Benchmarks:**
   - Land `crates/so-infer/src/post/` (`datagrid`, `predictions`/`avg_predictions`, `comparisons`/`avg_comparisons`, `slopes`/`avg_slopes`, `hypotheses` + TOST, `SingleIndexPredictor` `HyperDual` $O(Np)$ zero-Jacobian-allocation fast path, `Conditional` vs `Unconditional` `Estimate` coupling, and `ResamplingPlan` / `PosteriorDrawPlan` adapters).
   - Implement `DifferentiablePredictor` (unclamped GLM links) across `so-reg`, `so-panel`, and `so-survival`, plus `ComposablePostStage` on `OlsStage`, `LogitStage`, and `PreparedFeOls`.
   - Replace duplicated `GlmFit::{average_marginal_effects, marginal_effects_at_means}` math with delegation to `so-infer::post`.
   - Expose `statoxide.post` in `so-py` (`.pyi` parity) and companion `r-statoxide` post-estimation functions, verifying the 15-digit reference fixture, invariance/negative suites, `so-bench`, and Layer-2 benchmarks (`benches/bench_wave_a2.py`).
