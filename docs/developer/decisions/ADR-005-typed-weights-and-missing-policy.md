# ADR-005 · Typed Observation Weights &amp; Missing-Data Policy Contract

**Status:** Accepted (Wave A1)

## Context

Prior to Wave A1, `so_core::Weights` defined four observation weight variants (`Uniform`, `Frequency`, `Analytic`, `Sampling`) without any domain estimator consumers: weighted regression, panel, survival, and multivariate models accepted raw untyped `Option<Vec<f64>>` or `&[f64]` slices. Untyped weight slices cannot distinguish between:

- **Frequency / replication weights (`fweight`)**, where each integer weight $w_i \in \mathbb{Z}_{\ge 0}$ represents $w_i$ replicated observations, effective sample size is $N_f = \sum w_i$, and estimators must satisfy exact row-replication identity (including unit leverage in `HC2`–`HC4`, unit-density GLM log-likelihoods, frequency-weighted HDFE singleton rules, and exact expanded Efron tie-breaking in Cox PH).
- **Analytic / inverse-variance precision weights (`aweight`)**, where $w_i \propto 1 / \sigma_i^2$ is defined only up to a positive scale constant, so estimates, covariance matrices, standard errors, and likelihoods must be strictly invariant under $w \mapsto c w$ ($\forall c > 0$).
- **Survey / inverse-probability sampling weights (`pweight`)**, where $w_i = 1 / \pi_i$ estimates superpopulation parameters via weighted estimating equations whose classical inverse-information covariance is invalid, requiring Taylor-linearized sandwich / Lin–Wei covariance.

Simultaneously, `MissingPolicy` (`Propagate`, `Omit`, `Raise`) suffered from three systemic gaps:

1. `so-formula` checked `!v.is_finite()` when applying `MissingPolicy::Omit`, silently dropping `±Inf` as if it were missing data and silently omitting rows where finite inputs caused arithmetic domain errors (e.g., `log(-2.0)`).
2. Formula entry points across regression, panel, and survival did not share an atomic listwise mask across formula columns and auxiliary arrays (`weights`, `offset`, `clusters`, `durations`, `events`, `strata`).
3. Estimator configs risked accidentally inheriting `MissingPolicy::default() == MissingPolicy::Propagate` instead of failing explicitly when `Propagate` is passed to an estimation routine.

## Decision

### 1. Typed `Weights` &amp; `WeightKind` Contract (`so-core`)

Introduce `pub enum WeightKind { Uniform, Frequency, Analytic, Sampling }` (`#[serde(rename_all = "snake_case")]`, default `Uniform`) with `Weights::kind(&self) -> WeightKind`, and enforce hardened validation inside both smart constructors and `Weights::validate()` / `Weights::validate_len(n_retained)` (covering direct enum literals and deserialized inputs):

1. **Length &amp; emptiness:**
   - `Uniform` is valid for any $n_{\text{ret}} \ge 1$ ($w_i \equiv 1.0$).
   - Non-uniform `w` fails with `SoError::DimensionMismatch` if `w.len() != expected_len`, and `SoError::InsufficientObservations` if empty (`expected_len == 0` or `w.is_empty()`).
2. **Finiteness, sign, and active set:**
   - Any `!w_i.is_finite()` (`NaN` or `±Inf`) returns `SoError::NonFiniteInput { name: "weights", index: i }`.
   - Any `w_i < 0.0` returns `SoError::InvalidInput`; `-0.0` is canonicalized to `+0.0`.
   - Active set $\mathcal{A} = \{i \in \{0, \dots, n_{\text{ret}} - 1\} : w_i > 0\}$ has size $n_{\text{act}} = |\mathcal{A}|$. All-zero weights ($n_{\text{act}} = 0$) return `SoError::InvalidInput`.
3. **Zero-tolerance exact integer rule for `Frequency(w)`:**
   - Every element must satisfy `w_i.fract() == 0.0 && w_i <= ((1_u64 << 53) as f64)` (`MAX_EXACT_F64_INT = 9_007_199_254_740_992.0`). Any fractional value (including `1.0 + 1e-9`) or value $> 2^{53}$ returns `SoError::InvalidInput` (matching Stata `r(401)`).
   - Total frequency count $N_f = \sum_{i \in \mathcal{A}} (w_i \text{ as } u64)$ is summed with `u64::checked_add` and must satisfy $1 \le N_f \le 2^{53}$ so `df_resid = (N_f as f64) - rank` remains integer-exact.
4. **Power-of-two equilibration &amp; positive-scale invariance (`Analytic`, `Sampling`):**
   - `Weights::equilibrated_active(n_obs)` scales active `Analytic`/`Sampling` weights by $2^{-e_w}$ where $e_w = \lfloor \log_2 w_{\max} \rfloor$ using exact IEEE-754 exponent adjustment (0-ULP mantissa preserving across both normal and subnormal floats).
   - If any positive weight $w_i > 0$ underflows to `0.0` under equilibration (dynamic range $> 2^{1074}$), return `SoError::NumericalInstability` rather than silently dropping the observation.
   - `Analytic` and `Sampling` estimators and inference must be strictly invariant under $w \mapsto c w$ ($\forall c > 0$). `Frequency` is non-invariant under $w \mapsto k w$ ($k \in \mathbb{Z}_{>1}$) and instead satisfies exact integer row-replication identity.
5. **Sample-size 4-tuple &amp; `FitDiagnostics`:**
   - Extend `so_core::FitDiagnostics` with `#[serde(default)]` fields `weight_kind: WeightKind`, `n_raw: Option<usize>`, `n_active: Option<usize>`, and `n_eff: Option<f64>`.
   - Define $W_1 = \sum_{i \in \mathcal{A}} w_i$, $W_2 = \sum_{i \in \mathcal{A}} w_i^2$, and Kish effective sample size $n_{\text{Kish}} = W_1^2 / W_2$ (with $n_{\text{Kish}} = N_f$ under `Frequency` and $n_{\text{ret}}$ under `Uniform`):
     - `n_raw`: input rows prior to `MissingPolicy::Omit`.
     - `n_retained` (`n_obs`): rows retained after `MissingPolicy::Omit`.
     - `n_active`: $|\mathcal{A}|$ (minus pruned HDFE singletons where applicable).
     - `n_eff`: $n_{\text{ret}}$ (`Uniform`), $N_f$ (`Frequency`), $n_{\text{act}}$ (`Analytic` and `Sampling`, with $n_{\text{Kish}}$ exposed via `Weights::kish_ess`).

### 2. Domain Semantics &amp; `Weights × VcovKind` Matrix

Let $\mathcal{A} = \{i : w_i > 0\}$, $n_{\text{act}} = |\mathcal{A}|$, $N_f = \sum_{i \in \mathcal{A}} w_i$, $r = \operatorname{rank}(W_{\mathcal{A}}^{1/2} \tilde{X}_{\mathcal{A}})$, bread $B = (\tilde{X}_{\mathcal{A}}^\top W_{\mathcal{A}} \tilde{X}_{\mathcal{A}})^+$ (or Fisher information inverse in GLM), unit residual/score scalar $u_i$, and working scalar $v_i$. Zero-weight rows ($w_i = 0$) are always excluded from $\mathcal{A}$, leverage, `df_resid`, and active cluster count $G_{\text{act}} = |\{g_i : i \in \mathcal{A}\}|$.

| `VcovKind` | `Uniform` ($w_i \equiv 1$) | `Frequency` ($w_i \in \mathbb{Z}_{\ge 0}$, $N_f = \sum w_i$) | `Analytic` ($w_i \propto 1 / \sigma_i^2$) | `Sampling` ($w_i = 1 / \pi_i$) |
| :--- | :--- | :--- | :--- | :--- |
| **`Homoskedastic`** | $\hat{\phi} B$, $\text{df} = n - r$ | $\hat{\phi}_{\text{freq}} B$, $\text{df} = N_f - r$ | $\hat{\phi}_{\text{aw}} B$, $\text{df} = n_{\text{act}} - r$ *(refuse `InvalidInput` on GLM fixed-$\phi$ families)* | **Refuse (`InvalidInput`)** across all models (incl. Cox `robust = false`) |
| **`HC0`** | $B (\sum_i u_i^2 x_i x_i^\top) B^\top$ | $B (\sum_{i \in \mathcal{A}} w_i u_i^2 x_i x_i^\top) B^\top$ *(linear in $w_i$)* | $B (\sum_{i \in \mathcal{A}} w_i^2 u_i^2 x_i x_i^\top) B^\top$ | $B (\sum_{i \in \mathcal{A}} w_i^2 u_i^2 x_i x_i^\top) B^\top$ |
| **`HC1`** | $\frac{n}{\text{df}_{\text{resid}}} V_{\text{HC0}}$ | $\frac{N_f}{N_f - r - K_{\text{FE}}} V_{\text{HC0}}^{\text{freq}}$ | $\frac{n_{\text{act}}}{n_{\text{act}} - r - K_{\text{FE}}} V_{\text{HC0}}^{\text{aw}}$ | $\frac{n_{\text{act}}}{n_{\text{act}} - r - K_{\text{FE}}} V_{\text{HC0}}^{\text{pw}}$ |
| **`HC2` / `HC3` / `HC4`** | $h_i = v_i x_i^\top B x_i$; $\delta_i = \min(4, \frac{n h_i}{r})$ | Unit leverage $h_{i,\text{unit}} = v_i x_i^\top B x_i$; meat $\sum_{i \in \mathcal{A}} \frac{w_i u_i^2}{(1 - h_{i,\text{unit}})^m} x_i x_i^\top$, $\delta_i = \min(4, \frac{N_f h_{i,\text{unit}}}{r})$ | Weighted leverage $h_i = w_i v_i x_i^\top B x_i$; meat $\sum_{i \in \mathcal{A}} \frac{w_i^2 u_i^2}{(1 - h_i)^m} x_i x_i^\top$, $\delta_i = \min(4, \frac{n_{\text{act}} h_i}{r})$ | **Refuse (`UnsupportedOperation`)** |
| **`Clustered`** | $S_g = \sum_{i \in g} u_i x_i$; SSC $\frac{G}{G - 1}\frac{n - 1}{\text{df}_v}$ | $S_g = \sum_{i \in g \cap \mathcal{A}} w_i u_i x_i$; SSC $\frac{G_{\text{act}}}{G_{\text{act}} - 1}\frac{N_f - 1}{\text{df}_v}$ | $S_g = \sum_{i \in g \cap \mathcal{A}} w_i u_i x_i$; SSC $\frac{G_{\text{act}}}{G_{\text{act}} - 1}\frac{n_{\text{act}} - 1}{\text{df}_v}$ | $S_g = \sum_{i \in g \cap \mathcal{A}} w_i u_i x_i$; SSC $\frac{G_{\text{act}}}{G_{\text{act}} - 1}\frac{n_{\text{act}} - 1}{\text{df}_v}$ |
| **`DriscollKraay`** | $S_t = \sum_{i \in \mathcal{I}_t} u_i x_i$, Bartlett HAC over $T \ge 2$ | $S_t = \sum_{i \in \mathcal{I}_t \cap \mathcal{A}} w_i u_i x_i$ over $T_{\text{act}} \ge 2$ | $S_t = \sum_{i \in \mathcal{I}_t \cap \mathcal{A}} w_i u_i x_i$ over $T_{\text{act}} \ge 2$ | $S_t = \sum_{i \in \mathcal{I}_t \cap \mathcal{A}} w_i u_i x_i$ over $T_{\text{act}} \ge 2$ |
| **`HAC`** | $s_t = u_t x_t$; refuse if interior rows omitted | **Refuse (`UnsupportedOperation`)** | $s_t = w_t u_t x_t$; refuse `InvalidInput` if any $w_t = 0$ or interior rows omitted | **Refuse (`UnsupportedOperation`)** |
| **`Bootstrap`** | Multiplier on $s_i = u_i x_i$ | **Refuse (`UnsupportedOperation`)** on compressed row scores | Multiplier on active $s_i = w_i u_i x_i$ | Multiplier on active $s_i = w_i u_i x_i$ (single-stage with replacement) |

Key domain-specific rules:

- **HDFE singletons (`FeOls` / `IV+HDFE`):** Under `Uniform`, `Analytic`, and `Sampling`, an FE level $g$ is a singleton iff $|\{i \in g : w_i > 0\}| = 1$. Under `Frequency`, level $g$ is a singleton iff $\sum_{i \in g} w_i = 1$.
- **GLM fixed-$\phi$ families &amp; `var_weights`:** Exact binomial trial/exposure divisors (`var_weights`) remain orthogonal to `so_core::Weights` (setting both fails with `InvalidInput`). Under `Frequency`, GLM log-likelihood sums $w_i \ell_{\text{unit}}(y_i; \hat{\mu}_i, \hat{\phi})$ without rescaling Gamma shape or Inverse-Gaussian dispersion by $w_i$. Under `Analytic`, fixed-$\phi$ families (`Binomial`, `Poisson`, `NegativeBinomial` with `ScaleMethod::Auto` or `ScaleMethod::Fixed(_)`) refuse `VcovKind::Homoskedastic` with `InvalidInput`, directing callers to `Frequency`, `var_weights`, estimated-dispersion families, or sandwich `VcovKind`.
- **Cox PH (`Breslow`, `Efron`, `Exact`):** `TieMethod::Exact` refuses non-uniform weights unless all active weights equal `1.0`. Under `Efron`, `Analytic`/`Sampling` use Therneau case-weight Efron ($\bar{w}_t = w_{\text{ev}} / m_{\text{ev}}$), while `Frequency` uses exact expanded $M_t = \sum_{i \in \mathcal{E}_t} w_i$ unit-weight tie steps (evaluated in $O(1)$ via `so-special` polygamma/Euler–Maclaurin when $M_t > 1024$). `Sampling` refuses `robust = false` (`InvalidInput`), and unclustered Lin–Wei meat is linear in $w_i$ for `Frequency` vs quadratic in $w_i$ for `Analytic`/`Sampling`.
- **Summary &amp; Multivariate (`so-stats`, `so-multivar`):** Weighted covariance denominators (`ddof` $\in \{0, 1\}$) are $n_{\text{ret}} - \text{ddof}$ (`Uniform`), $N_f - \text{ddof}$ (`Frequency`), $W_1 - \text{ddof} \cdot (W_2 / W_1)$ (`Analytic`), and $W_1 (n_{\text{act}} - \text{ddof}) / n_{\text{act}}$ (`Sampling`). Classical i.i.d. parametric tests refuse `Weights::Sampling` with `UnsupportedOperation`.
- **Leverage singularity guard:** Across `HC2`/`HC3`/`HC4`, if $1 - h_{\text{eff},i} \le 10^{-12}$ for any $i \in \mathcal{A}$, return `SoError::NumericalInstability`.

### 3. `MissingPolicy` (`Raise`, `Omit`, `Propagate`) &amp; `so-formula` Contract

1. **`±Inf` is never missing data:** Any `+Inf` or `-Inf` in any participating numeric input (including `ColumnView::F64` categorical/FE columns and auxiliary slices) unconditionally returns `SoError::NonFiniteInput` under **all three** policies (`Raise`, `Omit`, and `Propagate`), even if another column on the same row is `NaN` or $w_i = 0$.
2. **Finite-input transform domain guard (`so-formula`):** Raw missingness (`NaN` in referenced raw columns, negative categorical codes `< 0`, or structural lag/diff boundary $i < k$ / lagged source `NaN` in `L(var, k)` and `D(var, k)`) is tracked prior to evaluating nonlinear arithmetic transforms (`log`, `sqrt`, `exp`, `/`, `^`). If finite non-missing raw inputs produce `NaN` (e.g., `log(-2.0)`, `sqrt(-1.0)`, `0.0 / 0.0`) or `±Inf` (e.g., `log(0.0)`, `1.0 / 0.0`, `exp(1000.0)`), evaluation fails immediately with `SoError::InvalidInput` / `SoError::NonFiniteInput` even under `MissingPolicy::Omit` or `MissingPolicy::Propagate`.
3. **Deterministic 5-step listwise pipeline:**
   - Validate non-empty $n_{\text{raw}} \ge 1$ and matching lengths across all participating inputs; unreferenced table columns never participate.
   - Keep `MissingPolicy::default() == MissingPolicy::Propagate` in `so-core`, never derive `Default` for `MissingPolicy` on estimator configs (default to `Raise` on matrix APIs and explicit `missing` / `Omit` on formula APIs), and explicitly reject `MissingPolicy::Propagate` on estimators via `MissingPolicy::validate_for_estimation`.
   - Scan unconditionally for `±Inf`, then compute ascending `kept_rows` via `MissingPolicy::listwise_kept_rows` or `Formula::materialize_with_aux` so stateful transforms and contiguous FE/RE codes fit strictly on retained rows.
   - Re-validate sliced weights via `Weights::select_rows(&kept_rows)` so all-zero retained weights fail loudly.
   - Distinguish omitted missing rows (removed from `n_retained`) from retained zero-weight rows ($w_i = 0$ stays in `0..n_retained` with `hat_diag[i] = 0` and zero influence, while excluded from $\mathcal{A}$ and `df_resid`).
   - Use `MissingPolicy::has_interior_omission(&kept_rows)` to reject 1D `VcovKind::HAC` after interior row omissions.
4. **Composable `so-infer` `Rows` lineage:**
   - Map `rows_retained = rows.select_local_indices(&kept_rows)?` and `rows_active = rows_retained.select_local_indices(&active_rel_indices)?`; register leaf contributions on `rows_active`.
   - Verify cross-stage alignment via `Rows::same_selection`, and map `rows_retained` into a `ResamplingPlan` frame via `Rows::map_subgroup_to_local` so paired bootstrap worlds never drift across estimators.

### 4. Engineering Decision Record (Shared Abstraction Governance)

We intentionally **do not** introduce a monolithic `FittedModel` trait in `so-core` or `so-infer`. `so-core` enforces zero workspace dependencies and cannot reference `so-linalg`, `so-formula`, `so-infer`, or `so-autodiff`, while fitted models across regression, panel, survival, time-series, and multivariate domains have distinct prediction codomains. Concrete fit structs expose inherent `.summary() -> SummaryTable` and `.diagnostics() -> FitDiagnostics` methods; narrow caller-first traits (`TabularFit` for multi-model tables and `DifferentiablePredictor` for marginal effects) belong in Wave A2 alongside their callers.

| # | Question | Decision |
| :---: | :--- | :--- |
| 1 | Concrete user operation difficult or wrong today? | Untyped weight slices cannot separate frequency, analytic, and survey sampling semantics; `so-formula` silently dropped `±Inf` and domain `NaN`s under `Omit`; formula entry points misaligned auxiliary weights/durations under `Omit`. |
| 2 | Simplest solution using current code? | Harden `so_core::Weights` + `MissingPolicy`, extend `FitDiagnostics`, fix `so-formula` validity + add `materialize_with_aux`, and expose `Rows::map_subgroup_to_local` in `so-infer`. |
| 3 | What work or code disappears for the caller? | Eliminates manual listwise `NaN` masking across `(y, X, weights, clusters, FEs, durations)`, manual row expansion for frequency weights, and silent invalid classical SEs on survey weights. |
| 4 | Immediate consumers sharing the implementation? | `so-formula`, `so-reg`, `so-panel`, `so-survival`, `so-multivar`, `so-stats`, `so-infer`, `so-py`, and companion `r-statoxide`. |
| 5 | Time, memory, and maintenance costs? | Estimated single $O(n_{\text{raw}} p)$ finiteness/mask pass (zero extra copies on finite `Raise`), $O(1)$ extra metadata (`WeightKind` + 4 optional counts), and zero new workspace crates or third-party dependencies. Measured in `so-bench` (`core` and `formula` suites). |
| 6 | Independent CI reference, invariant, and failure cases? | Live `statsmodels` (`OLS`/`WLS`/`GLM`), R (`stats::lm`/`glm`, `sandwich::vcovHC`, `survival::coxph`), and `pyfixest`; `w -> 7.5 w` and `w -> 1e120 w` scale invariance; `Frequency` row-replication identity; dead zero-weight padding invariance; `±Inf`/`log(-2.0)` under `Omit`, fractional `Frequency`, all-zero retained weights, `Propagate` on estimators, and `Sampling + Homoskedastic` negative tests. |
| 7 | How can implementation evolve without caller migration? | Equilibration, validation, and `Rows` storage stay encapsulated behind existing types; Wave A2 narrow traits implement directly on concrete fit structs without breaking signatures. |

## Alternatives Considered &amp; Rejected

1. **Fuzzy float tolerance on `Weights::Frequency` (e.g., `|w_i - round(w_i)| < 1e-6`):** Rejected because fuzzy rounding silently masks passing analytic or sampling weights as frequency weights and diverges from Stata `r(401)`.
2. **Global `FittedModel` trait in `so-core`:** Rejected because it violates `so-core`'s zero-workspace-dependency invariant and forces lowest-common-denominator prediction signatures across incompatible model families.
3. **Treating `±Inf` or nonlinear transform domain failures as missing under `MissingPolicy::Omit`:** Rejected because `±Inf` and `log(-2.0)` represent invalid arithmetic/domain violations rather than missing observations, and silently dropping them corrupts estimation without notice.

## Consequences

- **Breaking bug fix in `so-formula`:** Callers that previously relied on `MissingPolicy::Omit` silently dropping `±Inf` or `log(-2.0)` will now receive explicit `SoError::NonFiniteInput` / `SoError::InvalidInput`. Structural `L(var, k)` / `D(var, k)` boundaries and genuine `NaN` inputs continue to omit cleanly under `MissingPolicy::Omit`.
- **Zero-dependency `so-core` equilibration:** Power-of-two equilibration uses pure bit-level IEEE-754 scaling inside `so-core` with `#![forbid(unsafe_code)]`, preserving `so-core`'s zero-workspace-dependency invariant.
- **Serde compatibility:** New `FitDiagnostics` fields use `#[serde(default)]` so existing serialized diagnostics JSON continues to deserialize cleanly.

## Implementation &amp; Wave Boundaries

- **Wave A1a (Kernel &amp; Formula):** Land ADR-005, hardened `so-core` (`WeightKind`, `Weights`, `MissingPolicy` helpers, `FitDiagnostics`), `so-formula` (`±Inf` fix, finite-input transform domain guard, `materialize_with_aux` / `transform_with_aux`), `so-infer` (`Rows::map_subgroup_to_local`), formula oracles, and `so-bench` cases.
- **Wave A1b (Regression &amp; Panel):** Wire typed `Weights`, `MissingPolicy`, `Weights × VcovKind` refusals, and aligned `fit_formula` through `so-reg` and `so-panel`, with typed Python result handles and companion R sync.
- **Wave A1c (Survival, TSA, Stats &amp; Multivar):** Wire typed `Weights` and `MissingPolicy` through `so-survival` (including exact frequency Efron and Lin–Wei `Sampling` sandwich), `so-stats`, and `so-multivar` (`Pca`), with typed Python result handles and companion R sync.
- **Explicit Wave A3 deferral (`fixest` hardening):** Absorbed-FE `HC2`/`HC3`/`HC4` refusal guards in `FeOlsModel` remain scheduled for Wave A3 so existing Wave 3 panel oracles migrate cleanly in one dedicated slice.
- **Explicit Wave B deferral (`SurveyDesign`):** Multi-stage stratified cluster designs (`strata`, PSU/SSU hierarchy), finite-population corrections (`fpc`), lonely-PSU policies, subpopulation domain masking (`subset_domain`), replicate-weight variance engines (`BRR`, `JK1`/`JKn`, Rao–Wu–Yue survey bootstrap), raking/GREG calibration, and Rao–Scott design-adjusted tests are deferred to Wave B. In Wave A1, `Weights::Sampling` strictly models single-stage with-replacement Horvitz–Thompson / Hájek estimation with Taylor-linearized sandwich covariance.

### Reference Tolerances

- Linear estimators (`OLS`/`WLS`/`FeOls`/`IV`) `coefficients`, `vcov`, `std_errors`, `sigma`, `r_squared`, `log_likelihood`: `rtol = 1e-12`, `atol = 1e-13`.
- Iterative `GLM` (`tol = 1e-12`) and `CoxPhModel` (`tol = 1e-11`): `rtol = 1e-9`, `atol = 1e-10` on `coefficients` and `std_errors`; `rtol = 1e-11`, `atol = 1e-12` on `deviance`, `scale`, and `log_partial_likelihood`.
- Invariance identities (`w -> 7.5 w` / `1e120 w`, `Frequency` vs row-replicated `Uniform`, dead zero-weight padding): `rtol = 1e-13`, `atol = 1e-14` (`0` ULP under dyadic `w -> 8.0 w`).
