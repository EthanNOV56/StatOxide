# Proposed contract for so-infer

[First task](../../architecture/autoinference-start.md) · [ADR-003](../../decisions/ADR-003-composable-inference.md) · [Delivery plan](../../architecture/autoinference-plan.md) · [Equations and exact fixtures](../../algorithms/kernel/influence-functions.md)

**Design status.** This is the proposed first implementation. All names and examples below describe future behavior. The acceptance tests define the semantics across languages.

## 1. Scope and non-goals

One root sample, one row per unit, optional one-way cluster labels, explicit subsets, unweighted means and full-column-rank OLS coefficients. Scalar arithmetic covers finite constants, unary negation, addition, subtraction, multiplication and division. Inference is pointwise, first order, two-sided and asymptotically normal. GLMs require a later implementation decision.

Exclude survey weights, repeated rows per unit, independent or partially linked *roots*, time dependence, multi-way clustering, small-sample corrections, resampling, implicit imputation and post-selection inference. HC0 and one-way CR0 operate on the same contributions. All other variance requests must fail explicitly.

### The first user program

```python
# Proposed Python. The caller supplies y30, y7, late, t, id, site and control.
s = so.infer.sample(df, unit="id", cluster="site")
a = s.ols("y7 ~ t", term="t")
b = s.ols("y30 ~ t", term="t")
m = s.mean("late", where="control")
lift = (b - a) / m

out = lift.infer(vcov="cr0", alpha=0.05)
audit = lift.explain(vcov="cr0")
```

Here `control` is a Boolean column and `late` is a numeric column. No expression parser is required. The [eight-unit fixture](../../algorithms/kernel/influence-functions.md) gives `out.estimate = 0.5` and `out.std_error = sqrt(13/128)`. With `vcov="hc0"` the expected SE is `sqrt(1/8)`. Require an explicit variance choice so a cluster design cannot be silently ignored. Both requests reuse the same estimate without refitting.

## 2. Public Rust contract

The following is a signature sketch. All fallible operations return `SoResult`. Exact ownership syntax may vary. Keep constructors checked and the root token private.

```text
so_infer
  Sample::new(unit_ids, optional_cluster_ids)               -> Sample
  sample.rows()                                             -> Rows
  sample.select(unit_ids_in_input_order)                    -> Rows
  rows.filter(mask)                                         -> Rows
  Estimate::from_contributions(rows, value, signed, label)  -> Estimate
  estimate.try_add / try_sub / try_mul / try_div(rhs)        -> Estimate
  estimate.try_neg()                                       -> Estimate
  estimate.infer(request)                                  -> Inference
  estimate.explain(request)                                -> Explanation

so_stats
  mean_estimate(rows, y)                                   -> Estimate

so_reg
  OlsModel::estimate(rows, x, y, column_index)               -> Estimate
  OlsModel::estimate_formula(rows, table, formula, term)     -> Estimate
```

- `Sample` owns the unique root ID index and optional root-aligned cluster codes. Clones share a private allocation identity. Creating another sample from identical input starts another root. No global registry, pointer serialization or inference of independence.
- `Rows` maps local order to the root and carries the shared identity. Selection may reorder. Filtering composes with the current selection. Require exact length and unique, known IDs. When accepting a subset of table rows, verify the ID column against its `Rows` map. For array input require an explicit map and matching lengths.
- `Estimate` owns or shares immutable Rust data. Each leaf owns one finite contribution per selected ID and a support map. A custom Rust producer must document its estimating equation, sign, scaling, selection and assumptions. Its label is descriptive only. Different leaves can have the same label. Reuse of a leaf preserves identity. Constants inherit the expression's root and have zero contribution.
- `Estimate::from_contributions` is the external extension point. Validate length, finite values, root mapping and at least two selected units. Record the centering residual and the producer's provenance. The caller remains responsible for statistical validity. Raw scores, unscaled influence functions, SEs and covariance matrices cannot substitute for contributions.
- Check source compatibility before arithmetic. Scatter local contributions once into root order. Apply the [scalar rules](../../algorithms/kernel/influence-functions.md) directly and return an owned estimate. Keep the vector representation private. Reuse immutable Rust buffers when cloning. Do not require an expression compiler, solver tape or model-wide influence matrix.
- Carry the union of supports and the original selected counts through arithmetic. Preserve every random denominator's value, label and shared contribution buffer through later operations, including cancellation. These checks depend on the eventual variance method and level. A compact list suffices. Deduplicate shared entries by identity.
- `InferenceRequest` requires `HC0` or `CR0` and defaults to `alpha=0.05` and `null=0`. Only CR0 uses the root cluster mapping. One shared primitive does the raw cluster sums. Do not interpret `VcovKind::Clustered.groups` as a membership vector. Keep the regression correction factor out of CR0.

### Results and audit trail

| Object | Required fields |
| --- | --- |
| `Inference` | `estimate`, optional `std_error`, optional `conf_int` using `so_core::ConfInt`, optional `statistic` and `p_value`, `status`, `alpha`, `null`, variance method, reference law and diagnostics |
| `Explanation` | Leaf labels and selected counts, root count, union size, cluster count on the union when available, correction policy, denominator checks, assumptions and producer diagnostics |

Use the same request defaults and validation for `explain` and `infer`. Report which inputs were checked and which assumptions the caller must defend. Include independent units for HC0 or independent clusters and a many-cluster approximation for CR0. Never refit or return raw IDs or outcome data. Numeric summaries are detachable. A lift displayed as `5%` has numeric value `0.05` on every surface.

## 3. Numerical invariants and failure semantics

- First support nonmissing integer unit and cluster keys with lossless conversion. Keep a separate missingness check at each boundary. A root ID must be unique. Repeated cluster labels are expected. A selector is a Boolean mask or explicit IDs. Null selectors and unknown IDs fail. No automatic joins by row position across roots.
- Use `MissingPolicy::Raise` for this API. Require explicit selection before fitting. Direct arrays and the formula path must agree. Use [DesignMatrix.kept_rows](../../../../crates/so-formula/src/matrix.rs) to compose row lineage at materialization time. A future explicit omission policy needs new selection tests. Only raw numeric terms and intercepts enter the first formula subset. Reject offsets, learned transformations and special terms until their linearizations are specified.
- OLS requires $m>p$ and rank $p$. Use one fitted design, coefficient and residual order throughout. Capture the selected term before releasing design storage. Formula names must resolve uniquely. The underlying regression API may allow aliased columns. The new inference producer rejects them.
- Use the [signed-contribution convention](../../algorithms/kernel/influence-functions.md). Define active support as the union of declared leaf supports independent of residual values. CR0 requires at least two represented clusters for each participating leaf. A full root with several clusters cannot rescue a selected subgroup in one cluster.
- Reject exact zero before division. For a random denominator, at inference check whether its absolute value is at most the requested normal critical value times its SE. If so, return `UnstableDenominator` with a finite point value only and identify the denominator. This takes priority over a degenerate final contrast. Known nonzero constants require no check.
- For a finite regular result return `Ok`. A zero contribution norm returns `Degenerate` with SE zero, no test and no interval. Never turn absent fields into NaN. Flag numerical underflow separately from an exact zero. Do not guess that a tiny nonzero SE is zero.

| Failure | Rust outcome |
| --- | --- |
| Mixed roots, invalid IDs or mask, unknown term, invalid level, exact zero denominator, CR0 without labels | `InvalidInput` with operation and reason |
| Wrong buffer length, missing or infinite numeric input | `DimensionMismatch` or `NonFiniteInput` |
| Too few units, residual degrees of freedom or active clusters | `InsufficientObservations` |
| Aliasing or singular sensitivity | `SingularMatrix` |
| Unconverged iterative fit | `ConvergenceFailure` |
| Overflow, nonfinite derivative or unusable numerical solution | `NumericalInstability` |
| Unsupported estimator, design, formula or variance mode | `UnsupportedOperation` or `FormulaError` for a parse failure |

Use [existing SoError variants](../../../../crates/so-core/src/error.rs). Keep diagnostics stable enough to compare by category across languages. No fallback to independent estimates, classical covariance, naive bootstrap or repaired singular matrices.

## 4. Surface exposure

- **Rust.** Add `statoxide::infer` gated by `infer` in the kernel set. The feature alone exposes the protocol. Enable `stats` and `reg` for their producers. Test each feature combination with defaults off and under `full`. Consumers may also depend directly on `so-infer`.
- **Python.** Add `so.infer` and typed native `Sample`, `Estimate` and result objects. Register the extension and the package import, stubs, arithmetic including reverse scalar operators, `StatOxideError` mapping and surface coverage. Support `s.select(ids)`, formula and matrix calls. For arrays use `s.ols_xy(x, y, term_index=i)` in selected order with a zero-based index.
- **R.** In the companion package expose `so$infer$sample`, `select`, `ols`, `ols_xy`, `mean`, `infer` and `explain` under that module. Use S3 `Ops` forwarding to native handles. Convert one-based R indices at the boundary. Report missing optional results using `NULL`. Verify the locked namespace, documentation and wrapper generation.
- **Ownership.** Let each table wrapper retain its language owner while building leaves. Reborrow through the existing bridge for each operation, check keys, and require immutable data during the analysis. After extraction retain only Rust-owned state in an estimate. No borrowed foreign buffer may outlive its owner. A result must still work after dropping the table and sample wrapper. Run only native work with the GIL released. Bindings perform no statistical arithmetic.

## 5. Oracle verification plan

The acceptance matrix in the [implementation plan](../../architecture/autoinference-plan.md) is normative. Use the [mathematical fixtures](../../algorithms/kernel/influence-functions.md) and [project tolerance policy](../../architecture/verification-and-oracles.md). Each surface must reproduce both designs, both overlapping-fit examples and failure categories. Include a separate Rust integration consumer that constructs an estimate through the public protocol alone and composes it with an OLS coefficient.

## 6. Phase 2 multi-stage Rust extension (dev experimental)

To allow fitted predictions and residuals to enter downstream estimators without adding a crate, general graph executor, language bindings, or any edge between `so-stats` and `so-reg`, the development workspace extends the Rust protocol with a minimal model-agnostic pullback seam (see [ADR-003 Phase 2 Amendment](../../decisions/ADR-003-composable-inference.md) and [influence-functions.md Section 6](../../algorithms/kernel/influence-functions.md)):

```text
so_infer
  Rows::same_selection(&other)                                       -> bool
  StageIdentity::new() / same_stage(&other)                          -> StageIdentity / bool
  Estimate::from_upstream_pullback(rows, stage, signed, label)       -> SoResult<Estimate>
  Estimate::try_add_upstream(&upstream)                              -> SoResult<Estimate>
  trait UpstreamPullback { fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate>; }
  GeneratedColumn::new(rows, values, label, pullback)                -> SoResult<GeneratedColumn>
  GeneratedColumn::new_two_part(rows, values, values_lo, err_bound, label, pullback)
                                                                     -> SoResult<GeneratedColumn>
  GeneratedColumn::{rows, values, values_lo, err_bound, len, is_empty, label, pullback}

so_stats
  mean_generated(predicted: &GeneratedColumn)                        -> SoResult<Estimate>
  residual_mean_estimate(predicted: &GeneratedColumn, y: &[f64])     -> SoResult<Estimate>
  residual_mean_table(predicted: &GeneratedColumn, table, col)       -> SoResult<Estimate>

so_infer
  Estimate::from_stage_contributions_two_part(rows, stage, stage_label, hi, lo, err, signed, est_label) -> SoResult<Estimate>
  finish_inference_from_se(hi, lo, err, se, req, denom_checks, diagnostics) -> SoResult<Inference>

so_reg
  OlsModel::fit_stage(rows, x, y, label)                             -> SoResult<OlsStage>
  OlsModel::fit_stage_formula(rows, table, formula)                  -> SoResult<OlsStage>
  OlsStage::{rows, coefficients, n_features, label, same_stage, predictor_columns,
             estimate_coef, estimate_term, estimate_contrast, infer_contrasts, infer_coefs,
             predict, predict_table}
  LogitModel::fit_stage(rows, x, y, label)                           -> SoResult<LogitStage>
  LogitModel::fit_stage_formula(rows, table, formula)                -> SoResult<LogitStage>
  LogitStage::{rows, coefficients, n_features, label, same_stage, predictor_columns,
               estimate_coef, estimate_term, estimate_contrast, infer_contrasts, infer_coefs,
               predict, predict_table}
  enum DesignColumn<'a> { Fixed(&'a [f64]), Generated(&'a GeneratedColumn) }
  OlsModel::estimate_columns(rows, columns, y, column_index, label)  -> SoResult<Estimate>

statoxide::prelude (feature-gated on `infer` / `stats` / `reg`)
  GeneratedColumn, StageIdentity, UpstreamPullback, mean_generated,
  residual_mean_estimate, residual_mean_table, DesignColumn, OlsStage, LogitStage

statoxide.infer (Python zero-math PyO3 surface)
  OlsStage, LogitStage, GeneratedColumn, mean_generated, residual_mean_values,
  Sample.{fit_ols, fit_ols_xy, fit_logit, fit_logit_xy, residual_mean, ols_columns}
```

- **Audit & deduplication:** Each upstream pullback attaches the Stage-1 fit's shared `StageIdentity` so multi-branch expressions (`delta = b - a`, `lift = delta / m`, counterfactual `mu1 - mu0` and `mu1 / mu0`) sum all numerical upstream paths while deduplicating Stage-1 provenance in `Explanation::leaves`. Shared-stage merges are strictly commutative: `Cr0Restriction` merges via the restriction lattice, `active_clusters` and `selected_count` take the conservative minimum, and equal-magnitude `centering_residual` ties break deterministically.
- **Alignment, precision & failure guards:** `GeneratedColumn::pullback` validates adjoint length, finiteness, matching root sample, and zero upstream point shift. `GeneratedColumn::new_two_part` optionally carries normalized low-order prediction limbs and a scalar precision bound (collapsing all-zero limbs to `None` with zero extra allocation) for large-offset prediction fidelity. `OlsModel::estimate_columns` requires `same_selection` (identical root, subset, and local order) for every generated column, rejects generated-predictor low-order distortion exceeding the total whitened perturbation tolerance (`1e-3`), and rejects non-representable nonzero adjoint products (`NumericalInstability`). Predictor columns are validated in `predict_table` (supporting counterfactual tables on the same `Rows`); response columns are validated in `residual_mean_table`. Single active cluster in either stage restricts CR0 only (`InsufficientObservations`), preserving HC0.
- **Canonical Bernoulli Logit contract (`LogitStage`):** Unpenalized column-equilibrated damped QR-Newton without probability/variance clamping. Rejects non-binary or constant `y` (`InvalidInput`), collinear raw predictors or weighted rank drops (`SingularMatrix`), complete/quasi-complete/rare-exposure separation ($\sigma_W \le 10^{-6}\sigma_0$ or $\|\check\beta\|_\infty > 50$) and pullback derivative/product underflow or overflow (`NumericalInstability`), and failure to meet both score ($\le 10^{-11}$) and step ($\le 10^{-9}$) tolerances within the iteration/Armijo budget (`ConvergenceFailure`). One-way CR0 verifies direction-wise Fisher-linearized leave-one-cluster-out estimability on $W_F^{1/2}\check{X}_F$ using the dynamic QR leverage pre-screen; moderate-leverage combinatorial cluster-drop outcome separation and small-$G$ normal-approximation corrections are outside first-order CR0 scope. Routine CI (`R = 250`, $G \in \{12, 60\}$) and extended `#[ignore]` (`R = 2000`, $G \in \{12, 30, 60\}$) seeded Monte Carlo tests verify empirical raw-CR0 95% coverage and frozen-Stage-1 / naive-HC0 negative controls across Phases 2A, 2B, and 2C.
- **Same-fit multi-contrast reuse (`OlsStage` & `LogitStage`):**
  - `estimate_coef`, `estimate_term`, and `estimate_contrast` lower directly to composable `Estimate`s using `Estimate::from_stage_contributions_two_part` (keeping `LeafInfo.label == stage.label()` separate from `Estimate.label` so shared-stage deduplication is strictly commutative across operand orders and Stage-2 pullbacks). Linear combinations of coefficients from the **same** fitted stage under CR0 should prefer `stage.estimate_contrast(&c)` for exact direction-wise leave-one-cluster-out checking on $c$, while post-hoc `Estimate` arithmetic provides sound conservative CR0 propagation across arbitrary stages.
  - `infer_contrasts` and `infer_coefs` evaluate $K$ upfront known contrasts directly to `Vec<Inference>` over active rows $F$ using tiled multi-RHS projections (`ColPivQrSolver::solve_x_xtx_inv_contrasts` on QR/Logit, L2-resident BLAS-3 tiles on Cholesky), streaming `dlassq` HC0 / `Cr0TileAccumulator` (with sparse exact superaccumulator fallback) reducers, and `so_infer::finish_inference_from_se`, avoiding $O(N)$ root allocations and inactive-row scans while matching `Estimate::infer` error, `Degenerate`, and precision-bound semantics.

## 7. Phase 4A cross-domain paired resampling (`ResamplingPlan` & `BootstrapEstimate`)

To enable cross-domain paired resampling across `so-stats`, `so-reg`, and `so-tsa` while keeping `so-infer` strictly in the `kernel` tier (zero `rayon` dependency), `so-infer` exposes a nominal-identity resampling plan and paired bootstrap algebra (see [ADR-003 Phase 4A Amendment](../../decisions/ADR-003-composable-inference.md) and [influence-functions.md Section 8](../../algorithms/kernel/influence-functions.md)):

```text
so_infer
  Sample::with_time_axis(self, timestamps: &[i64])               -> SoResult<Sample>
  Sample::time_axis(&self)                                       -> Option<&[i64]>
  enum TimeBlockKind { MovingBlock { block_len }, CircularBlock { block_len }, Stationary { avg_block_len } }
  enum ResamplingScheme { IidUnits, OneWayCluster, TimeBlock(TimeBlockKind) }
  enum BootstrapStatus { Ok, Degenerate, UnstableDenominator }
  enum BootstrapCiMethod { Percentile, Basic, Normal, NormalBiasCorrected, Bca }
  ResamplingPlan::{new, iid, one_way_cluster, time_block}        -> SoResult<ResamplingPlan>
  ResamplingPlan::{is_same_plan, rows, scheme, n_units, n_replicates, seed,
                   n_clusters, cluster_members, jackknife_units, map_subgroup_rows,
                   draw_replicate_indices, draw_replicate_multiplicities}
  BootstrapEstimate::{from_replicates, from_replicates_with_deltas, plan, estimate,
                      replicates, jackknife_loo, status, replicate_mean, bias, std_error,
                      ci, try_add, try_sub, try_mul, try_div, scale, div_scalar, shift,
                      try_lincomb, try_zip_with}
  BootstrapJointEstimate::{from_replicates, from_replicates_with_deltas, plan, n_params,
                           estimates, replicates, jackknife_loo, col_names, vcov,
                           std_errors, component, contrast}
  fill_time_block_indices(kind, n, rng, scratch)                 -> SoResult<()>
  bca_ci_endpoints(est, reps, sorted, loo, confidence_level)     -> SoResult<(f64, f64)>
  collect_bootstrap_outcomes(context, outcomes)                  -> SoResult<Vec<T>>

so_stats
  bootstrap_with_plan(plan, data, statistic)                     -> SoResult<BootstrapEstimate>
  bootstrap_subgroup_with_plan(plan, sub_rows, sub_data, stat)   -> SoResult<BootstrapEstimate>
  bootstrap_mean_with_plan(plan, data)                           -> SoResult<BootstrapEstimate>

so_reg
  OlsModel::bootstrap_with_plan(x, y, plan)                      -> SoResult<BootstrapJointEstimate>

so_tsa
  bootstrap_ts_with_plan(plan, series, statistic)                -> SoResult<BootstrapEstimate>
```

- **Nominal plan identity (`Arc::ptr_eq`):** `ResamplingPlan::is_same_plan` compares allocation identity, rejecting independently constructed plans even with identical `(rows, scheme, n_replicates, seed)` so accidental default-seed collisions cannot be silently paired.
- **TimeAxis validation:** `ResamplingPlan::time_block` requires an attached `Sample::time_axis()`, strict monotonicity ($\Delta t_k > 0$ in `i128`), and constant regular spacing ($\Delta t_k = \Delta t_1$) on the selected `Rows`, rejecting cross-sectional, scrambled, duplicate, or gapped selections with `SoError::InvalidInput`.
- **Lazy $O(m)$ counter-keyed replay:** Each replicate $b \in 0..B$ derives its draws from `SoRng::replicate_stream(seed, scheme_domain_tag, b)` into caller-owned $O(m)$ scratch buffers, guaranteeing 100% Rayon thread-schedule invariance and avoiding $O(B m)$ materialized schedules.
- **Exact failure & interval contracts:** Failed replicates never drop silently (`collect_bootstrap_outcomes` deterministically reports total failure count and smallest failing replicate $b_{\min}$). `BootstrapEstimate::ci` returns `Ok(None)` for `Degenerate` and `UnstableDenominator` (except `TimeBlock` + `Bca` always returns `UnsupportedOperation`, and `OneWayCluster` with $G < 3$ + `Bca` returns `InsufficientObservations`). `bca_ci_endpoints` uses tie-unbiased mid-rank $p_0$, subnormal-safe `(loo_mean - v) / max_abs` scaling, and rejects outside-hull $p_0 \in \{0, 1\}$, zero jackknife variance, and crossed poles $1 - \hat{a}(z_0 + z_\alpha) \le 0$ with `NumericalInstability`.

## 8. Phase 4B composable HAC & panel Driscoll–Kraay (`InferenceVcov::{Hac, DriscollKraay}`)

To support serial correlation and panel cross-sectional/serial dependence across arbitrary single-stage, two-stage pullback, subgroup (`where`), and paired ratio `Estimate` expressions without storing $K \times T$ score matrices (see [influence-functions.md Section 9](../../algorithms/kernel/influence-functions.md)):

```text
so_infer
  enum HacBandwidth { FixedLags(usize), FixedBandwidth(f64), AutoNeweyWest1994, AutoAndrews1991 }
  struct HacSpec { kernel: HacKernel, bandwidth: HacBandwidth }
  HacSpec::{newey_west, newey_west_auto, andrews, with_bandwidth}
  enum InferenceVcov { Hc0, Cr0, Hac(HacSpec), DriscollKraay(HacSpec) }
  hac_kernel_weight(kernel: HacKernel, z: f64)                   -> f64
  InferenceRequest::from_vcov_kind(VcovKind::{HC0, Clustered(ssc=false), HAC, DriscollKraay})
```

- **Cached chronological `TimeAxis` index:** `Sample::with_time_axis` precomputes `sorted_root_order`, `has_duplicates`, `is_regular_distinct_grid`, and dense chronological `period_codes` once on `SampleInner` (zero bytes when no `TimeAxis` is attached).
- **Timestamp grid & subgroup contracts:** Both `Hac` and `DriscollKraay` require an attached root `TimeAxis` with $T \ge 2$ distinct regular-step timestamps ($T \ge 3$ for automatic bandwidths), rejecting missing or gapped axes (`InvalidInput`) and $L \ge T$ (`InvalidInput`). 1D `Hac` rejects duplicate timestamps (`InvalidInput`), directing panels to `DriscollKraay` (which aggregates root contributions by period via `so_linalg::group_sum_slice_coded_into`, matching one-way time `Cr0` at `FixedLags(0)` bit-for-bit). Subgroup (`Rows::filter` / `Sample::select`) contributions remain zero-padded on excluded calendar dates along the sorted root `TimeAxis`, guaranteeing exact physical lags and 0-ULP invariance to root row permutation.
- **Scale-equivariant kernels & guards:** `QuadraticSpectral` always sums all observable lags `1..=T-1` (matching Bochner PSD and R `sandwich::kernHAC`). Calendar series are equilibrated by exact power-of-two scaling across the entire binary64 exponent range (`2^-1074..f64::MAX`) before automatic bandwidth selection (`AutoAndrews1991`, `AutoNeweyWest1994`) and Neumaier-compensated lag accumulation. Unit-root/explosive autocorrelation ($|\hat{\rho}| \ge 1 - 10^{-6}$ in `AutoAndrews1991`), collapsing preliminary spectral sums (`AutoNeweyWest1994`), and non-positive long-run variance despite nonzero contributions fail loudly with `SoError::NumericalInstability` (never silently clamped to `0.0`).
- **Stage routing (`so-reg`):** `OlsStage::infer_contrasts` and `LogitStage::infer_contrasts` route `InferenceVcov::{Hac, DriscollKraay}` through `self.estimate_contrast(c)?.infer(req)` while leaving the streaming row-tiled fast path for `Hc0`/`Cr0` unchanged.

## 9. Phase 4B joint Bayesian posterior pairing & structured `EvidenceReport`

To enforce nominal joint-run pairing across Bayesian posterior parameters (preventing accidental index-based arithmetic across independent MCMC runs while preserving 2D `(n_chains, n_draws)` chain geometry for diagnostics) and unify structured, machine-readable audit output across all three paradigms:

```text
so_infer
  PosteriorDrawPlan::{new, is_same_plan, n_chains, n_draws, total_draws,
                      n_warmup, thin, seed, sampler_name, total_divergences}
  enum PosteriorStatus { Ok, Degenerate, UnstableDenominator }
  enum PosteriorIntervalKind { EqualTailed, ShortestHpd }
  PosteriorEstimate::{from_draws, plan, draws, n_chains, n_draws, label, status,
                      mean, median, sd, credible_interval, r_hat, ess_bulk,
                      ess_tail, mcse_mean, mcse_sd, evidence, neg, shift, sub_scalar,
                      rsub_scalar, scale, div_scalar, try_add, try_sub, try_mul, try_div,
                      try_zip_with, try_lincomb}
  r_hat_chains, ess_bulk_chains, ess_tail_chains, ess_basic_matrix,
  mcse_mean_chains, mcse_sd_chains, eti_samples, hdi_samples

  const EVIDENCE_SCHEMA_VERSION: u32 = 1
  enum EvidenceParadigm { FirstOrderAsymptotic, ResamplingBootstrap, BayesianPosterior }
  enum CheckOutcome { Passed, Warning, Withheld }
  struct VerifiedCheck { code, outcome, detail }
  struct UnverifiedAssumption { code, domain_scope, statement }
  enum MethodEvidence { FirstOrder { .. }, Bootstrap { .. }, Posterior { .. } }
  struct EvidenceReport { schema_version, label, paradigm, estimate,
                          std_error_or_sd, interval, method,
                          verified_checks, unverified_assumptions, diagnostics }

  Estimate::evidence(&self, request: &InferenceRequest)                    -> SoResult<EvidenceReport>
  Explanation::to_evidence_report(&self)                                   -> EvidenceReport
  BootstrapEstimate::evidence(&self, label, ci_method, confidence_level)   -> SoResult<EvidenceReport>
  PosteriorEstimate::evidence(&self, interval_kind, prob)                  -> SoResult<EvidenceReport>

so_bayes
  InferenceData::plan(&self)                                               -> &PosteriorDrawPlan
  InferenceData::posterior_estimate(&self, name: &str)                     -> SoResult<PosteriorEstimate>
```

- **Nominal posterior pairing (`Arc::ptr_eq`):** `PosteriorDrawPlan::is_same_plan` compares allocation identity, rejecting independently constructed or separately sampled MCMC runs even when `(n_chains, n_draws, n_warmup, seed)` match. Deserializing `so_bayes::InferenceData` from JSON allocates a fresh nominal `PosteriorDrawPlan` shared across parameters inside that deserialized container while remaining distinct from any other `InferenceData`.
- **Single-source-of-truth 1D chain diagnostics:** `so-infer` owns scale- and offset-invariant Vehtari et al. (2021) split rank-normalized $\hat{R}$ (with half-scaled folding when draws span `[-f64::MAX, +f64::MAX]`), FFT Bulk-ESS / Tail-ESS (`so_special::autocovariance_fft` equilibrated globally by exact power-of-two scaling), `ess_basic_matrix`, `mcse_mean`, `mcse_sd`, `eti_samples`, and overflow-safe Chen–Shao shortest contiguous `hdi_samples`. `so-bayes::diagnostics` delegates directly to `so-infer` with zero duplicated diagnostic logic.
- **Bayesian ratio singularity guard:** `PosteriorEstimate::try_div` rejects any exact-zero denominator draw with `SoError::NumericalInstability` naming `(chain, draw)` (never dropping draws), and flags zero-straddling denominators (`min < 0 < max`, inducing Cauchy tails with undefined expectation/variance) as `PosteriorStatus::UnstableDenominator`, withholding `credible_interval`, `mcse_mean`, and `mcse_sd` (`Ok(None)`) while keeping `draws()`, `median()`, and `r_hat()` inspectable.
- **Structured `EvidenceReport` (`serde`):** Materialized lazily with zero hot-path overhead on arithmetic. Enforces strictly disjoint `verified_checks` (mechanically verified runtime invariants) vs `unverified_assumptions` (untestable scientific/sampling responsibilities), emits finite JSON-safe floats across all fields (mapping non-finite split-$\hat{R}$ on stuck chains to `None` with a `Warning` diagnostic and rejecting overflowing SDs with `NumericalInstability`), and never serializes raw unit IDs, cluster IDs, timestamps, contributions, replicates, or posterior draw arrays.

## 10. Phase 5A external independent estimator plugin contract

External Rust crates outside the StatOxide workspace can build single-stage, multi-stage (`UpstreamPullback` + `GeneratedColumn`), paired resampling (`ResamplingPlan`), and Bayesian posterior (`PosteriorDrawPlan` + `PosteriorEstimate`) estimators by depending exclusively on `{so-core, so-linalg, so-special, so-infer}` with zero edits to any StatOxide domain crate:

```text
so_infer
  Rows::validate_regular_time_axis(&self) -> SoResult<u64>
```

- **Zero-leakage regular time-axis check:** `Rows::validate_regular_time_axis` verifies in $O(m)$ time with zero heap allocations that an explicit `TimeAxis` is attached, `self.len() >= 2`, and timestamps in local `Rows` order are strictly increasing with constant positive spacing $\Delta\tau \in [1, \text{u64::MAX}]$ via `i128` differences (handling `[i64::MIN, i64::MAX]` -> `u64::MAX`) without exposing raw unit IDs or raw timestamps. `ResamplingPlan::new` (`TimeBlock`) delegates directly to this method.
- **Compiler-enforced two-crate verification:** [phase5_external_plugin.rs](../../../../crates/statoxide/tests/phase5_external_plugin.rs) compiles a standalone `#![forbid(unsafe_code)]` external `rlib` (`ext_poisson_plugin`, canonical Poisson log-link QMLE Stage-1) linked strictly against `{so_core, so_linalg, so_special, so_infer}` (no domain crates in `--extern`), then links a downstream consumer binary composing it directly with unmodified `so-stats` and `so-reg` across training-sample score identities, counterfactual IRD/IRR, Stage-2 generated-regressor OLS, `HC0`/`CR0`/`HAC`/`DriscollKraay`, paired IID & cluster BCa bootstrap, Laplace posterior pairing, and `EvidenceReport` JSON round-trips.

## 11. Paired time-series & panel calendar-block resampling (`BlockBootstrapPlan`)

`so-infer` unifies 1D time-series and multi-unit panel calendar-block resampling under a single nominal plan type while preserving zero `rayon` dependency and zero extra bytes on `ResamplingPlanInner`:

```text
so_infer
  pub type BlockBootstrapPlan = ResamplingPlan;
  enum ResamplingScheme { IidUnits, OneWayCluster, TimeBlock(TimeBlockKind), PanelTimeBlock(TimeBlockKind) }
  TimeBlockKind::domain_tag(self)                                                 -> u64
  draw_time_block_replicate_indices(kind, n, seed, replicate_idx, scratch)        -> SoResult<()>
  ResamplingPlan::{moving_block, circular_block, stationary_block,
                   panel_time_block, n_time_periods}
  BootstrapEstimate::with_ratio_check(self)                                       -> Self

so_stats
  bootstrap_sd_with_plan(plan, data)                                              -> SoResult<BootstrapEstimate>
  bootstrap_subgroup_sd_with_plan(plan, subgroup_rows, subgroup_data)             -> SoResult<BootstrapEstimate>

so_tsa
  bootstrap_sharpe_with_plan(plan, returns, risk_free, periods_per_year)          -> SoResult<BootstrapEstimate>
  bootstrap_acf_with_plan(plan, series, lag)                                      -> SoResult<BootstrapEstimate>
```

- **Two separated `TimeAxis` topologies:**
  - `TimeBlock(kind)` requires strictly increasing regular timestamps ($\Delta\tau_t \equiv \Delta\tau > 0$ in `i128`, $m = T \ge 2$). Duplicate timestamps fail with `SoError::InvalidInput` directing panel callers to `ResamplingPlan::panel_time_block`.
  - `PanelTimeBlock(kind)` (Gonçalves 2011) groups `rows` chronologically into $T \ge 2$ distinct regular calendar periods $\tau_{(0)} < \dots < \tau_{(T-1)}$ ($\tau_{(t)} - \tau_{(t-1)} \equiv \Delta\tau > 0$) stored in `ResamplingPlanInner`'s CSR group buffers with frozen stream tags `0x534F_504C_414E_0006..0008`. Block lengths are validated in distinct calendar periods $T$ (`1 <= L <= T` or `avg_block_len >= 1.0`). Because each period $t$ receives a single multiplicity $\mu_t^{*(b)}$ assigned identically to all rows in $\mathcal{I}_t$, panel bootstrap estimates are invariant to arbitrary row permutations of the panel table.
- **Unconditional BCa rejection under serial dependence:** Both `TimeBlock` and `PanelTimeBlock` return `jackknife_units() == None` and unconditionally reject `BootstrapCiMethod::Bca` with `SoError::UnsupportedOperation` (even on `Degenerate` or `UnstableDenominator` estimates), retaining `Percentile`, `Basic`, `Normal`, and `NormalBiasCorrected`.
- **Single-source block draws & plateau guards:** `draw_time_block_replicate_indices` guarantees bit-identical draws between `so_tsa::{moving,circular,stationary}_bootstrap`, streaming `spa_test`/`model_confidence_set`, and 1D `ResamplingPlan::time_block`. Domain volatility, Sharpe, mean, and Künsch Blocks-of-Blocks ACF producers enforce an exact `active_min == active_max` guard before computing deviations so constant resampled plateaus yield exact `active_min` (mean), `0.0` (SD), or `SoError::NumericalInstability` (Sharpe / ACF) instead of 1-ULP rounding artifacts.
- **Python surface (`statoxide.infer`):** `Sample.resampling_plan` supports `"panel_moving_block"`, `"panel_circular_block"`, and `"panel_stationary_block"`; `ResamplingPlan` exposes `n_time_periods`, `sd`, `sd_values`, `sharpe`, `sharpe_values`, `acf`, and `acf_values`; `BootstrapEstimate` exposes `replicates` and `bias`.

## 12. Cross-domain producer disclosures & counting-process subject mapping

To support `so-causal` (`DmlPlr`, `DmlIrm`), `so-panel` (`PreparedFeOls`, `FeOlsModel`), and `so-survival` (`CoxPhModel`, `CoxTimeVarying`) without changing `EVIDENCE_SCHEMA_VERSION = 1` or public `LeafInfo`, `so-infer` exposes two small kernel seams:

```text
so_infer
  Rows::map_unit_ids_to_local(&self, unit_ids: &[i64]) -> SoResult<Vec<usize>>
  Estimate::with_evidence_disclosures(
      self,
      verified_checks: Vec<VerifiedCheck>,
      unverified_assumptions: Vec<UnverifiedAssumption>,
  ) -> SoResult<Self>
```

- **Zero-hot-path-cost disclosures:** Internal `LeafRecord` stores `Arc<[VerifiedCheck]>` and `Arc<[UnverifiedAssumption]>` initialized from static empty `Arc<[]>` slices when unannotated. `Estimate::with_evidence_disclosures` validates non-empty fields and strict code disjointness (including against reserved kernel check/assumption codes) on a single leaf. Shared `StageIdentity` merges deduplicate by `code` with outcome lattice `Withheld > Warning > Passed`; `Estimate::explain` and `EvidenceReport` deduplicate across distinct leaves by `(code, detail)` for checks and `code` for assumptions, rejecting any cross-leaf check/assumption code collision.
- **Arbitrary-multiplicity subject mapping:** `Rows::map_unit_ids_to_local` maps episode-level `subject_unit_ids` (duplicates permitted) into local row indices `0..self.len()`, rejecting any ID absent from `self` with `SoError::InvalidInput` without exposing raw root unit identifiers.
- **Python surface (`statoxide.infer`):** Exposes `Sample.{dml_plr, dml_irm, fe_ols, fe_ols_xy, prepare_fe_ols_xy, cox_ph, cox_ph_formula, cox_time_varying}` and `PreparedFeOls.{estimate_outcome, estimate_outcome_all}` backed directly by the native Rust domain producers.

## 13. Lightweight 1D Slice HAC Mean Inference (`hac_mean_test`)

For tight rolling and cross-sectional time-series loops that do not need a `Sample` / `TimeAxis` graph, `so-infer` exposes a direct slice entry point sharing the exact same internal 1D HAC reducer (`reduce_hac_1d_normalized`) used by `Estimate::infer`:

```text
so_infer
  pub struct MeanHacResult { mean, se, t_stat, p_value, long_run_variance, bandwidth, n }
  pub fn hac_mean_test(x: &[f64], spec: HacSpec, small_sample_adjust: bool) -> SoResult<MeanHacResult>
```

- **Zero-allocation fast path (`n <= 512`):** Uses Sterbenz-anchored two-step compensated centering into a single equilibrated stack buffer (`[0.0_f64; 256]` / `[0.0_f64; 512]`, spilling to `Vec` only for `n > 512`) while preserving existing `HacSpec { kernel, bandwidth }` struct-literal compatibility and matching `Estimate::infer` under huge constant offsets (`1e15 + eps`) and subnormal scales.
- **Optional $n / (n - 1)$ finite-sample adjustment:** When `small_sample_adjust == true`, scales the long-run variance by $n / (n - 1)$ (matching R `sandwich::NeweyWest(lm(x ~ 1), prewhite = FALSE, adjust = TRUE)` so `FixedLags(0)` matches the IID sample mean $t$-statistic to machine precision); when `false`, matches raw unadjusted HAC (`adjust = FALSE`).
- **Explicit failure guards:** Rejects $n < 2$, non-finite entries, constant (zero-variance) slices, invalid bandwidth/lag specs (`FixedLags(l)` with `l >= n`, automatic bandwidths with `n < 3`, non-positive `FixedBandwidth`), non-positive kernel variance, and overflowing non-finite `se` or `long_run_variance`.
