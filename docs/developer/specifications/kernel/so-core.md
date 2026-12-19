# `so-core` Crate Specification

- **Tier:** `kernel` (Rank 0, workspace root primitive crate)
- **Status:** Shipped (`0.4.0`) (Wave 1)
- **Source Root:** [crates/so-core/src/lib.rs](../../../../crates/so-core/src/lib.rs)
- **Related Design:** [Architecture Overview](../../architecture/overview.md) &bull; [ADR-001](../../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [Verification & Oracles](../../architecture/verification-and-oracles.md)

---

## 1. Scope & Non-Goals

`so-core` defines the dependency-free foundational contracts shared by every kernel, modeling domain, and surface crate in StatOxide.

### In Scope
1. **Typed Error Taxonomy (`error`):** Canonical `SoError` enum and `SoResult<T>` alias eliminating panics and silent numerical corruption across the workspace.
2. **Missing-Data & Domain Validation Policies (`policy`):** `MissingPolicy` (`Propagate`, `Omit`, `Raise`) and scalar/slice validation helpers (`validate_finite_slice`, `validate_non_empty`, `validate_positive`, `validate_non_negative`, `validate_probability`).
3. **Deterministic Stream-Splittable PRNG (`rng`):** `SoRng` backed by a self-owned, zero-dependency, bit-frozen pure-Rust RFC 8439 ChaCha8 engine (64-bit block counter + 64-bit stream nonce) with SplitMix64 key/stream expansion, order-independent `split_stream` and counter-keyed `replicate_stream`, exact open-interval `(0, 1)` variates, 64-bit Lemire unbiased integer range sampling, and deterministic resampling / K-fold splitting primitives.
4. **Zero-Copy Tabular View & Weight Contracts (`data`):** Lightweight borrowed `ColumnView<'a>` / `TableView<'a>`, serializable owned `OwnedColumn` / `Table`, deterministic lexicographical categorical encoding, and explicit `Weights` semantics (`Uniform`, `Frequency`, `Analytic`, `Sampling`).
5. **Unified Statistical Inference Results (`inference`):** Shared serializable types (`Alternative`, `ConfInt`, `HypothesisTest`, `HacKernel`, `VcovKind`, `CoefficientRow`, `FitDiagnostics`, `SummaryTable`) exposing consistent text (`Display`), Markdown (`to_markdown()`), and Serde JSON representations.

### Explicit Non-Goals
- **No built-in DataFrame / ETL engine:** `so-core` does not implement joins, groupby aggregations, lazy query planners, or expression DSLs. Callers prepare data in Rust slices, Polars, PyArrow, Pandas, or NumPy and pass zero-copy views.
- **No linear algebra or special functions:** Matrix math lives strictly in `so-linalg` (`linearspan`) and special functions in `so-special` (`libm`).
- **No FFI or Python types:** `pyo3`, `numpy`, and Arrow C Data Interface bindings live exclusively in `so-py`.
- **No `unsafe` code, no `build.rs`, zero workspace dependencies:** Mechanically enforced by [tools/policy.toml](../../../../tools/policy.toml).

### Allowed External Dependencies
Strictly limited to `thiserror`, `serde`, and `indexmap` (`serde` feature), with `serde_json` in `[dev-dependencies]` for serialization roundtrip tests. Zero external RNG crates (`rand`, `rand_chacha`) are used.

---

## 2. Public Rust API Contract

### 2.1 Errors & Validation (`error`, `policy`)
- `SoError`: `InvalidInput`, `DimensionMismatch`, `NonFiniteInput`, `SingularMatrix`, `ConvergenceFailure`, `InsufficientObservations`, `NumericalInstability`, `FormulaError`, `UnsupportedOperation`.
- `SoResult<T> = Result<T, SoError>`.
- `MissingPolicy`: `Propagate` (default), `Omit`, `Raise`.
- Validation functions:
  - `validate_finite_slice(name: &str, values: &[f64]) -> SoResult<()>`
  - `validate_non_empty<T>(name: &str, values: &[T]) -> SoResult<()>`
  - `validate_positive(name: &str, value: f64) -> SoResult<()>`
  - `validate_non_negative(name: &str, value: f64) -> SoResult<()>`
  - `validate_probability(name: &str, value: f64) -> SoResult<()>`

### 2.2 Deterministic PRNG (`rng`)
`SoRng` is a self-contained pure-Rust RFC 8439 ChaCha8 generator exposing inherent methods:
- `SoRng::seed(seed: u64) -> Self`, `SoRng::replicate_stream(base_seed: u64, domain_tag: u64, replicate_idx: u64) -> Self`, and `seed_value(&self) -> u64`
- `split_stream(&self, stream_id: u64) -> Self` and `split_streams(&self, count: usize) -> Vec<Self>`
- `next_u32(&mut self) -> u32`, `next_u64(&mut self) -> u64`, and `fill_bytes(&mut self, dst: &mut [u8])`
- `next_f64(&mut self) -> f64` (`[0.0, 1.0)` exact 53-bit dyadic) and `next_f64_open01(&mut self) -> f64` (`(0.0, 1.0)` symmetric 52-bit midpoint grid)
- `gen_range_u64(&mut self, upper: u64) -> SoResult<u64>` and `gen_range_usize(&mut self, upper: usize) -> SoResult<usize>` (64-bit Lemire multiply-high unbiased rejection, identical on 32-bit and 64-bit targets)
- `uniform(&mut self, low: f64, high: f64) -> SoResult<f64>` (`[low, high)`)
- `standard_normal(&mut self) -> f64` (Marsaglia polar method with cached paired draw)
- `standard_exponential(&mut self) -> f64` (`-self.next_f64_open01().ln()`, strictly positive and finite)
- `shuffle<T>(&mut self, slice: &mut [T])` (backward Fisher–Yates over 64-bit Lemire range sampling)
- `sample_indices_with_replacement(&mut self, n: usize, k: usize) -> SoResult<Vec<usize>>`
- `sample_indices_without_replacement(&mut self, n: usize, k: usize) -> SoResult<Vec<usize>>`
- `kfold_indices(&mut self, n: usize, k: usize) -> SoResult<Vec<Vec<usize>>>`
- `stratified_kfold_indices<T: Ord>(&mut self, strata: &[T], k: usize) -> SoResult<Vec<Vec<usize>>>`

### 2.3 Columnar Views, Tables & Weights (`data`)
- `ColumnView<'a>` (`Copy`): `F64(&'a [f64])`, `I64(&'a [i64])`, `Bool(&'a [bool])`, `Categorical { codes: &'a [i32], levels: &'a [String] }`. Provides `len`, `is_empty`, `dtype_name`, `as_f64`, `as_i64`, `as_bool`, `as_categorical`.
- `OwnedColumn` (`Serialize`, `Deserialize`): `F64(Vec<f64>)`, `I64(Vec<i64>)`, `Bool(Vec<bool>)`, `Categorical { codes: Vec<i32>, levels: Vec<String> }`. Provides `as_view`, `from_strings(&[&str]) -> Self`, and `categorical(codes, levels) -> SoResult<Self>`.
- `TableView<'a>` and `Table` (`Serialize`, `Deserialize`): backed by `IndexMap` to preserve insertion order. Enforce equal row counts across all columns (`SoError::DimensionMismatch`) and expose `insert`, `with_column`, `from_columns`, `nrows`, `ncols`, `is_empty`, `contains_column`, `column`, `f64_column`, `i64_column`, `bool_column`, `categorical_column`, `column_names`, plus `Table::as_view` and `Table::validate`.
- `Weights` (`Serialize`, `Deserialize`): `Uniform` (default), `Frequency(Vec<f64>)`, `Analytic(Vec<f64>)`, `Sampling(Vec<f64>)`. Validated constructors (`frequency`, `analytic`, `sampling`) and `validate` / `validate_len` / `sum` / `normalized` enforce finiteness, non-negativity, strictly positive finite sum, and alignment with `n_obs`.

### 2.4 Unified Inference Contracts (`inference`)
All structs and enums derive `Debug, Clone, PartialEq, Serialize, Deserialize`:
- `Alternative`: `TwoSided` (default), `Less`, `Greater`.
- `ConfInt`: `{ lower, upper, level }` with validated `ConfInt::new`, `contains(x)`, and `width()`.
- `HypothesisTest`: `{ test_name, statistic, p_value, df, alternative, estimate, null_value, conf_int }` with `rejects_at(alpha)` and `Display`.
- `HacKernel`: `Bartlett` (default), `Parzen`, `QuadraticSpectral`.
- `VcovKind`: `Homoskedastic` (default), `HC0`, `HC1`, `HC2`, `HC3`, `HC4`, `HAC { kernel, lags }`, `Clustered { groups, small_sample_correction }`, `DriscollKraay { lags }`, `Bootstrap { n_boot, seed }`.
- `CoefficientRow`: `{ name, estimate, std_error, statistic, p_value, conf_int }`.
- `FitDiagnostics`: `{ n_obs, df_model, df_resid, log_likelihood, aic, bic, r_squared, adj_r_squared, converged, iterations }`.
- `SummaryTable`: `{ title, metadata, rows, notes }` with aligned plain-text `Display` and GitHub-Flavored Markdown `to_markdown()`.

---

## 3. Mathematical & Numerical Invariants

1. **Cross-Platform Bitwise RNG Reproducibility:**
   - Core state uses RFC 8439 ChaCha8 (4 double-rounds over a 16-word state with constants `"expand 32-byte k"`, an 8-word key, a full 64-bit block counter for a $2^{70}$-byte single-stream period, and a 64-bit stream nonce).
   - 64-bit seeds expand deterministically via 4 steps of SplitMix64 using integer bit shifts into an endian-agnostic `[u32; 8]` key.
   - Stream splitting (`split_stream`) mixes `(base_seed, stream_id)` asymmetrically with `0x9E37_79B9_7F4A_7C15` and `0xD1B5_4A32_D192_ED03`; counter-keyed parallel resampling (`replicate_stream`) derives a domain-separated key from `key_seed = mix_stream_seed(base_seed, domain_tag)`, a 64-bit stream nonce from `(domain_tag, replicate_idx)` with `0x94D0_49BB_1331_11EB`, and a per-replicate `seed_value() = mix_stream_seed(key_seed, stream_nonce)` so nested `split_stream`/`split_streams` calls remain independent across replicates. Both are pure functions invariant to parent draw history and Rayon thread scheduling.
   - `next_f64()` maps the upper 53 bits of `next_u64()` via exact multiplication by $2^{-53}$ into $[0, 1)$; `next_f64_open01()` maps the upper 52 bits onto the symmetric midpoint grid $((k + 0.5) \cdot 2^{-52}) \subset [2^{-53}, 1 - 2^{-53}]$ in one `u64` draw with zero rejection loops, exact reflection symmetry $1 - U \stackrel{d}{=} U$, and guaranteed $0.0 < U < 1.0$ and $1.0 - U \ge 2^{-53}$.
   - `gen_range_u64(upper)` uses 64-bit Lemire (2019) multiply-high unbiased rejection (`u128` product, division-free fast path, zero words consumed when `upper == 1`); `gen_range_usize`, backward Fisher–Yates `shuffle`, and index samplers route through `gen_range_u64` for exact bit-identity between 32-bit (`wasm32`) and 64-bit targets.
   - `uniform(low, high)` avoids `high - low` overflow on extreme finite spans via half-scaling and clamps rare IEEE-754 upward rounding via `high.next_down()` so outputs strictly satisfy `low <= x < high`.
   - `standard_normal()` uses the Marsaglia polar transform ($S = U^2 + V^2 \in (0, 1)$), avoiding transcendental `sin`/`cos` libm divergence; `standard_exponential()` evaluates `-self.next_f64_open01().ln()`, guaranteeing strictly positive finite variates.
2. **Deterministic Categorical & Fold Ordering:**
   - `OwnedColumn::from_strings` collects levels via `BTreeSet`, guaranteeing lexicographical level order and stable integer codes independent of hash randomization.
   - `kfold_indices` and `stratified_kfold_indices` produce exact partitions of `0..n` with fold sizes differing by at most 1; stratified splitting groups strata via `BTreeMap` and distributes round-robin so both per-stratum counts and total fold sizes remain balanced. Returned fold indices are sorted ascending for cache-friendly sequential scans.
3. **Strict Zero-Panic & Non-Silent Failure Invariants:**
   - All fallible invariants (`NaN`/`Inf`, empty populations, `k > n`, `k < 2`, `low >= high`, mismatched column lengths, negative or zero-sum weights, invalid CI bounds/levels) return typed `SoError` variants.
   - Production code compiles under `#![forbid(unsafe_code)]` and the workspace strict lint ratchet with zero `unwrap`/`expect`/`panic!` calls and zero stdout/stderr writes.

---

## 4. Surface Exposure Contract

- **Pure-Rust Umbrella (`statoxide`):** Re-exports `so-core` error, policy, RNG, data view, weight, and inference types unconditionally (always available regardless of domain Cargo features).
- **Python Facade (`so-py` / `py-statoxide/`):**
  - Maps `SoError` variants to `statoxide.StatOxideError` / typed Python exceptions at the PyO3 boundary.
  - Borrows contiguous NumPy arrays and Arrow PyCapsule columns (`__arrow_c_array__` / `__arrow_c_stream__` for Polars, PyArrow, and Pandas) directly into `ColumnView` / `TableView` without copying before releasing the GIL (`py.detach`).
  - Exposes `version()`, `__version__`, `StatOxideError`, and `ingest_table_summary` at top level alongside structured summary/result outputs across all 14 Python submodules.

---

## 5. Verification Plan

Because `so-core` provides foundational contracts rather than asymptotic statistical estimators, verification focuses on deterministic invariants, boundary-condition soundness, and serialization compatibility:

1. **RNG Determinism, Bit-Frozen Vectors & Distribution Sanity:**
   - RFC 8439 §2.1.1 quarter-round and §2.3.2 ChaCha20 block self-checks on the shared block kernel.
   - Pinned bit-frozen `SoRng::seed(42)` vectors (`next_u32`, `next_u64`, IEEE-754 `next_f64` and `next_f64_open01` bits, 4 KiB `fill_bytes` SHA-256 digest, `gen_range_u64(100)`, `shuffle(16)`, `standard_normal`, `standard_exponential`, `split_stream`, and `replicate_stream`).
   - Word-stream block-crossing consistency (`pos == 15`), partial-word `fill_bytes` alignment, exact `next_f64_open01` endpoint bounds, 0-draw singleton range/shuffle invariants, adversarial slow-path Lemire bounds (`(2^64 / 3) + 1`, `u64::MAX`), and $\chi^2$ uniformity tests.
   - Exact bitwise equality across repeated seeds and across `split_stream(k)` vs `split_streams(n)[k]` before/after parent draws, plus asymmetric nested splitting (`split(1).split(2) != split(2).split(1)`).
   - Empirical moment checks on `standard_normal()` ($\hat{\mu} \approx 0, \hat{\sigma}^2 \approx 1$) and `standard_exponential()` ($\hat{\mu} \approx 1$), strict interval bounds on `next_f64()`, `next_f64_open01()`, and `uniform(low, high)` including extreme finite ranges `[-1e308, 1e308]`, and combinatorial partition invariants on `sample_indices_without_replacement`, `kfold_indices`, and `stratified_kfold_indices`.
2. **Tabular & Weight Contract Tests:**
   - Zero-copy pointer identity between `Table::f64_column` and `Table::as_view().f64_column`.
   - Equal-length enforcement (including 0-row tables), insertion-order stability, deterministic lexicographical `from_strings`, and exhaustive rejection of non-finite, negative, empty, length-mismatched, or zero-sum weights.
3. **Inference & Serde Roundtrips:**
   - Validation of `ConfInt` and `HypothesisTest::rejects_at` boundary cases (`alpha = 0`, `NaN`, `p == alpha`).
   - Plain-text `Display` alignment and Markdown pipe-escaping in `SummaryTable`.
   - Lossless `serde_json` roundtrips for `Table`, `OwnedColumn`, `Weights`, `Alternative`, `ConfInt`, `HypothesisTest`, `HacKernel`, `VcovKind`, `CoefficientRow`, `FitDiagnostics`, and `SummaryTable`.
4. **Policy & Supply-Chain Gates:**
   - Must pass `just check` (`rustfmt`, `clippy --lib -D warnings`, `cargo deny`, `python3 tools/check_policy.py`) and `just test-rust`.

---

[Crate Specifications](../README.md) &bull; [Architecture Overview](../../architecture/overview.md) &bull; [ADR-001](../../decisions/ADR-001-first-principles-statistical-workspace.md)
