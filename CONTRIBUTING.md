# Contributing to StatOxide

Thank you for your interest in contributing to **StatOxide**! StatOxide is built for statisticians, econometricians, data scientists, and systems engineers across **R, Python, and Rust**.

---

## Only Know R? Start Here (Zero Rust Required!)

You do **not** need to know Rust, PyO3, or Cargo to make high-impact methodological or ecosystem contributions to StatOxide. Choose the path that fits your workflow:

| Pathway | Rust Needed? | What You Submit | What You Get |
| :--- | :---: | :--- | :--- |
| **1. Submit an R Paper / Method** | **None** | Pure-R `.R` script + DOI + CRAN/paper oracle via the [Submit an R Method](https://github.com/EthanNOV56/StatOxide/issues/new?template=submit-r-method.yml) form or a PR under [`contrib/r-methods/`](contrib/r-methods/README.md) | Automated `so-r2` CI audit (hotspot analysis, autodiff eligibility, speedup & parity report); official `Co-authored-by` credit & citation when absorbed into core |
| **2. Accelerate Your Own CRAN / R-universe Package** | **None** | Run `so-r2 audit` & `so-r2 scaffold-rpkg --emit-savvy --emit-pyo3` on your own R code | A standalone, zero-`unsafe`, multi-threaded R (+ optional Python) package you own and publish under your own name & authorship |
| **3. Contribute R Oracles, Ergonomics & Vignettes** | **None** | `testthat` oracle comparisons against CRAN packages, S3/formula ergonomics PRs, or vignettes in [`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide/blob/main/CONTRIBUTING.md) | Direct improvement of R practitioner UX and cross-ecosystem numerical verification |
| **4. Report a Numerical or Statistical Edge Case** | **None** | Minimal R or Python reproducible example via the [Numerical Bug](https://github.com/EthanNOV56/StatOxide/issues/new?template=numerical-bug.yml) template | Permanent regression test added to our adversarial verification corpus |

Read the full step-by-step walkthrough in [`docs/user-guide/contributing-for-r-statisticians.md`](docs/user-guide/contributing-for-r-statisticians.md).

---

## Licensing & Clean-Room Policy (Important for Academic Code)

StatOxide is dual-licensed under **`MIT OR Apache-2.0`**. Because many CRAN packages are GPL-licensed, **never copy GPL/LGPL source code into StatOxide PRs or issues**:

- **Tier A (Permissively Licensed R Code — MIT / BSD-3 / Apache-2.0):** You may submit unmodified or adapted R reference code directly with full upstream license & author attribution.
- **Tier B (Clean-Room Paper Equations + Black-Box Oracle):** If an existing reference package is GPL-licensed, write a clean-room R implementation strictly from the published paper's equations (or let maintainers implement from equations) and reference the GPL package strictly as an **external black-box test oracle** (e.g., comparing estimated coefficients, standard errors, and log-likelihoods in CI tests).

---

## Core Rust & Python Contributors

If you are contributing directly to Rust crates (`crates/so-*`), Python bindings (`crates/so-py`, `py-statoxide/`), or benchmarks (`benches/`), please read [`AGENTS.md`](AGENTS.md) and [`docs/developer/architecture/overview.md`](docs/developer/architecture/overview.md) first.

### Core Engineering Invariants

1. **Pure Safe Rust:** All library & surface crates (except the PyO3 FFI boundary `so-py`) enforce `#![forbid(unsafe_code)]`, zero `.unwrap()` / `.expect()` / `panic!()` / bare `#[allow(...)]` in library code, and zero `.mul_add()` outside `so-linalg`.
2. **Three-Tier Crate DAG:** Dependencies follow `tools/policy.toml` strictly (Kernel -> Domain -> Surface; sibling domains stay independent; `linearspan*` is isolated inside `so-linalg` and `arborsum*` inside `so-learners`).
3. **100% External Oracle Coverage:** Every new public API must ship with an external reference oracle test (live R/CRAN, SciPy/statsmodels/scikit-learn, or closed-form analytical truth) and 0 `.pyi` stub drift.
4. **Portable Performance:** All benchmarks run under portable `--release` (`RUSTFLAGS` unset) at symmetric `4T` and `1T` thread counts.

### Local Verification Commands

```bash
# 1. Formatting, Clippy & Rustdoc (zero warnings)
cargo fmt --all -- --check
cargo clippy --workspace --lib --no-deps -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --exclude so-py --no-deps

# 2. Policy & Architecture Guards (6/6)
python tools/check_policy.py

# 3. API Surface, Stub Sync & Oracle Coverage Audit
python tools/coverage_report.py --verify --no-r-repo

# 4. Python Dev Build & Tests
just build
pytest py-statoxide/tests/

# 5. Static Documentation Site & Link Integrity
python tools/build_docs_site.py --verify
```

---

## Recognition & Academic Citation

All substantive methodological, oracle, and engineering contributors are credited in `CHANGELOG.md`, git commit trailers (`Co-authored-by`), and algorithm documentation headers citing the original statistical literature. To cite StatOxide in academic work, see [`CITATION.cff`](CITATION.cff).
