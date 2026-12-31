# Contributing for R Statisticians (Zero Rust Required)

Most frontier methods in statistics, biostatistics, and econometrics are invented and prototyped in **R**. You do **not** need to learn Rust, C++, PyO3, or `savvy` to contribute to StatOxide — or to accelerate your own R research package with StatOxide's engine.

This guide walks through **three zero-Rust pathways** designed specifically for applied and methodological R researchers.

---

## Pathway 1: Submit a Pure-R Paper Method (Automated `so-r2` Verification)

If you have a newly published or classic statistical estimator written in pure R, you can contribute it to StatOxide without writing a single line of Rust:

1. **Open a method submission issue** using the [Submit an R Statistical Method / Paper](https://github.com/EthanNOV56/StatOxide/issues/new?template=submit-r-method.yml) template, **or** open a Pull Request adding your self-contained `.R` script under `contrib/r-methods/<method_name>.R` (see [`contrib/r-methods/README.md`](https://github.com/EthanNOV56/StatOxide/blob/main/contrib/r-methods/README.md)).
2. **Include a deterministic toy check & external oracle:**
   - A small seeded simulation (e.g., `set.seed(42)`) printing key point estimates, standard errors, or log-likelihoods;
   - Either a CRAN reference package (tested as an external black-box oracle) or an analytical / Monte Carlo ground truth.
3. **Automated CI Audit (`so-r2`):**
   - When you open a PR under `contrib/r-methods/`, GitHub Actions automatically runs `so-r2 audit` and `so-r2 translate` on your R script and reports loop hotspots, automatic-differentiation eligibility (`ForwardDual`, `ReverseGraph`, or 2nd-order `HyperDual` Hessians), automatic numerical hardening rewrites (`logsumexp`, `softplus`, `log1mexp`), and estimated speedups — right inside the PR summary!
4. **Absorption & Academic Credit:**
   - Maintainers handle Rust integration, Python/R surface parity, and benchmark archival.
   - You receive formal git attribution (`Co-authored-by`), algorithm documentation credit, and literature citation in StatOxide's docs.

### Clean-Room License Rule

StatOxide is dual-licensed **`MIT OR Apache-2.0`**, so GPL/LGPL source code cannot be copied into the repository:

- **Your own R code or MIT / BSD-3 / Apache-2.0 code (Tier A):** Submit directly with clear author and license headers.
- **Methods whose reference CRAN package is GPL (Tier B):** Write a fresh, clean-room R implementation strictly from the paper's mathematical equations, and list the GPL CRAN package strictly as an external black-box numerical oracle.

---

## Pathway 2: Accelerate & Publish Your *Own* CRAN / R-universe Package (`so-r2`)

Many methodological researchers want full authorship, citation ownership, and independent CRAN/R-universe maintenance for their paper's companion package rather than merging into a larger monorepo.

StatOxide's **`so-r2` 2.0** compiler lets you keep writing clean R while shipping a **zero-`unsafe`, pure-Rust, multi-threaded R (and optional Python) package under your own name**:

### Step 1: Audit Your Existing R Code (Pure Static Analysis, No `Rscript` Needed)

```bash
cargo install so-r2
so-r2 audit ./R/
```

`so-r2 audit` reports per-function loop depth, hotspot categories (`sequential_loop`, `numerical_optim`, `matrix_heavy`, `resampling_apply`), whether your `optim()` / `nlminb()` objectives qualify for exact analytical `ReverseGraph` or 2nd-order `HyperDual` Hessians, and where numerical hardening (`logsumexp`, `softplus`, `expit`) prevents overflow.

### Step 2: Write Clean, `so-r2`-Friendly R

`so-r2` 2.0 natively translates a broad numerical R subset — already verified end-to-end across **12 premier-journal 2020–2024 papers** (*AER*, *Econometrica*, *REStud*, *JASA*, *JRSS-B*, *Biometrika*, *AoS*, *JoE*) with **1.2x–44.7x** speedups over R 4.6.2:

- **Optimizers & root-finders:** `optim(..., method = "BFGS" | "L-BFGS-B", hessian = TRUE)`, `nlminb`, `nlm`, `constrOptim`, `optimize`, `uniroot`, `integrate`
- **Linear algebra & stats:** `%*%`, `crossprod`, `tcrossprod`, `solve`, `qr.solve`, `chol`, `svd`, `eigen(..., symmetric = TRUE)`, `det`, `determinant`, `rowSums`, `colSums`, `rowMeans`, `colMeans`, `outer`, `lm.fit`, `glm.fit`, `model.matrix`
- **Vectorized math & distributions:** `dnorm`/`pnorm`/`qnorm`, `dt`, `dgamma`, `dpois`, `dbinom`, `log`, `exp`, `log1p`, `expm1`, `ifelse`, `cumsum`, `sort`, `order`, `which`, `is.na`, `na.omit`, `rnorm`, `runif`
- **Resampling & S3 packages:** multi-file `R/*.R` call graphs, S3 methods (`predict.<cls>`, `vcov.<cls>`, `summary.<cls>`, `confint.<cls>`), and `apply` / `sapply` / `lapply` / `vapply` (automatically parallelized via Rayon + deterministic split RNG streams when `--parallel` is passed!)

### Step 3: Scaffold a Ready-to-Build R (+ Optional Python) Package

```bash
# Emit a turnkey savvy-based R package (plus optional PyO3 Python wheel!)
so-r2 scaffold-rpkg ./my_method_R \
  --out ./my_fast_pkg \
  --pkg-name myfastpkg \
  --ad-mode auto \
  --parallel \
  --emit-savvy \
  --emit-pyo3
```

This generates `DESCRIPTION`, `NAMESPACE` (with `S3method` exports), `src/Makevars`, `#![forbid(unsafe_code)]` Rust `#[savvy]` shims, and idiomatic `R/` wrappers — ready to install locally with `R CMD INSTALL` or publish to R-universe / CRAN.

> [!TIP]
> **Automatic Sandwich / Clustered / Multi-Stage SEs:** Pass `--infer-adapter` during `so-r2 translate` to emit an AutoInfer 2.0 adapter (`so-infer`) so your custom M-estimator automatically supports HC0–HC3, two-way clustering, HAC, CR2, and two-stage uncertainty propagation without hand-coding sandwich variance formulas.

---

## Pathway 3: Pure-R Contributions to `r-statoxide`

If you want to improve StatOxide directly for everyday R users, [`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide) welcomes pure-R PRs (no Rust edits required):

1. **Cross-Ecosystem Academic Oracles (`tests/testthat/`):** Add `testthat` tests validating StatOxide estimators against gold-standard CRAN packages (`mgcv`, `lme4`, `glmmTMB`, `survey`, `spatialreg`, `lavaan`, `mirt`, `survival`, `mstate`, `metafor`, `netmeta`, `pROC`, `dbarts`, `refund`, `gamlss`) on classic datasets or difficult edge cases.
2. **R Ergonomics & S3 Polish (`R/*.R`):** Improve formula ergonomics, `print` / `summary` / `confint` / `predict` / `so_tidy` / `so_glance` formatting, and default arguments so R users migrating from base R, `fixest`, `mgcv`, or `survey` feel immediately at home.
3. **Vignettes & Case Studies:** Contribute reproducible empirical walkthroughs (e.g., replicating an econometrics or biostatistics textbook chapter or paper table using `statoxide`).
4. **Numerical Boundary Bug Reports:** Open a [Numerical Bug](https://github.com/EthanNOV56/StatOxide/issues/new?template=numerical-bug.yml) with a 10-line R `reprex` whenever you find extreme scaling, near-collinearity, small-sample, or tail-probability edge cases.

---

## Where to Go Next

- **Full Contribution Guide:** [`CONTRIBUTING.md`](https://github.com/EthanNOV56/StatOxide/blob/main/CONTRIBUTING.md)
- **`so-r2` Compiler Specification:** [`docs/developer/specifications/surface/so-r2.md`](../developer/specifications/surface/so-r2.md)
- **Companion R Package (`r-statoxide`):** [`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide)
- **Interactive Browser Playground (No Install):** [WASM Playground](https://statoxide.ethannov56.dev/playground/)
