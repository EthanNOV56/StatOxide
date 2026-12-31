# Community Pure-R Method Submissions (`contrib/r-methods/`)

Welcome! This directory is a **zero-Rust drop-in staging area** for statisticians and econometricians submitting pure-R algorithms or paper implementations for automated `so-r2` verification and potential StatOxide integration.

## How to Submit a Method (Zero Rust Required)

1. Add a self-contained pure-R file: `contrib/r-methods/<short_snake_case_name>.R`.
2. Include a short header comment at the top of the file:
   ```r
   # Title: <Method / Paper Name>
   # Reference: <Authors (Year), Journal, DOI>
   # Provenance: <Original (MIT OR Apache-2.0) | Tier A (MIT/BSD-3) | Tier B (Clean-room paper equations)>
   # Oracle: <External CRAN/Python package or analytical truth>
   ```
3. Keep the algorithm clean and deterministic (avoid GPL source copying; avoid hard-coded local paths).
4. Open a Pull Request! GitHub Actions (`.github/workflows/so-r2-contrib-check.yml`) will automatically run:
   - `so-r2 audit <your_file>.R` (hotspot classification, autodiff eligibility, numerical-hardening suggestions), and
   - `so-r2 translate <your_file>.R` (confirming clean `#![forbid(unsafe_code)]` Rust codegen),
   and publish the full report directly in the GitHub Actions Step Summary!

See [`CONTRIBUTING.md`](../../CONTRIBUTING.md) and [`docs/user-guide/contributing-for-r-statisticians.md`](../../docs/user-guide/contributing-for-r-statisticians.md) for the full guide.
