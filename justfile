# StatOxide workspace task runner (cross-platform: Linux, macOS, Windows).
# Install `just` via `cargo install just` or your system package manager.

set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

export CARGO_BUILD_JOBS := env_var_or_default("CARGO_BUILD_JOBS", "4")
export RAYON_NUM_THREADS := env_var_or_default("RAYON_NUM_THREADS", "4")

python := if os_family() == "windows" { "python" } else { "python3" }
uv_py := "uv run --project py-statoxide --no-sync"
uv_bench := "uv run --project benches --no-sync"

# Show all available recipes
default:
    @just --list

# Sync Python development environment (`maturin`, `pytest`, `ruff`)
sync:
    uv --directory py-statoxide sync --extra dev

# Sync isolated Python 3.12 oracle & mature-rival environment (`benches/.venv`)
sync-oracles:
    uv --directory benches sync --python 3.12

# Build the `--release` `so-py` Python extension into the local `uv` venv
build:
    {{python}} -c "import glob, os; [os.remove(p) for pat in ('py-statoxide/statoxide/_core*.so', 'py-statoxide/statoxide/_core*.pyd') for p in glob.glob(pat)]"
    uv --directory py-statoxide run --no-sync maturin develop --release

# Build the debug `so-py` Python extension into the local `uv` venv
build-dev:
    {{python}} -c "import glob, os; [os.remove(p) for pat in ('py-statoxide/statoxide/_core*.so', 'py-statoxide/statoxide/_core*.pyd') for p in glob.glob(pat)]"
    uv --directory py-statoxide run --no-sync maturin develop

# Verify Rust formatting across the entire workspace
fmt:
    cargo fmt --all -- --check

# Run strict Rust Clippy (`-D warnings`) and Python `ruff` checks (incl. `tools/` and `benches/`)
lint:
    cargo clippy --workspace --lib --no-deps -- -D warnings
    {{uv_py}} ruff check --config py-statoxide/pyproject.toml py-statoxide/statoxide/ py-statoxide/tests/ benches/ tools/

# Audit third-party licenses, RustSec advisories, banned crates, and sources
deny:
    {{python}} -c "import pathlib, subprocess; pathlib.Path('Cargo.lock').exists() or subprocess.check_call(['cargo', 'generate-lockfile', '-q'])"
    cargo update --dry-run -q
    cargo deny fetch db index
    cargo deny check advisories bans sources licenses

# Enforce 3-tier DAG, unsafe allowlist, lint ratchet, diff-guard, and OSS hygiene
policy:
    {{python}} tools/check_policy.py

# Verify rustdoc builds with zero warnings and zero broken intra-doc links
doc-check:
    {{python}} -c "import os, subprocess; env = {**os.environ, 'RUSTDOCFLAGS': '-D warnings'}; subprocess.check_call(['cargo', 'doc', '--workspace', '--exclude', 'so-py', '--no-deps'], env=env)"

# Run all static checks (`fmt`, `lint`, `deny`, `policy`, and `cargo check --workspace`)
check: fmt lint deny policy
    cargo check --workspace

# Run all Rust unit and integration tests (excluding the PyO3 cdylib `so-py`)
test-rust:
    cargo test --workspace --exclude so-py

# Run tests for a single workspace crate (e.g., `just test-crate so-infer`)
test-crate crate:
    cargo test -p {{crate}}

# Run Python unit, Arrow PyCapsule, and surface parity tests (non-oracle)
test-py:
    uv --directory py-statoxide run --no-sync pytest tests/ --ignore=tests/oracles -m "not oracle" -q

# Run Rust workspace tests followed by Python non-oracle tests
test: test-rust test-py

# Run live external Python/R ecosystem oracle parity tests (`pytest -m oracle`) via `benches/` uv env
oracle:
    {{uv_bench}} pytest -c py-statoxide/pyproject.toml py-statoxide/tests/ -m oracle -q

# Run full pure-Rust Layer-1 unified benchmark suite (`crates/so-bench`) with pinned threads
bench:
    {{python}} tools/run_benchmarks.py --layer rust --threads 4

# Run quick Rust Layer-1 + Python smoke benchmarks and emit JSON/Markdown reports
bench-quick:
    {{python}} tools/run_benchmarks.py --layer all --quick --threads 4

# Run the full Python macro & mature-rival benchmark suite (`benches/`) with pinned threads
bench-macro:
    {{python}} tools/run_benchmarks.py --layer py --threads 4

# Audit ecosystem coverage matrix, crate registry, Rust/Py benches, and oracle counts
coverage-audit:
    {{python}} tools/coverage_report.py --verify --json target/coverage/ecosystem-coverage.json --markdown target/coverage/ecosystem-coverage.md

# Collect Rust line coverage into `target/coverage/rust.lcov` via `cargo-llvm-cov`
cov-rust:
    {{python}} -c "import pathlib, subprocess, sys; pathlib.Path('target/coverage').mkdir(parents=True, exist_ok=True); probe = subprocess.run(['cargo', 'llvm-cov', '--version'], capture_output=True); sys.exit('error: cargo-llvm-cov is not installed. Install it via: cargo install cargo-llvm-cov') if probe.returncode != 0 else None; raise SystemExit(subprocess.call(['cargo', 'llvm-cov', '--workspace', '--exclude', 'so-py', '--lcov', '--output-path', 'target/coverage/rust.lcov']))"

# Collect Python surface test coverage into `target/coverage/` via `pytest-cov`
cov-py:
    uv --directory py-statoxide run --no-sync python -c "import importlib.util, pathlib, subprocess, sys; pathlib.Path('../target/coverage').mkdir(parents=True, exist_ok=True); sys.exit('error: pytest-cov is not installed in py-statoxide/.venv. Install it via: uv --directory py-statoxide pip install pytest-cov') if importlib.util.find_spec('pytest_cov') is None else None; raise SystemExit(subprocess.call([sys.executable, '-m', 'pytest', 'tests/', '--ignore=tests/oracles', '-m', 'not oracle', '--cov=statoxide', '--cov-report=term-missing', '--cov-report=xml:../target/coverage/python-coverage.xml', '--cov-report=html:../target/coverage/python-htmlcov', '-q']))"

# Build and verify the static documentation site in git-ignored `target/docs-site/`
docs-site:
    {{python}} tools/build_docs_site.py --verify

# Remove Cargo build artifacts in `target/`
clean-target:
    cargo clean
