#!/usr/bin/env python3
"""Ecosystem coverage, benchmark registry, and symbol-level self-audit tool for StatOxide.

Zero-dependency stdlib Python 3.11+ script that inventories:
  1. Authoritative workspace crates and 3-tier topology from `tools/policy.toml`
  2. Unified pure-Rust Layer-1 benchmark suites (`crates/so-bench/src/suites/*.rs`),
     parsed benchmark case names, and layout/concurrency hints
  3. Python benchmark scripts (`benches/*.py`)
  4. Python exported symbol counts and AST-based symbol-level Oracle & Python-bench
     coverage across all non-private `.pyi` submodules (`py-statoxide/statoxide/*.pyi`,
     excluding `__init__.pyi` / `_core.pyi`) — hard-enforced at 100.0% Oracle coverage,
     0 self-only-without-rival symbols, and non-regressing rival-paired floor in `--verify`
  5. Oracle verification test files and test functions (`py-statoxide/tests/oracles/`)
  6. `docs/developer/roadmap/coverage-matrix.md` crate registry completeness and
     machine-parseable status tag breakdown (`[Shipped]`, `[Partial]`,
     `[Gap:P0]`, `[Gap:P1]`, `[Gap:P2]`, `[Anti-Goal]`)
  7. Mechanical Rust public API & cross-surface parity (`tools/rust_surface_parity.py`),
     enforcing permanent shrinking ratchets on `statoxide` umbrella re-exports,
     `so-py` <-> `.pyi` stub sync, zero missing enum variants in `so-py`, Python
     Tier-A gaps, and zero-direct-test Rust-only Tier-A APIs, plus optional read-only
     companion `r-statoxide` parity

Usage:
    python3 tools/coverage_report.py
    python3 tools/coverage_report.py --verify
    python3 tools/coverage_report.py --verify --no-r-repo --quiet
    python3 tools/coverage_report.py --verify \\
        --json target/coverage/ecosystem-coverage.json \\
        --markdown target/coverage/ecosystem-coverage.md
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tomllib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    import rust_surface_parity
except ImportError:
    from tools import rust_surface_parity  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSON_OUT = Path("target/coverage/ecosystem-coverage.json")

TIER_ORDER: tuple[str, ...] = ("kernel", "domain", "surface")

STATUS_TAGS: tuple[str, ...] = (
    "[Shipped]",
    "[Partial]",
    "[Gap:P0]",
    "[Gap:P1]",
    "[Gap:P2]",
    "[Anti-Goal]",
)

RE_STATUS_TAG = re.compile(r"\[(?:Shipped|Partial|Gap:P0|Gap:P1|Gap:P2|Anti-Goal)\]")
RE_GAP_LIKE_TAG = re.compile(r"\[Gap:[^\]]+\]")
RE_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
RE_MD_SEP_CELL = re.compile(r"^:?-{3,}:?$")

RE_RUST_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.DOTALL)
RE_RUST_UNIFIED_RUN_CASE = re.compile(
    r"\brun_case\s*\(\s*[^,]+,\s*"
    r'(?:"[^"]+"|[A-Za-z_][A-Za-z0-9_:]*)\s*,\s*'
    r'(?:"[^"]+"|[A-Za-z_][A-Za-z0-9_:]*)\s*,\s*'
    r'"([^"]+)"',
    re.DOTALL,
)
RE_RUST_RUN_CASE = re.compile(r'\b(?:run_case|bench_case)\s*\(\s*"([^"]+)"')
RE_RUST_CRITERION_CASE = re.compile(
    r'(?:\.bench_function\s*\(\s*|BenchmarkId::new\s*\(\s*)"([^"]+)"'
)
RE_RUST_BENCH_FN = re.compile(r"\bfn\s+(bench_[A-Za-z0-9_]+)\s*\(")
RE_RUST_ROW_MAJOR = re.compile(
    r"\b(?:RowMajor|mat_ref_row_major|mat_from_row_major|from_row_major_slice|"
    r"row_major|c_order|c_contiguous)\b"
)
RE_RUST_COL_MAJOR = re.compile(
    r"\b(?:ColMajor|mat_ref_col_major|mat_from_col_major|from_col_major_slice|"
    r"col_major|f_order|f_contiguous)\b"
)
RE_RUST_THREAD_SWEEP = re.compile(r"\b(?:ThreadPoolBuilder|num_threads|thread_sweep)\b")

REGISTRY_HEADING_CANON = "workspace crate coverage & benchmark registry"
EXCLUDED_AUDIT_PYI_MODULES: frozenset[str] = frozenset({"__init__", "_core"})
OPTIONAL_SURFACE_MATRIX_CRATES: frozenset[str] = frozenset({"so-wasm"})

# External mature statistical / ML ecosystem libraries that qualify a Python benchmark
# script as rival-paired (head-to-head comparison rather than self-only regression).
EXTERNAL_RIVAL_IMPORTS: frozenset[str] = frozenset(
    {
        "arch",
        "arviz",
        "blackjax",
        "catboost",
        "clarabel",
        "cmdstanpy",
        "doubleml",
        "dowhy",
        "econml",
        "lifelines",
        "lightgbm",
        "linearmodels",
        "mapie",
        "mpmath",
        "numba",
        "numpyro",
        "nutpie",
        "pyfixest",
        "pyhdfe",
        "pymc",
        "scipy",
        "sklearn",
        "sksurv",
        "statsforecast",
        "statsmodels",
        "xgboost",
    }
)
EXTERNAL_RIVAL_CLIS: frozenset[str] = frozenset({"Rscript", "julia", "cmdstan"})

# Mechanical non-regressing floor for rival-paired `.pyi` benchmark coverage (`--verify`).
# Raise whenever new Tier-A rival-paired benchmarks land; never lower.
MIN_RIVAL_PAIRED_BENCH_SYMBOLS: int = 150
BENCH_RATCHET_REL_PATH: Path = Path("tools/bench_coverage_ratchet.json")

# Map workspace crate names to their corresponding `py-statoxide/statoxide/<mod>.pyi` stub.
CRATE_TO_PYI_MODULE: dict[str, str] = {
    "so-special": "special",
    "so-linalg": "linalg",
    "so-optim": "optim",
    "so-dist": "dist",
    "so-formula": "formula",
    "so-infer": "infer",
    "so-stats": "stats",
    "so-reg": "reg",
    "so-panel": "panel",
    "so-tsa": "tsa",
    "so-learners": "learners",
    "so-causal": "causal",
    "so-survival": "survival",
    "so-multivar": "multivar",
    "so-bayes": "bayes",
    "so-survey": "survey",
    "so-spatial": "spatial",
    "so-py": "__init__",
}

PYI_MODULE_TO_CRATE: dict[str, str] = {
    mod: crate
    for crate, mod in CRATE_TO_PYI_MODULE.items()
    if mod not in EXCLUDED_AUDIT_PYI_MODULES
}


def _git_sha(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def load_policy_crates(repo_root: Path) -> dict[str, str]:
    """Read authoritative crate -> tier mapping from `tools/policy.toml`."""
    policy_path = repo_root / "tools" / "policy.toml"
    with policy_path.open("rb") as fh:
        data = tomllib.load(fh)
    tiers = data.get("architecture", {}).get("tiers", {})
    if not isinstance(tiers, dict) or not tiers:
        raise ValueError(f"missing [architecture.tiers] in {policy_path}")
    return {str(k): str(v) for k, v in tiers.items()}


def _strip_rust_comments(source: str) -> str:
    """Strip Rust `//` and `/* ... */` comments while preserving string literals."""

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith('"'):
            return token
        return "\n" * token.count("\n")

    return RE_RUST_TOKEN.sub(_replace, source)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _analyze_rust_bench_file(
    repo_root: Path,
    rel_path: str,
    *,
    unified_rayon_configurable: bool = False,
) -> dict[str, Any]:
    """Parse case names and layout/concurrency hints from a Rust benchmark suite file."""
    path = repo_root / rel_path
    code = _strip_rust_comments(path.read_text(encoding="utf-8"))

    cases = _dedupe_preserve_order(RE_RUST_UNIFIED_RUN_CASE.findall(code))
    if not cases:
        cases = _dedupe_preserve_order(RE_RUST_RUN_CASE.findall(code))
    if not cases:
        cases = _dedupe_preserve_order(RE_RUST_CRITERION_CASE.findall(code))
    if not cases:
        cases = _dedupe_preserve_order(RE_RUST_BENCH_FN.findall(code))

    lower_cases = [c.lower() for c in cases]
    has_row_major = bool(RE_RUST_ROW_MAJOR.search(code)) or any(
        "row_major" in c or "c_order" in c for c in lower_cases
    )
    has_col_major = bool(RE_RUST_COL_MAJOR.search(code)) or any(
        "col_major" in c or "f_order" in c or "col_and_row" in c for c in lower_cases
    )
    respects_rayon_threads = unified_rayon_configurable or ('"RAYON_NUM_THREADS"' in code)
    has_thread_case_pair = any("1t" in c for c in lower_cases) and any(
        "4t" in c for c in lower_cases
    )
    has_in_process_thread_sweep = bool(RE_RUST_THREAD_SWEEP.search(code)) or has_thread_case_pair

    return {
        "path": rel_path,
        "case_count": len(cases),
        "cases": cases,
        "has_row_major": has_row_major,
        "has_col_major": has_col_major,
        "has_both_layouts": has_row_major and has_col_major,
        "respects_rayon_threads": respects_rayon_threads,
        "has_in_process_thread_sweep": has_in_process_thread_sweep,
    }


def scan_rust_benches(repo_root: Path, crate_tiers: dict[str, str]) -> dict[str, Any]:
    """Scan unified Rust Layer-1 suites (`crates/so-bench/src/suites/*.rs`) mapped to crates."""
    per_crate: dict[str, dict[str, Any]] = {}
    missing_declared: list[dict[str, str]] = []
    missing_crates: list[str] = []
    total_bench_files = 0
    total_bench_cases = 0
    total_declared_benches = 0

    suites_dir = repo_root / "crates" / "so-bench" / "src" / "suites"
    so_bench_main = repo_root / "crates" / "so-bench" / "src" / "main.rs"
    unified_rayon_configurable = (
        so_bench_main.is_file()
        and '"RAYON_NUM_THREADS"' in so_bench_main.read_text(encoding="utf-8")
    )

    suite_by_crate: dict[str, list[str]] = {}
    if suites_dir.is_dir():
        for path in sorted(suites_dir.glob("*.rs")):
            if path.stem == "mod":
                continue
            target_crate = f"so-{path.stem}"
            suite_by_crate.setdefault(target_crate, []).append(
                path.relative_to(repo_root).as_posix()
            )

    for crate, tier in crate_tiers.items():
        crate_dir = repo_root / "crates" / crate
        cargo_toml = crate_dir / "Cargo.toml"
        benches_dir = crate_dir / "benches"

        if not cargo_toml.is_file():
            missing_crates.append(crate)

        discovered_files: list[str] = list(suite_by_crate.get(crate, []))
        if benches_dir.is_dir():
            for path in sorted(benches_dir.glob("*.rs")):
                discovered_files.append(path.relative_to(repo_root).as_posix())
            for sub_main in sorted(benches_dir.glob("*/main.rs")):
                discovered_files.append(sub_main.relative_to(repo_root).as_posix())

        declared: list[dict[str, Any]] = []
        if cargo_toml.is_file():
            with cargo_toml.open("rb") as fh:
                manifest = tomllib.load(fh)
            for entry in manifest.get("bench", []):
                if not isinstance(entry, dict):
                    continue
                name = str(entry.get("name", "")).strip()
                explicit_path = entry.get("path")
                if isinstance(explicit_path, str) and explicit_path.strip():
                    resolved = crate_dir / explicit_path.strip()
                    exists = resolved.is_file()
                    rel_path = resolved.relative_to(repo_root).as_posix()
                elif name:
                    cand_file = benches_dir / f"{name}.rs"
                    cand_dir = benches_dir / name / "main.rs"
                    if cand_file.is_file():
                        resolved = cand_file
                        exists = True
                    elif cand_dir.is_file():
                        resolved = cand_dir
                        exists = True
                    else:
                        resolved = cand_file
                        exists = False
                    rel_path = resolved.relative_to(repo_root).as_posix()
                else:
                    rel_path = f"crates/{crate}/benches/<unnamed>.rs"
                    exists = False

                declared.append(
                    {
                        "name": name or "<unnamed>",
                        "path": rel_path,
                        "harness": bool(entry.get("harness", True)),
                        "exists": exists,
                    }
                )
                total_declared_benches += 1
                if not exists:
                    missing_declared.append(
                        {
                            "crate": crate,
                            "name": name or "<unnamed>",
                            "expected_path": rel_path,
                        }
                    )

        existing_paths = sorted(
            set(discovered_files) | {d["path"] for d in declared if d["exists"]}
        )
        bench_details = [
            _analyze_rust_bench_file(
                repo_root,
                rel,
                unified_rayon_configurable=(
                    unified_rayon_configurable and rel.startswith("crates/so-bench/src/suites/")
                ),
            )
            for rel in existing_paths
        ]
        crate_cases = [case for detail in bench_details for case in detail["cases"]]

        total_bench_files += len(existing_paths)
        total_bench_cases += len(crate_cases)
        per_crate[crate] = {
            "tier": tier,
            "bench_files": existing_paths,
            "bench_count": len(existing_paths),
            "case_count": len(crate_cases),
            "cases": crate_cases,
            "bench_details": bench_details,
            "declared_benches": declared,
        }

    crates_with_benches = sum(1 for info in per_crate.values() if info["bench_count"] > 0)
    non_surface_crates = [c for c, t in crate_tiers.items() if t != "surface"]
    non_surface_with_benches = sum(1 for c in non_surface_crates if per_crate[c]["bench_count"] > 0)
    non_surface_missing_benches = sorted(
        c for c in non_surface_crates if per_crate[c]["bench_count"] == 0
    )

    return {
        "crates": per_crate,
        "total_crates": len(crate_tiers),
        "crates_with_benches": crates_with_benches,
        "coverage_pct": round(100.0 * crates_with_benches / len(crate_tiers), 2),
        "non_surface_crates": len(non_surface_crates),
        "non_surface_with_benches": non_surface_with_benches,
        "non_surface_coverage_pct": (
            round(100.0 * non_surface_with_benches / len(non_surface_crates), 2)
            if non_surface_crates
            else 0.0
        ),
        "non_surface_missing_benches": non_surface_missing_benches,
        "total_bench_files": total_bench_files,
        "total_bench_cases": total_bench_cases,
        "total_declared_benches": total_declared_benches,
        "missing_declared_benches": missing_declared,
        "missing_crates": missing_crates,
    }


def _detect_external_rivals(path: Path) -> list[str]:
    """Return sorted external rival libraries/CLIs imported or invoked by a Python bench script."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in EXTERNAL_RIVAL_IMPORTS:
                    found.add(top)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in EXTERNAL_RIVAL_IMPORTS:
                found.add(top)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value in EXTERNAL_RIVAL_CLIS
        ):
            found.add(node.value)
    return sorted(found)


def scan_python_benches(repo_root: Path) -> dict[str, Any]:
    """Scan `benches/*.py` separating rival-paired, self-only, and helper modules."""
    benches_dir = repo_root / "benches"
    scripts: list[str] = []
    rival_paired_scripts: list[str] = []
    self_only_scripts: list[str] = []
    script_rivals: dict[str, list[str]] = {}
    helpers: list[str] = []
    if benches_dir.is_dir():
        for path in sorted(benches_dir.glob("*.py")):
            rel = path.relative_to(repo_root).as_posix()
            if path.name.startswith("bench_"):
                scripts.append(rel)
                rivals = _detect_external_rivals(path)
                script_rivals[rel] = rivals
                if rivals:
                    rival_paired_scripts.append(rel)
                else:
                    self_only_scripts.append(rel)
            else:
                helpers.append(rel)
    return {
        "script_count": len(scripts),
        "scripts": scripts,
        "rival_paired_script_count": len(rival_paired_scripts),
        "rival_paired_scripts": rival_paired_scripts,
        "self_only_script_count": len(self_only_scripts),
        "self_only_scripts": self_only_scripts,
        "script_rivals": script_rivals,
        "helpers": helpers,
        "total_files": len(scripts) + len(helpers),
    }


def _extract_pyi_exports(path: Path) -> tuple[list[str], int, int]:
    """Parse a `.pyi` stub and return `(exported_symbols, def_count, class_count)`."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    all_symbols: list[str] | None = None
    defs: list[str] = []
    classes: list[str] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                defs.append(node.name)
        elif isinstance(node, ast.ClassDef):
            if not node.name.startswith("_"):
                classes.append(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "__all__"
                    and isinstance(node.value, (ast.List, ast.Tuple))
                ):
                    all_symbols = [
                        elt.value
                        for elt in node.value.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    ]

    if all_symbols is not None:
        return all_symbols, len(defs), len(classes)
    return sorted(set(defs + classes)), len(defs), len(classes)


def scan_python_stubs(repo_root: Path) -> dict[str, Any]:
    """Scan `py-statoxide/statoxide/*.pyi` and count exported Python API symbols."""
    pkg_dir = repo_root / "py-statoxide" / "statoxide"
    modules: dict[str, dict[str, Any]] = {}
    submodule_names: set[str] = set()

    if pkg_dir.is_dir():
        pyi_files = sorted(pkg_dir.glob("*.pyi"))
        submodule_names = {p.stem for p in pyi_files if p.stem != "__init__"}
        for path in pyi_files:
            exports, def_count, class_count = _extract_pyi_exports(path)
            mod_name = path.stem
            # Exclude submodule re-exports from top-level `__init__.pyi` API symbol sum.
            api_exports = (
                [s for s in exports if s not in submodule_names]
                if mod_name == "__init__"
                else exports
            )
            modules[mod_name] = {
                "file": path.relative_to(repo_root).as_posix(),
                "exported_count": len(exports),
                "api_symbol_count": len(api_exports),
                "def_count": def_count,
                "class_count": class_count,
            }

    total_api_symbols = sum(m["api_symbol_count"] for m in modules.values())
    total_exported_entries = sum(m["exported_count"] for m in modules.values())

    return {
        "module_count": len(modules),
        "submodule_count": len(submodule_names),
        "total_api_symbols": total_api_symbols,
        "total_exported_entries": total_exported_entries,
        "modules": modules,
    }


def _extract_pyi_symbol_inventory(path: Path) -> dict[str, list[str]]:
    """Extract sorted public exports, callable entrypoints, and handle/result classes from `.pyi`."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    all_symbols: list[str] | None = None
    functions: set[str] = set()
    constructible_classes: set[str] = set()
    result_classes: set[str] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                functions.add(node.name)
        elif isinstance(node, ast.ClassDef):
            if not node.name.startswith("_"):
                has_ctor = any(
                    isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and (
                        item.name == "__init__"
                        or any(
                            isinstance(dec, ast.Name) and dec.id in {"staticmethod", "classmethod"}
                            for dec in item.decorator_list
                        )
                    )
                    for item in node.body
                )
                if has_ctor:
                    constructible_classes.add(node.name)
                else:
                    result_classes.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "__all__"
                    and isinstance(node.value, (ast.List, ast.Tuple))
                ):
                    all_symbols = [
                        elt.value
                        for elt in node.value.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    ]

    if all_symbols is not None:
        exports = sorted({sym for sym in all_symbols if not sym.startswith("_")})
    else:
        exports = sorted(functions | constructible_classes | result_classes)

    export_set = set(exports)
    callables = sorted(export_set & (functions | constructible_classes))
    handle_classes = sorted(export_set & result_classes)
    return {
        "exports": exports,
        "callables": callables,
        "result_classes": handle_classes,
    }


def _extract_constant_str_seq(node: ast.expr) -> list[str] | None:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)) and all(
        isinstance(elt, ast.Constant) and isinstance(elt.value, str) for elt in node.elts
    ):
        return [str(elt.value) for elt in node.elts if isinstance(elt, ast.Constant)]
    return None


def _resolve_statoxide_submodule(
    expr: ast.expr,
    root_aliases: set[str],
    mod_aliases: dict[str, str],
    valid_submodules: set[str],
) -> str | None:
    if (
        isinstance(expr, ast.Attribute)
        and isinstance(expr.value, ast.Name)
        and expr.value.id in root_aliases
        and expr.attr in valid_submodules
    ):
        return expr.attr
    if isinstance(expr, ast.Name) and expr.id in mod_aliases:
        return mod_aliases[expr.id]
    return None


def _collect_statoxide_symbol_refs(
    paths: list[Path],
    valid_submodules: set[str],
) -> dict[str, set[str]]:
    """Collect AST-verified references to `statoxide.<submodule>.<symbol>` across Python files."""
    refs: dict[str, set[str]] = {mod: set() for mod in valid_submodules}

    for path in paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))

        root_aliases: set[str] = set()
        mod_aliases: dict[str, str] = {}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "statoxide":
                        root_aliases.add(alias.asname or "statoxide")
                    elif alias.name.startswith("statoxide."):
                        sub = alias.name.split(".", 1)[1]
                        if sub in valid_submodules:
                            if alias.asname:
                                mod_aliases[alias.asname] = sub
                            else:
                                root_aliases.add("statoxide")
            elif isinstance(node, ast.ImportFrom):
                if node.module == "statoxide":
                    for alias in node.names:
                        if alias.name in valid_submodules:
                            mod_aliases[alias.asname or alias.name] = alias.name
                elif node.module and node.module.startswith("statoxide."):
                    sub = node.module.split(".", 1)[1]
                    if sub in valid_submodules:
                        for alias in node.names:
                            if alias.name != "*":
                                refs[sub].add(alias.name)

        # Track simple submodule alias bindings such as `sp = so.special`.
        for node in ast.walk(tree):
            value: ast.expr | None = None
            target_names: list[str] = []
            if isinstance(node, ast.Assign):
                value = node.value
                target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                value = node.value
                target_names = [node.target.id]
            if (
                isinstance(value, ast.Attribute)
                and isinstance(value.value, ast.Name)
                and value.value.id in root_aliases
                and value.attr in valid_submodules
            ):
                for name in target_names:
                    mod_aliases[name] = value.attr

        # Direct attribute accesses (`so.<mod>.<sym>` or `<mod_alias>.<sym>`).
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                mod = _resolve_statoxide_submodule(
                    node.value, root_aliases, mod_aliases, valid_submodules
                )
                if mod is not None:
                    refs[mod].add(node.attr)

        # Static `getattr(so.<mod>, "sym")` and `for name in [...]: getattr(so.<mod>, name)`.
        for scope in ast.walk(tree):
            if not isinstance(scope, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            local_str_seqs: dict[str, list[str]] = {}
            for node in ast.walk(scope):
                if isinstance(node, ast.Assign):
                    seq = _extract_constant_str_seq(node.value)
                    if seq is not None:
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                local_str_seqs[target.id] = seq
            for node in ast.walk(scope):
                if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                    loop_var = node.target.id
                    candidates = _extract_constant_str_seq(node.iter)
                    if (
                        candidates is None
                        and isinstance(node.iter, ast.Name)
                        and node.iter.id in local_str_seqs
                    ):
                        candidates = local_str_seqs[node.iter.id]
                    if candidates:
                        for sub in ast.walk(node):
                            if (
                                isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Name)
                                and sub.func.id == "getattr"
                                and len(sub.args) >= 2
                            ):
                                mod = _resolve_statoxide_submodule(
                                    sub.args[0], root_aliases, mod_aliases, valid_submodules
                                )
                                arg = sub.args[1]
                                if (
                                    mod is not None
                                    and isinstance(arg, ast.Name)
                                    and arg.id == loop_var
                                ):
                                    refs[mod].update(candidates)
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "getattr"
                    and len(node.args) >= 2
                ):
                    mod = _resolve_statoxide_submodule(
                        node.args[0], root_aliases, mod_aliases, valid_submodules
                    )
                    arg = node.args[1]
                    if (
                        mod is not None
                        and isinstance(arg, ast.Constant)
                        and isinstance(arg.value, str)
                    ):
                        refs[mod].add(arg.value)

    return refs


def audit_symbols(
    repo_root: Path,
    rust_benches: dict[str, Any],
    py_benches: dict[str, Any],
) -> dict[str, Any]:
    """Perform exact AST-based symbol-level Oracle, rival-bench, and Rust-bench self-auditing."""
    pkg_dir = repo_root / "py-statoxide" / "statoxide"
    pyi_files = (
        sorted(
            p
            for p in pkg_dir.glob("*.pyi")
            if p.stem not in EXCLUDED_AUDIT_PYI_MODULES and not p.stem.startswith("_")
        )
        if pkg_dir.is_dir()
        else []
    )

    inventories: dict[str, dict[str, list[str]]] = {}
    module_files: dict[str, str] = {}
    for path in pyi_files:
        inventories[path.stem] = _extract_pyi_symbol_inventory(path)
        module_files[path.stem] = path.relative_to(repo_root).as_posix()

    valid_submodules = set(inventories.keys())
    oracles_dir = repo_root / "py-statoxide" / "tests" / "oracles"
    oracle_paths = sorted(oracles_dir.glob("*.py")) if oracles_dir.is_dir() else []

    rival_bench_paths = [repo_root / rel for rel in py_benches["rival_paired_scripts"]]
    self_only_bench_paths = [repo_root / rel for rel in py_benches["self_only_scripts"]]

    oracle_refs = _collect_statoxide_symbol_refs(oracle_paths, valid_submodules)
    rival_bench_refs = _collect_statoxide_symbol_refs(rival_bench_paths, valid_submodules)
    self_only_bench_refs = _collect_statoxide_symbol_refs(self_only_bench_paths, valid_submodules)

    per_module: dict[str, dict[str, Any]] = {}
    oracle_uncovered_by_module: dict[str, list[str]] = {}
    oracle_uncovered_callables_by_module: dict[str, list[str]] = {}
    self_only_without_rival_by_module: dict[str, list[str]] = {}

    total_symbols = 0
    total_callables = 0
    total_result_classes = 0
    total_oracle_covered = 0
    total_oracle_callables_covered = 0
    total_rival_bench_covered = 0
    total_self_reg_covered = 0
    total_self_only_without_rival = 0
    total_py_bench_covered = 0

    for mod in sorted(inventories.keys()):
        inv = inventories[mod]
        exports = inv["exports"]
        callables = inv["callables"]
        result_classes = inv["result_classes"]
        export_set = set(exports)
        callable_set = set(callables)

        ora_covered = sorted(export_set & oracle_refs.get(mod, set()))
        ora_uncovered = sorted(export_set - set(ora_covered))
        ora_callable_covered = sorted(callable_set & set(ora_covered))
        ora_callable_uncovered = sorted(callable_set - set(ora_covered))

        rival_covered = sorted(export_set & rival_bench_refs.get(mod, set()))
        rival_uncovered_callables = sorted(callable_set - set(rival_covered))
        self_reg_covered = sorted(export_set & self_only_bench_refs.get(mod, set()))
        self_only_no_rival = sorted(set(self_reg_covered) - set(rival_covered))
        py_bench_union = sorted(set(rival_covered) | set(self_reg_covered))

        crate = PYI_MODULE_TO_CRATE.get(mod)
        crate_bench = rust_benches["crates"].get(crate, {}) if crate else {}
        rust_targets = int(crate_bench.get("bench_count", 0))
        rust_cases = int(crate_bench.get("case_count", 0))

        n_sym = len(exports)
        n_cal = len(callables)
        ora_pct = round(100.0 * len(ora_covered) / n_sym, 2) if n_sym else 0.0
        cal_pct = round(100.0 * len(ora_callable_covered) / n_cal, 2) if n_cal else 0.0
        rival_pct = round(100.0 * len(rival_covered) / n_sym, 2) if n_sym else 0.0
        self_reg_pct = round(100.0 * len(self_reg_covered) / n_sym, 2) if n_sym else 0.0
        bench_pct = round(100.0 * len(py_bench_union) / n_sym, 2) if n_sym else 0.0

        total_symbols += n_sym
        total_callables += n_cal
        total_result_classes += len(result_classes)
        total_oracle_covered += len(ora_covered)
        total_oracle_callables_covered += len(ora_callable_covered)
        total_rival_bench_covered += len(rival_covered)
        total_self_reg_covered += len(self_reg_covered)
        total_self_only_without_rival += len(self_only_no_rival)
        total_py_bench_covered += len(py_bench_union)

        if ora_uncovered:
            oracle_uncovered_by_module[mod] = ora_uncovered
        if ora_callable_uncovered:
            oracle_uncovered_callables_by_module[mod] = ora_callable_uncovered
        if self_only_no_rival:
            self_only_without_rival_by_module[mod] = self_only_no_rival

        per_module[mod] = {
            "file": module_files[mod],
            "crate": crate,
            "total_symbols": n_sym,
            "callable_symbols": n_cal,
            "result_class_symbols": len(result_classes),
            "oracle_covered_count": len(ora_covered),
            "oracle_coverage_pct": ora_pct,
            "oracle_callable_covered_count": len(ora_callable_covered),
            "oracle_callable_coverage_pct": cal_pct,
            "oracle_uncovered_symbols": ora_uncovered,
            "oracle_uncovered_callables": ora_callable_uncovered,
            "rival_bench_covered_count": len(rival_covered),
            "rival_bench_coverage_pct": rival_pct,
            "rival_bench_covered_symbols": rival_covered,
            "rival_bench_uncovered_callables": rival_uncovered_callables,
            "self_regression_covered_count": len(self_reg_covered),
            "self_regression_coverage_pct": self_reg_pct,
            "self_regression_covered_symbols": self_reg_covered,
            "self_only_without_rival_symbols": self_only_no_rival,
            "py_bench_covered_count": len(py_bench_union),
            "py_bench_coverage_pct": bench_pct,
            "py_bench_covered_symbols": py_bench_union,
            "rust_bench_targets": rust_targets,
            "rust_bench_cases": rust_cases,
        }

    # Aggregate Rust bench per-crate target/case counts and layout/concurrency audit hints.
    rust_per_crate: dict[str, dict[str, Any]] = {}
    all_bench_details: list[dict[str, Any]] = []
    for crate, info in rust_benches["crates"].items():
        rust_per_crate[crate] = {
            "tier": info["tier"],
            "target_count": info["bench_count"],
            "case_count": info["case_count"],
            "cases": info["cases"],
        }
        all_bench_details.extend(info["bench_details"])

    both_layouts = sorted(d["path"] for d in all_bench_details if d["has_both_layouts"])
    row_major_only = sorted(
        d["path"] for d in all_bench_details if d["has_row_major"] and not d["has_col_major"]
    )
    col_major_only = sorted(
        d["path"] for d in all_bench_details if d["has_col_major"] and not d["has_row_major"]
    )
    rayon_env_benches = sorted(d["path"] for d in all_bench_details if d["respects_rayon_threads"])
    fixed_1t_benches = sorted(
        d["path"] for d in all_bench_details if not d["respects_rayon_threads"]
    )
    in_proc_sweep_benches = sorted(
        d["path"] for d in all_bench_details if d["has_in_process_thread_sweep"]
    )
    n_bench_files = len(all_bench_details)

    layout_hint = (
        f"{len(both_layouts)}/{n_bench_files} Rust bench files exercise explicit RowMajor + "
        f"ColMajor layouts; {len(rayon_env_benches)}/{n_bench_files} read RAYON_NUM_THREADS "
        f"for external 1T/4T runs ({len(in_proc_sweep_benches)}/{n_bench_files} run an "
        "in-process multi-thread sweep)."
    )

    return {
        "excluded_stubs": sorted(EXCLUDED_AUDIT_PYI_MODULES),
        "total_submodules": len(per_module),
        "total_symbols": total_symbols,
        "total_callable_symbols": total_callables,
        "total_result_class_symbols": total_result_classes,
        "oracle_covered_symbols": total_oracle_covered,
        "oracle_coverage_pct": (
            round(100.0 * total_oracle_covered / total_symbols, 2) if total_symbols else 0.0
        ),
        "oracle_callable_covered_symbols": total_oracle_callables_covered,
        "oracle_callable_coverage_pct": (
            round(100.0 * total_oracle_callables_covered / total_callables, 2)
            if total_callables
            else 0.0
        ),
        "oracle_uncovered_count": total_symbols - total_oracle_covered,
        "oracle_uncovered_by_module": oracle_uncovered_by_module,
        "oracle_uncovered_callables_by_module": oracle_uncovered_callables_by_module,
        "rival_paired_scripts": py_benches["rival_paired_scripts"],
        "rival_paired_bench_covered_symbols": total_rival_bench_covered,
        "min_rival_paired_bench_symbols": MIN_RIVAL_PAIRED_BENCH_SYMBOLS,
        "rival_paired_bench_coverage_pct": (
            round(100.0 * total_rival_bench_covered / total_symbols, 2) if total_symbols else 0.0
        ),
        "self_only_scripts": py_benches["self_only_scripts"],
        "self_only_regression_covered_symbols": total_self_reg_covered,
        "self_only_regression_coverage_pct": (
            round(100.0 * total_self_reg_covered / total_symbols, 2) if total_symbols else 0.0
        ),
        "self_only_without_rival_symbols": total_self_only_without_rival,
        "self_only_without_rival_by_module": self_only_without_rival_by_module,
        "py_bench_covered_symbols": total_py_bench_covered,
        "py_bench_coverage_pct": (
            round(100.0 * total_py_bench_covered / total_symbols, 2) if total_symbols else 0.0
        ),
        "rust_bench_audit": {
            "total_targets": rust_benches["total_bench_files"],
            "total_cases": rust_benches["total_bench_cases"],
            "non_surface_crates_with_benches": rust_benches["non_surface_with_benches"],
            "non_surface_crates_total": rust_benches["non_surface_crates"],
            "non_surface_crates_missing_benches": rust_benches["non_surface_missing_benches"],
            "per_crate": rust_per_crate,
        },
        "layout_and_concurrency_audit": {
            "rust_bench_files_scanned": n_bench_files,
            "both_layouts_count": len(both_layouts),
            "both_layouts_benches": both_layouts,
            "row_major_only_benches": row_major_only,
            "col_major_only_benches": col_major_only,
            "rayon_env_configurable_count": len(rayon_env_benches),
            "rayon_env_configurable_benches": rayon_env_benches,
            "fixed_single_thread_benches": fixed_1t_benches,
            "in_process_thread_sweep_count": len(in_proc_sweep_benches),
            "in_process_thread_sweep_benches": in_proc_sweep_benches,
            "hint": layout_hint,
        },
        "modules": per_module,
    }


def _count_test_functions(path: Path) -> int:
    """Count `test_*` functions and methods in a pytest file via AST."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    count = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                count += 1
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(
                    item, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and item.name.startswith("test_"):
                    count += 1
    return count


def scan_oracles(repo_root: Path) -> dict[str, Any]:
    """Scan `py-statoxide/tests/oracles/` for oracle test files and test functions."""
    oracles_dir = repo_root / "py-statoxide" / "tests" / "oracles"
    files: dict[str, int] = {}
    if oracles_dir.is_dir():
        for path in sorted(oracles_dir.glob("test_*.py")):
            rel = path.relative_to(repo_root).as_posix()
            files[rel] = _count_test_functions(path)
    return {
        "file_count": len(files),
        "total_test_functions": sum(files.values()),
        "files": files,
    }


def _split_md_row(line: str) -> list[str]:
    """Split a Markdown table row into stripped cells, respecting escaped pipes."""
    stripped = line.strip().removeprefix("|")
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[:-1]
    cells: list[str] = []
    buf: list[str] = []
    escaped = False
    for ch in stripped:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "|":
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).strip())
    return cells


def _is_separator_row(cells: list[str]) -> bool:
    if not cells:
        return False
    return all(bool(RE_MD_SEP_CELL.match(c.replace(" ", ""))) for c in cells if c != "")


def _clean_crate_cell(cell: str) -> str:
    """Strip inline code ticks, emphasis, and whitespace from a crate table cell."""
    text = cell.strip()
    text = re.sub(r"^\*{1,2}|\*{1,2}$", "", text).strip()
    text = text.strip("`").strip()
    # If formatted as markdown link `[`so-core`](...)`, extract inner label.
    link_match = re.match(r"^\[`?([^`\]]+)`?\]\([^)]+\)$", text)
    if link_match:
        text = link_match.group(1).strip()
    return text


def _is_legend_table(section_heading: str, headers: list[str]) -> bool:
    """Return True if a Markdown table defines status tag meanings rather than capabilities."""
    if "legend" in section_heading.lower():
        return True
    norm_headers = [h.strip().lower().strip("*`") for h in headers]
    if len(norm_headers) >= 2:
        first, second = norm_headers[0], norm_headers[1]
        if first in {"tag", "status tag", "status", "symbol"} and any(
            kw in second for kw in ("meaning", "definition", "criteria", "rule", "description")
        ):
            return True
    return False


def parse_coverage_matrix(repo_root: Path, crate_tiers: dict[str, str]) -> dict[str, Any]:
    """Parse `docs/developer/roadmap/coverage-matrix.md` for crate registry and status tags."""
    matrix_path = repo_root / "docs" / "developer" / "roadmap" / "coverage-matrix.md"
    rel_path = matrix_path.relative_to(repo_root).as_posix()
    tag_counts: dict[str, int] = {tag: 0 for tag in STATUS_TAGS}

    if not matrix_path.is_file():
        return {
            "present": False,
            "path": rel_path,
            "registry_section_found": False,
            "registered_crates": [],
            "missing_crates": list(crate_tiers.keys()),
            "unknown_crates": [],
            "registry_rows": {},
            "status_tag_counts": tag_counts,
            "invalid_status_tags": [],
            "total_tagged_items": 0,
        }

    lines = matrix_path.read_text(encoding="utf-8").splitlines()
    in_fence = False
    current_h2 = ""
    current_heading = ""
    registry_section_found = False
    registered_crates: list[str] = []
    registry_rows: dict[str, dict[str, str]] = {}
    counter: Counter[str] = Counter()
    invalid_tags: set[str] = set()
    valid_tag_set = set(STATUS_TAGS)

    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        line = lines[idx]
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            idx += 1
            continue
        if in_fence:
            idx += 1
            continue

        heading_match = RE_HEADING.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            current_heading = title
            if level == 2:
                current_h2 = title
                if " ".join(title.lower().split()) == REGISTRY_HEADING_CANON:
                    registry_section_found = True
            idx += 1
            continue

        # Detect Markdown table block: header row followed by separator row.
        if (
            "|" in line
            and idx + 1 < n_lines
            and "|" in lines[idx + 1]
            and _is_separator_row(_split_md_row(lines[idx + 1]))
        ):
            headers = _split_md_row(line)
            idx += 2  # skip header + separator
            data_rows: list[list[str]] = []
            while idx < n_lines and "|" in lines[idx] and lines[idx].strip():
                if lines[idx].strip().startswith(("```", "~~~", "#")):
                    break
                data_rows.append(_split_md_row(lines[idx]))
                idx += 1

            is_registry = " ".join(current_h2.lower().split()) == REGISTRY_HEADING_CANON
            if is_registry:
                for row in data_rows:
                    if not row:
                        continue
                    crate = _clean_crate_cell(row[0])
                    if not crate:
                        continue
                    if crate not in registered_crates:
                        registered_crates.append(crate)
                    row_map: dict[str, str] = {}
                    for col_idx, header in enumerate(headers):
                        row_map[header] = row[col_idx] if col_idx < len(row) else ""
                    registry_rows[crate] = row_map
                continue

            if _is_legend_table(current_heading, headers):
                continue

            for row in data_rows:
                for cell in row:
                    for tag in RE_STATUS_TAG.findall(cell):
                        counter[tag] += 1
                    for gap_tag in RE_GAP_LIKE_TAG.findall(cell):
                        if gap_tag not in valid_tag_set:
                            invalid_tags.add(gap_tag)
            continue

        idx += 1

    for tag in STATUS_TAGS:
        tag_counts[tag] = int(counter.get(tag, 0))

    registered_set = set(registered_crates)
    expected_set = set(crate_tiers.keys())
    missing_crates = [
        c
        for c in crate_tiers
        if c not in registered_set and c not in OPTIONAL_SURFACE_MATRIX_CRATES
    ]
    unknown_crates = sorted(registered_set - expected_set)

    return {
        "present": True,
        "path": rel_path,
        "registry_section_found": registry_section_found,
        "registered_crates": registered_crates,
        "missing_crates": missing_crates,
        "unknown_crates": unknown_crates,
        "registry_rows": registry_rows,
        "status_tag_counts": tag_counts,
        "invalid_status_tags": sorted(invalid_tags),
        "total_tagged_items": sum(tag_counts.values()),
    }


def _evaluate_bench_coverage_ratchet(
    repo_root: Path,
    symbol_audit: dict[str, Any],
    parity: dict[str, Any],
) -> dict[str, Any]:
    """Enforce per-symbol Rust Layer-1 and Python Layer-2 rival-bench shrinking ratchets."""
    ratchet_path = repo_root / BENCH_RATCHET_REL_PATH
    actual_rust = sorted(
        f"{crate}::{sym}"
        for crate, b in parity["rust_verification"]["layer1_rust_benches"]["per_crate"].items()
        for sym in b["tier_a_non_plumbing_missing_bench"]
    )
    actual_py = sorted(
        f"{mod}.{sym}"
        for mod, info in symbol_audit["modules"].items()
        for sym in info["rival_bench_uncovered_callables"]
    )

    errors: list[str] = []
    if not ratchet_path.is_file():
        errors.append(f"missing benchmark coverage ratchet file: {BENCH_RATCHET_REL_PATH.as_posix()}")
        return {
            "path": BENCH_RATCHET_REL_PATH.as_posix(),
            "ok": False,
            "rust_layer1_tier_a": {
                "baseline_count": 0,
                "actual_count": len(actual_rust),
                "new_unbenched": actual_rust,
                "stale_grandfathered": [],
            },
            "python_layer2_rival_callables": {
                "baseline_count": 0,
                "actual_count": len(actual_py),
                "new_unbenched": actual_py,
                "stale_grandfathered": [],
            },
            "errors": errors,
        }

    data = json.loads(ratchet_path.read_text(encoding="utf-8"))
    raw_rust = list(data.get("rust_layer1_tier_a_grandfathered", []))
    raw_py = list(data.get("python_layer2_rival_callables_grandfathered", []))

    if raw_rust != sorted(set(raw_rust)):
        errors.append(
            f"{BENCH_RATCHET_REL_PATH.as_posix()}: `rust_layer1_tier_a_grandfathered` "
            "must be strictly sorted and deduplicated"
        )
    if raw_py != sorted(set(raw_py)):
        errors.append(
            f"{BENCH_RATCHET_REL_PATH.as_posix()}: `python_layer2_rival_callables_grandfathered` "
            "must be strictly sorted and deduplicated"
        )

    rust_base_set = set(raw_rust)
    rust_actual_set = set(actual_rust)
    rust_new = sorted(rust_actual_set - rust_base_set)
    rust_stale = sorted(rust_base_set - rust_actual_set)

    if rust_new:
        preview = ", ".join(rust_new[:10])
        suffix = f" (+{len(rust_new) - 10} more)" if len(rust_new) > 10 else ""
        errors.append(
            f"new Rust Tier-A API(s) missing Layer-1 so-bench case ({len(rust_new)}): "
            f"{preview}{suffix} — add a Layer-1 case in crates/so-bench/src/suites/"
        )
    if rust_stale:
        preview = ", ".join(rust_stale[:10])
        suffix = f" (+{len(rust_stale) - 10} more)" if len(rust_stale) > 10 else ""
        errors.append(
            f"stale rust_layer1_tier_a_grandfathered entries now benchmarked ({len(rust_stale)}): "
            f"{preview}{suffix} — remove from {BENCH_RATCHET_REL_PATH.as_posix()} to shrink ratchet"
        )

    py_base_set = set(raw_py)
    py_actual_set = set(actual_py)
    py_new = sorted(py_actual_set - py_base_set)
    py_stale = sorted(py_base_set - py_actual_set)

    if py_new:
        preview = ", ".join(py_new[:10])
        suffix = f" (+{len(py_new) - 10} more)" if len(py_new) > 10 else ""
        errors.append(
            f"new Python .pyi callable(s) missing Layer-2 rival-paired benchmark ({len(py_new)}): "
            f"{preview}{suffix} — add a mature-rival benchmark in benches/"
        )
    if py_stale:
        preview = ", ".join(py_stale[:10])
        suffix = f" (+{len(py_stale) - 10} more)" if len(py_stale) > 10 else ""
        errors.append(
            f"stale python_layer2_rival_callables_grandfathered entries now rival-benchmarked "
            f"({len(py_stale)}): {preview}{suffix} — remove from "
            f"{BENCH_RATCHET_REL_PATH.as_posix()} to shrink ratchet"
        )

    return {
        "path": BENCH_RATCHET_REL_PATH.as_posix(),
        "ok": len(errors) == 0,
        "rust_layer1_tier_a": {
            "baseline_count": len(rust_base_set),
            "actual_count": len(rust_actual_set),
            "new_unbenched": rust_new,
            "stale_grandfathered": rust_stale,
        },
        "python_layer2_rival_callables": {
            "baseline_count": len(py_base_set),
            "actual_count": len(py_actual_set),
            "new_unbenched": py_new,
            "stale_grandfathered": py_stale,
        },
        "errors": errors,
    }


def collect_report(
    repo_root: Path,
    *,
    r_repo: Path | None = None,
    no_r_repo: bool = False,
) -> dict[str, Any]:
    """Build the complete ecosystem coverage and benchmark registry report."""
    crate_tiers = load_policy_crates(repo_root)
    tier_counts = {tier: sum(1 for t in crate_tiers.values() if t == tier) for tier in TIER_ORDER}
    rust_benches = scan_rust_benches(repo_root, crate_tiers)
    py_benches = scan_python_benches(repo_root)
    py_stubs = scan_python_stubs(repo_root)
    oracles = scan_oracles(repo_root)
    symbol_audit = audit_symbols(repo_root, rust_benches, py_benches)
    coverage_matrix = parse_coverage_matrix(repo_root, crate_tiers)
    parity = rust_surface_parity.scan_rust_surface_parity(
        repo_root,
        crate_tiers,
        r_repo=r_repo,
        no_r_repo=no_r_repo,
    )

    errors: list[str] = []
    if rust_benches["missing_crates"]:
        errors.append(
            "crates in tools/policy.toml missing Cargo.toml: "
            + ", ".join(rust_benches["missing_crates"])
        )
    if not coverage_matrix["present"]:
        errors.append(f"missing coverage matrix document: {coverage_matrix['path']}")
    elif not coverage_matrix["registry_section_found"]:
        errors.append(
            f"{coverage_matrix['path']} missing section "
            "`## Workspace Crate Coverage & Benchmark Registry`"
        )
    if coverage_matrix["missing_crates"]:
        errors.append(
            "crates missing from coverage-matrix.md registry: "
            + ", ".join(coverage_matrix["missing_crates"])
        )
    if coverage_matrix["unknown_crates"]:
        errors.append(
            "unknown crates in coverage-matrix.md registry: "
            + ", ".join(coverage_matrix["unknown_crates"])
        )
    if coverage_matrix["invalid_status_tags"]:
        errors.append(
            "invalid status tags in coverage-matrix.md: "
            + ", ".join(coverage_matrix["invalid_status_tags"])
        )
    if coverage_matrix["present"] and coverage_matrix["total_tagged_items"] == 0:
        errors.append(f"{coverage_matrix['path']} contains zero valid status tags")
    if rust_benches["total_bench_files"] == 0:
        errors.append("zero Rust benchmark suites found under crates/so-bench/src/suites/*.rs")
    if rust_benches["non_surface_missing_benches"]:
        errors.append(
            "non-surface crates missing Layer-1 Rust benchmark suites under "
            "crates/so-bench/src/suites/*.rs: "
            + ", ".join(rust_benches["non_surface_missing_benches"])
        )
    for missing in rust_benches["missing_declared_benches"]:
        errors.append(
            f"declared Rust bench `{missing['name']}` in `{missing['crate']}` "
            f"missing file `{missing['expected_path']}`"
        )
    if symbol_audit["oracle_uncovered_count"] > 0:
        uncov_details = "; ".join(
            f"{mod}: {', '.join(syms)}"
            for mod, syms in sorted(symbol_audit["oracle_uncovered_by_module"].items())
        )
        errors.append(
            f"incomplete .pyi Symbol Oracle coverage "
            f"({symbol_audit['oracle_covered_symbols']}/{symbol_audit['total_symbols']}, "
            f"{symbol_audit['oracle_coverage_pct']:.2f}% < 100.0%): {uncov_details}"
        )
    if symbol_audit["self_only_without_rival_symbols"] > 0:
        self_only_details = "; ".join(
            f"{mod}: {', '.join(syms)}"
            for mod, syms in sorted(symbol_audit["self_only_without_rival_by_module"].items())
        )
        errors.append(
            f"self-only Python benchmark symbols lacking mature-rival pairing "
            f"({symbol_audit['self_only_without_rival_symbols']}, AGENTS.md §5 red line): "
            f"{self_only_details}"
        )
    if symbol_audit["rival_paired_bench_covered_symbols"] < MIN_RIVAL_PAIRED_BENCH_SYMBOLS:
        errors.append(
            f"rival-paired Python benchmark symbol coverage regressed below floor "
            f"({symbol_audit['rival_paired_bench_covered_symbols']} < "
            f"{MIN_RIVAL_PAIRED_BENCH_SYMBOLS} minimum)"
        )
    dual_layout = parity["rust_verification"]["dual_layout_audit"]
    if dual_layout["dual_layout_rust_bench_missing"]:
        errors.append(
            "matrix-taking crates missing explicit RowMajor + ColMajor Rust Layer-1 benchmarks: "
            + ", ".join(dual_layout["dual_layout_rust_bench_missing"])
        )
    if dual_layout["non_empty_row_major_tests_missing"]:
        errors.append(
            "matrix-taking crates missing non-empty RowMajor Rust test suites: "
            + ", ".join(dual_layout["non_empty_row_major_tests_missing"])
        )
    bench_ratchet = _evaluate_bench_coverage_ratchet(repo_root, symbol_audit, parity)
    errors.extend(bench_ratchet["errors"])

    r_surface = parity["r_surface"]
    if r_surface.get("available") and r_surface["total_genuine_tier_a_missing"] > 0:
        r_missing_parts: list[str] = []
        for crate, info in sorted(r_surface["per_crate"].items()):
            missing_syms = [
                *info.get("tier_a_missing_exposed_in_py", []),
                *info.get("tier_a_missing_rust_only", []),
            ]
            if missing_syms:
                r_missing_parts.append(f"{crate}: {', '.join(missing_syms)}")
        errors.append(
            f"companion r-statoxide has {r_surface['total_genuine_tier_a_missing']} "
            f"genuine Tier-A parity gap(s) (pass --no-r-repo in single-repo CI): "
            + "; ".join(r_missing_parts)
        )

    errors.extend(parity["ratchet"]["errors"])

    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(repo_root),
        "workspace": {
            "total_crates": len(crate_tiers),
            "tier_counts": tier_counts,
            "crates": crate_tiers,
        },
        "rust_benchmarks": rust_benches,
        "python_benchmarks": py_benches,
        "python_stubs": py_stubs,
        "oracles": oracles,
        "symbol_audit": symbol_audit,
        "bench_coverage_ratchet": bench_ratchet,
        "coverage_matrix": coverage_matrix,
        "rust_surface_parity": parity,
        "verification": {
            "ok": len(errors) == 0,
            "errors": errors,
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a crisp Markdown summary report."""
    ws = report["workspace"]
    rb = report["rust_benchmarks"]
    pb = report["python_benchmarks"]
    ps = report["python_stubs"]
    ora = report["oracles"]
    sa = report["symbol_audit"]
    rba = sa["rust_bench_audit"]
    lca = sa["layout_and_concurrency_audit"]
    cm = report["coverage_matrix"]
    parity = report["rust_surface_parity"]
    p_totals = parity["inventory"]["totals"]
    p_umb = parity["statoxide_umbrella"]
    p_sync = parity["so_py_stub_sync"]
    p_py = parity["python_surface"]
    p_r = parity["r_surface"]
    p_dl = parity["rust_verification"]["dual_layout_audit"]
    p_rat = parity["ratchet"]
    br = report["bench_coverage_ratchet"]
    ver = report["verification"]

    lines: list[str] = [
        "# StatOxide Ecosystem Coverage & Benchmark Audit",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Git SHA:** `{report['git_sha']}`",
        f"- **Verification:** `{'PASS' if ver['ok'] else 'FAIL'}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        (
            f"| Workspace Crates | {ws['total_crates']} "
            f"(kernel={ws['tier_counts']['kernel']}, "
            f"domain={ws['tier_counts']['domain']}, "
            f"surface={ws['tier_counts']['surface']}) |"
        ),
        (
            f"| Rust Bench Crate Coverage | {rb['crates_with_benches']}/{rb['total_crates']} "
            f"({rb['coverage_pct']:.1f}%) — "
            f"{rb['non_surface_with_benches']}/{rb['non_surface_crates']} non-surface "
            f"({rb['non_surface_coverage_pct']:.1f}%) |"
        ),
        (
            f"| Rust Bench Targets & Cases | {rb['total_bench_files']} files "
            f"({rb['total_declared_benches']} declared), {rb['total_bench_cases']} parsed cases |"
        ),
        (
            f"| Python Bench Scripts | {pb['script_count']} scripts "
            f"({pb['rival_paired_script_count']} rival-paired, "
            f"{pb['self_only_script_count']} self-only regression, "
            f"+{len(pb['helpers'])} helpers) |"
        ),
        (
            f"| Python Exported API Symbols | {ps['total_api_symbols']} symbols across "
            f"{ps['module_count']} `.pyi` stubs ({sa['total_symbols']} across "
            f"{sa['total_submodules']} non-private submodules) |"
        ),
        (
            f"| Submodule `.pyi` Oracle Coverage | "
            f"{sa['oracle_covered_symbols']}/{sa['total_symbols']} "
            f"({sa['oracle_coverage_pct']:.1f}%) — "
            f"{sa['oracle_callable_covered_symbols']}/{sa['total_callable_symbols']} "
            f"callables ({sa['oracle_callable_coverage_pct']:.1f}%) |"
        ),
        (
            f"| Submodule `.pyi` Rival-Paired Bench Coverage | "
            f"{sa['rival_paired_bench_covered_symbols']}/{sa['total_symbols']} "
            f"({sa['rival_paired_bench_coverage_pct']:.1f}%, floor >= "
            f"{sa['min_rival_paired_bench_symbols']}) across "
            f"{len(sa['rival_paired_scripts'])} rival-paired scripts |"
        ),
        (
            f"| Submodule `.pyi` Self-Only Regression Coverage | "
            f"{sa['self_only_regression_covered_symbols']}/{sa['total_symbols']} "
            f"({sa['self_only_regression_coverage_pct']:.1f}%) across "
            f"{len(sa['self_only_scripts'])} self-only script(s) "
            f"({sa['self_only_without_rival_symbols']} symbols lack rival pairing) |"
        ),
        (
            f"| Oracle Test Suite | {ora['total_test_functions']} test functions across "
            f"{ora['file_count']} files |"
        ),
        (
            f"| Coverage Matrix Registry | "
            f"{len(cm['registered_crates'])}/{ws['total_crates']} crates registered "
            f"(`{'present' if cm['present'] else 'missing'}`) |"
        ),
        (
            f"| Rust Public API ({len(parity['non_surface_crates'])} crates) | "
            f"{p_totals['total_items']} items ({p_totals['tier_a']} Tier A, "
            f"{p_totals['tier_b']} Tier B, {p_totals['tier_c']} Tier C), "
            f"{p_totals['pub_methods']} pub methods |"
        ),
        (
            f"| Umbrella & `so-py` Stub Sync | "
            f"{p_umb['crates_reexported_count']}/{p_umb['crates_expected_count']} crates in "
            f"`statoxide`, {len(p_sync['drift_modules'])}/{p_sync['submodule_count']} `.pyi` drift |"
        ),
        (
            f"| Python Tier-A Shrinking Ratchet | "
            f"{p_rat['python_tier_a_gaps']['actual_count']}/"
            f"{p_rat['python_tier_a_gaps']['baseline_count']} tracked "
            f"({p_py['total_genuine_tier_a_items_missing']} items + "
            f"{p_py['total_tracked_tier_a_methods_missing']} methods; "
            f"{len(p_rat['python_tier_a_gaps']['new_untracked'])} new, "
            f"{len(p_rat['python_tier_a_gaps']['stale_tracked'])} stale) |"
        ),
        (
            f"| Zero-Test Rust-Only Tier-A Ratchet | "
            f"{p_rat['zero_test_rust_apis']['actual_count']}/"
            f"{p_rat['zero_test_rust_apis']['baseline_count']} tracked "
            f"({len(p_rat['zero_test_rust_apis']['new_untracked'])} new, "
            f"{len(p_rat['zero_test_rust_apis']['stale_tracked'])} stale) |"
        ),
        (
            f"| Dual-Layout Audit ({p_dl['matrix_taking_crates_total']} matrix crates) | "
            f"{p_dl['dual_layout_rust_bench_covered']}/{p_dl['matrix_taking_crates_total']} "
            f"Rust benches, {p_dl['non_empty_row_major_tests_covered']}/"
            f"{p_dl['matrix_taking_crates_total']} non-empty `RowMajor` test suites |"
        ),
        (
            f"| Bench Coverage Shrinking Ratchet | "
            f"Rust L1 unbenched `{br['rust_layer1_tier_a']['actual_count']}/"
            f"{br['rust_layer1_tier_a']['baseline_count']}` "
            f"(`{len(br['rust_layer1_tier_a']['new_unbenched'])}` new, "
            f"`{len(br['rust_layer1_tier_a']['stale_grandfathered'])}` stale) | "
            f"Py L2 unbenched callables `{br['python_layer2_rival_callables']['actual_count']}/"
            f"{br['python_layer2_rival_callables']['baseline_count']}` "
            f"(`{len(br['python_layer2_rival_callables']['new_unbenched'])}` new, "
            f"`{len(br['python_layer2_rival_callables']['stale_grandfathered'])}` stale) |"
        ),
        (
            "| Companion R Surface (`r-statoxide`) | "
            + (
                f"`{p_r['repo_path']}` `v{p_r['r_package_version']}` — "
                f"{p_r['total_genuine_tier_a_missing']} Tier-A missing "
                f"({p_r['total_missing_exposed_in_py']} in Py + "
                f"{p_r['total_missing_rust_only']} Rust-only) |"
                if p_r.get("available")
                else "not available (single-repo CI mode) |"
            )
        ),
        "",
        "## Tier-A Self-Audit Summary",
        "",
        (
            f"- **Overall `.pyi` Symbol Oracle Coverage:** "
            f"`{sa['oracle_covered_symbols']} / {sa['total_symbols']}` "
            f"(`{sa['oracle_coverage_pct']:.2f}%`) across `{sa['total_submodules']}` non-private "
            "submodules (excluding `__init__.pyi` and `_core.pyi`); "
            f"`{sa['oracle_callable_covered_symbols']} / {sa['total_callable_symbols']}` "
            f"(`{sa['oracle_callable_coverage_pct']:.2f}%`) callable entrypoints (`def` / "
            f"constructible `class`), `{sa['oracle_uncovered_count']}` uncovered symbols total."
        ),
        (
            f"- **Rival-Paired Benchmark Coverage (head-to-head external rivals):** "
            f"`{sa['rival_paired_bench_covered_symbols']} / {sa['total_symbols']}` "
            f"(`{sa['rival_paired_bench_coverage_pct']:.2f}%`) across "
            f"`{len(sa['rival_paired_scripts'])}` rival-paired scripts "
            "(`benches/bench_wave*.py` / `benches/bench_rivals_*.py`)."
        ),
        (
            f"- **Self-Only Regression Coverage (excluded from rival-paired count):** "
            f"`{sa['self_only_regression_covered_symbols']} / {sa['total_symbols']}` "
            f"(`{sa['self_only_regression_coverage_pct']:.2f}%`) across "
            f"`{len(sa['self_only_scripts'])}` self-only script(s) (`bench_dense_products.py`); "
            f"`{sa['self_only_without_rival_symbols']}` symbol(s) have self-regression only and "
            "still lack a mature-rival paired benchmark"
            + (
                ": "
                + "; ".join(
                    f"`{m}`: " + ", ".join(f"`{s}`" for s in syms)
                    for m, syms in sa["self_only_without_rival_by_module"].items()
                )
                + "."
                if sa["self_only_without_rival_by_module"]
                else "."
            )
        ),
        (
            f"- **Non-Surface Rust Layer-1 Bench Coverage:** "
            f"`{rba['non_surface_crates_with_benches']} / {rba['non_surface_crates_total']}` "
            f"crates (`{rba['total_targets']}` suites, `{rba['total_cases']}` parsed cases). "
            + (
                "Missing `crates/so-bench/src/suites/*.rs` suites "
                f"({len(rba['non_surface_crates_missing_benches'])}): "
                + ", ".join(f"`{c}`" for c in rba["non_surface_crates_missing_benches"])
                + "."
                if rba["non_surface_crates_missing_benches"]
                else "All non-surface crates have a unified Rust Layer-1 benchmark suite."
            )
        ),
        f"- **Layout & Concurrency Audit Hint:** {lca['hint']}",
    ]

    if lca["both_layouts_benches"]:
        lines.append(
            "  - Explicit `RowMajor` + `ColMajor` Rust benches: "
            + ", ".join(f"`{p}`" for p in lca["both_layouts_benches"])
        )
    else:
        lines.append(
            "  - Explicit `RowMajor` (C-order) + `ColMajor` (F-order) Rust benches: "
            "none yet (add dual-layout views on Tier-A multi-layout entry points)."
        )
    if lca["fixed_single_thread_benches"]:
        lines.append(
            "  - Fixed `1T` Rust benches (not reading `RAYON_NUM_THREADS`): "
            + ", ".join(f"`{p}`" for p in lca["fixed_single_thread_benches"])
        )

    lines.extend(
        [
            "",
            "### Per-Module Symbol-Level Oracle & Benchmark Audit",
            "",
            (
                "| Module (`.pyi`) | Crate | Pub Symbols | Oracle Covered | "
                "Rival-Paired Bench | Self-Only Reg | Rust Targets (Cases) | Uncovered Oracle |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for mod, info in sa["modules"].items():
        crate_str = f"`{info['crate']}`" if info["crate"] else "-"
        ora_cell = (
            f"{info['oracle_covered_count']}/{info['total_symbols']} "
            f"({info['oracle_coverage_pct']:.1f}%)"
        )
        rival_cell = (
            f"{info['rival_bench_covered_count']}/{info['total_symbols']} "
            f"({info['rival_bench_coverage_pct']:.1f}%)"
        )
        self_n = info["self_regression_covered_count"]
        self_only_n = len(info["self_only_without_rival_symbols"])
        self_cell = f"{self_n} ({self_only_n} no-rival)" if self_only_n else str(self_n)
        rust_cell = f"{info['rust_bench_targets']} ({info['rust_bench_cases']})"
        uncov_n = len(info["oracle_uncovered_symbols"])
        uncov_cal_n = len(info["oracle_uncovered_callables"])
        uncov_cell = f"{uncov_n} ({uncov_cal_n} callable)" if uncov_cal_n else str(uncov_n)
        lines.append(
            f"| `{mod}` | {crate_str} | {info['total_symbols']} | {ora_cell} | "
            f"{rival_cell} | {self_cell} | {rust_cell} | {uncov_cell} |"
        )

    lines.extend(["", "### Exact Uncovered Oracle Symbols by Module", ""])
    if sa["oracle_uncovered_by_module"]:
        if sa["oracle_uncovered_callables_by_module"]:
            cal_parts = [
                f"`{mod}`: " + ", ".join(f"`{s}`" for s in syms)
                for mod, syms in sa["oracle_uncovered_callables_by_module"].items()
            ]
            lines.append("- **Uncovered callable entrypoints:** " + "; ".join(cal_parts))
        else:
            lines.append("- **Uncovered callable entrypoints:** none (`100.0%` covered).")
        for mod, syms in sa["oracle_uncovered_by_module"].items():
            callables_set = set(sa["oracle_uncovered_callables_by_module"].get(mod, []))
            formatted = ", ".join(
                f"`{s}` *(callable)*" if s in callables_set else f"`{s}`" for s in syms
            )
            lines.append(f"- **`statoxide.{mod}` ({len(syms)}):** {formatted}")
    else:
        lines.append("- None — 100% of exported `.pyi` symbols are covered in Oracle tests.")

    lines.extend(rust_surface_parity.render_markdown_section(parity))

    lines.extend(
        [
            "",
            "## Coverage Matrix Status Tag Breakdown",
            "",
            "| Status Tag | Count |",
            "| --- | ---: |",
        ]
    )

    for tag in STATUS_TAGS:
        lines.append(f"| `{tag}` | {cm['status_tag_counts'][tag]} |")
    lines.append(f"| **Total Tagged Items** | **{cm['total_tagged_items']}** |")

    lines.extend(
        [
            "",
            "## Per-Crate Registry & Coverage",
            "",
            (
                "| Crate | Tier | Rust Benches | Rust Cases | "
                "Python `.pyi` Symbols | In Matrix Registry |"
            ),
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )

    registered_set = set(cm["registered_crates"])
    for crate, tier in ws["crates"].items():
        b_count = rb["crates"][crate]["bench_count"]
        c_count = rb["crates"][crate]["case_count"]
        pyi_mod = CRATE_TO_PYI_MODULE.get(crate)
        pyi_count = (
            str(ps["modules"][pyi_mod]["api_symbol_count"])
            if pyi_mod and pyi_mod in ps["modules"]
            else "-"
        )
        in_reg = "yes" if crate in registered_set else "MISSING"
        lines.append(f"| `{crate}` | `{tier}` | {b_count} | {c_count} | {pyi_count} | {in_reg} |")

    if ver["errors"]:
        lines.extend(["", "## Verification Errors", ""])
        for err in ver["errors"]:
            lines.append(f"- {err}")

    return "\n".join(lines) + "\n"


def render_stdout_summary(report: dict[str, Any]) -> str:
    """Render a compact ASCII summary table for terminal output."""
    ws = report["workspace"]
    rb = report["rust_benchmarks"]
    pb = report["python_benchmarks"]
    ps = report["python_stubs"]
    ora = report["oracles"]
    sa = report["symbol_audit"]
    rba = sa["rust_bench_audit"]
    lca = sa["layout_and_concurrency_audit"]
    cm = report["coverage_matrix"]
    br = report["bench_coverage_ratchet"]
    ver = report["verification"]

    lines: list[str] = [
        "StatOxide Ecosystem Coverage & Benchmark Audit",
        "=" * 72,
        (
            f"Crates           : {ws['total_crates']} "
            f"(kernel={ws['tier_counts']['kernel']}, "
            f"domain={ws['tier_counts']['domain']}, "
            f"surface={ws['tier_counts']['surface']})"
        ),
        (
            f"Rust Benches     : {rb['crates_with_benches']}/{rb['total_crates']} crates "
            f"({rb['coverage_pct']:.1f}%) | "
            f"{rb['non_surface_with_benches']}/{rb['non_surface_crates']} non-surface "
            f"({rb['non_surface_coverage_pct']:.1f}%) | "
            f"{rb['total_bench_files']} files, {rb['total_bench_cases']} cases"
        ),
        (
            f"Python Benches   : {pb['script_count']} scripts "
            f"({pb['rival_paired_script_count']} rival-paired, "
            f"{pb['self_only_script_count']} self-only, +{len(pb['helpers'])} helpers)"
        ),
        (
            f"Python Stubs     : {ps['total_api_symbols']} API symbols across "
            f"{ps['module_count']} .pyi files "
            f"({sa['total_symbols']} across {sa['total_submodules']} submodules)"
        ),
        (
            f"Symbol Oracles   : {sa['oracle_covered_symbols']}/{sa['total_symbols']} "
            f"({sa['oracle_coverage_pct']:.1f}%) | callables "
            f"{sa['oracle_callable_covered_symbols']}/{sa['total_callable_symbols']} "
            f"({sa['oracle_callable_coverage_pct']:.1f}%)"
        ),
        (
            f"Rival PyBench    : {sa['rival_paired_bench_covered_symbols']}/{sa['total_symbols']} "
            f"({sa['rival_paired_bench_coverage_pct']:.1f}%, floor>="
            f"{sa['min_rival_paired_bench_symbols']}) across "
            f"{len(sa['rival_paired_scripts'])} rival-paired scripts"
        ),
        (
            f"Self-Only Reg    : {sa['self_only_regression_covered_symbols']}/{sa['total_symbols']} "
            f"({sa['self_only_regression_coverage_pct']:.1f}%) across "
            f"{len(sa['self_only_scripts'])} script(s) "
            f"({sa['self_only_without_rival_symbols']} symbols lack rival pairing)"
        ),
        (
            f"Bench Ratchet    : Rust L1 {br['rust_layer1_tier_a']['actual_count']}/"
            f"{br['rust_layer1_tier_a']['baseline_count']} grandfathered "
            f"({len(br['rust_layer1_tier_a']['new_unbenched'])} new, "
            f"{len(br['rust_layer1_tier_a']['stale_grandfathered'])} stale) | "
            f"Py L2 {br['python_layer2_rival_callables']['actual_count']}/"
            f"{br['python_layer2_rival_callables']['baseline_count']} grandfathered "
            f"({len(br['python_layer2_rival_callables']['new_unbenched'])} new, "
            f"{len(br['python_layer2_rival_callables']['stale_grandfathered'])} stale)"
        ),
        (
            f"Oracle Suite     : {ora['total_test_functions']} test functions across "
            f"{ora['file_count']} files"
        ),
        (
            f"Matrix Registry  : {len(cm['registered_crates'])}/{ws['total_crates']} crates "
            f"({'present' if cm['present'] else 'MISSING'})"
        ),
        "",
        "Tier-A Self-Audit Hints:",
        f"  Layout/Threads : {lca['hint']}",
        (
            "  Missing Rust   : "
            + (
                ", ".join(rba["non_surface_crates_missing_benches"])
                if rba["non_surface_crates_missing_benches"]
                else "none"
            )
        ),
        (
            "  Uncov Callables: "
            + (
                "; ".join(
                    f"{m}: {', '.join(syms)}"
                    for m, syms in sa["oracle_uncovered_callables_by_module"].items()
                )
                if sa["oracle_uncovered_callables_by_module"]
                else "none"
            )
        ),
        *rust_surface_parity.render_stdout_lines(report["rust_surface_parity"]),
        "",
        "Coverage Matrix Tags:",
    ]
    tag_parts = [f"{tag}={cm['status_tag_counts'][tag]}" for tag in STATUS_TAGS]
    lines.append("  " + " | ".join(tag_parts) + f" | total={cm['total_tagged_items']}")

    lines.extend(
        [
            "",
            (
                f"{'Crate':<16} {'Tier':<9} {'Rust Benches':>12} {'Cases':>6} "
                f"{'Py Symbols':>10} {'Registry':>10}"
            ),
            "-" * 68,
        ]
    )
    registered_set = set(cm["registered_crates"])
    for crate, tier in ws["crates"].items():
        b_count = rb["crates"][crate]["bench_count"]
        c_count = rb["crates"][crate]["case_count"]
        pyi_mod = CRATE_TO_PYI_MODULE.get(crate)
        pyi_str = (
            str(ps["modules"][pyi_mod]["api_symbol_count"])
            if pyi_mod and pyi_mod in ps["modules"]
            else "-"
        )
        reg_str = "OK" if crate in registered_set else "MISSING"
        lines.append(
            f"{crate:<16} {tier:<9} {b_count:>12} {c_count:>6} {pyi_str:>10} {reg_str:>10}"
        )

    lines.append("-" * 68)
    lines.append(f"Audit status     : {'PASS' if ver['ok'] else 'FAIL'}")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit StatOxide crate coverage, benchmarks, Python stubs, and oracles."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "Exit non-zero if any crate in tools/policy.toml is missing from "
            "docs/developer/roadmap/coverage-matrix.md or crates/statoxide/src/lib.rs, "
            "if any non-surface crate is missing a Layer-1 Rust suite under "
            "crates/so-bench/src/suites/*.rs, if any matrix-taking crate is missing "
            "dual-layout Rust benches or non-empty RowMajor Rust tests, if .pyi Symbol "
            "Oracle coverage is below 100.0%%, if any self-only Python bench symbol lacks "
            "rival pairing, if rival-paired PyBench symbols drop below "
            f"{MIN_RIVAL_PAIRED_BENCH_SYMBOLS}, if so-py has missing enum variants on "
            "exposed enums, if declared bench files fail to exist, if so-py <-> .pyi stubs "
            "drift, or if the Rust/Python Tier-A or zero-direct-test ratchets regress or "
            "contain stale entries."
        ),
    )
    r_group = parser.add_mutually_exclusive_group()
    r_group.add_argument(
        "--r-repo",
        dest="r_repo",
        type=Path,
        default=None,
        help=(
            "Optional path to companion r-statoxide checkout (defaults to sibling "
            "../r-statoxide when DESCRIPTION is present)."
        ),
    )
    r_group.add_argument(
        "--no-r-repo",
        action="store_true",
        help=(
            "Disable automatic sibling ../r-statoxide detection (useful to verify "
            "single-repo GitHub Actions CI mode)."
        ),
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help=f"Write JSON report to path (default: {DEFAULT_JSON_OUT.as_posix()}).",
    )
    parser.add_argument(
        "--markdown",
        dest="markdown_path",
        type=Path,
        default=None,
        help="Optional path to write a Markdown summary report.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress stdout summary output.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    report = collect_report(repo_root, r_repo=args.r_repo, no_r_repo=args.no_r_repo)

    if args.json_path is not None:
        json_out = args.json_path if args.json_path.is_absolute() else (repo_root / args.json_path)
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.markdown_path is not None:
        md_out = (
            args.markdown_path
            if args.markdown_path.is_absolute()
            else (repo_root / args.markdown_path)
        )
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_markdown(report), encoding="utf-8")

    if not args.quiet:
        sys.stdout.write(render_stdout_summary(report))

    if args.verify and not report["verification"]["ok"]:
        sys.stderr.write("coverage_report.py --verify FAILED:\n")
        for err in report["verification"]["errors"]:
            sys.stderr.write(f"  - {err}\n")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
