#!/usr/bin/env python3
"""Ecosystem coverage, benchmark registry, and surface audit tool for StatOxide.

Zero-dependency stdlib Python 3.11+ script that inventories:
  1. Authoritative workspace crates and 3-tier topology from `tools/policy.toml`
  2. Rust Layer-1 benchmark targets (`crates/*/benches/*.rs` and `Cargo.toml` `[[bench]]`)
  3. Python benchmark scripts (`py-statoxide/benches/*.py`)
  4. Python exported symbol counts (`py-statoxide/statoxide/*.pyi`)
  5. Oracle verification test files and test functions (`py-statoxide/tests/oracles/`)
  6. `docs/developer/roadmap/coverage-matrix.md` crate registry completeness and
     machine-parseable status tag breakdown (`[Shipped]`, `[Partial]`,
     `[Gap:P0]`, `[Gap:P1]`, `[Gap:P2]`, `[Anti-Goal]`)

Usage:
    python3 tools/coverage_report.py
    python3 tools/coverage_report.py --verify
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
RE_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
RE_MD_SEP_CELL = re.compile(r"^:?-{3,}:?$")

REGISTRY_HEADING_CANON = "workspace crate coverage & benchmark registry"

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
    "so-py": "__init__",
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


def scan_rust_benches(repo_root: Path, crate_tiers: dict[str, str]) -> dict[str, Any]:
    """Scan Rust `crates/*/benches/*.rs` files and `Cargo.toml` `[[bench]]` declarations."""
    per_crate: dict[str, dict[str, Any]] = {}
    missing_declared: list[dict[str, str]] = []
    missing_crates: list[str] = []
    total_bench_files = 0
    total_declared_benches = 0

    for crate, tier in crate_tiers.items():
        crate_dir = repo_root / "crates" / crate
        cargo_toml = crate_dir / "Cargo.toml"
        benches_dir = crate_dir / "benches"

        if not cargo_toml.is_file():
            missing_crates.append(crate)

        discovered_files: list[str] = []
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

        # Combine discovered files and existing explicit-path declared benches without duplicates.
        existing_paths = sorted(
            set(discovered_files) | {d["path"] for d in declared if d["exists"]}
        )
        total_bench_files += len(existing_paths)
        per_crate[crate] = {
            "tier": tier,
            "bench_files": existing_paths,
            "bench_count": len(existing_paths),
            "declared_benches": declared,
        }

    crates_with_benches = sum(1 for info in per_crate.values() if info["bench_count"] > 0)
    non_surface_crates = [c for c, t in crate_tiers.items() if t != "surface"]
    non_surface_with_benches = sum(
        1 for c in non_surface_crates if per_crate[c]["bench_count"] > 0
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
        "total_bench_files": total_bench_files,
        "total_declared_benches": total_declared_benches,
        "missing_declared_benches": missing_declared,
        "missing_crates": missing_crates,
    }


def scan_python_benches(repo_root: Path) -> dict[str, Any]:
    """Scan `py-statoxide/benches/*.py` separating benchmark scripts from helper modules."""
    benches_dir = repo_root / "py-statoxide" / "benches"
    scripts: list[str] = []
    helpers: list[str] = []
    if benches_dir.is_dir():
        for path in sorted(benches_dir.glob("*.py")):
            rel = path.relative_to(repo_root).as_posix()
            if path.name.startswith("bench_"):
                scripts.append(rel)
            else:
                helpers.append(rel)
    return {
        "script_count": len(scripts),
        "scripts": scripts,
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
            continue

        idx += 1

    for tag in STATUS_TAGS:
        tag_counts[tag] = int(counter.get(tag, 0))

    registered_set = set(registered_crates)
    expected_set = set(crate_tiers.keys())
    missing_crates = [c for c in crate_tiers if c not in registered_set]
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
        "total_tagged_items": sum(tag_counts.values()),
    }


def collect_report(repo_root: Path) -> dict[str, Any]:
    """Build the complete ecosystem coverage and benchmark registry report."""
    crate_tiers = load_policy_crates(repo_root)
    tier_counts = {
        tier: sum(1 for t in crate_tiers.values() if t == tier) for tier in TIER_ORDER
    }
    rust_benches = scan_rust_benches(repo_root, crate_tiers)
    py_benches = scan_python_benches(repo_root)
    py_stubs = scan_python_stubs(repo_root)
    oracles = scan_oracles(repo_root)
    coverage_matrix = parse_coverage_matrix(repo_root, crate_tiers)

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
    if rust_benches["total_bench_files"] == 0:
        errors.append("zero Rust benchmarks found under crates/*/benches/*.rs")
    for missing in rust_benches["missing_declared_benches"]:
        errors.append(
            f"declared Rust bench `{missing['name']}` in `{missing['crate']}` "
            f"missing file `{missing['expected_path']}`"
        )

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
        "coverage_matrix": coverage_matrix,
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
    cm = report["coverage_matrix"]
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
            f"| Rust Bench Targets | {rb['total_bench_files']} files "
            f"({rb['total_declared_benches']} declared) |"
        ),
        (
            f"| Python Bench Scripts | {pb['script_count']} scripts "
            f"(+{len(pb['helpers'])} helper modules) |"
        ),
        (
            f"| Python Exported API Symbols | {ps['total_api_symbols']} symbols across "
            f"{ps['module_count']} `.pyi` stubs |"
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
        "",
        "## Coverage Matrix Status Tag Breakdown",
        "",
        "| Status Tag | Count |",
        "| --- | ---: |",
    ]

    for tag in STATUS_TAGS:
        lines.append(f"| `{tag}` | {cm['status_tag_counts'][tag]} |")
    lines.append(f"| **Total Tagged Items** | **{cm['total_tagged_items']}** |")

    lines.extend(
        [
            "",
            "## Per-Crate Registry & Coverage",
            "",
            "| Crate | Tier | Rust Benches | Python `.pyi` Symbols | In Matrix Registry |",
            "| --- | --- | ---: | ---: | --- |",
        ]
    )

    registered_set = set(cm["registered_crates"])
    for crate, tier in ws["crates"].items():
        b_count = rb["crates"][crate]["bench_count"]
        pyi_mod = CRATE_TO_PYI_MODULE.get(crate)
        pyi_count = (
            str(ps["modules"][pyi_mod]["api_symbol_count"])
            if pyi_mod and pyi_mod in ps["modules"]
            else "-"
        )
        in_reg = "yes" if crate in registered_set else "MISSING"
        lines.append(f"| `{crate}` | `{tier}` | {b_count} | {pyi_count} | {in_reg} |")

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
    cm = report["coverage_matrix"]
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
            f"{rb['total_bench_files']} files"
        ),
        f"Python Benches   : {pb['script_count']} scripts (+{len(pb['helpers'])} helpers)",
        (
            f"Python Stubs     : {ps['total_api_symbols']} API symbols across "
            f"{ps['module_count']} .pyi files"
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
        "Coverage Matrix Tags:",
    ]
    tag_parts = [f"{tag}={cm['status_tag_counts'][tag]}" for tag in STATUS_TAGS]
    lines.append("  " + " | ".join(tag_parts) + f" | total={cm['total_tagged_items']}")

    lines.extend(
        [
            "",
            f"{'Crate':<16} {'Tier':<9} {'Rust Benches':>12} {'Py Symbols':>10} {'Registry':>10}",
            "-" * 61,
        ]
    )
    registered_set = set(cm["registered_crates"])
    for crate, tier in ws["crates"].items():
        b_count = rb["crates"][crate]["bench_count"]
        pyi_mod = CRATE_TO_PYI_MODULE.get(crate)
        pyi_str = (
            str(ps["modules"][pyi_mod]["api_symbol_count"])
            if pyi_mod and pyi_mod in ps["modules"]
            else "-"
        )
        reg_str = "OK" if crate in registered_set else "MISSING"
        lines.append(f"{crate:<16} {tier:<9} {b_count:>12} {pyi_str:>10} {reg_str:>10}")

    lines.append("-" * 61)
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
            "docs/developer/roadmap/coverage-matrix.md, if zero Rust benchmarks exist, "
            "or if any declared bench file fails to exist."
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
    report = collect_report(repo_root)

    if args.json_path is not None:
        json_out = (
            args.json_path if args.json_path.is_absolute() else (repo_root / args.json_path)
        )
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
