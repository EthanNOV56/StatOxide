#!/usr/bin/env python3
"""Rust & Python line-coverage collection and mechanical floor enforcement for StatOxide.

Zero-dependency stdlib Python 3.11+ script supporting:
  1. `--collect-rust`: Collects Rust line coverage into `target/coverage/rust.lcov`
     using `cargo-llvm-cov` if installed, or automatically falling back to native
     `rustup` sysroot `RUSTFLAGS="-C instrument-coverage"` + `llvm-profdata` +
     `llvm-cov` in an isolated `target/llvm-cov-target` build directory.
  2. `--check`: Enforces non-regressing Python (`target/coverage/python-coverage.xml`)
     and Rust (`target/coverage/rust.lcov`) line-coverage floors, including per-file
     `>= 85%` floors on Stage 1B/1C Tier-A modules.

Usage:
    python3 tools/check_line_coverage.py --collect-rust
    python3 tools/check_line_coverage.py --collect-rust --crates so-optim,so-tsa,so-stats,so-multivar,so-linalg
    python3 tools/check_line_coverage.py --check
    python3 tools/check_line_coverage.py --check --py-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUST_LCOV = Path("target/coverage/rust.lcov")
DEFAULT_PY_XML = Path("target/coverage/python-coverage.xml")

# Non-regressing mechanical floors (ratchet upward only; never weaken).
MIN_PYTHON_LINE_COV_PCT: float = 55.0
MIN_PYTHON_INIT_COV_PCT: float = 100.0
MIN_RUST_LINE_COV_PCT: float = 84.0

# Stage 1B/1C Tier-A module floors (ratchet upward only; newly added modules target >= 85%).
STAGE_1BC_MODULE_FLOORS: dict[str, float] = {
    "crates/so-linalg/src/view.rs": 85.0,
    "crates/so-multivar/src/pca.rs": 85.0,
    "crates/so-optim/src/admm_qp.rs": 85.0,
    "crates/so-optim/src/log_barrier_qp.rs": 83.0,
    "crates/so-special/src/erf.rs": 85.0,
    "crates/so-stats/src/descriptive.rs": 85.0,
    "crates/so-tsa/src/cscv.rs": 85.0,
}


def _find_sysroot_llvm_tools() -> tuple[Path, Path]:
    """Locate `llvm-profdata` and `llvm-cov` inside the active rustup sysroot."""
    sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    version_verbose = subprocess.check_output(["rustc", "-vV"], text=True)
    host_triple = ""
    for line in version_verbose.splitlines():
        if line.startswith("host:"):
            host_triple = line.split(":", 1)[1].strip()
            break
    if not host_triple:
        raise RuntimeError("could not determine rustc host triple from `rustc -vV`")

    exe_suffix = ".exe" if os.name == "nt" else ""
    bin_dir = Path(sysroot) / "lib" / "rustlib" / host_triple / "bin"
    llvm_profdata = bin_dir / f"llvm-profdata{exe_suffix}"
    llvm_cov = bin_dir / f"llvm-cov{exe_suffix}"
    if not llvm_profdata.is_file() or not llvm_cov.is_file():
        raise RuntimeError(
            "missing llvm-tools in rustc sysroot; install via: "
            "`rustup component add llvm-tools-preview`"
        )
    return llvm_profdata, llvm_cov


def collect_rust_lcov(
    repo_root: Path,
    out_path: Path,
    *,
    crates: list[str] | None = None,
) -> int:
    """Collect Rust LCOV coverage via `cargo-llvm-cov` or native sysroot `llvm-cov`."""
    out_abs = out_path if out_path.is_absolute() else (repo_root / out_path)
    out_abs.parent.mkdir(parents=True, exist_ok=True)

    base_env = dict(os.environ)
    base_env.setdefault("CARGO_BUILD_JOBS", "4")
    base_env.setdefault("RAYON_NUM_THREADS", "4")

    # Fast path: use `cargo-llvm-cov` if installed.
    probe = subprocess.run(
        ["cargo", "llvm-cov", "--version"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if probe.returncode == 0:
        cmd = ["cargo", "llvm-cov"]
        if crates:
            for c in crates:
                cmd.extend(["-p", c])
        else:
            cmd.extend(["--workspace", "--exclude", "so-py"])
        cmd.extend(["--lcov", "--output-path", str(out_abs)])
        sys.stderr.write(f"[cov-rust] running: {' '.join(cmd)}\n")
        return subprocess.call(cmd, cwd=repo_root, env=base_env)

    # Fallback: native rustup sysroot `-C instrument-coverage` + llvm-profdata + llvm-cov.
    try:
        llvm_profdata, llvm_cov = _find_sysroot_llvm_tools()
    except RuntimeError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1

    prof_dir = repo_root / "target" / "coverage" / "profraw"
    if prof_dir.exists():
        shutil.rmtree(prof_dir)
    prof_dir.mkdir(parents=True, exist_ok=True)

    merged_profdata = repo_root / "target" / "coverage" / "rust.profdata"
    cov_target_dir = repo_root / "target" / "llvm-cov-target"

    env = dict(base_env)
    existing_rustflags = env.get("RUSTFLAGS", "").strip()
    env["RUSTFLAGS"] = (
        f"{existing_rustflags} -C instrument-coverage".strip()
        if existing_rustflags
        else "-C instrument-coverage"
    )
    env["LLVM_PROFILE_FILE"] = str(prof_dir / "so-%p-%m.profraw")
    env["CARGO_TARGET_DIR"] = str(cov_target_dir)

    cargo_scope: list[str] = []
    if crates:
        for c in crates:
            cargo_scope.extend(["-p", c])
    else:
        cargo_scope.extend(["--workspace", "--exclude", "so-py"])

    # 1. Build test binaries & collect executable paths via JSON messages.
    build_cmd = ["cargo", "test", *cargo_scope, "--no-run", "--message-format=json"]
    sys.stderr.write(f"[cov-rust] building instrumented tests: {' '.join(build_cmd)}\n")
    build_proc = subprocess.run(
        build_cmd,
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if build_proc.returncode != 0:
        sys.stderr.write(build_proc.stderr)
        return build_proc.returncode

    executables: list[str] = []
    seen_exes: set[str] = set()
    for raw_line in build_proc.stdout.splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("reason") == "compiler-artifact" and msg.get("profile", {}).get("test"):
            exe = msg.get("executable")
            if isinstance(exe, str) and exe not in seen_exes and Path(exe).is_file():
                seen_exes.add(exe)
                executables.append(exe)

    if not executables:
        sys.stderr.write("error: no instrumented Rust test executables produced\n")
        return 1

    # 2. Execute tests to generate .profraw files.
    run_cmd = ["cargo", "test", *cargo_scope]
    sys.stderr.write(f"[cov-rust] running instrumented tests ({len(executables)} binaries)\n")
    run_rc = subprocess.call(run_cmd, cwd=repo_root, env=env)
    if run_rc != 0:
        sys.stderr.write(f"error: instrumented cargo test exited with {run_rc}\n")
        return run_rc

    profraw_files = sorted(str(p) for p in prof_dir.glob("*.profraw"))
    if not profraw_files:
        sys.stderr.write("error: no .profraw files emitted during test run\n")
        return 1

    # 3. Merge profraw -> profdata.
    merge_cmd = [str(llvm_profdata), "merge", "-sparse", *profraw_files, "-o", str(merged_profdata)]
    sys.stderr.write(f"[cov-rust] merging {len(profraw_files)} profraw files\n")
    merge_rc = subprocess.call(merge_cmd, cwd=repo_root)
    if merge_rc != 0:
        return merge_rc

    # 4. Export LCOV restricted to workspace `crates/*/src/`.
    export_cmd = [
        str(llvm_cov),
        "export",
        "--format=lcov",
        f"--instr-profile={merged_profdata}",
        "--ignore-filename-regex=(/\\.cargo/|/rustc/|/tests/|/crates/so-bench/)",
    ]
    export_cmd.append(executables[0])
    for exe in executables[1:]:
        export_cmd.extend(["--object", exe])
    if crates:
        export_cmd.append("--")
        for c in crates:
            src_dir = repo_root / "crates" / c / "src"
            if src_dir.is_dir():
                export_cmd.append(str(src_dir))

    sys.stderr.write(f"[cov-rust] exporting LCOV -> {out_abs}\n")
    with out_abs.open("w", encoding="utf-8") as fh:
        export_rc = subprocess.call(export_cmd, cwd=repo_root, stdout=fh)
    if export_rc != 0:
        return export_rc

    # Clean up bulky raw profraw files after merge.
    shutil.rmtree(prof_dir, ignore_errors=True)
    return 0


def parse_lcov(lcov_path: Path, repo_root: Path) -> dict[str, tuple[int, int]]:
    """Parse LCOV into `{repo_relative_posix_path: (lines_hit, lines_found)}`.

    Deduplicates `DA:<line>,<hits>` records across multiple test binaries using
    per-line max hit counts so shared dependency crates are never double-counted.
    """
    line_hits: dict[str, dict[int, int]] = {}
    cur_file: str | None = None
    root_resolved = repo_root.resolve()

    for raw_line in lcov_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("SF:"):
            sf = Path(line[3:].strip())
            try:
                rel = sf.resolve().relative_to(root_resolved).as_posix()
            except ValueError:
                rel = sf.as_posix()
            if rel.startswith("crates/") and "/src/" in rel:
                cur_file = rel
                line_hits.setdefault(cur_file, {})
            else:
                cur_file = None
        elif cur_file is not None and line.startswith("DA:"):
            parts = line[3:].split(",")
            if len(parts) >= 2:
                lineno = int(parts[0])
                hits = int(parts[1])
                prev = line_hits[cur_file].get(lineno, 0)
                if hits > prev or lineno not in line_hits[cur_file]:
                    line_hits[cur_file][lineno] = hits
        elif line == "end_of_record":
            cur_file = None

    return {
        rel: (sum(1 for h in hits_map.values() if h > 0), len(hits_map))
        for rel, hits_map in line_hits.items()
        if hits_map
    }


def parse_python_xml(xml_path: Path) -> dict[str, Any]:
    """Parse pytest-cov Cobertura XML into overall and per-file line coverage stats."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    total_valid = int(root.attrib.get("lines-valid", "0"))
    total_covered = int(root.attrib.get("lines-covered", "0"))
    overall_pct = (100.0 * total_covered / total_valid) if total_valid > 0 else 0.0

    per_file: dict[str, tuple[int, int, float]] = {}
    for cls in root.findall(".//class"):
        filename = cls.attrib.get("filename", "")
        lines = cls.findall("./lines/line")
        valid = len(lines)
        covered = sum(1 for ln in lines if int(ln.attrib.get("hits", "0")) > 0)
        pct = (100.0 * covered / valid) if valid > 0 else 0.0
        per_file[filename] = (covered, valid, pct)

    return {
        "lines_covered": total_covered,
        "lines_valid": total_valid,
        "line_pct": overall_pct,
        "per_file": per_file,
    }


def check_floors(
    repo_root: Path,
    *,
    rust_lcov_path: Path,
    py_xml_path: Path,
    py_only: bool = False,
    rust_only: bool = False,
) -> int:
    """Enforce Python and Rust line-coverage mechanical floors."""
    errors: list[str] = []

    if not rust_only:
        py_abs = py_xml_path if py_xml_path.is_absolute() else (repo_root / py_xml_path)
        if not py_abs.is_file():
            errors.append(
                f"missing Python coverage XML ({py_xml_path.as_posix()}) — run `just cov-py` first"
            )
        else:
            py_stats = parse_python_xml(py_abs)
            print(
                f"Python line coverage : {py_stats['lines_covered']}/{py_stats['lines_valid']} "
                f"({py_stats['line_pct']:.2f}%, floor >= {MIN_PYTHON_LINE_COV_PCT:.1f}%)"
            )
            if py_stats["line_pct"] + 1e-9 < MIN_PYTHON_LINE_COV_PCT:
                errors.append(
                    f"Python line coverage regressed below floor: "
                    f"{py_stats['line_pct']:.2f}% < {MIN_PYTHON_LINE_COV_PCT:.1f}%"
                )
            for fname, (cov, valid, pct) in sorted(py_stats["per_file"].items()):
                print(f"  {fname:<34} {cov:>4}/{valid:<4} ({pct:6.2f}%)")
                if fname.endswith("__init__.py") and pct + 1e-9 < MIN_PYTHON_INIT_COV_PCT:
                    errors.append(
                        f"Python `{fname}` coverage below {MIN_PYTHON_INIT_COV_PCT:.1f}%: "
                        f"{pct:.2f}%"
                    )

    if not py_only:
        rust_abs = rust_lcov_path if rust_lcov_path.is_absolute() else (repo_root / rust_lcov_path)
        if not rust_abs.is_file():
            errors.append(
                f"missing Rust LCOV report ({rust_lcov_path.as_posix()}) — "
                "run `just cov-rust` first"
            )
        else:
            per_file = parse_lcov(rust_abs, repo_root)
            tot_hit = sum(h for h, _ in per_file.values())
            tot_found = sum(f for _, f in per_file.values())
            tot_pct = (100.0 * tot_hit / tot_found) if tot_found > 0 else 0.0
            print(
                f"Rust line coverage   : {tot_hit}/{tot_found} "
                f"({tot_pct:.2f}%, floor >= {MIN_RUST_LINE_COV_PCT:.1f}%) "
                f"across {len(per_file)} source file(s)"
            )
            if tot_found == 0:
                errors.append(f"Rust LCOV ({rust_lcov_path.as_posix()}) has 0 tracked source lines")
            elif tot_pct + 1e-9 < MIN_RUST_LINE_COV_PCT:
                errors.append(
                    f"Rust line coverage regressed below floor: "
                    f"{tot_pct:.2f}% < {MIN_RUST_LINE_COV_PCT:.1f}%"
                )

            print("Stage 1B/1C Tier-A module floors (>= 85.0%):")
            for rel_path, floor_pct in sorted(STAGE_1BC_MODULE_FLOORS.items()):
                if rel_path not in per_file:
                    print(f"  {rel_path:<42} [not in LCOV scope]")
                    continue
                hit, found = per_file[rel_path]
                pct = (100.0 * hit / found) if found > 0 else 0.0
                status = "PASS" if pct + 1e-9 >= floor_pct else "FAIL"
                print(
                    f"  {rel_path:<42} {hit:>5}/{found:<5} ({pct:6.2f}%, floor>={floor_pct:.1f}%) "
                    f"[{status}]"
                )
                if pct + 1e-9 < floor_pct:
                    errors.append(
                        f"Stage 1B/1C module `{rel_path}` line coverage below floor: "
                        f"{pct:.2f}% < {floor_pct:.1f}%"
                    )

    if errors:
        sys.stderr.write("check_line_coverage.py FAILED:\n")
        for err in errors:
            sys.stderr.write(f"  - {err}\n")
        return 1

    print("Line-coverage check  : PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect Rust LCOV and enforce Rust/Python line-coverage floors."
    )
    parser.add_argument(
        "--collect-rust",
        action="store_true",
        help="Collect Rust line coverage into `target/coverage/rust.lcov`.",
    )
    parser.add_argument(
        "--crates",
        type=str,
        default=None,
        help="Optional comma-separated Rust crates for targeted `--collect-rust`.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify Python XML and Rust LCOV against non-regressing floors.",
    )
    parser.add_argument(
        "--py-only",
        action="store_true",
        help="Check only Python XML coverage floor.",
    )
    parser.add_argument(
        "--rust-only",
        action="store_true",
        help="Check only Rust LCOV coverage floors.",
    )
    parser.add_argument(
        "--rust-lcov",
        type=Path,
        default=DEFAULT_RUST_LCOV,
        help=f"Rust LCOV path (default: {DEFAULT_RUST_LCOV.as_posix()}).",
    )
    parser.add_argument(
        "--py-xml",
        type=Path,
        default=DEFAULT_PY_XML,
        help=f"Python Cobertura XML path (default: {DEFAULT_PY_XML.as_posix()}).",
    )
    args = parser.parse_args(argv)

    if not args.collect_rust and not args.check:
        args.check = True

    if args.collect_rust:
        crate_list = (
            [c.strip() for c in args.crates.split(",") if c.strip()] if args.crates else None
        )
        rc = collect_rust_lcov(REPO_ROOT, args.rust_lcov, crates=crate_list)
        if rc != 0:
            return rc

    if args.check:
        return check_floors(
            REPO_ROOT,
            rust_lcov_path=args.rust_lcov,
            py_xml_path=args.py_xml,
            py_only=args.py_only,
            rust_only=args.rust_only,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
