#!/usr/bin/env python3
"""Optional browser WebAssembly builder for the StatOxide `/playground` docs page.

Compiles `crates/so-wasm` for `wasm32-unknown-unknown` with `--features wasm`,
runs `wasm-bindgen --target web` to emit `so_wasm.js` + `so_wasm_bg.wasm`,
optionally shrinks the binary via `wasm-opt -Oz` when available, and stages the
bundle into `target/wasm-playground/` and `target/docs-site/assets/wasm/`.

The static documentation site (`python tools/build_docs_site.py --verify`) does
NOT require this script to succeed offline — `/playground` automatically detects
`assets/wasm/so_wasm.js` at runtime and gracefully falls back to deterministic
precomputed outputs when no `.wasm` artifact is present.

Usage:
    python tools/build_wasm_playground.py --check
    python tools/build_wasm_playground.py
    python tools/build_wasm_playground.py --build-docs
    python tools/build_wasm_playground.py --dev --out target/docs-site
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WASM_STAGE_DIR = REPO_ROOT / "target" / "wasm-playground"
DEFAULT_DOCS_OUT = REPO_ROOT / "target" / "docs-site"
WASM_TARGET = "wasm32-unknown-unknown"


def _run(cmd: list[str], *, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=False)


def check_prerequisites() -> list[str]:
    """Return a list of missing WebAssembly build prerequisites (empty if ready)."""
    missing: list[str] = []

    if shutil.which("cargo") is None:
        missing.append("`cargo` not found on PATH (install Rust via https://rustup.rs)")

    if shutil.which("rustup") is None:
        missing.append("`rustup` not found on PATH (needed to verify wasm32 target)")
    else:
        targets = _run(["rustup", "target", "list", "--installed"])
        installed = {line.strip() for line in targets.stdout.splitlines() if line.strip()}
        if targets.returncode != 0 or WASM_TARGET not in installed:
            missing.append(
                f"Rust target `{WASM_TARGET}` not installed "
                f"(run: `rustup target add {WASM_TARGET}`)"
            )

    if shutil.which("wasm-bindgen") is None:
        missing.append(
            "`wasm-bindgen` CLI not found on PATH (run: `cargo install wasm-bindgen-cli`)"
        )

    return missing


def build_wasm_bundle(
    *,
    repo_root: Path = REPO_ROOT,
    stage_dir: Path = WASM_STAGE_DIR,
    docs_out: Path | None = DEFAULT_DOCS_OUT,
    release: bool = True,
    optimize: bool = True,
) -> list[Path]:
    """Compile `so-wasm` to WebAssembly and emit ES-module bindings into `stage_dir`."""
    cargo_cmd = [
        "cargo",
        "build",
        "-p",
        "so-wasm",
        "--target",
        WASM_TARGET,
        "--features",
        "wasm",
    ]
    if release:
        cargo_cmd.append("--release")

    print(f"[1/3] Running: {' '.join(cargo_cmd)}")
    proc = subprocess.run(cargo_cmd, cwd=str(repo_root), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"cargo build failed with exit code {proc.returncode}")

    profile = "release" if release else "debug"
    wasm_in = repo_root / "target" / WASM_TARGET / profile / "so_wasm.wasm"
    if not wasm_in.is_file():
        raise FileNotFoundError(f"expected compiled wasm artifact not found: {wasm_in}")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    bindgen_cmd = [
        "wasm-bindgen",
        "--target",
        "web",
        "--no-typescript",
        "--out-dir",
        str(stage_dir),
        "--out-name",
        "so_wasm",
        str(wasm_in),
    ]
    print(f"[2/3] Running: {' '.join(bindgen_cmd)}")
    bg_proc = subprocess.run(bindgen_cmd, cwd=str(repo_root), check=False)
    if bg_proc.returncode != 0:
        raise RuntimeError(f"wasm-bindgen failed with exit code {bg_proc.returncode}")

    bg_wasm = stage_dir / "so_wasm_bg.wasm"
    if optimize and release and bg_wasm.is_file():
        wasm_opt = shutil.which("wasm-opt")
        if wasm_opt is not None:
            print("[2.5/3] Optimizing WASM binary with `wasm-opt -Oz`")
            opt_proc = subprocess.run(
                [wasm_opt, "-Oz", str(bg_wasm), "-o", str(bg_wasm)],
                cwd=str(repo_root),
                check=False,
            )
            if opt_proc.returncode != 0:
                print(
                    "[warn] `wasm-opt` returned non-zero; keeping unoptimized wasm-bindgen output",
                    file=sys.stderr,
                )

    emitted = sorted(p for p in stage_dir.iterdir() if p.is_file())
    if docs_out is not None and docs_out.is_dir():
        dst_dir = docs_out / "assets" / "wasm"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in emitted:
            shutil.copy2(src, dst_dir / src.name)
        rel_dst = os.path.relpath(dst_dir, repo_root)
        print(f"[3/3] Copied {len(emitted)} WASM asset(s) into {rel_dst}/")
    else:
        rel_stage = os.path.relpath(stage_dir, repo_root)
        print(f"[3/3] Staged {len(emitted)} WASM asset(s) in {rel_stage}/")
        print("      Run `python tools/build_docs_site.py --verify` to bundle them into docs-site.")

    return emitted


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the optional StatOxide `so-wasm` browser playground bundle."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether `wasm32-unknown-unknown` and `wasm-bindgen` are installed and exit.",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Build with the Cargo debug profile instead of `--release`.",
    )
    parser.add_argument(
        "--no-opt",
        action="store_true",
        help="Skip optional `wasm-opt -Oz` post-processing even when available.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_DOCS_OUT,
        help="Docs site directory to copy `assets/wasm/*` into (default: target/docs-site).",
    )
    parser.add_argument(
        "--build-docs",
        action="store_true",
        help="Also run `tools/build_docs_site.py --verify` after compiling the WASM bundle.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    missing = check_prerequisites()
    if missing:
        print("Missing WebAssembly playground prerequisites:", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        print(
            "\nNote: Offline docs builds (`python tools/build_docs_site.py --verify`) do not "
            "require WASM tooling and automatically serve deterministic precomputed outputs.",
            file=sys.stderr,
        )
        return 1

    if args.check:
        wasm_opt_status = "found" if shutil.which("wasm-opt") else "not installed (optional)"
        print(f"[OK] Ready to build `so-wasm` for `{WASM_TARGET}` (wasm-opt: {wasm_opt_status})")
        return 0

    docs_out = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    t0 = time.monotonic()
    try:
        emitted = build_wasm_bundle(
            repo_root=REPO_ROOT,
            stage_dir=WASM_STAGE_DIR,
            docs_out=docs_out,
            release=not args.dev,
            optimize=not args.no_opt,
        )
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    elapsed = time.monotonic() - t0
    sizes = ", ".join(f"{p.name} ({p.stat().st_size / 1024:.1f} KiB)" for p in emitted)
    print(f"[PASS] Built WASM playground bundle in {elapsed:.2f}s: {sizes}")

    if args.build_docs:
        docs_script = REPO_ROOT / "tools" / "build_docs_site.py"
        rc = subprocess.run(
            [sys.executable, str(docs_script), "--out", str(docs_out), "--verify"],
            cwd=str(REPO_ROOT),
            check=False,
        ).returncode
        if rc != 0:
            return rc

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
