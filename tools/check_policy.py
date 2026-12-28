#!/usr/bin/env python3
"""Workspace policy guard for StatOxide.

Standard checks (rustfmt, clippy, cargo-deny, ruff, pytest) run directly via
justfile and CI. This script enforces the six workspace-specific invariants
that standard tools do not provide out of the box:

  1. arch                - Acyclic 3-tier crate DAG (`kernel <= domain <= surface`),
                           heavy-dep isolation, independent siblings & permanent zero-legacy guard
  2. unsafe-audit        - `#![forbid(unsafe_code)]` on configured crates & audited unsafe allowlist
  3. strict-lint-ratchet - Crate-root strict lint lock (`#![deny(...)]` / `cfg_attr(not(test))`)
  4. diff-guard          - Block newly added panics/unwraps/unsafe and bare `#[allow(...)]`
  5. hygiene             - SemVer/PEP-440 version parity, OSS desensitization, secrets & doc links
  6. markdown-math       - GFM Markdown inline-math safety across tracked `.md` files

Usage:
    python3 tools/check_policy.py
    python3 tools/check_policy.py --diff
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
import time
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "tools" / "policy.toml"

DEFAULT_TIER_RANKS: dict[str, int] = {
    "kernel": 0,
    "domain": 1,
    "surface": 2,
}

RE_UNSAFE_USE = re.compile(
    r"\bunsafe\s*\{|\bunsafe\s+fn\b|\bunsafe\s+impl\b|\bunsafe\s+trait\b|#!?\[\s*unsafe\s*\("
)
RE_ALLOW_UNSAFE = re.compile(r"#!?\[allow\([^)]*unsafe_code[^)]*\)\]")
RE_TEST_MOD_START = re.compile(r"^\s*(?:pub\s+)?mod\s+[a-zA-Z0-9_]+\s*\{")
RE_CFG_TEST = re.compile(r"^\s*#\[cfg\([^)]*\btest\b[^)]*\)\]")
RE_ALLOW_ATTR_START = re.compile(r"#!?\[allow\(")
RE_ALLOW_REASON = re.compile(r"\breason\s*=")
RE_STR_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"')
RE_CRATE_DENY_DIRECT = re.compile(r"^#!\[\s*(?:deny|forbid)\s*\((.*)\)\s*\]$", re.DOTALL)
RE_CRATE_DENY_CFG_NOT_TEST = re.compile(
    r"^#!\[\s*cfg_attr\s*\(\s*not\s*\(\s*test\s*\)\s*,\s*"
    r"(?:deny|forbid)\s*\((.*)\)\s*,?\s*\)\s*\]$",
    re.DOTALL,
)
RE_ZERO_LEGACY = re.compile(r"::legacy\b|\b(?:crate|super|self)::legacy\b|\bmod\s+legacy\b")
FORBIDDEN_LEGACY_POLICY_TABLES = (
    "legacy_quarantine",
    "legacy_internal_seams",
    "legacy_forbid_inherent_impls",
)

DIFF_FORBIDDEN: list[tuple[str, re.Pattern[str], str | None]] = [
    ("unwrap", re.compile(r"\.unwrap\s*\("), None),
    ("expect", re.compile(r"\.expect\s*\("), "policy: allow-expect"),
    ("panic", re.compile(r"\bpanic!\s*\("), None),
    ("todo", re.compile(r"\b(?:todo|unimplemented)!\s*\("), None),
    ("dbg", re.compile(r"\bdbg!\s*\("), None),
    ("unreachable", re.compile(r"\bunreachable!\s*\("), "policy: allow-unreachable"),
    (
        "bare_allow_safety",
        re.compile(r"#!?\[allow\([^)]*clippy::(?:unwrap_used|expect_used|panic|indexing_slicing)"),
        "policy: allow-safety-lint",
    ),
]

HYGIENE_FORBIDDEN: list[tuple[str, re.Pattern[str]]] = [
    ("unix-home-path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/", re.IGNORECASE)),
    (
        "windows-user-path",
        re.compile(r"[A-Za-z]:[/\\]Users[/\\][A-Za-z0-9._-]+[/\\]", re.IGNORECASE),
    ),
    ("local-mount-path", re.compile(r"/mnt/[A-Za-z0-9._-]+/")),
    (
        "personal-email",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@(?:163|126|qq|gmail|outlook|hotmail|icloud)\.com\b",
            re.IGNORECASE,
        ),
    ),
    (
        "private-rfc1918-ip",
        re.compile(
            r"(?:(?<=@)|(?<=//)|(?<=\")|(?<='))\b"
            r"(?:192\.168\.\d{1,3}\.\d{1,3}"
            r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
            r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    (
        "regional-mirror-url",
        re.compile(
            r"mirrors\.(?:aliyun\.com|tuna\.tsinghua\.edu\.cn|ustc\.edu\.cn)",
            re.IGNORECASE,
        ),
    ),
]

FORBIDDEN_TRACKED_PATH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("tracked-dotenv", re.compile(r"(?:^|/)\.env(?:\..+)?$")),
]

RE_FENCED_CODE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_MD_LINK = re.compile(r'(?:\]\(|href=")([^)"#]+)')
RE_MD_FENCE = re.compile(r"^\s*(?:>\s*)*(`{3,}|~{3,})(.*)$")
RE_MD_INLINE_CODE = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1")
RE_MD_ESCAPED_DOLLAR = re.compile(r"(?<!\\)((?:\\\\)*)\\\$")
RE_MD_DISPLAY_MATH = re.compile(r"\$\$.*?\$\$")
RE_MD_LEADING_SUBSCRIPT = re.compile(r"(?<!\$)\$_")
RE_MD_SLASH_DOLLAR = re.compile(r"\$/\$")
RE_MD_UNESCAPED_PIPE = re.compile(r"(?<!\\)(?:\\\\)*\|")
RE_MD_DISALLOWED_MACRO = re.compile(
    r"(?<!\\)(?:\\\\)*"
    r"(\\(?:operatorname|DeclareMathOperator|newcommand|renewcommand|def|href|url|style|class"
    r"|htmlId|unicode|require))"
    r"(?![A-Za-z])"
)
RE_MD_CURRENCY = re.compile(
    r"(?<![A-Za-z0-9_\\])\$\d[\d,]*(?:\.\d+)?(?:[KMBkmb])?"
    r"(?=(?:\s+(?![+\-*/=<>^\\$])|[,.;:!?)/]|$))"
)
OPENING_DOLLAR_ALLOWED_PREV = frozenset(" \t([{\"'*>|")

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private-key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("github-pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("openai-key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{20,}\b")),
    ("aws-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
]


@dataclasses.dataclass
class CheckResult:
    name: str
    passed: bool
    duration_s: float
    summary: str
    findings: list[str] = dataclasses.field(default_factory=list)


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def run_cmd(cmd: list[str], *, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=False)


def production_prefix_end_line(src: str) -> int:
    """Return 1-based line number where inline `#[cfg(test)] mod ... {` begins, else EOF+1."""
    lines = src.splitlines()
    for idx, line in enumerate(lines):
        if RE_CFG_TEST.match(line) and "not(test)" not in line:
            for look in range(idx + 1, min(idx + 5, len(lines))):
                if RE_TEST_MOD_START.match(lines[look]):
                    return idx + 1
                if lines[look].strip() and not lines[look].lstrip().startswith("#["):
                    break
    return len(lines) + 1


def is_test_rs(rel: str) -> bool:
    name = Path(rel).name
    return (
        "/tests/" in f"/{rel}"
        or "/benches/" in f"/{rel}"
        or name == "tests.rs"
        or name.endswith(("_tests.rs", "_test.rs"))
    )


def detect_cycles(adj: dict[str, set[str]]) -> list[str]:
    """Detect directed cycles in the workspace dependency graph via deterministic 3-color DFS."""
    findings: list[str] = []
    seen_cycles: set[tuple[str, ...]] = set()
    nodes = sorted(set(adj.keys()) | {dep for deps in adj.values() for dep in deps})
    state: dict[str, int] = {node: 0 for node in nodes}
    stack: list[str] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for dep in sorted(adj.get(node, set())):
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                idx = stack.index(dep)
                cycle = stack[idx:]
                # Canonicalize rotation so each cycle is reported once.
                min_pos = min(range(len(cycle)), key=cycle.__getitem__)
                canonical = tuple(cycle[min_pos:] + cycle[:min_pos])
                if canonical not in seen_cycles:
                    seen_cycles.add(canonical)
                    chain = " -> ".join([*canonical, canonical[0]])
                    findings.append(f"dependency cycle detected: {chain}")
            elif dep_state == 0:
                dfs(dep)
        stack.pop()
        state[node] = 2

    for node in nodes:
        if state[node] == 0:
            dfs(node)
    return findings


def scan_zero_legacy(
    repo_root: Path = REPO_ROOT,
    cfg: dict[str, Any] | None = None,
) -> list[str]:
    """Permanently forbid `legacy` modules, `::legacy` paths, and legacy policy tables."""
    findings: list[str] = []

    effective_cfg = cfg
    if effective_cfg is None:
        policy_path = repo_root / "tools" / "policy.toml"
        if policy_path.is_file():
            effective_cfg = load_config(policy_path)
    if effective_cfg is not None:
        arch = effective_cfg.get("architecture", {})
        for table in FORBIDDEN_LEGACY_POLICY_TABLES:
            if arch.get(table):
                findings.append(
                    f"tools/policy.toml: [architecture.{table}] must not define legacy rules "
                    "(workspace is permanently zero-legacy)"
                )

    crates_dir = repo_root / "crates"
    if not crates_dir.is_dir():
        return findings

    for crate_dir in sorted(p for p in crates_dir.iterdir() if p.is_dir()):
        legacy_file = crate_dir / "src" / "legacy.rs"
        if legacy_file.exists():
            findings.append(
                f"{legacy_file.relative_to(repo_root).as_posix()}: forbidden legacy module file "
                "(workspace is permanently zero-legacy)"
            )
        legacy_dir = crate_dir / "src" / "legacy"
        if legacy_dir.exists():
            rel_dir = legacy_dir.relative_to(repo_root).as_posix()
            findings.append(
                f"{rel_dir}: forbidden legacy module directory "
                "(workspace is permanently zero-legacy)"
            )

    for rs in sorted(crates_dir.rglob("*.rs")):
        rel = rs.relative_to(repo_root).as_posix()
        src = rs.read_text(encoding="utf-8")
        for lineno, line in enumerate(src.splitlines(), start=1):
            code = line.split("//", 1)[0]
            m = RE_ZERO_LEGACY.search(code)
            if m:
                findings.append(
                    f"{rel}:{lineno}: forbidden legacy reference `{m.group(0)}` "
                    "(workspace is permanently zero-legacy)"
                )
    return findings


def check_independent_siblings(
    adj: dict[str, set[str]], independent_siblings: list[list[str]]
) -> list[str]:
    """Forbid any dependency edge in either direction between independent sibling crates."""
    findings: list[str] = []
    for group in independent_siblings:
        group_set = set(group)
        for crate in group:
            for dep in sorted(adj.get(crate, set())):
                if dep in group_set and dep != crate:
                    findings.append(
                        f"independent sibling edge: `{crate}` -> `{dep}` "
                        f"(siblings {group} must be mutually independent)"
                    )
    return findings


def validate_arch_graph(
    pkg_deps: dict[str, list[str]],
    cfg: dict[str, Any],
    *,
    build_rs_crates: set[str] | None = None,
) -> list[str]:
    """Validate 3-tier monotonicity, acyclicity, isolation, and sibling constraints."""
    arch = cfg["architecture"]
    tiers: dict[str, str] = arch["tiers"]
    tier_ranks: dict[str, int] = arch.get("tier_ranks", DEFAULT_TIER_RANKS)
    heavy_deps: dict[str, list[str]] = arch.get("heavy_deps", {})
    pipelines: list[list[str]] = arch.get("unidirectional_pipelines", [])
    independent_siblings: list[list[str]] = arch.get("independent_siblings", [])
    no_build_rs: set[str] = set(arch.get("no_build_rs", []))
    zero_ws_deps: set[str] = set(arch.get("zero_workspace_deps", []))
    has_build_rs = build_rs_crates or set()

    ws_names = set(pkg_deps.keys())
    findings: list[str] = []
    adj: dict[str, set[str]] = defaultdict(set)

    for name in sorted(ws_names):
        tier = tiers.get(name)
        if tier is None:
            findings.append(f"crate `{name}` missing from tools/policy.toml [architecture.tiers]")
        elif tier not in tier_ranks:
            findings.append(
                f"crate `{name}` has unknown tier `{tier}` (expected one of {sorted(tier_ranks)})"
            )
        if name in no_build_rs and name in has_build_rs:
            findings.append(f"crate `{name}` must not have a build.rs")

        for dep_name in pkg_deps[name]:
            if dep_name in ws_names:
                adj[name].add(dep_name)
                if name in zero_ws_deps:
                    findings.append(
                        f"zero-workspace-deps violation: `{name}` must not depend on "
                        f"workspace crate `{dep_name}`"
                    )
                dep_tier = tiers.get(dep_name)
                if (
                    tier in tier_ranks
                    and dep_tier in tier_ranks
                    and tier_ranks[tier] < tier_ranks[dep_tier]
                ):
                    findings.append(
                        f"upward tier edge: `{name}` ({tier}) -> `{dep_name}` ({dep_tier})"
                    )
            if dep_name in heavy_deps and name not in set(heavy_deps[dep_name]):
                findings.append(
                    f"heavy dependency `{dep_name}` leaked into `{name}` "
                    f"(allowed: {heavy_deps[dep_name]})"
                )

    findings.extend(detect_cycles(adj))

    for pipe in pipelines:
        pos = {c: i for i, c in enumerate(pipe)}
        for crate in pipe:
            for dep in sorted(adj.get(crate, set())):
                if dep in pos and pos[dep] > pos[crate]:
                    findings.append(f"reverse pipeline edge: `{crate}` -> `{dep}`")

    findings.extend(check_independent_siblings(adj, independent_siblings))
    return findings


def check_arch(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    res = run_cmd(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=repo_root)
    if res.returncode != 0:
        return CheckResult(
            "arch", False, time.monotonic() - t0, "cargo metadata failed", [res.stderr.strip()]
        )

    meta = json.loads(res.stdout)
    pkg_deps: dict[str, list[str]] = {}
    build_rs_crates: set[str] = set()
    for pkg in meta["packages"]:
        name = pkg["name"]
        if (Path(pkg["manifest_path"]).parent / "build.rs").exists():
            build_rs_crates.add(name)
        deps = [
            dep["name"]
            for dep in pkg.get("dependencies", [])
            if dep.get("kind") in (None, "build")
        ]
        pkg_deps[name] = deps

    findings = validate_arch_graph(pkg_deps, cfg, build_rs_crates=build_rs_crates)
    findings.extend(scan_zero_legacy(repo_root, cfg))

    heavy_deps = cfg["architecture"].get("heavy_deps", {})
    return CheckResult(
        "arch",
        not findings,
        time.monotonic() - t0,
        f"verified {len(pkg_deps)} crates across 3-tier DAG (kernel/domain/surface), "
        f"{len(heavy_deps)} isolated heavy deps & 0 legacy modules"
        if not findings
        else f"{len(findings)} architecture/isolation violation(s)",
        findings,
    )


def check_unsafe_audit(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    ua = cfg["unsafe_audit"]
    forbid_files: list[str] = ua.get("forbid_crates", [])
    allowed: dict[str, str] = ua.get("allowed_files", {})
    findings: list[str] = []

    for rel in forbid_files:
        p = repo_root / rel
        if not p.is_file():
            findings.append(f"configured forbid_crates file missing: {rel}")
        elif "#![forbid(unsafe_code)]" not in p.read_text(encoding="utf-8"):
            findings.append(f"{rel}: missing `#![forbid(unsafe_code)]`")

    crates_dir = repo_root / "crates"
    if crates_dir.is_dir():
        for rs in sorted(crates_dir.rglob("*.rs")):
            rel = rs.relative_to(repo_root).as_posix()
            if is_test_rs(rel) or rel in allowed:
                continue
            src = rs.read_text(encoding="utf-8")
            prod_lines = [
                ln.split("//", 1)[0]
                for ln in src.splitlines()[: production_prefix_end_line(src) - 1]
            ]
            prod = "\n".join(prod_lines)
            if RE_UNSAFE_USE.search(prod) or RE_ALLOW_UNSAFE.search(prod):
                findings.append(
                    f"{rel}: unauthorized unsafe code outside tools/policy.toml allowlist"
                )

    return CheckResult(
        "unsafe-audit",
        not findings,
        time.monotonic() - t0,
        f"verified {len(forbid_files)} forbid(unsafe_code) crates & "
        f"{len(allowed)} audited unsafe file(s)"
        if not findings
        else f"{len(findings)} unauthorized unsafe finding(s)",
        findings,
    )


def _extract_balanced_bracket(text: str, start_idx: int) -> str:
    """Extract `#![...]` or `#[...]` from `start_idx` through its matching `]`."""
    open_idx = text.find("[", start_idx)
    if open_idx == -1:
        return text[start_idx:]
    depth = 0
    in_str = False
    escaped = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start_idx : idx + 1]
    return text[start_idx:]


def _extract_crate_denied_lints(src: str) -> set[str]:
    """Return lint names denied/forbidden at crate root."""
    prod_lines = [
        ln.split("//", 1)[0]
        for ln in src.splitlines()[: production_prefix_end_line(src) - 1]
    ]
    prod = "\n".join(prod_lines)
    lints: set[str] = set()
    pos = 0
    while True:
        idx = prod.find("#![", pos)
        if idx == -1:
            break
        attr = _extract_balanced_bracket(prod, idx)
        pos = idx + max(len(attr), 3)
        m = RE_CRATE_DENY_DIRECT.match(attr) or RE_CRATE_DENY_CFG_NOT_TEST.match(attr)
        if not m:
            continue
        for token in m.group(1).split(","):
            name = re.sub(r"\s+", "", token)
            if name:
                lints.add(name)
    return lints


def check_strict_lint_ratchet(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    slr = cfg.get("strict_lint_ratchet", {})
    required_lints: list[str] = slr.get("required_lints", [])
    crate_files: list[str] = slr.get("crates", [])
    findings: list[str] = []

    for rel in crate_files:
        p = repo_root / rel
        if not p.is_file():
            findings.append(f"configured strict_lint_ratchet crate missing: {rel}")
            continue
        enforced = _extract_crate_denied_lints(p.read_text(encoding="utf-8"))
        missing = [lint for lint in required_lints if lint not in enforced]
        if missing:
            findings.append(f"{rel}: missing strict ratchet lint(s): {', '.join(missing)}")

    return CheckResult(
        "strict-lint-ratchet",
        not findings,
        time.monotonic() - t0,
        f"verified {len(crate_files)} crate(s) enforce {len(required_lints)} strict lint(s)"
        if not findings
        else f"{len(findings)} strict-lint-ratchet violation(s)",
        findings,
    )


def _is_item_cfg_test(lines: list[str], lineno_1based: int) -> bool:
    """Return True if the item at `lineno_1based` is directly preceded by `#[cfg(test)]`."""
    idx = lineno_1based - 2
    while idx >= 0:
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith("//"):
            idx -= 1
            continue
        if stripped.startswith("#["):
            if RE_CFG_TEST.match(lines[idx]) and "not(test)" not in stripped:
                return True
            idx -= 1
            continue
        break
    return False


def _extract_allow_attr_at(lines: list[str], lineno_1based: int, fallback_code: str) -> str:
    """Return full balanced `#[allow(...)]` attribute at `lineno_1based` (supports multiline)."""
    idx = lineno_1based - 1
    if 0 <= idx < len(lines):
        m = RE_ALLOW_ATTR_START.search(lines[idx])
        if m:
            raw_window = [
                ln
                for ln in lines[idx : min(len(lines), idx + 25)]
                if not ln.lstrip().startswith("//")
            ]
            if raw_window:
                return _extract_balanced_bracket("\n".join(raw_window), m.start())
    return fallback_code


def scan_added_prod_lines(
    added: list[tuple[str, int, str]],
    cfg: dict[str, Any],
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    allowed_unsafe = set(cfg.get("unsafe_audit", {}).get("allowed_files", {}).keys())
    prefix_cache: dict[str, int] = {}
    lines_cache: dict[str, list[str]] = {}
    findings: list[str] = []

    for rel, lineno, content in added:
        if not rel.endswith(".rs") or not rel.startswith("crates/") or is_test_rs(rel):
            continue
        if rel not in prefix_cache:
            full = repo_root / rel
            if full.is_file():
                text = full.read_text(encoding="utf-8")
                prefix_cache[rel] = production_prefix_end_line(text)
                lines_cache[rel] = text.splitlines()
            else:
                prefix_cache[rel] = 10**9
                lines_cache[rel] = []
        if lineno >= prefix_cache[rel]:
            continue
        stripped = content.strip()
        if stripped.startswith("//"):
            continue
        code_only = content.split("//", 1)[0]
        code_no_str = RE_STR_LITERAL.sub('""', code_only)
        file_lines = lines_cache[rel]
        if rel not in allowed_unsafe and (
            RE_UNSAFE_USE.search(code_only) or RE_ALLOW_UNSAFE.search(code_only)
        ):
            findings.append(f"{rel}:{lineno} [unsafe] {stripped}")
        for label, rx, allow_tag in DIFF_FORBIDDEN:
            if rx.search(code_only) and not (allow_tag and allow_tag in content):
                findings.append(f"{rel}:{lineno} [{label}] {stripped}")

        if RE_ALLOW_ATTR_START.search(code_no_str) and not _is_item_cfg_test(file_lines, lineno):
            attr_text = _extract_allow_attr_at(file_lines, lineno, code_only)
            if not RE_ALLOW_REASON.search(attr_text):
                findings.append(
                    f"{rel}:{lineno} [bare_allow] {stripped} "
                    '(add `reason = "..."` to #[allow(...)])'
                )

    return findings


def check_diff_guard(
    cfg: dict[str, Any], repo_root: Path = REPO_ROOT, base_ref: str = "HEAD"
) -> CheckResult:
    t0 = time.monotonic()
    res = run_cmd(["git", "diff", "-U0", "--no-color", base_ref], cwd=repo_root)
    if res.returncode != 0:
        return CheckResult(
            "diff-guard", True, time.monotonic() - t0, "skipped (git diff unavailable)"
        )

    added: list[tuple[str, int, str]] = []
    cur_file: str | None = None
    cur_line = 0
    for line in res.stdout.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:].strip()
        elif line.startswith("@@ "):
            m = re.search(r"\+(\d+)", line)
            cur_line = int(m.group(1)) if m else 0
        elif line.startswith("+") and not line.startswith("+++") and cur_file:
            added.append((cur_file, cur_line, line[1:]))
            cur_line += 1

    findings = scan_added_prod_lines(added, cfg, repo_root)
    return CheckResult(
        "diff-guard",
        not findings,
        time.monotonic() - t0,
        f"scanned {len(added)} added diff line(s); "
        "zero new panic/unwrap/unsafe/bare-allow regressions"
        if not findings
        else f"{len(findings)} diff-guard regression(s)",
        findings,
    )


def _cargo_to_pep440(version: str) -> str:
    """Normalize Cargo SemVer pre-release tags to PEP 440 (e.g. 0.3.0-alpha.1 -> 0.3.0a1)."""
    m = re.fullmatch(r"(\d+\.\d+\.\d+)-(alpha|beta|rc)\.(\d+)", version)
    if not m:
        return version
    tag = {"alpha": "a", "beta": "b", "rc": "rc"}[m.group(2)]
    return f"{m.group(1)}{tag}{m.group(3)}"


def _strip_markdown_code(text: str) -> str:
    """Blank out fenced and inline code while preserving newline offsets for line numbers."""

    def _keep_newlines(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    no_fences = RE_FENCED_CODE.sub(_keep_newlines, text)
    return RE_INLINE_CODE.sub("", no_fences)


def check_hygiene(repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    findings: list[str] = []

    # 1. Cargo.toml (SemVer) <-> py-statoxide/pyproject.toml (PEP 440) version parity
    cargo_toml = repo_root / "Cargo.toml"
    py_toml = repo_root / "py-statoxide" / "pyproject.toml"
    if cargo_toml.is_file() and py_toml.is_file():
        c_ver = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))["workspace"]["package"][
            "version"
        ]
        p_ver = tomllib.loads(py_toml.read_text(encoding="utf-8"))["project"]["version"]
        if _cargo_to_pep440(c_ver) != p_ver:
            findings.append(
                f"version drift: Cargo.toml={c_ver} (PEP 440={_cargo_to_pep440(c_ver)}) "
                f"!= py-statoxide/pyproject.toml={p_ver}"
            )

    # 2. Whole-repo hygiene & secret scan across tracked and non-ignored untracked text files
    binary_exts = {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".parquet",
        ".so",
        ".dylib",
        ".dll",
        ".pyd",
        ".gz",
        ".zip",
        ".whl",
        ".bin",
    }
    files_to_scan: list[Path] = []
    if (repo_root / ".git").exists():
        tracked = run_cmd(["git", "ls-files"], cwd=repo_root)
        if tracked.returncode == 0:
            for line in tracked.stdout.splitlines():
                rel = line.strip()
                if not rel:
                    continue
                for label, rx in FORBIDDEN_TRACKED_PATH_PATTERNS:
                    if rx.search(rel) and not rel.endswith(".env.example"):
                        findings.append(f"{rel}: forbidden {label}")

        ls = run_cmd(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=repo_root,
        )
        if ls.returncode == 0:
            seen: set[str] = set()
            for line in ls.stdout.splitlines():
                rel = line.strip()
                if not rel or rel in seen or rel == "tools/check_policy.py":
                    continue
                seen.add(rel)
                p = repo_root / rel
                if p.is_file() and p.suffix.lower() not in binary_exts:
                    files_to_scan.append(p)
    if not files_to_scan:
        for p in sorted(repo_root.rglob("*")):
            if not p.is_file() or p.suffix.lower() in binary_exts:
                continue
            rel = p.relative_to(repo_root).as_posix()
            if (
                rel.startswith((".git/", "target/", "py-statoxide/.venv/", "benches/.venv/"))
                or rel == "tools/check_policy.py"
            ):
                continue
            files_to_scan.append(p)

    all_patterns = [*HYGIENE_FORBIDDEN, *SECRET_PATTERNS]
    for p in files_to_scan:
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = p.relative_to(repo_root).as_posix()
        for label, rx in all_patterns:
            m = rx.search(text)
            if m:
                lineno = text.count("\n", 0, m.start()) + 1
                findings.append(f"{rel}:{lineno}: forbidden {label} ({m.group(0)[:60]})")

        # 3. Verify relative markdown links resolve to real files in README.md and docs/
        if p.suffix == ".md" and (
            rel in {"README.md", "py-statoxide/README.md"} or rel.startswith("docs/")
        ):
            clean_md = _strip_markdown_code(text)
            for m in RE_MD_LINK.finditer(clean_md):
                raw_href = m.group(1).strip()
                if not raw_href:
                    continue
                href = raw_href.split()[0].strip("<>")
                if not href or href.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                if not (p.parent / href).resolve().exists():
                    lineno = clean_md.count("\n", 0, m.start()) + 1
                    findings.append(f"{rel}:{lineno}: broken relative link ({href})")

    return CheckResult(
        "hygiene",
        not findings,
        time.monotonic() - t0,
        f"scanned {len(files_to_scan)} file(s): clean"
        if not findings
        else f"{len(findings)} hygiene/secret violation(s)",
        findings,
    )


def _scan_disallowed_math_macros(spans: list[str], rel: str, lineno: int) -> list[str]:
    """Flag GitHub MathJax-disallowed LaTeX macros inside extracted math spans."""
    findings: list[str] = []
    for span in spans:
        for m_macro in RE_MD_DISALLOWED_MACRO.finditer(span):
            macro = m_macro.group(1)
            hint = (
                r"(use `\mathrm{...}` instead of `\operatorname{...}`)"
                if macro == r"\operatorname"
                else "(GitHub MathJax disallows this macro)"
            )
            findings.append(
                f"{rel}:{lineno}: GFM math hazard [disallowed-macro] `{macro}` inside math span "
                f"{hint}"
            )
    return findings


def _is_currency_dollar(line: str, idx: int) -> bool:
    """Return True if `$` at `idx` starts a standalone currency literal rather than math."""
    m = RE_MD_CURRENCY.match(line, idx)
    if not m:
        return False
    next_dollar = line.find("$", idx + 1)
    if next_dollar == -1:
        return True
    inner = line[idx + 1 : next_dollar]
    return not inner or inner[0].isspace() or inner[-1].isspace()


def scan_markdown_math(text: str, rel: str) -> list[str]:
    """Scan one Markdown file for GFM math rendering hazards."""
    findings: list[str] = []
    fence: tuple[str, int] | None = None
    in_display_math = False

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        m_fence = RE_MD_FENCE.match(raw_line)
        if m_fence:
            marker, rest = m_fence.group(1), m_fence.group(2)
            if fence is None:
                fence = (marker[0], len(marker))
                continue
            if marker[0] == fence[0] and len(marker) >= fence[1] and not rest.strip():
                fence = None
                continue
        if fence is not None:
            continue

        line = RE_MD_INLINE_CODE.sub(lambda m: "`" * len(m.group(0)), raw_line)
        line = RE_MD_ESCAPED_DOLLAR.sub(r"\1", line)

        is_table_row = raw_line.lstrip().startswith("|")
        math_spans: list[str] = []

        if in_display_math:
            if "$$" in line:
                before_close, line = line.split("$$", 1)
                math_spans.append(before_close)
                in_display_math = False
            else:
                findings.extend(_scan_disallowed_math_macros([line], rel, lineno))
                continue

        for m_dd in RE_MD_DISPLAY_MATH.finditer(line):
            math_spans.append(m_dd.group(0))
            if is_table_row and RE_MD_UNESCAPED_PIPE.search(m_dd.group(0)):
                findings.append(
                    f"{rel}:{lineno}: GFM math hazard [table-pipe] unescaped `|` inside "
                    f"display math `{m_dd.group(0)}` on table row "
                    r"(use `\mid`, `\|`, or `\lvert`/`\rvert`)"
                )

        no_dd = RE_MD_DISPLAY_MATH.sub("\x00", line)
        if "$$" in no_dd:
            before_open, after_open = no_dd.split("$$", 1)
            in_display_math = True
            math_spans.append(after_open)
            no_dd = before_open

        if RE_MD_LEADING_SUBSCRIPT.search(no_dd):
            findings.append(
                f"{rel}:{lineno}: GFM math hazard [leading-subscript] `$_` breaks underscore "
                r"emphasis (use `${}_...$` or Unicode subscript)"
            )

        if RE_MD_SLASH_DOLLAR.search(no_dd):
            findings.append(
                f"{rel}:{lineno}: GFM math hazard [slash-dollar] `$/$` breaks inline math "
                "boundaries (use `$a, b$` or `$a$ / $b$`)"
            )

        open_idx: int | None = None
        for idx, ch in enumerate(no_dd):
            if ch != "$":
                continue
            if open_idx is None:
                if _is_currency_dollar(no_dd, idx):
                    continue
                open_idx = idx
                continue

            span = no_dd[open_idx : idx + 1]
            inner = no_dd[open_idx + 1 : idx]
            math_spans.append(inner)

            if not inner or inner[0].isspace() or inner[-1].isspace():
                findings.append(
                    f"{rel}:{lineno}: GFM math hazard [inner-space-dollar] whitespace inside "
                    f"inline math `{span}` (remove spaces immediately inside `$...$`)"
                )
            if open_idx > 0 and no_dd[open_idx - 1] not in OPENING_DOLLAR_ALLOWED_PREV:
                prev_ch = no_dd[open_idx - 1]
                findings.append(
                    f"{rel}:{lineno}: GFM math hazard [opening-dollar-boundary] `{prev_ch}` "
                    f"immediately precedes opening `$` in `{span}` "
                    "(use a space or prose italics instead of gluing `$` after punctuation/letters)"
                )
            if idx + 1 < len(no_dd) and no_dd[idx + 1].isascii() and no_dd[idx + 1].isalnum():
                next_ch = no_dd[idx + 1]
                findings.append(
                    f"{rel}:{lineno}: GFM math hazard [closing-dollar-boundary] `{next_ch}` "
                    f"immediately follows closing `$` in `{span}` "
                    "(separate closing `$` from alphanumeric text with `-`, space, or italics)"
                )
            if is_table_row and RE_MD_UNESCAPED_PIPE.search(inner):
                findings.append(
                    f"{rel}:{lineno}: GFM math hazard [table-pipe] unescaped `|` inside "
                    f"inline math `{span}` on table row "
                    r"(use `\mid`, `\|`, or `\lvert`/`\rvert`)"
                )
            open_idx = None

        findings.extend(_scan_disallowed_math_macros(math_spans, rel, lineno))

        if open_idx is not None:
            findings.append(
                f"{rel}:{lineno}: GFM math hazard [unbalanced-dollar] odd number of "
                "unescaped `$` delimiters on line"
            )

    return findings


def check_markdown_math(repo_root: Path = REPO_ROOT) -> CheckResult:
    """Enforce GFM-safe Markdown inline-math syntax across all tracked `.md` files."""
    t0 = time.monotonic()
    findings: list[str] = []
    md_files: list[Path] = []

    if (repo_root / ".git").exists():
        tracked = run_cmd(["git", "ls-files", "*.md"], cwd=repo_root)
        if tracked.returncode == 0:
            for line in tracked.stdout.splitlines():
                rel = line.strip()
                if not rel:
                    continue
                p = repo_root / rel
                if p.is_file():
                    md_files.append(p)
    if not md_files:
        for p in sorted(repo_root.rglob("*.md")):
            if not p.is_file():
                continue
            rel = p.relative_to(repo_root).as_posix()
            if rel.startswith((".git/", "target/", "py-statoxide/.venv/", "benches/.venv/")):
                continue
            md_files.append(p)

    for p in md_files:
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = p.relative_to(repo_root).as_posix()
        findings.extend(scan_markdown_math(text, rel))

    return CheckResult(
        "markdown-math",
        not findings,
        time.monotonic() - t0,
        f"scanned {len(md_files)} markdown file(s): 0 GFM math hazards"
        if not findings
        else f"{len(findings)} GFM markdown math violation(s)",
        findings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Workspace policy guard for StatOxide.")
    parser.add_argument("--diff", action="store_true", help="Run only git diff-guard")
    parser.add_argument("--base", default="HEAD", help="Git base ref for --diff (default: HEAD)")
    args = parser.parse_args(argv)

    cfg = load_config(CONFIG_PATH)
    results = (
        [check_diff_guard(cfg, REPO_ROOT, args.base)]
        if args.diff
        else [
            check_arch(cfg, REPO_ROOT),
            check_unsafe_audit(cfg, REPO_ROOT),
            check_strict_lint_ratchet(cfg, REPO_ROOT),
            check_diff_guard(cfg, REPO_ROOT, args.base),
            check_hygiene(REPO_ROOT),
            check_markdown_math(REPO_ROOT),
        ]
    )

    print("\n=== StatOxide Policy Check ===")
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"  [{tag}] {r.name:<20s} ({r.duration_s:4.2f}s)  {r.summary}")
        for f in r.findings[:20]:
            print(f"         - {f}")
    ok = all(r.passed for r in results)
    print(f"Overall: {'PASS' if ok else 'FAIL'} ({sum(r.passed for r in results)}/{len(results)})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
