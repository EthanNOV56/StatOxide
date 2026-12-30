"""Unit and end-to-end tests for `tools/check_policy.py` workspace policy guards."""

from __future__ import annotations

import importlib.util
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "tools" / "check_policy.py"


def _load_policy():
    spec = importlib.util.spec_from_file_location("check_policy", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cp = _load_policy()


def test_workspace_policy_passes_cleanly() -> None:
    cfg = cp.load_config(REPO_ROOT / "tools" / "policy.toml")
    checks = [
        cp.check_arch(cfg, REPO_ROOT),
        cp.check_unsafe_audit(cfg, REPO_ROOT),
        cp.check_strict_lint_ratchet(cfg, REPO_ROOT),
        cp.check_diff_guard(cfg, REPO_ROOT),
        cp.check_hygiene(REPO_ROOT),
        cp.check_markdown_math(REPO_ROOT),
    ]
    for res in checks:
        assert res.passed, f"{res.name} failed: {res.findings}"


def test_repo_policy_config_uses_three_tier_architecture() -> None:
    cfg = cp.load_config(REPO_ROOT / "tools" / "policy.toml")
    arch = cfg["architecture"]
    tiers: dict[str, str] = arch["tiers"]

    workspace_cargo = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    workspace_crates = {
        Path(member).name
        for member in workspace_cargo["workspace"]["members"]
        if member.startswith("crates/")
    }

    # Every workspace crate is assigned to one of the three architectural tiers.
    assert set(tiers.keys()) == workspace_crates
    assert set(tiers.values()) <= {"kernel", "domain", "surface"}

    # Wave 1 kernel foundation and independent surface invariants hold across all waves.
    required_kernel = {
        "so-core",
        "so-special",
        "so-linalg",
        "so-autodiff",
        "so-optim",
        "so-dist",
        "so-formula",
    }
    kernel_crates = {name for name, tier in tiers.items() if tier == "kernel"}
    surface_crates = {name for name, tier in tiers.items() if tier == "surface"}
    assert required_kernel <= kernel_crates
    assert surface_crates == {"statoxide", "so-py", "so-r2", "so-wasm", "so-bench"}

    # Root zero-dependency kernels and build-script prohibition on kernel crates, `so-r2`, `so-wasm`, and `so-bench`.
    assert {"so-core", "so-special"} <= set(arch["zero_workspace_deps"])
    assert (kernel_crates | {"so-r2", "so-wasm", "so-bench"}) <= set(arch["no_build_rs"])

    # Sibling surfaces must never depend on each other in either direction.
    assert ["statoxide", "so-py", "so-r2", "so-wasm", "so-bench"] in arch["independent_siblings"]

    # Heavy dependencies remain strictly isolated to their designated owner crates.
    required_heavy_deps = {
        "libm": ["so-special"],
        "linearspan": ["so-linalg"],
        "pyo3": ["so-py"],
        "numpy": ["so-py"],
        "wasm-bindgen": ["so-wasm"],
    }
    for dep, expected_owners in required_heavy_deps.items():
        assert arch["heavy_deps"][dep] == expected_owners

    # Every pure-Rust crate (all non-FFI crates) forbids unsafe code; the sole audited
    # unsafe allowlist entry is the Arrow C Data/Stream PyCapsule bridge in `so-py`.
    def _crate_root_file(crate: str) -> str:
        main_rs = REPO_ROOT / "crates" / crate / "src" / "main.rs"
        lib_rs = REPO_ROOT / "crates" / crate / "src" / "lib.rs"
        if not lib_rs.is_file() and main_rs.is_file():
            return f"crates/{crate}/src/main.rs"
        return f"crates/{crate}/src/lib.rs"

    pure_rust_roots = {_crate_root_file(crate) for crate in workspace_crates if crate != "so-py"}
    assert pure_rust_roots <= set(cfg["unsafe_audit"]["forbid_crates"])
    allowed_files: dict[str, str] = cfg["unsafe_audit"]["allowed_files"]
    assert set(allowed_files.keys()) == {"crates/so-py/src/arrow_bridge.rs"}
    assert all(reason.strip() for reason in allowed_files.values())

    # Strict lint ratchet covers every workspace crate and never drops baseline lints.
    all_crate_roots = {_crate_root_file(crate) for crate in workspace_crates}
    assert all_crate_roots <= set(cfg["strict_lint_ratchet"]["crates"])
    assert {
        "unreachable_pub",
        "unused_crate_dependencies",
        "clippy::expect_used",
        "clippy::unwrap_used",
        "clippy::print_stdout",
        "clippy::print_stderr",
        "clippy::unused_self",
        "clippy::allow_attributes_without_reason",
    } <= set(cfg["strict_lint_ratchet"]["required_lints"])


def test_linear_algebra_backend_is_isolated() -> None:
    cfg = cp.load_config(REPO_ROOT / "tools" / "policy.toml")
    deps = ["linearspan", "linearspan-core", "linearspan-blas", "linearspan-dense", "linearspan-sparse"]
    assert cp.validate_arch_graph({"so-linalg": deps}, cfg) == []
    for dep in deps:
        findings = cp.validate_arch_graph({"so-reg": [dep]}, cfg)
        assert any(f"heavy dependency `{dep}` leaked into `so-reg`" in f for f in findings)
    findings = cp.validate_arch_graph({"so-linalg": ["faer"]}, cfg)
    assert any("heavy dependency `faer` leaked into `so-linalg`" in f for f in findings)


def test_arch_detects_same_tier_cycles_upward_edges_and_heavy_dep_leaks() -> None:
    cfg = {
        "architecture": {
            "tiers": {
                "so-core": "kernel",
                "so-alpha": "domain",
                "so-beta": "domain",
                "statoxide": "surface",
                "so-py": "surface",
            },
            "zero_workspace_deps": ["so-core"],
            "no_build_rs": ["so-core"],
            "heavy_deps": {
                "linearspan": ["so-linalg"],
                "pyo3": ["so-py"],
            },
            "independent_siblings": [["statoxide", "so-py"]],
        }
    }

    clean_deps = {
        "so-core": ["thiserror"],
        "so-alpha": ["so-core"],
        "so-beta": ["so-core", "so-alpha"],
        "statoxide": ["so-core", "so-beta"],
        "so-py": ["so-core", "so-beta", "pyo3"],
    }
    assert cp.validate_arch_graph(clean_deps, cfg) == []

    bad_deps = {
        "so-core": ["so-alpha"],
        "so-alpha": ["so-beta", "linearspan"],
        "so-beta": ["so-alpha"],
        "statoxide": ["so-py"],
        "so-py": ["so-core"],
    }
    findings = cp.validate_arch_graph(bad_deps, cfg, build_rs_crates={"so-core"})
    joined = "\n".join(findings)
    assert "zero-workspace-deps violation" in joined
    assert "upward tier edge: `so-core` (kernel) -> `so-alpha` (domain)" in joined
    assert "must not have a build.rs" in joined
    assert "heavy dependency `linearspan` leaked into `so-alpha`" in joined
    assert "dependency cycle detected: so-alpha -> so-beta -> so-alpha" in joined
    assert "independent sibling edge: `statoxide` -> `so-py`" in joined


def test_independent_siblings_blocks_both_directions() -> None:
    siblings = [["statoxide", "so-py"]]
    assert cp.check_independent_siblings({"statoxide": {"so-core"}}, siblings) == []
    fwd = cp.check_independent_siblings({"statoxide": {"so-py"}}, siblings)
    rev = cp.check_independent_siblings({"so-py": {"statoxide"}}, siblings)
    assert len(fwd) == 1 and "`statoxide` -> `so-py`" in fwd[0]
    assert len(rev) == 1 and "`so-py` -> `statoxide`" in rev[0]


def test_unsafe_audit_enforces_forbid_and_allowlist(tmp_path: Path) -> None:
    good = tmp_path / "crates" / "so-core" / "src" / "lib.rs"
    good.parent.mkdir(parents=True)
    good.write_text("#![forbid(unsafe_code)]\npub fn ok() -> i32 { 1 }\n", encoding="utf-8")

    bad = tmp_path / "crates" / "so-bad" / "src" / "lib.rs"
    bad.parent.mkdir(parents=True)
    bad.write_text(
        "pub fn nope() -> i32 { unsafe { 1 } }\n#[cfg(test)]\nmod tests { fn t() {} }\n",
        encoding="utf-8",
    )

    allowed_ffi = tmp_path / "crates" / "so-py" / "src" / "arrow_bridge.rs"
    allowed_ffi.parent.mkdir(parents=True)
    allowed_ffi.write_text("pub fn bridge() { unsafe {} }\n", encoding="utf-8")

    cfg = {
        "unsafe_audit": {
            "forbid_crates": ["crates/so-core/src/lib.rs", "crates/so-bad/src/lib.rs"],
            "allowed_files": {"crates/so-py/src/arrow_bridge.rs": "FFI: Arrow PyCapsule"},
        }
    }
    res = cp.check_unsafe_audit(cfg, tmp_path)
    assert not res.passed
    joined = "\n".join(res.findings)
    assert "crates/so-bad/src/lib.rs: missing `#![forbid(unsafe_code)]`" in joined
    assert "crates/so-bad/src/lib.rs: unauthorized unsafe code" in joined
    assert "arrow_bridge.rs" not in joined


def test_strict_lint_ratchet_passes_and_rejects_missing_lint(tmp_path: Path) -> None:
    required = [
        "unreachable_pub",
        "unused_crate_dependencies",
        "clippy::expect_used",
        "clippy::unwrap_used",
        "clippy::print_stdout",
        "clippy::print_stderr",
        "clippy::unused_self",
        "clippy::allow_attributes_without_reason",
    ]
    good = tmp_path / "crates" / "so-good" / "src" / "lib.rs"
    good.parent.mkdir(parents=True)
    good.write_text(
        """\
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]
""",
        encoding="utf-8",
    )

    bad = tmp_path / "crates" / "so-bad" / "src" / "lib.rs"
    bad.parent.mkdir(parents=True)
    bad.write_text(
        """\
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        // clippy::unwrap_used (commented out must not satisfy ratchet)
        clippy::print_stdout,
    )
)]
""",
        encoding="utf-8",
    )

    cfg_ok = {
        "strict_lint_ratchet": {
            "required_lints": required,
            "crates": ["crates/so-good/src/lib.rs"],
        }
    }
    assert cp.check_strict_lint_ratchet(cfg_ok, tmp_path).passed

    cfg_bad = {
        "strict_lint_ratchet": {
            "required_lints": required,
            "crates": ["crates/so-good/src/lib.rs", "crates/so-bad/src/lib.rs"],
        }
    }
    res_bad = cp.check_strict_lint_ratchet(cfg_bad, tmp_path)
    assert not res_bad.passed
    joined = "\n".join(res_bad.findings)
    assert "so-bad/src/lib.rs" in joined
    assert "clippy::unwrap_used" in joined
    assert "clippy::expect_used" in joined
    assert "so-good/src/lib.rs" not in joined


def test_diff_guard_catches_panics_unwraps_unsafe_and_bare_allow(tmp_path: Path) -> None:
    prod_file = tmp_path / "crates" / "so-core" / "src" / "demo.rs"
    prod_file.parent.mkdir(parents=True)
    prod_file.write_text(
        """\
pub fn bad(x: Option<i32>) -> i32 {
    let a = x.unwrap();
    let b = x.expect("boom");
    let c = x.expect("ok"); // policy: allow-expect
    unsafe { std::hint::unreachable_unchecked() }
    panic!("no");
    #[allow(dead_code)]
    let d = a + b + c;
    #[allow(dead_code, reason = "documented")]
    let e = d;
    todo!("later");
    e
}
#[cfg(test)]
mod tests {
    fn helper() { Some(1).unwrap(); }
}
""",
        encoding="utf-8",
    )

    cfg = {"unsafe_audit": {"allowed_files": {}}}
    added = [
        ("crates/so-core/src/demo.rs", 2, "    let a = x.unwrap();"),
        ("crates/so-core/src/demo.rs", 3, '    let b = x.expect("boom");'),
        ("crates/so-core/src/demo.rs", 4, '    let c = x.expect("ok"); // policy: allow-expect'),
        ("crates/so-core/src/demo.rs", 5, "    unsafe { std::hint::unreachable_unchecked() }"),
        ("crates/so-core/src/demo.rs", 6, '    panic!("no");'),
        ("crates/so-core/src/demo.rs", 7, "    #[allow(dead_code)]"),
        ("crates/so-core/src/demo.rs", 9, '    #[allow(dead_code, reason = "documented")]'),
        ("crates/so-core/src/demo.rs", 11, '    todo!("later");'),
        ("crates/so-core/src/demo.rs", 16, "    fn helper() { Some(1).unwrap(); }"),
    ]
    joined = "\n".join(cp.scan_added_prod_lines(added, cfg, tmp_path))
    assert "[unwrap]" in joined
    assert "[expect]" in joined
    assert ":4 " not in joined
    assert "[unsafe]" in joined
    assert "[panic]" in joined
    assert "[bare_allow]" in joined
    assert ":9 " not in joined
    assert "[todo]" in joined
    assert ":16 " not in joined


def test_hygiene_rejects_personal_paths_emails_secrets_and_broken_links(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "crates").mkdir()
    unix_sample = "/" + "home" + "/alice/work/repo"
    mac_sample = "/" + "Users" + "/alice/work/repo"
    win_sample = "C:\\" + "Users" + "\\bob\\secret"
    email_sample = "alice@" + "gmail.com"
    secret_sample = "AKIA" + "IOSFODNN7EXAMPLE"
    (tmp_path / "docs" / "leaked.md").write_text(
        f"see [missing](does_not_exist.md), {unix_sample}, {mac_sample}, {email_sample}\n",
        encoding="utf-8",
    )
    (tmp_path / "crates" / "win.rs").write_text(
        f'const P: &str = "{win_sample}";\nconst K: &str = "{secret_sample}";\n',
        encoding="utf-8",
    )
    res = cp.check_hygiene(tmp_path)
    assert not res.passed
    joined = "\n".join(res.findings)
    assert "unix-home-path" in joined
    assert "windows-user-path" in joined
    assert "personal-email" in joined
    assert "aws-key" in joined
    assert "broken relative link" in joined


def test_zero_legacy_rejects_legacy_modules_and_references(tmp_path: Path) -> None:
    def write(rel: str, body: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    # Clean non-legacy identifier and comments must pass.
    write(
        "crates/so-core/src/clean.rs",
        "// Historical note about ::legacy:: paths\npub const LEGACY_LABEL: &str = \"x\";\n",
    )
    assert cp.scan_zero_legacy(tmp_path, {"architecture": {}}) == []

    # Synthetic legacy file, directory, mod declaration, and path references must fail.
    write("crates/so-alpha/src/legacy.rs", "pub fn old() {}\n")
    write("crates/so-beta/src/legacy/compat.rs", "pub fn old() {}\n")
    write("crates/so-alpha/src/lib.rs", "pub mod legacy;\n")
    write("crates/so-gamma/src/bad.rs", "use crate::legacy::compat;\n")

    findings = cp.scan_zero_legacy(tmp_path, {"architecture": {}})
    joined = "\n".join(findings)
    assert "crates/so-alpha/src/legacy.rs: forbidden legacy module file" in joined
    assert "crates/so-beta/src/legacy: forbidden legacy module directory" in joined
    assert "crates/so-alpha/src/lib.rs:1: forbidden legacy reference `mod legacy`" in joined
    assert "crates/so-gamma/src/bad.rs:1: forbidden legacy reference `crate::legacy`" in joined


def test_cargo_to_pep440_prerelease_mapping() -> None:
    assert cp._cargo_to_pep440("0.3.0") == "0.3.0"
    assert cp._cargo_to_pep440("0.3.0-alpha.1") == "0.3.0a1"
    assert cp._cargo_to_pep440("0.3.0-beta.2") == "0.3.0b2"
    assert cp._cargo_to_pep440("1.0.0-rc.3") == "1.0.0rc3"


def test_markdown_math_catches_gfm_hazards_and_skips_code_and_currency(tmp_path: Path) -> None:
    good = tmp_path / "good.md"
    good.write_text(
        """\
# Clean GFM Math

- Hypergeometric ${}_1F_1, {}_2F_1$ and Unicode ₁F₁/₂F₁.
- Pairs $S_n, Q_n$ and $L_1$ / $L_2$ and $0.5 < z < 1$.
- Escaped dollar \\$50 and currency $100 per unit.

| Metric | Complexity |
| :--- | :--- |
| Graph | $O(\\lvert V \\rvert + \\lvert E \\rvert)$ and $P(y \\mid x)$ and $\\|\\beta\\|_2$ |

```python
# Code blocks are ignored: $_1F_1$/$_2F_1$ and | $O(|G|)$ | and $unbalanced
```

Inline code `$_1F_1$/$_2F_1$` and `$unbalanced` are ignored.

$$
x = |G| + 1
$$
""",
        encoding="utf-8",
    )
    assert cp.check_markdown_math(tmp_path).passed

    bad = tmp_path / "bad.md"
    bad.write_text(
        """\
- Leading subscript: $_1F_1$
- Slash dollar: $S_n$/$Q_n$
| Table pipe | $O(|G| + d^2)$ |
- Unbalanced: $x + y
""",
        encoding="utf-8",
    )
    res = cp.check_markdown_math(tmp_path)
    assert not res.passed
    joined = "\n".join(res.findings)
    assert "[leading-subscript]" in joined
    assert "[slash-dollar]" in joined
    assert "[table-pipe]" in joined
    assert "[unbalanced-dollar]" in joined
    assert "good.md" not in joined


def test_markdown_math_rejects_disallowed_macros_in_math_spans_only(tmp_path: Path) -> None:
    good = tmp_path / "good.md"
    good.write_text(
        """\
# Safe Math Macros

- Roman operator: $\\mathrm{diag}(x)$, $\\mathrm{Cov}(X, Y)$, $\\mathrm{Var}(X)$.
- Non-macro prose: \\operatorname{diag} and \\def x and \\href{a}{b} outside math.
- Longer macro names are not `\\def`: $\\define(x) + \\default(y)$ and $a \\\\operatorname$.
- Inline code `$\\operatorname{diag}(x)$` and `$\\newcommand{\\foo}{1}$` are ignored.

```latex
$\\operatorname{diag}(x)$
\\DeclareMathOperator{\\diag}{diag}
```

$$
\\mathrm{tr}(A) + \\mathrm{rank}(X)
$$
""",
        encoding="utf-8",
    )
    assert cp.check_markdown_math(tmp_path).passed

    bad = tmp_path / "bad.md"
    bad.write_text(
        """\
- Inline operatorname: $\\operatorname{diag}(x)$
- Single-line display: $$\\DeclareMathOperator{\\diag}{diag}$$
- Macro defs: $\\newcommand{\\foo}{x}$ and $\\renewcommand{\\bar}{y}$ and $\\def\\baz{z}$
- Unsafe HTML/CSS macros: $\\href{https://example.com}{x}$, $\\url{https://example.com}$, $\\style{color:red}{x}$, $\\class{cls}{x}$

$$
\\operatorname{Cov}(X, Y)
$$
""",
        encoding="utf-8",
    )
    res = cp.check_markdown_math(tmp_path)
    assert not res.passed
    joined = "\n".join(res.findings)
    assert "good.md" not in joined
    assert "[disallowed-macro] `\\operatorname`" in joined
    assert r"use `\mathrm{...}` instead of `\operatorname{...}`" in joined
    for macro in (
        "\\DeclareMathOperator",
        "\\newcommand",
        "\\renewcommand",
        "\\def",
        "\\href",
        "\\url",
        "\\style",
        "\\class",
    ):
        assert f"[disallowed-macro] `{macro}`" in joined
    # Both inline (line 1) and multi-line display (line 7) `\operatorname` occurrences are caught.
    assert "bad.md:1:" in joined
    assert "bad.md:7:" in joined


def test_markdown_math_enforces_cmark_gfm_boundaries_inner_space_and_extra_macros(
    tmp_path: Path,
) -> None:
    good = tmp_path / "good.md"
    good.write_text(
        """\
# Valid cmark-gfm Inline Math Boundaries

- Start of line:
$K$-sample test and $x$-axis.
- Allowed opening boundaries: ($x=1$), [$x$], {$x$}, "$x$", '$x$', **$O(n)$**, *$t$*.
- Allowed closing punctuation: $x$, $x$. $x$; $x$: $x$? $x$! $x$-test ($x$) [$x$] **$x$**.
- Fractions, matrix scales, and pairs: $1/N$, $0.7 I$, $0, 1$, $1, \\dots, n$.
- Standalone currency and mixed currency + math: between $100 and $200 per unit; costs $100 for $x$ units.

| Col | Math |
| :--- | :--- |
| Quoted | |$x$| |
""",
        encoding="utf-8",
    )
    assert cp.check_markdown_math(tmp_path).passed

    bad = tmp_path / "bad.md"
    bad.write_text(
        """\
- Hyphen before open: Skew-$t$ and adaptive-$\\rho$
- Slash before open: Yates/$G$-test
- Alphanumeric after close: Cholesky $d$D KDE
- Digit after close: $(x)$5
- Inner spaces: $ x$ and $y $ and $ z $ and ($ a$), ($b $)
- Extra disallowed macros: $\\htmlId{id}{x}$, $\\unicode{x2014}$, $\\require{ams}$
""",
        encoding="utf-8",
    )
    res = cp.check_markdown_math(tmp_path)
    assert not res.passed
    joined = "\n".join(res.findings)
    assert "good.md" not in joined
    assert "bad.md:1: GFM math hazard [opening-dollar-boundary] `-`" in joined
    assert "bad.md:2: GFM math hazard [opening-dollar-boundary] `/`" in joined
    assert "bad.md:3: GFM math hazard [closing-dollar-boundary] `D`" in joined
    assert "bad.md:4: GFM math hazard [closing-dollar-boundary] `5`" in joined
    assert "bad.md:5: GFM math hazard [inner-space-dollar]" in joined
    assert sum("bad.md:5: GFM math hazard [inner-space-dollar]" in f for f in res.findings) == 5
    for macro in ("\\htmlId", "\\unicode", "\\require"):
        assert f"[disallowed-macro] `{macro}`" in joined
