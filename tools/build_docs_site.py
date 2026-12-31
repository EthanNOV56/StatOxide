#!/usr/bin/env python3
"""Zero-Node pure-Python static documentation site builder for StatOxide.

Renders `README.md`, `CHANGELOG.md`, crate/Python READMEs, and `docs/**`
together with `assets/brand/*.svg` and `assets/bench/*.svg` into git-ignored
`target/docs-site/`,
producing responsive HTML with light/dark theme switching, instant client-side
JSON search, syntax-tinted code blocks, callout alerts, and an automated
`--verify` crawler asserting zero broken internal links/anchors/assets and
zero OSS hygiene leaks.

Usage:
    python3 tools/build_docs_site.py
    python3 tools/build_docs_site.py --verify
    python3 tools/build_docs_site.py --out target/docs-site --verify
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import json
import os
import posixpath
import re
import shutil
import sys
import time
import tomllib
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "target" / "docs-site"
GITHUB_BLOB_BASE = "https://github.com/EthanNOV56/StatOxide/blob/main"
SITE_URL = "https://statoxide.ethannov56.dev"

RE_EXISTING_ENTITY = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]+);")
RE_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
RE_FENCE_OPEN = re.compile(r"^\s*(```+|~~~+)\s*([^\s`~]*)\s*$")
RE_HR = re.compile(r"^\s*(?:---+|\*\*\*+|___+)\s*$")
RE_UL_ITEM = re.compile(r"^(\s*)[-*+]\s+(.*)$")
RE_OL_ITEM = re.compile(r"^(\s*)\d+\.\s+(.*)$")
RE_CALLOUT = re.compile(r"^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(.*)$", re.IGNORECASE)
RE_TABLE_SEP = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")
RE_HTML_TAG_STRIP = re.compile(r"<[^>]+>")
RE_HTML_ATTR_URL = re.compile(r"""\b(href|src|srcset)=(["'])([^"']+)\2""")
RE_INLINE_CODE = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1")
RE_DISPLAY_MATH = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
RE_INLINE_MATH = re.compile(r"(?<!\$)\$(?!\$|\s)([^$\n]+?)(?<!\s)\$(?!\$)")
RE_MD_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"([^\"]*)\")?\)")
RE_MD_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+\"([^\"]*)\")?\)")
RE_AUTOLINK = re.compile(r"<(https?://[^>\s]+)>")
RE_BOLD = re.compile(r"\*\*([^\n*](?:.*?[^\n*])?)\*\*")
RE_STRIKE = re.compile(r"~~([^\n~](?:.*?[^\n~])?)~~")
RE_ITALIC_STAR = re.compile(r"(?<!\*)\*([^\s*](?:[^*\n]*?[^\s*])?)\*(?!\*)")
RE_ITALIC_UNDER = re.compile(r"(?<![A-Za-z0-9_])_([^\s_](?:[^_\n]*?[^\s_])?)_(?![A-Za-z0-9_])")

KEYWORDS_BY_LANG: dict[str, set[str]] = {
    "rust": {
        "as",
        "async",
        "await",
        "break",
        "const",
        "continue",
        "crate",
        "else",
        "enum",
        "extern",
        "false",
        "fn",
        "for",
        "if",
        "impl",
        "in",
        "let",
        "loop",
        "match",
        "mod",
        "move",
        "mut",
        "pub",
        "ref",
        "return",
        "self",
        "Self",
        "static",
        "struct",
        "super",
        "trait",
        "true",
        "type",
        "unsafe",
        "use",
        "where",
        "while",
    },
    "python": {
        "and",
        "as",
        "assert",
        "async",
        "await",
        "break",
        "class",
        "continue",
        "def",
        "del",
        "elif",
        "else",
        "except",
        "False",
        "finally",
        "for",
        "from",
        "if",
        "import",
        "in",
        "is",
        "lambda",
        "None",
        "not",
        "or",
        "pass",
        "raise",
        "return",
        "True",
        "try",
        "while",
        "with",
        "yield",
    },
    "r": {
        "else",
        "FALSE",
        "for",
        "function",
        "if",
        "in",
        "Inf",
        "library",
        "NA",
        "NaN",
        "next",
        "NULL",
        "repeat",
        "return",
        "TRUE",
        "while",
    },
    "bash": {
        "cd",
        "do",
        "done",
        "echo",
        "elif",
        "else",
        "export",
        "fi",
        "for",
        "git",
        "if",
        "in",
        "just",
        "cargo",
        "pip",
        "python3",
        "then",
        "uv",
    },
}

RE_CODE_TOKEN = re.compile(
    r"""(?P<comment>//[^\n]*|#[^\n]*)"""
    r"""|(?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')"""
    r"""|(?P<number>\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:_[a-zA-Z0-9]+)?\b)"""
    r"""|(?P<ident>\b[A-Za-z_][A-Za-z0-9_]*\b)"""
)


@dataclasses.dataclass
class DocPage:
    src_rel: str
    out_rel: str
    title: str
    section: str
    nav_label: str
    is_home: bool = False
    is_playground: bool = False


@dataclasses.dataclass
class NavGroup:
    title: str
    items: list[tuple[str, str]]  # (label, out_rel)


def _oss_hygiene_rules() -> list[tuple[str, re.Pattern[str]]]:
    """Assemble OSS hygiene audit regexes without embedding literal leak paths."""
    u_home = "/" + "(?:" + "ho" + "me" + "|" + "Us" + "ers" + ")/"
    w_user = r"[A-Za-z]:[/\\]" + "Us" + "ers" + r"[/\\]"
    p_notes = "car" + "eer" + r"[/\\]" + "stat" + "oxide"
    p_out = "out" + "put" + r"[/\\]" + "so-" + "archi" + "tecture"
    m_carb = r"\b" + "carb" + "on-" + "high" + r"\b"
    m_neon = r"\b(?:" + "Gem" + r"ini\s+4\s+" + "Ne" + "on|" + "Ne" + r"on\s+X" + "High)\b"
    p_email = r"\b[A-Za-z0-9._%+-]+@(?:163|126|qq|gmail|outlook|hotmail|icloud)\.com\b"
    return [
        ("unix-home-path", re.compile(r"(?<![A-Za-z0-9_])" + u_home, re.IGNORECASE)),
        ("windows-user-path", re.compile(w_user, re.IGNORECASE)),
        ("local-mount-path", re.compile(r"/mnt/[A-Za-z0-9._-]+/")),
        ("private-study-notes", re.compile(p_notes, re.IGNORECASE)),
        ("internal-output-dir", re.compile(p_out, re.IGNORECASE)),
        ("internal-model-tag", re.compile(m_carb, re.IGNORECASE)),
        ("internal-model-tag", re.compile(m_neon, re.IGNORECASE)),
        ("personal-email", re.compile(p_email, re.IGNORECASE)),
        ("private-key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
        ("github-pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ]


def escape_preserving_entities(text: str) -> str:
    """Escape HTML special chars while keeping valid existing character entities intact."""
    tokens: list[str] = []

    def _stash(match: re.Match[str]) -> str:
        tokens.append(match.group(0))
        return f"\x00ENT{len(tokens) - 1}\x00"

    protected = RE_EXISTING_ENTITY.sub(_stash, text)
    escaped = html.escape(protected, quote=False)
    for idx, ent in enumerate(tokens):
        escaped = escaped.replace(f"\x00ENT{idx}\x00", ent)
    return escaped


def slugify_heading(raw_text: str, seen: dict[str, int]) -> str:
    """Generate GitHub-style deterministic heading slug with collision suffixes."""
    plain = RE_HTML_TAG_STRIP.sub("", raw_text)
    plain = plain.replace("`", "")
    plain = html.unescape(plain)
    plain = plain.strip().lower()
    out_chars: list[str] = []
    for ch in plain:
        if ch.isalnum() or ch in (" ", "-"):
            out_chars.append(ch)
        elif ch == "_":
            out_chars.append("_")
    slug = re.sub(r"\s+", "-", "".join(out_chars).strip())
    slug = re.sub(r"-{2,}", "-", slug) or "section"
    count = seen.get(slug, 0)
    seen[slug] = count + 1
    return slug if count == 0 else f"{slug}-{count}"


def extract_title(md_text: str, fallback: str) -> str:
    """Extract the first Markdown H1 or readable title from source markdown."""
    for line in md_text.splitlines():
        m = RE_HEADING.match(line.strip())
        if m and len(m.group(1)) == 1:
            raw = RE_HTML_TAG_STRIP.sub("", m.group(2)).replace("`", "").strip()
            if raw:
                return html.unescape(raw)
    return fallback


def collect_pages(repo_root: Path) -> list[DocPage]:
    """Build the canonical list of rendered documentation pages."""
    pages: list[DocPage] = [
        DocPage(
            src_rel="",
            out_rel="index.html",
            title="StatOxide — Statistical Computing in Pure Rust",
            section="Home",
            nav_label="Home",
            is_home=True,
        ),
        DocPage(
            src_rel="",
            out_rel="playground/index.html",
            title="Interactive WASM Playground",
            section="Playground",
            nav_label="WASM Playground",
            is_playground=True,
        ),
    ]

    fixed_sources: list[tuple[str, str, str, str]] = [
        ("README.md", "overview.html", "Overview", "Project Overview"),
        ("CHANGELOG.md", "changelog.html", "Project", "Changelog"),
        ("AGENTS.md", "agents.html", "Developer", "Engineering Guidelines"),
        ("crates/statoxide/README.md", "crates/statoxide/index.html", "Surfaces", "Rust: statoxide"),
        (
            "crates/so-autodiff/README.md",
            "crates/so-autodiff/index.html",
            "Kernel",
            "Standalone so-autodiff",
        ),
        ("crates/so-r2/README.md", "crates/so-r2/index.html", "Surfaces", "Compiler: so-r2"),
        ("py-statoxide/README.md", "py-statoxide/index.html", "Surfaces", "Python: statoxide"),
    ]
    for src_rel, out_rel, section, nav_label in fixed_sources:
        src_path = repo_root / src_rel
        if not src_path.is_file():
            continue
        title = extract_title(src_path.read_text(encoding="utf-8"), nav_label)
        if src_rel == "README.md":
            title = "StatOxide Overview & Quickstarts"
        pages.append(
            DocPage(
                src_rel=src_rel,
                out_rel=out_rel,
                title=title,
                section=section,
                nav_label=nav_label,
            )
        )

    docs_dir = repo_root / "docs"
    for md_path in sorted(docs_dir.rglob("*.md")):
        src_rel = md_path.relative_to(repo_root).as_posix()
        rel_in_docs = md_path.relative_to(docs_dir)
        if md_path.name == "README.md":
            out_rel = (
                "docs/index.html"
                if rel_in_docs == Path("README.md")
                else f"docs/{rel_in_docs.parent.as_posix()}/index.html"
            )
        else:
            out_rel = f"docs/{rel_in_docs.with_suffix('.html').as_posix()}"

        parts = rel_in_docs.parts
        if parts[0] == "verification":
            section = "Verification Corpus"
        elif parts[0] in ("BENCHMARKS.md", "benchmarks"):
            section = "Benchmarks"
        elif parts[0] == "user-guide":
            section = "User Guide"
        elif parts[0] == "developer":
            sub = parts[1] if len(parts) > 1 else ""
            section_map = {
                "architecture": "Architecture",
                "decisions": "Decisions (ADRs)",
                "roadmap": "Roadmap & Benchmarks",
                "specifications": "Specifications",
                "algorithms": "Algorithm Notes",
            }
            section = section_map.get(sub, "Developer")
        else:
            section = "Documentation"

        fallback = md_path.stem.replace("-", " ").title()
        title = extract_title(md_path.read_text(encoding="utf-8"), fallback)
        nav_label = title
        if len(nav_label) > 42:
            nav_label = nav_label[:39].rstrip() + "..."
        pages.append(
            DocPage(
                src_rel=src_rel,
                out_rel=out_rel,
                title=title,
                section=section,
                nav_label=nav_label,
            )
        )
    return pages


def build_nav_groups(pages: list[DocPage]) -> list[NavGroup]:
    """Create the curated left-sidebar navigation tree."""
    by_out = {p.out_rel: p for p in pages}

    def _pick(entries: list[tuple[str, str]]) -> list[tuple[str, str]]:
        return [(lbl, out) for lbl, out in entries if out in by_out]

    groups: list[NavGroup] = [
        NavGroup(
            "Start Here",
            _pick(
                [
                    ("Home", "index.html"),
                    ("WASM Playground", "playground/index.html"),
                    ("Overview & Quickstarts", "overview.html"),
                    ("Benchmarks (v0.8.0)", "docs/BENCHMARKS.html"),
                    ("User Guide", "docs/user-guide/index.html"),
                    (
                        "Contributing (R & Rust)",
                        "docs/user-guide/contributing-for-r-statisticians.html",
                    ),
                    ("Documentation Hub", "docs/index.html"),
                    ("Changelog", "changelog.html"),
                ]
            ),
        ),
        NavGroup(
            "Verification Corpus (V1–V18)",
            _pick(
                [
                    ("Corpus Index", "docs/verification/index.html"),
                    ("Cross-Ecosystem Parity", "docs/verification/cross-ecosystem-parity.html"),
                    (
                        "Composable Inference & Resampling",
                        "docs/verification/composable-inference-and-resampling.html",
                    ),
                    (
                        "Adversarial Boundaries (V1–V18)",
                        "docs/verification/adversarial-numerical-boundaries.html",
                    ),
                    ("Reproducibility & Benchmarks", "docs/verification/reproducibility-manifest.html"),
                ]
            ),
        ),
        NavGroup(
            "Surfaces & Standalone Crates",
            _pick(
                [
                    ("Standalone so-autodiff", "crates/so-autodiff/index.html"),
                    ("Rust: statoxide Umbrella", "crates/statoxide/index.html"),
                    ("Python: statoxide (PyPI)", "py-statoxide/index.html"),
                    ("Compiler: so-r2", "crates/so-r2/index.html"),
                    ("Browser: so-wasm Playground", "playground/index.html"),
                ]
            ),
        ),
        NavGroup(
            "Architecture & ADRs",
            _pick(
                [
                    ("Developer Hub", "docs/developer/index.html"),
                    ("Architecture Overview", "docs/developer/architecture/overview.html"),
                    (
                        "Verification & Oracles",
                        "docs/developer/architecture/verification-and-oracles.html",
                    ),
                    ("ADR Index", "docs/developer/decisions/index.html"),
                    (
                        "ADR-001: Workspace",
                        "docs/developer/decisions/ADR-001-first-principles-statistical-workspace.html",
                    ),
                    (
                        "ADR-002: R & so-r2",
                        "docs/developer/decisions/ADR-002-r-surface-and-so-r2-compiler.html",
                    ),
                    (
                        "ADR-003: so-infer",
                        "docs/developer/decisions/ADR-003-composable-inference.html",
                    ),
                    (
                        "ADR-004: LinearSpan",
                        "docs/developer/decisions/ADR-004-linearspan.html",
                    ),
                    (
                        "ADR-005: Weights & Missing",
                        "docs/developer/decisions/ADR-005-typed-weights-and-missing-policy.html",
                    ),
                    (
                        "ADR-006: Post-Estimation",
                        "docs/developer/decisions/ADR-006-post-estimation-and-model-tables.html",
                    ),
                    (
                        "ADR-007: fixest HDFE GLM",
                        "docs/developer/decisions/ADR-007-fixest-hdfe-glm-and-multi-estimation.html",
                    ),
                    (
                        "ADR-008: Bayes Leap",
                        "docs/developer/decisions/ADR-008-bayes-fisher-walnuts-sparse-laplace.html",
                    ),
                    ("Engineering Guidelines", "agents.html"),
                ]
            ),
        ),
        NavGroup(
            "Roadmap & Benchmarks",
            _pick(
                [
                    ("v0.8.0 Benchmark Report", "docs/BENCHMARKS.html"),
                    ("v0.8.0 Windows 3-Surface Archive", "docs/benchmarks/v0.8.0-windows-x86_64.html"),
                    ("Master Roadmap (v0.8–v1.0+)", "docs/developer/roadmap/index.html"),
                    ("Coverage & Gap Matrix", "docs/developer/roadmap/coverage-matrix.html"),
                    ("4-Layer Benchmark Spec", "docs/developer/roadmap/benchmarks.html"),
                ]
            ),
        ),
    ]

    spec_items: list[tuple[str, str]] = []
    if "docs/developer/specifications/index.html" in by_out:
        spec_items.append(("Specifications Index", "docs/developer/specifications/index.html"))
    for p in pages:
        if (
            p.out_rel.startswith("docs/developer/specifications/")
            and p.out_rel != "docs/developer/specifications/index.html"
        ):
            stem = Path(p.src_rel).stem
            spec_items.append((stem, p.out_rel))
    if spec_items:
        groups.append(NavGroup("Crate Specifications", spec_items))

    algo_items: list[tuple[str, str]] = []
    if "docs/developer/algorithms/index.html" in by_out:
        algo_items.append(("Algorithms Index", "docs/developer/algorithms/index.html"))
    for p in pages:
        if (
            p.out_rel.startswith("docs/developer/algorithms/")
            and p.out_rel != "docs/developer/algorithms/index.html"
        ):
            stem = Path(p.src_rel).stem.replace("-", " ").title()
            algo_items.append((stem, p.out_rel))
    if algo_items:
        groups.append(NavGroup("Algorithm Design Notes", algo_items))

    return groups


def rel_url(from_out_rel: str, to_out_rel: str) -> str:
    """Compute a clean POSIX relative URL between two files under the site root."""
    from_dir = posixpath.dirname(from_out_rel) or "."
    return posixpath.relpath(to_out_rel, from_dir)


def resolve_link(
    href: str,
    *,
    src_rel: str,
    out_rel: str,
    src_to_out: dict[str, str],
    repo_root: Path,
    brand_files: set[str],
) -> str:
    """Rewrite Markdown relative links to site HTML routes, brand assets, or GitHub blobs."""
    stripped = href.strip()
    if not stripped or stripped.startswith(("#", "http://", "https://", "mailto:", "data:")):
        return stripped

    path_part, sep, frag = stripped.partition("#")
    decoded_path = unquote(path_part)
    src_dir = posixpath.dirname(src_rel)
    joined = posixpath.normpath(posixpath.join(src_dir, decoded_path)) if src_dir else posixpath.normpath(decoded_path)
    joined = joined.removeprefix("./")

    # 1. Rendered Markdown page inside the docs site
    if joined in src_to_out:
        target = rel_url(out_rel, src_to_out[joined])
        return f"{target}#{frag}" if sep and frag else target

    # Directory link resolving to README.md (e.g., `docs/verification/` -> `docs/verification/README.md`)
    readme_candidate = posixpath.join(joined, "README.md")
    if readme_candidate in src_to_out:
        target = rel_url(out_rel, src_to_out[readme_candidate])
        return f"{target}#{frag}" if sep and frag else target

    # 2. Static brand asset copied into site
    if joined in brand_files:
        target = rel_url(out_rel, joined)
        return f"{target}#{frag}" if sep and frag else target

    # 3. Existing non-Markdown repository file -> link directly to GitHub blob
    repo_candidate = (repo_root / joined).resolve()
    try:
        repo_candidate.relative_to(repo_root.resolve())
    except ValueError:
        return stripped
    if repo_candidate.exists():
        suffix = f"#{frag}" if sep and frag else ""
        return f"{GITHUB_BLOB_BASE}/{joined}{suffix}"

    # Leave unresolved so `--verify` catches genuinely broken relative links!
    return stripped


def highlight_code(code: str, lang: str) -> str:
    """Lightweight stdlib syntax tinting for Rust, Python, R, Bash, TOML, and JSON."""
    norm_lang = lang.lower().split(",")[0].strip()
    aliases = {"rs": "rust", "py": "python", "sh": "bash", "shell": "bash", "console": "bash"}
    norm_lang = aliases.get(norm_lang, norm_lang)
    keywords = KEYWORDS_BY_LANG.get(norm_lang, set())
    if not keywords and norm_lang not in ("toml", "json"):
        return html.escape(code)

    out: list[str] = []
    pos = 0
    for m in RE_CODE_TOKEN.finditer(code):
        if m.start() > pos:
            out.append(html.escape(code[pos : m.start()]))
        tok = m.group(0)
        kind = m.lastgroup
        esc = html.escape(tok)
        if kind == "comment":
            # In Rust `#` is an attribute/macro token, not a comment; only `//` is comment
            if norm_lang == "rust" and tok.startswith("#"):
                out.append(esc)
            else:
                out.append(f'<span class="tok-cm">{esc}</span>')
        elif kind == "string":
            out.append(f'<span class="tok-str">{esc}</span>')
        elif kind == "number":
            out.append(f'<span class="tok-num">{esc}</span>')
        elif kind == "ident":
            if tok in keywords:
                out.append(f'<span class="tok-kw">{esc}</span>')
            elif tok[0].isupper() and norm_lang in ("rust", "python"):
                out.append(f'<span class="tok-ty">{esc}</span>')
            else:
                out.append(esc)
        else:
            out.append(esc)
        pos = m.end()
    if pos < len(code):
        out.append(html.escape(code[pos:]))
    return "".join(out)


def rewrite_raw_html_urls(
    raw: str,
    *,
    src_rel: str,
    out_rel: str,
    src_to_out: dict[str, str],
    repo_root: Path,
    brand_files: set[str],
) -> str:
    """Rewrite relative href/src/srcset URLs inside raw HTML snippets."""

    def _replace(match: re.Match[str]) -> str:
        attr, quote, val = match.group(1), match.group(2), match.group(3)
        rewritten = resolve_link(
            val,
            src_rel=src_rel,
            out_rel=out_rel,
            src_to_out=src_to_out,
            repo_root=repo_root,
            brand_files=brand_files,
        )
        return f"{attr}={quote}{html.escape(rewritten, quote=True)}{quote}"

    return RE_HTML_ATTR_URL.sub(_replace, raw)


def render_inline(
    text: str,
    *,
    src_rel: str,
    out_rel: str,
    src_to_out: dict[str, str],
    repo_root: Path,
    brand_files: set[str],
) -> str:
    """Render Markdown inline syntax (code, links, images, bold, italic, math)."""
    placeholders: list[str] = []

    def _stash(rendered: str) -> str:
        placeholders.append(rendered)
        return f"\x00INL{len(placeholders) - 1}\x00"

    def _code_sub(m: re.Match[str]) -> str:
        body = m.group(2)
        if len(body) >= 2 and body.startswith(" ") and body.endswith(" ") and body.strip():
            body = body[1:-1]
        return _stash(f"<code>{html.escape(body)}</code>")

    s = RE_INLINE_CODE.sub(_code_sub, text)

    def _dmath_sub(m: re.Match[str]) -> str:
        return _stash(f'<div class="math-block"><code>{html.escape(m.group(1).strip())}</code></div>')

    s = RE_DISPLAY_MATH.sub(_dmath_sub, s)

    def _math_sub(m: re.Match[str]) -> str:
        return _stash(f'<span class="math">{html.escape(m.group(1))}</span>')

    s = RE_INLINE_MATH.sub(_math_sub, s)

    def _img_sub(m: re.Match[str]) -> str:
        alt = html.escape(m.group(1), quote=True)
        url = resolve_link(
            m.group(2),
            src_rel=src_rel,
            out_rel=out_rel,
            src_to_out=src_to_out,
            repo_root=repo_root,
            brand_files=brand_files,
        )
        title_attr = f' title="{html.escape(m.group(3), quote=True)}"' if m.group(3) else ""
        return _stash(
            f'<img src="{html.escape(url, quote=True)}" alt="{alt}"{title_attr} loading="lazy">'
        )

    s = RE_MD_IMAGE.sub(_img_sub, s)

    def _link_sub(m: re.Match[str]) -> str:
        label_html = render_inline(
            m.group(1),
            src_rel=src_rel,
            out_rel=out_rel,
            src_to_out=src_to_out,
            repo_root=repo_root,
            brand_files=brand_files,
        )
        url = resolve_link(
            m.group(2),
            src_rel=src_rel,
            out_rel=out_rel,
            src_to_out=src_to_out,
            repo_root=repo_root,
            brand_files=brand_files,
        )
        title_attr = f' title="{html.escape(m.group(3), quote=True)}"' if m.group(3) else ""
        ext_attr = (
            ' target="_blank" rel="noopener noreferrer"'
            if url.startswith(("http://", "https://"))
            else ""
        )
        return _stash(
            f'<a href="{html.escape(url, quote=True)}"{title_attr}{ext_attr}>{label_html}</a>'
        )

    s = RE_MD_LINK.sub(_link_sub, s)

    def _autolink_sub(m: re.Match[str]) -> str:
        url = m.group(1)
        esc = html.escape(url, quote=True)
        return _stash(f'<a href="{esc}" target="_blank" rel="noopener noreferrer">{esc}</a>')

    s = RE_AUTOLINK.sub(_autolink_sub, s)

    # Preserve simple inline HTML tags like <code>, <em>, <strong>, <br>, <a>, <img>
    re_inline_html = re.compile(r"</?(?:a|br|code|em|img|picture|source|span|strong|sub|sup)\b[^>]*>")

    def _inline_html_sub(m: re.Match[str]) -> str:
        tag = rewrite_raw_html_urls(
            m.group(0),
            src_rel=src_rel,
            out_rel=out_rel,
            src_to_out=src_to_out,
            repo_root=repo_root,
            brand_files=brand_files,
        )
        return _stash(tag)

    s = re_inline_html.sub(_inline_html_sub, s)
    s = escape_preserving_entities(s)
    s = RE_BOLD.sub(r"<strong>\1</strong>", s)
    s = RE_STRIKE.sub(r"<del>\1</del>", s)
    s = RE_ITALIC_STAR.sub(r"<em>\1</em>", s)
    s = RE_ITALIC_UNDER.sub(r"<em>\1</em>", s)

    # Unstash in reverse order in case of nested placeholders
    for idx in range(len(placeholders) - 1, -1, -1):
        s = s.replace(f"\x00INL{idx}\x00", placeholders[idx])
    return s


def _has_closing_ticks(text: str, start: int, n_ticks: int) -> bool:
    """Return True if an exact run of `n_ticks` backticks occurs at or after `start`."""
    pos = start
    length = len(text)
    while pos < length:
        if text[pos] == "`":
            end = pos
            while end < length and text[end] == "`":
                end += 1
            if end - pos == n_ticks:
                return True
            pos = end
        else:
            pos += 1
    return False


def _has_closing_math(text: str, start: int, delim: str) -> bool:
    """Return True if an unescaped closing math delimiter (`$` or `$$`) exists at/after `start`."""
    pos = start
    length = len(text)
    dlen = len(delim)
    while pos < length:
        ch = text[pos]
        if ch == "\\":
            pos += 2
            continue
        if text.startswith(delim, pos):
            if dlen == 1 and pos + 1 < length and text[pos + 1] == "$":
                pos += 2
                continue
            return True
        pos += 1
    return False


def _split_table_row(line: str) -> list[str]:
    """Split a GFM table row without splitting inside code/math spans or stripping TeX backslashes."""
    trimmed = line.strip()
    trimmed = trimmed.removeprefix("|")
    if trimmed.endswith("|"):
        # Strip trailing pipe only when not escaped by an odd number of preceding backslashes
        bs = 0
        idx = len(trimmed) - 2
        while idx >= 0 and trimmed[idx] == "\\":
            bs += 1
            idx -= 1
        if bs % 2 == 0:
            trimmed = trimmed[:-1]

    cells: list[str] = []
    buf: list[str] = []
    pos = 0
    length = len(trimmed)
    code_ticks = 0
    math_delim = ""

    while pos < length:
        ch = trimmed[pos]

        # Inside backtick code span: never split on `|`; only unescape `\|` -> `|` per GFM tables.
        if code_ticks > 0:
            if ch == "`":
                end = pos
                while end < length and trimmed[end] == "`":
                    end += 1
                run = trimmed[pos:end]
                buf.append(run)
                if end - pos == code_ticks:
                    code_ticks = 0
                pos = end
                continue
            if ch == "\\" and pos + 1 < length and trimmed[pos + 1] == "|":
                buf.append("|")
                pos += 2
                continue
            buf.append(ch)
            pos += 1
            continue

        # Inside `$...$` or `$$...$$` math span: preserve all TeX backslashes & pipes verbatim.
        if math_delim:
            if ch == "\\" and pos + 1 < length:
                buf.append(trimmed[pos : pos + 2])
                pos += 2
                continue
            if trimmed.startswith(math_delim, pos) and not (
                len(math_delim) == 1 and pos + 1 < length and trimmed[pos + 1] == "$"
            ):
                buf.append(math_delim)
                pos += len(math_delim)
                math_delim = ""
                continue
            buf.append(ch)
            pos += 1
            continue

        # Outside code and math spans:
        if ch == "`":
            end = pos
            while end < length and trimmed[end] == "`":
                end += 1
            n_ticks = end - pos
            buf.append(trimmed[pos:end])
            if _has_closing_ticks(trimmed, end, n_ticks):
                code_ticks = n_ticks
            pos = end
            continue

        if ch == "$":
            if pos + 1 < length and trimmed[pos + 1] == "$":
                if _has_closing_math(trimmed, pos + 2, "$$"):
                    math_delim = "$$"
                buf.append("$$")
                pos += 2
                continue
            if _has_closing_math(trimmed, pos + 1, "$"):
                math_delim = "$"
            buf.append("$")
            pos += 1
            continue

        if ch == "\\":
            if pos + 1 < length and trimmed[pos + 1] == "|":
                buf.append("|")
                pos += 2
            else:
                # Preserve backslashes verbatim (never strip TeX commands or escape sequences)
                buf.append("\\")
                pos += 1
            continue

        if ch == "|":
            cells.append("".join(buf).strip())
            buf = []
            pos += 1
            continue

        buf.append(ch)
        pos += 1

    cells.append("".join(buf).strip())
    return cells


def _parse_alignments(sep_line: str) -> list[str]:
    aligns: list[str] = []
    for cell in _split_table_row(sep_line):
        c = cell.strip()
        left = c.startswith(":")
        right = c.endswith(":")
        if left and right:
            aligns.append("center")
        elif right:
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def render_markdown(
    md_text: str,
    *,
    src_rel: str,
    out_rel: str,
    src_to_out: dict[str, str],
    repo_root: Path,
    brand_files: set[str],
) -> tuple[str, list[tuple[int, str, str]], str]:
    """Render Markdown to HTML, returning (html, toc[(level, id, text)], plain_text)."""
    lines = md_text.splitlines()
    n = len(lines)
    i = 0
    blocks: list[str] = []
    toc: list[tuple[int, str, str]] = []
    seen_slugs: dict[str, int] = {}

    def _inl(t: str) -> str:
        return render_inline(
            t,
            src_rel=src_rel,
            out_rel=out_rel,
            src_to_out=src_to_out,
            repo_root=repo_root,
            brand_files=brand_files,
        )

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # 1. Fenced code block
        fm = RE_FENCE_OPEN.match(line)
        if fm:
            fence = fm.group(1)
            lang = fm.group(2).strip()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith(fence[0] * len(fence)):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            raw_code = "\n".join(code_lines)
            if lang.lower() == "mermaid":
                blocks.append(
                    '<div class="mermaid-wrap">'
                    '<div class="code-header"><span>Diagram (Mermaid)</span></div>'
                    f'<pre class="mermaid-code"><code>{html.escape(raw_code)}</code></pre>'
                    "</div>"
                )
            else:
                highlighted = highlight_code(raw_code, lang)
                label = html.escape(lang or "text")
                blocks.append(
                    '<div class="code-wrap">'
                    f'<div class="code-header"><span>{label}</span>'
                    '<button type="button" class="copy-btn" aria-label="Copy code">Copy</button>'
                    "</div>"
                    f'<pre><code class="lang-{html.escape(lang.lower() or "text")}">'
                    f"{highlighted}</code></pre></div>"
                )
            continue

        # 2. Display math block $$...$$
        if stripped.startswith("$$"):
            math_lines = [stripped[2:]]
            if stripped.endswith("$$") and len(stripped) > 4:
                math_lines = [stripped[2:-2]]
                i += 1
            else:
                i += 1
                while i < n:
                    cur = lines[i].strip()
                    if cur.endswith("$$"):
                        math_lines.append(cur[:-2])
                        i += 1
                        break
                    math_lines.append(lines[i])
                    i += 1
            math_body = "\n".join(ln for ln in math_lines).strip()
            blocks.append(f'<div class="math-block"><code>{html.escape(math_body)}</code></div>')
            continue

        # 3. Raw HTML block (e.g. centered brand header <h1 align="center"> or <p align="center">)
        if re.match(r"^<(?:h1|p|div|picture|details|summary|table)\b", stripped, re.IGNORECASE):
            html_lines = [line]
            open_tag_m = re.match(r"^<([a-zA-Z0-9]+)\b", stripped)
            tag_name = open_tag_m.group(1).lower() if open_tag_m else ""
            i += 1
            if tag_name and f"</{tag_name}>" not in stripped.lower():
                while i < n:
                    html_lines.append(lines[i])
                    if f"</{tag_name}>" in lines[i].lower():
                        i += 1
                        break
                    i += 1
            rewritten = rewrite_raw_html_urls(
                "\n".join(html_lines),
                src_rel=src_rel,
                out_rel=out_rel,
                src_to_out=src_to_out,
                repo_root=repo_root,
                brand_files=brand_files,
            )
            blocks.append(rewritten)
            continue

        # 4. Horizontal rule
        if RE_HR.match(line):
            blocks.append("<hr>")
            i += 1
            continue

        # 5. ATX Heading
        hm = RE_HEADING.match(stripped)
        if hm:
            lvl = len(hm.group(1))
            raw_heading = hm.group(2).strip()
            slug = slugify_heading(raw_heading, seen_slugs)
            heading_html = _inl(raw_heading)
            plain_heading = html.unescape(RE_HTML_TAG_STRIP.sub("", heading_html)).strip()
            if lvl in (2, 3):
                toc.append((lvl, slug, plain_heading))
            blocks.append(
                f'<h{lvl} id="{slug}">{heading_html}'
                f'<a class="anchor-link" href="#{slug}" aria-label="Section link">#</a>'
                f"</h{lvl}>"
            )
            i += 1
            continue

        # 6. Blockquote / GitHub Callout Alert
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            first_cm = RE_CALLOUT.match(q_lines[0].strip()) if q_lines else None
            if first_cm:
                kind = first_cm.group(1).lower()
                title = kind.upper()
                body_lines = ([first_cm.group(2)] if first_cm.group(2) else []) + q_lines[1:]
                inner_html, _, _ = render_markdown(
                    "\n".join(body_lines),
                    src_rel=src_rel,
                    out_rel=out_rel,
                    src_to_out=src_to_out,
                    repo_root=repo_root,
                    brand_files=brand_files,
                )
                blocks.append(
                    f'<div class="callout callout-{kind}">'
                    f'<div class="callout-title">{title}</div>'
                    f'<div class="callout-body">{inner_html}</div>'
                    "</div>"
                )
            else:
                inner_html, _, _ = render_markdown(
                    "\n".join(q_lines),
                    src_rel=src_rel,
                    out_rel=out_rel,
                    src_to_out=src_to_out,
                    repo_root=repo_root,
                    brand_files=brand_files,
                )
                blocks.append(f"<blockquote>{inner_html}</blockquote>")
            continue

        # 7. GFM Table
        if "|" in line and i + 1 < n and RE_TABLE_SEP.match(lines[i + 1]):
            headers = _split_table_row(line)
            aligns = _parse_alignments(lines[i + 1])
            i += 2
            rows_html: list[str] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                cells = _split_table_row(lines[i])
                tds = []
                for idx, cell in enumerate(cells):
                    al = aligns[idx] if idx < len(aligns) else "left"
                    tds.append(f'<td style="text-align:{al}">{_inl(cell)}</td>')
                rows_html.append(f"<tr>{''.join(tds)}</tr>")
                i += 1
            ths = []
            for idx, hdr in enumerate(headers):
                al = aligns[idx] if idx < len(aligns) else "left"
                ths.append(f'<th style="text-align:{al}">{_inl(hdr)}</th>')
            blocks.append(
                '<div class="table-wrap"><table>'
                f"<thead><tr>{''.join(ths)}</tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody>"
                "</table></div>"
            )
            continue

        # 8. Unordered or ordered list (supporting nested lists, fenced code, display math, tables)
        ul_m = RE_UL_ITEM.match(line)
        ol_m = RE_OL_ITEM.match(line)
        if ul_m or ol_m:
            list_tag = "ul" if ul_m else "ol"
            base_indent = len((ul_m or ol_m).group(1))
            items_html: list[str] = []
            while i < n:
                cur_ul = RE_UL_ITEM.match(lines[i])
                cur_ol = RE_OL_ITEM.match(lines[i])
                cur_m = cur_ul if list_tag == "ul" else cur_ol
                if not cur_m or len(cur_m.group(1)) != base_indent:
                    break
                content_indent = max(base_indent + 2, len(cur_m.group(0)) - len(cur_m.group(2)))
                item_buf = [cur_m.group(2)]
                i += 1
                sub_lines: list[str] = []
                in_sub_fence: str | None = None
                sub_fence_indent = content_indent
                in_sub_math = False
                while i < n:
                    nxt = lines[i]
                    leading = len(nxt) - len(nxt.lstrip(" "))

                    if in_sub_fence is not None:
                        dedented = (
                            nxt[min(leading, sub_fence_indent) :] if nxt.strip() else ""
                        )
                        sub_lines.append(dedented)
                        if dedented.strip().startswith(in_sub_fence[0] * len(in_sub_fence)):
                            in_sub_fence = None
                        i += 1
                        continue

                    if in_sub_math:
                        dedented = nxt[min(leading, content_indent) :] if nxt.strip() else ""
                        sub_lines.append(dedented)
                        if dedented.strip().endswith("$$"):
                            in_sub_math = False
                        i += 1
                        continue

                    if not nxt.strip():
                        # Look ahead past consecutive blank lines to see if indented sub-content continues
                        look = i + 1
                        while look < n and not lines[look].strip():
                            look += 1
                        if look < n and lines[look].startswith(" " * (base_indent + 2)):
                            sub_lines.append("")
                            i += 1
                            continue
                        break

                    nxt_ul = RE_UL_ITEM.match(nxt)
                    nxt_ol = RE_OL_ITEM.match(nxt)
                    if (nxt_ul and len(nxt_ul.group(1)) <= base_indent) or (
                        nxt_ol and len(nxt_ol.group(1)) <= base_indent
                    ):
                        break

                    if leading >= base_indent + 2:
                        dedented = nxt[min(leading, content_indent) :]
                        d_strip = dedented.strip()
                        fm_sub = RE_FENCE_OPEN.match(dedented)
                        is_sub_block = bool(
                            (nxt_ul and len(nxt_ul.group(1)) > base_indent)
                            or (nxt_ol and len(nxt_ol.group(1)) > base_indent)
                            or fm_sub
                            or d_strip.startswith(("$$", ">"))
                            or (
                                "|" in dedented
                                and i + 1 < n
                                and RE_TABLE_SEP.match(lines[i + 1])
                            )
                        )
                        if sub_lines or is_sub_block:
                            sub_lines.append(dedented)
                            if fm_sub:
                                in_sub_fence = fm_sub.group(1)
                                sub_fence_indent = leading
                            elif d_strip.startswith("$$") and not (
                                d_strip.endswith("$$") and len(d_strip) > 4
                            ):
                                in_sub_math = True
                        else:
                            item_buf.append(nxt.strip())
                        i += 1
                        continue
                    break
                rendered_item = _inl(" ".join(item_buf))
                if sub_lines:
                    sub_html, _, _ = render_markdown(
                        "\n".join(sub_lines),
                        src_rel=src_rel,
                        out_rel=out_rel,
                        src_to_out=src_to_out,
                        repo_root=repo_root,
                        brand_files=brand_files,
                    )
                    rendered_item += sub_html
                items_html.append(f"<li>{rendered_item}</li>")
            blocks.append(f"<{list_tag}>{''.join(items_html)}</{list_tag}>")
            continue

        # 9. Paragraph
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i]
            nst = nxt.strip()
            if (
                not nst
                or RE_FENCE_OPEN.match(nxt)
                or RE_HEADING.match(nst)
                or RE_HR.match(nxt)
                or nst.startswith((">", "$$"))
                or RE_UL_ITEM.match(nxt)
                or RE_OL_ITEM.match(nxt)
                or ("|" in nxt and i + 1 < n and RE_TABLE_SEP.match(lines[i + 1]))
            ):
                break
            para_lines.append(nst)
            i += 1
        blocks.append(f"<p>{_inl(' '.join(para_lines))}</p>")

    body_html = "\n".join(blocks)
    plain_text = re.sub(r"\s+", " ", html.unescape(RE_HTML_TAG_STRIP.sub(" ", body_html))).strip()
    return body_html, toc, plain_text


_SHOWCASE_PYTHON = """\
import polars as pl
import statoxide as so

# Zero-copy Arrow PyCapsule table with unit IDs, clusters, and regular time axis
s = so.infer.sample(df, unit="id", cluster="site", time="day")

# Stage-1 Bernoulli Logit -> counterfactual risk difference (exact pullback, no refit)
stage = s.fit_logit("converted ~ t + x")
df_t1 = df.with_columns(pl.lit(1.0).alias("t"))
df_t0 = df.with_columns(pl.lit(0.0).alias("t"))
rd = stage.predict_table(s, data=df_t1).mean() - stage.predict_table(s, data=df_t0).mean()

# Switch HC0 / CR0 / Bartlett HAC without refitting + emit schema-v1 EvidenceReport
se_cr0 = rd.infer("cr0").std_error
se_hac = rd.infer("hac", kernel="bartlett", lags=3).std_error
report = rd.evidence("hac", kernel="bartlett", lags=3)  # schema_version == 1

# Paired O(m)-scratch ResamplingPlan with pole-guarded BCa across estimators
plan = s.resampling_plan("iid", n_replicates=500, seed=42)
ratio = plan.ols("y30 ~ t + x", term="t") / plan.mean("y30")
lo, hi = ratio.ci(method="bca", conf_level=0.95).as_tuple()"""

_SHOWCASE_RUST = """\
use statoxide::prelude::*;

let sample = Sample::new(&ids, Some(&clusters))?.with_time_axis(&times)?;
let rows = sample.rows();

// Stage-1 OLS pullback -> counterfactual difference without frozen-Stage-1 SE bias
let stage = OlsModel::fit_stage(&rows, x_mat.as_ref(), &y, "ols_s1")?;
let mu1 = mean_generated(&stage.predict(&rows, x_t1.as_ref())?)?;
let mu0 = mean_generated(&stage.predict(&rows, x_t0.as_ref())?)?;
let diff = mu1.try_sub(&mu0)?;

// Switch HC0 / CR0 / Newey-West HAC without refitting + structured EvidenceReport
let _hc0 = diff.infer(&InferenceRequest::new(InferenceVcov::Hc0))?;
let _cr0 = diff.infer(&InferenceRequest::new(InferenceVcov::Cr0))?;
let hac_req = InferenceRequest::new(InferenceVcov::Hac(HacSpec::newey_west(2)));
let report = diff.evidence(&hac_req)?;
assert_eq!(report.schema_version, EVIDENCE_SCHEMA_VERSION);

// Paired O(m)-scratch ResamplingPlan across OLS slope and sample mean (pole-guarded BCa)
let plan = ResamplingPlan::new(&rows, ResamplingScheme::IidUnits, 400, 42)?;
let b_slope = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y, &plan)?.component(1)?;
let b_mean = bootstrap_mean_with_plan(&plan, &y)?;
let ci = b_slope.try_div(&b_mean)?.ci(BootstrapCiMethod::Bca, 0.95)?;"""

_SHOWCASE_R = """\
library(statoxide)

# Attach nominal Sample over base R data.frame / tibble / nanoarrow stream
s <- so$infer$sample(df, unit = "id", cluster = "site")
st <- so$infer$fit_ols(s, y30 ~ t)
a <- so$infer$ols(s, y7 ~ t, term = "t")
b <- so$infer$stage_term(st, "t")
m <- so$infer$mean(s, "late", where = "control")

# Composable ratio algebra -> switch HC0 / CR0 without refitting + EvidenceReport
lift <- (b - a) / m
so$infer$infer(lift, vcov = "hc0")
so$infer$infer(lift, vcov = "cr0")
so$infer$infer_coefs(st, vcov = "cr0")
ev <- so$infer$evidence(lift, vcov = "cr0")

# Paired cluster bootstrap sharing one nominal ResamplingPlan + BCa + JSON audit
plan <- so$infer$resampling_plan(s, scheme = "cluster", n_replicates = 500L, seed = 42L)
b_delta <- so$infer$bootstrap_ols(plan, y30 ~ t, "t") -
  so$infer$bootstrap_ols(plan, y7 ~ t, "t")
so$infer$bootstrap_ci(b_delta, method = "bca")
so$infer$evidence(b_delta, method = "bca", format = "json")"""

_VERIFICATION_ROWS: list[tuple[str, str, str, str, str, str]] = [
    (
        "V1",
        "inference",
        "Inference",
        "v1-multi-stage-nonlinear-pullback-frozen-stage-1-se-collapse",
        "Multi-Stage Pullback",
        "Exact weighted-QR pullbacks eliminate 2x–5.5x frozen-Stage-1 SE error; <code>&lt; 1e-12</code> vs stacked LU",
    ),
    (
        "V2",
        "inference",
        "Inference",
        "v2-multi-contrast-streaming-vs-squared-meat-underflowoverflow",
        "Multi-Contrast Streaming",
        "Row-tiled <code>OnlineScaledHypot</code> &amp; 2176-bit CR0 superaccumulator avoid <code>1e-170</code> squared-meat underflow",
    ),
    (
        "V3",
        "inference",
        "Inference",
        "v3-hdfe-shared-demeaning-preconditions-gram-inflation",
        "HDFE Preconditions",
        "<code>PreparedFeOls</code> prevents NaN/singleton Gram inflation; 0-ULP weight scaling over <code>[1e-200, 1e200]</code>",
    ),
    (
        "V4",
        "resampling",
        "Time Series",
        "v4-anchored-two-stack-rolling-qr-causal-recursive-ls",
        "Rolling QR &amp; Causal RLS",
        "6.4x–112.3x faster rolling OLS (<code>&lt; 1e-12</code> post-<code>1e300</code> recovery); 0-ULP causal Givens-QR prefix invariance",
    ),
    (
        "V5",
        "resampling",
        "Resampling",
        "v5-bca-acceleration-bound-monotone-pole-crossing",
        "BCa Pole Guard &amp; <code>SoRng</code>",
        "Pure-Rust ChaCha8 <code>SoRng</code>; rejects outside-hull <code>p0</code> and <code>1 - a*(z0+z) &lt;= 0</code> pole crossing loudly",
    ),
    (
        "V6",
        "resampling",
        "Resampling",
        "v6-om-scratch-paired-resamplingplan-large-offset-jackknife_deltas",
        "<code>O(m)</code> Paired Bootstrap",
        "<code>624 KiB</code> peak RAM vs <code>156.4 MiB</code> materialized (250.7x lower); centered <code>jackknife_deltas</code> safe at <code>1e13</code>",
    ),
    (
        "V7",
        "resampling",
        "Time Series",
        "v7-asymmetric-cross-equation-hac-subgroup-zero-padding-quadraticspectral-psdtaylor",
        "2-Stage HAC &amp; QS PSD",
        "Calendar zero-padding, full-lag Bochner PSD <code>QuadraticSpectral</code> + 4-term Taylor; <code>&lt; 1e-13</code> vs R/statsmodels",
    ),
    (
        "V8",
        "inference",
        "Inference",
        "v8-joint-posterior-pairing-stuck-chain-fft-ess-cauchy-ratio-guard",
        "Posterior Pairing &amp; ESS",
        "Nominal <code>PosteriorDrawPlan</code>, constant-chain <code>ess_bulk == 1.0</code> short-circuit, Cauchy ratio guard",
    ),
    (
        "V9",
        "inference",
        "Inference",
        "v9-structured-evidencereport-epistemic-split-zero-leak-audit",
        "<code>EvidenceReport</code> v1",
        "Strict epistemic split (<code>verified_checks</code> vs <code>unverified_assumptions</code>) with zero raw-data leakage",
    ),
    (
        "V10",
        "numerics",
        "Architecture",
        "v10-so-r2-automatic-ad-lowering-infer-adapter-kernel-only-plugin-decoupling",
        "<code>so-r2</code> &amp; External Plugins",
        "10-estimator mature-R 3-way triangulation, <code>--infer-adapter</code>, and kernel-only external plugin rlib proof",
    ),
    (
        "V11",
        "numerics",
        "Numerics",
        "v11-tail-accurate-regularized-beta-and-student-t-asymptotics",
        "TOMS 708 / Temme <code>betainc</code>",
        "Even-contracted Jacobi CF, 5th-order Temme &amp; rising-Pochhammer <code>StudentT</code> tails up to <code>df = 1e200</code>",
    ),
    (
        "V12",
        "numerics",
        "Numerics",
        "v12-equilibrated-moments-correlations-and-covariance-shrinkage",
        "Equilibrated Stats &amp; Shrinkage",
        "Power-of-two equilibrated moments, correlations &amp; <code>ledoit_wolf_cov</code> / <code>oas_cov</code> across <code>1e±100</code>",
    ),
    (
        "V13",
        "numerics",
        "Performance",
        "v13-continuous-ridge-rank-truncation-and-gram-matrix-regularization",
        "Ridge Rank &amp; Gram CV",
        "Continuous SVD Ridge truncation at <code>lambda &gt;= 0</code> + <code>O(p^2)</code> equilibrated Gram ElasticNet CV (<code>0.1198 ms</code>)",
    ),
    (
        "V14",
        "numerics",
        "Performance",
        "v14-explicit-parallelism-linear-algebra-and-nested-rayon-guard",
        "Explicit-<code>Par</code> Linalg Guard",
        "LinearSpan <code>_with_par</code> solvers with automatic sequential dispatch inside outer Rayon jobs",
    ),
    (
        "V15",
        "resampling",
        "Resampling",
        "v15-paired-block-and-panel-bootstrap-bob-acf-and-streaming-mcsspa",
        "Block/Panel Boot &amp; BoB-ACF",
        "<code>BlockBootstrapPlan</code> (<code>PanelTimeBlock</code>), BCa rejection, Künsch BoB-ACF &amp; streaming SPA/MCS (<code>152.6 MiB</code> saved)",
    ),
    (
        "V16",
        "inference",
        "Inference",
        "v16-cross-domain-composable-inference-for-dml-hdfe-and-cox-ph",
        "Cross-Domain DML/HDFE/Cox",
        "Cluster-fold DML + ATTE orthogonality, <code>PreparedFeOls</code> Conley–Taber, Cox Efron/Breslow Lin–Wei (<code>&lt;= 1e-16</code> vs R)",
    ),
    (
        "V17",
        "numerics",
        "Numerics",
        "v17-workspace-wide-legacy-numerical-boundary-sweep",
        "31-Bug Legacy Sweep",
        "3-regime <code>NoncentralF</code> (<code>14 s -&gt; 0.0 ms</code>), 80-digit Frank copula, zero-weight WLS/GLM/CR2, IV/SEM/Bayes hardening",
    ),
    (
        "V18",
        "numerics",
        "Performance",
        "v18-hot-loop-primitives-low-rank-or-nan-shrinkage-and-hannan-rissanen-arma",
        "Hot-Loop Primitives &amp; HR-ARMA",
        "<code>quantile_sorted</code> (<code>25.88 ns</code>), <code>pearson_corr</code> (<code>0.864 us</code>), <code>hac_mean_test</code> (<code>1.438 us</code>), low-rank LW, HR-ARMA (<code>36.58 us</code>)",
    ),
]


def _render_install_panel(
    tab_id: str,
    cmd: str,
    pkg_label: str,
    pkg_href: str,
    doc_label: str,
    doc_href: str,
    *,
    active: bool = False,
) -> str:
    hidden_attr = "" if active else " hidden"
    esc_cmd = html.escape(cmd, quote=True)
    ext_attr = (
        ' target="_blank" rel="noopener noreferrer"'
        if pkg_href.startswith(("http://", "https://"))
        else ""
    )
    return (
        f'<div class="lp-install-panel" role="tabpanel" data-tab-panel="{tab_id}"{hidden_attr}>'
        '<div class="lp-install-cmd-row">'
        '<span class="lp-prompt" aria-hidden="true">$</span>'
        f'<code class="lp-install-code">{html.escape(cmd)}</code>'
        '<div class="lp-install-actions">'
        f'<button type="button" class="copy-btn lp-copy-btn" data-copy="{esc_cmd}" '
        'aria-label="Copy install command">Copy</button>'
        f'<a class="lp-pkg-link" href="{html.escape(pkg_href, quote=True)}"{ext_attr}>'
        f"{html.escape(pkg_label)}</a>"
        f'<a class="lp-pkg-link lp-pkg-doc" href="{html.escape(doc_href, quote=True)}">'
        f"{html.escape(doc_label)}</a>"
        "</div>"
        "</div>"
        "</div>"
    )


def _render_arch_pills(items: list[tuple[str, str, str]]) -> str:
    chips: list[str] = []
    for name, subtitle, href in items:
        chips.append(
            f'<a class="lp-crate-pill" href="{html.escape(href, quote=True)}">'
            f'<span class="lp-crate-name">{html.escape(name)}</span>'
            f'<span class="lp-crate-sub">{html.escape(subtitle)}</span>'
            "</a>"
        )
    return "".join(chips)


def read_workspace_version(repo_root: Path) -> str:
    """Read `[workspace.package].version` from Cargo.toml so the site stays in sync."""
    cargo_toml = repo_root / "Cargo.toml"
    data = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
    return str(data["workspace"]["package"]["version"])


def render_home_content(out_rel: str, version: str) -> tuple[str, list[tuple[int, str, str]], str]:
    """Render the full-bleed StatOxide open-source product homepage."""
    install_panels = "\n".join(
        [
            _render_install_panel(
                "rust",
                "cargo add statoxide",
                "crates.io",
                "https://crates.io/crates/statoxide",
                "README",
                "crates/statoxide/index.html",
                active=True,
            ),
            _render_install_panel(
                "python",
                "pip install statoxide",
                "PyPI",
                "https://pypi.org/project/statoxide/",
                "README",
                "py-statoxide/index.html",
            ),
            _render_install_panel(
                "r",
                'install.packages("statoxide", repos = c("https://ethannov56.r-universe.dev", "https://cloud.r-project.org"))',
                "R-universe",
                "https://ethannov56.r-universe.dev/statoxide",
                "Spec",
                "docs/developer/specifications/surface/r-statoxide.html",
            ),
            _render_install_panel(
                "so-r2",
                "cargo install so-r2",
                "crates.io",
                "https://crates.io/crates/so-r2",
                "README",
                "crates/so-r2/index.html",
            ),
        ]
    )

    py_html = highlight_code(_SHOWCASE_PYTHON, "python")
    rs_html = highlight_code(_SHOWCASE_RUST, "rust")
    r_html = highlight_code(_SHOWCASE_R, "r")

    surface_pills = _render_arch_pills(
        [
            ("statoxide", "Rust umbrella (840 prelude)", "crates/statoxide/index.html"),
            ("so-py", "Python abi3 + Arrow", "py-statoxide/index.html"),
            ("so-r2", "Zero-C R-to-Rust compiler", "crates/so-r2/index.html"),
            ("r-statoxide", "Companion R (savvy)", "docs/developer/specifications/surface/r-statoxide.html"),
        ]
    )
    domain_pills = _render_arch_pills(
        [
            ("so-stats", "Tests, KDE & BCa", "docs/developer/specifications/domain/so-stats.html"),
            ("so-reg", "OLS, GLM, LMM & GAM", "docs/developer/specifications/domain/so-reg.html"),
            ("so-panel", "HDFE, IV, DiD & RDD", "docs/developer/specifications/domain/so-panel.html"),
            ("so-tsa", "Kalman, ARIMA & GARCH", "docs/developer/specifications/domain/so-tsa.html"),
            ("so-learners", "Honest RF, GRF & GBDT", "docs/developer/specifications/domain/so-learners.html"),
            ("so-causal", "DML, CATE & ADMG ID", "docs/developer/specifications/domain/so-causal.html"),
            ("so-survival", "Cox PH, AFT & Fine–Gray", "docs/developer/specifications/domain/so-survival.html"),
            ("so-multivar", "SEM, Shrinkage & Copulas", "docs/developer/specifications/domain/so-multivar.html"),
            ("so-bayes", "PPL, NUTS, ADVI & LOO", "docs/developer/specifications/domain/so-bayes.html"),
        ]
    )
    kernel_pills = _render_arch_pills(
        [
            ("so-core", "ChaCha8 RNG & Views", "docs/developer/specifications/kernel/so-core.html"),
            ("so-special", "TOMS 708, FFT & Quad", "docs/developer/specifications/kernel/so-special.html"),
            ("so-linalg", "LinearSpan Explicit-Par", "docs/developer/specifications/kernel/so-linalg.html"),
            ("so-autodiff", "Static Reverse AD & HVP", "docs/developer/specifications/kernel/so-autodiff.html"),
            ("so-optim", "IPM, L-BFGS-B & CD", "docs/developer/specifications/kernel/so-optim.html"),
            ("so-dist", "55 Dists & Bijectors", "docs/developer/specifications/kernel/so-dist.html"),
            ("so-formula", "Wilkinson & fixest", "docs/developer/specifications/kernel/so-formula.html"),
            ("so-infer", "3-Paradigm Pullbacks", "docs/developer/specifications/kernel/so-infer.html"),
        ]
    )

    v_rows_html: list[str] = []
    for vid, cat, badge, anchor, label_html, guarantee_html in _VERIFICATION_ROWS:
        href = f"docs/verification/adversarial-numerical-boundaries.html#{anchor}"
        v_rows_html.append(
            f'<tr data-category="{cat}">'
            f'<td><span class="lp-vid">{vid}</span></td>'
            f'<td><span class="lp-cat-pill lp-cat-{cat}">{badge}</span></td>'
            f'<td><a href="{href}">{label_html}</a></td>'
            f"<td>{guarantee_html}</td>"
            "</tr>"
        )

    body = f"""
<section class="lp-hero" id="top">
  <div class="lp-hero-bg" aria-hidden="true"></div>
  <div class="lp-container lp-hero-inner">
    <a class="lp-badge" href="changelog.html">
      <span class="lp-badge-dot" aria-hidden="true"></span>
      <span>v{html.escape(version)} &middot; MIT OR Apache-2.0 &middot; Pure Rust &middot; 20/21 #![forbid(unsafe_code)]</span>
      <span class="lp-badge-arrow" aria-hidden="true">&rarr;</span>
    </a>

    <h1 class="lp-hero-title">
      Statistical computing &amp; composable inference in <span class="lp-accent-text">pure Rust.</span>
    </h1>

    <p class="lp-tagline">So we know more. So we know sooner.</p>

    <p class="lp-hero-sub">
      An acyclic 21-crate numerical stack unifying classical statistics, econometrics, time series,
      survival, causal inference, ML learners, and Bayesian PPL &mdash; exposed through zero-copy
      Rust, Python, and R surfaces plus the <code>so-r2</code> R-to-Rust compiler.
    </p>

    <div class="lp-cta-row">
      <a class="btn btn-primary btn-lg" href="docs/user-guide/index.html">Get Started</a>
      <a class="btn btn-secondary btn-lg" href="docs/verification/index.html">Verification Corpus (V1–V18)</a>
      <a class="btn btn-secondary btn-lg" href="https://github.com/EthanNOV56/StatOxide" target="_blank" rel="noopener noreferrer">View on GitHub</a>
      <a class="btn btn-ghost btn-lg" href="overview.html">Capability Matrix &rarr;</a>
    </div>

    <div class="lp-install-shell" data-tab-group="install">
      <div class="lp-install-tabs" role="tablist" aria-label="Install StatOxide by surface">
        <button type="button" class="lp-tab is-active" role="tab" aria-selected="true" data-tab="rust">Rust</button>
        <button type="button" class="lp-tab" role="tab" aria-selected="false" data-tab="python">Python</button>
        <button type="button" class="lp-tab" role="tab" aria-selected="false" data-tab="r">R</button>
        <button type="button" class="lp-tab" role="tab" aria-selected="false" data-tab="so-r2">so-r2</button>
      </div>
      <div class="lp-install-body">
        {install_panels}
      </div>
    </div>
  </div>
</section>

<section class="lp-metrics-band" aria-label="Verified ecosystem metrics">
  <div class="lp-container">
    <div class="lp-metrics-grid">
      <div class="lp-metric">
        <div class="lp-metric-val">21</div>
        <div class="lp-metric-lbl">Workspace Crates</div>
        <div class="lp-metric-meta">0 <code>rand</code> &middot; 20/21 no-unsafe</div>
      </div>
      <div class="lp-metric">
        <div class="lp-metric-val">944</div>
        <div class="lp-metric-lbl">Rust Tests Passing</div>
        <div class="lp-metric-meta">20 Rust crates &middot; 84.75% cov</div>
      </div>
      <div class="lp-metric">
        <div class="lp-metric-val">784</div>
        <div class="lp-metric-lbl">Live Oracles (0 xfail)</div>
        <div class="lp-metric-meta">32 suites &middot; 679/679 symbols</div>
      </div>
      <div class="lp-metric">
        <div class="lp-metric-val">4,522</div>
        <div class="lp-metric-lbl">Native R Tests</div>
        <div class="lp-metric-meta"><code>r-statoxide {html.escape(version)}</code> &middot; R CMD check 0/0/0</div>
      </div>
      <div class="lp-metric">
        <div class="lp-metric-val">18</div>
        <div class="lp-metric-lbl">Adversarial Proofs (V1–V18)</div>
        <div class="lp-metric-meta">Executable boundary corpus</div>
      </div>
      <div class="lp-metric">
        <div class="lp-metric-val">16</div>
        <div class="lp-metric-lbl">Python Submodules</div>
        <div class="lp-metric-meta"><code>abi3</code> Arrow &middot; incl. <code>so.post</code></div>
      </div>
    </div>
  </div>
</section>

<section class="lp-section" id="composable-inference">
  <div class="lp-container">
    <div class="lp-showcase-grid">
      <div class="lp-showcase-copy">
        <div class="lp-eyebrow">Composable Inference &middot; so-infer</div>
        <h2 class="lp-section-title">One sampling design.<br>Three inference paradigms.</h2>
        <p class="lp-section-lead">
          <code>so-infer</code> carries nominal unit, cluster, and calendar-time identity across
          models so derived ratios, counterfactual contrasts, and multi-stage pipelines propagate
          uncertainty without refitting or accidental cross-sample pairing.
        </p>
        <ul class="lp-feature-list">
          <li>
            <strong>Multi-stage reverse pullbacks:</strong> <code>OlsStage</code>, <code>LogitStage</code>,
            cross-domain DML/HDFE/Cox bridges, and kernel-only external plugins propagate Stage-1
            uncertainty with <code>HC0</code>, <code>CR0</code>, full-lag Bochner-PSD <code>HAC</code>,
            and panel <code>DriscollKraay</code>.
          </li>
          <li>
            <strong><code>O(m)</code>-scratch paired resampling:</strong> Shared nominal
            <code>ResamplingPlan</code> and <code>BlockBootstrapPlan</code> cut paired bootstrap peak
            memory from <code>156.4 MiB</code> to <code>624 KiB</code> with pole-guarded BCa.
          </li>
          <li>
            <strong>Joint posteriors &amp; auditable evidence:</strong> 2D chain-preserving
            <code>PosteriorEstimate</code> algebra and schema-v1 <code>EvidenceReport</code> JSON
            separating <code>verified_checks</code> from <code>unverified_assumptions</code>.
          </li>
        </ul>
        <div class="lp-inline-links">
          <a class="lp-arrow-link" href="docs/verification/composable-inference-and-resampling.html">
            Read Composable Inference Verification &rarr;
          </a>
          <a class="lp-arrow-link lp-arrow-muted" href="docs/developer/decisions/ADR-003-composable-inference.html">
            ADR-003 &rarr;
          </a>
        </div>
      </div>

      <div class="lp-code-window" data-tab-group="showcase">
        <div class="lp-code-topbar">
          <div class="lp-code-tabs" role="tablist" aria-label="Composable inference language examples">
            <button type="button" class="lp-code-tab is-active" role="tab" aria-selected="true" data-tab="python">Python</button>
            <button type="button" class="lp-code-tab" role="tab" aria-selected="false" data-tab="rust">Rust</button>
            <button type="button" class="lp-code-tab" role="tab" aria-selected="false" data-tab="r">R</button>
          </div>
          <button type="button" class="copy-btn lp-window-copy" data-copy-tab-group="showcase" aria-label="Copy active code example">Copy</button>
        </div>
        <div class="lp-code-panel" role="tabpanel" data-tab-panel="python">
          <pre><code class="lang-python">{py_html}</code></pre>
        </div>
        <div class="lp-code-panel" role="tabpanel" data-tab-panel="rust" hidden>
          <pre><code class="lang-rust">{rs_html}</code></pre>
        </div>
        <div class="lp-code-panel" role="tabpanel" data-tab-panel="r" hidden>
          <pre><code class="lang-r">{r_html}</code></pre>
        </div>
      </div>
    </div>
  </div>
</section>

<section class="lp-section lp-section-tinted" id="engineering-pillars">
  <div class="lp-container">
    <div class="lp-section-head">
      <div class="lp-eyebrow">Core Engineering Pillars</div>
      <h2 class="lp-section-title">Built from numerical first principles</h2>
      <p class="lp-section-lead">
        Zero C/Fortran BLAS linking fragility, zero duplicated algorithms across surfaces,
        and every performance or numerical claim backed by an executable test or benchmark.
      </p>
    </div>

    <div class="lp-pillars-grid">
      <article class="lp-pillar-card">
        <div class="lp-pillar-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="6" cy="6" r="2.5"></circle>
            <circle cx="18" cy="6" r="2.5"></circle>
            <circle cx="12" cy="18" r="2.5"></circle>
            <path d="M8.2 7.2L10.8 15.8M15.8 7.2L13.2 15.8M8.5 6h7"></path>
          </svg>
        </div>
        <h3>Composable Three-Paradigm Inference (<code>so-infer</code>)</h3>
        <p>
          Unifies first-order influence-function pullbacks (<code>OlsStage</code>, <code>LogitStage</code>,
          DML/HDFE/Cox PH bridges, external kernel-only plugins), <code>O(m)</code>-scratch paired
          <code>ResamplingPlan</code> &amp; <code>BlockBootstrapPlan</code>, and joint Bayesian
          <code>PosteriorEstimate</code> behind one machine-readable <code>EvidenceReport</code>.
        </p>
        <div class="lp-pillar-tags">
          <span>HC0 / CR0 / HAC / DK</span>
          <span>O(m) Paired BCa</span>
          <span>schema_version = 1</span>
        </div>
        <a class="lp-card-link" href="docs/verification/composable-inference-and-resampling.html">
          Explore so-infer &rarr;
        </a>
      </article>

      <article class="lp-pillar-card">
        <div class="lp-pillar-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
          </svg>
        </div>
        <h3>Verified <code>--release</code> Performance &amp; Hot-Loop Primitives</h3>
        <p>
          LinearSpan solvers avoid nested Rayon parallelism. Historical 0.6.0 measurements include
          <code>25.88 ns</code> <code>quantile_sorted</code>, <code>0.864 us</code>
          <code>pearson_corr</code>, <code>0.1198 ms</code> Gram ElasticNet CV,
          <code>624 KiB</code> vs <code>156.4 MiB</code> paired bootstrap, and
          <code>14 s -&gt; 0.0 ms</code> <code>NoncentralF</code>.
        </p>
        <div class="lp-pillar-tags">
          <span>25.88 ns quantile</span>
          <span>LinearSpan SVD</span>
          <span>250.7x lower RAM</span>
        </div>
        <a class="lp-card-link" href="docs/verification/reproducibility-manifest.html">
          Reproducibility &amp; Benchmarks &rarr;
        </a>
      </article>

      <article class="lp-pillar-card">
        <div class="lp-pillar-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <path d="M4 17l6-6-6-6"></path>
            <path d="M12 19h8"></path>
            <path d="M14 5h6v6"></path>
            <path d="M20 5l-7 7"></path>
          </svg>
        </div>
        <h3>Standalone <code>so-autodiff</code> &amp; Zero-C <code>so-r2</code> Compiler</h3>
        <p>
          Use <code>so-autodiff</code> standalone for forward <code>Dual</code>/<code>HyperDual</code>,
          static reverse <code>CompiledGraph</code> with zero-alloc <code>EvalWorkspace</code>, reverse
          Cholesky pullback, and exact <code>O(|G|)</code> HVP &mdash; or run zero-C <code>so-r2</code>
          (26/26 tests) to lower unmodified R estimators into panic-free Rust with automatic AD gradients
          and <code>--infer-adapter</code>.
        </p>
        <div class="lp-pillar-tags">
          <span>CompiledGraph</span>
          <span>O(|G|) HVP</span>
          <span>0 C deps (so-r2)</span>
        </div>
        <div class="lp-card-links-row">
          <a class="lp-card-link" href="crates/so-autodiff/index.html">so-autodiff &rarr;</a>
          <a class="lp-card-link" href="crates/so-r2/index.html">so-r2 Compiler &rarr;</a>
        </div>
      </article>

      <article class="lp-pillar-card">
        <div class="lp-pillar-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 3l7 3v5c0 4.6-3 8.6-7 10-4-1.4-7-5.4-7-10V6l7-3z"></path>
            <path d="M9 12l2 2 4-4"></path>
          </svg>
        </div>
        <h3>Adversarial Numerical Rigor (V1–V18)</h3>
        <p>
          Eighteen mathematically verified boundary proofs plus 31 hardened legacy numerical
          boundaries across 12 crates: TOMS 708 / Temme <code>betainc</code> up to <code>df = 1e200</code>,
          pole-guarded BCa (<code>1 - a*(z0+z) &lt;= 0</code>), 80-digit Frank copula, pure-Rust
          RFC-8439 ChaCha8 <code>SoRng</code>, and 784 live Python/R oracles with zero <code>xfail</code>.
        </p>
        <div class="lp-pillar-tags">
          <span>V1–V18 Corpus</span>
          <span>31 Legacy Fixes</span>
          <span>0 xfail Oracles</span>
        </div>
        <a class="lp-card-link" href="docs/verification/adversarial-numerical-boundaries.html">
          Inspect All 18 Proofs &rarr;
        </a>
      </article>
    </div>
  </div>
</section>

<section class="lp-section" id="workspace-architecture">
  <div class="lp-container">
    <div class="lp-section-head">
      <div class="lp-eyebrow">Acyclic 3-Tier Workspace &middot; policy.toml Enforced</div>
      <h2 class="lp-section-title">Surface &rarr; Domain &rarr; Kernel Architecture</h2>
      <p class="lp-section-lead">
        Every crate belongs to one strict tier verified mechanically in CI. Click any crate below
        to inspect its specification or surface documentation.
      </p>
    </div>

    <div class="lp-arch-dag">
      <div class="lp-arch-tier lp-arch-tier-surface">
        <div class="lp-tier-header">
          <span class="lp-tier-badge">Tier 3 &middot; Surface</span>
          <span class="lp-tier-meta">3 workspace crates + companion R repo &middot; zero duplicated math</span>
        </div>
        <div class="lp-crate-grid lp-crate-grid-4">
          {surface_pills}
        </div>
      </div>

      <div class="lp-arch-connector" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 4v16M6 14l6 6 6-6"></path>
        </svg>
        <span>Thin FFI, Arrow PyCapsule, savvy &amp; Rust umbrella depend downward on modeling domains</span>
      </div>

      <div class="lp-arch-tier lp-arch-tier-domain">
        <div class="lp-tier-header">
          <span class="lp-tier-badge">Tier 2 &middot; Domain</span>
          <span class="lp-tier-meta">9 pure-Rust modeling crates &middot; #![forbid(unsafe_code)]</span>
        </div>
        <div class="lp-crate-grid">
          {domain_pills}
        </div>
      </div>

      <div class="lp-arch-connector" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 4v16M6 14l6 6 6-6"></path>
        </svg>
        <span>All modeling domains share one pure-Rust numerical, AD &amp; composable inference kernel</span>
      </div>

      <div class="lp-arch-tier lp-arch-tier-kernel">
        <div class="lp-tier-header">
          <span class="lp-tier-badge">Tier 1 &middot; Kernel</span>
          <span class="lp-tier-meta">8 foundational crates &middot; #![forbid(unsafe_code)] &middot; 0 rand</span>
        </div>
        <div class="lp-crate-grid">
          {kernel_pills}
        </div>
      </div>
    </div>

    <div class="lp-arch-links">
      <a class="lp-arch-chip" href="docs/BENCHMARKS.html">Benchmarks (v0.8.0)</a>
      <a class="lp-arch-chip" href="docs/developer/architecture/overview.html">Architecture Overview</a>
      <a class="lp-arch-chip" href="docs/developer/decisions/ADR-001-first-principles-statistical-workspace.html">ADR-001: Workspace</a>
      <a class="lp-arch-chip" href="docs/developer/decisions/ADR-002-r-surface-and-so-r2-compiler.html">ADR-002: R &amp; so-r2</a>
      <a class="lp-arch-chip" href="docs/developer/decisions/ADR-003-composable-inference.html">ADR-003: so-infer</a>
      <a class="lp-arch-chip" href="docs/developer/decisions/ADR-004-linearspan.html">ADR-004: LinearSpan</a>
      <a class="lp-arch-chip" href="docs/developer/decisions/ADR-005-typed-weights-and-missing-policy.html">ADR-005: Weights</a>
      <a class="lp-arch-chip" href="docs/developer/decisions/ADR-006-post-estimation-and-model-tables.html">ADR-006: Post-Est</a>
      <a class="lp-arch-chip" href="docs/developer/decisions/ADR-007-fixest-hdfe-glm-and-multi-estimation.html">ADR-007: fixest GLM</a>
      <a class="lp-arch-chip" href="docs/developer/decisions/ADR-008-bayes-fisher-walnuts-sparse-laplace.html">ADR-008: Bayes Leap</a>
      <a class="lp-arch-chip" href="docs/developer/specifications/index.html">All Specifications &rarr;</a>
    </div>
  </div>
</section>

<section class="lp-section lp-section-tinted" id="verification-highlights">
  <div class="lp-container">
    <div class="lp-section-head lp-section-head-row">
      <div>
        <div class="lp-eyebrow">Public Verification Corpus &middot; V1–V18</div>
        <h2 class="lp-section-title">Eighteen executable adversarial boundary proofs</h2>
        <p class="lp-section-lead">
          Filter by track to inspect exact numerical tolerances, memory footprints, and regression proofs.
        </p>
      </div>
      <a class="lp-arrow-link" href="docs/verification/index.html">Full Corpus Index &rarr;</a>
    </div>

    <div class="lp-filter-bar" data-filter-group="v-corpus" data-filter-target="v-corpus-table">
      <div class="lp-filter-pills" role="group" aria-label="Filter verification proofs by track">
        <button type="button" class="lp-filter-pill is-active" data-filter="all" aria-pressed="true">All (18)</button>
        <button type="button" class="lp-filter-pill" data-filter="inference" aria-pressed="false">Inference &amp; Pullbacks</button>
        <button type="button" class="lp-filter-pill" data-filter="resampling" aria-pressed="false">Resampling &amp; Time Series</button>
        <button type="button" class="lp-filter-pill" data-filter="numerics" aria-pressed="false">Numerics &amp; Performance</button>
      </div>
      <span class="lp-filter-count" data-filter-count="v-corpus">Showing 18 of 18 proofs</span>
    </div>

    <div class="table-wrap lp-v-table-wrap">
      <table id="v-corpus-table" class="lp-v-table">
        <thead>
          <tr>
            <th>ID</th>
            <th>Track</th>
            <th>Boundary / Proof</th>
            <th>Verified Guarantee</th>
          </tr>
        </thead>
        <tbody>
          {''.join(v_rows_html)}
        </tbody>
      </table>
    </div>
  </div>
</section>

<footer class="lp-footer">
  <div class="lp-container">
    <div class="lp-footer-grid">
      <div class="lp-footer-brand">
        <a class="brand" href="index.html" aria-label="StatOxide Home">
          <img src="assets/brand/statoxide.svg" alt="StatOxide" class="logo-light" height="26">
          <img src="assets/brand/statoxide-dark.svg" alt="StatOxide" class="logo-dark" height="26">
        </a>
        <p class="lp-footer-tag">So we know more. So we know sooner.</p>
        <p class="lp-footer-license">
          v{html.escape(version)} &middot; Pure Rust &middot; Dual-licensed under MIT OR Apache-2.0.
        </p>
      </div>

      <div class="lp-footer-col">
        <div class="lp-footer-heading">Documentation</div>
        <ul>
          <li><a href="docs/user-guide/index.html">User Guide</a></li>
          <li><a href="overview.html">Overview &amp; Capability Matrix</a></li>
          <li><a href="docs/BENCHMARKS.html">Benchmarks (v0.8.0)</a></li>
          <li><a href="docs/verification/index.html">Verification Corpus (V1–V18)</a></li>
          <li><a href="docs/verification/composable-inference-and-resampling.html">Composable Inference</a></li>
          <li><a href="docs/verification/reproducibility-manifest.html">Reproducibility &amp; Benchmarks</a></li>
          <li><a href="changelog.html">Changelog</a></li>
        </ul>
      </div>

      <div class="lp-footer-col">
        <div class="lp-footer-heading">Crates &amp; Specs</div>
        <ul>
          <li><a href="crates/statoxide/index.html">Rust: statoxide Umbrella</a></li>
          <li><a href="py-statoxide/index.html">Python: statoxide (PyPI)</a></li>
          <li><a href="crates/so-autodiff/index.html">Standalone so-autodiff</a></li>
          <li><a href="crates/so-r2/index.html">so-r2 R-to-Rust Compiler</a></li>
          <li><a href="playground/index.html">Interactive WASM Playground</a></li>
          <li><a href="docs/developer/architecture/overview.html">Architecture Overview</a></li>
          <li><a href="docs/developer/specifications/index.html">Crate Specifications</a></li>
        </ul>
      </div>

      <div class="lp-footer-col">
        <div class="lp-footer-heading">Ecosystem</div>
        <ul>
          <li><a href="https://github.com/EthanNOV56/StatOxide" target="_blank" rel="noopener noreferrer">GitHub Repository</a></li>
          <li><a href="https://crates.io/crates/statoxide" target="_blank" rel="noopener noreferrer">crates.io</a></li>
          <li><a href="https://pypi.org/project/statoxide/" target="_blank" rel="noopener noreferrer">PyPI</a></li>
          <li><a href="https://ethannov56.r-universe.dev/statoxide" target="_blank" rel="noopener noreferrer">R-universe (r-statoxide)</a></li>
          <li><a href="https://docs.rs/statoxide" target="_blank" rel="noopener noreferrer">docs.rs</a></li>
          <li><a href="https://github.com/EthanNOV56/r-statoxide" target="_blank" rel="noopener noreferrer">r-statoxide Repository</a></li>
        </ul>
      </div>
    </div>

    <div class="lp-footer-bottom">
      <span>StatOxide &bull; MIT OR Apache-2.0</span>
      <span>Zero-Node static docs &bull; <a href="{SITE_URL}" target="_blank" rel="noopener noreferrer">statoxide.ethannov56.dev</a></span>
    </div>
  </div>
</footer>
"""
    plain = (
        "StatOxide statistical computing and composable inference in pure Rust "
        "so-infer so-autodiff so-r2 verification corpus V1-V18 Python R crates "
        "HC0 CR0 HAC DriscollKraay ResamplingPlan BlockBootstrapPlan PosteriorEstimate "
        "EvidenceReport TOMS 708 LinearSpan Explicit-Par ChaCha8 SoRng"
    )
    _ = out_rel
    return body, [], plain


def _playground_demo_specs(version: str) -> list[dict[str, Any]]:
    """Return all 8 playground demos with default params, precomputed outputs, and code tabs."""
    default_r_snippet = """\
fit_ridge_logit <- function(X, y, lambda = 0.1) {
  n <- nrow(X)
  p <- ncol(X)
  nll <- function(beta) {
    eta <- X %*% beta
    loss <- sum(log(1 + exp(eta)) - y * eta)
    loss + 0.5 * lambda * sum(beta * beta)
  }
  opt <- optim(rep(0, p), nll, method = "BFGS", hessian = TRUE)
  probs <- 1 / (1 + exp(-(X %*% opt$par)))
  list(par = opt$par, value = opt$value, probs = probs)
}

bootstrap_means <- function(x, B = 2000) {
  out <- numeric(B)
  for (b in seq_len(B)) {
    idx <- sample.int(length(x), replace = TRUE)
    out[b] <- mean(x[idx])
  }
  out
}"""

    return [
        {
            "id": "ols_formula",
            "title": "OLS Regression with Formula & HC3 Robust SEs",
            "category": "Regression & Inference",
            "crates": ["so-formula", "so-reg", "so-infer"],
            "description": (
                "Parses a Wilkinson-Rogers formula, fits rank-revealing OLS with classical and "
                "MacKinnon-White HC3 sandwich SEs, and computes composable HC0 mean inference."
            ),
            "default_params": {
                "formula": "y ~ x1 + x2",
                "x1": [
                    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                    9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
                ],
                "x2": [
                    0.5, 1.2, 0.8, 2.1, 1.5, 2.8, 2.2, 3.4,
                    2.9, 4.1, 3.7, 4.8, 4.2, 5.3, 4.9, 6.0,
                ],
                "y": [
                    3.1, 5.9, 6.4, 10.5, 10.2, 14.1, 14.8, 18.6,
                    17.9, 23.0, 22.8, 27.5, 26.9, 32.1, 31.8, 37.4,
                ],
            },
            "precomputed": {
                "ok": True,
                "demo": "ols_formula",
                "version": version,
                "title": "OLS Regression with Formula & HC3 Robust SEs",
                "crates": ["so-formula", "so-reg", "so-infer"],
                "result": {
                    "formula": "y ~ x1 + x2",
                    "has_intercept": True,
                    "parsed_terms": ["x1", "x2"],
                    "n_obs": 16,
                    "df_resid": 13.0,
                    "r_squared": 0.9991,
                    "adj_r_squared": 0.9990,
                    "f_statistic": 7418.4,
                    "f_p_value": 1.12e-20,
                    "sigma": 0.348,
                    "aic": 14.42,
                    "bic": 16.74,
                    "coefficients": [
                        {
                            "term": "(Intercept)",
                            "estimate": 0.721,
                            "se_classical": 0.214,
                            "se_hc3": 0.241,
                            "t_hc3": 2.99,
                            "p_hc3": 0.0104,
                            "ci_lower_hc3": 0.200,
                            "ci_upper_hc3": 1.242,
                        },
                        {
                            "term": "x1",
                            "estimate": 1.624,
                            "se_classical": 0.088,
                            "se_hc3": 0.097,
                            "t_hc3": 16.74,
                            "p_hc3": 3.5e-10,
                            "ci_lower_hc3": 1.414,
                            "ci_upper_hc3": 1.834,
                        },
                        {
                            "term": "x2",
                            "estimate": 1.712,
                            "se_classical": 0.236,
                            "se_hc3": 0.261,
                            "t_hc3": 6.56,
                            "p_hc3": 1.8e-05,
                            "ci_lower_hc3": 1.148,
                            "ci_upper_hc3": 2.276,
                        },
                    ],
                    "y_mean_hc0": {
                        "estimate": 18.9375,
                        "std_error": 2.615,
                        "ci_lower": 13.812,
                        "ci_upper": 24.063,
                        "p_value": 4.4e-13,
                    },
                },
            },
            "code": {
                "rust": (
                    "use so_core::{ColumnView, MissingPolicy, TableView, VcovKind, Weights};\n"
                    "use so_reg::{OlsModel, VcovRequest};\n\n"
                    "let table = TableView::from_columns([\n"
                    '    ("y", ColumnView::F64(&y)),\n'
                    '    ("x1", ColumnView::F64(&x1)),\n'
                    '    ("x2", ColumnView::F64(&x2)),\n'
                    "])?;\n"
                    'let ols = OlsModel::fit_formula("y ~ x1 + x2", &table, MissingPolicy::Raise)?;\n'
                    "let hc3 = OlsModel::fit_formula_weighted(\n"
                    '    "y ~ x1 + x2", &table, &Weights::Uniform, MissingPolicy::Raise,\n'
                    "    Some(&VcovRequest::new(VcovKind::HC3, ols.df_resid)),\n"
                    ")?;\n"
                    'println!("R2 = {:.4}, HC3 SEs = {:?}", hc3.r_squared, hc3.std_errors);'
                ),
                "python": (
                    "import statoxide as so\n\n"
                    'fit = so.reg.ols_formula("y ~ x1 + x2", {"y": y, "x1": x1, "x2": x2}, cov_type="HC3")\n'
                    "print(fit.summary())"
                ),
                "r": (
                    "library(statoxide)\n\n"
                    'fit <- so$reg$ols_formula("y ~ x1 + x2", list(y = y, x1 = x1, x2 = x2), cov_type = "HC3")\n'
                    "print(fit$coefficients)"
                ),
            },
        },
        {
            "id": "glm_logit",
            "title": "Logistic GLM with Odds Ratios & Deviance",
            "category": "Generalized Linear Models",
            "crates": ["so-reg", "so-special", "so-formula"],
            "description": (
                "Fits a Binomial logistic GLM via condition-guarded IRLS, reporting deviance, "
                "McFadden pseudo-R2, odds ratios with 95% Wald CIs, and predicted probabilities."
            ),
            "default_params": {
                "x1": [
                    -2.4, -2.0, -1.7, -1.4, -1.1, -0.8, -0.5, -0.2, 0.0, 0.2,
                    0.4, 0.6, 0.9, 1.1, 1.4, 1.7, 2.0, 2.2, 2.5, 2.8,
                ],
                "x2": [
                    0.9, -0.5, 0.4, -0.8, 1.1, -0.3, 0.7, -1.0, 0.5, -0.2,
                    0.8, -0.6, 0.3, 1.0, -0.4, 0.6, -0.7, 0.9, 0.2, 1.2,
                ],
                "y": [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
                    1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                ],
            },
            "precomputed": {
                "ok": True,
                "demo": "glm_logit",
                "version": version,
                "title": "Logistic GLM with Odds Ratios & Deviance",
                "crates": ["so-reg", "so-special", "so-formula"],
                "result": {
                    "n_obs": 20,
                    "converged": True,
                    "iterations": 7,
                    "deviance": 8.94,
                    "null_deviance": 27.53,
                    "mcfadden_r2": 0.675,
                    "pearson_chi2": 11.42,
                    "log_likelihood": -4.47,
                    "aic": 14.94,
                    "bic": 17.93,
                    "baseline_prob": 0.581,
                    "coefficients": [
                        {
                            "term": "(Intercept)",
                            "estimate": 0.326,
                            "std_error": 0.892,
                            "z_value": 0.365,
                            "p_value": 0.715,
                            "odds_ratio": 1.385,
                            "or_ci_lower": 0.241,
                            "or_ci_upper": 7.958,
                        },
                        {
                            "term": "x1",
                            "estimate": 2.914,
                            "std_error": 1.198,
                            "z_value": 2.432,
                            "p_value": 0.015,
                            "odds_ratio": 18.43,
                            "or_ci_lower": 1.761,
                            "or_ci_upper": 192.9,
                        },
                        {
                            "term": "x2",
                            "estimate": 1.148,
                            "std_error": 1.241,
                            "z_value": 0.925,
                            "p_value": 0.355,
                            "odds_ratio": 3.152,
                            "or_ci_lower": 0.277,
                            "or_ci_upper": 35.89,
                        },
                    ],
                },
            },
            "code": {
                "rust": (
                    "use so_core::{ColumnView, MissingPolicy, TableView};\n"
                    "use so_reg::{GlmConfig, GlmFamily, GlmModel};\n\n"
                    "let table = TableView::from_columns([\n"
                    '    ("y", ColumnView::F64(&y)),\n'
                    '    ("x1", ColumnView::F64(&x1)),\n'
                    '    ("x2", ColumnView::F64(&x2)),\n'
                    "])?;\n"
                    "let cfg = GlmConfig::new(GlmFamily::Binomial);\n"
                    'let fit = GlmModel::fit_formula("y ~ x1 + x2", &table, MissingPolicy::Raise, &cfg)?;\n'
                    'println!("Deviance = {:.3}, AIC = {:.3}", fit.deviance, fit.aic);'
                ),
                "python": (
                    "import statoxide as so\n\n"
                    'fit = so.reg.glm_formula("y ~ x1 + x2", {"y": y, "x1": x1, "x2": x2}, family="binomial")\n'
                    "print(fit.deviance, fit.coefficients)"
                ),
                "r": (
                    "library(statoxide)\n\n"
                    'fit <- so$reg$glm_formula("y ~ x1 + x2", list(y = y, x1 = x1, x2 = x2), family = "binomial")\n'
                    "print(exp(fit$coefficients))"
                ),
            },
        },
        {
            "id": "welch_t_and_mann_whitney",
            "title": "Welch t-Test & Exact Mann-Whitney U",
            "category": "Two-Sample Inference",
            "crates": ["so-stats", "so-dist", "so-special"],
            "description": (
                "Compares two independent samples with parametric Welch-Satterthwaite t-test, "
                "exact/asymptotic Mann-Whitney U test, Cohen's d, and descriptive quantiles."
            ),
            "default_params": {
                "group_a": [12.4, 13.1, 11.8, 14.0, 12.9, 13.5, 12.2, 13.8, 12.7, 13.3, 14.2, 12.6],
                "group_b": [10.8, 11.5, 10.2, 12.1, 11.0, 11.9, 10.6, 11.4, 12.0, 10.9, 11.7, 10.5],
                "alternative": "two_sided",
            },
            "precomputed": {
                "ok": True,
                "demo": "welch_t_and_mann_whitney",
                "version": version,
                "title": "Welch t-Test & Exact Mann-Whitney U",
                "crates": ["so-stats", "so-dist", "so-special"],
                "result": {
                    "alternative": "two-sided",
                    "group_a": {
                        "count": 12,
                        "mean": 13.0417,
                        "std": 0.7428,
                        "median": 13.0,
                        "q25": 12.55,
                        "q75": 13.575,
                    },
                    "group_b": {
                        "count": 12,
                        "mean": 11.2167,
                        "std": 0.6351,
                        "median": 11.2,
                        "q25": 10.75,
                        "q75": 11.75,
                    },
                    "welch_t": {
                        "statistic": 6.469,
                        "df": 21.48,
                        "p_value": 1.85e-06,
                        "mean_diff": 1.825,
                        "ci_lower": 1.239,
                        "ci_upper": 2.411,
                    },
                    "mann_whitney_u": {
                        "u_statistic": 141.0,
                        "p_value": 3.55e-05,
                        "rank_biserial_auc": 0.9792,
                    },
                    "cohens_d": 2.641,
                    "cohens_d_ci_95": [1.546, 3.736],
                    "prob_superiority_normal": 0.9691,
                },
            },
            "code": {
                "rust": (
                    "use so_core::Alternative;\n"
                    "use so_stats::{describe, mann_whitney_u, t_test_ind};\n\n"
                    "let welch = t_test_ind(&group_a, &group_b, false, Alternative::TwoSided)?;\n"
                    "let mwu = mann_whitney_u(&group_a, &group_b, Alternative::TwoSided, true)?;\n"
                    'println!("Welch t = {:.3} (p = {:.2e}), U = {:.1}", welch.statistic, welch.p_value, mwu.statistic);'
                ),
                "python": (
                    "import statoxide as so\n\n"
                    'welch = so.stats.t_test_ind(group_a, group_b, equal_var=False, alternative="two-sided")\n'
                    'mwu = so.stats.mann_whitney_u(group_a, group_b, alternative="two-sided")\n'
                    "print(welch, mwu)"
                ),
                "r": (
                    "library(statoxide)\n\n"
                    "welch <- so$stats$t_test_ind(group_a, group_b, equal_var = FALSE)\n"
                    "mwu <- so$stats$mann_whitney_u(group_a, group_b)\n"
                    "print(list(welch = welch, mwu = mwu))"
                ),
            },
        },
        {
            "id": "arima_forecast",
            "title": "ARIMA State-Space Forecast & Intervals",
            "category": "Time Series",
            "crates": ["so-tsa"],
            "description": (
                "Fits an exact Harvey-Gardner Kalman MLE ARIMA(p, d, q) model and generates "
                "multi-step point forecasts with symmetric Gaussian prediction intervals."
            ),
            "default_params": {
                "series": [
                    100.0, 101.4, 102.9, 103.8, 105.5, 106.7, 108.1, 109.0, 110.8, 112.1,
                    113.0, 114.6, 115.9, 117.2, 118.4, 120.1, 121.3, 122.5, 124.2, 125.6,
                    126.9, 128.1, 129.8, 131.0, 132.4, 133.9, 135.1, 136.8, 138.2, 139.5,
                    141.1, 142.3, 143.8, 145.2, 146.7, 148.0,
                ],
                "p": 1,
                "d": 1,
                "q": 0,
                "steps": 6,
                "alpha": 0.05,
            },
            "precomputed": {
                "ok": True,
                "demo": "arima_forecast",
                "version": version,
                "title": "ARIMA State-Space Forecast & Intervals",
                "crates": ["so-tsa"],
                "result": {
                    "order": [1, 1, 0],
                    "n_obs": 35,
                    "converged": True,
                    "log_likelihood": -44.18,
                    "aic": 92.36,
                    "aicc": 92.74,
                    "bic": 95.47,
                    "sigma2": 0.724,
                    "constant": None,
                    "ar_coefs": [0.918],
                    "ma_coefs": [],
                    "forecast_mean": [149.19, 150.29, 151.30, 152.22, 153.07, 153.85],
                    "forecast_se": [0.851, 1.842, 2.918, 4.041, 5.192, 6.357],
                    "forecast_lower": [147.52, 146.68, 145.58, 144.30, 142.89, 141.39],
                    "forecast_upper": [150.86, 153.90, 157.02, 160.14, 163.25, 166.31],
                    "alpha": 0.05,
                },
            },
            "code": {
                "rust": (
                    "use so_tsa::{ArimaConfig, ArimaModel, ArimaOrder, SeasonalOrder};\n\n"
                    "let fit = ArimaModel::fit(\n"
                    "    &series, ArimaOrder::new(1, 1, 0), SeasonalOrder::none(), None, &ArimaConfig::default()\n"
                    ")?;\n"
                    "let fc = fit.forecast(6, None, 0.05)?;\n"
                    'println!("AIC = {:.2}, forecast = {:?}", fit.aic, fc.mean);'
                ),
                "python": (
                    "import statoxide as so\n\n"
                    "fit = so.tsa.arima_fit(series, order=(1, 1, 0))\n"
                    "fc = fit.forecast(steps=6, alpha=0.05)\n"
                    "print(fc)"
                ),
                "r": (
                    "library(statoxide)\n\n"
                    "fit <- so$tsa$arima_fit(series, p = 1L, d = 1L, q = 0L)\n"
                    "fc <- so$tsa$arima_forecast(fit, steps = 6L, alpha = 0.05)\n"
                    "print(fc)"
                ),
            },
        },
        {
            "id": "kaplan_meier_and_cox",
            "title": "Kaplan-Meier Curves & Cox PH Hazard Ratios",
            "category": "Survival Analysis",
            "crates": ["so-survival", "so-linalg"],
            "description": (
                "Estimates arm-stratified Kaplan-Meier survival curves, RMST, two-sample "
                "Log-Rank test, and Efron-tied multivariable Cox Proportional Hazards ratios."
            ),
            "default_params": {
                "durations": [
                    2.0, 3.5, 4.0, 5.5, 6.0, 7.2, 8.0, 9.5, 11.0, 12.5,
                    4.5, 6.5, 8.5, 10.0, 11.5, 13.0, 14.5, 16.0, 18.0, 20.0,
                ],
                "events": [
                    True, True, True, False, True, True, True, False, True, False,
                    True, False, True, True, False, True, True, False, True, False,
                ],
                "treatment": [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                ],
                "age": [
                    68.0, 71.0, 64.0, 59.0, 73.0, 66.0, 62.0, 57.0, 65.0, 55.0,
                    67.0, 60.0, 70.0, 63.0, 58.0, 69.0, 61.0, 54.0, 64.0, 52.0,
                ],
                "tau": 12.0,
                "alpha": 0.05,
            },
            "precomputed": {
                "ok": True,
                "demo": "kaplan_meier_and_cox",
                "version": version,
                "title": "Kaplan-Meier Curves & Cox PH Hazard Ratios",
                "crates": ["so-survival", "so-linalg"],
                "result": {
                    "km_control": {
                        "n_obs": 10,
                        "total_events": 7.0,
                        "median_survival": 7.2,
                        "rmst_tau": 12.0,
                        "rmst_estimate": 7.31,
                        "rmst_se": 1.18,
                    },
                    "km_treatment": {
                        "n_obs": 10,
                        "total_events": 6.0,
                        "median_survival": 14.5,
                        "rmst_tau": 12.0,
                        "rmst_estimate": 10.42,
                        "rmst_se": 0.86,
                    },
                    "logrank_chi2": 4.92,
                    "logrank_p_value": 0.0265,
                    "cox_concordance": 0.848,
                    "cox_log_partial_likelihood": -20.14,
                    "cox_lr_stat": 14.22,
                    "cox_lr_p_value": 0.00081,
                    "cox_coefficients": [
                        {
                            "term": "treatment",
                            "coef": -1.782,
                            "hazard_ratio": 0.168,
                            "std_error": 0.724,
                            "z_value": -2.46,
                            "p_value": 0.0138,
                            "hr_ci_lower": 0.041,
                            "hr_ci_upper": 0.696,
                        },
                        {
                            "term": "age",
                            "coef": 0.214,
                            "hazard_ratio": 1.239,
                            "std_error": 0.081,
                            "z_value": 2.64,
                            "p_value": 0.0083,
                            "hr_ci_lower": 1.057,
                            "hr_ci_upper": 1.452,
                        },
                    ],
                },
            },
            "code": {
                "rust": (
                    "use so_linalg::Mat;\n"
                    "use so_survival::{CoxConfig, CoxPhModel, KaplanMeier, logrank_test};\n\n"
                    "let km = KaplanMeier::fit(&durations, &events, None, 0.05)?;\n"
                    "let x = Mat::from_fn(n, 2, |i, j| if j == 0 { treatment[i] } else { age[i] });\n"
                    "let cox = CoxPhModel::fit(x.as_ref(), &durations, &events, &CoxConfig::default())?;\n"
                    'println!("Concordance = {:.3}, HRs = {:?}", cox.concordance, cox.hazard_ratios);'
                ),
                "python": (
                    "import numpy as np, statoxide as so\n\n"
                    "km = so.survival.kaplan_meier(durations, events)\n"
                    "cox = so.survival.cox_ph(np.column_stack([treatment, age]), durations, events)\n"
                    "print(km.median_survival, cox.hazard_ratios)"
                ),
                "r": (
                    "library(statoxide)\n\n"
                    "km <- so$survival$kaplan_meier(durations, events)\n"
                    "cox <- so$survival$cox_ph(cbind(treatment, age), durations, events)\n"
                    "print(cox$hazard_ratios)"
                ),
            },
        },
        {
            "id": "bayes_nuts_demo",
            "title": "Bayesian Linear Regression via Dynamic NUTS",
            "category": "Bayesian Inference",
            "crates": ["so-bayes", "so-linalg"],
            "description": (
                "Samples a Bayesian linear-Gaussian regression with fused so-autodiff gradients "
                "and dynamic multinomial NUTS, returning R-hat, Bulk/Tail ESS, PSIS-LOO, and WAIC."
            ),
            "default_params": {
                "x": [-2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4],
                "y": [-2.9, -2.0, -1.3, -0.3, 0.2, 1.1, 1.9, 2.5, 3.4, 4.3, 5.1, 5.8],
                "n_chains": 2,
                "n_warmup": 120,
                "n_draws": 150,
                "seed": 42,
            },
            "precomputed": {
                "ok": True,
                "demo": "bayes_nuts_demo",
                "version": version,
                "title": "Bayesian Linear Regression via Dynamic NUTS",
                "crates": ["so-bayes", "so-linalg"],
                "result": {
                    "n_chains": 2,
                    "n_warmup": 120,
                    "n_draws": 150,
                    "n_divergences": 0,
                    "bfmi": [1.04, 0.98],
                    "elpd_loo": -1.62,
                    "looic": 3.24,
                    "p_loo": 2.38,
                    "waic": 2.95,
                    "hdi_prob": 0.94,
                    "params": [
                        {
                            "name": "intercept",
                            "mean": 1.091,
                            "sd": 0.072,
                            "hdi_low": 0.958,
                            "hdi_high": 1.229,
                            "ess_bulk": 265.4,
                            "ess_tail": 218.0,
                            "r_hat": 1.003,
                        },
                        {
                            "name": "beta[0]",
                            "mean": 1.994,
                            "sd": 0.052,
                            "hdi_low": 1.894,
                            "hdi_high": 2.092,
                            "ess_bulk": 281.2,
                            "ess_tail": 234.5,
                            "r_hat": 1.001,
                        },
                        {
                            "name": "sigma",
                            "mean": 0.236,
                            "sd": 0.061,
                            "hdi_low": 0.141,
                            "hdi_high": 0.352,
                            "ess_bulk": 204.7,
                            "ess_tail": 187.1,
                            "r_hat": 1.006,
                        },
                    ],
                },
            },
            "code": {
                "rust": (
                    "use so_bayes::{BayesLinearConfig, NutsConfig, bayesian_linear_regression};\n"
                    "use so_linalg::Mat;\n\n"
                    "let x_mat = Mat::from_fn(x.len(), 1, |i, _| x[i]);\n"
                    "let cfg = BayesLinearConfig {\n"
                    "    nuts: NutsConfig { n_chains: 2, n_warmup: 120, n_draws: 150, seed: 42, ..NutsConfig::default() },\n"
                    "    ..BayesLinearConfig::default()\n"
                    "};\n"
                    "let res = bayesian_linear_regression(x_mat.as_ref(), &y, &cfg)?;\n"
                    'println!("ELPD-LOO = {:.2}, divergences = {}", res.loo.elpd_loo, res.summary.n_divergences);'
                ),
                "python": (
                    "import numpy as np, statoxide as so\n\n"
                    "res = so.bayes.bayesian_linear_regression(np.asarray(x)[:, None], y, n_chains=2, n_draws=150, seed=42)\n"
                    "print(res.summary, res.loo)"
                ),
                "r": (
                    "library(statoxide)\n\n"
                    "res <- so$bayes$bayesian_linear_regression(matrix(x, ncol = 1), y, n_chains = 2L, n_draws = 150L, seed = 42L)\n"
                    "print(res$summary)"
                ),
            },
        },
        {
            "id": "delong_roc",
            "title": "DeLong ROC Curve, Exact AUC CI & Youden Cutoff",
            "category": "Diagnostics & Classification",
            "crates": ["so-stats"],
            "description": (
                "Computes an empirical ROC curve, O(N log N) tie-exact Sun-Xu DeLong AUC variance "
                "and confidence interval, and optimal Youden's J diagnostic threshold."
            ),
            "default_params": {
                "labels": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                "scores": [
                    0.08, 0.14, 0.19, 0.22, 0.27, 0.31, 0.35, 0.39, 0.44, 0.51, 0.56, 0.63,
                    0.42, 0.55, 0.61, 0.66, 0.72, 0.77, 0.81, 0.85, 0.88, 0.91, 0.95, 0.98,
                ],
                "alpha": 0.05,
            },
            "precomputed": {
                "ok": True,
                "demo": "delong_roc",
                "version": version,
                "title": "DeLong ROC Curve, Exact AUC CI & Youden Cutoff",
                "crates": ["so-stats"],
                "result": {
                    "auc": 0.9514,
                    "std_error": 0.0419,
                    "variance": 0.001755,
                    "ci_lower": 0.8693,
                    "ci_upper": 1.0,
                    "ci_level": 0.95,
                    "n_pos": 12,
                    "n_neg": 12,
                    "youden_cutoff": {
                        "threshold": 0.585,
                        "sensitivity": 0.8333,
                        "specificity": 0.9167,
                        "ppv": 0.9091,
                        "npv": 0.8462,
                        "youden_j": 0.75,
                    },
                },
            },
            "code": {
                "rust": (
                    "use so_stats::{AucCiMethod, CutoffCriterion, RocDirection, delong_roc_ci, optimal_roc_cutoff};\n\n"
                    "let ci = delong_roc_ci(&labels, &scores, RocDirection::ControlsLtCases, AucCiMethod::DeLong, 0.05)?;\n"
                    "let cut = optimal_roc_cutoff(&labels, &scores, RocDirection::ControlsLtCases, CutoffCriterion::Youden)?;\n"
                    'println!("AUC = {:.4} [{:.4}, {:.4}], Youden J = {:.3}", ci.auc, ci.conf_int.lower, ci.conf_int.upper, cut.score);'
                ),
                "python": (
                    "import statoxide as so\n\n"
                    "ci = so.stats.delong_roc_ci(labels, scores, alpha=0.05)\n"
                    'cut = so.stats.optimal_roc_cutoff(labels, scores, criterion="youden")\n'
                    "print(ci, cut)"
                ),
                "r": (
                    "library(statoxide)\n\n"
                    "ci <- so$stats$delong_roc_ci(labels, scores, alpha = 0.05)\n"
                    'cut <- so$stats$optimal_roc_cutoff(labels, scores, criterion = "youden")\n'
                    "print(list(ci = ci, cut = cut))"
                ),
            },
        },
        {
            "id": "so_r2_audit_preview",
            "title": "Static R-Code Hotspot & Hardening Audit Preview",
            "category": "R-to-Rust Compiler Preview",
            "crates": ["so-wasm"],
            "description": (
                "Statically inspects R estimator source for loop depth, optimization/resampling "
                "hotspots, so-autodiff eligibility, and numerical hardening rewrites (zero Rscript required)."
            ),
            "default_params": {
                "r_code": default_r_snippet,
            },
            "precomputed": {
                "ok": True,
                "demo": "so_r2_audit_preview",
                "version": version,
                "title": "Static R-Code Hotspot & Hardening Audit Preview",
                "crates": ["so-wasm"],
                "result": {
                    "total_lines": 20,
                    "function_count": 2,
                    "total_hardening_opportunities": 2,
                    "recommended_cli": "so-r2 audit estimator.R --json && so-r2 translate estimator.R --trace trace.json --ad auto",
                    "functions": [
                        {
                            "name": "fit_ridge_logit",
                            "line_count": 12,
                            "max_loop_depth": 0,
                            "hotspot_class": "numerical_optim",
                            "ad_eligibility": "HyperDual (exact 2nd-order Hessian) + ReverseGraph gradient",
                            "estimated_speedup_band": "20x–150x (analytical so-autodiff + zero-alloc L-BFGS)",
                            "hardening_suggestions": [
                                "Rewrite log(1 + exp(eta)) -> so_special::softplus(eta) for overflow-safe logistic loss.",
                                "Rewrite 1 / (1 + exp(-eta)) -> so_special::expit(eta) for full tail precision.",
                            ],
                            "unsupported_constructs": [],
                        },
                        {
                            "name": "bootstrap_means",
                            "line_count": 8,
                            "max_loop_depth": 1,
                            "hotspot_class": "resampling_apply",
                            "ad_eligibility": "NotApplicable (non-optimization kernel)",
                            "estimated_speedup_band": "10x–60x (Rayon parallel streams via SoRng::split_streams)",
                            "hardening_suggestions": [],
                            "unsupported_constructs": [],
                        },
                    ],
                },
            },
            "code": {
                "rust": (
                    "# Install and audit any R estimator or package directory locally:\n"
                    "so-r2 audit path/to/estimator.R --json\n"
                    "so-r2 translate path/to/estimator.R --trace trace.json --ad auto\n"
                    "so-r2 scaffold-rpkg ./out-pkg --emit-savvy"
                ),
                "python": (
                    "import json, subprocess\n\n"
                    'out = subprocess.check_output(["so-r2", "audit", "estimator.R", "--json"], text=True)\n'
                    "print(json.loads(out))"
                ),
                "r": (
                    "# Trace and lower an R estimator into a savvy-backed Rust R package:\n"
                    'system2("so-r2", c("audit", "R/estimator.R", "--json"))\n'
                    'system2("so-r2", c("scaffold-rpkg", "fastpkg", "--emit-savvy"))'
                ),
            },
        },
    ]


def render_playground_content(version: str) -> tuple[str, list[tuple[int, str, str]], str]:
    """Render the interactive browser WASM Playground page with offline fallback."""
    demos = _playground_demo_specs(version)
    demos_json = json.dumps(demos, ensure_ascii=False).replace("</", "<\\/")

    selector_buttons: list[str] = []
    for idx, demo in enumerate(demos):
        active_cls = " is-active" if idx == 0 else ""
        pressed = "true" if idx == 0 else "false"
        crates_html = "".join(
            f'<span class="pg-crate-tag">{html.escape(c)}</span>' for c in demo["crates"]
        )
        selector_buttons.append(
            f'<button type="button" class="pg-demo-btn{active_cls}" '
            f'data-demo-id="{html.escape(demo["id"], quote=True)}" aria-pressed="{pressed}">'
            f'<span class="pg-demo-cat">{html.escape(demo["category"])}</span>'
            f'<span class="pg-demo-title">{html.escape(demo["title"])}</span>'
            f'<span class="pg-demo-crates">{crates_html}</span>'
            "</button>"
        )

    first = demos[0]
    first_params_pretty = html.escape(json.dumps(first["default_params"], indent=2))
    first_out_pretty = html.escape(json.dumps(first["precomputed"], indent=2))

    toc: list[tuple[int, str, str]] = [
        (2, "select-demo", "1. Select Demo"),
        (2, "parameters-and-output", "2. Parameters & Output"),
        (2, "code-snippets", "3. Rust / Python / R Code"),
        (2, "build-live-wasm", "4. Enable Live WASM"),
    ]

    body = f"""
<header class="pg-header">
  <div class="pg-title-row">
    <h1>Interactive StatOxide WASM Playground</h1>
    <div class="pg-status-pills">
      <span id="pg-engine-badge" class="pg-badge pg-badge-offline">Offline Precomputed Preview</span>
      <span id="pg-timing-badge" class="pg-badge pg-badge-neutral">ready</span>
    </div>
  </div>
  <p class="pg-lead">
    Explore eight end-to-end statistical workflows powered by <code>crates/so-wasm</code>
    (pure Rust, <code>#![forbid(unsafe_code)]</code>, zero Node.js, zero external CDN).
    When <code>assets/wasm/so_wasm.js</code> and <code>so_wasm_bg.wasm</code> are present,
    every edit executes live in your browser; otherwise, deterministic precomputed outputs
    and copyable Rust, Python, and R snippets work completely offline.
  </p>
</header>

<section id="select-demo" class="pg-section">
  <h2>1. Select Demo</h2>
  <div class="pg-demo-grid" id="pg-demo-grid" role="group" aria-label="Choose a StatOxide demo">
    {''.join(selector_buttons)}
  </div>
</section>

<section id="parameters-and-output" class="pg-section">
  <h2>2. Parameters &amp; Output</h2>
  <div class="pg-active-meta">
    <div>
      <strong id="pg-active-title">{html.escape(first["title"])}</strong>
      <p id="pg-active-desc">{html.escape(first["description"])}</p>
    </div>
  </div>

  <div id="pg-notice" class="pg-notice" hidden></div>

  <div class="pg-workbench">
    <div class="pg-panel">
      <div class="pg-panel-head">
        <label for="pg-params" class="pg-panel-title">JSON Parameters</label>
        <div class="pg-actions">
          <button type="button" class="pg-btn pg-btn-secondary" id="pg-format">Format JSON</button>
          <button type="button" class="pg-btn pg-btn-secondary" id="pg-reset">Reset</button>
          <button type="button" class="pg-btn pg-btn-primary" id="pg-run">Run Demo</button>
        </div>
      </div>
      <textarea id="pg-params" class="pg-textarea" spellcheck="false" rows="16">{first_params_pretty}</textarea>
    </div>

    <div class="pg-panel">
      <div class="pg-panel-head">
        <span class="pg-panel-title">Structured JSON Output</span>
        <div class="pg-actions">
          <button type="button" class="copy-btn pg-copy-inline" data-copy-target="pg-output">Copy JSON</button>
        </div>
      </div>
      <div id="pg-kpis" class="pg-kpi-row" aria-live="polite"></div>
      <pre class="pg-output-pre"><code id="pg-output">{first_out_pretty}</code></pre>
    </div>
  </div>
</section>

<section id="code-snippets" class="pg-section">
  <h2>3. Rust / Python / R Code</h2>
  <div class="pg-code-card" data-pg-code-tabs>
    <div class="pg-code-head">
      <div class="pg-code-tabs" role="tablist" aria-label="Code language">
        <button type="button" class="pg-code-tab is-active" role="tab" aria-selected="true" data-lang="rust">Rust</button>
        <button type="button" class="pg-code-tab" role="tab" aria-selected="false" data-lang="python">Python</button>
        <button type="button" class="pg-code-tab" role="tab" aria-selected="false" data-lang="r">R</button>
      </div>
      <button type="button" class="copy-btn pg-copy-inline" data-copy-target="pg-code-body">Copy Code</button>
    </div>
    <pre class="pg-code-pre"><code id="pg-code-body">{html.escape(first["code"]["rust"])}</code></pre>
  </div>
</section>

<section id="build-live-wasm" class="pg-section">
  <h2>4. Enable Live Client-Side WebAssembly</h2>
  <p>
    Native workspace builds require zero WebAssembly tooling. To compile <code>crates/so-wasm</code>
    into <code>assets/wasm/so_wasm.js</code> + <code>so_wasm_bg.wasm</code> and unlock live
    in-browser parameter editing:
  </p>
  <div class="code-wrap">
    <div class="code-bar"><span>bash</span><button type="button" class="copy-btn">Copy</button></div>
    <pre><code>rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli
python tools/build_wasm_playground.py --build-docs</code></pre>
  </div>
</section>

<script id="pg-demos-data" type="application/json">{demos_json}</script>
<script type="module" src="../assets/playground.js"></script>
"""

    plain = (
        "StatOxide Interactive WASM Playground so-wasm browser WebAssembly demos "
        "ols_formula HC3 glm_logit odds ratios deviance welch_t_and_mann_whitney "
        "arima_forecast kaplan_meier_and_cox bayes_nuts_demo NUTS PSIS-LOO WAIC "
        "delong_roc AUC Youden so_r2_audit_preview Rust Python R offline fallback"
    )
    return body, toc, plain


def render_shell(
    page: DocPage,
    body_html: str,
    toc: list[tuple[int, str, str]],
    nav_groups: list[NavGroup],
) -> str:
    """Wrap rendered page content in the responsive StatOxide landing or documentation layout."""
    css_href = rel_url(page.out_rel, "assets/style.css")
    js_src = rel_url(page.out_rel, "assets/site.js")
    search_url = rel_url(page.out_rel, "search-index.json")
    home_href = rel_url(page.out_rel, "index.html")
    logo_light = rel_url(page.out_rel, "assets/brand/statoxide.svg")
    logo_dark = rel_url(page.out_rel, "assets/brand/statoxide-dark.svg")
    favicon = rel_url(page.out_rel, "assets/brand/so.svg")
    root_prefix = rel_url(page.out_rel, "index.html")
    root_dir = posixpath.dirname(root_prefix)
    site_root_rel = f"{root_dir}/" if root_dir and root_dir != "." else ""

    page_title = (
        page.title if page.is_home else f"{page.title} — StatOxide Docs"
    )
    page_desc = (
        "StatOxide: Pure-Rust statistical computing with composable three-paradigm inference, "
        "zero-copy Python and R surfaces, standalone so-autodiff, and the so-r2 compiler."
    )
    canonical_url = f"{SITE_URL}/" if page.is_home else f"{SITE_URL}/{page.out_rel}"
    og_image_url = f"{SITE_URL}/assets/brand/social-preview.png"

    head_html = f"""<!DOCTYPE html>
<html lang="en" data-theme="auto">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(page_title)}</title>
  <meta name="description" content="{html.escape(page_desc, quote=True)}">
  <link rel="canonical" href="{html.escape(canonical_url, quote=True)}">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="StatOxide">
  <meta property="og:title" content="{html.escape(page_title, quote=True)}">
  <meta property="og:description" content="{html.escape(page_desc, quote=True)}">
  <meta property="og:url" content="{html.escape(canonical_url, quote=True)}">
  <meta property="og:image" content="{html.escape(og_image_url, quote=True)}">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="{html.escape(page_title, quote=True)}">
  <meta name="twitter:description" content="{html.escape(page_desc, quote=True)}">
  <meta name="twitter:image" content="{html.escape(og_image_url, quote=True)}">
  <link rel="icon" type="image/svg+xml" href="{html.escape(favicon, quote=True)}">
  <link rel="stylesheet" href="{html.escape(css_href, quote=True)}">
  <script>
    (function() {{
      var t = localStorage.getItem("so-theme");
      if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
    }})();
  </script>
</head>"""

    if page.is_home:
        return f"""{head_html}
<body class="landing-page" data-search-index="{html.escape(search_url, quote=True)}" data-site-root="{html.escape(site_root_rel, quote=True)}">
  <header class="topbar topbar-landing">
    <div class="landing-nav-inner">
      <div class="topbar-left">
        <button type="button" class="menu-btn landing-menu-btn" id="landing-menu-toggle" aria-label="Toggle navigation" aria-expanded="false" aria-controls="landing-mobile-nav">&#9776;</button>
        <a class="brand" href="{html.escape(home_href, quote=True)}" aria-label="StatOxide Home">
          <img src="{html.escape(logo_light, quote=True)}" alt="StatOxide" class="logo-light" height="27">
          <img src="{html.escape(logo_dark, quote=True)}" alt="StatOxide" class="logo-dark" height="27">
        </a>
      </div>
      <nav class="landing-nav" aria-label="Primary navigation">
        <a href="playground/index.html">Playground</a>
        <a href="docs/user-guide/index.html">Docs</a>
        <a href="docs/BENCHMARKS.html">Benchmarks</a>
        <a href="docs/verification/composable-inference-and-resampling.html">Inference</a>
        <a href="docs/verification/index.html">Verification</a>
        <a href="crates/so-autodiff/index.html">so-autodiff</a>
        <a href="crates/so-r2/index.html">so-r2</a>
        <a href="docs/developer/architecture/overview.html">Architecture</a>
      </nav>
      <div class="topbar-right landing-topbar-right">
        <div class="search-wrap landing-search-wrap">
          <input type="search" id="site-search" placeholder="Search (/)" autocomplete="off" aria-label="Search documentation">
          <div id="search-results" class="search-results landing-search-results" hidden></div>
        </div>
        <a class="top-link landing-ext-link" href="https://github.com/EthanNOV56/StatOxide" target="_blank" rel="noopener noreferrer">GitHub</a>
        <a class="top-link landing-ext-link" href="https://docs.rs/statoxide" target="_blank" rel="noopener noreferrer">docs.rs</a>
        <button type="button" class="theme-btn" id="theme-toggle" aria-label="Toggle light or dark theme">Theme</button>
      </div>
    </div>
    <nav class="landing-mobile-nav" id="landing-mobile-nav" aria-label="Mobile navigation" hidden>
      <a href="playground/index.html">Playground</a>
      <a href="docs/user-guide/index.html">Docs</a>
      <a href="docs/BENCHMARKS.html">Benchmarks</a>
      <a href="docs/verification/composable-inference-and-resampling.html">Inference</a>
      <a href="docs/verification/index.html">Verification</a>
      <a href="crates/so-autodiff/index.html">so-autodiff</a>
      <a href="crates/so-r2/index.html">so-r2</a>
      <a href="docs/developer/architecture/overview.html">Architecture</a>
      <div class="landing-mobile-ext">
        <a href="https://github.com/EthanNOV56/StatOxide" target="_blank" rel="noopener noreferrer">GitHub</a>
        <a href="https://docs.rs/statoxide" target="_blank" rel="noopener noreferrer">docs.rs</a>
      </div>
    </nav>
  </header>

  <main class="landing-main">
    {body_html}
  </main>
  <script src="{html.escape(js_src, quote=True)}" defer></script>
</body>
</html>
"""

    nav_chunks: list[str] = []
    for grp in nav_groups:
        open_attr = " open" if any(
            out == page.out_rel for _, out in grp.items
        ) or grp.title in ("Start Here", "Verification Corpus (V1–V18)", "Surfaces & Standalone Crates") else ""
        links_html: list[str] = []
        for lbl, out in grp.items:
            href = rel_url(page.out_rel, out)
            active = ' class="active" aria-current="page"' if out == page.out_rel else ""
            links_html.append(
                f'<li><a href="{html.escape(href, quote=True)}"{active}>'
                f"{html.escape(lbl)}</a></li>"
            )
        nav_chunks.append(
            f'<details class="nav-group"{open_attr}>'
            f"<summary>{html.escape(grp.title)}</summary>"
            f"<ul>{''.join(links_html)}</ul>"
            "</details>"
        )

    toc_html = ""
    if toc:
        toc_items = "".join(
            f'<li class="toc-l{lvl}"><a href="#{slug}">{html.escape(text)}</a></li>'
            for lvl, slug, text in toc
        )
        toc_html = (
            '<aside class="toc" aria-label="On this page">'
            '<div class="toc-title">On this page</div>'
            f"<ul>{toc_items}</ul>"
            "</aside>"
        )

    breadcrumb = (
        '<nav class="breadcrumb" aria-label="Breadcrumb">'
        f'<a href="{html.escape(home_href, quote=True)}">Home</a>'
        f"<span>/</span><span>{html.escape(page.section)}</span>"
        "</nav>"
    )

    return f"""{head_html}
<body data-search-index="{html.escape(search_url, quote=True)}" data-site-root="{html.escape(site_root_rel, quote=True)}">
  <header class="topbar">
    <div class="topbar-left">
      <button type="button" class="menu-btn" id="menu-toggle" aria-label="Toggle navigation">&#9776;</button>
      <a class="brand" href="{html.escape(home_href, quote=True)}" aria-label="StatOxide Home">
        <img src="{html.escape(logo_light, quote=True)}" alt="StatOxide" class="logo-light" height="28">
        <img src="{html.escape(logo_dark, quote=True)}" alt="StatOxide" class="logo-dark" height="28">
      </a>
    </div>
    <div class="search-wrap">
      <input type="search" id="site-search" placeholder="Search docs... (press /)" autocomplete="off" aria-label="Search documentation">
      <div id="search-results" class="search-results" hidden></div>
    </div>
    <div class="topbar-right">
      <a class="top-link" href="https://github.com/EthanNOV56/StatOxide" target="_blank" rel="noopener noreferrer">GitHub</a>
      <a class="top-link" href="https://docs.rs/statoxide" target="_blank" rel="noopener noreferrer">docs.rs</a>
      <button type="button" class="theme-btn" id="theme-toggle" aria-label="Toggle light or dark theme">Theme</button>
    </div>
  </header>

  <div class="layout">
    <nav class="sidebar" id="sidebar" aria-label="Documentation navigation">
      {''.join(nav_chunks)}
    </nav>
    <main class="content">
      {breadcrumb}
      <article class="prose">
        {body_html}
      </article>
      <footer class="site-footer">
        <span>StatOxide &bull; MIT OR Apache-2.0 &bull; <a href="{SITE_URL}" target="_blank" rel="noopener noreferrer">statoxide.ethannov56.dev</a></span>
        <span><a href="{html.escape(rel_url(page.out_rel, 'docs/verification/index.html'), quote=True)}">Verification Corpus</a> &bull; <a href="{html.escape(rel_url(page.out_rel, 'changelog.html'), quote=True)}">Changelog</a></span>
      </footer>
    </main>
    {toc_html}
  </div>
  <script src="{html.escape(js_src, quote=True)}" defer></script>
</body>
</html>
"""


SITE_CSS = """\
:root {
  --bg: #ffffff;
  --bg-subtle: #f6f8fb;
  --bg-elevated: #ffffff;
  --bg-code: #f3f6fa;
  --border: #dfe5ee;
  --border-strong: #c7d2e2;
  --text: #102c4c;
  --text-muted: #4a607a;
  --accent: #ff572b;
  --accent-hover: #e5471c;
  --accent-soft: rgba(255, 87, 43, 0.10);
  --accent-glow: rgba(255, 87, 43, 0.18);
  --navy-glow: rgba(16, 44, 76, 0.08);
  --topbar-glass: rgba(255, 255, 255, 0.86);
  --grid-line: rgba(16, 44, 76, 0.055);
  --tier-surface-bg: rgba(255, 87, 43, 0.055);
  --tier-domain-bg: rgba(15, 76, 129, 0.048);
  --tier-kernel-bg: rgba(16, 44, 76, 0.04);
  --link: #0f4c81;
  --link-hover: #ff572b;
  --tok-kw: #9b2c2c;
  --tok-ty: #1a5678;
  --tok-str: #1f6f43;
  --tok-num: #b45309;
  --tok-cm: #64748b;
  --shadow: 0 6px 20px rgba(16, 44, 76, 0.08);
  --shadow-lg: 0 18px 46px rgba(16, 44, 76, 0.10);
  --topbar-h: 58px;
  --landing-topbar-h: 64px;
  --sidebar-w: 272px;
  --toc-w: 224px;
}

@media (prefers-color-scheme: dark) {
  :root[data-theme="auto"] {
    --bg: #0b1320;
    --bg-subtle: #111b2e;
    --bg-elevated: #132036;
    --bg-code: #0f192b;
    --border: #23324d;
    --border-strong: #32476b;
    --text: #f3f7ff;
    --text-muted: #9eb0cb;
    --accent: #ff7048;
    --accent-hover: #ff8663;
    --accent-soft: rgba(255, 112, 72, 0.14);
    --accent-glow: rgba(255, 112, 72, 0.22);
    --navy-glow: rgba(125, 196, 255, 0.09);
    --topbar-glass: rgba(11, 19, 32, 0.84);
    --grid-line: rgba(125, 196, 255, 0.06);
    --tier-surface-bg: rgba(255, 112, 72, 0.08);
    --tier-domain-bg: rgba(125, 196, 255, 0.065);
    --tier-kernel-bg: rgba(148, 163, 184, 0.06);
    --link: #7dc4ff;
    --link-hover: #ff7048;
    --tok-kw: #ff8c6b;
    --tok-ty: #7dc4ff;
    --tok-str: #7ee2a8;
    --tok-num: #f6c177;
    --tok-cm: #7f92b0;
    --shadow: 0 8px 26px rgba(0, 0, 0, 0.45);
    --shadow-lg: 0 22px 54px rgba(0, 0, 0, 0.55);
  }
}

:root[data-theme="dark"] {
  --bg: #0b1320;
  --bg-subtle: #111b2e;
  --bg-elevated: #132036;
  --bg-code: #0f192b;
  --border: #23324d;
  --border-strong: #32476b;
  --text: #f3f7ff;
  --text-muted: #9eb0cb;
  --accent: #ff7048;
  --accent-hover: #ff8663;
  --accent-soft: rgba(255, 112, 72, 0.14);
  --accent-glow: rgba(255, 112, 72, 0.22);
  --navy-glow: rgba(125, 196, 255, 0.09);
  --topbar-glass: rgba(11, 19, 32, 0.84);
  --grid-line: rgba(125, 196, 255, 0.06);
  --tier-surface-bg: rgba(255, 112, 72, 0.08);
  --tier-domain-bg: rgba(125, 196, 255, 0.065);
  --tier-kernel-bg: rgba(148, 163, 184, 0.06);
  --link: #7dc4ff;
  --link-hover: #ff7048;
  --tok-kw: #ff8c6b;
  --tok-ty: #7dc4ff;
  --tok-str: #7ee2a8;
  --tok-num: #f6c177;
  --tok-cm: #7f92b0;
  --shadow: 0 8px 26px rgba(0, 0, 0, 0.45);
  --shadow-lg: 0 22px 54px rgba(0, 0, 0, 0.55);
}

.logo-dark { display: none; }
@media (prefers-color-scheme: dark) {
  :root[data-theme="auto"] .logo-light { display: none; }
  :root[data-theme="auto"] .logo-dark { display: inline-block; }
}
:root[data-theme="dark"] .logo-light { display: none; }
:root[data-theme="dark"] .logo-dark { display: inline-block; }

* { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: calc(var(--topbar-h) + 18px); }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif;
  font-size: 15.5px;
  line-height: 1.65;
  -webkit-font-smoothing: antialiased;
}

a { color: var(--link); text-decoration: none; }
a:hover { color: var(--link-hover); text-decoration: underline; }

.topbar {
  position: sticky;
  top: 0;
  z-index: 50;
  height: var(--topbar-h);
  background: var(--bg);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 0 1.25rem;
}
.topbar-left, .topbar-right { display: flex; align-items: center; gap: 0.85rem; }
.brand { display: flex; align-items: center; }
.menu-btn {
  display: none;
  background: transparent;
  border: 1px solid var(--border);
  color: var(--text);
  border-radius: 6px;
  padding: 0.3rem 0.55rem;
  cursor: pointer;
  font-size: 1rem;
}
.top-link { font-size: 0.9rem; font-weight: 500; color: var(--text-muted); }
.top-link:hover { color: var(--accent); text-decoration: none; }
.theme-btn {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  color: var(--text);
  border-radius: 6px;
  padding: 0.32rem 0.65rem;
  font-size: 0.84rem;
  font-weight: 500;
  cursor: pointer;
  transition: border-color 0.15s ease, color 0.15s ease;
}
.theme-btn:hover { border-color: var(--accent); color: var(--accent); }

.search-wrap { position: relative; flex: 1; max-width: 420px; }
#site-search {
  width: 100%;
  padding: 0.42rem 0.75rem;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  color: var(--text);
  font-size: 0.9rem;
}
#site-search:focus { outline: 2px solid var(--accent); outline-offset: 1px; }
.search-results {
  position: absolute;
  top: calc(100% + 6px);
  left: 0;
  right: 0;
  max-height: 380px;
  overflow-y: auto;
  background: var(--bg-elevated);
  border: 1px solid var(--border);
  border-radius: 10px;
  box-shadow: var(--shadow);
  z-index: 60;
}
.search-item {
  display: block;
  padding: 0.6rem 0.85rem;
  border-bottom: 1px solid var(--border);
  color: var(--text);
}
.search-item:last-child { border-bottom: none; }
.search-item:hover { background: var(--bg-subtle); text-decoration: none; }
.search-item-title { font-weight: 600; font-size: 0.92rem; }
.search-item-meta { font-size: 0.78rem; color: var(--text-muted); }

.layout {
  display: grid;
  grid-template-columns: var(--sidebar-w) minmax(0, 1fr) var(--toc-w);
  max-width: 1460px;
  margin: 0 auto;
}

.sidebar {
  position: sticky;
  top: var(--topbar-h);
  height: calc(100vh - var(--topbar-h));
  overflow-y: auto;
  border-right: 1px solid var(--border);
  padding: 1.1rem 0.9rem 2rem;
  background: var(--bg);
}
.nav-group { margin-bottom: 0.65rem; }
.nav-group summary {
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-muted);
  cursor: pointer;
  padding: 0.35rem 0.45rem;
  user-select: none;
}
.nav-group ul { list-style: none; margin: 0.2rem 0 0; padding: 0; }
.nav-group li a {
  display: block;
  padding: 0.3rem 0.6rem;
  border-radius: 6px;
  font-size: 0.88rem;
  color: var(--text);
}
.nav-group li a:hover { background: var(--bg-subtle); text-decoration: none; }
.nav-group li a.active {
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 600;
}

.content {
  min-width: 0;
  padding: 2rem 2.6rem 3rem;
  max-width: 920px;
}
.breadcrumb {
  display: flex;
  gap: 0.45rem;
  font-size: 0.83rem;
  color: var(--text-muted);
  margin-bottom: 1rem;
}

.prose h1 { font-size: 2rem; line-height: 1.2; margin: 0 0 1rem; letter-spacing: -0.02em; }
.prose h2 {
  font-size: 1.4rem;
  line-height: 1.3;
  margin: 2.1rem 0 0.8rem;
  padding-bottom: 0.3rem;
  border-bottom: 1px solid var(--border);
}
.prose h3 { font-size: 1.12rem; margin: 1.5rem 0 0.55rem; }
.prose h4 { font-size: 1rem; margin: 1.2rem 0 0.4rem; }
.anchor-link {
  margin-left: 0.4rem;
  opacity: 0;
  color: var(--text-muted);
  font-weight: 400;
  text-decoration: none;
}
.prose h1:hover .anchor-link,
.prose h2:hover .anchor-link,
.prose h3:hover .anchor-link,
.prose h4:hover .anchor-link { opacity: 0.8; }

.prose hr { border: 0; border-top: 1px solid var(--border); margin: 1.8rem 0; }
.prose ul, .prose ol { padding-left: 1.45rem; }
.prose li { margin: 0.3rem 0; }
.prose img { max-width: 100%; height: auto; }
.prose code, .landing-page code {
  font-family: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace;
  font-size: 0.86em;
  background: var(--bg-code);
  padding: 0.14em 0.38em;
  border-radius: 5px;
}
.code-wrap, .mermaid-wrap {
  margin: 1.15rem 0;
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
  background: var(--bg-code);
}
.code-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.35rem 0.8rem;
  font-size: 0.76rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-muted);
  border-bottom: 1px solid var(--border);
  background: var(--bg-subtle);
}
.copy-btn {
  background: transparent;
  border: 1px solid var(--border);
  color: var(--text-muted);
  border-radius: 6px;
  padding: 0.18rem 0.55rem;
  font-size: 0.76rem;
  font-weight: 600;
  cursor: pointer;
  transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
}
.copy-btn:hover { color: var(--accent); border-color: var(--accent); }
.copy-btn.copied { color: var(--accent); border-color: var(--accent); background: var(--accent-soft); }
.code-wrap pre, .mermaid-wrap pre {
  margin: 0;
  padding: 0.9rem 1rem;
  overflow-x: auto;
  font-size: 0.86rem;
  line-height: 1.5;
}
.code-wrap pre code, .mermaid-wrap pre code { background: transparent; padding: 0; }
.tok-kw { color: var(--tok-kw); font-weight: 600; }
.tok-ty { color: var(--tok-ty); }
.tok-str { color: var(--tok-str); }
.tok-num { color: var(--tok-num); }
.tok-cm { color: var(--tok-cm); font-style: italic; }

.math {
  font-family: "Cambria Math", "STIX Two Math", Georgia, serif;
  font-style: italic;
  padding: 0 0.15em;
}
.math-block {
  margin: 1rem 0;
  padding: 0.8rem 1rem;
  border-left: 3px solid var(--accent);
  background: var(--bg-subtle);
  overflow-x: auto;
  border-radius: 0 8px 8px 0;
}
.math-block code { background: transparent; padding: 0; }

.table-wrap { overflow-x: auto; margin: 1.15rem 0; border: 1px solid var(--border); border-radius: 10px; background: var(--bg-elevated); }
table { width: 100%; border-collapse: collapse; font-size: 0.89rem; }
th, td { padding: 0.62rem 0.82rem; border-bottom: 1px solid var(--border); vertical-align: top; text-align: left; }
thead th { background: var(--bg-subtle); font-weight: 600; }
tbody tr:last-child td { border-bottom: none; }
tbody tr:hover { background: var(--bg-subtle); }

blockquote {
  margin: 1.15rem 0;
  padding: 0.65rem 1rem;
  border-left: 3px solid var(--border);
  background: var(--bg-subtle);
  border-radius: 0 8px 8px 0;
}
.callout {
  margin: 1.25rem 0;
  padding: 0.85rem 1.05rem;
  border-left: 4px solid var(--link);
  background: var(--bg-subtle);
  border-radius: 0 10px 10px 0;
}
.callout-important { border-left-color: var(--accent); }
.callout-warning, .callout-caution { border-left-color: #d97706; }
.callout-tip { border-left-color: #15803d; }
.callout-title {
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--accent);
  margin-bottom: 0.35rem;
}
.callout-body > :first-child { margin-top: 0; }
.callout-body > :last-child { margin-bottom: 0; }

.toc {
  position: sticky;
  top: var(--topbar-h);
  height: calc(100vh - var(--topbar-h));
  overflow-y: auto;
  padding: 1.6rem 1rem 2rem;
  font-size: 0.82rem;
}
.toc-title {
  font-weight: 700;
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-muted);
  margin-bottom: 0.55rem;
}
.toc ul { list-style: none; padding: 0; margin: 0; border-left: 1px solid var(--border); }
.toc li a {
  display: block;
  padding: 0.24rem 0.65rem;
  color: var(--text-muted);
}
.toc li.toc-l3 a { padding-left: 1.2rem; font-size: 0.78rem; }
.toc li a:hover { color: var(--accent); text-decoration: none; }

.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.4rem;
  padding: 0.55rem 1.05rem;
  border-radius: 9px;
  font-size: 0.92rem;
  font-weight: 600;
  text-decoration: none;
  transition: transform 0.15s ease, border-color 0.15s ease, background 0.15s ease, box-shadow 0.15s ease;
}
.btn:hover { text-decoration: none; transform: translateY(-1px); }
.btn-lg { padding: 0.72rem 1.32rem; font-size: 0.95rem; border-radius: 10px; }
.btn-primary {
  background: var(--accent);
  color: #ffffff;
  border: 1px solid transparent;
  box-shadow: 0 6px 18px var(--accent-glow);
}
.btn-primary:hover { background: var(--accent-hover); color: #ffffff; }
.btn-secondary {
  background: var(--bg-elevated);
  color: var(--text);
  border: 1px solid var(--border-strong);
}
.btn-secondary:hover { border-color: var(--accent); color: var(--accent); }
.btn-ghost { color: var(--link); border: 1px solid transparent; }
.btn-ghost:hover { color: var(--accent); background: var(--accent-soft); }

.site-footer {
  margin-top: 3rem;
  padding-top: 1.1rem;
  border-top: 1px solid var(--border);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.75rem;
  font-size: 0.83rem;
  color: var(--text-muted);
}

/* ==========================================================================
   Full-Bleed Product Homepage (.landing-page)
   ========================================================================== */
.topbar-landing {
  height: auto;
  min-height: var(--landing-topbar-h);
  padding: 0;
  display: block;
  background: var(--topbar-glass);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
}
.landing-nav-inner {
  max-width: 1240px;
  margin: 0 auto;
  min-height: var(--landing-topbar-h);
  padding: 0 1.5rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.9rem;
}
.landing-nav {
  display: flex;
  align-items: center;
  gap: 0.15rem;
}
.landing-nav a {
  padding: 0.34rem 0.58rem;
  border-radius: 7px;
  font-size: 0.87rem;
  font-weight: 500;
  color: var(--text-muted);
  white-space: nowrap;
  transition: color 0.15s ease, background 0.15s ease;
}
.landing-nav a:hover {
  color: var(--text);
  background: var(--bg-subtle);
  text-decoration: none;
}
.landing-topbar-right { gap: 0.65rem; }
.landing-search-wrap {
  flex: 0 0 auto;
  width: 168px;
  max-width: 240px;
  transition: width 0.18s ease;
}
.landing-search-wrap:focus-within { width: 220px; }
.landing-search-wrap #site-search {
  padding: 0.36rem 0.68rem;
  font-size: 0.84rem;
}
.landing-search-results {
  left: auto;
  right: 0;
  width: min(360px, calc(100vw - 2rem));
}
.landing-mobile-nav {
  border-top: 1px solid var(--border);
  background: var(--bg);
  padding: 0.75rem 1.25rem 1rem;
  display: grid;
  gap: 0.2rem;
}
.landing-mobile-nav[hidden] { display: none; }
.landing-mobile-nav a {
  display: block;
  padding: 0.5rem 0.7rem;
  border-radius: 7px;
  font-size: 0.94rem;
  font-weight: 500;
  color: var(--text);
}
.landing-mobile-nav a:hover { background: var(--bg-subtle); color: var(--accent); text-decoration: none; }
.landing-mobile-ext {
  display: flex;
  gap: 0.75rem;
  margin-top: 0.45rem;
  padding-top: 0.6rem;
  border-top: 1px solid var(--border);
}

.lp-container {
  max-width: 1200px;
  margin: 0 auto;
  padding: 0 1.5rem;
}

/* Section 1: Hero */
.lp-hero {
  position: relative;
  overflow: clip;
  padding: 4.4rem 0 4.1rem;
}
.lp-hero-bg {
  position: absolute;
  inset: 0;
  pointer-events: none;
  background-image:
    radial-gradient(ellipse 68% 54% at 50% -6%, var(--accent-glow), transparent 72%),
    radial-gradient(ellipse 52% 46% at 84% 18%, var(--navy-glow), transparent 70%),
    linear-gradient(to right, var(--grid-line) 1px, transparent 1px),
    linear-gradient(to bottom, var(--grid-line) 1px, transparent 1px);
  background-size: 100% 100%, 100% 100%, 48px 48px, 48px 48px;
  mask-image: linear-gradient(to bottom, rgba(0, 0, 0, 0.92) 0%, rgba(0, 0, 0, 0.45) 75%, transparent 100%);
  -webkit-mask-image: linear-gradient(to bottom, rgba(0, 0, 0, 0.92) 0%, rgba(0, 0, 0, 0.45) 75%, transparent 100%);
}
.lp-hero-inner {
  position: relative;
  text-align: center;
}
.lp-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.55rem;
  padding: 0.36rem 0.95rem;
  border-radius: 999px;
  border: 1px solid var(--border-strong);
  background: var(--bg-elevated);
  color: var(--text);
  font-size: 0.8rem;
  font-weight: 600;
  box-shadow: var(--shadow);
  transition: border-color 0.15s ease, transform 0.15s ease;
}
.lp-badge:hover {
  border-color: var(--accent);
  color: var(--text);
  text-decoration: none;
  transform: translateY(-1px);
}
.lp-badge-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--accent);
  box-shadow: 0 0 0 4px var(--accent-soft);
  flex-shrink: 0;
}
.lp-badge-arrow { color: var(--accent); }
.lp-hero-title {
  font-size: clamp(2.25rem, 5vw, 3.85rem);
  line-height: 1.07;
  font-weight: 800;
  letter-spacing: -0.036em;
  max-width: 920px;
  margin: 1.45rem auto 0.9rem;
  color: var(--text);
}
.lp-accent-text {
  color: var(--accent);
  background: linear-gradient(115deg, var(--accent) 0%, #ff8552 100%);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
}
.lp-tagline {
  font-size: 1.18rem;
  font-weight: 650;
  letter-spacing: -0.012em;
  color: var(--text);
  margin: 0 0 0.75rem;
}
.lp-hero-sub {
  max-width: 720px;
  margin: 0 auto 2rem;
  font-size: 1.04rem;
  line-height: 1.65;
  color: var(--text-muted);
}
.lp-cta-row {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 0.72rem;
}

/* Install Bar */
.lp-install-shell {
  max-width: 740px;
  margin: 2.35rem auto 0;
  border: 1px solid var(--border-strong);
  border-radius: 13px;
  background: var(--bg-elevated);
  box-shadow: var(--shadow-lg);
  overflow: hidden;
  text-align: left;
}
.lp-install-tabs {
  display: flex;
  align-items: center;
  gap: 0.25rem;
  padding: 0.42rem 0.65rem 0;
  background: var(--bg-subtle);
  border-bottom: 1px solid var(--border);
}
.lp-tab {
  background: transparent;
  border: 0;
  border-bottom: 2px solid transparent;
  color: var(--text-muted);
  font-size: 0.84rem;
  font-weight: 600;
  padding: 0.45rem 0.82rem;
  cursor: pointer;
  transition: color 0.15s ease, border-color 0.15s ease;
}
.lp-tab:hover { color: var(--text); }
.lp-tab.is-active {
  color: var(--accent);
  border-bottom-color: var(--accent);
}
.lp-install-body { padding: 0.85rem 1rem; background: var(--bg-code); }
.lp-install-cmd-row {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  flex-wrap: wrap;
}
.lp-prompt {
  font-family: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace;
  color: var(--accent);
  font-weight: 700;
  user-select: none;
}
.lp-install-code {
  flex: 1;
  min-width: 200px;
  background: transparent !important;
  padding: 0.15rem 0 !important;
  font-size: 0.88rem !important;
  color: var(--text);
  overflow-x: auto;
  white-space: nowrap;
}
.lp-install-actions {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  margin-left: auto;
}
.lp-pkg-link {
  font-size: 0.77rem;
  font-weight: 600;
  padding: 0.2rem 0.55rem;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--bg-elevated);
  color: var(--text-muted);
}
.lp-pkg-link:hover {
  border-color: var(--accent);
  color: var(--accent);
  text-decoration: none;
}

/* Section 2: Metrics Strip */
.lp-metrics-band {
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  background: var(--bg-subtle);
  padding: 2rem 0;
}
.lp-metrics-grid {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 1rem;
}
.lp-metric {
  text-align: center;
  padding: 0.35rem 0.5rem;
  position: relative;
}
.lp-metric + .lp-metric::before {
  content: "";
  position: absolute;
  left: -0.5rem;
  top: 14%;
  bottom: 14%;
  width: 1px;
  background: var(--border);
}
.lp-metric-val {
  font-size: 1.85rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  font-variant-numeric: tabular-nums;
  line-height: 1.1;
  color: var(--accent);
}
.lp-metric-lbl {
  font-size: 0.84rem;
  font-weight: 650;
  color: var(--text);
  margin-top: 0.3rem;
}
.lp-metric-meta {
  font-size: 0.74rem;
  color: var(--text-muted);
  margin-top: 0.2rem;
}

/* Shared Section Rhythm */
.lp-section { padding: 4.5rem 0; }
.lp-section-tinted {
  background: var(--bg-subtle);
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
}
.lp-eyebrow {
  font-size: 0.76rem;
  font-weight: 750;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--accent);
  margin-bottom: 0.55rem;
}
.lp-section-head { max-width: 740px; margin-bottom: 2.3rem; }
.lp-section-head-row {
  max-width: none;
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 1rem;
}
.lp-section-title {
  font-size: clamp(1.6rem, 2.8vw, 2.15rem);
  line-height: 1.18;
  font-weight: 800;
  letter-spacing: -0.028em;
  margin: 0 0 0.65rem;
  color: var(--text);
}
.lp-section-lead {
  margin: 0;
  font-size: 1rem;
  line-height: 1.65;
  color: var(--text-muted);
}

/* Section 3: Interactive Code Showcase */
.lp-showcase-grid {
  display: grid;
  grid-template-columns: minmax(0, 0.92fr) minmax(0, 1.25fr);
  gap: 2.5rem;
  align-items: start;
}
.lp-feature-list {
  list-style: none;
  padding: 0;
  margin: 1.4rem 0 1.6rem;
  display: grid;
  gap: 0.9rem;
}
.lp-feature-list li {
  padding-left: 1rem;
  border-left: 2px solid var(--accent);
  font-size: 0.92rem;
  color: var(--text-muted);
}
.lp-feature-list li strong { color: var(--text); }
.lp-inline-links { display: flex; flex-wrap: wrap; gap: 1.25rem; align-items: center; }
.lp-arrow-link {
  font-size: 0.92rem;
  font-weight: 650;
  color: var(--accent);
  white-space: nowrap;
}
.lp-arrow-link:hover { color: var(--accent-hover); text-decoration: underline; }
.lp-arrow-muted { color: var(--link); }
.lp-arrow-muted:hover { color: var(--accent); }

.lp-code-window {
  border: 1px solid var(--border-strong);
  border-radius: 13px;
  overflow: hidden;
  background: var(--bg-code);
  box-shadow: var(--shadow-lg);
}
.lp-code-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.45rem 0.85rem;
  background: var(--bg-subtle);
  border-bottom: 1px solid var(--border);
}
.lp-code-tabs { display: flex; gap: 0.3rem; }
.lp-code-tab {
  background: transparent;
  border: 1px solid transparent;
  color: var(--text-muted);
  border-radius: 7px;
  padding: 0.3rem 0.72rem;
  font-size: 0.82rem;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}
.lp-code-tab:hover { color: var(--text); }
.lp-code-tab.is-active {
  background: var(--bg-elevated);
  border-color: var(--border-strong);
  color: var(--accent);
}
.lp-code-panel pre {
  margin: 0;
  padding: 1.1rem 1.2rem;
  overflow-x: auto;
  font-size: 0.835rem;
  line-height: 1.56;
}
.lp-code-panel pre code { background: transparent; padding: 0; }

/* Section 4: Four Core Engineering Pillars */
.lp-pillars-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1.25rem;
}
.lp-pillar-card {
  display: flex;
  flex-direction: column;
  padding: 1.55rem 1.6rem;
  border: 1px solid var(--border);
  border-radius: 14px;
  background: var(--bg-elevated);
  box-shadow: var(--shadow);
  transition: border-color 0.16s ease, transform 0.16s ease;
}
.lp-pillar-card:hover {
  border-color: var(--accent);
  transform: translateY(-2px);
}
.lp-pillar-icon {
  width: 42px;
  height: 42px;
  border-radius: 10px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: var(--accent-soft);
  color: var(--accent);
  margin-bottom: 1rem;
}
.lp-pillar-card h3 {
  margin: 0 0 0.55rem;
  font-size: 1.12rem;
  line-height: 1.3;
  letter-spacing: -0.015em;
  color: var(--text);
}
.lp-pillar-card p {
  margin: 0 0 1.05rem;
  font-size: 0.91rem;
  line-height: 1.62;
  color: var(--text-muted);
  flex: 1;
}
.lp-pillar-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 0.42rem;
  margin-bottom: 1rem;
}
.lp-pillar-tags span {
  font-size: 0.74rem;
  font-weight: 600;
  padding: 0.18rem 0.55rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  color: var(--text-muted);
}
.lp-card-links-row { display: flex; flex-wrap: wrap; gap: 1.1rem; }
.lp-card-link {
  font-size: 0.87rem;
  font-weight: 650;
  color: var(--accent);
}
.lp-card-link:hover { color: var(--accent-hover); }

/* Section 5: 3-Tier Workspace Architecture DAG */
.lp-arch-dag { display: grid; gap: 0.7rem; }
.lp-arch-tier {
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.15rem 1.25rem;
}
.lp-arch-tier-surface { background: var(--tier-surface-bg); border-color: rgba(255, 87, 43, 0.28); }
.lp-arch-tier-domain { background: var(--tier-domain-bg); }
.lp-arch-tier-kernel { background: var(--tier-kernel-bg); }
.lp-tier-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.85rem;
}
.lp-tier-badge {
  font-size: 0.78rem;
  font-weight: 750;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text);
}
.lp-arch-tier-surface .lp-tier-badge { color: var(--accent); }
.lp-tier-meta { font-size: 0.8rem; color: var(--text-muted); }
.lp-crate-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 0.6rem;
}
.lp-crate-grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.lp-crate-pill {
  display: flex;
  flex-direction: column;
  gap: 0.14rem;
  padding: 0.62rem 0.82rem;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: var(--bg-elevated);
  color: var(--text);
  transition: border-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
}
.lp-crate-pill:hover {
  border-color: var(--accent);
  color: var(--text);
  text-decoration: none;
  transform: translateY(-1px);
  box-shadow: var(--shadow);
}
.lp-crate-name {
  font-family: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace;
  font-size: 0.86rem;
  font-weight: 700;
  color: var(--link);
}
.lp-crate-pill:hover .lp-crate-name { color: var(--accent); }
.lp-crate-sub { font-size: 0.75rem; color: var(--text-muted); line-height: 1.3; }
.lp-arch-connector {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 0.5rem;
  padding: 0.15rem 0;
  font-size: 0.78rem;
  color: var(--text-muted);
}
.lp-arch-connector svg { color: var(--accent); flex-shrink: 0; }
.lp-arch-links {
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem;
  margin-top: 1.35rem;
}
.lp-arch-chip {
  font-size: 0.83rem;
  font-weight: 600;
  padding: 0.38rem 0.78rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  color: var(--text);
}
.lp-arch-chip:hover {
  border-color: var(--accent);
  color: var(--accent);
  text-decoration: none;
}

/* Section 6: Filterable Verification Corpus Table */
.lp-filter-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.85rem;
  margin-bottom: 1rem;
}
.lp-filter-pills { display: flex; flex-wrap: wrap; gap: 0.45rem; }
.lp-filter-pill {
  background: var(--bg-elevated);
  border: 1px solid var(--border);
  color: var(--text-muted);
  border-radius: 999px;
  padding: 0.36rem 0.86rem;
  font-size: 0.82rem;
  font-weight: 600;
  cursor: pointer;
  transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
}
.lp-filter-pill:hover { border-color: var(--accent); color: var(--text); }
.lp-filter-pill.is-active {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}
.lp-filter-count {
  font-size: 0.82rem;
  font-weight: 500;
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
}
.lp-v-table-wrap { margin: 0; box-shadow: var(--shadow); }
.lp-v-table tr[hidden] { display: none; }
.lp-vid {
  display: inline-block;
  font-family: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace;
  font-size: 0.8rem;
  font-weight: 750;
  color: var(--text);
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  padding: 0.1rem 0.46rem;
  border-radius: 6px;
}
.lp-cat-pill {
  display: inline-block;
  font-size: 0.74rem;
  font-weight: 650;
  padding: 0.14rem 0.52rem;
  border-radius: 999px;
  white-space: nowrap;
}
.lp-cat-inference { background: var(--accent-soft); color: var(--accent); }
.lp-cat-resampling { background: rgba(15, 76, 129, 0.12); color: var(--link); }
.lp-cat-numerics { background: rgba(31, 111, 67, 0.12); color: var(--tok-str); }

/* Section 7: Multi-Column Product Footer */
.lp-footer {
  border-top: 1px solid var(--border);
  background: var(--bg);
  padding: 3.4rem 0 2.2rem;
}
.lp-footer-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) repeat(3, minmax(0, 1fr));
  gap: 2.2rem;
}
.lp-footer-tag {
  margin: 0.85rem 0 0.35rem;
  font-size: 0.9rem;
  font-weight: 600;
  color: var(--text);
}
.lp-footer-license {
  margin: 0;
  font-size: 0.82rem;
  color: var(--text-muted);
}
.lp-footer-heading {
  font-size: 0.76rem;
  font-weight: 750;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text);
  margin-bottom: 0.75rem;
}
.lp-footer-col ul { list-style: none; padding: 0; margin: 0; display: grid; gap: 0.45rem; }
.lp-footer-col li a { font-size: 0.86rem; color: var(--text-muted); }
.lp-footer-col li a:hover { color: var(--accent); text-decoration: none; }
.lp-footer-bottom {
  margin-top: 2.5rem;
  padding-top: 1.25rem;
  border-top: 1px solid var(--border);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.75rem;
  font-size: 0.81rem;
  color: var(--text-muted);
}

/* Responsive Breakpoints */
@media (max-width: 1180px) {
  .layout { grid-template-columns: var(--sidebar-w) minmax(0, 1fr); }
  .toc { display: none; }
}
@media (max-width: 1080px) {
  .lp-metrics-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .lp-metric + .lp-metric::before { display: none; }
  .lp-crate-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .lp-showcase-grid { grid-template-columns: minmax(0, 1fr); gap: 1.8rem; }
}
@media (max-width: 960px) {
  .landing-menu-btn { display: inline-block; }
  .landing-nav, .landing-ext-link { display: none; }
  .landing-search-wrap { width: 150px; }
  .landing-search-wrap:focus-within { width: 185px; }
}
@media (max-width: 860px) {
  .menu-btn { display: inline-block; }
  .layout { grid-template-columns: minmax(0, 1fr); }
  .sidebar {
    display: none;
    position: fixed;
    left: 0;
    top: var(--topbar-h);
    width: min(300px, 84vw);
    z-index: 45;
    box-shadow: var(--shadow);
  }
  .sidebar.open { display: block; }
  .content { padding: 1.4rem 1.1rem 2.5rem; }
  .top-link { display: none; }
  .lp-pillars-grid { grid-template-columns: minmax(0, 1fr); }
  .lp-footer-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 600px) {
  .lp-hero { padding: 3rem 0 2.8rem; }
  .lp-section { padding: 3.1rem 0; }
  .lp-container, .landing-nav-inner { padding: 0 1rem; }
  .lp-metrics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .lp-crate-grid-4 { grid-template-columns: minmax(0, 1fr); }
  .lp-footer-grid { grid-template-columns: minmax(0, 1fr); }
  .landing-search-wrap { width: 118px; }
  .landing-search-wrap:focus-within { width: 150px; }
}

/* Interactive WASM Playground (/playground) */
.pg-header { margin-bottom: 1.4rem; }
.pg-title-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}
.pg-status-pills { display: flex; flex-wrap: wrap; gap: 0.45rem; align-items: center; }
.pg-badge {
  display: inline-flex;
  align-items: center;
  font-size: 0.76rem;
  font-weight: 700;
  padding: 0.24rem 0.65rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  white-space: nowrap;
}
.pg-badge-live {
  background: rgba(31, 111, 67, 0.14);
  border-color: rgba(31, 111, 67, 0.35);
  color: var(--tok-str);
}
.pg-badge-offline {
  background: var(--accent-soft);
  border-color: rgba(255, 87, 43, 0.3);
  color: var(--accent);
}
.pg-badge-neutral {
  background: var(--bg-subtle);
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
}
.pg-lead { color: var(--text-muted); margin-top: 0.5rem; }
.pg-section { margin: 1.6rem 0; }
.pg-demo-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
  gap: 0.65rem;
}
.pg-demo-btn {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  text-align: left;
  gap: 0.3rem;
  padding: 0.75rem 0.85rem;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: var(--bg-elevated);
  color: var(--text);
  cursor: pointer;
  transition: border-color 0.15s ease, background 0.15s ease, box-shadow 0.15s ease;
}
.pg-demo-btn:hover { border-color: var(--accent); box-shadow: var(--shadow); }
.pg-demo-btn.is-active {
  border-color: var(--accent);
  background: var(--accent-soft);
  box-shadow: var(--shadow);
}
.pg-demo-cat {
  font-size: 0.7rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-muted);
}
.pg-demo-title { font-size: 0.88rem; font-weight: 650; line-height: 1.3; }
.pg-demo-crates { display: flex; flex-wrap: wrap; gap: 0.3rem; margin-top: 0.15rem; }
.pg-crate-tag {
  font-family: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace;
  font-size: 0.7rem;
  padding: 0.08rem 0.4rem;
  border-radius: 5px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  color: var(--link);
}
.pg-active-meta {
  padding: 0.85rem 1rem;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  margin-bottom: 0.9rem;
}
.pg-active-meta p { margin: 0.3rem 0 0; font-size: 0.88rem; color: var(--text-muted); }
.pg-notice {
  padding: 0.65rem 0.9rem;
  border-radius: 8px;
  border: 1px solid rgba(255, 87, 43, 0.35);
  background: var(--accent-soft);
  color: var(--text);
  font-size: 0.85rem;
  margin-bottom: 0.9rem;
}
.pg-workbench {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1rem;
  align-items: stretch;
}
.pg-panel {
  display: flex;
  flex-direction: column;
  border: 1px solid var(--border);
  border-radius: 12px;
  background: var(--bg-elevated);
  overflow: hidden;
}
.pg-panel-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  padding: 0.6rem 0.85rem;
  border-bottom: 1px solid var(--border);
  background: var(--bg-subtle);
}
.pg-panel-title { font-size: 0.82rem; font-weight: 700; color: var(--text); }
.pg-actions { display: flex; flex-wrap: wrap; gap: 0.4rem; }
.pg-btn {
  border-radius: 7px;
  padding: 0.34rem 0.72rem;
  font-size: 0.8rem;
  font-weight: 650;
  cursor: pointer;
  border: 1px solid var(--border);
  transition: background 0.14s ease, border-color 0.14s ease;
}
.pg-btn-primary {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}
.pg-btn-primary:hover { background: var(--accent-hover); border-color: var(--accent-hover); }
.pg-btn-secondary { background: var(--bg-elevated); color: var(--text); }
.pg-btn-secondary:hover { border-color: var(--accent); color: var(--accent); }
.pg-copy-inline { position: static; margin: 0; }
.pg-textarea {
  width: 100%;
  flex: 1;
  min-height: 310px;
  border: none;
  padding: 0.85rem;
  resize: vertical;
  background: var(--bg-code);
  color: var(--text);
  font-family: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace;
  font-size: 0.82rem;
  line-height: 1.5;
}
.pg-textarea:focus { outline: 2px solid var(--accent); outline-offset: -2px; }
.pg-kpi-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  padding: 0.65rem 0.85rem;
  border-bottom: 1px solid var(--border);
  background: var(--bg-subtle);
}
.pg-kpi {
  padding: 0.32rem 0.6rem;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--bg-elevated);
  display: flex;
  flex-direction: column;
}
.pg-kpi-lbl { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-muted); }
.pg-kpi-val {
  font-family: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace;
  font-size: 0.84rem;
  font-weight: 700;
  color: var(--text);
}
.pg-output-pre {
  margin: 0;
  padding: 0.85rem;
  flex: 1;
  max-height: 360px;
  overflow: auto;
  background: var(--bg-code);
  border: none;
  border-radius: 0;
  font-size: 0.8rem;
}
.pg-code-card {
  border: 1px solid var(--border);
  border-radius: 12px;
  overflow: hidden;
  background: var(--bg-elevated);
}
.pg-code-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.45rem 0.8rem;
  border-bottom: 1px solid var(--border);
  background: var(--bg-subtle);
}
.pg-code-tabs { display: flex; gap: 0.35rem; }
.pg-code-tab {
  background: transparent;
  border: 1px solid transparent;
  color: var(--text-muted);
  border-radius: 7px;
  padding: 0.28rem 0.68rem;
  font-size: 0.82rem;
  font-weight: 650;
  cursor: pointer;
}
.pg-code-tab.is-active {
  background: var(--bg-elevated);
  border-color: var(--border);
  color: var(--accent);
}
.pg-code-pre {
  margin: 0;
  padding: 0.9rem 1rem;
  background: var(--bg-code);
  border: none;
  border-radius: 0;
  overflow-x: auto;
  font-size: 0.83rem;
}
@media (max-width: 960px) {
  .pg-workbench { grid-template-columns: minmax(0, 1fr); }
}
"""

PLAYGROUND_JS = """\
const dataEl = document.getElementById("pg-demos-data");
const demos = dataEl ? JSON.parse(dataEl.textContent || "[]") : [];
const byId = new Map(demos.map((d) => [d.id, d]));

const gridEl = document.getElementById("pg-demo-grid");
const titleEl = document.getElementById("pg-active-title");
const descEl = document.getElementById("pg-active-desc");
const paramsEl = document.getElementById("pg-params");
const outputEl = document.getElementById("pg-output");
const kpisEl = document.getElementById("pg-kpis");
const noticeEl = document.getElementById("pg-notice");
const engineBadge = document.getElementById("pg-engine-badge");
const timingBadge = document.getElementById("pg-timing-badge");
const codeBodyEl = document.getElementById("pg-code-body");
const runBtn = document.getElementById("pg-run");
const resetBtn = document.getElementById("pg-reset");
const formatBtn = document.getElementById("pg-format");

let activeId = demos.length ? demos[0].id : "";
let activeLang = "rust";
let wasmEngine = null;

function fmtNum(v) {
  if (typeof v !== "number" || !Number.isFinite(v)) return String(v);
  if (Math.abs(v) > 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5)) {
    return v.toExponential(2);
  }
  return Number(v.toFixed(4)).toString();
}

function extractKpis(demoId, payload) {
  if (!payload || !payload.ok || !payload.result) return [];
  const r = payload.result;
  switch (demoId) {
    case "ols_formula":
      return [
        ["R2", fmtNum(r.r_squared)],
        ["Adj R2", fmtNum(r.adj_r_squared)],
        ["Sigma", fmtNum(r.sigma)],
        ["n_obs", String(r.n_obs)],
      ];
    case "glm_logit":
      return [
        ["Deviance", fmtNum(r.deviance)],
        ["McFadden R2", fmtNum(r.mcfadden_r2)],
        ["AIC", fmtNum(r.aic)],
        ["Iter", String(r.iterations)],
      ];
    case "welch_t_and_mann_whitney":
      return [
        ["Welch t", fmtNum(r.welch_t && r.welch_t.statistic)],
        ["Welch p", fmtNum(r.welch_t && r.welch_t.p_value)],
        ["MWU p", fmtNum(r.mann_whitney_u && r.mann_whitney_u.p_value)],
        ["Cohen d", fmtNum(r.cohens_d)],
      ];
    case "arima_forecast":
      return [
        ["Order", "(" + (r.order || []).join(",") + ")"],
        ["AIC", fmtNum(r.aic)],
        ["BIC", fmtNum(r.bic)],
        ["Next fc", fmtNum(r.forecast_mean && r.forecast_mean[0])],
      ];
    case "kaplan_meier_and_cox":
      return [
        ["Log-Rank p", fmtNum(r.logrank_p_value)],
        ["Cox C-idx", fmtNum(r.cox_concordance)],
        ["Trt HR", fmtNum(r.cox_coefficients && r.cox_coefficients[0] && r.cox_coefficients[0].hazard_ratio)],
        ["RMST trt", fmtNum(r.km_treatment && r.km_treatment.rmst_estimate)],
      ];
    case "bayes_nuts_demo":
      return [
        ["ELPD-LOO", fmtNum(r.elpd_loo)],
        ["WAIC", fmtNum(r.waic)],
        ["Divergences", String(r.n_divergences)],
        ["Chains", String(r.n_chains)],
      ];
    case "delong_roc":
      return [
        ["DeLong AUC", fmtNum(r.auc)],
        ["95% CI", "[" + fmtNum(r.ci_lower) + ", " + fmtNum(r.ci_upper) + "]"],
        ["Youden J", fmtNum(r.youden_cutoff && r.youden_cutoff.youden_j)],
        ["Cutoff", fmtNum(r.youden_cutoff && r.youden_cutoff.threshold)],
      ];
    case "so_r2_audit_preview":
      return [
        ["Functions", String(r.function_count)],
        ["Lines", String(r.total_lines)],
        ["Hardening", String(r.total_hardening_opportunities)],
      ];
    default:
      return [];
  }
}

function renderKpis(demoId, payload) {
  if (!kpisEl) return;
  const items = extractKpis(demoId, payload);
  kpisEl.innerHTML = "";
  for (const [label, value] of items) {
    const card = document.createElement("div");
    card.className = "pg-kpi";
    const lbl = document.createElement("span");
    lbl.className = "pg-kpi-lbl";
    lbl.textContent = label;
    const val = document.createElement("span");
    val.className = "pg-kpi-val";
    val.textContent = value;
    card.appendChild(lbl);
    card.appendChild(val);
    kpisEl.appendChild(card);
  }
}

function showNotice(message) {
  if (!noticeEl) return;
  if (!message) {
    noticeEl.hidden = true;
    noticeEl.textContent = "";
  } else {
    noticeEl.hidden = false;
    noticeEl.textContent = message;
  }
}

function renderCode(demo) {
  if (!codeBodyEl || !demo || !demo.code) return;
  codeBodyEl.textContent = demo.code[activeLang] || "";
}

function selectDemo(demoId) {
  const demo = byId.get(demoId);
  if (!demo) return;
  activeId = demoId;

  if (gridEl) {
    gridEl.querySelectorAll(".pg-demo-btn").forEach((btn) => {
      const active = btn.getAttribute("data-demo-id") === demoId;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }
  if (titleEl) titleEl.textContent = demo.title;
  if (descEl) descEl.textContent = demo.description;
  if (paramsEl) paramsEl.value = JSON.stringify(demo.default_params, null, 2);
  renderCode(demo);
  showNotice("");
  runActiveDemo();
}

function runActiveDemo() {
  const demo = byId.get(activeId);
  if (!demo || !paramsEl || !outputEl) return;

  let parsedParams;
  try {
    parsedParams = JSON.parse(paramsEl.value);
  } catch (err) {
    const errPayload = {
      ok: false,
      demo: activeId,
      error: "JSON syntax error in parameters: " + String(err && err.message ? err.message : err),
    };
    outputEl.textContent = JSON.stringify(errPayload, null, 2);
    renderKpis(activeId, errPayload);
    showNotice("Fix the JSON syntax error above and click Run Demo again.");
    return;
  }

  if (wasmEngine) {
    showNotice("");
    const t0 = performance.now();
    const raw = wasmEngine.eval_demo(JSON.stringify({ demo: activeId, params: parsedParams }));
    const dt = performance.now() - t0;
    try {
      const parsed = JSON.parse(raw);
      outputEl.textContent = JSON.stringify(parsed, null, 2);
      renderKpis(activeId, parsed);
    } catch {
      outputEl.textContent = raw;
      renderKpis(activeId, null);
    }
    if (timingBadge) timingBadge.textContent = dt.toFixed(2) + " ms (WASM)";
    return;
  }

  const defaultCanonical = JSON.stringify(demo.default_params);
  const currentCanonical = JSON.stringify(parsedParams);
  if (defaultCanonical !== currentCanonical) {
    showNotice(
      "Offline preview mode: JSON syntax validated, displaying deterministic baseline output. " +
        "Build the optional browser bundle with `python tools/build_wasm_playground.py --build-docs` " +
        "to execute custom parameters live in WebAssembly."
    );
  } else {
    showNotice("");
  }
  outputEl.textContent = JSON.stringify(demo.precomputed, null, 2);
  renderKpis(activeId, demo.precomputed);
  if (timingBadge) timingBadge.textContent = "precomputed";
}

async function detectAndLoadWasm() {
  if (window.location.protocol === "file:") {
    return;
  }
  try {
    const jsProbe = await fetch("../assets/wasm/so_wasm.js", { method: "HEAD" });
    const wasmProbe = await fetch("../assets/wasm/so_wasm_bg.wasm", { method: "HEAD" });
    if (!jsProbe.ok || !wasmProbe.ok) {
      return;
    }
    const mod = await import("../assets/wasm/so_wasm.js");
    if (typeof mod.default === "function") {
      await mod.default();
    }
    if (typeof mod.eval_demo === "function") {
      wasmEngine = mod;
      const ver = typeof mod.version === "function" ? mod.version() : "";
      if (engineBadge) {
        engineBadge.textContent = ver ? "Live Browser WASM (so-wasm v" + ver + ")" : "Live Browser WASM";
        engineBadge.classList.remove("pg-badge-offline");
        engineBadge.classList.add("pg-badge-live");
      }
      runActiveDemo();
    }
  } catch {
    // Graceful offline fallback when optional WASM bundle is absent.
  }
}

if (gridEl) {
  gridEl.querySelectorAll(".pg-demo-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-demo-id");
      if (id) selectDemo(id);
    });
  });
}

document.querySelectorAll("[data-pg-code-tabs] .pg-code-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const lang = tab.getAttribute("data-lang");
    if (!lang) return;
    activeLang = lang;
    document.querySelectorAll("[data-pg-code-tabs] .pg-code-tab").forEach((t) => {
      const active = t === tab;
      t.classList.toggle("is-active", active);
      t.setAttribute("aria-selected", active ? "true" : "false");
    });
    renderCode(byId.get(activeId));
  });
});

if (runBtn) runBtn.addEventListener("click", runActiveDemo);
if (resetBtn) {
  resetBtn.addEventListener("click", () => {
    const demo = byId.get(activeId);
    if (demo && paramsEl) {
      paramsEl.value = JSON.stringify(demo.default_params, null, 2);
      runActiveDemo();
    }
  });
}
if (formatBtn) {
  formatBtn.addEventListener("click", () => {
    if (!paramsEl) return;
    try {
      paramsEl.value = JSON.stringify(JSON.parse(paramsEl.value), null, 2);
      showNotice("");
    } catch (err) {
      showNotice("Cannot format invalid JSON: " + String(err && err.message ? err.message : err));
    }
  });
}

if (activeId) {
  runActiveDemo();
}
detectAndLoadWasm();
"""

SITE_JS = """\
(function () {
  var root = document.documentElement;
  var themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var cur = root.getAttribute("data-theme") || "auto";
      var darkPref = window.matchMedia("(prefers-color-scheme: dark)").matches;
      var next = cur === "dark" || (cur === "auto" && darkPref) ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("so-theme", next);
    });
  }

  var menuBtn = document.getElementById("menu-toggle");
  var sidebar = document.getElementById("sidebar");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", function () {
      sidebar.classList.toggle("open");
    });
  }

  var landingMenuBtn = document.getElementById("landing-menu-toggle");
  var landingMobileNav = document.getElementById("landing-mobile-nav");
  if (landingMenuBtn && landingMobileNav) {
    landingMenuBtn.addEventListener("click", function () {
      var willOpen = landingMobileNav.hidden;
      landingMobileNav.hidden = !willOpen;
      landingMenuBtn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    });
    landingMobileNav.querySelectorAll("a").forEach(function (lnk) {
      lnk.addEventListener("click", function () {
        landingMobileNav.hidden = true;
        landingMenuBtn.setAttribute("aria-expanded", "false");
      });
    });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && !landingMobileNav.hidden) {
        landingMobileNav.hidden = true;
        landingMenuBtn.setAttribute("aria-expanded", "false");
      }
    });
  }

  function writeClipboard(text, btn) {
    if (!text) return;
    function flash() {
      var orig = btn.getAttribute("data-orig-label") || btn.textContent || "Copy";
      btn.setAttribute("data-orig-label", orig);
      btn.textContent = "Copied!";
      btn.classList.add("copied");
      setTimeout(function () {
        btn.textContent = orig;
        btn.classList.remove("copied");
      }, 1500);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(flash).catch(function () {});
      return;
    }
    var ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      flash();
    } catch (e) {}
    document.body.removeChild(ta);
  }

  document.querySelectorAll(".copy-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var inlineText = btn.getAttribute("data-copy");
      if (inlineText !== null) {
        writeClipboard(inlineText, btn);
        return;
      }
      var targetId = btn.getAttribute("data-copy-target");
      if (targetId) {
        var targetEl = document.getElementById(targetId);
        if (targetEl) writeClipboard(targetEl.textContent || "", btn);
        return;
      }
      var tabGroupName = btn.getAttribute("data-copy-tab-group");
      if (tabGroupName) {
        var grp = document.querySelector('[data-tab-group="' + tabGroupName + '"]');
        var activeCode = grp && grp.querySelector("[data-tab-panel]:not([hidden]) code");
        if (activeCode) writeClipboard(activeCode.textContent || "", btn);
        return;
      }
      var wrap = btn.closest(".code-wrap");
      var pre = wrap && wrap.querySelector("code");
      if (pre) writeClipboard(pre.textContent || "", btn);
    });
  });

  document.querySelectorAll("[data-tab-group]").forEach(function (group) {
    var tabs = Array.prototype.slice.call(group.querySelectorAll('[role="tab"][data-tab]'));
    var panels = Array.prototype.slice.call(group.querySelectorAll("[data-tab-panel]"));

    function activate(tabName) {
      tabs.forEach(function (t) {
        var active = t.getAttribute("data-tab") === tabName;
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", active ? "true" : "false");
      });
      panels.forEach(function (p) {
        p.hidden = p.getAttribute("data-tab-panel") !== tabName;
      });
    }

    tabs.forEach(function (tab, idx) {
      tab.addEventListener("click", function () {
        activate(tab.getAttribute("data-tab"));
      });
      tab.addEventListener("keydown", function (ev) {
        if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
          ev.preventDefault();
          var dir = ev.key === "ArrowRight" ? 1 : -1;
          var nxt = tabs[(idx + dir + tabs.length) % tabs.length];
          nxt.focus();
          activate(nxt.getAttribute("data-tab"));
        }
      });
    });
  });

  document.querySelectorAll("[data-filter-group]").forEach(function (bar) {
    var groupName = bar.getAttribute("data-filter-group");
    var targetId = bar.getAttribute("data-filter-target");
    var table = targetId ? document.getElementById(targetId) : null;
    if (!table) return;
    var rows = Array.prototype.slice.call(table.querySelectorAll("tbody tr[data-category]"));
    var buttons = Array.prototype.slice.call(bar.querySelectorAll("[data-filter]"));
    var counter = bar.querySelector('[data-filter-count="' + groupName + '"]');

    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var chosen = btn.getAttribute("data-filter");
        buttons.forEach(function (b) {
          var active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", active ? "true" : "false");
        });
        var shown = 0;
        rows.forEach(function (row) {
          var match = chosen === "all" || row.getAttribute("data-category") === chosen;
          row.hidden = !match;
          if (match) shown += 1;
        });
        if (counter) {
          counter.textContent = "Showing " + shown + " of " + rows.length + " proofs";
        }
      });
    });
  });

  var input = document.getElementById("site-search");
  var box = document.getElementById("search-results");
  var indexUrl = document.body.getAttribute("data-search-index");
  var siteRoot = document.body.getAttribute("data-site-root") || "";
  var docsIndex = null;

  function loadIndex(cb) {
    if (docsIndex) return cb(docsIndex);
    fetch(indexUrl)
      .then(function (r) { return r.json(); })
      .then(function (data) { docsIndex = data; cb(data); })
      .catch(function () {});
  }

  function renderResults(query) {
    var q = query.trim().toLowerCase();
    if (!q) { box.hidden = true; box.innerHTML = ""; return; }
    loadIndex(function (items) {
      var scored = [];
      for (var i = 0; i < items.length; i++) {
        var it = items[i];
        var title = it.title.toLowerCase();
        var body = it.excerpt.toLowerCase();
        var score = 0;
        if (title.indexOf(q) !== -1) score += 10;
        if (it.section.toLowerCase().indexOf(q) !== -1) score += 3;
        if (body.indexOf(q) !== -1) score += 1;
        if (score > 0) scored.push({ item: it, score: score });
      }
      scored.sort(function (a, b) { return b.score - a.score; });
      if (!scored.length) {
        box.innerHTML = '<div class="search-item"><div class="search-item-meta">No matching pages.</div></div>';
        box.hidden = false;
        return;
      }
      function esc(s) {
        return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
      }
      box.innerHTML = scored.slice(0, 10).map(function (entry) {
        var it = entry.item;
        var href = encodeURI(siteRoot + it.url);
        return (
          '<a class="search-item" href="' + esc(href) + '">' +
          '<div class="search-item-title">' + esc(it.title) + "</div>" +
          '<div class="search-item-meta">' + esc(it.section) + "</div>" +
          "</a>"
        );
      }).join("");
      box.hidden = false;
    });
  }

  if (input && box) {
    input.addEventListener("input", function () { renderResults(input.value); });
    document.addEventListener("keydown", function (ev) {
      var tag = document.activeElement && document.activeElement.tagName;
      var editable = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
      if (ev.key === "/" && !editable) {
        ev.preventDefault();
        input.focus();
      } else if (ev.key === "Escape") {
        box.hidden = true;
      }
    });
    document.addEventListener("click", function (ev) {
      if (!box.contains(ev.target) && ev.target !== input) box.hidden = true;
    });
  }
})();
"""


class _SiteHtmlInspector(HTMLParser):
    """Collect IDs, references, table cell counts, and visible-text defects from an HTML file."""

    _RAW_TEXT_TAGS = frozenset({"pre", "code", "script", "style"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.refs: list[tuple[str, str]] = []
        self.structural_issues: list[str] = []
        self._raw_depth = 0
        self._table_stack: list[dict[str, Any]] = []
        self._table_count = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, val in attrs:
            if val is None:
                continue
            if name == "id" and val:
                self.ids.add(val)
            elif name in ("href", "src", "srcset") and val:
                self.refs.append((name, val))
        if tag in self._RAW_TEXT_TAGS:
            self._raw_depth += 1
        if tag == "table":
            self._table_count += 1
            self._table_stack.append(
                {
                    "index": self._table_count,
                    "th_count": None,
                    "row_idx": 0,
                    "cur_th": 0,
                    "cur_td": 0,
                }
            )
        elif tag == "tr" and self._table_stack:
            tbl = self._table_stack[-1]
            tbl["cur_th"] = 0
            tbl["cur_td"] = 0
        elif tag == "th" and self._table_stack:
            self._table_stack[-1]["cur_th"] += 1
        elif tag == "td" and self._table_stack:
            self._table_stack[-1]["cur_td"] += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._RAW_TEXT_TAGS and self._raw_depth > 0:
            self._raw_depth -= 1
        if tag == "tr" and self._table_stack:
            tbl = self._table_stack[-1]
            if tbl["cur_th"] > 0 and tbl["cur_td"] == 0:
                if tbl["th_count"] is None:
                    tbl["th_count"] = tbl["cur_th"]
            elif tbl["cur_td"] > 0:
                tbl["row_idx"] += 1
                expected = tbl["th_count"]
                if expected is not None and tbl["cur_td"] != expected:
                    self.structural_issues.append(
                        f"table #{tbl['index']} row {tbl['row_idx']}: "
                        f"expected {expected} <td> cells (matching <th>), found {tbl['cur_td']}"
                    )
        elif tag == "table" and self._table_stack:
            self._table_stack.pop()

    def handle_data(self, data: str) -> None:
        if self._raw_depth > 0:
            return
        if "$$" in data:
            snippet = data.strip().replace("\n", " ")[:70]
            self.structural_issues.append(f"raw `$$` outside <pre>/<code>: `{snippet}`")
        if "`" in data:
            snippet = data.strip().replace("\n", " ")[:70]
            self.structural_issues.append(f"stray backtick outside <pre>/<code>: `{snippet}`")
        if re.search(r"\|\s*:?-+:?\s*\|", data):
            snippet = data.strip().replace("\n", " ")[:70]
            self.structural_issues.append(f"unrendered Markdown table separator: `{snippet}`")


def build_site(repo_root: Path, out_dir: Path) -> tuple[int, int]:
    """Generate the complete static documentation site into `out_dir`."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy static brand and benchmark SVGs/PNGs into `out_dir/assets/{brand,bench}/`
    brand_files: set[str] = set()
    for subdir in ("brand", "bench"):
        asset_src = repo_root / "assets" / subdir
        asset_dst = out_dir / "assets" / subdir
        if asset_src.is_dir():
            asset_dst.mkdir(parents=True, exist_ok=True)
            for asset in sorted(asset_src.iterdir()):
                if asset.is_file() and asset.suffix.lower() in (".svg", ".png"):
                    shutil.copy2(asset, asset_dst / asset.name)
                    brand_files.add(f"assets/{subdir}/{asset.name}")

    # Copy optional staged WASM playground artifacts (`target/wasm-playground/`) if built
    wasm_stage = repo_root / "target" / "wasm-playground"
    if wasm_stage.is_dir():
        wasm_dst = out_dir / "assets" / "wasm"
        wasm_dst.mkdir(parents=True, exist_ok=True)
        for artifact in sorted(wasm_stage.iterdir()):
            if artifact.is_file() and artifact.suffix.lower() in (".js", ".wasm", ".ts"):
                shutil.copy2(artifact, wasm_dst / artifact.name)

    # Emit CSS and JS assets
    (out_dir / "assets" / "style.css").write_text(SITE_CSS, encoding="utf-8")
    (out_dir / "assets" / "site.js").write_text(SITE_JS, encoding="utf-8")
    (out_dir / "assets" / "playground.js").write_text(PLAYGROUND_JS, encoding="utf-8")

    version = read_workspace_version(repo_root)
    pages = collect_pages(repo_root)
    src_to_out = {p.src_rel: p.out_rel for p in pages if p.src_rel}
    nav_groups = build_nav_groups(pages)
    search_entries: list[dict[str, Any]] = []

    for page in pages:
        if page.is_home:
            body_html, toc, plain_text = render_home_content(page.out_rel, version)
        elif page.is_playground:
            body_html, toc, plain_text = render_playground_content(version)
        else:
            md_text = (repo_root / page.src_rel).read_text(encoding="utf-8")
            body_html, toc, plain_text = render_markdown(
                md_text,
                src_rel=page.src_rel,
                out_rel=page.out_rel,
                src_to_out=src_to_out,
                repo_root=repo_root,
                brand_files=brand_files,
            )
        full_html = render_shell(page, body_html, toc, nav_groups)
        dst_path = out_dir / page.out_rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_text(full_html, encoding="utf-8")
        search_entries.append(
            {
                "title": page.title,
                "section": page.section,
                "url": page.out_rel,
                "excerpt": plain_text[:1200],
            }
        )

    (out_dir / "search-index.json").write_text(
        json.dumps(search_entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return len(pages), len(brand_files)


def verify_site(out_dir: Path) -> list[str]:
    """Crawl generated HTML/JSON for link, anchor, table, math/code, and OSS-hygiene invariants."""
    findings: list[str] = []
    out_resolved = out_dir.resolve()
    html_files = sorted(out_dir.rglob("*.html"))
    if not html_files:
        return ["no generated HTML files found"]

    for required in (
        "index.html",
        "playground/index.html",
        "search-index.json",
        "assets/style.css",
        "assets/site.js",
        "assets/playground.js",
    ):
        req_path = out_dir / required
        if not req_path.is_file() or req_path.stat().st_size == 0:
            findings.append(f"missing or empty core site artifact: {required}")

    # Pass 1: parse every HTML file for IDs, refs, table/math/backtick integrity & OSS hygiene
    ids_by_file: dict[Path, set[str]] = {}
    refs_by_file: dict[Path, list[tuple[str, str]]] = {}
    hygiene_rules = _oss_hygiene_rules()

    for html_path in html_files:
        text = html_path.read_text(encoding="utf-8")
        rel = html_path.relative_to(out_dir).as_posix()
        inspector = _SiteHtmlInspector()
        inspector.feed(text)
        ids_by_file[html_path.resolve()] = inspector.ids
        refs_by_file[html_path.resolve()] = inspector.refs
        for issue in inspector.structural_issues:
            findings.append(f"{rel}: {issue}")
        if "\x00" in text:
            findings.append(f"{rel}: leaked NUL placeholder")
        if "&amp;amp;" in text:
            findings.append(f"{rel}: double-escaped &amp;amp; entity")
        for label, rx in hygiene_rules:
            m = rx.search(text)
            if m:
                findings.append(f"{rel}: OSS hygiene leak [{label}] ({m.group(0)[:60]})")

    # Also scan search-index.json for OSS leaks and validate JSON syntax
    search_path = out_dir / "search-index.json"
    if search_path.is_file():
        search_text = search_path.read_text(encoding="utf-8")
        try:
            entries = json.loads(search_text)
            for entry in entries:
                if not (out_dir / entry["url"]).is_file():
                    findings.append(f"search-index.json: missing page `{entry['url']}`")
        except (ValueError, KeyError) as exc:
            findings.append(f"search-index.json: invalid schema ({exc})")
        for label, rx in hygiene_rules:
            m = rx.search(search_text)
            if m:
                findings.append(f"search-index.json: OSS hygiene leak [{label}] ({m.group(0)[:60]})")

    # Pass 2: verify every internal href/src/srcset and fragment anchor
    for html_resolved, refs in refs_by_file.items():
        rel_src = html_resolved.relative_to(out_resolved).as_posix()
        for attr, raw_ref in refs:
            ref = raw_ref.strip()
            if not ref or ref.startswith(("http://", "https://", "mailto:", "data:", "javascript:")):
                continue
            path_part, sep, frag = ref.partition("#")
            if not path_part:
                # Same-page anchor
                if frag and frag not in ids_by_file[html_resolved]:
                    findings.append(f"{rel_src}: broken same-page anchor `#{frag}`")
                continue
            target = (html_resolved.parent / unquote(path_part)).resolve()
            try:
                target.relative_to(out_resolved)
            except ValueError:
                findings.append(f"{rel_src}: {attr}=`{ref}` escapes site root")
                continue
            if not target.is_file():
                findings.append(f"{rel_src}: broken internal {attr}=`{ref}`")
                continue
            if sep and frag and target.suffix == ".html":
                target_ids = ids_by_file.get(target, set())
                if frag not in target_ids:
                    findings.append(f"{rel_src}: broken internal anchor `{ref}`")

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and verify StatOxide static docs site.")
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT_DIR),
        help="Output directory (default: target/docs-site)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Crawl generated HTML/JSON to assert 0 broken links/anchors/assets & 0 OSS leaks",
    )
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    n_pages, n_brand = build_site(REPO_ROOT, out_dir)
    elapsed = time.monotonic() - t0
    rel_out = os.path.relpath(out_dir, REPO_ROOT)
    print(f"Built {n_pages} HTML pages + {n_brand} brand assets into {rel_out}/ ({elapsed:.2f}s)")

    if args.verify:
        t1 = time.monotonic()
        findings = verify_site(out_dir)
        v_elapsed = time.monotonic() - t1
        if findings:
            print(f"[FAIL] Docs site verification found {len(findings)} issue(s) ({v_elapsed:.2f}s):")
            for item in findings[:30]:
                print(f"  - {item}")
            return 1
        print(
            f"[PASS] Verified {n_pages} HTML pages + search-index.json: "
            f"0 broken links/anchors/assets, 0 OSS leaks ({v_elapsed:.2f}s)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
