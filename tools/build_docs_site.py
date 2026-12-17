#!/usr/bin/env python3
"""Zero-Node pure-Python static documentation site builder for StatOxide.

Renders `README.md`, `CHANGELOG.md`, crate/Python READMEs, and `docs/**`
together with `assets/brand/*.svg` into git-ignored `target/docs-site/`,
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
        elif parts[0] == "user-guide":
            section = "User Guide"
        elif parts[0] == "developer":
            sub = parts[1] if len(parts) > 1 else ""
            section_map = {
                "architecture": "Architecture",
                "decisions": "Decisions (ADRs)",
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
                    ("Overview & Quickstarts", "overview.html"),
                    ("User Guide", "docs/user-guide/index.html"),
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
                    ("Engineering Guidelines", "agents.html"),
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


def render_home_content(out_rel: str) -> tuple[str, list[tuple[int, str, str]], str]:
    """Render the dedicated inviting StatOxide documentation landing page."""
    body = """
<section class="hero">
  <div class="hero-logo">
    <img src="assets/brand/statoxide.svg" alt="StatOxide" class="logo-light" width="340">
    <img src="assets/brand/statoxide-dark.svg" alt="StatOxide" class="logo-dark" width="340">
  </div>
  <p class="hero-tagline"><strong>So we know more. So we know sooner.</strong></p>
  <p class="hero-sub">
    Pure-Rust statistical computing with composable three-paradigm inference,
    zero-copy Python &amp; R surfaces, and an R-to-Rust compiler.
  </p>
  <div class="pill-row">
    <span class="pill">MIT OR Apache-2.0</span>
    <span class="pill pill-accent">v0.6.0</span>
    <span class="pill">20 Pure-Rust Crates</span>
    <span class="pill">#![forbid(unsafe_code)] (19/20 crates)</span>
  </div>
  <div class="cta-row">
    <a class="btn btn-primary" href="docs/user-guide/index.html">Read User Guide</a>
    <a class="btn btn-secondary" href="docs/verification/index.html">Verification Corpus (V1–V18)</a>
    <a class="btn btn-secondary" href="crates/so-autodiff/index.html">Standalone so-autodiff</a>
    <a class="btn btn-ghost" href="overview.html">Full Capability Matrix</a>
  </div>
</section>

<section class="metrics-grid" aria-label="Verified ecosystem metrics">
  <div class="metric-card"><div class="metric-val">20</div><div class="metric-lbl">Workspace Crates</div></div>
  <div class="metric-card"><div class="metric-val">137</div><div class="metric-lbl">External Deps (0 <code>rand</code>)</div></div>
  <div class="metric-card"><div class="metric-val">527</div><div class="metric-lbl">Rust Tests Passing</div></div>
  <div class="metric-card"><div class="metric-val">607</div><div class="metric-lbl">Live Oracles (0 xfail)</div></div>
  <div class="metric-card"><div class="metric-val">1,580</div><div class="metric-lbl">Native R Tests</div></div>
  <div class="metric-card"><div class="metric-val">15</div><div class="metric-lbl">Python &amp; R Submodules</div></div>
</section>

<h2 id="explore-statoxide">Explore StatOxide<a class="anchor-link" href="#explore-statoxide">#</a></h2>
<div class="card-grid">
  <a class="card" href="docs/user-guide/index.html">
    <h3>Multi-Surface Quickstarts</h3>
    <p>Install and run Rust (<code>statoxide</code>), Python (<code>abi3</code> + Arrow PyCapsule), R (<code>r-statoxide</code>), and <code>so-r2</code> across all 9 modeling domains.</p>
  </a>
  <a class="card" href="docs/verification/composable-inference-and-resampling.html">
    <h3>Composable Inference (<code>so-infer</code>)</h3>
    <p>Multi-stage pullbacks (<code>OlsStage</code>, <code>LogitStage</code>, external plugins), DML/HDFE/Cox PH bridges, <code>HC0</code>/<code>CR0</code>/<code>HAC</code>/<code>DriscollKraay</code>, <code>BlockBootstrapPlan</code>, <code>PosteriorEstimate</code>, and <code>EvidenceReport</code>.</p>
  </a>
  <a class="card" href="docs/verification/adversarial-numerical-boundaries.html">
    <h3>Verification Corpus (V1–V18)</h3>
    <p>Eighteen mathematically proven adversarial boundary benchmarks: BCa pole crossing, TOMS 708/Temme <code>betainc</code>, explicit-<code>Par</code> linalg, paired <code>BlockBootstrapPlan</code>, cross-domain DML/HDFE/Cox, and hot-loop primitives.</p>
  </a>
  <a class="card" href="crates/so-autodiff/index.html">
    <h3>Standalone <code>so-autodiff</code></h3>
    <p>Pure-Rust <code>Dual</code>/<code>HyperDual</code>, static compiled reverse <code>CompiledGraph</code> with zero-alloc <code>EvalWorkspace</code>, reverse Cholesky pullback, and exact <code>O(|G|)</code> HVP.</p>
  </a>
  <a class="card" href="crates/so-r2/index.html">
    <h3><code>so-r2</code> R-to-Rust Compiler</h3>
    <p>Zero-C-dep compiler translating unmodified R estimators with automatic <code>so-autodiff</code> gradients and opt-in <code>--infer-adapter</code> wrappers (26/26 tests).</p>
  </a>
  <a class="card" href="docs/developer/architecture/overview.html">
    <h3>3-Tier Workspace Architecture</h3>
    <p>Mechanically enforced acyclic <code>kernel &rarr; domain &rarr; surface</code> DAG, zero-copy memory model, ADRs 001–003, and 17 crate specifications.</p>
  </a>
</div>

<h2 id="install-surfaces">Install Across Surfaces<a class="anchor-link" href="#install-surfaces">#</a></h2>
<div class="install-grid">
  <div class="install-card">
    <div class="install-head">Rust (crates.io) &bull; <a href="crates/statoxide/index.html">README</a></div>
    <pre><code>cargo add statoxide</code></pre>
  </div>
  <div class="install-card">
    <div class="install-head">Python (PyPI) &bull; <a href="py-statoxide/index.html">README</a></div>
    <pre><code>pip install statoxide</code></pre>
  </div>
  <div class="install-card">
    <div class="install-head">R (R-universe) &bull; <a href="https://github.com/EthanNOV56/r-statoxide" target="_blank" rel="noopener noreferrer">r-statoxide</a></div>
    <pre><code>install.packages("statoxide", repos = c("https://ethannov56.r-universe.dev", "https://cloud.r-project.org"))</code></pre>
  </div>
  <div class="install-card">
    <div class="install-head">R-to-Rust Compiler &bull; <a href="crates/so-r2/index.html">README</a></div>
    <pre><code>cargo install so-r2</code></pre>
  </div>
</div>

<h2 id="verification-highlights">Verification Highlights (V1–V18)<a class="anchor-link" href="#verification-highlights">#</a></h2>
<div class="table-wrap">
  <table>
    <thead>
      <tr><th>ID</th><th>Boundary / Proof</th><th>Verified Guarantee</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>V1</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v1-multi-stage-nonlinear-pullback-frozen-stage-1-se-collapse">Multi-Stage Pullback</a></td><td>Exact weighted-QR pullbacks eliminate 2x–5.5x frozen-Stage-1 SE error; <code>&lt; 1e-12</code> vs stacked LU</td></tr>
      <tr><td><strong>V2</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v2-multi-contrast-streaming-vs-squared-meat-underflowoverflow">Multi-Contrast Streaming</a></td><td>Row-tiled <code>OnlineScaledHypot</code> &amp; 2176-bit CR0 superaccumulator avoid <code>1e-170</code> squared-meat underflow</td></tr>
      <tr><td><strong>V3</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v3-hdfe-shared-demeaning-preconditions-gram-inflation">HDFE Preconditions</a></td><td><code>PreparedFeOls</code> prevents NaN/singleton Gram inflation; 0-ULP weight scaling over <code>[1e-200, 1e200]</code></td></tr>
      <tr><td><strong>V4</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v4-anchored-two-stack-rolling-qr-causal-recursive-ls">Rolling QR &amp; Causal RLS</a></td><td>6.4x–112.3x faster rolling OLS (<code>&lt; 1e-12</code> post-<code>1e300</code> recovery); 0-ULP causal Givens-QR prefix invariance</td></tr>
      <tr><td><strong>V5</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v5-bca-acceleration-bound-monotone-pole-crossing">BCa Pole Guard &amp; <code>SoRng</code></a></td><td>Pure-Rust ChaCha8 <code>SoRng</code>; rejects outside-hull <code>p0</code> and <code>1 - a*(z0+z) &lt;= 0</code> pole crossing loudly</td></tr>
      <tr><td><strong>V6</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v6-om-scratch-paired-resamplingplan-large-offset-jackknife_deltas"><code>O(m)</code> Paired Bootstrap</a></td><td><code>624 KiB</code> peak RAM vs <code>156.4 MiB</code> materialized (250.7x lower); centered <code>jackknife_deltas</code> safe at <code>1e13</code></td></tr>
      <tr><td><strong>V7</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v7-asymmetric-cross-equation-hac-subgroup-zero-padding-quadraticspectral-psdtaylor">2-Stage HAC &amp; QS PSD</a></td><td>Calendar zero-padding, full-lag Bochner PSD <code>QuadraticSpectral</code> + 4-term Taylor; <code>&lt; 1e-13</code> vs R/statsmodels</td></tr>
      <tr><td><strong>V8</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v8-joint-posterior-pairing-stuck-chain-fft-ess-cauchy-ratio-guard">Posterior Pairing &amp; ESS</a></td><td>Nominal <code>PosteriorDrawPlan</code>, constant-chain <code>ess_bulk == 1.0</code> short-circuit, Cauchy ratio guard</td></tr>
      <tr><td><strong>V9</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v9-structured-evidencereport-epistemic-split-zero-leak-audit"><code>EvidenceReport</code> v1</a></td><td>Strict epistemic split (<code>verified_checks</code> vs <code>unverified_assumptions</code>) with zero raw-data leakage</td></tr>
      <tr><td><strong>V10</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v10-so-r2-automatic-ad-lowering-infer-adapter-kernel-only-plugin-decoupling"><code>so-r2</code> &amp; External Plugins</a></td><td>10-estimator mature-R 3-way triangulation, <code>--infer-adapter</code>, and kernel-only external plugin rlib proof</td></tr>
      <tr><td><strong>V11</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v11-tail-accurate-regularized-beta-and-student-t-asymptotics">TOMS 708 / Temme <code>betainc</code></a></td><td>Even-contracted Jacobi CF, 5th-order Temme &amp; rising-Pochhammer <code>StudentT</code> tails up to <code>df = 1e200</code></td></tr>
      <tr><td><strong>V12</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v12-equilibrated-moments-correlations-and-covariance-shrinkage">Equilibrated Stats &amp; Shrinkage</a></td><td>Power-of-two equilibrated moments, correlations &amp; <code>ledoit_wolf_cov</code> / <code>oas_cov</code> across <code>1e±100</code></td></tr>
      <tr><td><strong>V13</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v13-continuous-ridge-rank-truncation-and-gram-matrix-regularization">Ridge Rank &amp; Gram CV</a></td><td>Continuous SVD Ridge truncation at <code>lambda &gt;= 0</code> + <code>O(p^2)</code> equilibrated Gram ElasticNet CV (<code>0.1198 ms</code>)</td></tr>
      <tr><td><strong>V14</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v14-explicit-parallelism-linear-algebra-and-nested-rayon-guard">Explicit-<code>Par</code> Linalg Guard</a></td><td>Direct <code>faer::linalg</code> <code>_with_par</code> + outer-Rayon guard; <code>SvdSolver(2000x38)</code> <code>530.6 ms -&gt; 1.09–1.52 ms</code></td></tr>
      <tr><td><strong>V15</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v15-paired-block-and-panel-bootstrap-bob-acf-and-streaming-mcsspa">Block/Panel Boot &amp; BoB-ACF</a></td><td><code>BlockBootstrapPlan</code> (<code>PanelTimeBlock</code>), BCa rejection, Künsch BoB-ACF &amp; streaming SPA/MCS (<code>152.6 MiB</code> saved)</td></tr>
      <tr><td><strong>V16</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v16-cross-domain-composable-inference-for-dml-hdfe-and-cox-ph">Cross-Domain DML/HDFE/Cox</a></td><td>Cluster-fold DML + ATTE orthogonality, <code>PreparedFeOls</code> Conley–Taber, Cox Efron/Breslow Lin–Wei (<code>&lt;= 1e-16</code> vs R)</td></tr>
      <tr><td><strong>V17</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v17-workspace-wide-legacy-numerical-boundary-sweep">31-Bug Legacy Sweep</a></td><td>3-regime <code>NoncentralF</code> (<code>14 s -&gt; 0.0 ms</code>), 80-digit Frank copula, zero-weight WLS/GLM/CR2, IV/SEM/Bayes hardening</td></tr>
      <tr><td><strong>V18</strong></td><td><a href="docs/verification/adversarial-numerical-boundaries.html#v18-hot-loop-primitives-low-rank-or-nan-shrinkage-and-hannan-rissanen-arma">Hot-Loop Primitives &amp; HR-ARMA</a></td><td><code>quantile_sorted</code> (<code>25.88 ns</code>), <code>pearson_corr</code> (<code>0.864 us</code>), <code>hac_mean_test</code> (<code>1.438 us</code>), low-rank LW, HR-ARMA (<code>36.58 us</code>)</td></tr>
    </tbody>
  </table>
</div>
"""
    toc = [
        (2, "explore-statoxide", "Explore StatOxide"),
        (2, "install-surfaces", "Install Across Surfaces"),
        (2, "verification-highlights", "Verification Highlights (V1–V18)"),
    ]
    plain = (
        "StatOxide statistical computing in pure Rust composable inference "
        "so-infer so-autodiff so-r2 verification corpus V1-V18 Python R crates"
    )
    _ = out_rel
    return body, toc, plain


def render_shell(
    page: DocPage,
    body_html: str,
    toc: list[tuple[int, str, str]],
    nav_groups: list[NavGroup],
) -> str:
    """Wrap rendered page content in the responsive StatOxide documentation layout."""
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

    breadcrumb = ""
    if not page.is_home:
        breadcrumb = (
            '<nav class="breadcrumb" aria-label="Breadcrumb">'
            f'<a href="{html.escape(home_href, quote=True)}">Home</a>'
            f"<span>/</span><span>{html.escape(page.section)}</span>"
            "</nav>"
        )

    page_title = (
        page.title if page.is_home else f"{page.title} — StatOxide Docs"
    )

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="auto">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(page_title)}</title>
  <meta name="description" content="StatOxide: Pure-Rust statistical computing with composable inference, zero-copy Python and R surfaces, and the so-r2 compiler.">
  <link rel="icon" type="image/svg+xml" href="{html.escape(favicon, quote=True)}">
  <link rel="stylesheet" href="{html.escape(css_href, quote=True)}">
  <script>
    (function() {{
      var t = localStorage.getItem("so-theme");
      if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
    }})();
  </script>
</head>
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
  --bg-code: #f3f6fa;
  --border: #dfe5ee;
  --text: #102c4c;
  --text-muted: #4a607a;
  --accent: #ff572b;
  --accent-soft: rgba(255, 87, 43, 0.10);
  --link: #0f4c81;
  --link-hover: #ff572b;
  --tok-kw: #9b2c2c;
  --tok-ty: #1a5678;
  --tok-str: #1f6f43;
  --tok-num: #b45309;
  --tok-cm: #64748b;
  --shadow: 0 6px 20px rgba(16, 44, 76, 0.08);
  --topbar-h: 58px;
  --sidebar-w: 272px;
  --toc-w: 224px;
}

@media (prefers-color-scheme: dark) {
  :root[data-theme="auto"] {
    --bg: #0b1320;
    --bg-subtle: #111b2e;
    --bg-code: #152136;
    --border: #23324d;
    --text: #e6eefc;
    --text-muted: #9eb0cb;
    --accent: #ff7048;
    --accent-soft: rgba(255, 112, 72, 0.14);
    --link: #7dc4ff;
    --link-hover: #ff7048;
    --tok-kw: #ff8c6b;
    --tok-ty: #7dc4ff;
    --tok-str: #7ee2a8;
    --tok-num: #f6c177;
    --tok-cm: #7f92b0;
    --shadow: 0 8px 26px rgba(0, 0, 0, 0.45);
  }
}

:root[data-theme="dark"] {
  --bg: #0b1320;
  --bg-subtle: #111b2e;
  --bg-code: #152136;
  --border: #23324d;
  --text: #e6eefc;
  --text-muted: #9eb0cb;
  --accent: #ff7048;
  --accent-soft: rgba(255, 112, 72, 0.14);
  --link: #7dc4ff;
  --link-hover: #ff7048;
  --tok-kw: #ff8c6b;
  --tok-ty: #7dc4ff;
  --tok-str: #7ee2a8;
  --tok-num: #f6c177;
  --tok-cm: #7f92b0;
  --shadow: 0 8px 26px rgba(0, 0, 0, 0.45);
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
  cursor: pointer;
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
  background: var(--bg);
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
.prose code {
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
  border-radius: 5px;
  padding: 0.15rem 0.5rem;
  font-size: 0.74rem;
  cursor: pointer;
}
.copy-btn:hover { color: var(--accent); border-color: var(--accent); }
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

.table-wrap { overflow-x: auto; margin: 1.15rem 0; border: 1px solid var(--border); border-radius: 10px; }
table { width: 100%; border-collapse: collapse; font-size: 0.89rem; }
th, td { padding: 0.58rem 0.78rem; border-bottom: 1px solid var(--border); vertical-align: top; }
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

/* Home page components */
.hero { text-align: center; padding: 1.5rem 0 1.75rem; border-bottom: 1px solid var(--border); }
.hero-logo { margin-bottom: 0.8rem; }
.hero-tagline { font-size: 1.22rem; margin: 0.3rem 0; }
.hero-sub { max-width: 660px; margin: 0.45rem auto 1.1rem; color: var(--text-muted); }
.pill-row { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.5rem; margin-bottom: 1.25rem; }
.pill {
  font-size: 0.78rem;
  font-weight: 600;
  padding: 0.24rem 0.65rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
}
.pill-accent { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
.cta-row { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.65rem; }
.btn {
  display: inline-block;
  padding: 0.52rem 1rem;
  border-radius: 8px;
  font-size: 0.9rem;
  font-weight: 600;
  text-decoration: none;
}
.btn:hover { text-decoration: none; transform: translateY(-1px); }
.btn-primary { background: var(--accent); color: #ffffff; }
.btn-primary:hover { color: #ffffff; opacity: 0.92; }
.btn-secondary { background: var(--bg-subtle); color: var(--text); border: 1px solid var(--border); }
.btn-secondary:hover { border-color: var(--accent); color: var(--accent); }
.btn-ghost { color: var(--link); }

.metrics-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
  gap: 0.75rem;
  margin: 1.5rem 0 2rem;
}
.metric-card {
  padding: 0.85rem;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--bg-subtle);
  text-align: center;
}
.metric-val { font-size: 1.45rem; font-weight: 700; color: var(--accent); line-height: 1.15; }
.metric-lbl { font-size: 0.78rem; color: var(--text-muted); margin-top: 0.25rem; }

.card-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
  gap: 0.9rem;
  margin: 1rem 0 1.8rem;
}
.card {
  display: block;
  padding: 1.05rem 1.15rem;
  border: 1px solid var(--border);
  border-radius: 12px;
  background: var(--bg-subtle);
  color: var(--text);
  transition: border-color 0.15s ease;
}
.card:hover { border-color: var(--accent); text-decoration: none; }
.card h3 { margin: 0 0 0.4rem; font-size: 1.02rem; color: var(--text); }
.card p { margin: 0; font-size: 0.88rem; color: var(--text-muted); }

.install-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 0.85rem;
  margin: 1rem 0 1.8rem;
}
.install-card {
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
  background: var(--bg-code);
}
.install-head {
  padding: 0.45rem 0.8rem;
  font-size: 0.82rem;
  font-weight: 600;
  background: var(--bg-subtle);
  border-bottom: 1px solid var(--border);
}
.install-card pre { margin: 0; padding: 0.7rem 0.85rem; overflow-x: auto; font-size: 0.84rem; }
.install-card pre code { background: transparent; padding: 0; }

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

@media (max-width: 1180px) {
  .layout { grid-template-columns: var(--sidebar-w) minmax(0, 1fr); }
  .toc { display: none; }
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
}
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

  document.querySelectorAll(".copy-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var pre = btn.closest(".code-wrap") && btn.closest(".code-wrap").querySelector("code");
      if (!pre || !navigator.clipboard) return;
      navigator.clipboard.writeText(pre.textContent || "").then(function () {
        btn.textContent = "Copied";
        setTimeout(function () { btn.textContent = "Copy"; }, 1400);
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
      if (ev.key === "/" && document.activeElement !== input) {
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

    # Copy brand SVGs and PNGs into `out_dir/assets/brand/`
    brand_src = repo_root / "assets" / "brand"
    brand_dst = out_dir / "assets" / "brand"
    brand_dst.mkdir(parents=True, exist_ok=True)
    brand_files: set[str] = set()
    if brand_src.is_dir():
        for asset in sorted(brand_src.iterdir()):
            if asset.is_file() and asset.suffix.lower() in (".svg", ".png"):
                shutil.copy2(asset, brand_dst / asset.name)
                brand_files.add(f"assets/brand/{asset.name}")

    # Emit CSS and JS assets
    (out_dir / "assets" / "style.css").write_text(SITE_CSS, encoding="utf-8")
    (out_dir / "assets" / "site.js").write_text(SITE_JS, encoding="utf-8")

    pages = collect_pages(repo_root)
    src_to_out = {p.src_rel: p.out_rel for p in pages if p.src_rel}
    nav_groups = build_nav_groups(pages)
    search_entries: list[dict[str, Any]] = []

    for page in pages:
        if page.is_home:
            body_html, toc, plain_text = render_home_content(page.out_rel)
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

    for required in ("index.html", "search-index.json", "assets/style.css", "assets/site.js"):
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
