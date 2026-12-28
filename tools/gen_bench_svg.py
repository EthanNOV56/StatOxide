#!/usr/bin/env python3
"""Generate StatOxide 0.8.0 light and dark SVG headline benchmark charts.

Outputs:
    assets/bench/v080-headline-light.svg
    assets/bench/v080-headline-dark.svg

All timings and accuracy metrics come directly from the quiet-host StatOxide
0.8.0 (commit c81aac8, LinearSpan 0.1.6 + ArborSum 0.3.0) portable `--release`
4-thread external-rival benchmark run documented in `docs/BENCHMARKS.md`.
"""

from __future__ import annotations

import dataclasses
import html
import math
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "assets" / "bench"


@dataclasses.dataclass(frozen=True)
class HeadlineRow:
    workload: str
    rival: str
    crate: str
    so_ms: float
    rival_ms: float
    speedup: float
    detail: str


@dataclasses.dataclass(frozen=True)
class ThemePalette:
    name: str
    bg: str
    border: str
    title: str
    subtitle: str
    label: str
    sublabel: str
    grid: str
    ref_line: str
    ref_text: str
    bar_track: str
    bar_start: str
    bar_end: str
    speedup: str
    metrics: str
    pill_bg: str
    pill_text: str
    footer_rule: str
    footer_text: str


HEADLINE_ROWS: tuple[HeadlineRow, ...] = (
    HeadlineRow(
        workload="1D FFT-Binned KDE (N=100k, M=512)",
        rival="scipy.stats.gaussian_kde",
        crate="so-stats",
        so_ms=2.610,
        rival_ms=205.880,
        speedup=78.87,
        detail="2.61 vs 205.9 ms · err 1.3e-05",
    ),
    HeadlineRow(
        workload="Eight Schools NC NUTS (4x2k, wall)",
        rival="pymc.sample (PyTensor)",
        crate="so-bayes",
        so_ms=15.938,
        rival_ms=895.670,
        speedup=56.20,
        detail="15.9 vs 895.7 ms · 28.0x samp",
    ),
    HeadlineRow(
        workload="Exact Tied C-Index (N=50k, Fenwick)",
        rival="lifelines.concordance_index",
        crate="so-survival",
        so_ms=4.211,
        rival_ms=195.060,
        speedup=46.32,
        detail="4.21 vs 195.1 ms · err 0.0e+00",
    ),
    HeadlineRow(
        workload="Profiled REML LMM (N=10k, 200 grps)",
        rival="statsmodels.MixedLM",
        crate="so-reg",
        so_ms=13.644,
        rival_ms=196.346,
        speedup=14.39,
        detail="13.6 vs 196.3 ms · err 7.1e-10",
    ),
    HeadlineRow(
        workload="Multi-Est 2-Way HDFE OLS (18 models)",
        rival="pyfixest.feols (multi)",
        crate="so-panel",
        so_ms=5.036,
        rival_ms=69.606,
        speedup=13.82,
        detail="5.04 vs 69.6 ms · err 3.3e-16",
    ),
    HeadlineRow(
        workload="CausalForestDML + GBDT (N=2k, p=10)",
        rival="econml.CausalForestDML",
        crate="so-causal",
        so_ms=99.224,
        rival_ms=852.100,
        speedup=8.59,
        detail="99.2 vs 852.1 ms · dRMSE 0.022",
    ),
    HeadlineRow(
        workload="Ledoit-Wolf Shrinkage (N=10k, p=30)",
        rival="sklearn.LedoitWolf",
        crate="so-multivar",
        so_ms=0.289,
        rival_ms=1.845,
        speedup=6.39,
        detail="0.29 vs 1.85 ms · err 6.7e-16",
    ),
    HeadlineRow(
        workload="LogReg NUTS D=20 (N=1k, 4x1k, samp)",
        rival="nutpie.sample (Rust NUTS)",
        crate="so-bayes",
        so_ms=140.836,
        rival_ms=297.065,
        speedup=2.11,
        detail="140.8 vs 297.1 ms · 13.8x E2E",
    ),
)

LIGHT_PALETTE = ThemePalette(
    name="light",
    bg="#FFFFFF",
    border="#D9E2EC",
    title="#102C4C",
    subtitle="#4A5F78",
    label="#102C4C",
    sublabel="#5A6F88",
    grid="#E7EEF6",
    ref_line="#8FA3B8",
    ref_text="#4A5F78",
    bar_track="#F3F7FB",
    bar_start="#FF572B",
    bar_end="#E0431A",
    speedup="#D43D15",
    metrics="#3B5068",
    pill_bg="#EEF4FA",
    pill_text="#102C4C",
    footer_rule="#E3EBF3",
    footer_text="#5A6F88",
)

DARK_PALETTE = ThemePalette(
    name="dark",
    bg="#0D1520",
    border="#243447",
    title="#F3F7FF",
    subtitle="#9BB0C9",
    label="#F3F7FF",
    sublabel="#8FA5BF",
    grid="#1B2A3C",
    ref_line="#5D7694",
    ref_text="#9BB0C9",
    bar_track="#152130",
    bar_start="#FF7048",
    bar_end="#FF572B",
    speedup="#FF7B57",
    metrics="#B8C9DD",
    pill_bg="#18283B",
    pill_text="#DCE9F8",
    footer_rule="#1E2F43",
    footer_text="#8FA5BF",
)


def _log_x(val: float, x0: float, width: float, max_val: float = 100.0) -> float:
    clamped = max(1.0, min(max_val, val))
    return x0 + (math.log10(clamped) / math.log10(max_val)) * width


def render_svg(palette: ThemePalette) -> str:
    width = 960
    height = 486
    x_left = 24
    x_plot = 324
    plot_w = 320
    x_speedup = 716
    x_detail = 728
    y_axis = 94
    y_rows_start = 112
    row_h = 40
    bar_h = 18

    font_sans = (
        "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
    )
    font_mono = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

    ticks = (1, 2, 5, 10, 25, 50, 100)
    y_plot_bottom = y_rows_start + len(HEADLINE_ROWS) * row_h - 8

    lines: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" '
            f'aria-labelledby="chart-title-{palette.name} chart-desc-{palette.name}">'
        ),
        (
            f'  <title id="chart-title-{palette.name}">'
            "StatOxide 0.8.0 Cross-Ecosystem Speedup (4T Portable Release)</title>"
        ),
        (
            f'  <desc id="chart-desc-{palette.name}">'
            "Horizontal log-scale bar chart comparing StatOxide 0.8.0 median wall-clock speedup "
            "against eight mature external statistical rivals at symmetric 4 threads.</desc>"
        ),
        "  <defs>",
        f'    <linearGradient id="so-bar-{palette.name}" x1="0%" y1="0%" x2="100%" y2="0%">',
        f'      <stop offset="0%" stop-color="{palette.bar_start}"/>',
        f'      <stop offset="100%" stop-color="{palette.bar_end}"/>',
        "    </linearGradient>",
        "  </defs>",
        (
            f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" '
            f'fill="{palette.bg}" stroke="{palette.border}" stroke-width="1"/>'
        ),
        # Header
        (
            f'  <text x="{x_left}" y="36" fill="{palette.title}" font-family="{font_sans}" '
            'font-size="18" font-weight="700" letter-spacing="-0.2">'
            "StatOxide 0.8.0 &#8212; Cross-Ecosystem Speedup (4T Portable --release)</text>"
        ),
        (
            f'  <text x="{x_left}" y="58" fill="{palette.subtitle}" font-family="{font_sans}" '
            'font-size="12">'
            "Median speedup vs. mature external rivals (log10 scale, higher is faster) "
            "&#183; LinearSpan 0.1.6 + ArborSum 0.3.0</text>"
        ),
        # Right-aligned pill badge
        (
            f'  <rect x="{width - 210}" y="18" width="186" height="24" rx="12" '
            f'fill="{palette.pill_bg}"/>'
        ),
        (
            f'  <text x="{width - 117}" y="34" text-anchor="middle" fill="{palette.pill_text}" '
            f'font-family="{font_mono}" font-size="11" font-weight="600">'
            "8 Rivals &#183; 4T Symmetric</text>"
        ),
    ]

    # Log-scale axis ticks & vertical gridlines
    for tick in ticks:
        tx = _log_x(float(tick), x_plot, plot_w)
        is_base = tick == 1
        stroke = palette.ref_line if is_base else palette.grid
        stroke_w = "1.4" if is_base else "1"
        dash = "" if is_base else ' stroke-dasharray="3 3"'
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{y_axis + 8}" x2="{tx:.1f}" y2="{y_plot_bottom}" '
            f'stroke="{stroke}" stroke-width="{stroke_w}"{dash}/>'
        )
        label_txt = "1x base" if is_base else f"{tick}x"
        anchor = "start" if is_base else "middle"
        lines.append(
            f'  <text x="{tx:.1f}" y="{y_axis}" text-anchor="{anchor}" '
            f'fill="{palette.ref_text}" font-family="{font_mono}" font-size="10.5" '
            f'font-weight="{"600" if is_base else "400"}">{label_txt}</text>'
        )

    # Column headers on right
    lines.append(
        f'  <text x="{x_speedup}" y="{y_axis}" text-anchor="end" fill="{palette.ref_text}" '
        f'font-family="{font_sans}" font-size="10.5" font-weight="600">Speedup</text>'
    )
    lines.append(
        f'  <text x="{x_detail}" y="{y_axis}" text-anchor="start" fill="{palette.ref_text}" '
        f'font-family="{font_sans}" font-size="10.5" font-weight="600">'
        "StatOxide vs. Rival &#183; Accuracy / Note</text>"
    )

    # Data rows
    for idx, row in enumerate(HEADLINE_ROWS):
        ry = y_rows_start + idx * row_h
        bar_y = ry + 4
        bar_end_x = _log_x(row.speedup, x_plot, plot_w)
        bar_w = max(4.0, bar_end_x - x_plot)

        lines.append(
            f'  <text x="{x_left}" y="{ry + 12}" fill="{palette.label}" '
            f'font-family="{font_sans}" font-size="12.5" font-weight="600">'
            f"{html.escape(row.workload)}</text>"
        )
        lines.append(
            f'  <text x="{x_left}" y="{ry + 27}" fill="{palette.sublabel}" '
            f'font-family="{font_sans}" font-size="10.5">'
            f"vs {html.escape(row.rival)} &#183; {html.escape(row.crate)}</text>"
        )
        # Track background
        lines.append(
            f'  <rect x="{x_plot}" y="{bar_y}" width="{plot_w}" height="{bar_h}" rx="4" '
            f'fill="{palette.bar_track}"/>'
        )
        # Filled speedup bar
        lines.append(
            f'  <rect x="{x_plot}" y="{bar_y}" width="{bar_w:.1f}" height="{bar_h}" rx="4" '
            f'fill="url(#so-bar-{palette.name})"/>'
        )
        # Speedup figure
        lines.append(
            f'  <text x="{x_speedup}" y="{bar_y + 13.5}" text-anchor="end" '
            f'fill="{palette.speedup}" font-family="{font_mono}" font-size="13" '
            f'font-weight="700">{row.speedup:.1f}x</text>'
        )
        # Detail text
        lines.append(
            f'  <text x="{x_detail}" y="{bar_y + 13}" text-anchor="start" '
            f'fill="{palette.metrics}" font-family="{font_mono}" font-size="10.5">'
            f"{html.escape(row.detail)}</text>"
        )

    # Footer
    y_rule = height - 48
    lines.extend(
        [
            (
                f'  <line x1="{x_left}" y1="{y_rule}" x2="{width - x_left}" y2="{y_rule}" '
                f'stroke="{palette.footer_rule}" stroke-width="1"/>'
            ),
            (
                f'  <text x="{x_left}" y="{y_rule + 18}" fill="{palette.footer_text}" '
                f'font-family="{font_sans}" font-size="10.5">'
                "Hardware: Intel Core Ultra 9 285H (16C hybrid, runtime AVX2+FMA) &#183; "
                "30 GiB RAM &#183; Linux 7.0.0 x86_64 &#183; rustc 1.100.0 &#183; "
                "Python 3.12.12 (git c81aac8)</text>"
            ),
            (
                f'  <text x="{x_left}" y="{y_rule + 34}" fill="{palette.footer_text}" '
                f'font-family="{font_sans}" font-size="10.5">'
                "Portable --release (zero -C target-cpu=native) &#183; Symmetric 4T budget "
                "(RAYON/OMP/OPENBLAS/MKL/NUMEXPR=4) &#183; Full 1T/4T tables &amp; rival leads: "
                "docs/BENCHMARKS.md</text>"
            ),
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for palette in (LIGHT_PALETTE, DARK_PALETTE):
        svg_text = render_svg(palette)
        ET.fromstring(svg_text)
        out_path = OUT_DIR / f"v080-headline-{palette.name}.svg"
        out_path.write_text(svg_text, encoding="utf-8")
        print(f"Wrote and validated {out_path.relative_to(REPO_ROOT)} ({len(svg_text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
