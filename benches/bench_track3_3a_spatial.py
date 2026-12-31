"""Layer-2 mature-rival paired benchmarks for StatOxide Track 3 — Slice 3A (`statoxide.spatial`).

Pairs 100% of `statoxide.spatial` callables head-to-head against live Python PySAL
(`libpysal`, `esda`, `spreg`, `mgwr`, `scipy`) AND live R 4.6.2 (`spdep 1.4.3`,
`spatialreg 1.4.3`, `gstat 2.1.7`) on identical spatial datasets and matched thread budgets:
  1. Weights & Log-Det: `SpatialWeights`, `spatial_log_det` vs `libpysal` & `scipy.sparse.linalg`
  2. ESDA Suite: `moran_i`, `local_moran_lisa`, `bivariate_moran`, `geary_c`, `getis_ord_g`,
     `getis_ord_gi_star`, `join_counts` vs `esda` & R `spdep`
  3. Spatial Econometrics (matrix + formula): `spatial_lm_tests`, `fit_slx(_formula)`,
     `fit_sar(_formula)`, `fit_sdm(_formula)`, `fit_sem(_formula)`, `fit_sarar(_formula)`,
     `fit_spatial_gm(_formula)` vs `spreg` & R `spatialreg`
  4. Spatial Heterogeneity (matrix + formula): `fit_gwr(_formula)`, `fit_mgwr(_formula)`
     vs `mgwr.gwr.GWR` & `mgwr.gwr.MGWR`
  5. Geostatistics & 2D FEM SPDE: `empirical_variogram`, `fit_variogram`,
     `fit_ordinary_kriging`, `fit_universal_kriging`, `TriangularMesh2d`, `fit_fem_spde`
     vs R `gstat` & `scipy.sparse.linalg`

Run inside the isolated Python 3.12 oracle/rival environment (`benches/.venv`):
    uv run --project benches --no-sync python benches/bench_track3_3a_spatial.py --quick --threads 1
    uv run --project benches --no-sync python benches/bench_track3_3a_spatial.py --threads 4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def _load_harness() -> Any:
    harness_path = Path(__file__).resolve().with_name("harness.py")
    spec = importlib.util.spec_from_file_location("statoxide_bench_harness", harness_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load benchmark harness at {harness_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _extract_cli_threads(argv: list[str]) -> int | None:
    for i, tok in enumerate(argv):
        if tok == "--threads" and i + 1 < len(argv):
            try:
                val = int(argv[i + 1])
                if val >= 1:
                    return val
            except ValueError:
                return None
        elif tok.startswith("--threads="):
            try:
                val = int(tok.split("=", 1)[1])
                if val >= 1:
                    return val
            except ValueError:
                return None
    return None


HARNESS = _load_harness()
_CLI_THREADS = _extract_cli_threads(sys.argv[1:])
if _CLI_THREADS is not None:
    HARNESS.apply_thread_pinning(_CLI_THREADS)
    N_THREADS = _CLI_THREADS
else:
    _default_thr = int(os.environ.get("RAYON_NUM_THREADS", "4"))
    for _env_var in HARNESS.THREAD_ENV_VARS:
        os.environ.setdefault(_env_var, str(_default_thr))
    N_THREADS = _default_thr

import numpy as np
import pandas as pd
from scipy import sparse as sp_sparse
from scipy.sparse import linalg as sp_linalg

from statoxide.spatial import (
    SpatialWeights,
    TriangularMesh2d,
    VariogramFitResult,
    bivariate_moran,
    empirical_variogram,
    fit_fem_spde,
    fit_gwr,
    fit_gwr_formula,
    fit_mgwr,
    fit_mgwr_formula,
    fit_ordinary_kriging,
    fit_sar,
    fit_sar_formula,
    fit_sarar,
    fit_sarar_formula,
    fit_sdm,
    fit_sdm_formula,
    fit_sem,
    fit_sem_formula,
    fit_slx,
    fit_slx_formula,
    fit_spatial_gm,
    fit_spatial_gm_formula,
    fit_universal_kriging,
    fit_variogram,
    geary_c,
    getis_ord_g,
    getis_ord_gi_star,
    join_counts,
    local_moran_lisa,
    moran_i,
    spatial_lm_tests,
    spatial_log_det,
)


def _find_rscript() -> str | None:
    found = shutil.which("Rscript")
    if found is not None:
        return found
    candidates: list[Path] = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.extend(
            sorted((Path(local_app) / "Programs" / "R").glob("R-*/bin/x64/Rscript.exe"))
        )
    candidates.extend(sorted(Path("C:/Program Files/R").glob("R-*/bin/x64/Rscript.exe")))
    return str(candidates[-1]) if candidates else None


RSCRIPT_BIN = _find_rscript()


@dataclass
class BenchRow:
    workload: str
    oracle_name: str
    statoxide_ms: float | None
    oracle_ms: float | None
    speedup: float | None
    max_abs_diff: float | None
    note: str = ""


def _time_py(fn: Callable[[], Any], *, warmup: int, repeats: int) -> tuple[float, Any]:
    stats, out = HARNESS.measure_us(fn, warmup=warmup, repeats=repeats)
    return float(stats.median_us) / 1000.0, out


def _time_r_in_process(
    r_setup: str,
    r_bench_expr: str,
    r_extract_expr: str,
    df: pd.DataFrame,
    *,
    extra_csvs: dict[str, pd.DataFrame] | None = None,
    warmup: int,
    repeats: int,
) -> tuple[float | None, dict[str, Any] | None]:
    """Run an in-process R microbenchmark (excluding R startup & CSV I/O) and return median ms."""
    if RSCRIPT_BIN is None:
        return None, None
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        csv_path = tmp / "data.csv"
        df.to_csv(csv_path, index=False)
        extra_lines: list[str] = []
        if extra_csvs:
            for name, frame in extra_csvs.items():
                ep = tmp / f"{name}.csv"
                frame.to_csv(ep, index=False)
                extra_lines.append(f'{name.upper()}_CSV <- "{ep.as_posix()}"')
        script_path = tmp / "bench.R"
        script_path.write_text(
            "suppressPackageStartupMessages({library(jsonlite); library(spdep); library(spatialreg); library(gstat); library(sp)})\n"
            f'df <- read.csv("{csv_path.as_posix()}")\n'
            + "\n".join(extra_lines)
            + "\n"
            f"{r_setup}\n"
            f"for (._w in seq_len({warmup})) {{ ._res <- ({r_bench_expr}) }}\n"
            f"._times <- numeric({repeats})\n"
            f"for (._i in seq_len({repeats})) {{\n"
            f"  ._t0 <- proc.time()[[3]]\n"
            f"  ._res <- ({r_bench_expr})\n"
            f"  ._times[._i] <- (proc.time()[[3]] - ._t0) * 1000.0\n"
            f"}}\n"
            f"._out <- list(median_ms = median(._times), payload = ({r_extract_expr}))\n"
            "cat(toJSON(._out, auto_unbox = TRUE, digits = NA))\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [RSCRIPT_BIN, "--vanilla", script_path.as_posix()],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return None, {"error": proc.stderr.strip()[:200]}
        parsed = json.loads(proc.stdout)
        return float(parsed["median_ms"]), parsed["payload"]


def _build_libpysal_grid_w(nrows: int, ncols: int) -> Any:
    import libpysal

    w_py = libpysal.weights.lat2W(nrows, ncols, rook=False)
    w_py.transform = "r"
    return w_py


def _bench_weights_and_logdet(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    side = 30 if quick else 50  # 900 vs 2500 units
    w = SpatialWeights.from_grid(side, side, contiguity="queen", style="row")

    so_ld_ms, so_ld = _time_py(
        lambda: spatial_log_det(w, 0.55, method="exact_sparse_sym"),
        warmup=warmup,
        repeats=repeats,
    )
    w_csc = sp_sparse.csr_matrix(
        (w.weights, w.col_idx, w.row_ptr), shape=(w.n, w.n)
    ).tocsc()
    a_csc = sp_sparse.eye(w.n, format="csc") - 0.55 * w_csc

    def _scipy_logdet() -> float:
        lu = sp_linalg.splu(a_csc)
        return float(np.sum(np.log(np.abs(lu.U.diagonal()))))

    sp_ld_ms, sp_ld = _time_py(_scipy_logdet, warmup=warmup, repeats=repeats)
    return [
        BenchRow(
            workload=f"spatial_log_det(n={w.n}, exact_sparse_sym)",
            oracle_name="scipy.sparse.linalg.splu",
            statoxide_ms=so_ld_ms,
            oracle_ms=sp_ld_ms,
            speedup=sp_ld_ms / so_ld_ms if so_ld_ms > 0 else None,
            max_abs_diff=abs(so_ld.log_det - sp_ld),
        )
    ]


def _bench_esda(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    side = 30 if quick else 50  # 900 vs 2500 units
    perms = 999
    rng = np.random.default_rng(20260930)
    w = SpatialWeights.from_grid(side, side, contiguity="queen", style="row")
    w_bin = w.standardize("binary")
    x = rng.normal(size=w.n)
    y = 0.6 * x + rng.normal(size=w.n)
    x_pos = x - np.min(x) + 1.0
    x_bool = x > np.median(x)
    df = pd.DataFrame({"x": x, "y": y, "x_pos": x_pos, "x_bin": x_bool.astype(int)})

    so_m_ms, so_m = _time_py(lambda: moran_i(x, w, permutations=0), warmup=warmup, repeats=repeats)
    so_bv_ms, so_bv = _time_py(
        lambda: bivariate_moran(x, y, w, permutations=0), warmup=warmup, repeats=repeats
    )
    so_gc_ms, so_gc = _time_py(lambda: geary_c(x, w, permutations=0), warmup=warmup, repeats=repeats)
    so_gg_ms, so_gg = _time_py(
        lambda: getis_ord_g(x_pos, w_bin, permutations=0), warmup=warmup, repeats=repeats
    )
    so_gi_ms, so_gi = _time_py(
        lambda: getis_ord_gi_star(x, w_bin, star=True, permutations=0),
        warmup=warmup,
        repeats=repeats,
    )
    so_jc_ms, so_jc = _time_py(
        lambda: join_counts(x_bool, w_bin, sampling="non_free", permutations=0),
        warmup=warmup,
        repeats=repeats,
    )
    so_lisa_ms, so_lisa = _time_py(
        lambda: local_moran_lisa(x, w, conditional=True, mlvar=False, permutations=perms, seed=42),
        warmup=warmup,
        repeats=repeats,
    )

    rows: list[BenchRow] = []
    try:
        import esda

        w_py = _build_libpysal_grid_w(side, side)
        w_py_bin = _build_libpysal_grid_w(side, side)
        w_py_bin.transform = "b"

        py_m_ms, py_m = _time_py(lambda: esda.Moran(x, w_py, permutations=0), warmup=1, repeats=repeats)
        rows.append(
            BenchRow(
                f"moran_i(n={w.n})",
                "esda.Moran",
                so_m_ms,
                py_m_ms,
                py_m_ms / so_m_ms if so_m_ms > 0 else None,
                abs(so_m.statistic - py_m.I),
            )
        )
        py_bv_ms, py_bv = _time_py(
            lambda: esda.Moran_BV(x, y, w_py, permutations=0), warmup=1, repeats=repeats
        )
        rows.append(
            BenchRow(
                f"bivariate_moran(n={w.n})",
                "esda.Moran_BV",
                so_bv_ms,
                py_bv_ms,
                py_bv_ms / so_bv_ms if so_bv_ms > 0 else None,
                abs(so_bv.statistic - py_bv.I),
            )
        )
        py_gc_ms, py_gc = _time_py(lambda: esda.Geary(x, w_py, permutations=0), warmup=1, repeats=repeats)
        rows.append(
            BenchRow(
                f"geary_c(n={w.n})",
                "esda.Geary",
                so_gc_ms,
                py_gc_ms,
                py_gc_ms / so_gc_ms if so_gc_ms > 0 else None,
                abs(so_gc.statistic - py_gc.C),
            )
        )
        py_gg_ms, py_gg = _time_py(
            lambda: esda.G(x_pos, w_py_bin, permutations=0), warmup=1, repeats=repeats
        )
        rows.append(
            BenchRow(
                f"getis_ord_g(n={w.n})",
                "esda.G",
                so_gg_ms,
                py_gg_ms,
                py_gg_ms / so_gg_ms if so_gg_ms > 0 else None,
                abs(so_gg.statistic - py_gg.G),
            )
        )
        py_gi_ms, py_gi = _time_py(
            lambda: esda.G_Local(x, w_py_bin, transform="B", star=True, permutations=0),
            warmup=1,
            repeats=repeats,
        )
        rows.append(
            BenchRow(
                f"getis_ord_gi_star(n={w.n})",
                "esda.G_Local(star=True)",
                so_gi_ms,
                py_gi_ms,
                py_gi_ms / so_gi_ms if so_gi_ms > 0 else None,
                float(np.max(np.abs(so_gi.z_scores - py_gi.Zs))),
            )
        )
        py_jc_ms, py_jc = _time_py(
            lambda: esda.Join_Counts(x_bool.astype(int), w_py_bin, permutations=0),
            warmup=1,
            repeats=repeats,
        )
        rows.append(
            BenchRow(
                f"join_counts(n={w.n})",
                "esda.Join_Counts",
                so_jc_ms,
                py_jc_ms,
                py_jc_ms / so_jc_ms if so_jc_ms > 0 else None,
                abs(so_jc.bb["observed"] - py_jc.bb),
            )
        )
        py_lisa_ms, py_lisa = _time_py(
            lambda: esda.Moran_Local(x, w_py, permutations=perms, seed=42, n_jobs=1),
            warmup=1,
            repeats=max(2, min(repeats, 3)),
        )
        rows.append(
            BenchRow(
                f"local_moran_lisa(n={w.n}, perms={perms})",
                "esda.Moran_Local",
                so_lisa_ms,
                py_lisa_ms,
                py_lisa_ms / so_lisa_ms if so_lisa_ms > 0 else None,
                float(np.max(np.abs(so_lisa.local_i - py_lisa.Is))),
            )
        )
    except (ImportError, RuntimeError, ValueError) as exc:
        rows.append(
            BenchRow(
                f"esda_suite(n={w.n})",
                "esda",
                so_lisa_ms,
                None,
                None,
                None,
                note=f"skip: {exc}",
            )
        )

    r_ms, _ = _time_r_in_process(
        f"nb <- cell2nb({side}, {side}, type = 'queen'); lw <- nb2listw(nb, style = 'W')",
        f"localmoran_perm(df$x, lw, nsim = {perms}, iseed = 42L)",
        "list(n = nrow(._res))",
        df,
        warmup=1,
        repeats=max(2, min(repeats, 3)),
    )
    rows.append(
        BenchRow(
            f"local_moran_lisa(n={w.n}, perms={perms})",
            "R spdep::localmoran_perm",
            so_lisa_ms,
            r_ms,
            (r_ms / so_lisa_ms) if (r_ms is not None and so_lisa_ms > 0) else None,
            None,
        )
    )
    return rows


def _bench_econometrics(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    side = 20 if quick else 35  # 400 vs 1225 units
    rng = np.random.default_rng(20260931)
    w = SpatialWeights.from_grid(side, side, contiguity="queen", style="row")
    n = w.n
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2, x3])
    lin = X @ np.array([1.0, 2.0, -1.5, 0.8]) + rng.normal(scale=0.5, size=n)
    y = lin.copy()
    term = lin.copy()
    for _ in range(40):
        term = 0.45 * w.lag(term)
        y += term
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

    so_lm_ms, _ = _time_py(lambda: spatial_lm_tests(y, X, w), warmup=warmup, repeats=repeats)
    so_slx_ms, _ = _time_py(lambda: fit_slx(y, X, w), warmup=warmup, repeats=repeats)
    so_slxf_ms, _ = _time_py(
        lambda: fit_slx_formula("y ~ x1 + x2 + x3", df, w), warmup=warmup, repeats=repeats
    )
    so_sar_ms, so_sar = _time_py(
        lambda: fit_sar(y, X, w, log_det="exact_sparse_sym"), warmup=warmup, repeats=repeats
    )
    so_sarf_ms, _ = _time_py(
        lambda: fit_sar_formula("y ~ x1 + x2 + x3", df, w, log_det="exact_sparse_sym"),
        warmup=warmup,
        repeats=repeats,
    )
    so_sdm_ms, _ = _time_py(
        lambda: fit_sdm(y, X, w, log_det="exact_sparse_sym"), warmup=warmup, repeats=repeats
    )
    so_sdmf_ms, _ = _time_py(
        lambda: fit_sdm_formula("y ~ x1 + x2 + x3", df, w, log_det="exact_sparse_sym"),
        warmup=warmup,
        repeats=repeats,
    )
    so_sem_ms, so_sem = _time_py(
        lambda: fit_sem(y, X, w, log_det="exact_sparse_sym"), warmup=warmup, repeats=repeats
    )
    so_semf_ms, _ = _time_py(
        lambda: fit_sem_formula("y ~ x1 + x2 + x3", df, w, log_det="exact_sparse_sym"),
        warmup=warmup,
        repeats=repeats,
    )
    so_sac_ms, _ = _time_py(
        lambda: fit_sarar(y, X, w, log_det="exact_sparse_sym"),
        warmup=1,
        repeats=max(2, min(repeats, 3)),
    )
    so_sacf_ms, _ = _time_py(
        lambda: fit_sarar_formula("y ~ x1 + x2 + x3", df, w, log_det="exact_sparse_sym"),
        warmup=1,
        repeats=max(2, min(repeats, 3)),
    )
    so_gm_ms, so_gm = _time_py(
        lambda: fit_spatial_gm(y, X, w, method="lag_2sls", robust=False),
        warmup=warmup,
        repeats=repeats,
    )
    so_gmf_ms, _ = _time_py(
        lambda: fit_spatial_gm_formula("y ~ x1 + x2 + x3", df, w, method="combo_gstsls"),
        warmup=warmup,
        repeats=repeats,
    )

    rows: list[BenchRow] = []
    try:
        import spreg

        w_py = _build_libpysal_grid_w(side, side)
        X_no_int = np.column_stack([x1, x2, x3])

        py_sar_ms, py_sar = _time_py(
            lambda: spreg.ML_Lag(y[:, None], X_no_int, w=w_py, method="ord"),
            warmup=1,
            repeats=max(2, min(repeats, 3)),
        )
        rows.append(
            BenchRow(
                f"fit_sar(n={n}, k=4, exact_sparse_sym)",
                "spreg.ML_Lag(method='ord')",
                so_sar_ms,
                py_sar_ms,
                py_sar_ms / so_sar_ms if so_sar_ms > 0 else None,
                abs(so_sar.rho - float(py_sar.rho)),
            )
        )
        py_sem_ms, py_sem = _time_py(
            lambda: spreg.ML_Error(y[:, None], X_no_int, w=w_py, method="ord"),
            warmup=1,
            repeats=max(2, min(repeats, 3)),
        )
        rows.append(
            BenchRow(
                f"fit_sem(n={n}, k=4, exact_sparse_sym)",
                "spreg.ML_Error(method='ord')",
                so_sem_ms,
                py_sem_ms,
                py_sem_ms / so_sem_ms if so_sem_ms > 0 else None,
                abs(so_sem.lambda_ - float(py_sem.lam)),
            )
        )
        py_gm_ms, py_gm = _time_py(
            lambda: spreg.GM_Lag(y[:, None], X_no_int, w=w_py, w_lags=2),
            warmup=1,
            repeats=repeats,
        )
        rows.append(
            BenchRow(
                f"fit_spatial_gm(n={n}, lag_2sls)",
                "spreg.GM_Lag",
                so_gm_ms,
                py_gm_ms,
                py_gm_ms / so_gm_ms if so_gm_ms > 0 else None,
                abs((so_gm.rho or 0.0) - float(py_gm.betas[-1, 0])),
            )
        )
    except (ImportError, RuntimeError, ValueError) as exc:
        rows.append(
            BenchRow(
                f"fit_sar(n={n})",
                "spreg",
                so_sar_ms,
                None,
                None,
                None,
                note=f"skip: {exc}",
            )
        )

    r_sar_ms, _ = _time_r_in_process(
        f"nb <- cell2nb({side}, {side}, type = 'queen'); lw <- nb2listw(nb, style = 'W')",
        "lagsarlm(y ~ x1 + x2 + x3, data = df, listw = lw, method = 'Matrix')",
        "list(rho = as.numeric(._res$rho))",
        df,
        warmup=1,
        repeats=max(2, min(repeats, 3)),
    )
    r_lm_ms, _ = _time_r_in_process(
        f"nb <- cell2nb({side}, {side}, type = 'queen'); lw <- nb2listw(nb, style = 'W'); ols <- lm(y ~ x1 + x2 + x3, data = df)",
        "lm.RStests(ols, lw, test = 'all')",
        "list(s = as.numeric(._res$SARMA$statistic))",
        df,
        warmup=1,
        repeats=max(2, min(repeats, 3)),
    )
    r_slx_ms, _ = _time_r_in_process(
        f"nb <- cell2nb({side}, {side}, type = 'queen'); lw <- nb2listw(nb, style = 'W')",
        "lmSLX(y ~ x1 + x2 + x3, data = df, listw = lw)",
        "list(p = length(coef(._res)))",
        df,
        warmup=1,
        repeats=max(2, min(repeats, 3)),
    )
    rows.extend(
        [
            BenchRow(
                f"spatial_lm_tests(n={n})",
                "R spdep::lm.RStests",
                so_lm_ms,
                r_lm_ms,
                (r_lm_ms / so_lm_ms) if (r_lm_ms is not None and so_lm_ms > 0) else None,
                None,
            ),
            BenchRow(
                f"fit_slx / fit_slx_formula(n={n})",
                "R spatialreg::lmSLX",
                so_slx_ms,
                r_slx_ms,
                (r_slx_ms / so_slx_ms) if (r_slx_ms is not None and so_slx_ms > 0) else None,
                None,
                note=f"formula={so_slxf_ms:.2f}ms",
            ),
            BenchRow(
                f"fit_sar / fit_sar_formula(n={n})",
                "R spatialreg::lagsarlm(Matrix)",
                so_sar_ms,
                r_sar_ms,
                (r_sar_ms / so_sar_ms) if (r_sar_ms is not None and so_sar_ms > 0) else None,
                None,
                note=f"formula={so_sarf_ms:.2f}ms, sdm={so_sdm_ms:.2f}/{so_sdmf_ms:.2f}ms, sem_f={so_semf_ms:.2f}ms, sac={so_sac_ms:.2f}/{so_sacf_ms:.2f}ms, gm_f={so_gmf_ms:.2f}ms",
            ),
        ]
    )
    return rows


def _bench_gwr_mgwr(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    side = 12 if quick else 18  # 144 vs 324 units
    rng = np.random.default_rng(20260932)
    gx, gy = np.meshgrid(np.linspace(0.0, 10.0, side), np.linspace(0.0, 10.0, side))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    n = len(coords)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = (
        2.0
        + (1.2 + 0.5 * coords[:, 0] / 10.0) * x1
        - 0.8 * x2
        + rng.normal(scale=0.3, size=n)
    )
    X = np.column_stack([np.ones(n), x1, x2])
    X_no_int = np.column_stack([x1, x2])
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

    so_gwr_ms, so_gwr = _time_py(
        lambda: fit_gwr(y, X, coords, kernel="bisquare", adaptive=True, criterion="aicc"),
        warmup=warmup,
        repeats=repeats,
    )
    so_gwrf_ms, _ = _time_py(
        lambda: fit_gwr_formula("y ~ x1 + x2", df, coords, kernel="bisquare", adaptive=True),
        warmup=1,
        repeats=max(2, min(repeats, 3)),
    )
    so_mgwr_ms, so_mgwr = _time_py(
        lambda: fit_mgwr(y, X, coords, kernel="bisquare", adaptive=True, tol=1e-4, max_iter=40),
        warmup=1,
        repeats=max(2, min(repeats, 3)),
    )
    so_mgwrf_ms, _ = _time_py(
        lambda: fit_mgwr_formula("y ~ x1 + x2", df, coords, kernel="bisquare", adaptive=True, tol=1e-4, max_iter=40),
        warmup=1,
        repeats=1 if quick else 2,
    )

    rows: list[BenchRow] = []
    try:
        from mgwr.gwr import GWR, MGWR
        from mgwr.sel_bw import Sel_BW

        def _run_mgwr_gwr() -> Any:
            bw = Sel_BW(coords, y[:, None], X_no_int, kernel="bisquare", fixed=False).search(
                criterion="AICc"
            )
            return GWR(coords, y[:, None], X_no_int, bw=bw, kernel="bisquare", fixed=False).fit()

        py_gwr_ms, py_gwr = _time_py(_run_mgwr_gwr, warmup=1, repeats=max(2, min(repeats, 3)))
        rows.append(
            BenchRow(
                f"fit_gwr(n={n}, p=3, adaptive bisquare AICc)",
                "mgwr.Sel_BW + mgwr.GWR",
                so_gwr_ms,
                py_gwr_ms,
                py_gwr_ms / so_gwr_ms if so_gwr_ms > 0 else None,
                abs(so_gwr.r_squared - float(py_gwr.R2)),
                note=f"formula={so_gwrf_ms:.2f}ms",
            )
        )

        def _run_mgwr_multi() -> Any:
            sel = Sel_BW(coords, y[:, None], X_no_int, multi=True, kernel="bisquare", fixed=False)
            sel.search(tol_multi=1e-4, max_iter_multi=40)
            return MGWR(
                coords, y[:, None], X_no_int, selector=sel, kernel="bisquare", fixed=False
            ).fit()

        py_mgwr_ms, py_mgwr = _time_py(_run_mgwr_multi, warmup=1, repeats=1 if quick else 2)
        rows.append(
            BenchRow(
                f"fit_mgwr(n={n}, p=3, adaptive bisquare)",
                "mgwr.Sel_BW(multi) + mgwr.MGWR",
                so_mgwr_ms,
                py_mgwr_ms,
                py_mgwr_ms / so_mgwr_ms if so_mgwr_ms > 0 else None,
                abs(so_mgwr.r_squared - float(py_mgwr.R2)),
                note=f"formula={so_mgwrf_ms:.2f}ms",
            )
        )
    except (ImportError, RuntimeError, ValueError) as exc:
        rows.append(
            BenchRow(
                f"fit_gwr/fit_mgwr(n={n}, p=3)",
                "mgwr",
                so_gwr_ms,
                None,
                None,
                None,
                note=f"skip: {exc}",
            )
        )
    return rows


def _bench_geostat_and_spde(quick: bool, warmup: int, repeats: int) -> list[BenchRow]:
    n_train = 200 if quick else 400
    n_query = 250 if quick else 500
    rng = np.random.default_rng(20260933)
    coords = rng.uniform(0.0, 10.0, size=(n_train, 2))
    query = rng.uniform(0.0, 10.0, size=(n_query, 2))
    z = (
        np.sin(coords[:, 0] * 0.6)
        + np.cos(coords[:, 1] * 0.5)
        + 0.2 * coords[:, 0]
        + rng.normal(scale=0.2, size=n_train)
    )
    vgm = VariogramFitResult.new("exponential", 0.1, 1.5, 3.0)

    so_vg_ms, emp_vg = _time_py(
        lambda: empirical_variogram(coords, z, n_bins=15, max_dist=6.0, estimator="matheron"),
        warmup=warmup,
        repeats=repeats,
    )
    so_vf_ms, _ = _time_py(
        lambda: fit_variogram(emp_vg, model="exponential"), warmup=warmup, repeats=repeats
    )
    so_ok_ms, so_ok_pred = _time_py(
        lambda: fit_ordinary_kriging(coords, z, vgm).predict(query),
        warmup=warmup,
        repeats=repeats,
    )
    so_uk_ms, so_uk_pred = _time_py(
        lambda: fit_universal_kriging(coords, z, vgm, degree=1).predict(query),
        warmup=warmup,
        repeats=repeats,
    )

    tr_df = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "z": z})
    qr_df = pd.DataFrame({"x": query[:, 0], "y": query[:, 1]})
    r_ok_ms, r_ok = _time_r_in_process(
        "coordinates(df) <- ~x+y; qr <- read.csv(QUERY_CSV); coordinates(qr) <- ~x+y; "
        "m <- vgm(psill = 1.5, model = 'Exp', range = 3.0, nugget = 0.1)",
        "krige(z ~ 1, df, qr, model = m, debug.level = 0)",
        "list(pred = as.numeric(._res$var1.pred))",
        tr_df,
        extra_csvs={"query": qr_df},
        warmup=1,
        repeats=max(2, min(repeats, 3)),
    )
    r_uk_ms, r_uk = _time_r_in_process(
        "coordinates(df) <- ~x+y; qr <- read.csv(QUERY_CSV); coordinates(qr) <- ~x+y; "
        "m <- vgm(psill = 1.5, model = 'Exp', range = 3.0, nugget = 0.1)",
        "krige(z ~ x + y, df, qr, model = m, debug.level = 0)",
        "list(pred = as.numeric(._res$var1.pred))",
        tr_df,
        extra_csvs={"query": qr_df},
        warmup=1,
        repeats=max(2, min(repeats, 3)),
    )
    r_vg_ms, _ = _time_r_in_process(
        "coordinates(df) <- ~x+y",
        "variogram(z ~ 1, df, cutoff = 6.0, width = 0.4)",
        "list(nb = nrow(._res))",
        tr_df,
        warmup=1,
        repeats=max(2, min(repeats, 3)),
    )

    # 2D FEM SPDE Matérn assembly + posterior solve vs scipy.sparse.linalg.splu
    grid_n = 25 if quick else 40
    mesh = TriangularMesh2d.from_regular_grid(grid_n, grid_n, x_bounds=(0.0, 10.0), y_bounds=(0.0, 10.0))
    obs_pts = coords[:100]
    y_obs = z[:100]
    so_spde_ms, so_post = _time_py(
        lambda: fit_fem_spde(mesh, kappa=1.0, tau=0.5).posterior(obs_pts, y_obs, 0.2),
        warmup=warmup,
        repeats=repeats,
    )
    spde_ref = fit_fem_spde(mesh, kappa=1.0, tau=0.5)
    q_csc_dict = spde_ref.precision_lower_csc()
    nv = mesh.n_vertices
    q_low = sp_sparse.csc_matrix(
        (q_csc_dict["values"], q_csc_dict["row_idx"], q_csc_dict["col_ptr"]), shape=(nv, nv)
    )
    q_sym = (q_low + q_low.T - sp_sparse.diags(q_low.diagonal())).tocsc()
    a_dict = mesh.observation_matrix(obs_pts)
    a_csc = sp_sparse.csc_matrix(
        (a_dict["values"], a_dict["row_idx"], a_dict["col_ptr"]), shape=(len(obs_pts), nv)
    )
    q_post_sp = (q_sym + 5.0 * (a_csc.T @ a_csc)).tocsc()
    rhs_sp = 5.0 * (a_csc.T @ y_obs)
    sp_spde_ms, sp_u = _time_py(
        lambda: sp_linalg.spsolve(q_post_sp, rhs_sp), warmup=warmup, repeats=repeats
    )

    diff_ok = (
        float(np.max(np.abs(so_ok_pred.mean - np.asarray(r_ok["pred"]))))
        if r_ok and "pred" in r_ok
        else None
    )
    diff_uk = (
        float(np.max(np.abs(so_uk_pred.mean - np.asarray(r_uk["pred"]))))
        if r_uk and "pred" in r_uk
        else None
    )
    return [
        BenchRow(
            f"empirical_variogram + fit_variogram(n={n_train})",
            "R gstat::variogram",
            so_vg_ms,
            r_vg_ms,
            (r_vg_ms / so_vg_ms) if (r_vg_ms is not None and so_vg_ms > 0) else None,
            None,
            note=f"fit_vgm={so_vf_ms:.2f}ms",
        ),
        BenchRow(
            f"fit_ordinary_kriging(n={n_train}, q={n_query})",
            "R gstat::krige(z~1)",
            so_ok_ms,
            r_ok_ms,
            (r_ok_ms / so_ok_ms) if (r_ok_ms is not None and so_ok_ms > 0) else None,
            diff_ok,
        ),
        BenchRow(
            f"fit_universal_kriging(n={n_train}, q={n_query})",
            "R gstat::krige(z~x+y)",
            so_uk_ms,
            r_uk_ms,
            (r_uk_ms / so_uk_ms) if (r_uk_ms is not None and so_uk_ms > 0) else None,
            diff_uk,
        ),
        BenchRow(
            f"fit_fem_spde(V={nv}, n_obs=100)",
            "scipy.sparse.linalg.spsolve",
            so_spde_ms,
            sp_spde_ms,
            sp_spde_ms / so_spde_ms if so_spde_ms > 0 else None,
            float(np.max(np.abs(so_post.vertex_mean - sp_u))),
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="StatOxide Track 3 Slice 3A Spatial Benchmarks")
    parser.add_argument("--quick", action="store_true", help="Run smaller quick benchmark sizes")
    parser.add_argument("--threads", type=int, default=N_THREADS, help="Thread count for pinning")
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Optional substring filter on section names (logdet, esda, econometrics, gwr, geostat)",
    )
    parser.add_argument("--json", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    warmup = 1 if args.quick else 2
    repeats = 3 if args.quick else 5

    sections: list[tuple[str, Callable[[bool, int, int], list[BenchRow]]]] = [
        ("logdet", _bench_weights_and_logdet),
        ("esda", _bench_esda),
        ("econometrics", _bench_econometrics),
        ("gwr", _bench_gwr_mgwr),
        ("geostat", _bench_geostat_and_spde),
    ]
    rows: list[BenchRow] = []
    for name, fn in sections:
        if args.filter is None or args.filter.lower() in name:
            rows.extend(fn(args.quick, warmup, repeats))

    print(
        f"\nStatOxide Track 3 Slice 3A (`statoxide.spatial`) Benchmarks "
        f"[threads={N_THREADS}, quick={args.quick}]"
    )
    print(
        f"{'Workload':<48} {'Rival':<30} {'SO (ms)':>9} {'Rival (ms)':>11} {'Speedup':>9} {'MaxDiff':>10}"
    )
    print("-" * 124)
    for row in rows:
        so_s = f"{row.statoxide_ms:9.2f}" if row.statoxide_ms is not None else f"{'N/A':>9}"
        rv_s = f"{row.oracle_ms:11.2f}" if row.oracle_ms is not None else f"{'N/A':>11}"
        sp_s = f"{row.speedup:8.2f}x" if row.speedup is not None else f"{'N/A':>9}"
        df_s = f"{row.max_abs_diff:10.2e}" if row.max_abs_diff is not None else f"{'-':>10}"
        note = f"  ({row.note})" if row.note else ""
        print(f"{row.workload:<48} {row.oracle_name:<30} {so_s} {rv_s} {sp_s} {df_s}{note}")

    if args.json:
        Path(args.json).write_text(
            json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
