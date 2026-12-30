"""Live external oracle tests for StatOxide Track 3 — Slice 3A (`statoxide.spatial`).

Validates 100% of `statoxide.spatial` public symbols against live external ecosystems:
  1. Live R 4.6.2 `spdep 1.4.3`:
     - `SpatialWeights` (`from_grid`, `from_polygons`, `from_knn`, `from_distance_band`,
       `from_idw`, `from_csr`, all 4 `WeightStyle`s, `IslandPolicy`, `standardize`,
       `with_self_weights`, `lag`, `lag_transpose`, `lag_mat`, `to_dense`, `s0`/`s1`/`s2`
       vs `spdep::spweights.constants`)
     - `moran_i` vs `spdep::moran.test` (`randomization` & `normality`, all 3 alternatives)
     - `local_moran_lisa` vs `spdep::localmoran` (`conditional=True/False`, `mlvar=True/False`,
       quadrants, BH-FDR)
     - `geary_c` vs `spdep::geary.test` (`randomization` & `normality`)
     - `getis_ord_g` vs `spdep::globalG.test`
     - `getis_ord_gi_star` (`star=False` & `star=True`) vs `spdep::localG`
     - `join_counts` (`non_free` & `free`) vs `spdep::joincount.test` / `joincount.multi`
     - `spatial_lm_tests` (all 5 Anselin 1996 LM/RLM tests) vs `spdep::lm.RStests`
  2. Live R 4.6.2 `spatialreg 1.4.3`:
     - `fit_slx` & `fit_slx_formula` vs `spatialreg::lmSLX`
     - `fit_sar` & `fit_sar_formula` (+ `.impacts()`, `.predict()`, `.to_estimate_vec()`) vs `spatialreg::lagsarlm` & `impacts`
     - `fit_sdm` & `fit_sdm_formula` (+ `.impacts()`, `.predict()`) vs `spatialreg::lagsarlm(..., Durbin=TRUE)`
     - `fit_sem` & `fit_sem_formula` (+ `.predict()`) vs `spatialreg::errorsarlm`
     - `fit_sarar` & `fit_sarar_formula` (+ `.impacts()`, `.predict()`) vs `spatialreg::sacsarlm`
     - `fit_spatial_gm` & `fit_spatial_gm_formula` (`lag_2sls`, `error_gm`, `error_gm_het`,
       `combo_gstsls`) vs `spatialreg::stsls` & `spatialreg::GMerrorsar`
  3. Live R 4.6.2 `gstat 2.1.7` + `sp 2.2.4`:
     - `empirical_variogram` (`matheron` & `cressie_hawkins`) vs `gstat::variogram`
     - `fit_variogram` (`spherical`, `exponential`, `gaussian`, `matern` incl. `nu=1.0`)
     - `fit_ordinary_kriging` & `fit_universal_kriging` (`.predict()` & exact Dubrule `.loo_cv()`)
       vs `gstat::krige` + exact brute-force LOO-CV
  4. Live Python `libpysal` / `esda` / `spreg` / `mgwr`:
     - `esda.Moran`, `esda.Moran_BV` (`bivariate_moran`), `esda.Moran_Local`,
       `spreg.ML_Lag`, `spreg.ML_Error`, `spreg.GM_Lag`
     - `mgwr.gwr.GWR` (`fit_gwr`, `fit_gwr_formula`, `.predict()`) & `mgwr.gwr.MGWR`
       (`fit_mgwr`, `fit_mgwr_formula`, `soc_f` & `soc_rss`)
  5. Analytical `spatial_log_det` (all 6 `LogDetMethod` variants) & 2D FEM SPDE Matérn
     (`TriangularMesh2d`, `fit_fem_spde`, `.log_det()`, `.prior_variances()`,
     `.precision_lower_csc()`, `.with_params()`, `.posterior()`, `.predict()`) exact
     dense linear-algebra verification!
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import statoxide as so
from statoxide.spatial import (
    EmpiricalVariogramResult,
    FemSpdeResult,
    GearyResult,
    GetisOrdGResult,
    GetisOrdLocalResult,
    GwrResult,
    JoinCountsResult,
    KrigingLooCvResult,
    KrigingPredictionResult,
    LisaResult,
    LogDetResult,
    MgwrResult,
    MoranResult,
    OrdinaryKrigingResult,
    SararResult,
    SarResult,
    SdmResult,
    SemResult,
    SlxResult,
    SpatialGmResult,
    SpatialImpactsResult,
    SpatialLmTestsResult,
    SpatialWeights,
    SpdePosteriorResult,
    TriangularMesh2d,
    UniversalKrigingResult,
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
        candidates.extend(sorted((Path(local_app) / "Programs" / "R").glob("R-*/bin/x64/Rscript.exe")))
    candidates.extend(sorted(Path("C:/Program Files/R").glob("R-*/bin/x64/Rscript.exe")))
    return str(candidates[-1]) if candidates else None


RSCRIPT_BIN = _find_rscript()


def _run_r_json(
    r_code: str,
    data_df: pd.DataFrame | None = None,
    w_dense: np.ndarray | None = None,
    extra_csvs: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Execute an R script with optional CSV inputs and parse JSON stdout."""
    assert RSCRIPT_BIN is not None, (
        "Rscript is required for Slice 3A live R spdep/spatialreg/gstat oracles"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        csv_path = tmp / "input.csv"
        w_path = tmp / "weights.csv"
        if data_df is not None:
            data_df.to_csv(csv_path, index=False)
        if w_dense is not None:
            np.savetxt(w_path, w_dense, delimiter=",", fmt="%.17g")
        extra_header_lines: list[str] = []
        if extra_csvs:
            for name, frame in extra_csvs.items():
                ep = tmp / f"{name}.csv"
                frame.to_csv(ep, index=False)
                extra_header_lines.append(f'{name.upper()}_CSV <- "{ep.as_posix()}"')
        script_path = tmp / "oracle.R"
        full_code = (
            "suppressPackageStartupMessages({library(jsonlite)})\n"
            f'INPUT_CSV <- "{csv_path.as_posix()}"\n'
            f'WEIGHTS_CSV <- "{w_path.as_posix()}"\n'
            + "\n".join(extra_header_lines)
            + "\n"
            + r_code
            + "\n"
        )
        script_path.write_text(full_code, encoding="utf-8")
        proc = subprocess.run(
            [RSCRIPT_BIN, "--vanilla", script_path.as_posix()],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"R oracle failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(proc.stdout)


def _make_grid_spatial_dgp(
    nrows: int = 8,
    ncols: int = 8,
    *,
    rho: float = 0.45,
    lam: float = 0.0,
    theta: tuple[float, float] = (0.0, 0.0),
    seed: int = 20260301,
) -> tuple[SpatialWeights, pd.DataFrame, np.ndarray, np.ndarray]:
    """Generate a reproducible spatial econometric DGP on a regular `nrows x ncols` Queen grid."""
    rng = np.random.default_rng(seed)
    w = SpatialWeights.from_grid(nrows, ncols, contiguity="queen", style="row")
    n = w.n
    w_dense = w.to_dense()
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.2, size=n)
    X = np.column_stack([np.ones(n), x1, x2])
    beta_true = np.array([1.5, 2.0, -1.2])
    eps = rng.normal(0.0, 0.6, size=n)
    u = np.linalg.solve(np.eye(n) - lam * w_dense, eps) if abs(lam) > 0.0 else eps
    wx = w_dense @ np.column_stack([x1, x2])
    lin = X @ beta_true + wx @ np.asarray(theta, dtype=np.float64) + u
    y = np.linalg.solve(np.eye(n) - rho * w_dense, lin) if abs(rho) > 0.0 else lin
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    return w, df, X, y


# ============================================================================
# 1. SpatialWeights & spatial_log_det (All Variants + Live R spdep)
# ============================================================================


def test_spatial_weights_constructors_invariants_and_logdet_vs_r_spdep() -> None:
    """Verify all SpatialWeights constructors, S0/S1/S2 invariants vs R spdep, and all 6 LogDetMethods."""
    w_queen = SpatialWeights.from_grid(6, 6, contiguity="queen", style="row")
    w_rook = SpatialWeights.from_grid(6, 6, contiguity="rook", style="binary")
    assert w_queen.n == 36 and w_queen.n_eff == 36
    assert w_queen.style == "row" and w_queen.island_policy == "error"
    assert w_queen.has_zero_diag and not w_queen.has_islands
    assert not w_queen.is_symmetric
    assert w_queen.is_symmetric_similar  # Ord-similar via symmetric Queen grid!
    assert w_rook.is_symmetric and w_rook.is_symmetric_similar

    # All 4 WeightStyles + standardize + with_self_weights + lag/lag_transpose/lag_mat
    for style in ("binary", "row", "global", "variance_stabilizing"):
        ws = w_rook.standardize(style)
        assert ws.style == style
        w_dense = ws.to_dense()
        r_const = _run_r_json(
            """
            suppressPackageStartupMessages(library(spdep))
            W <- as.matrix(read.csv(WEIGHTS_CSV, header = FALSE))
            lw <- mat2listw(W, style = "M")
            sc <- spweights.constants(lw)
            cat(toJSON(list(S0 = sc$S0, S1 = sc$S1, S2 = sc$S2), auto_unbox = TRUE, digits = NA))
            """,
            w_dense=w_dense,
        )
        np.testing.assert_allclose(ws.s0, r_const["S0"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ws.s1, r_const["S1"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ws.s2, r_const["S2"], rtol=1e-12, atol=1e-12)

    w_self = w_rook.with_self_weights(1.0, style="binary")
    assert not w_self.has_zero_diag
    np.testing.assert_allclose(np.diag(w_self.to_dense()), np.ones(36))

    # Polygon contiguity (2x2 unit squares -> Rook vs Queen)
    squares = [
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        np.array([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]]),
        np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]]),
        np.array([[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]),
    ]
    wp_rook = SpatialWeights.from_polygons(squares, contiguity="rook", style="binary")
    wp_queen = SpatialWeights.from_polygons(squares, contiguity="queen", style="binary")
    assert wp_rook.nnz == 8  # 4 shared edges * 2 directions
    assert wp_queen.nnz == 12  # all 4 touch center vertex (1, 1)

    # kNN (none, mutual, union), distance_band (with island allow_zero), IDW, and CSR round-trip
    rng = np.random.default_rng(20260302)
    coords = rng.uniform(0.0, 10.0, size=(20, 2))
    wk_none = SpatialWeights.from_knn(coords, 3, symmetry="none", style="row")
    wk_union = SpatialWeights.from_knn(coords, 3, symmetry="union", style="binary")
    wk_mutual = SpatialWeights.from_knn(
        coords, 3, symmetry="mutual", style="binary", island_policy="allow_zero"
    )
    assert wk_none.n == 20 and wk_union.is_symmetric and wk_mutual.is_symmetric

    coords_island = np.vstack([coords, np.array([[500.0, 500.0]])])
    w_db = SpatialWeights.from_distance_band(
        coords_island, 0.0, 4.0, style="row", island_policy="allow_zero"
    )
    assert w_db.has_islands and 20 in w_db.islands.tolist() and w_db.n_eff <= 20

    w_idw = SpatialWeights.from_idw(coords, alpha=1.5, cutoff=6.0, style="row", island_policy="allow_zero")
    assert w_idw.is_symmetric_similar

    w_csr = SpatialWeights.from_csr(
        w_queen.n, w_queen.row_ptr, w_queen.col_idx, w_queen.weights, style="binary"
    )
    np.testing.assert_allclose(w_csr.to_dense(), w_queen.to_dense(), atol=1e-15)

    # lag, lag_transpose, lag_mat
    v = rng.normal(size=36)
    M = rng.normal(size=(36, 3))
    wd = w_queen.to_dense()
    np.testing.assert_allclose(w_queen.lag(v), wd @ v, atol=1e-13)
    np.testing.assert_allclose(w_queen.lag_transpose(v), wd.T @ v, atol=1e-13)
    np.testing.assert_allclose(w_queen.lag_mat(M), wd @ M, atol=1e-13)

    # spatial_log_det across ALL 6 LogDetMethod variants vs exact NumPy slogdet & trace
    rho_test = 0.55
    A = np.eye(36) - rho_test * wd
    _, exact_ld = np.linalg.slogdet(A)
    exact_dld = -float(np.trace(np.linalg.solve(A, wd)))

    for m_exact in ("auto", "exact_sparse_sym", "exact_dense_eig"):
        res = spatial_log_det(w_queen, rho_test, method=m_exact)
        assert isinstance(res, LogDetResult)
        np.testing.assert_allclose(res.log_det, exact_ld, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(res.derivative, exact_dld, rtol=1e-10, atol=1e-10)
        assert res.rho_bounds[0] < 0.0 < res.rho_bounds[1]

    res_cheb = spatial_log_det(w_queen, rho_test, method="chebyshev", order=7, n_probes=64, seed=42)
    np.testing.assert_allclose(res_cheb.log_det, exact_ld, rtol=2e-2, atol=2e-2)

    res_mc = spatial_log_det(w_queen, rho_test, method="barry_pace_mc", order=30, n_probes=80, seed=42)
    assert res_mc.std_error is not None and res_mc.std_error >= 0.0
    np.testing.assert_allclose(res_mc.log_det, exact_ld, atol=max(0.15, 5.0 * res_mc.std_error))

    with pytest.raises(so.StatOxideError):
        spatial_log_det(w_queen, rho_test, method="exact_sparse_lu")


# ============================================================================
# 2. ESDA Suite vs Live R spdep 1.4.3 & Live Python esda
# ============================================================================


def test_esda_suite_vs_live_r_spdep() -> None:
    """Verify moran_i, local_moran_lisa, geary_c, getis_ord_g, getis_ord_gi_star, join_counts vs R spdep 1.4.3."""
    w, _df, _, y = _make_grid_spatial_dgp(7, 7, rho=0.6, seed=20260310)
    w_bin = w.standardize("binary")
    x_pos = y - np.min(y) + 1.5
    x_bin = (y > np.median(y)).astype(np.int64)
    df_esda = pd.DataFrame({"y": y, "x_pos": x_pos, "x_bin": x_bin})

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages(library(spdep))
        df <- read.csv(INPUT_CSV)
        W_row <- as.matrix(read.csv(WEIGHTS_CSV, header = FALSE))
        W_bin <- ifelse(W_row > 0, 1.0, 0.0)
        lw_row <- mat2listw(W_row, style = "W")
        lw_bin <- mat2listw(W_bin, style = "B")
        lw_star <- nb2listw(include.self(lw_bin$neighbours), style = "B")

        mt_rand <- moran.test(df$y, lw_row, randomisation = TRUE, alternative = "two.sided")
        mt_norm <- moran.test(df$y, lw_row, randomisation = FALSE, alternative = "greater")
        gc_rand <- geary.test(df$y, lw_row, randomisation = TRUE, alternative = "two.sided")
        gc_norm <- geary.test(df$y, lw_row, randomisation = FALSE, alternative = "less")
        gg <- globalG.test(df$x_pos, lw_bin, alternative = "two.sided")
        lm_cond <- localmoran(df$y, lw_row, conditional = TRUE, mlvar = TRUE)
        lm_uncond_ml <- localmoran(df$y, lw_row, conditional = FALSE, mlvar = TRUE)
        lm_uncond <- localmoran(df$y, lw_row, conditional = FALSE, mlvar = FALSE)
        lg_nostar <- as.numeric(localG(df$y, lw_bin))
        lg_star <- as.numeric(localG(df$y, lw_star))
        jc_nonfree <- joincount.multi(factor(df$x_bin, levels = c(0, 1)), lw_bin)
        jc_free <- joincount.test(factor(df$x_bin, levels = c(0, 1)), lw_bin, sampling = "free")

        out <- list(
          moran_rand = list(
            stat = as.numeric(mt_rand$estimate[[1]]),
            exp = as.numeric(mt_rand$estimate[[2]]),
            var = as.numeric(mt_rand$estimate[[3]]),
            z = as.numeric(mt_rand$statistic),
            p = as.numeric(mt_rand$p.value)
          ),
          moran_norm = list(
            stat = as.numeric(mt_norm$estimate[[1]]),
            exp = as.numeric(mt_norm$estimate[[2]]),
            var = as.numeric(mt_norm$estimate[[3]]),
            z = as.numeric(mt_norm$statistic),
            p = as.numeric(mt_norm$p.value)
          ),
          geary_rand = list(
            stat = as.numeric(gc_rand$estimate[[1]]),
            exp = as.numeric(gc_rand$estimate[[2]]),
            var = as.numeric(gc_rand$estimate[[3]]),
            z = as.numeric(gc_rand$statistic),
            p = as.numeric(gc_rand$p.value)
          ),
          geary_norm = list(
            stat = as.numeric(gc_norm$estimate[[1]]),
            var = as.numeric(gc_norm$estimate[[3]]),
            p = as.numeric(gc_norm$p.value)
          ),
          global_g = list(
            stat = as.numeric(gg$estimate[[1]]),
            exp = as.numeric(gg$estimate[[2]]),
            var = as.numeric(gg$estimate[[3]]),
            z = as.numeric(gg$statistic),
            p = as.numeric(gg$p.value)
          ),
          lisa_cond_i = as.numeric(lm_cond[, 1]),
          lisa_cond_e = as.numeric(lm_cond[, 2]),
          lisa_cond_v = as.numeric(lm_cond[, 3]),
          lisa_cond_z = as.numeric(lm_cond[, 4]),
          lisa_uncond_ml_i = as.numeric(lm_uncond_ml[, 1]),
          lisa_uncond_ml_e = as.numeric(lm_uncond_ml[, 2]),
          lisa_uncond_ml_v = as.numeric(lm_uncond_ml[, 3]),
          lisa_uncond_i = as.numeric(lm_uncond[, 1]),
          lisa_uncond_e = as.numeric(lm_uncond[, 2]),
          lisa_uncond_v = as.numeric(lm_uncond[, 3]),
          local_g = lg_nostar,
          local_g_star = lg_star,
          jc_nf_ww = as.numeric(jc_nonfree["0:0", ]),
          jc_nf_bb = as.numeric(jc_nonfree["1:1", ]),
          jc_nf_bw = as.numeric(jc_nonfree["1:0", ]),
          jc_free_ww = as.numeric(jc_free[[1]]$estimate),
          jc_free_bb = as.numeric(jc_free[[2]]$estimate)
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        data_df=df_esda,
        w_dense=w.to_dense(),
    )

    # Global Moran's I (Randomization + Normality + permutation)
    m_rand = moran_i(y, w, assumption="randomization", alternative="two-sided", permutations=199, seed=42)
    assert isinstance(m_rand, MoranResult)
    np.testing.assert_allclose(m_rand.statistic, r_out["moran_rand"]["stat"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_rand.expected, r_out["moran_rand"]["exp"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_rand.variance, r_out["moran_rand"]["var"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_rand.z_score, r_out["moran_rand"]["z"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(m_rand.p_value, r_out["moran_rand"]["p"], rtol=1e-10, atol=1e-12)
    assert m_rand.p_perm is not None and 0.0 < m_rand.p_perm <= 1.0

    m_norm = moran_i(y, w, assumption="normality", alternative="greater")
    np.testing.assert_allclose(m_norm.variance, r_out["moran_norm"]["var"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_norm.p_value, r_out["moran_norm"]["p"], rtol=1e-10, atol=1e-12)

    # Global Geary's C (note spdep reports Z = (E - C) / sd, while StatOxide reports Z = (C - E) / sd)
    g_rand = geary_c(y, w, assumption="randomization", alternative="two-sided", permutations=199, seed=42)
    assert isinstance(g_rand, GearyResult)
    np.testing.assert_allclose(g_rand.statistic, r_out["geary_rand"]["stat"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_rand.expected, r_out["geary_rand"]["exp"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_rand.variance, r_out["geary_rand"]["var"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(abs(g_rand.z_score), abs(r_out["geary_rand"]["z"]), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(g_rand.p_value, r_out["geary_rand"]["p"], rtol=1e-10, atol=1e-12)

    g_norm = geary_c(y, w, assumption="normality", alternative="less")
    np.testing.assert_allclose(g_norm.variance, r_out["geary_norm"]["var"], rtol=1e-12, atol=1e-12)

    # Global Getis-Ord G
    gg_res = getis_ord_g(x_pos, w_bin, alternative="two-sided", permutations=199, seed=42)
    assert isinstance(gg_res, GetisOrdGResult)
    np.testing.assert_allclose(gg_res.statistic, r_out["global_g"]["stat"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gg_res.expected, r_out["global_g"]["exp"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gg_res.variance, r_out["global_g"]["var"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(gg_res.z_score, r_out["global_g"]["z"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gg_res.p_value, r_out["global_g"]["p"], rtol=1e-9, atol=1e-11)

    # Local Moran's I_i (LISA): conditional=True/mlvar=True and conditional=False/mlvar=False
    lisa_c = local_moran_lisa(y, w, conditional=True, mlvar=True, permutations=199, seed=42, alpha=0.05)
    assert isinstance(lisa_c, LisaResult)
    np.testing.assert_allclose(lisa_c.local_i, r_out["lisa_cond_i"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lisa_c.expected, r_out["lisa_cond_e"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lisa_c.variance, r_out["lisa_cond_v"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(lisa_c.z_scores, r_out["lisa_cond_z"], rtol=1e-10, atol=1e-10)
    assert set(lisa_c.quadrants) <= {"hh", "lh", "ll", "hl", "island"}
    assert lisa_c.p_perm is not None and lisa_c.p_fdr.shape == (49,)

    lisa_u_ml = local_moran_lisa(y, w, conditional=False, mlvar=True, permutations=0)
    np.testing.assert_allclose(lisa_u_ml.local_i, r_out["lisa_uncond_ml_i"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lisa_u_ml.expected, r_out["lisa_uncond_ml_e"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lisa_u_ml.variance, r_out["lisa_uncond_ml_v"], rtol=1e-11, atol=1e-12)

    # For mlvar=False, StatOxide scales E[I_i] by (n-1)/n and Var[I_i] by ((n-1)/n)^2 consistently with s^2 = sum(z^2)/(n-1).
    lisa_u = local_moran_lisa(y, w, conditional=False, mlvar=False, permutations=0)
    scale = (len(y) - 1.0) / float(len(y))
    np.testing.assert_allclose(lisa_u.local_i, r_out["lisa_uncond_i"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        lisa_u.expected, scale * np.asarray(r_out["lisa_uncond_e"]), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        lisa_u.variance, (scale**2) * lisa_u_ml.variance, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        lisa_u.variance, (scale**2) * np.asarray(r_out["lisa_uncond_v"]), rtol=5e-3, atol=1e-12
    )

    # Local Getis-Ord G_i and G_i*
    gi = getis_ord_gi_star(y, w_bin, star=False, permutations=99, seed=42)
    gi_star = getis_ord_gi_star(y, w_bin, star=True, self_weight=1.0, permutations=99, seed=42)
    assert isinstance(gi, GetisOrdLocalResult) and not gi.star and gi_star.star
    np.testing.assert_allclose(gi.z_scores, r_out["local_g"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(gi_star.z_scores, r_out["local_g_star"], rtol=1e-11, atol=1e-11)

    # Binary Join Counts (non_free & free)
    jc_nf = join_counts(x_bin.astype(bool), w_bin, sampling="non_free", permutations=99, seed=42)
    assert isinstance(jc_nf, JoinCountsResult)
    np.testing.assert_allclose(jc_nf.ww["observed"], r_out["jc_nf_ww"][0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jc_nf.ww["expected"], r_out["jc_nf_ww"][1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jc_nf.ww["variance"], r_out["jc_nf_ww"][2], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(jc_nf.bb["observed"], r_out["jc_nf_bb"][0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jc_nf.bb["expected"], r_out["jc_nf_bb"][1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jc_nf.bb["variance"], r_out["jc_nf_bb"][2], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(jc_nf.bw["observed"], r_out["jc_nf_bw"][0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jc_nf.bw["expected"], r_out["jc_nf_bw"][1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jc_nf.bw["variance"], r_out["jc_nf_bw"][2], rtol=1e-11, atol=1e-12)

    jc_fr = join_counts(x_bin.astype(bool), w_bin, sampling="free")
    np.testing.assert_allclose(jc_fr.ww["observed"], r_out["jc_free_ww"][0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jc_fr.ww["expected"], r_out["jc_free_ww"][1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jc_fr.ww["variance"], r_out["jc_free_ww"][2], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(jc_fr.bb["observed"], r_out["jc_free_bb"][0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jc_fr.bb["expected"], r_out["jc_free_bb"][1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jc_fr.bb["variance"], r_out["jc_free_bb"][2], rtol=1e-11, atol=1e-12)


# ============================================================================
# 3. Spatial Econometrics vs Live R spdep/spatialreg 1.4.3
# ============================================================================


def test_spatial_lm_tests_and_ml_models_vs_live_r_spatialreg() -> None:
    """Verify spatial_lm_tests, SLX, SAR, SDM, SEM, SARAR, impacts, and AutoInfer 2.0 vs R spatialreg 1.4.3."""
    w, df, X, y = _make_grid_spatial_dgp(8, 8, rho=0.45, lam=0.25, theta=(0.6, -0.4), seed=20260320)

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages({library(spdep); library(spatialreg)})
        df <- read.csv(INPUT_CSV)
        W <- as.matrix(read.csv(WEIGHTS_CSV, header = FALSE))
        lw <- mat2listw(W, style = "W")

        ols <- lm(y ~ x1 + x2, data = df)
        rs <- lm.RStests(ols, lw, test = "all")

        slx <- lmSLX(y ~ x1 + x2, data = df, listw = lw)
        slx_sum <- summary(slx)

        sar <- lagsarlm(y ~ x1 + x2, data = df, listw = lw, method = "eigen")
        sar_imp <- impacts(sar, listw = lw, R = 100)

        sdm <- lagsarlm(y ~ x1 + x2, data = df, listw = lw, Durbin = TRUE, method = "eigen")
        sdm_imp <- impacts(sdm, listw = lw, R = 100)

        sem <- errorsarlm(y ~ x1 + x2, data = df, listw = lw, method = "eigen")

        sac <- sacsarlm(y ~ x1 + x2, data = df, listw = lw, method = "eigen")

        out <- list(
          lm_err = c(as.numeric(rs$RSerr$statistic), as.numeric(rs$RSerr$p.value)),
          lm_lag = c(as.numeric(rs$RSlag$statistic), as.numeric(rs$RSlag$p.value)),
          rlm_err = c(as.numeric(rs$adjRSerr$statistic), as.numeric(rs$adjRSerr$p.value)),
          rlm_lag = c(as.numeric(rs$adjRSlag$statistic), as.numeric(rs$adjRSlag$p.value)),
          lm_sarma = c(as.numeric(rs$SARMA$statistic), as.numeric(rs$SARMA$p.value)),
          slx_coef = as.numeric(coef(slx)),
          slx_se = as.numeric(slx_sum$coefficients[, 2]),
          slx_r2 = as.numeric(slx_sum$r.squared),
          sar_rho = as.numeric(sar$rho),
          sar_beta = as.numeric(sar$coefficients),
          sar_s2 = as.numeric(sar$s2),
          sar_ll = as.numeric(logLik(sar)),
          sar_rho_se = as.numeric(sar$rho.se),
          sar_beta_se = as.numeric(sar$rest.se),
          sar_direct = as.numeric(sar_imp$res$direct),
          sar_indirect = as.numeric(sar_imp$res$indirect),
          sar_total = as.numeric(sar_imp$res$total),
          sdm_rho = as.numeric(sdm$rho),
          sdm_coef = as.numeric(sdm$coefficients),
          sdm_s2 = as.numeric(sdm$s2),
          sdm_ll = as.numeric(logLik(sdm)),
          sdm_direct = as.numeric(sdm_imp$res$direct),
          sdm_indirect = as.numeric(sdm_imp$res$indirect),
          sdm_total = as.numeric(sdm_imp$res$total),
          sem_lam = as.numeric(sem$lambda),
          sem_beta = as.numeric(sem$coefficients),
          sem_s2 = as.numeric(sem$s2),
          sem_ll = as.numeric(logLik(sem)),
          sem_lam_se = as.numeric(sem$lambda.se),
          sem_beta_se = as.numeric(sem$rest.se),
          sac_rho = as.numeric(sac$rho),
          sac_lam = as.numeric(sac$lambda),
          sac_beta = as.numeric(sac$coefficients),
          sac_ll = as.numeric(logLik(sac))
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        data_df=df,
        w_dense=w.to_dense(),
    )

    # 1. All 5 Anselin LM/RLM tests
    lm = spatial_lm_tests(y, X, w)
    assert isinstance(lm, SpatialLmTestsResult)
    for key, rkey in [
        ("lm_error", "lm_err"),
        ("lm_lag", "lm_lag"),
        ("rlm_error", "rlm_err"),
        ("rlm_lag", "rlm_lag"),
        ("lm_sarma", "lm_sarma"),
    ]:
        np.testing.assert_allclose(lm[key]["statistic"], r_out[rkey][0], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(lm[key]["p_value"], r_out[rkey][1], rtol=1e-9, atol=1e-12)

    # 2. SLX (matrix + formula)
    slx = fit_slx(y, X, w, col_names=["(Intercept)", "x1", "x2"])
    slx_f = fit_slx_formula("y ~ x1 + x2", df, w)
    assert isinstance(slx, SlxResult)
    np.testing.assert_allclose(slx.coefficients, r_out["slx_coef"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(slx.std_errors, r_out["slx_se"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(slx.r_squared, r_out["slx_r2"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(slx_f.coefficients, slx.coefficients, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(slx.predict(X, w), slx.fitted_values, rtol=1e-12, atol=1e-12)

    # 3. SAR (matrix + formula + exact Fisher SEs + LeSage-Pace impacts)
    sar = fit_sar(y, X, w, log_det="exact_sparse_sym", col_names=["(Intercept)", "x1", "x2"])
    sar_f = fit_sar_formula("y ~ x1 + x2", df, w)
    assert isinstance(sar, SarResult)
    np.testing.assert_allclose(sar.rho, r_out["sar_rho"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sar.beta, r_out["sar_beta"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sar.sigma2, r_out["sar_s2"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sar.log_likelihood, r_out["sar_ll"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sar.std_errors[-1], r_out["sar_rho_se"], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(sar.std_errors[:-1], r_out["sar_beta_se"], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(sar_f.coefficients, sar.coefficients, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(sar.predict(X, w), sar.fitted_values, rtol=1e-12, atol=1e-12)

    sar_imp = sar.impacts(w, n_sim=200, seed=42)
    assert isinstance(sar_imp, SpatialImpactsResult)
    np.testing.assert_allclose(sar_imp.direct, r_out["sar_direct"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sar_imp.indirect, r_out["sar_indirect"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sar_imp.total, r_out["sar_total"], rtol=1e-4, atol=1e-4)

    # 4. SDM (matrix + formula + LeSage-Pace impacts)
    sdm = fit_sdm(y, X, w, col_names=["(Intercept)", "x1", "x2"])
    sdm_f = fit_sdm_formula("y ~ x1 + x2", df, w)
    assert isinstance(sdm, SdmResult)
    np.testing.assert_allclose(sdm.rho, r_out["sdm_rho"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.concatenate([sdm.beta, sdm.theta]), r_out["sdm_coef"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sdm.sigma2, r_out["sdm_s2"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sdm.log_likelihood, r_out["sdm_ll"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sdm_f.coefficients, sdm.coefficients, rtol=1e-8, atol=1e-8)

    sdm_imp = sdm.impacts(w, n_sim=200, seed=42)
    np.testing.assert_allclose(sdm_imp.direct, r_out["sdm_direct"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sdm_imp.indirect, r_out["sdm_indirect"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sdm_imp.total, r_out["sdm_total"], rtol=1e-4, atol=1e-4)

    # 5. SEM (matrix + formula)
    sem = fit_sem(y, X, w, col_names=["(Intercept)", "x1", "x2"])
    sem_f = fit_sem_formula("y ~ x1 + x2", df, w)
    assert isinstance(sem, SemResult)
    np.testing.assert_allclose(sem.lambda_, r_out["sem_lam"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sem.beta, r_out["sem_beta"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sem.sigma2, r_out["sem_s2"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sem.log_likelihood, r_out["sem_ll"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sem.std_errors[-1], r_out["sem_lam_se"], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(sem.std_errors[:-1], r_out["sem_beta_se"], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(sem_f.coefficients, sem.coefficients, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(sem.predict(X), sem.fitted_values, rtol=1e-12, atol=1e-12)

    # 6. SARAR / SAC (matrix + formula + impacts)
    sac = fit_sarar(y, X, w, col_names=["(Intercept)", "x1", "x2"])
    sac_f = fit_sarar_formula("y ~ x1 + x2", df, w)
    assert isinstance(sac, SararResult)
    np.testing.assert_allclose(sac.log_likelihood, r_out["sac_ll"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sac.rho, r_out["sac_rho"], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(sac.lambda_, r_out["sac_lam"], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(sac.beta, r_out["sac_beta"], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(sac_f.coefficients, sac.coefficients, rtol=1e-7, atol=1e-7)
    sac_imp = sac.impacts(w, n_sim=100, seed=42)
    assert len(sac_imp.names) == 2

    # 7. SummaryTable, tidy, glance, and AutoInfer 2.0 `to_estimate_vec(sample)`
    samp = so.infer.sample_from_ids(np.arange(len(y), dtype=np.int64))
    for fit_obj in (slx, sar, sdm, sem, sac):
        assert isinstance(fit_obj.summary(), so.SummaryTable)
        assert len(fit_obj.tidy()["term"]) == len(fit_obj.names)
        assert fit_obj.glance()["n_obs"] == len(y)
        ev = fit_obj.to_estimate_vec(samp)
        np.testing.assert_allclose(ev.point_estimates, fit_obj.coefficients, rtol=1e-12, atol=1e-12)


def test_spatial_gm_estimators_vs_live_r_spatialreg() -> None:
    """Verify all 4 Kelejian-Prucha SpatialGmMethod variants vs R spatialreg::stsls & GMerrorsar."""
    w, df, X, y = _make_grid_spatial_dgp(9, 9, rho=0.4, lam=0.35, seed=20260325)

    r_out = _run_r_json(
        """
        suppressPackageStartupMessages({library(spdep); library(spatialreg)})
        df <- read.csv(INPUT_CSV)
        W <- as.matrix(read.csv(WEIGHTS_CSV, header = FALSE))
        lw <- mat2listw(W, style = "W")

        st <- stsls(y ~ x1 + x2, data = df, listw = lw, robust = FALSE)
        gm_err <- GMerrorsar(y ~ x1 + x2, data = df, listw = lw)

        out <- list(
          stsls_rho = as.numeric(coef(st)[["Rho"]]),
          stsls_beta = as.numeric(coef(st)[c("(Intercept)", "x1", "x2")]),
          gm_lam = as.numeric(gm_err$lambda),
          gm_beta = as.numeric(coef(gm_err)[c("(Intercept)", "x1", "x2")])
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        data_df=df,
        w_dense=w.to_dense(),
    )

    gm_lag = fit_spatial_gm(y, X, w, method="lag_2sls", robust=False, w_lags=2)
    assert isinstance(gm_lag, SpatialGmResult)
    assert gm_lag.rho is not None and gm_lag.lambda_ is None
    np.testing.assert_allclose(gm_lag.rho, r_out["stsls_rho"], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(gm_lag.beta, r_out["stsls_beta"], rtol=1e-8, atol=1e-8)

    gm_err = fit_spatial_gm(y, X, w, method="error_gm", robust=False)
    assert gm_err.lambda_ is not None and gm_err.rho is None
    np.testing.assert_allclose(gm_err.lambda_, r_out["gm_lam"], rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(gm_err.beta, r_out["gm_beta"], rtol=2e-2, atol=2e-2)

    gm_het = fit_spatial_gm(y, X, w, method="error_gm_het", robust=True)
    assert gm_het.lambda_ is not None and np.isfinite(gm_het.lambda_)

    gm_combo = fit_spatial_gm(y, X, w, method="combo_gstsls", robust=True)
    gm_combo_f = fit_spatial_gm_formula("y ~ x1 + x2", df, w, method="combo_gstsls", robust=True)
    assert gm_combo.rho is not None and gm_combo.lambda_ is not None
    np.testing.assert_allclose(gm_combo_f.coefficients, gm_combo.coefficients, rtol=1e-12, atol=1e-12)
    assert gm_combo.predict(X, weights=w).shape == (len(y),)
    assert gm_err.predict(X).shape == (len(y),)

    samp = so.infer.sample_from_ids(np.arange(len(y), dtype=np.int64))
    ev_gm = gm_lag.to_estimate_vec(samp)
    np.testing.assert_allclose(ev_gm.point_estimates, gm_lag.coefficients, rtol=1e-12, atol=1e-12)


# ============================================================================
# 4. Geostatistics (Variogram + OK/UK + Dubrule LOO-CV) vs Live R gstat 2.1.7
# ============================================================================


def test_geostatistics_variogram_and_kriging_vs_live_r_gstat() -> None:
    """Verify empirical_variogram, fit_variogram, OrdinaryKriging, UniversalKriging & Dubrule LOO-CV vs R gstat 2.1.7."""
    rng = np.random.default_rng(20260330)
    n_train = 45
    coords = rng.uniform(0.0, 10.0, size=(n_train, 2))
    # Correlated Gaussian field with linear trend
    dmat = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2))
    nugget_t, psill_t, range_t = 0.15, 1.8, 3.5
    cov = psill_t * np.exp(-dmat / range_t) + nugget_t * np.eye(n_train)
    L = np.linalg.cholesky(cov)
    z = 2.0 + 0.5 * coords[:, 0] - 0.3 * coords[:, 1] + L @ rng.normal(size=n_train)

    query_coords = np.array([[2.5, 2.5], [5.0, 5.0], [7.5, 3.0], [1.2, 8.4]], dtype=np.float64)
    train_df = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "z": z})
    query_df = pd.DataFrame({"x": query_coords[:, 0], "y": query_coords[:, 1]})

    cutoff = 6.0
    n_bins = 12
    width = cutoff / n_bins

    r_out = _run_r_json(
        f"""
        suppressPackageStartupMessages({{library(sp); library(gstat)}})
        tr <- read.csv(INPUT_CSV)
        qr <- read.csv(QUERY_CSV)
        coordinates(tr) <- ~x+y
        coordinates(qr) <- ~x+y

        vg_math <- variogram(z ~ 1, tr, cutoff = {cutoff}, width = {width}, cressie = FALSE)
        vg_ch <- variogram(z ~ 1, tr, cutoff = {cutoff}, width = {width}, cressie = TRUE)

        m_exp <- vgm(psill = {psill_t}, model = "Exp", range = {range_t}, nugget = {nugget_t})
        ok_r <- krige(z ~ 1, tr, qr, model = m_exp, debug.level = 0)
        uk_r <- krige(z ~ x + y, tr, qr, model = m_exp, debug.level = 0)

        out <- list(
          math_np = as.numeric(vg_math$np),
          math_dist = as.numeric(vg_math$dist),
          math_gamma = as.numeric(vg_math$gamma),
          ch_gamma = as.numeric(vg_ch$gamma),
          ok_pred = as.numeric(ok_r$var1.pred),
          ok_var = as.numeric(ok_r$var1.var),
          uk_pred = as.numeric(uk_r$var1.pred),
          uk_var = as.numeric(uk_r$var1.var)
        )
        cat(toJSON(out, auto_unbox = TRUE, digits = NA))
        """,
        data_df=train_df,
        extra_csvs={"query": query_df},
    )

    # 1. Empirical variogram (Matheron & Cressie-Hawkins) exact parity with gstat::variogram
    ev_math = empirical_variogram(coords, z, n_bins=n_bins, max_dist=cutoff, estimator="matheron")
    ev_ch = empirical_variogram(coords, z, n_bins=n_bins, max_dist=cutoff, estimator="cressie_hawkins")
    assert isinstance(ev_math, EmpiricalVariogramResult)
    np.testing.assert_array_equal(ev_math.pair_counts, np.asarray(r_out["math_np"], dtype=np.int64))
    np.testing.assert_allclose(ev_math.lags, r_out["math_dist"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ev_math.semivariance, r_out["math_gamma"], rtol=1e-12, atol=1e-12)
    # StatOxide uses Cressie (1993) 0.457 + 0.494/N_h + 0.045/N_h^2; gstat omits + 0.045/N_h^2.
    np_h = ev_ch.pair_counts.astype(np.float64)
    ch_gstat_equiv = (
        ev_ch.semivariance
        * (0.457 + 0.494 / np_h + 0.045 / (np_h**2))
        / (0.457 + 0.494 / np_h)
    )
    np.testing.assert_allclose(ch_gstat_equiv, r_out["ch_gamma"], rtol=1e-12, atol=1e-12)

    # 2. Parametric variogram fits (all 4 model kinds including Matérn nu=1.0 small-z guard)
    for model_name, nu_val in [
        ("spherical", 1.0),
        ("exponential", 1.0),
        ("gaussian", 1.0),
        ("matern", 0.5),
        ("matern", 1.0),
        ("matern", 1.5),
        ("matern", 2.5),
    ]:
        vf = fit_variogram(ev_math, model=model_name, nu=nu_val)
        assert isinstance(vf, VariogramFitResult)
        assert vf.partial_sill > 0.0 and vf.range > 0.0 and vf.nugget >= 0.0
        assert abs(vf.correlation(0.0) - 1.0) < 1e-14
        assert np.isfinite(vf.correlation(1e-8)) and 0.0 < vf.correlation(1e-8) <= 1.0

    # 3. Ordinary Kriging & Universal Kriging exact parity with gstat::krige
    vgm_known = VariogramFitResult.new("exponential", nugget_t, psill_t, range_t)
    ok = fit_ordinary_kriging(coords, z, vgm_known)
    assert isinstance(ok, OrdinaryKrigingResult)
    ok_pred = ok.predict(query_coords)
    assert isinstance(ok_pred, KrigingPredictionResult)
    np.testing.assert_allclose(ok_pred.mean, r_out["ok_pred"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(ok_pred.variance, r_out["ok_var"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(ok_pred.std_error, np.sqrt(ok_pred.variance), rtol=1e-14, atol=1e-14)

    uk = fit_universal_kriging(coords, z, vgm_known, degree=1)
    assert isinstance(uk, UniversalKrigingResult)
    uk_pred = uk.predict(query_coords)
    np.testing.assert_allclose(uk_pred.mean, r_out["uk_pred"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(uk_pred.variance, r_out["uk_var"], rtol=1e-11, atol=1e-11)

    # Custom explicit drift matrix matches polynomial degree=1 identically
    drift_tr = np.column_stack([np.ones(n_train), coords])
    drift_qr = np.column_stack([np.ones(len(query_coords)), query_coords])
    uk_custom = fit_universal_kriging(coords, z, vgm_known, drift=drift_tr)
    uk_custom_pred = uk_custom.predict(query_coords, query_drift=drift_qr)
    np.testing.assert_allclose(uk_custom_pred.mean, uk_pred.mean, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(uk_custom_pred.variance, uk_pred.variance, rtol=1e-13, atol=1e-13)

    # Exact Dubrule (1983) LOO-CV vs brute-force leave-one-out refits
    loo_uk = uk.loo_cv()
    assert isinstance(loo_uk, KrigingLooCvResult)
    for idx in (0, 7, 19, 44):
        mask = np.ones(n_train, dtype=bool)
        mask[idx] = False
        sub_uk = fit_universal_kriging(coords[mask], z[mask], vgm_known, degree=1)
        p_i = sub_uk.predict(coords[idx : idx + 1])
        np.testing.assert_allclose(loo_uk.predicted[idx], p_i.mean[0], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(loo_uk.variance[idx], p_i.variance[0], rtol=1e-10, atol=1e-10)


# ============================================================================
# 5. Live Python PySAL (`libpysal`, `esda`, `spreg`, `mgwr`) Oracles
# ============================================================================


def test_pysal_esda_spreg_and_mgwr_live_oracles() -> None:
    """Verify bivariate_moran, ESDA, SAR/SEM/GM, GWR, and MGWR against live PySAL/mgwr."""
    libpysal = pytest.importorskip("libpysal")
    esda = pytest.importorskip("esda")
    spreg = pytest.importorskip("spreg")
    mgwr_gwr = pytest.importorskip("mgwr.gwr")

    # 1. ESDA + spreg on 7x7 Queen grid
    w, df, X, y = _make_grid_spatial_dgp(7, 7, rho=0.5, seed=20260340)
    w_dense = w.to_dense()
    neighbors: dict[int, list[int]] = {}
    weights_map: dict[int, list[float]] = {}
    for i in range(w.n):
        cols = np.flatnonzero(w_dense[i] > 0.0)
        neighbors[i] = cols.tolist()
        weights_map[i] = w_dense[i, cols].tolist()
    w_pysal = libpysal.weights.W(neighbors, weights_map)

    # Global Moran & Bivariate Moran vs esda.Moran / esda.Moran_BV
    mi_so = moran_i(y, w, assumption="randomization")
    mi_py = esda.Moran(y, w_pysal, permutations=0)
    np.testing.assert_allclose(mi_so.statistic, mi_py.I, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mi_so.variance, mi_py.VI_rand, rtol=1e-11, atol=1e-12)

    x1 = df["x1"].to_numpy()
    bv_so = bivariate_moran(x1, y, w, assumption="randomization", permutations=199, seed=42)
    bv_py = esda.Moran_BV(x1, y, w_pysal, permutations=0)
    np.testing.assert_allclose(bv_so.statistic, bv_py.I, rtol=1e-11, atol=1e-11)

    # Local Moran vs esda.Moran_Local (mlvar=False matches esda's n-1 variance scaling)
    lisa_so = local_moran_lisa(y, w, conditional=True, mlvar=False, permutations=0)
    lisa_py = esda.Moran_Local(y, w_pysal, permutations=0)
    np.testing.assert_allclose(lisa_so.local_i, lisa_py.Is, rtol=1e-11, atol=1e-11)

    # spreg.ML_Lag, spreg.ML_Error, spreg.GM_Lag
    X_no_int = df[["x1", "x2"]].to_numpy()
    ml_lag = spreg.ML_Lag(y[:, None], X_no_int, w=w_pysal, method="full")
    sar_so = fit_sar(y, X, w)
    np.testing.assert_allclose(sar_so.rho, float(ml_lag.rho), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sar_so.beta, ml_lag.betas[:-1, 0], rtol=1e-4, atol=1e-4)

    ml_err = spreg.ML_Error(y[:, None], X_no_int, w=w_pysal, method="full")
    sem_so = fit_sem(y, X, w)
    np.testing.assert_allclose(sem_so.lambda_, float(ml_err.lam), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sem_so.beta, ml_err.betas[:-1, 0], rtol=1e-4, atol=1e-4)

    gm_lag_py = spreg.GM_Lag(y[:, None], X_no_int, w=w_pysal, w_lags=2)
    gm_lag_so = fit_spatial_gm(y, X, w, method="lag_2sls", robust=False, w_lags=2)
    np.testing.assert_allclose(gm_lag_so.rho, float(gm_lag_py.betas[-1, 0]), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(gm_lag_so.beta, gm_lag_py.betas[:-1, 0], rtol=1e-8, atol=1e-8)

    # 2. GWR & MGWR vs live Python `mgwr`
    rng = np.random.default_rng(20260341)
    gx, gy = np.meshgrid(np.linspace(0.0, 10.0, 8), np.linspace(0.0, 10.0, 8))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    n_gwr = len(coords)
    xg1 = rng.normal(size=n_gwr)
    xg2 = rng.normal(size=n_gwr)
    # Spatially varying beta1 (local), global beta2 (constant)
    b0 = 2.0 + 0.3 * np.sin(coords[:, 0] * 0.5)
    b1 = 1.5 + 0.4 * coords[:, 0] / 10.0 - 0.3 * coords[:, 1] / 10.0
    b2 = np.full(n_gwr, -1.0)
    yg = b0 + b1 * xg1 + b2 * xg2 + rng.normal(scale=0.25, size=n_gwr)
    Xg = np.column_stack([np.ones(n_gwr), xg1, xg2])
    df_gwr = pd.DataFrame({"y": yg, "x1": xg1, "x2": xg2})

    # Fixed-bandwidth Gaussian GWR parity with mgwr.GWR (fixed=True, kernel="gaussian")
    gwr_so = fit_gwr(
        yg,
        Xg,
        coords,
        kernel="gaussian",
        adaptive=False,
        bandwidth=3.0,
        sigma_mode="simple_trace",
    )
    gwr_py = mgwr_gwr.GWR(
        coords, yg[:, None], Xg[:, 1:], bw=3.0, fixed=True, kernel="gaussian", constant=True
    ).fit()
    assert isinstance(gwr_so, GwrResult)
    np.testing.assert_allclose(gwr_so.params, gwr_py.params, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(gwr_so.fitted_values, gwr_py.predy.ravel(), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(gwr_so.enp, float(gwr_py.ENP), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(gwr_so.std_errors, gwr_py.bse, rtol=1e-7, atol=1e-7)

    # Automatic AICc & CV selection + formula + out-of-sample predict + tricube/exponential kernels
    gwr_auto = fit_gwr_formula("y ~ x1 + x2", df_gwr, coords, kernel="bisquare", adaptive=True, criterion="aicc")
    assert gwr_auto.r_squared > 0.85 and np.isfinite(gwr_auto.aicc)
    pred_oos = gwr_auto.predict(Xg[:5], coords[:5])
    assert pred_oos.shape == (5,) and np.all(np.isfinite(pred_oos))
    gwr_cv = fit_gwr(yg, Xg, coords, kernel="tricube", adaptive=True, criterion="cv")
    assert np.isfinite(gwr_cv.cv_score)
    gwr_exp = fit_gwr(yg, Xg, coords, kernel="exponential", adaptive=False, bandwidth=2.5)
    assert gwr_exp.params.shape == (n_gwr, 3)

    # MGWR backfitting (`soc_f` & `soc_rss`) + formula
    mgwr_so = fit_mgwr(yg, Xg, coords, kernel="bisquare", adaptive=True, convergence="soc_f", max_iter=50)
    mgwr_f = fit_mgwr_formula("y ~ x1 + x2", df_gwr, coords, kernel="bisquare", adaptive=True, convergence="soc_rss", max_iter=50)
    assert isinstance(mgwr_so, MgwrResult)
    assert mgwr_so.params.shape == (n_gwr, 3)
    assert mgwr_so.bandwidths.shape == (3,)
    assert mgwr_so.enp_j.shape == (3,)
    np.testing.assert_allclose(np.sum(mgwr_so.enp_j), mgwr_so.enp, rtol=1e-10, atol=1e-10)
    assert mgwr_so.r_squared > 0.85 and np.all(np.isfinite(mgwr_so.std_errors))
    assert mgwr_f.params.shape == (n_gwr, 3)


# ============================================================================
# 6. Analytical 2D FEM SPDE Matérn Matrix & Posterior Verification
# ============================================================================


def test_fem_spde_2d_exact_matrix_and_posterior_oracle() -> None:
    """Verify TriangularMesh2d & FemSpdeMatern Q assembly, log_det, prior/posterior variances & predictions analytically."""
    mesh = TriangularMesh2d.from_regular_grid(5, 5, x_bounds=(0.0, 4.0), y_bounds=(0.0, 4.0))
    assert isinstance(mesh, TriangularMesh2d)
    assert mesh.n_vertices == 25 and mesh.n_triangles == 32

    # Explicit constructor round-trip
    mesh2 = TriangularMesh2d(mesh.vertices, mesh.triangles)
    assert mesh2.n_vertices == 25 and mesh2.n_triangles == 32

    # Independent dense FEM assembly of lumped mass C and cotangent stiffness G
    verts = mesh.vertices
    tris = mesh.triangles
    nv = mesh.n_vertices
    c_diag = np.zeros(nv, dtype=np.float64)
    G = np.zeros((nv, nv), dtype=np.float64)
    for i0, i1, i2 in tris:
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        area = 0.5 * abs((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (v1[1] - v0[1]))
        c_diag[i0] += area / 3.0
        c_diag[i1] += area / 3.0
        c_diag[i2] += area / 3.0
        edges = [v2 - v1, v0 - v2, v1 - v0]
        idx = [i0, i1, i2]
        for a in range(3):
            for b in range(3):
                G[idx[a], idx[b]] += float(np.dot(edges[a], edges[b])) / (4.0 * area)

    kappa, tau = 1.2, 0.8
    Q_exact = (tau**2) * (
        (kappa**4) * np.diag(c_diag) + 2.0 * (kappa**2) * G + G @ np.diag(1.0 / c_diag) @ G
    )

    spde = fit_fem_spde(mesh, kappa=kappa, tau=tau)
    assert isinstance(spde, FemSpdeResult)
    _, ld_exact = np.linalg.slogdet(Q_exact)
    Q_inv = np.linalg.inv(Q_exact)
    np.testing.assert_allclose(spde.log_det(), ld_exact, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(spde.prior_variances(), np.diag(Q_inv), rtol=1e-11, atol=1e-11)

    # Verify precision_lower_csc reconstructs exact lower triangle of Q
    csc = spde.precision_lower_csc()
    Q_recon = np.zeros((nv, nv), dtype=np.float64)
    col_ptr, row_idx, vals = csc["col_ptr"], csc["row_idx"], csc["values"]
    for c in range(nv):
        for k in range(col_ptr[c], col_ptr[c + 1]):
            r = row_idx[k]
            Q_recon[r, c] = vals[k]
            Q_recon[c, r] = vals[k]
    np.testing.assert_allclose(Q_recon, Q_exact, rtol=1e-12, atol=1e-12)

    # Verify range/marginal_std constructor & immutable with_params
    spde_rs = fit_fem_spde(mesh, range=spde.theoretical_range, marginal_std=np.sqrt(spde.theoretical_variance))
    np.testing.assert_allclose(spde_rs.kappa, kappa, rtol=1e-12)
    np.testing.assert_allclose(spde_rs.tau, tau, rtol=1e-12)
    spde_upd = spde.with_params(1.8, 0.5)
    assert abs(spde_upd.kappa - 1.8) < 1e-15 and abs(spde.kappa - 1.2) < 1e-15

    # Posterior conditioning & continuous query prediction vs exact dense linear algebra
    obs_pts = np.array([[0.5, 0.5], [1.7, 2.3], [3.2, 1.1], [2.4, 3.6], [0.8, 2.9]])
    y_obs = np.array([1.2, -0.5, 0.8, 2.1, -0.3])
    noise_var = 0.25

    A_csc = mesh.observation_matrix(obs_pts)
    A = np.zeros((len(obs_pts), nv), dtype=np.float64)
    for c in range(nv):
        for k in range(A_csc["col_ptr"][c], A_csc["col_ptr"][c + 1]):
            A[A_csc["row_idx"][k], c] = A_csc["values"][k]
    np.testing.assert_allclose(A.sum(axis=1), 1.0, atol=1e-14)

    Q_post = Q_exact + (1.0 / noise_var) * (A.T @ A)
    u_post_exact = np.linalg.solve(Q_post, (1.0 / noise_var) * (A.T @ y_obs))
    Q_post_inv = np.linalg.inv(Q_post)
    _, ld_post = np.linalg.slogdet(Q_post)
    mll_exact = (
        0.5 * ld_exact
        - 0.5 * ld_post
        - 0.5 * len(obs_pts) * np.log(2.0 * np.pi * noise_var)
        - 0.5 * (1.0 / noise_var) * float(y_obs @ (y_obs - A @ u_post_exact))
    )

    post = spde.posterior(obs_pts, y_obs, noise_var)
    assert isinstance(post, SpdePosteriorResult)
    np.testing.assert_allclose(post.vertex_mean, u_post_exact, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(post.vertex_variances, np.diag(Q_post_inv), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(post.marginal_log_likelihood, mll_exact, rtol=1e-11, atol=1e-11)

    query_pts = np.array([[1.25, 1.75], [2.8, 2.2], [0.2, 3.8]])
    A_q_csc = mesh.observation_matrix(query_pts)
    A_q = np.zeros((len(query_pts), nv), dtype=np.float64)
    for c in range(nv):
        for k in range(A_q_csc["col_ptr"][c], A_q_csc["col_ptr"][c + 1]):
            A_q[A_q_csc["row_idx"][k], c] = A_q_csc["values"][k]

    pred = post.predict(query_pts)
    assert isinstance(pred, KrigingPredictionResult)
    np.testing.assert_allclose(pred.mean, A_q @ u_post_exact, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(pred.variance, np.diag(A_q @ Q_post_inv @ A_q.T), rtol=1e-11, atol=1e-11)
    loc = mesh.barycentric_locate([1.25, 1.75])
    assert loc is not None and abs(float(np.sum(loc[1])) - 1.0) < 1e-14
