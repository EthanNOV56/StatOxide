"""ADR-005 formula missing-value, non-finite, and transform-domain oracle tests.

Verifies `statoxide.formula` (`materialize_formula` and `FormulaEncoding.transform`)
under `missing="omit"`, `"raise"`, and `"propagate"`:
  1. `±Inf` in `y`, `X`, or `f64` fixed-effect columns NEVER silently omits under `"omit"`
     and raises `StatOxideError` under all three policies.
  2. Finite-input transform domain failures (`log(-2.0)`, `log(0.0)`, `sqrt(-1.0)`,
     `I(1 / x)` at `0.0`, `I(x / x)` at `0.0`, `exp(1000.0)`) raise `StatOxideError`
     even under `missing="omit"` and `"propagate"`.
  3. Genuine `NaN` values under `y ~ log(x)` and structural `L(x, 1)` / `D(x, 1)` lag
     boundaries omit cleanly under `missing="omit"` and match live R `model.matrix`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any

import numpy as np
import pytest

import statoxide as so

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None
requires_r = pytest.mark.skipif(not HAS_RSCRIPT, reason="Rscript not found in PATH")


def _run_r_json(r_body: str) -> dict[str, Any]:
    wrapper = f"""
options(digits = 17, scipen = 999)
fmt_num <- function(x) {{
  if (is.na(x) || is.nan(x)) return("null")
  sprintf("%.17g", x)
}}
to_json_vec <- function(v) {{
  paste0("[", paste(vapply(as.numeric(v), fmt_num, character(1)), collapse = ","), "]")
}}
to_json_mat <- function(m) {{
  rows <- apply(m, 1, to_json_vec)
  paste0("[", paste(rows, collapse = ","), "]")
}}
{r_body}
"""
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-e", wrapper],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


@pytest.mark.parametrize("inf_val", [np.inf, -np.inf])
@pytest.mark.parametrize("missing", ["omit", "raise", "propagate"])
def test_formula_rejects_infinity_across_all_policies(inf_val: float, missing: str) -> None:
    d_y = {"y": np.array([1.0, inf_val, 3.0]), "x": np.array([1.0, np.nan, 3.0])}
    d_x = {"y": np.array([1.0, np.nan, 3.0]), "x": np.array([1.0, inf_val, 3.0])}
    d_fe = {
        "y": np.array([1.0, 2.0, 3.0]),
        "x": np.array([1.0, 2.0, 3.0]),
        "fe": np.array([1.0, inf_val, 2.0]),
    }

    with pytest.raises(so.StatOxideError):
        so.formula.materialize_formula("y ~ x", d_y, missing=missing)
    with pytest.raises(so.StatOxideError):
        so.formula.materialize_formula("y ~ x", d_x, missing=missing)
    with pytest.raises(so.StatOxideError):
        so.formula.materialize_formula("y ~ x | fe", d_fe, missing=missing)

    # Fitted FormulaEncoding.transform must enforce the same ±Inf rejection.
    train = {"y": np.array([1.0, 2.0, 3.0]), "x": np.array([1.0, 2.0, 3.0])}
    enc = so.formula.fit_formula("y ~ x", train, missing="omit")
    with pytest.raises(so.StatOxideError):
        enc.transform({"x": np.array([1.0, inf_val, 3.0])}, missing=missing)


@pytest.mark.parametrize("missing", ["omit", "raise", "propagate"])
@pytest.mark.parametrize(
    ("formula", "x_vals"),
    [
        ("y ~ log(x)", [2.0, -2.0, 4.0]),
        ("y ~ log(x)", [2.0, 0.0, 4.0]),
        ("y ~ sqrt(x)", [2.0, -1.0, 4.0]),
        ("y ~ I(1 / x)", [2.0, 0.0, 4.0]),
        ("y ~ I(x / x)", [2.0, 0.0, 4.0]),
        ("y ~ exp(x)", [1.0, 1000.0, 2.0]),
    ],
)
def test_formula_rejects_finite_input_transform_domain_errors(
    formula: str, x_vals: list[float], missing: str
) -> None:
    data = {
        "y": np.array([1.0, 2.0, 3.0], dtype=np.float64),
        "x": np.array(x_vals, dtype=np.float64),
    }
    with pytest.raises(so.StatOxideError):
        so.formula.materialize_formula(formula, data, missing=missing)


@requires_r
def test_formula_omit_genuine_nan_and_lag_boundaries_vs_live_r() -> None:
    # Genuine NaN in `x` under `y ~ log(x)` omits cleanly and matches live R `model.matrix`.
    data_log = {
        "y": np.array([1.2, 2.5, 3.1, 4.8, 5.2], dtype=np.float64),
        "x": np.array([1.0, np.nan, 2.5, 4.0, 8.0], dtype=np.float64),
    }
    y_so, x_so, cols_so, _, kept_so = so.formula.materialize_formula(
        "y ~ log(x)", data_log, missing="omit"
    )
    assert cols_so == ["(Intercept)", "log(x)"]
    assert kept_so == [0, 2, 3, 4]

    r_data = _run_r_json(
        """
df <- data.frame(y = c(1.2, 2.5, 3.1, 4.8, 5.2), x = c(1.0, NA_real_, 2.5, 4.0, 8.0))
mf <- model.frame(y ~ log(x), data = df, na.action = na.omit)
mm <- model.matrix(y ~ log(x), data = mf)
cat(sprintf('{"y":%s,"x":%s}', to_json_vec(mf$y), to_json_mat(mm)))
"""
    )
    np.testing.assert_allclose(y_so, r_data["y"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(x_so, r_data["x"], rtol=1e-13, atol=1e-13)

    # Structural L(x, 1) / D(x, 1) lag boundaries still omit row 0 cleanly under "omit".
    data_lag = {
        "y": np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64),
        "x": np.array([1.0, 4.0, 9.0, 16.0, 25.0], dtype=np.float64),
    }
    y_lag, x_lag, cols_lag, _, kept_lag = so.formula.materialize_formula(
        "y ~ L(x, 1) + D(x, 1)", data_lag, missing="omit"
    )
    assert cols_lag == ["(Intercept)", "L(x, 1)", "D(x, 1)"]
    assert kept_lag == [1, 2, 3, 4]
    np.testing.assert_allclose(y_lag, [20.0, 30.0, 40.0, 50.0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(x_lag[:, 1], [1.0, 4.0, 9.0, 16.0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(x_lag[:, 2], [3.0, 5.0, 7.0, 9.0], rtol=0.0, atol=0.0)

    # Out-of-sample transform rejects finite-input domain error under "omit".
    enc = so.formula.fit_formula("y ~ log(x)", data_log, missing="omit")
    with pytest.raises(so.StatOxideError):
        enc.transform({"x": np.array([1.0, -2.0, 4.0])}, missing="omit")


def test_formula_post_transform_spline_and_interaction_overflow_guards() -> None:
    # 1. scale(x) on extreme finite [-1.5e308, 1.5e308, 1.5e308] computes exact finite z-scores.
    ext = {"y": np.array([1.0, 2.0, 3.0]), "x": np.array([-1.5e308, 1.5e308, 1.5e308])}
    _, x_sc, _, _, _ = so.formula.materialize_formula("y ~ scale(x)", ext, missing="raise")
    np.testing.assert_allclose(
        x_sc[:, 1],
        [-2.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
        rtol=1e-13,
        atol=1e-13,
    )

    # 2. center(x) overflow, poly raw overflow, poly:z (+Inf)*0, and x1:x2 overflow all fail loudly.
    with pytest.raises(so.StatOxideError):
        so.formula.materialize_formula("y ~ center(x)", ext, missing="raise")

    poly_ovf = {
        "y": np.array([1.0, 2.0, 3.0]),
        "x": np.array([1.0, 2.0, 1e160]),
        "z": np.array([1.0, 1.0, 0.0]),
    }
    with pytest.raises(so.StatOxideError):
        so.formula.materialize_formula("y ~ poly(x, 2, raw=true)", poly_ovf, missing="omit")
    with pytest.raises(so.StatOxideError):
        so.formula.materialize_formula("y ~ poly(x, 2, raw=true):z", poly_ovf, missing="raise")

    inter_ovf = {
        "y": np.array([1.0, 2.0, 3.0]),
        "x1": np.array([1.0, 1e200, 3.0]),
        "x2": np.array([1.0, 1e200, 3.0]),
    }
    with pytest.raises(so.StatOxideError):
        so.formula.materialize_formula("y ~ x1:x2", inter_ovf, missing="omit")

    # 3. bs(x, 4) on extreme finite [-1.5e308, 0, 1e308, 1.5e308] stays finite (no NaNs);
    #    out-of-sample ns(x, 3) extrapolation overflow fails loudly.
    bs_ext = {
        "y": np.array([1.0, 2.0, 3.0, 4.0]),
        "x": np.array([-1.5e308, 0.0, 1e308, 1.5e308]),
    }
    _, x_bs, _, _, _ = so.formula.materialize_formula("y ~ bs(x, 4)", bs_ext, missing="raise")
    assert np.all(np.isfinite(x_bs))

    ns_tiny = {
        "y": np.array([1.0, 2.0, 3.0, 4.0]),
        "x": np.array([0.0, 1e-200, 2e-200, 3e-200]),
    }
    enc_ns = so.formula.fit_formula("y ~ ns(x, 3)", ns_tiny, missing="raise")
    with pytest.raises(so.StatOxideError):
        enc_ns.transform({"x": np.array([1e200])}, missing="raise")

