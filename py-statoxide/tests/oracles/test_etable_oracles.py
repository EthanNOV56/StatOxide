"""Live oracle and adversarial tests for `statoxide.etable` (`so-core::table` / `ADR-006`).

Verifies multi-model coefficient alignment, refit-free covariance switching (`HC0`–`HC4`,
`HAC`, `clustered`), significance-star presets, uncertainty sub-rows, absorbed fixed-effects
display, goodness-of-fit diagnostics, and deterministic 5-format escaping (`console`,
`markdown`, `latex`, `html`, `typst`) across `LinearResult`, `GlmResult`, `FeOlsResult`,
and `IvResult` against live `statsmodels` (`ols`, `glm`, `summary_col`) and exact analytical
references.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.iolib.summary2 import summary_col

import statoxide as so

pytestmark = pytest.mark.oracle


def _panel_dataset(n_firms: int = 15, n_years: int = 6, seed: int = 20261227) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_firms * n_years
    firm_id = np.repeat(np.arange(n_firms, dtype=np.int64), n_years)
    year_id = np.tile(np.arange(n_years, dtype=np.int64), n_firms)
    alpha_f = 0.4 * firm_id.astype(np.float64)
    gamma_t = 0.25 * year_id.astype(np.float64)

    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    z = rng.standard_normal(n)
    u = 0.35 * rng.standard_normal(n)
    endog = 0.85 * z + 0.40 * u + 0.30 * rng.standard_normal(n)
    y = 1.5 + alpha_f + gamma_t + 2.0 * x1 - 0.8 * x2 + 1.25 * endog + u

    lin_p = -0.15 + 0.95 * x1 - 0.55 * x2
    prob = 1.0 / (1.0 + np.exp(-lin_p))
    y_bin = (rng.uniform(size=n) < prob).astype(np.float64)

    return {
        "y": y,
        "y_bin": y_bin,
        "x1": x1,
        "x2": x2,
        "endog": endog,
        "z": z,
        "firm": firm_id,
        "year": year_id,
    }


def _extract_row_cells(markdown_table: str, label: str) -> list[str]:
    prefix = f"| {label} |"
    for line in markdown_table.splitlines():
        if line.startswith(prefix):
            parts = [cell.strip() for cell in line.strip().strip("|").split("|")]
            return parts[1:]
    raise AssertionError(f"Row `{label}` not found in table:\n{markdown_table}")


def _extract_subrow_cells(markdown_table: str, label: str) -> list[str]:
    lines = markdown_table.splitlines()
    prefix = f"| {label} |"
    for idx, line in enumerate(lines):
        if line.startswith(prefix):
            sub_line = lines[idx + 1]
            parts = [cell.strip() for cell in sub_line.strip().strip("|").split("|")]
            return parts[1:]
    raise AssertionError(f"Sub-row after `{label}` not found in table:\n{markdown_table}")


def _strip_stars(cell: str) -> float:
    cleaned = re.sub(r"[*\.`\\]+$", "", cell.strip())
    return float(cleaned)


def _strip_parens(cell: str) -> float:
    m = re.search(r"([+-]?\d+\.\d+(?:e[+-]?\d+)?)", cell)
    assert m is not None, f"Could not parse float from `{cell}`"
    return float(m.group(1))


def test_etable_ols_alignment_and_values_match_statsmodels_summary_col() -> None:
    """Multi-model OLS `etable` matches `statsmodels.ols` + `summary_col` estimates, SEs, stars, and GoF."""
    data = _panel_dataset()
    df_sm = pd.DataFrame({k: v for k, v in data.items() if k in ("y", "x1", "x2", "endog")})

    m1_so = so.reg.fit_ols_formula("y ~ x1", data)
    m2_so = so.reg.fit_ols_formula("y ~ x1 + x2", data)
    m3_so = so.reg.fit_ols_formula("y ~ x1 + x2 + endog", data)

    m1_sm = smf.ols("y ~ x1", data=df_sm).fit()
    m2_sm = smf.ols("y ~ x1 + x2", data=df_sm).fit()
    m3_sm = smf.ols("y ~ x1 + x2 + endog", data=df_sm).fit()

    sm_tbl = summary_col(
        [m1_sm, m2_sm, m3_sm],
        model_names=["(1)", "(2)", "(3)"],
        stars=True,
        float_format="%0.4f",
        info_dict={"N": lambda x: f"{int(x.nobs)}", "R2": lambda x: f"{x.rsquared:.4f}"},
    )
    assert "(1)" in sm_tbl.as_text()

    md = so.etable(
        [m1_so, m2_so, m3_so],
        names=["(1)", "(2)", "(3)"],
        title="Nested OLS Models",
        fmt="markdown",
        stars="econometrics",
        digits=4,
    )

    # Verify parameter alignment (blank cells for omitted regressors) and exact numeric parity.
    x1_est = _extract_row_cells(md, "x1")
    x1_se = _extract_subrow_cells(md, "x1")
    for idx, sm_fit in enumerate((m1_sm, m2_sm, m3_sm)):
        assert abs(_strip_stars(x1_est[idx]) - round(float(sm_fit.params["x1"]), 4)) <= 1e-4 + 1e-12
        assert abs(_strip_parens(x1_se[idx]) - round(float(sm_fit.bse["x1"]), 4)) <= 1e-4 + 1e-12

    x2_est = _extract_row_cells(md, "x2")
    assert x2_est[0] == ""
    assert abs(_strip_stars(x2_est[1]) - round(float(m2_sm.params["x2"]), 4)) <= 1e-4 + 1e-12
    assert abs(_strip_stars(x2_est[2]) - round(float(m3_sm.params["x2"]), 4)) <= 1e-4 + 1e-12

    endog_est = _extract_row_cells(md, "endog")
    assert endog_est[0] == ""
    assert endog_est[1] == ""
    assert abs(_strip_stars(endog_est[2]) - round(float(m3_sm.params["endog"]), 4)) <= 1e-4 + 1e-12

    # Check Econometrics star thresholds (`*** < 0.01`, `** < 0.05`, `* < 0.10`) match statsmodels p-values.
    for p_name, row_vals in (("x1", x1_est), ("x2", x2_est), ("endog", endog_est)):
        for idx, sm_fit in enumerate((m1_sm, m2_sm, m3_sm)):
            if p_name not in sm_fit.pvalues:
                continue
            pval = float(sm_fit.pvalues[p_name])
            expected_stars = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.10 else ""
            if expected_stars:
                assert row_vals[idx].endswith(f"`{expected_stars}`") or row_vals[idx].endswith(expected_stars)

    # Check diagnostics footer matches statsmodels N and R2.
    obs_cells = _extract_row_cells(md, "Observations")
    assert obs_cells == [str(int(m1_sm.nobs)), str(int(m2_sm.nobs)), str(int(m3_sm.nobs))]
    r2_cells = _extract_row_cells(md, "R2")
    for idx, sm_fit in enumerate((m1_sm, m2_sm, m3_sm)):
        assert abs(float(r2_cells[idx]) - round(float(sm_fit.rsquared), 4)) <= 1e-4 + 1e-12


def test_etable_heterogeneous_ols_glm_feols_iv_and_refit_free_vcov() -> None:
    """Heterogeneous `etable([ols, glm, fe, iv])` + refit-free VCOV overrides match live oracles."""
    data = _panel_dataset()
    firm_str = [f"f{i}" for i in data["firm"]]
    year_str = [f"y{t}" for t in data["year"]]
    tbl_data = {**data, "firm_cat": firm_str, "year_cat": year_str}

    ols = so.reg.fit_ols_formula("y ~ x1 + x2", tbl_data)
    glm = so.reg.fit_glm_formula("y_bin ~ x1 + x2", tbl_data, family="binomial")
    fe = so.panel.fit_fe_ols_formula("y ~ x1 + x2 | firm_cat + year_cat", tbl_data)
    iv = so.panel.fit_iv_formula("y ~ x1 | firm_cat + year_cat | (endog ~ z)", tbl_data)

    # 1. Heterogeneous 4-model table with FE counts and per-model refit-free VCOV overrides.
    md = so.etable(
        [ols, glm, fe, iv],
        fmt="markdown",
        fe_display="count",
        vcov=["hc3", "hc1", {"vcov_kind": "clustered", "clusters": data["firm"]}, None],
        digits=5,
    )

    # Verify refit-free OLS HC3 SE matches statsmodels HC3 and GLM HC1 matches
    # statsmodels HC0 * sqrt(n / (n - p)) (R sandwich::vcovHC HC1 convention) to 5 digits.
    df_sm = pd.DataFrame(data)
    sm_ols_hc3 = smf.ols("y ~ x1 + x2", data=df_sm).fit(cov_type="HC3")
    sm_glm_hc0 = smf.glm("y_bin ~ x1 + x2", data=df_sm, family=sm.families.Binomial()).fit(
        cov_type="HC0"
    )
    n_obs = len(data["y"])
    glm_hc1_expected = float(sm_glm_hc0.bse["x1"]) * np.sqrt(n_obs / (n_obs - 3))
    fe_cl_direct = so.panel.fit_fe_ols_formula(
        "y ~ x1 + x2 | firm_cat + year_cat",
        tbl_data,
        vcov="clustered",
        clusters=data["firm"],
    )

    x1_se_cells = _extract_subrow_cells(md, "x1")
    assert abs(_strip_parens(x1_se_cells[0]) - round(float(sm_ols_hc3.bse["x1"]), 5)) <= 1e-5 + 1e-12
    assert abs(_strip_parens(x1_se_cells[1]) - round(glm_hc1_expected, 5)) <= 1e-5 + 1e-12
    assert abs(_strip_parens(x1_se_cells[2]) - round(float(fe_cl_direct.std_errors[0]), 5)) <= 1e-5 + 1e-12
    assert abs(_strip_parens(x1_se_cells[3]) - round(float(iv.std_errors[0]), 5)) <= 1e-5 + 1e-12

    # Also verify GLM refit-free HC0 directly against statsmodels GLM HC0.
    md_glm_hc0 = so.etable([glm], fmt="markdown", vcov="hc0", digits=5)
    assert (
        abs(_strip_parens(_extract_subrow_cells(md_glm_hc0, "x1")[0]) - round(float(sm_glm_hc0.bse["x1"]), 5))
        <= 1e-5 + 1e-12
    )

    # Verify FE indicators (Markdown-escaped underscores), extra GoF rows, and Std. Errors labels.
    assert _extract_row_cells(md, r"FE: firm\_cat") == ["No", "No", "Yes (15)", "Yes (15)"]
    assert _extract_row_cells(md, r"FE: year\_cat") == ["No", "No", "Yes (6)", "Yes (6)"]
    std_err_row = _extract_row_cells(md, "Std. Errors")
    assert std_err_row[0] == "HC3"
    assert std_err_row[1] == "HC1"
    assert "Clustered" in std_err_row[2]
    assert "Pseudo R2" in md
    assert "Within R2" in md
    assert "First-Stage F" in md

    # Check checkmark FE display default.
    md_check = so.etable([ols, fe], fmt="markdown", fe_display="checkmark")
    assert _extract_row_cells(md_check, r"FE: firm\_cat") == ["No", "Yes"]


def test_etable_all_five_formats_and_adversarial_escaping() -> None:
    """All 5 renderers (`console`, `markdown`, `latex`, `html`, `typst`) deterministically escape specials."""
    data = _panel_dataset(n_firms=8, n_years=5, seed=77)
    m1 = so.reg.fit_ols_formula("y ~ x1", data)
    m2 = so.reg.fit_ols_formula("y ~ x1 + x2", data)

    hostile_title = 'Q1_Rate & 100% <script>alert("x")</script> [10pt] // ~ # $ ^ {a}'
    hostile_rename = {"x1": "rate_pct_%&$#_{}^~[]|/*<tag>"}
    hostile_note = "Note: a_b | c*d // [2em] <img src=x onerror=1> ~ $100"

    common_kwargs = {
        "names": ["M_1 & base", "M_2 [full]"],
        "title": hostile_title,
        "rename": hostile_rename,
        "notes": [hostile_note],
        "digits": 3,
    }

    console = so.etable([m1, m2], fmt="console", **common_kwargs)
    md = so.etable([m1, m2], fmt="markdown", **common_kwargs)
    tex = so.etable([m1, m2], fmt="latex", **common_kwargs)
    html = so.etable([m1, m2], fmt="html", **common_kwargs)
    typst = so.etable([m1, m2], fmt="typst", **common_kwargs)

    # Determinism check: identical call produces byte-identical output.
    assert tex == so.etable([m1, m2], fmt="latex", **common_kwargs)

    # Console structural checks.
    assert hostile_title in console
    assert "M_1 & base" in console
    assert "Observations" in console

    # Markdown escaping checks (pipes, brackets, underscores, angle brackets escaped).
    assert "\\|" in md
    assert "\\_" in md
    assert "\\[" in md and "\\]" in md
    assert "\\<script\\>" in md

    # LaTeX booktabs & injection guards (`{[}`, `{]}`, `\%`, `\&`, `\_`, `\$`, `\#`).
    assert "\\toprule" in tex and "\\midrule" in tex and "\\bottomrule" in tex
    assert "{[}10pt{]}" in tex
    assert "{[}2em{]}" in tex
    assert "\\%" in tex and "\\&" in tex and "\\_" in tex and "\\$" in tex and "\\#" in tex

    # HTML XSS safety: zero unescaped `<script>` or `<img>` tags.
    assert "<table>" in html and "</table>" in html
    assert "<script>" not in html
    assert "<img" not in html
    assert "&lt;script&gt;" in html
    assert "&amp;" in html

    # Typst `#table(...)` and comment/tilde escaping (`\/`, `\~`, `\#`, `\$`).
    assert "#table(" in typst
    assert "\\/\\/" in typst
    assert "\\~" in typst
    assert "\\#" in typst


def test_etable_options_stars_uncertainty_intercept_keep_drop_single_model() -> None:
    """Exercise all stars presets, uncertainty modes, intercept positions, keep/drop, and single-model input."""
    data = _panel_dataset(n_firms=10, n_years=4, seed=99)
    m1 = so.reg.fit_ols_formula("y ~ x1 + x2", data)
    m2 = so.reg.fit_ols_formula("y ~ x2 + x1", data)

    # Single model handle directly (not wrapped in list).
    single = so.etable(m1, fmt="console", notes="Single model note")
    assert "Single model note" in single
    assert "(Intercept)" in single

    # Uncertainty modes: se, statistic, ci, p_value.
    u_se = so.etable([m1], fmt="console", uncertainty="se")
    u_stat = so.etable([m1], fmt="console", uncertainty="statistic")
    u_ci = so.etable([m1], fmt="console", uncertainty="ci")
    u_p = so.etable([m1], fmt="console", uncertainty="p_value")
    assert "Standard errors in parentheses." in u_se
    assert "Test statistics in square brackets." in u_stat
    assert "Confidence intervals in square brackets." in u_ci
    assert "p-values in parentheses." in u_p
    assert "(p=" in u_p

    # Stars presets: default/True, econometrics, none/False/None.
    s_default = so.etable([m1], stars="default")
    s_true = so.etable([m1], stars=True)
    assert s_default == s_true
    assert "p < 0.001" in s_default

    s_econ = so.etable([m1], stars="econometrics")
    assert "*** p < 0.01" in s_econ

    s_none = so.etable([m1], stars="none")
    assert s_none == so.etable([m1], stars=False)
    assert s_none == so.etable([m1], stars=None)
    assert "Signif. codes:" not in s_none

    # Intercept positioning (`first`, `last`, `as_seen`).
    md_first = so.etable([m1, m2], fmt="markdown", intercept_pos="first")
    md_last = so.etable([m1, m2], fmt="markdown", intercept_pos="last")
    md_seen = so.etable([m1, m2], fmt="markdown", intercept_pos="as_seen")
    assert md_first.index("(Intercept)") < md_first.index("| x1 |")
    assert md_last.index("| x2 |") < md_last.index("(Intercept)")
    assert "(Intercept)" in md_seen

    # Keep & drop filtering.
    md_keep = so.etable([m1, m2], fmt="markdown", keep=["x1"])
    assert "| x1 |" in md_keep
    assert "| x2 |" not in md_keep
    assert "(Intercept)" not in md_keep

    md_drop = so.etable([m1, m2], fmt="markdown", drop=["(Intercept)", "x2"])
    assert "| x1 |" in md_drop
    assert "| x2 |" not in md_drop
    assert "(Intercept)" not in md_drop


def test_etable_strict_refusals_and_adr005_sampling_homoskedastic_guard() -> None:
    """Verify loud, typed refusals (empty models, Sampling+homoskedastic, IV/GLS vcov override, bad options)."""
    data = _panel_dataset(n_firms=8, n_years=4, seed=123)
    w = np.linspace(1.0, 2.0, len(data["y"]))

    # ADR-005 red line: Sampling weights + homoskedastic VCOV MUST fail in etable(..., vcov="homoskedastic").
    ols_pw = so.reg.fit_ols_formula(
        "y ~ x1 + x2", data, weights=w, weight_type="sampling", vcov_kind="hc1"
    )
    with pytest.raises(so.StatOxideError):
        so.etable([ols_pw], vcov="homoskedastic")

    glm_pw = so.reg.fit_glm_formula(
        "y_bin ~ x1 + x2", data, family="binomial", weights=w, weight_type="sampling", vcov_kind="hc1"
    )
    with pytest.raises(so.StatOxideError):
        so.etable([glm_pw], vcov="homoskedastic")

    fe_pw = so.panel.fit_fe_ols_formula(
        "y ~ x1 + x2 | firm", data, weights=w, weight_type="sampling", vcov="hc1"
    )
    with pytest.raises(so.StatOxideError):
        so.etable([fe_pw], vcov="homoskedastic")

    # Empty models sequence -> StatOxideError.
    with pytest.raises(so.StatOxideError):
        so.etable([])

    # IV refit-free vcov override -> ValueError (never silently ignored).
    iv = so.panel.fit_iv_formula("y ~ x1 | firm | (endog ~ z)", data)
    with pytest.raises(ValueError, match="not supported on IvResult"):
        so.etable([iv], vcov="hc3")

    # GLS refit-free vcov override -> ValueError.
    n = len(data["y"])
    x_mat = np.column_stack([np.ones(n), data["x1"], data["x2"]])
    gls = so.reg.fit_gls(x_mat, data["y"], np.eye(n))
    with pytest.raises(ValueError, match="GLS"):
        so.etable([gls], vcov="hc3")

    # Mismatched names / per-model vcov lengths & unknown dict keys.
    ols = so.reg.fit_ols_formula("y ~ x1", data)
    with pytest.raises(so.StatOxideError):
        so.etable([ols], names=["(1)", "(2)"])
    with pytest.raises(ValueError, match="must match number of models"):
        so.etable([ols], vcov=["hc1", "hc3"])
    with pytest.raises(ValueError, match="unknown vcov override key"):
        so.etable([ols], vcov={"vcov_kind": "hc1", "bogus_key": 1})

    # Invalid format/stars/uncertainty/intercept_pos/fe_display/digits/types.
    with pytest.raises(ValueError, match="invalid table format"):
        so.etable([ols], fmt="rtf")
    with pytest.raises(ValueError, match="invalid stars preset"):
        so.etable([ols], stars="bogus")
    with pytest.raises(ValueError, match="invalid uncertainty display"):
        so.etable([ols], uncertainty="iqr")
    with pytest.raises(ValueError, match="invalid intercept_pos"):
        so.etable([ols], intercept_pos="middle")
    with pytest.raises(ValueError, match="invalid fe_display"):
        so.etable([ols], fe_display="icons")
    with pytest.raises(TypeError, match="not bool"):
        so.etable([ols], digits=True)
    with pytest.raises(so.StatOxideError):
        so.etable([ols], digits=16)
    with pytest.raises(TypeError, match="expected LinearResult"):
        so.etable([{"not": "a model"}])
    with pytest.raises(TypeError):
        so.etable("not_a_model")
