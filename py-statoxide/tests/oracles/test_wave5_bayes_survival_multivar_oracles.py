"""Wave 5 mature-ecosystem live oracle parity test suite for `so-survival`, `so-multivar`, and `so-bayes`.

Cross-validates StatOxide (`statoxide.survival`, `statoxide.multivar`, `statoxide.bayes`,
and `statoxide.bayes_dsl.Model`) live against:
  - `lifelines` 0.30.x (`KaplanMeierFitter`, `NelsonAalenFitter`, `logrank_test`,
                        `multivariate_logrank_test`, `CoxPHFitter`, `CoxTimeVaryingFitter`,
                        `proportional_hazard_test`, `{Weibull,LogNormal,LogLogistic}AFTFitter`,
                        `concordance_index`, `restricted_mean_survival_time`)
  - Live R (`Rscript`: `survival::survfit`, `survdiff`, `coxph`, `basehaz`, `cox.zph`,
            `survreg`, `finegray`; `MASS::lda`, `MASS::qda`) via temp CSV + temp `.R` files
  - `scikit-learn` 1.9.x (`PCA`, `FactorAnalysis`, `CCA`, `LinearDiscriminantAnalysis`,
                          `QuadraticDiscriminantAnalysis`, `GaussianMixture`, `LedoitWolf`,
                          `OAS`, `graphical_lasso`)
  - `scipy` 1.18.x (`genextreme`, `genpareto`, `kendalltau`, `norm`)
  - `arviz` 1.3.x (`rhat`, `ess`, `mcse`, `hdi`, `eti`, `bfmi`, `loo`, `compare`)
  - `pymc` 6.5.x (live NUTS on Bayesian linear regression, Bayesian logistic regression,
                  and non-centered hierarchical Eight Schools)
  - Polars / PyArrow Arrow PyCapsule zero-copy ingestion for `fit_cox_ph_formula`
"""

from __future__ import annotations

import json
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pymc as pm
import pytest
from lifelines import (
    CoxPHFitter,
    CoxTimeVaryingFitter,
    KaplanMeierFitter,
    LogLogisticAFTFitter,
    LogNormalAFTFitter,
    NelsonAalenFitter,
    WeibullAFTFitter,
)
from lifelines.statistics import (
    logrank_test as ll_logrank_test,
)
from lifelines.statistics import (
    multivariate_logrank_test as ll_multivariate_logrank_test,
)
from lifelines.statistics import (
    proportional_hazard_test as ll_proportional_hazard_test,
)
from lifelines.utils import concordance_index as ll_concordance_index
from lifelines.utils import restricted_mean_survival_time as ll_rmst
from scipy import integrate as sp_integrate
from scipy import stats as sp_stats
from sklearn.covariance import OAS, LedoitWolf, graphical_lasso
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.mixture import GaussianMixture

import statoxide as so
from statoxide.bayes_dsl import Model

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None


def _r_has_package(pkg: str) -> bool:
    if not HAS_RSCRIPT:
        return False
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-e", f'cat(requireNamespace("{pkg}", quietly=TRUE))'],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "TRUE"


HAS_R_SURVIVAL = _r_has_package("survival")
HAS_R_MASS = _r_has_package("MASS")


def _run_r_json(
    tmp_path: Path,
    r_body: str,
    datasets: dict[str, pd.DataFrame],
    *,
    timeout: int = 30,
) -> dict[str, Any]:
    """Execute an R oracle script reading data from temp CSVs and returning JSON on stdout."""
    for name, df in datasets.items():
        df.to_csv(tmp_path / f"{name}.csv", index=False)

    script_path = tmp_path / "oracle.R"
    wrapper = f"""
args <- commandArgs(trailingOnly = TRUE)
data_dir <- args[1]
options(digits = 17, scipen = 999)

fmt_num <- function(x) {{
  if (is.na(x) || is.nan(x)) return("null")
  if (is.infinite(x)) return(if (x > 0) '"Inf"' else '"-Inf"')
  sprintf("%.17g", as.numeric(x))
}}
to_json_vec <- function(v) {{
  paste0("[", paste(vapply(as.numeric(v), fmt_num, character(1)), collapse = ","), "]")
}}
to_json_mat <- function(m) {{
  m <- as.matrix(m)
  rows <- vapply(seq_len(nrow(m)), function(i) to_json_vec(m[i, ]), character(1))
  paste0("[", paste(rows, collapse = ","), "]")
}}

{r_body}
"""
    script_path.write_text(wrapper, encoding="utf-8")
    proc = subprocess.run(
        ["Rscript", "--vanilla", str(script_path), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return json.loads(proc.stdout)


def _assert_close(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    label: str = "",
) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=label)


# =============================================================================
# A. Survival Analysis (`so.survival` vs `lifelines` & live R `survival`)
# =============================================================================


def test_survival_kaplan_meier_and_nelson_aalen_vs_lifelines_and_r(tmp_path: Path) -> None:
    rng = np.random.default_rng(202601)
    n = 140
    raw_t = rng.exponential(scale=2.2, size=n)
    time = np.round(raw_t * 10.0) / 10.0 + 0.1
    event = (rng.uniform(size=n) < 0.72).astype(float)
    tau = 2.0

    # Kaplan-Meier vs lifelines
    km_so = so.survival.kaplan_meier(time, event, ci_method="loglog", rmst_tau=tau)
    kmf = KaplanMeierFitter().fit(time, event_observed=event)

    ll_surv = kmf.survival_function_.reindex(km_so["timeline"]).to_numpy().ravel()
    _assert_close(km_so["survival"], ll_surv, rtol=1e-12, atol=1e-12, label="KM survival vs ll")
    _assert_close(
        km_so["median"], kmf.median_survival_time_, rtol=1e-12, atol=1e-12, label="KM med"
    )
    _assert_close(
        km_so["rmst"]["rmst"],
        float(ll_rmst(kmf, t=tau)),
        rtol=1e-12,
        atol=1e-12,
        label="KM RMST vs lifelines",
    )

    # Nelson-Aalen vs lifelines (unsmoothed) & exact cumulative variance
    na_so = so.survival.nelson_aalen(time, event)
    naf = NelsonAalenFitter(nelson_aalen_smoothing=False).fit(time, event_observed=event)
    ll_na = naf.cumulative_hazard_.reindex(na_so["timeline"]).to_numpy().ravel()
    _assert_close(na_so["cum_hazard"], ll_na, rtol=1e-12, atol=1e-12, label="NA cum_hazard vs ll")
    expected_na_var = np.cumsum(na_so["n_events"] / (na_so["n_at_risk"] ** 2))
    _assert_close(na_so["variance"], expected_na_var, rtol=1e-12, atol=1e-12, label="NA variance")

    # Live R survival::survfit (survival, Greenwood SE, log-log CI, median)
    if HAS_R_SURVIVAL:
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
d <- read.csv(file.path(data_dir, "km.csv"))
sf <- survfit(Surv(time, event) ~ 1, data = d, conf.type = "log-log")
med <- summary(sf)$table["median"]
cat(sprintf(
  '{"time":%s,"surv":%s,"se_log":%s,"lower":%s,"upper":%s,"median":%s}\n',
  to_json_vec(sf$time),
  to_json_vec(sf$surv),
  to_json_vec(sf$std.err),
  to_json_vec(sf$lower),
  to_json_vec(sf$upper),
  fmt_num(med)
))
""",
            {"km": pd.DataFrame({"time": time, "event": event})},
        )
        r_time = np.asarray(r_res["time"], dtype=float)
        r_surv = np.asarray(r_res["surv"], dtype=float)
        # R's sf$std.err is SE of log(S(t)); Greenwood SE on survival scale is S(t) * se(log S(t))
        r_greenwood_se = r_surv * np.asarray(r_res["se_log"], dtype=float)
        r_lo = np.asarray([np.nan if v is None else v for v in r_res["lower"]], dtype=float)
        r_hi = np.asarray([np.nan if v is None else v for v in r_res["upper"]], dtype=float)

        # Match on KM event timeline; where S(t) == 0, R's se(log S) is Inf so S*se is NaN
        idx = np.searchsorted(r_time, km_so["timeline"])
        _assert_close(km_so["timeline"], r_time[idx], rtol=1e-12, atol=1e-12, label="KM times vs R")
        _assert_close(km_so["survival"], r_surv[idx], rtol=1e-12, atol=1e-12, label="KM surv vs R")
        pos_surv = r_surv[idx] > 0.0
        _assert_close(
            km_so["std_err"][pos_surv],
            r_greenwood_se[idx][pos_surv],
            rtol=1e-12,
            atol=1e-12,
            label="KM Greenwood SE vs R",
        )
        if np.any(~pos_surv):
            _assert_close(km_so["std_err"][~pos_surv], 0.0, rtol=0.0, atol=1e-15)
        valid_ci = np.isfinite(r_lo[idx]) & np.isfinite(r_hi[idx])
        _assert_close(
            km_so["ci_lower"][valid_ci],
            r_lo[idx][valid_ci],
            rtol=1e-11,
            atol=1e-11,
            label="KM log-log CI lower vs R",
        )
        _assert_close(
            km_so["ci_upper"][valid_ci],
            r_hi[idx][valid_ci],
            rtol=1e-11,
            atol=1e-11,
            label="KM log-log CI upper vs R",
        )
        _assert_close(km_so["median"], r_res["median"], rtol=1e-12, atol=1e-12, label="KM med vs R")


def test_survival_weighted_and_stratified_logrank_vs_lifelines_and_r(tmp_path: Path) -> None:
    rng = np.random.default_rng(202602)
    n = 150
    groups3 = (np.arange(n) % 3).astype(int)
    groups2 = (groups3 > 0).astype(int)
    strata = (np.arange(n) % 2).astype(int)
    rate = np.exp(0.35 * groups2 - 0.25 * strata)
    time = np.round(rng.exponential(scale=1.0 / rate, size=n) * 10.0) / 10.0 + 0.1
    event = (rng.uniform(size=n) < 0.75).astype(float)

    m0 = groups2 == 0
    m1 = groups2 == 1
    weight_specs: list[tuple[str, str | None, dict[str, float], dict[str, Any]]] = [
        ("logrank", None, {}, {}),
        ("wilcoxon", "wilcoxon", {}, {"weightings": "wilcoxon"}),
        ("tarone_ware", "tarone-ware", {}, {"weightings": "tarone-ware"}),
        ("peto_peto", "peto", {}, {"weightings": "peto"}),
        (
            "fleming_harrington",
            "fleming-harrington",
            {"rho": 1.0, "gamma": 0.5},
            {"weightings": "fleming-harrington", "p": 1.0, "q": 0.5},
        ),
    ]
    for w_so, _w_label, so_kw, ll_kw in weight_specs:
        r_so = so.survival.logrank_test(time, event, groups2, weight=w_so, **so_kw)
        r_ll = ll_logrank_test(time[m0], time[m1], event[m0], event[m1], **ll_kw)
        _assert_close(
            r_so["statistic"],
            r_ll.test_statistic,
            rtol=1e-11,
            atol=1e-11,
            label=f"logrank({w_so}) stat vs lifelines",
        )
        _assert_close(
            r_so["p_value"],
            r_ll.p_value,
            rtol=1e-11,
            atol=1e-11,
            label=f"logrank({w_so}) p-value vs lifelines",
        )

    # K-sample (3 groups)
    r_so3 = so.survival.logrank_test(time, event, groups3, weight="logrank")
    r_ll3 = ll_multivariate_logrank_test(time, groups3, event)
    _assert_close(r_so3["statistic"], r_ll3.test_statistic, rtol=1e-11, atol=1e-11, label="3g stat")
    _assert_close(r_so3["p_value"], r_ll3.p_value, rtol=1e-11, atol=1e-11, label="3g p")

    # Stratified & Peto-Peto vs live R survival::survdiff
    if HAS_R_SURVIVAL:
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
d <- read.csv(file.path(data_dir, "lr.csv"))
s_lr <- survdiff(Surv(time, event) ~ g3, data = d, rho = 0)
s_pp <- survdiff(Surv(time, event) ~ g2, data = d, rho = 1)
s_st <- survdiff(Surv(time, event) ~ g3 + strata(strata), data = d, rho = 0)
cat(sprintf(
  '{"lr3":%s,"pp2":%s,"strat3":%s}\n',
  fmt_num(s_lr$chisq),
  fmt_num(s_pp$chisq),
  fmt_num(s_st$chisq)
))
""",
            {
                "lr": pd.DataFrame(
                    {"time": time, "event": event, "g2": groups2, "g3": groups3, "strata": strata}
                )
            },
        )
        _assert_close(r_so3["statistic"], r_res["lr3"], rtol=1e-11, atol=1e-11, label="LR3 vs R")
        # R survival::survdiff(rho = 1) weights by left-continuous S(t^-) == Fleming-Harrington(1, 0)
        r_so_fh1 = so.survival.logrank_test(
            time, event, groups2, weight="fleming_harrington", rho=1.0, gamma=0.0
        )
        _assert_close(r_so_fh1["statistic"], r_res["pp2"], rtol=1e-11, atol=1e-11, label="FH1 vs R")
        r_so_st = so.survival.logrank_test(time, event, groups3, weight="logrank", strata=strata)
        _assert_close(
            r_so_st["statistic"], r_res["strat3"], rtol=1e-11, atol=1e-11, label="Strat LR vs R"
        )


def test_survival_cox_ph_efron_breslow_strata_robust_formula_zph(tmp_path: Path) -> None:
    rng = np.random.default_rng(202603)
    n = 160
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    linpred = 0.65 * x1 - 0.50 * x2
    time = np.round(rng.exponential(scale=np.exp(-linpred), size=n) * 10.0) / 10.0 + 0.1
    event = (rng.uniform(size=n) < 0.74).astype(float)
    strata = (np.arange(n) % 2).astype(int)
    X = np.column_stack([x1, x2])

    cox_ef = so.survival.fit_cox_ph(time, event, X, ties="efron", robust=True, tol=1e-12)
    cox_br = so.survival.fit_cox_ph(time, event, X, ties="breslow", robust=True, tol=1e-12)
    cox_st = so.survival.fit_cox_ph(time, event, X, ties="efron", strata=strata, tol=1e-12)
    assert cox_ef.converged and cox_br.converged and cox_st.converged

    # Zero-copy Polars DataFrame & PyArrow Table formula ingestion -> exact 0.0 match
    df_pl = pl.DataFrame({"T": time, "E": event, "x1": x1, "x2": x2})
    cox_pl = so.survival.fit_cox_ph_formula(
        "~ x1 + x2", df_pl, time_col="T", event_col="E", ties="efron", robust=True, tol=1e-12
    )
    tbl_pa = pa.table({"T": time, "E": event, "x1": x1, "x2": x2})
    cox_pa = so.survival.fit_cox_ph_formula(
        "~ x1 + x2", tbl_pa, time_col="T", event_col="E", ties="efron", robust=True, tol=1e-12
    )
    _assert_close(cox_pl.coef, cox_ef.coef, rtol=1e-14, atol=1e-14, label="Cox Polars")
    _assert_close(cox_pa.coef, cox_ef.coef, rtol=1e-14, atol=1e-14, label="Cox PyArrow")
    _assert_close(cox_pl.robust_se, cox_ef.robust_se, rtol=1e-14, atol=1e-14)

    # lifelines CoxPHFitter parity (Efron + strata + proportional_hazard_test)
    df_pd = pd.DataFrame({"T": time, "E": event, "x1": x1, "x2": x2, "strata": strata})
    cph = CoxPHFitter().fit(
        df_pd[["T", "E", "x1", "x2"]],
        duration_col="T",
        event_col="E",
        fit_options={"precision": 1e-13},
    )
    _assert_close(cox_ef.coef, cph.params_.to_numpy(), rtol=1e-9, atol=1e-9, label="Cox vs ll")
    _assert_close(cox_ef.naive_se, cph.standard_errors_.to_numpy(), rtol=1e-9, atol=1e-9)
    _assert_close(cox_ef.log_likelihood, cph.log_likelihood_, rtol=1e-10, atol=1e-10)
    _assert_close(cox_ef.concordance, cph.concordance_index_, rtol=1e-12, atol=1e-12)

    cph_st = CoxPHFitter().fit(
        df_pd,
        duration_col="T",
        event_col="E",
        strata=["strata"],
        fit_options={"precision": 1e-13},
    )
    _assert_close(
        cox_st.coef, cph_st.params_.to_numpy(), rtol=1e-9, atol=1e-9, label="Strata ll"
    )

    # Grambsch-Therneau cox_zph_test exact parity vs lifelines proportional_hazard_test
    for tfm in ("km", "identity"):
        zph_so = so.survival.cox_zph_test(time, event, X, ties="efron", transform=tfm)
        zph_ll = ll_proportional_hazard_test(cph, df_pd[["T", "E", "x1", "x2"]], time_transform=tfm)
        so_chi2 = np.array([c["chisq"] for c in zph_so["covariates"]])
        so_p = np.array([c["p_value"] for c in zph_so["covariates"]])
        _assert_close(so_chi2, np.asarray(zph_ll.test_statistic), rtol=1e-8, atol=1e-8, label=tfm)
        _assert_close(so_p, np.asarray(zph_ll.p_value), rtol=1e-8, atol=1e-8, label=f"zph p {tfm}")

    # Live R survival::coxph (Efron, Breslow, Strata, Lin-Wei robust SE, basehaz, Schoenfeld, cox.zph)
    if HAS_R_SURVIVAL:
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
d <- read.csv(file.path(data_dir, "cox.csv"))
ctrl <- coxph.control(eps = 1e-12, toler.chol = 1e-14)
f_ef <- coxph(Surv(T, E) ~ x1 + x2, data = d, ties = "efron", robust = TRUE, control = ctrl)
f_br <- coxph(Surv(T, E) ~ x1 + x2, data = d, ties = "breslow", robust = TRUE, control = ctrl)
f_st <- coxph(Surv(T, E) ~ x1 + x2 + strata(strata), data = d, ties = "efron", control = ctrl)
bh_ef <- basehaz(f_ef, centered = FALSE)
bh_ef_c <- basehaz(f_ef, centered = TRUE)
bh_br <- basehaz(f_br, centered = FALSE)
sch <- residuals(f_ef, type = "schoenfeld")
zph <- cox.zph(f_ef, transform = "km")
cat(sprintf(
  '{"ef_coef":%s,"ef_naive_se":%s,"ef_robust_se":%s,"ef_ll":%s,"ef_conc":%s,"br_coef":%s,"br_naive_se":%s,"br_robust_se":%s,"st_coef":%s,"st_se":%s,"bh_ef":%s,"bh_ef_c":%s,"bh_br":%s,"bh_times":%s,"sch":%s,"zph_global_p":%s}\n',
  to_json_vec(coef(f_ef)),
  to_json_vec(sqrt(diag(f_ef$naive.var))),
  to_json_vec(sqrt(diag(f_ef$var))),
  to_json_vec(f_ef$loglik),
  fmt_num(f_ef$concordance["concordance"]),
  to_json_vec(coef(f_br)),
  to_json_vec(sqrt(diag(f_br$naive.var))),
  to_json_vec(sqrt(diag(f_br$var))),
  to_json_vec(coef(f_st)),
  to_json_vec(sqrt(diag(f_st$var))),
  to_json_vec(bh_ef$hazard),
  to_json_vec(bh_ef_c$hazard),
  to_json_vec(bh_br$hazard),
  to_json_vec(bh_ef$time),
  to_json_mat(sch),
  fmt_num(zph$table["GLOBAL", "p"])
))
""",
            {"cox": df_pd},
        )
        _assert_close(cox_ef.coef, r_res["ef_coef"], rtol=1e-11, atol=1e-11, label="EF coef R")
        _assert_close(cox_ef.naive_se, r_res["ef_naive_se"], rtol=1e-11, atol=1e-11)
        _assert_close(
            cox_ef.robust_se, r_res["ef_robust_se"], rtol=1e-11, atol=1e-11, label="Lin-Wei R"
        )
        _assert_close(cox_ef.null_log_likelihood, r_res["ef_ll"][0], rtol=1e-11, atol=1e-11)
        _assert_close(cox_ef.log_likelihood, r_res["ef_ll"][1], rtol=1e-11, atol=1e-11)
        _assert_close(cox_ef.concordance, r_res["ef_conc"], rtol=1e-12, atol=1e-12)

        _assert_close(cox_br.coef, r_res["br_coef"], rtol=1e-11, atol=1e-11, label="BR coef R")
        _assert_close(cox_br.naive_se, r_res["br_naive_se"], rtol=1e-11, atol=1e-11)
        _assert_close(cox_br.robust_se, r_res["br_robust_se"], rtol=1e-11, atol=1e-11)

        _assert_close(cox_st.coef, r_res["st_coef"], rtol=1e-11, atol=1e-11, label="St coef R")
        _assert_close(cox_st.naive_se, r_res["st_se"], rtol=1e-11, atol=1e-11)

        # Baseline cumulative hazards (event times align to basehaz$time)
        r_bh_times = np.asarray(r_res["bh_times"], dtype=float)
        ev_idx = np.searchsorted(r_bh_times, cox_ef.baseline_times)
        _assert_close(
            cox_ef.baseline_cum_hazard,
            np.asarray(r_res["bh_ef"])[ev_idx],
            rtol=1e-11,
            atol=1e-11,
            label="EF basehaz R",
        )
        _assert_close(
            cox_ef.baseline_centered_cum_hazard,
            np.asarray(r_res["bh_ef_c"])[ev_idx],
            rtol=1e-11,
            atol=1e-11,
            label="EF centered basehaz R",
        )
        _assert_close(
            cox_br.baseline_cum_hazard,
            np.asarray(r_res["bh_br"])[ev_idx],
            rtol=1e-11,
            atol=1e-11,
            label="BR basehaz R",
        )

        # Schoenfeld residuals (exact match on untied / sum-by-event-time match on tied events)
        r_sch = np.asarray(r_res["sch"], dtype=float)
        _assert_close(
            np.sum(cox_ef.schoenfeld_residuals, axis=0),
            np.sum(r_sch, axis=0),
            rtol=1e-10,
            atol=1e-10,
            label="Schoenfeld sum",
        )
        # Under PH-satisfying DGP, neither StatOxide Grambsch-Therneau nor R survival 3.x rejects PH
        zph_km = so.survival.cox_zph_test(time, event, X, ties="efron", transform="km")
        assert zph_km["global_p_value"] > 0.05 and r_res["zph_global_p"] > 0.05

    # Strong non-PH violation check: both StatOxide cox_zph_test & R cox.zph strongly reject PH
    n_np = 300
    x_np = rng.normal(size=n_np)
    # Time-varying effect: strong early hazard reversal
    u_np = rng.uniform(size=n_np)
    t_np = (
        np.where(
            x_np > 0,
            rng.weibull(0.6, size=n_np) * 1.5,
            rng.weibull(2.2, size=n_np) * 1.5,
        )
        + 0.05
    )
    e_np = (u_np < 0.85).astype(float)
    zph_viol = so.survival.cox_zph_test(t_np, e_np, x_np[:, None], ties="efron", transform="km")
    assert zph_viol["global_p_value"] < 1e-4
    if HAS_R_SURVIVAL:
        r_viol = _run_r_json(
            tmp_path,
            """
library(survival)
d <- read.csv(file.path(data_dir, "nph.csv"))
f <- coxph(Surv(T, E) ~ x, data = d, ties = "efron")
z <- cox.zph(f, transform = "km")
cat(sprintf('{"chi2":%s,"p":%s}\n', fmt_num(z$table["GLOBAL", "chisq"]), fmt_num(z$table["GLOBAL", "p"])))
""",
            {"nph": pd.DataFrame({"T": t_np, "E": e_np, "x": x_np})},
        )
        assert r_viol["p"] < 1e-4


def test_survival_andersen_gill_time_varying_cox_vs_lifelines_and_r(tmp_path: Path) -> None:
    rng = np.random.default_rng(202604)
    rows = []
    for subj in range(70):
        n_int = int(rng.integers(2, 5))
        t_cur = 0.0
        for k in range(n_int):
            dt = float(rng.exponential(0.75)) + 0.1
            t_next = round(t_cur + dt, 3)
            ev = 1.0 if (k == n_int - 1 and rng.uniform() < 0.72) else 0.0
            rows.append((subj, t_cur, t_next, ev, float(rng.normal()), float(rng.normal())))
            t_cur = t_next
    df_tv = pd.DataFrame(rows, columns=["id", "start", "stop", "event", "x1", "x2"])

    tv_so = so.survival.fit_cox_time_varying(
        df_tv["start"].to_numpy(),
        df_tv["stop"].to_numpy(),
        df_tv["event"].to_numpy(),
        df_tv[["x1", "x2"]].to_numpy(),
        ties="efron",
        clusters=df_tv["id"].to_numpy(),
        robust=True,
        tol=1e-12,
    )
    assert tv_so["converged"]

    ctv = CoxTimeVaryingFitter().fit(
        df_tv, id_col="id", start_col="start", stop_col="stop", event_col="event"
    )
    _assert_close(tv_so["coef"], ctv.params_.to_numpy(), rtol=1e-8, atol=1e-8, label="TV vs ll")
    _assert_close(tv_so["naive_se"], ctv.standard_errors_.to_numpy(), rtol=1e-5, atol=1e-5)

    if HAS_R_SURVIVAL:
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
d <- read.csv(file.path(data_dir, "tv.csv"))
f <- coxph(Surv(start, stop, event) ~ x1 + x2, data = d, cluster = id, ties = "efron",
           control = coxph.control(eps = 1e-12, toler.chol = 1e-14))
cat(sprintf(
  '{"coef":%s,"naive_se":%s,"robust_se":%s,"ll":%s}\n',
  to_json_vec(coef(f)),
  to_json_vec(sqrt(diag(f$naive.var))),
  to_json_vec(sqrt(diag(f$var))),
  to_json_vec(f$loglik)
))
""",
            {"tv": df_tv},
        )
        _assert_close(tv_so["coef"], r_res["coef"], rtol=1e-11, atol=1e-11, label="TV coef R")
        _assert_close(tv_so["naive_se"], r_res["naive_se"], rtol=1e-11, atol=1e-11)
        _assert_close(tv_so["robust_se"], r_res["robust_se"], rtol=1e-11, atol=1e-11)
        _assert_close(tv_so["log_likelihood"], r_res["ll"][1], rtol=1e-11, atol=1e-11)


def test_survival_parametric_aft_and_concordance_index_vs_lifelines_and_r(tmp_path: Path) -> None:
    rng = np.random.default_rng(202605)
    n = 160
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([x1, x2])
    time = np.exp(0.5 - 0.55 * x1 + 0.40 * x2 + 0.7 * rng.normal(size=n))
    event = (rng.uniform(size=n) < 0.78).astype(float)
    df = pd.DataFrame({"T": time, "E": event, "x1": x1, "x2": x2})

    # Harrell's C-index (with ties in both time and predicted scores) exact match vs lifelines.
    t_tied = np.round(time * 5.0) / 5.0
    scores_tied = np.round((-0.55 * x1 + 0.40 * x2) * 4.0) / 4.0
    c_so = so.survival.concordance_index(t_tied, event, scores_tied)
    c_ll = float(ll_concordance_index(t_tied, scores_tied, event))
    _assert_close(c_so, c_ll, rtol=1e-12, atol=1e-12, label="Harrell C-index vs lifelines")
    cdet = so.survival.concordance_index_details(t_tied, event, scores_tied)
    assert cdet["concordant"] + cdet["discordant"] + cdet["tied_risk"] == cdet["comparable"]
    _assert_close(
        cdet["c_index"],
        (cdet["concordant"] + 0.5 * cdet["tied_risk"]) / cdet["comparable"],
        rtol=1e-14,
        atol=1e-14,
    )

    # Signed zeros (-0.0 vs +0.0) must canonicalize identically in Harrell and Uno C-index.
    t_sz = np.array([1.0, 2.0, 3.0])
    e_sz = np.array([1.0, 1.0, 1.0])
    s_signed = np.array([-0.0, 0.0, -1.0])
    s_pos = np.array([0.0, 0.0, -1.0])
    _assert_close(
        so.survival.concordance_index(t_sz, e_sz, s_signed),
        so.survival.concordance_index(t_sz, e_sz, s_pos),
        rtol=0.0,
        atol=0.0,
        label="Harrell C-index signed zero",
    )
    _assert_close(
        so.survival.concordance_index(t_sz, e_sz, s_signed),
        float(ll_concordance_index(t_sz, s_signed, e_sz)),
        rtol=1e-14,
        atol=1e-14,
        label="Harrell C-index signed zero vs lifelines",
    )
    _assert_close(
        so.survival.uno_c_index(t_sz, e_sz, t_sz, e_sz, s_signed),
        so.survival.uno_c_index(t_sz, e_sz, t_sz, e_sz, s_pos),
        rtol=0.0,
        atol=0.0,
        label="Uno C-index signed zero",
    )

    # Parametric AFT vs R survival::survreg (machine-tight) & lifelines
    r_aft: dict[str, Any] = {}
    if HAS_R_SURVIVAL:
        r_aft = _run_r_json(
            tmp_path,
            """
library(survival)
d <- read.csv(file.path(data_dir, "aft.csv"))
out <- list()
parts <- character()
for (fam in c("weibull", "lognormal", "loglogistic")) {
  sr <- survreg(Surv(T, E) ~ x1 + x2, data = d, dist = fam)
  parts <- c(parts, sprintf(
    '"%s":{"intercept":%s,"coef":%s,"scale":%s,"ll":%s}',
    fam,
    fmt_num(coef(sr)[1]),
    to_json_vec(coef(sr)[2:3]),
    fmt_num(sr$scale),
    fmt_num(sr$loglik[2])
  ))
}
cat(paste0("{", paste(parts, collapse = ","), "}\n"))
""",
            {"aft": df},
        )

    ll_specs = [
        ("weibull", WeibullAFTFitter, "lambda_", "rho_", True),
        ("lognormal", LogNormalAFTFitter, "mu_", "sigma_", False),
        ("loglogistic", LogLogisticAFTFitter, "alpha_", "beta_", True),
    ]
    for fam, ll_cls, loc_key, scale_key, is_inv_scale in ll_specs:
        a_so = so.survival.fit_aft(time, event, X, family=fam)
        assert a_so.converged
        if r_aft:
            ref = r_aft[fam]
            _assert_close(a_so.intercept, ref["intercept"], rtol=1e-8, atol=1e-8, label=fam)
            _assert_close(a_so.coef, ref["coef"], rtol=1e-8, atol=1e-8, label=f"{fam} coef R")
            _assert_close(a_so.scale, ref["scale"], rtol=1e-8, atol=1e-8, label=f"{fam} sc R")
            _assert_close(a_so.log_likelihood, ref["ll"], rtol=1e-10, atol=1e-10)

        a_ll = ll_cls().fit(df, duration_col="T", event_col="E")
        ll_intercept = float(a_ll.params_.loc[(loc_key, "Intercept")])
        ll_coef = np.array(
            [float(a_ll.params_.loc[(loc_key, "x1")]), float(a_ll.params_.loc[(loc_key, "x2")])]
        )
        ll_log_s = float(a_ll.params_.loc[(scale_key, "Intercept")])
        ll_scale = float(np.exp(-ll_log_s) if is_inv_scale else np.exp(ll_log_s))
        # lifelines BFGS stops slightly looser (~1e-4) on LogLogistic; verify log-lik & params
        _assert_close(a_so.intercept, ll_intercept, rtol=2e-3, atol=2e-3, label=f"{fam} ll int")
        _assert_close(a_so.coef, ll_coef, rtol=2e-3, atol=2e-3, label=f"{fam} ll coef")
        _assert_close(a_so.scale, ll_scale, rtol=2e-3, atol=2e-3, label=f"{fam} ll scale")
        assert a_so.log_likelihood >= a_ll.log_likelihood_ - 1e-6


def test_survival_competing_risks_and_ipcw_metrics(tmp_path: Path) -> None:
    rng = np.random.default_rng(202606)
    n = 160
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = np.column_stack([x1, x2])
    # Strictly untied event times for exact Fine-Gray partial-likelihood identity vs R finegray
    t_cr = rng.exponential(scale=2.0, size=n) + 0.05
    e_cr = rng.choice([0, 1, 2], size=n, p=[0.28, 0.42, 0.30])

    # 1. Aalen-Johansen sum invariant: CIF_1(t) + CIF_2(t) = 1 - S_KM(t) to 1e-12!
    aj1 = so.survival.aalen_johansen(t_cr, e_cr, event_of_interest=1)
    aj2 = so.survival.aalen_johansen(t_cr, e_cr, event_of_interest=2)
    km_any = so.survival.kaplan_meier(t_cr, (e_cr > 0).astype(float))
    _assert_close(
        aj1["cif"] + aj2["cif"],
        1.0 - aj1["overall_survival"],
        rtol=1e-12,
        atol=1e-12,
        label="CIF1 + CIF2 == 1 - S_KM",
    )
    km_idx = np.searchsorted(aj1["timeline"], km_any["timeline"])
    _assert_close(
        aj1["overall_survival"][km_idx],
        km_any["survival"],
        rtol=1e-12,
        atol=1e-12,
        label="AJ overall survival vs KM",
    )

    # 2. Fine-Gray subdistribution hazard vs live R survival::finegray + coxph
    fg_so = so.survival.fit_fine_gray(t_cr, e_cr, X, event_of_interest=1, tol=1e-12)
    assert fg_so["converged"]
    if HAS_R_SURVIVAL:
        r_res = _run_r_json(
            tmp_path,
            """
library(survival)
d <- read.csv(file.path(data_dir, "cr.csv"))
d$id <- seq_len(nrow(d))
d$status <- factor(d$event, levels = c(0, 1, 2), labels = c("censor", "c1", "c2"))
sf <- survfit(Surv(time, status) ~ 1, data = d)
fgd <- finegray(Surv(time, status) ~ x1 + x2 + id, data = d, etype = "c1")
fit <- coxph(Surv(fgstart, fgstop, fgstatus) ~ x1 + x2, data = fgd, weights = fgwt,
             ties = "breslow", cluster = id,
             control = coxph.control(eps = 1e-12, toler.chol = 1e-14))
cat(sprintf(
  '{"aj_time":%s,"aj_c1":%s,"aj_c2":%s,"fg_coef":%s,"fg_naive_se":%s,"fg_cl_se":%s,"fg_ll":%s}\n',
  to_json_vec(sf$time),
  to_json_vec(sf$pstate[, 2]),
  to_json_vec(sf$pstate[, 3]),
  to_json_vec(coef(fit)),
  to_json_vec(sqrt(diag(fit$naive.var))),
  to_json_vec(sqrt(diag(fit$var))),
  to_json_vec(fit$loglik)
))
""",
            {"cr": pd.DataFrame({"time": t_cr, "event": e_cr, "x1": x1, "x2": x2})},
        )
        r_aj_t = np.asarray(r_res["aj_time"], dtype=float)
        idx = np.searchsorted(r_aj_t, aj1["timeline"])
        _assert_close(aj1["cif"], np.asarray(r_res["aj_c1"])[idx], rtol=1e-12, atol=1e-12)
        _assert_close(aj2["cif"], np.asarray(r_res["aj_c2"])[idx], rtol=1e-12, atol=1e-12)

        _assert_close(fg_so["coef"], r_res["fg_coef"], rtol=1e-10, atol=1e-10, label="FG coef R")
        fg_naive_se = np.sqrt(np.diag(fg_so["naive_vcov"]))
        _assert_close(
            fg_naive_se, r_res["fg_naive_se"], rtol=1e-10, atol=1e-10, label="FG naive SE"
        )
        _assert_close(fg_so["log_likelihood"], r_res["fg_ll"][1], rtol=1e-10, atol=1e-10)
        # Fine-Gray (1999) IPCW martingale sandwich closely tracks R cluster SE (~1e-2)
        _assert_close(fg_so["se"], r_res["fg_cl_se"], rtol=5e-2, atol=5e-3, label="FG robust SE")

    # 3. IPCW Survival Metrics: uno_c_index, ipcw_brier_score, integrated_brier_score, time_dependent_auc
    # Exact uncensored identities: Uno C-index == Harrell C-index, IPCW Brier == MSE, IBS == trapezoid
    n_u = 90
    x_u = rng.normal(size=n_u)
    t_u = rng.exponential(scale=np.exp(-0.9 * x_u), size=n_u) + 0.05
    e_u = np.ones(n_u)
    uno_unc = so.survival.uno_c_index(t_u, e_u, t_u, e_u, x_u)
    harrell_unc = so.survival.concordance_index(t_u, e_u, -x_u)
    _assert_close(uno_unc, harrell_unc, rtol=1e-12, atol=1e-12, label="Uno == Harrell uncensored")

    eval_grid = np.array([0.5, 1.0, 1.5, 2.0])
    # Predicted survival probabilities from exponential hazard
    surv_mat = np.exp(-np.outer(np.exp(0.9 * x_u), eval_grid))
    brier_vals = [
        so.survival.ipcw_brier_score(t_u, e_u, t_u, e_u, surv_mat[:, j], float(tau_j))
        for j, tau_j in enumerate(eval_grid)
    ]
    exact_briers = [
        float(np.mean(((t_u > tau_j).astype(float) - surv_mat[:, j]) ** 2))
        for j, tau_j in enumerate(eval_grid)
    ]
    _assert_close(brier_vals, exact_briers, rtol=1e-12, atol=1e-12, label="Uncensored Brier exact")
    ibs_so = so.survival.integrated_brier_score(t_u, e_u, t_u, e_u, surv_mat, eval_grid)
    ibs_exact = float(np.trapezoid(exact_briers, eval_grid) / (eval_grid[-1] - eval_grid[0]))
    _assert_close(ibs_so, ibs_exact, rtol=1e-12, atol=1e-12, label="IBS trapezoid exact")

    # Censored discrimination check: Uno C-index & time-dependent AUC strongly > 0.70 on true risk
    e_c = (rng.uniform(size=n_u) < 0.75).astype(float)
    uno_c = so.survival.uno_c_index(t_u, e_c, t_u, e_c, x_u)
    auc_c = so.survival.time_dependent_auc(t_u, e_c, t_u, e_c, x_u, eval_time=1.0)
    assert 0.65 < uno_c < 1.0
    assert 0.65 < auc_c < 1.0


# =============================================================================
# B. Multivariate, SEM, Copulas & EVT (`so.multivar` vs `sklearn`, `scipy`, R `MASS`)
# =============================================================================


def test_multivar_pca_rpca_factor_analysis_cca_vs_sklearn() -> None:
    rng = np.random.default_rng(202607)
    n, p = 240, 6
    X = rng.normal(size=(n, p)) @ np.diag([4.0, 2.6, 1.5, 0.9, 0.45, 0.2]) + rng.normal(
        0.0, 0.05, size=(n, p)
    )

    # 1. Exact PCA vs sklearn
    pca_so = so.multivar.fit_pca(X, n_components=4)
    pca_sk = PCA(n_components=4, svd_solver="full").fit(X)
    _assert_close(pca_so.singular_values, pca_sk.singular_values_, rtol=1e-11, atol=1e-11)
    _assert_close(pca_so.explained_variance, pca_sk.explained_variance_, rtol=1e-11, atol=1e-11)
    _assert_close(
        pca_so.explained_variance_ratio,
        pca_sk.explained_variance_ratio_,
        rtol=1e-12,
        atol=1e-12,
    )
    rec_so = pca_so.scores @ pca_so.components.T
    rec_sk = pca_sk.transform(X) @ pca_sk.components_
    _assert_close(rec_so, rec_sk, rtol=1e-11, atol=1e-11, label="PCA reconstruction")

    # 2. Randomized PCA vs exact PCA
    rpca_so = so.multivar.fit_randomized_pca(X, n_components=4, n_oversamples=10, n_iter=6, seed=42)
    _assert_close(rpca_so["singular_values"], pca_sk.singular_values_, rtol=1e-10, atol=1e-10)
    _assert_close(
        rpca_so["explained_variance_ratio"],
        pca_sk.explained_variance_ratio_,
        rtol=1e-10,
        atol=1e-10,
    )

    # 3. ML Factor Analysis vs sklearn FactorAnalysis (on correlation-standardized scale)
    n_fa = 600
    F = rng.normal(size=(n_fa, 2))
    L_true = np.array([[0.8, 0.0], [0.75, 0.0], [0.7, 0.0], [0.0, 0.85], [0.0, 0.75], [0.0, 0.65]])
    X_fa = F @ L_true.T + rng.normal(0.0, 0.5, size=(n_fa, 6))
    X_fa_std0 = (X_fa - X_fa.mean(axis=0)) / X_fa.std(axis=0, ddof=0)
    fa_so = so.multivar.fit_factor_analysis(
        X_fa, n_factors=2, method="ml", rotation="none", max_iter=500, tol=1e-10
    )
    fa_sk = FactorAnalysis(n_components=2, tol=1e-10, max_iter=5000).fit(X_fa_std0)
    assert fa_so["converged"]
    imp_so = fa_so["loadings"] @ fa_so["loadings"].T + np.diag(fa_so["uniquenesses"])
    imp_sk = fa_sk.components_.T @ fa_sk.components_ + np.diag(fa_sk.noise_variance_)
    _assert_close(imp_so, imp_sk, rtol=1e-5, atol=1e-5, label="FA implied correlation")
    _assert_close(fa_so["uniquenesses"], fa_sk.noise_variance_, rtol=1e-5, atol=1e-5)

    # 4. CCA vs exact QR-SVD & sklearn CCA
    Y = X[:, :3] @ np.array([[0.8, -0.3, 0.1], [0.2, 0.7, -0.2], [-0.1, 0.2, 0.6]]) + rng.normal(
        0.0, 0.4, size=(n, 3)
    )
    cca_so = so.multivar.fit_cca(X, Y, n_components=3)
    Qx, _ = np.linalg.qr(X - X.mean(axis=0))
    Qy, _ = np.linalg.qr(Y - Y.mean(axis=0))
    exact_cc = np.linalg.svd(Qx.T @ Qy, compute_uv=False)[:3]
    _assert_close(
        cca_so["canonical_correlations"], exact_cc, rtol=1e-12, atol=1e-12, label="CCA vs QR-SVD"
    )
    cca_sk = CCA(n_components=3, max_iter=5000, tol=1e-12).fit(X, Y)
    U_sk, V_sk = cca_sk.transform(X, Y)
    sk_cc = np.array([abs(np.corrcoef(U_sk[:, i], V_sk[:, i])[0, 1]) for i in range(3)])
    _assert_close(
        cca_so["canonical_correlations"], sk_cc, rtol=1e-8, atol=1e-8, label="CCA vs sklearn"
    )


def test_multivar_lda_qda_gmm_shrinkage_glasso_vs_sklearn_and_r(tmp_path: Path) -> None:
    rng = np.random.default_rng(202608)
    n_cls = 90
    X_cls = np.vstack(
        [
            rng.normal([0.0, 0.0, 0.0], 1.0, size=(n_cls, 3)),
            rng.normal([2.6, -1.5, 1.0], 1.2, size=(n_cls, 3)),
            rng.normal([-2.2, 2.1, -1.6], 0.85, size=(n_cls, 3)),
        ]
    )
    y_cls = np.repeat([0, 1, 2], n_cls)
    X_test = rng.normal(size=(36, 3))

    # 1. LDA & QDA vs R MASS::lda/qda (unbiased covariances: exact 1e-12!) & sklearn
    lda_so = so.multivar.fit_lda(X_cls, y_cls, x_new=X_test)
    qda_so = so.multivar.fit_qda(X_cls, y_cls, x_new=X_test)
    lda_sk = LinearDiscriminantAnalysis(solver="svd", store_covariance=True).fit(X_cls, y_cls)
    qda_sk = QuadraticDiscriminantAnalysis(store_covariance=True).fit(X_cls, y_cls)

    # Exact (n / (n - K)) scaling relationship vs sklearn's MLE 1/n covariance
    n_tot, k_cls = len(y_cls), 3
    _assert_close(
        lda_so["covariance"],
        lda_sk.covariance_ * (n_tot / (n_tot - k_cls)),
        rtol=1e-12,
        atol=1e-12,
        label="LDA unbiased vs sklearn MLE cov",
    )
    assert np.array_equal(lda_so["predictions"], lda_sk.predict(X_test))
    assert np.array_equal(qda_so["predictions"], qda_sk.predict(X_test))
    _assert_close(lda_so["probabilities"], lda_sk.predict_proba(X_test), rtol=2e-2, atol=5e-3)
    _assert_close(qda_so["probabilities"], qda_sk.predict_proba(X_test), rtol=2e-2, atol=5e-3)

    if HAS_R_MASS:
        df_tr = pd.DataFrame(X_cls, columns=["x1", "x2", "x3"])
        df_tr["y"] = y_cls
        df_te = pd.DataFrame(X_test, columns=["x1", "x2", "x3"])
        r_res = _run_r_json(
            tmp_path,
            """
library(MASS)
tr <- read.csv(file.path(data_dir, "tr.csv"))
te <- read.csv(file.path(data_dir, "te.csv"))
tr$y <- factor(tr$y)
fl <- lda(y ~ x1 + x2 + x3, data = tr)
fq <- qda(y ~ x1 + x2 + x3, data = tr)
cat(sprintf(
  '{"lda_p":%s,"qda_p":%s}\n',
  to_json_mat(predict(fl, te)$posterior),
  to_json_mat(predict(fq, te)$posterior)
))
""",
            {"tr": df_tr, "te": df_te},
        )
        _assert_close(lda_so["probabilities"], r_res["lda_p"], rtol=1e-12, atol=1e-12)
        _assert_close(qda_so["probabilities"], r_res["qda_p"], rtol=1e-12, atol=1e-12)

    # 2. GMM vs sklearn GaussianMixture on well-separated 3-component clusters (unique global MLE)
    X_gmm = np.vstack(
        [
            rng.normal([-4.5, 0.0, 0.0], 0.8, size=(100, 3)),
            rng.normal([4.5, -3.5, 2.0], 0.9, size=(100, 3)),
            rng.normal([0.0, 4.5, -3.0], 0.75, size=(100, 3)),
        ]
    )
    gmm_so = so.multivar.fit_gmm(
        X_gmm, n_components=3, cov_type="full", tol=1e-9, n_init=5, seed=42, reg_covar=1e-6
    )
    gmm_sk = GaussianMixture(
        n_components=3, covariance_type="full", tol=1e-9, n_init=5, random_state=42, reg_covar=1e-6
    ).fit(X_gmm)
    assert gmm_so["converged"]
    sk_ll = float(gmm_sk.score(X_gmm) * len(X_gmm))
    _assert_close(gmm_so["log_likelihood"], sk_ll, rtol=1e-6, atol=1e-4, label="GMM total LL")
    # Independent exact scipy log-likelihood verification at StatOxide's fitted parameters
    ll_comp = np.column_stack(
        [
            np.log(gmm_so["weights"][k])
            + sp_stats.multivariate_normal.logpdf(
                X_gmm, mean=gmm_so["means"][k], cov=gmm_so["covariances"][k]
            )
            for k in range(3)
        ]
    )
    m_ll = np.max(ll_comp, axis=1)
    exact_ll = float(np.sum(m_ll + np.log(np.sum(np.exp(ll_comp - m_ll[:, None]), axis=1))))
    _assert_close(gmm_so["log_likelihood"], exact_ll, rtol=1e-11, atol=1e-11, label="GMM exact LL")
    # Match sorted component means & weights (permutation-invariant)
    so_order = np.argsort(gmm_so["means"][:, 0])
    sk_order = np.argsort(gmm_sk.means_[:, 0])
    _assert_close(gmm_so["means"][so_order], gmm_sk.means_[sk_order], rtol=1e-4, atol=1e-4)
    _assert_close(gmm_so["weights"][so_order], gmm_sk.weights_[sk_order], rtol=1e-4, atol=1e-4)

    # 3. Ledoit-Wolf exact machine-precision parity vs sklearn
    p_hd = 12
    chol = np.linalg.cholesky(0.55 ** np.abs(np.subtract.outer(np.arange(p_hd), np.arange(p_hd))))
    X_hd = rng.normal(size=(160, p_hd)) @ chol.T
    lw_so = so.multivar.ledoit_wolf_cov(X_hd)
    lw_sk = LedoitWolf().fit(X_hd)
    _assert_close(lw_so["shrinkage"], lw_sk.shrinkage_, rtol=1e-13, atol=1e-13, label="LW shrink")
    _assert_close(lw_so["covariance"], lw_sk.covariance_, rtol=1e-13, atol=1e-13, label="LW cov")

    # 4. OAS: exact Chen-Wiesel-Eldar-Hero (2010) Eq. (23) + close parity with sklearn OAS
    oas_so = so.multivar.oas_cov(X_hd)
    oas_sk = OAS().fit(X_hd)
    Xc = X_hd - X_hd.mean(axis=0)
    S_mle = (Xc.T @ Xc) / len(X_hd)
    tr_s = float(np.trace(S_mle))
    tr_s2 = float(np.sum(S_mle * S_mle))
    exact_oas_rho = ((1.0 - 2.0 / p_hd) * tr_s2 + tr_s**2) / (
        (len(X_hd) + 1.0 - 2.0 / p_hd) * (tr_s2 - tr_s**2 / p_hd)
    )
    _assert_close(oas_so["shrinkage"], exact_oas_rho, rtol=1e-13, atol=1e-13, label="OAS Eq.23")
    # sklearn intentionally omits the 2/p factor in OAS Eq. (23), producing ~2e-3 difference
    _assert_close(oas_so["shrinkage"], oas_sk.shrinkage_, rtol=5e-2, atol=5e-3, label="OAS vs sk")
    _assert_close(oas_so["covariance"], oas_sk.covariance_, rtol=2e-2, atol=5e-3)

    # 5. Graphical Lasso: exact primal-dual optimality & parity with sklearn
    S_gl = S_mle[:8, :8]
    alpha_gl = 0.25
    gl_so = so.multivar.graphical_lasso(S_gl, alpha=alpha_gl, max_iter=500, tol=1e-10)
    assert gl_so["converged"]
    assert gl_so["dual_gap"] < 1e-10
    _assert_close(
        gl_so["covariance"] @ gl_so["precision"],
        np.eye(8),
        rtol=1e-10,
        atol=1e-10,
        label="GLasso W @ Theta = I",
    )
    # KKT optimality: diag(W - S) == 0, off-diag W - S == -alpha * sign(Theta) (wait: Theta^-1 - S = +alpha*sign? Check!)
    # Objective: min -log|Theta| + tr(S Theta) + alpha ||Theta||_{1,off} => -W + S + alpha * subgrad(Theta) = 0 => W - S = alpha * sign(Theta)
    diff_ws = gl_so["covariance"] - S_gl
    _assert_close(np.diag(diff_ws), np.zeros(8), rtol=1e-10, atol=1e-10, label="GLasso KKT diag")
    for i in range(8):
        for j in range(i + 1, 8):
            th_ij = gl_so["precision"][i, j]
            if abs(th_ij) > 1e-8:
                _assert_close(
                    diff_ws[i, j], alpha_gl * np.sign(th_ij), rtol=1e-8, atol=1e-8, label="KKT act"
                )
            else:
                assert abs(diff_ws[i, j]) <= alpha_gl + 1e-8

    gl_cov_sk, gl_prec_sk = graphical_lasso(
        S_gl, alpha=alpha_gl, max_iter=500, tol=1e-8, mode="lars"
    )
    _assert_close(gl_so["covariance"], gl_cov_sk, rtol=1e-4, atol=1e-4, label="GLasso cov vs sk")
    _assert_close(gl_so["precision"], gl_prec_sk, rtol=1e-4, atol=1e-4, label="GLasso prec vs sk")


def test_multivar_lavaan_sem_cfa_and_mediation() -> None:
    rng = np.random.default_rng(202609)

    # 1. Two-factor CFA under MVN: verify ML discrepancy, implied cov, fit indices, Satorra-Bentler c_SB ~ 1
    n_cfa = 900
    f1 = rng.normal(size=n_cfa)
    f2 = 0.45 * f1 + np.sqrt(1.0 - 0.45**2) * rng.normal(size=n_cfa)
    X_cfa = np.column_stack(
        [
            1.0 * f1 + rng.normal(0.0, 0.5, size=n_cfa),
            0.9 * f1 + rng.normal(0.0, 0.5, size=n_cfa),
            0.8 * f1 + rng.normal(0.0, 0.5, size=n_cfa),
            1.0 * f2 + rng.normal(0.0, 0.5, size=n_cfa),
            0.85 * f2 + rng.normal(0.0, 0.5, size=n_cfa),
            0.75 * f2 + rng.normal(0.0, 0.5, size=n_cfa),
        ]
    )
    cfa_formula = """
    f1 =~ x1 + x2 + x3
    f2 =~ x4 + x5 + x6
    f1 ~~ f2
    """
    names = ["x1", "x2", "x3", "x4", "x5", "x6"]
    sem_exp = so.multivar.fit_sem(
        cfa_formula, data=X_cfa, var_names=names, estimator="ml", se="expected"
    )
    sem_rob = so.multivar.fit_sem(
        cfa_formula, data=X_cfa, var_names=names, estimator="ml", se="robust"
    )
    assert sem_exp.converged and sem_rob.converged
    assert sem_exp.df == 8

    # Exact ML discrepancy F_ML = log|Sigma| + tr(S Sigma^{-1}) - log|S| - p
    S = sem_exp.sample_cov
    Sigma = sem_exp.implied_cov
    p = S.shape[0]
    f_ml_exact = float(
        np.linalg.slogdet(Sigma)[1]
        + np.trace(S @ np.linalg.inv(Sigma))
        - np.linalg.slogdet(S)[1]
        - p
    )
    _assert_close(sem_exp.discrepancy, f_ml_exact, rtol=1e-11, atol=1e-11, label="SEM F_ML")
    _assert_close(sem_exp.chi2, (n_cfa - 1) * f_ml_exact, rtol=1e-11, atol=1e-11)

    # Exact RAM implied covariance identity: F (I - A)^{-1} S_ram (I - A)^{-T} F^T
    A = sem_exp.ram_a
    S_ram = sem_exp.ram_s
    inv_ia = np.linalg.inv(np.eye(A.shape[0]) - A)
    sigma_ram = (inv_ia @ S_ram @ inv_ia.T)[:p, :p]
    _assert_close(Sigma, sigma_ram, rtol=1e-11, atol=1e-11, label="SEM RAM Sigma")

    # Fit indices under correctly specified model
    assert sem_exp.cfi > 0.98
    assert sem_exp.tli > 0.97
    assert sem_exp.rmsea < 0.05
    assert sem_exp.srmr < 0.03

    # Under MVN, Satorra-Bentler scaling factor c_SB ~ 1.0 and Expected vs Robust SEs align closely
    assert 0.85 < sem_rob.sb_scaling_factor < 1.15
    exp_ses = np.array([row["se"] for row in sem_exp.params if row["free"]])
    rob_ses = np.array([row["se"] for row in sem_rob.params if row["free"]])
    _assert_close(rob_ses, exp_ses, rtol=0.12, atol=0.01, label="SEM expected vs robust SE MVN")

    # 2. Mediation model (m ~ x; y ~ m + x): exact OLS path recovery & df = 0
    n_med = 800
    xm = rng.normal(size=n_med)
    mm = 0.6 * xm + rng.normal(0.0, 0.7, size=n_med)
    ym = 0.5 * mm + 0.3 * xm + rng.normal(0.0, 0.7, size=n_med)
    sem_med = so.multivar.fit_sem(
        "m ~ x\ny ~ m + x",
        data=np.column_stack([xm, mm, ym]),
        var_names=["x", "m", "y"],
        estimator="ml",
        se="expected",
    )
    assert sem_med.converged
    assert sem_med.df == 0
    assert sem_med.chi2 < 1e-8
    # Compare estimated paths directly against OLS regressions
    xm_c, mm_c, ym_c = xm - xm.mean(), mm - mm.mean(), ym - ym.mean()
    a_ols = float((xm_c @ mm_c) / (xm_c @ xm_c))
    bc_ols = np.linalg.lstsq(np.column_stack([mm_c, xm_c]), ym_c, rcond=None)[0]
    param_map = {(r["lhs"], r["op"], r["rhs"]): r["estimate"] for r in sem_med.params}
    _assert_close(param_map[("m", "~", "x")], a_ols, rtol=1e-6, atol=1e-6, label="mediation a")
    _assert_close(param_map[("y", "~", "m")], bc_ols[0], rtol=1e-6, atol=1e-6, label="mediation b")
    _assert_close(param_map[("y", "~", "x")], bc_ols[1], rtol=1e-6, atol=1e-6, label="mediation c'")


def test_multivar_evt_gev_gpd_and_copulas_vs_scipy() -> None:
    rng = np.random.default_rng(202610)

    # 1. GEV MLE vs scipy.stats.genextreme.fit (note SciPy sign convention: c = -xi!)
    for true_xi in (0.15, -0.15):
        gev_data = sp_stats.genextreme.rvs(
            c=-true_xi, loc=10.0, scale=2.5, size=500, random_state=42
        )
        gev_so = so.multivar.fit_gev(gev_data, method="mle", return_periods=[10.0, 50.0, 100.0])
        c_sp, loc_sp, scale_sp = sp_stats.genextreme.fit(gev_data)
        ll_sp = float(
            np.sum(sp_stats.genextreme.logpdf(gev_data, c_sp, loc=loc_sp, scale=scale_sp))
        )
        assert gev_so["converged"]
        _assert_close(gev_so["loc"], loc_sp, rtol=1e-4, atol=1e-4, label=f"GEV loc xi={true_xi}")
        _assert_close(gev_so["scale"], scale_sp, rtol=1e-4, atol=1e-4, label=f"GEV sc {true_xi}")
        _assert_close(gev_so["shape"], -c_sp, rtol=5e-4, atol=1e-4, label=f"GEV shape {true_xi}")
        _assert_close(gev_so["log_likelihood"], ll_sp, rtol=1e-6, atol=1e-6, label="GEV LL")

    # 2. GPD POT MLE vs scipy.stats.genpareto.fit(floc=0.0)
    gpd_exc = sp_stats.genpareto.rvs(c=0.22, loc=0.0, scale=1.6, size=600, random_state=42)
    threshold = 3.0
    gpd_data = np.concatenate([rng.uniform(0.0, threshold, size=400), threshold + gpd_exc])
    gpd_so = so.multivar.fit_gpd(
        gpd_data, threshold=threshold, method="mle", return_periods=[10.0, 100.0]
    )
    c_gp, _, scale_gp = sp_stats.genpareto.fit(gpd_exc, floc=0.0)
    ll_gp = float(np.sum(sp_stats.genpareto.logpdf(gpd_exc, c_gp, loc=0.0, scale=scale_gp)))
    assert gpd_so["converged"]
    assert gpd_so["n_exceed"] == len(gpd_exc)
    _assert_close(gpd_so["scale"], scale_gp, rtol=1e-4, atol=1e-4, label="GPD scale")
    _assert_close(gpd_so["shape"], c_gp, rtol=5e-4, atol=1e-4, label="GPD shape")
    _assert_close(gpd_so["log_likelihood"], ll_gp, rtol=1e-6, atol=1e-6, label="GPD LL")

    # 3. Bivariate Copulas: exact analytical Kendall's tau(theta) & copula log-likelihood
    cov3 = np.array([[1.0, 0.72, 0.42], [0.72, 1.0, 0.62], [0.42, 0.62, 1.0]])
    z = rng.multivariate_normal(np.zeros(3), cov3, size=600)
    u_mat = so.multivar.pseudo_observations(z)
    u, v = u_mat[:, 0], u_mat[:, 1]

    bc_g = so.multivar.fit_bivariate_copula(u, v, family="gaussian", method="mle")
    rho = bc_g["params"]["rho"]
    _assert_close(bc_g["kendall_tau"], (2.0 / np.pi) * np.arcsin(rho), rtol=1e-11, atol=1e-11)
    # Exact Gaussian copula log-density sum
    zu, zv = sp_stats.norm.ppf(u), sp_stats.norm.ppf(v)
    ll_gauss = float(
        np.sum(
            -0.5 * np.log(1.0 - rho**2)
            - (rho**2 * (zu**2 + zv**2) - 2.0 * rho * zu * zv) / (2.0 * (1.0 - rho**2))
        )
    )
    _assert_close(bc_g["log_likelihood"], ll_gauss, rtol=1e-8, atol=1e-8, label="Gauss copula LL")

    bc_c = so.multivar.fit_bivariate_copula(u, v, family="clayton", method="mle")
    th_c = bc_c["params"]["theta"]
    _assert_close(bc_c["kendall_tau"], th_c / (th_c + 2.0), rtol=1e-11, atol=1e-11)
    _assert_close(bc_c["tail_dep_lower"], 2.0 ** (-1.0 / th_c), rtol=1e-11, atol=1e-11)

    bc_gu = so.multivar.fit_bivariate_copula(u, v, family="gumbel", method="mle")
    th_gu = bc_gu["params"]["theta"]
    _assert_close(bc_gu["kendall_tau"], 1.0 - 1.0 / th_gu, rtol=1e-11, atol=1e-11)
    _assert_close(bc_gu["tail_dep_upper"], 2.0 - 2.0 ** (1.0 / th_gu), rtol=1e-11, atol=1e-11)

    bc_f = so.multivar.fit_bivariate_copula(u, v, family="frank", method="mle")
    th_f = bc_f["params"]["theta"]
    debye1 = float(sp_integrate.quad(lambda t: t / np.expm1(t), 0.0, th_f)[0] / th_f)
    _assert_close(bc_f["kendall_tau"], 1.0 - (4.0 / th_f) * (1.0 - debye1), rtol=1e-8, atol=1e-8)

    # Empirical Kendall tau agrees closely with Gaussian copula tau on MVN data
    emp_tau = float(sp_stats.kendalltau(u, v).statistic)
    assert abs(bc_g["kendall_tau"] - emp_tau) < 0.03

    # 4. Vine Copula: verify lower-triangular pair-copula grid, AIC/BIC, and Gaussian vine LL parity
    vine = so.multivar.fit_vine_copula(
        u_mat, structure="r_vine", criterion="aic", n_samples=200, seed=42
    )
    active_pairs = [
        cell
        for i, row in enumerate(vine["pair_copulas"])
        for j, cell in enumerate(row)
        if i > j and cell is not None
    ]
    assert len(active_pairs) == 3
    _assert_close(vine["aic"], 2 * vine["n_params"] - 2 * vine["log_likelihood"], rtol=1e-10)
    _assert_close(
        vine["bic"],
        np.log(len(u_mat)) * vine["n_params"] - 2 * vine["log_likelihood"],
        rtol=1e-10,
    )
    # Restricted Gaussian-only vine matches full multivariate Gaussian copula log-likelihood closely
    vine_g = so.multivar.fit_vine_copula(
        u_mat, structure="r_vine", criterion="aic", families=["gaussian"]
    )
    gcop = so.multivar.fit_gaussian_copula(u_mat)
    _assert_close(
        vine_g["log_likelihood"], gcop["log_likelihood"], rtol=2e-2, atol=2.0, label="Gauss vine LL"
    )
    assert vine["samples"].shape == (200, 3)
    assert np.all((vine["samples"] > 0.0) & (vine["samples"] < 1.0))


# =============================================================================
# C. Bayesian PPL, NUTS/VI/SMC & ArviZ Diagnostics (`so.bayes` vs `arviz` & `pymc`)
# =============================================================================


def test_bayes_arviz_diagnostics_exact_parity() -> None:
    rng = np.random.default_rng(202611)
    n_chains, n_draws = 4, 1000

    # Autocorrelated AR(1) chains for realistic ESS / MCSE / R-hat stress test
    chains = np.zeros((n_chains, n_draws))
    for c in range(n_chains):
        x = rng.normal()
        for t in range(n_draws):
            x = 0.5 * x + np.sqrt(0.75) * rng.normal()
            chains[c, t] = x
    energies = rng.gamma(shape=10.0, scale=1.0, size=(n_chains, n_draws))

    dt = az.from_dict({"posterior": {"x": chains}, "sample_stats": {"energy": energies}})

    # 1. Rank-normalized split-R-hat (exact machine precision!)
    _assert_close(
        so.bayes.r_hat(chains),
        float(az.rhat(dt)["x"].values),
        rtol=1e-12,
        atol=1e-12,
        label="r_hat vs ArviZ",
    )

    # 2. Bulk-ESS & Tail-ESS (explicitly pass Vehtari et al. 2021 prob=(0.05, 0.95) to ArviZ 1.3)
    _assert_close(
        so.bayes.ess_bulk(chains),
        float(az.ess(dt, method="bulk")["x"].values),
        rtol=5e-3,
        atol=1.0,
        label="ess_bulk vs ArviZ",
    )
    _assert_close(
        so.bayes.ess_tail(chains),
        float(az.ess(dt, method="tail", prob=(0.05, 0.95))["x"].values),
        rtol=5e-3,
        atol=1.0,
        label="ess_tail vs ArviZ (0.05, 0.95)",
    )

    # 3. MCSE mean & SD
    _assert_close(
        so.bayes.mcse_mean(chains),
        float(az.mcse(dt, method="mean")["x"].values),
        rtol=5e-3,
        atol=1e-4,
        label="mcse_mean vs ArviZ",
    )
    _assert_close(
        so.bayes.mcse_sd(chains),
        float(az.mcse(dt, method="sd")["x"].values),
        rtol=5e-3,
        atol=1e-4,
        label="mcse_sd vs ArviZ",
    )

    # 4. HDI, ETI & BFMI (exact machine precision!)
    flat = chains.ravel()
    _assert_close(
        so.bayes.hdi(flat, prob=0.94),
        az.hdi(dt, prob=0.94)["x"].values,
        rtol=1e-12,
        atol=1e-12,
        label="hdi vs ArviZ",
    )
    _assert_close(
        so.bayes.eti(flat, prob=0.94),
        az.eti(dt, prob=0.94)["x"].values,
        rtol=1e-12,
        atol=1e-12,
        label="eti vs ArviZ",
    )
    _assert_close(
        so.bayes.bfmi(energies),
        az.bfmi(dt)["energy"].values,
        rtol=1e-12,
        atol=1e-12,
        label="bfmi vs ArviZ",
    )

    # 5. PSIS-LOO vs ArviZ loo (well-behaved + heavy-tailed outlier obs with pareto_k > 0.7)
    n_obs = 60
    y = rng.normal(0.0, 1.0, size=n_obs)
    mu_draws = rng.normal(0.0, 0.15, size=(n_chains, n_draws))
    ll = -0.5 * np.log(2.0 * np.pi) - 0.5 * (y[None, None, :] - mu_draws[:, :, None]) ** 2
    dt_ll = az.from_dict({"posterior": {"mu": mu_draws}, "log_likelihood": {"y": ll}})

    loo_so = so.bayes.psis_loo(ll)
    loo_az = az.loo(dt_ll, pointwise=True)
    _assert_close(loo_so["elpd_loo"], loo_az.elpd, rtol=1e-5, atol=1e-4, label="psis_loo elpd")
    _assert_close(loo_so["p_loo"], loo_az.p, rtol=1e-4, atol=1e-4, label="psis_loo p_loo")
    _assert_close(loo_so["se"], loo_az.se, rtol=1e-5, atol=1e-4, label="psis_loo se")
    _assert_close(loo_so["elpd_i"], loo_az.elpd_i.values, rtol=1e-4, atol=1e-4, label="elpd_i")
    _assert_close(loo_so["pareto_k"], loo_az.pareto_k.values, rtol=0.15, atol=0.03, label="khat")

    # Heavy-tailed outlier check (k > 0.7)
    y_out = np.concatenate([y[:19], [10.0]])
    mu_out = rng.normal(0.0, 0.4, size=(n_chains, 500))
    ll_out = -0.5 * np.log(2.0 * np.pi) - 0.5 * (y_out[None, None, :] - mu_out[:, :, None]) ** 2
    dt_out = az.from_dict({"posterior": {"mu": mu_out}, "log_likelihood": {"y": ll_out}})
    loo_out_so = so.bayes.psis_loo(ll_out)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        loo_out_az = az.loo(dt_out, pointwise=True)
    assert loo_out_so["pareto_k"][-1] > 0.7 and float(loo_out_az.pareto_k.values[-1]) > 0.7
    _assert_close(loo_out_so["pareto_k"][-1], float(loo_out_az.pareto_k.values[-1]), rtol=0.05)

    # 6. WAIC exact parity vs Watanabe (2010) / Vehtari-Gelman-Gabry (2017) analytical formula
    # (ArviZ 1.3.0 removed az.waic in favor of az.loo; verify exact analytical WAIC to 1e-12)
    waic_so = so.bayes.waic(ll)
    ll_flat = ll.reshape(-1, n_obs)
    ll_max = np.max(ll_flat, axis=0)
    lppd_i = ll_max + np.log(np.mean(np.exp(ll_flat - ll_max), axis=0))
    p_waic_i = np.var(ll_flat, axis=0, ddof=1)
    elpd_waic_i = lppd_i - p_waic_i
    _assert_close(waic_so["elpd_waic"], float(np.sum(elpd_waic_i)), rtol=1e-12, atol=1e-12)
    _assert_close(waic_so["p_waic"], float(np.sum(p_waic_i)), rtol=1e-12, atol=1e-12)
    _assert_close(
        waic_so["se"],
        float(np.sqrt(n_obs * np.var(elpd_waic_i, ddof=1))),
        rtol=1e-12,
        atol=1e-12,
    )

    # 7. Stacking model comparison weights vs ArviZ compare (non-trivial interior simplex weights)
    ll_a = np.zeros((4, 500, 80))
    ll_b = np.zeros((4, 500, 80))
    ll_a[:, :, :50] = rng.normal(-0.8, 0.2, size=(4, 500, 50))
    ll_a[:, :, 50:] = rng.normal(-1.8, 0.2, size=(4, 500, 30))
    ll_b[:, :, :50] = rng.normal(-1.8, 0.2, size=(4, 500, 50))
    ll_b[:, :, 50:] = rng.normal(-0.8, 0.2, size=(4, 500, 30))
    cmp_so = so.bayes.compare_models({"mA": ll_a, "mB": ll_b}, method="stacking")
    dt_a = az.from_dict(
        {"posterior": {"x": rng.normal(size=(4, 500))}, "log_likelihood": {"y": ll_a}}
    )
    dt_b = az.from_dict(
        {"posterior": {"x": rng.normal(size=(4, 500))}, "log_likelihood": {"y": ll_b}}
    )
    cmp_az = az.compare({"mA": dt_a, "mB": dt_b}, method="stacking", round_to=6)
    w_so = {r["name"]: r["weight"] for r in cmp_so["rows"]}
    for name in ("mA", "mB"):
        _assert_close(
            w_so[name],
            float(cmp_az.loc[name, "weight"]),
            rtol=1e-3,
            atol=1e-3,
            label=f"stacking weight {name}",
        )


def test_bayes_conjugate_posterior_nuts_advi_pathfinder_laplace_smc() -> None:
    rng = np.random.default_rng(202612)
    n = 60
    y = rng.normal(loc=3.2, scale=1.5, size=n)
    mu0, s0, sigma = 0.0, 4.0, 1.5

    # Exact Normal-Normal posterior & exact Woodbury log marginal likelihood log p(y)
    post_var = 1.0 / (1.0 / s0**2 + n / sigma**2)
    post_sd = float(np.sqrt(post_var))
    post_mean = float(post_var * (mu0 / s0**2 + np.sum(y) / sigma**2))
    diff = y - mu0
    logdet_c = (n - 1) * np.log(sigma**2) + np.log(sigma**2 + n * s0**2)
    quad_c = np.sum(diff**2) / sigma**2 - (s0**2 / (sigma**2 * (sigma**2 + n * s0**2))) * (
        np.sum(diff) ** 2
    )
    exact_log_z = float(-0.5 * (n * np.log(2.0 * np.pi) + logdet_c + quad_c))

    with Model() as m:
        mu = m.normal("mu", mu0, s0)
        m.observe_normal("y", mu, sigma, y)
        id_nuts = m.sample_nuts(n_draws=1000, n_warmup=500, n_chains=4, seed=42)
        res_advi_mf = m.fit_advi(mode="mean_field", n_iter=3000, n_draws=2000, seed=42)
        res_advi_fr = m.fit_advi(mode="full_rank", n_iter=3000, n_draws=2000, seed=42)
        res_pf = m.fit_pathfinder(n_paths=4, n_draws=2000, seed=42)
        res_lap = m.fit_laplace(n_draws=2000, seed=42)
        res_smc = m.sample_smc(n_particles=1200, n_chains=2, seed=42)

    # NUTS
    s_nuts = id_nuts.summary()[0]
    assert s_nuts["r_hat"] < 1.02
    assert id_nuts.sample_stats()["n_divergences"] == 0
    assert abs(s_nuts["mean"] - post_mean) < 4.0 * s_nuts["mcse_mean"] + 0.015
    assert abs(s_nuts["sd"] - post_sd) < 0.02

    # Laplace (exact for Gaussian posterior!)
    assert res_lap["converged"]
    _assert_close(res_lap["map_constrained"][0], post_mean, rtol=1e-7, atol=1e-7, label="Lap mean")
    _assert_close(res_lap["std_unconstrained"][0], post_sd, rtol=1e-6, atol=1e-6, label="Lap sd")
    _assert_close(
        res_lap["log_marginal_likelihood"], exact_log_z, rtol=1e-6, atol=1e-6, label="Lap log Z"
    )

    # ADVI (mean-field & full-rank) & Pathfinder
    for label, res_vi in [("ADVI-MF", res_advi_mf), ("ADVI-FR", res_advi_fr), ("PF", res_pf)]:
        assert abs(res_vi["mean"][0] - post_mean) < 0.03, f"{label} mean mismatch"
        assert abs(res_vi["std"][0] - post_sd) < 0.03, f"{label} sd mismatch"

    # SMC marginal likelihood log Z & posterior mean
    assert abs(res_smc["log_marginal_likelihood"] - exact_log_z) < 0.25
    smc_mu = res_smc["idata"].posterior()["mu"]
    assert abs(float(np.mean(smc_mu)) - post_mean) < 0.03


def test_bayes_linear_regression_model_vs_pymc() -> None:
    rng = np.random.default_rng(202613)
    n, p = 150, 3
    X = rng.normal(size=(n, p))
    y = 0.8 + X @ np.array([1.5, -1.0, 0.7]) + rng.normal(0.0, 0.9, size=n)

    with Model() as m:
        alpha = m.normal("intercept", 0.0, 5.0)
        beta = m.normal_vec("beta", p, 0.0, 3.0)
        sigma = m.half_normal("sigma", 3.0)
        m.observe_linear_normal("y", X, beta, sigma, y, intercept=alpha)
        id_so = m.sample_nuts(n_draws=800, n_warmup=600, n_chains=2, seed=42)

    with pm.Model():
        pm_a = pm.Normal("intercept", 0.0, 5.0)
        pm_b = pm.Normal("beta", 0.0, 3.0, shape=p)
        pm_s = pm.HalfNormal("sigma", 3.0)
        pm.Normal("y", mu=pm_a + pm.math.dot(X, pm_b), sigma=pm_s, observed=y)
        id_pm = pm.sample(
            draws=800,
            tune=600,
            chains=2,
            cores=2,
            random_seed=42,
            progressbar=False,
            compile_kwargs={"mode": "FAST_COMPILE"},
        )

    assert id_so.sample_stats()["n_divergences"] == 0
    summ_map = {row["name"]: row for row in id_so.summary()}
    for name in ["intercept", "beta[0]", "beta[1]", "beta[2]", "sigma"]:
        assert summ_map[name]["r_hat"] < 1.03

    pm_pairs = [
        ("intercept", id_pm.posterior["intercept"].values),
        ("beta[0]", id_pm.posterior["beta"].values[:, :, 0]),
        ("beta[1]", id_pm.posterior["beta"].values[:, :, 1]),
        ("beta[2]", id_pm.posterior["beta"].values[:, :, 2]),
        ("sigma", id_pm.posterior["sigma"].values),
    ]
    for name, pm_arr in pm_pairs:
        row = summ_map[name]
        pm_mean = float(np.mean(pm_arr))
        pm_sd = float(np.std(pm_arr, ddof=1))
        assert abs(row["mean"] - pm_mean) < max(0.03, 5.0 * row["mcse_mean"]), name
        assert abs(row["sd"] - pm_sd) < max(0.025, 5.0 * row["mcse_sd"]), name


def test_bayes_logistic_regression_vs_pymc() -> None:
    rng = np.random.default_rng(202614)
    n, p = 200, 3
    X = rng.normal(size=(n, p))
    logits = -0.3 + X @ np.array([1.1, -0.9, 0.6])
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(float)

    res_so = so.bayes.bayesian_logistic_regression(
        X,
        y,
        fit_intercept=True,
        beta_prior_sd=2.5,
        intercept_prior_sd=5.0,
        n_draws=800,
        n_warmup=600,
        n_chains=2,
        seed=42,
    )
    assert res_so["n_divergences"] == 0

    with pm.Model():
        pm_a = pm.Normal("intercept", 0.0, 5.0)
        pm_b = pm.Normal("beta", 0.0, 2.5, shape=p)
        pm.Bernoulli("y", logit_p=pm_a + pm.math.dot(X, pm_b), observed=y)
        id_pm = pm.sample(
            draws=800,
            tune=600,
            chains=2,
            cores=2,
            random_seed=42,
            progressbar=False,
            compile_kwargs={"mode": "FAST_COMPILE"},
        )

    summ_map = {row["name"]: row for row in res_so["summary"]}
    pm_pairs = [
        ("intercept", id_pm.posterior["intercept"].values),
        ("beta[0]", id_pm.posterior["beta"].values[:, :, 0]),
        ("beta[1]", id_pm.posterior["beta"].values[:, :, 1]),
        ("beta[2]", id_pm.posterior["beta"].values[:, :, 2]),
    ]
    for name, pm_arr in pm_pairs:
        row = summ_map[name]
        assert row["r_hat"] < 1.03
        pm_mean = float(np.mean(pm_arr))
        pm_sd = float(np.std(pm_arr, ddof=1))
        assert abs(row["mean"] - pm_mean) < max(0.05, 5.0 * row["mcse_mean"]), name
        assert abs(row["sd"] - pm_sd) < max(0.04, 5.0 * row["mcse_sd"]), name


def test_bayes_eight_schools_hierarchical_vs_pymc() -> None:
    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])

    res_so = so.bayes.fit_hierarchical_normal(
        y,
        sigma,
        centered=False,
        n_draws=1000,
        n_warmup=1000,
        n_chains=4,
        target_accept=0.9,
        seed=42,
        mu_prior_loc=0.0,
        mu_prior_scale=5.0,
        tau_prior_scale=5.0,
    )
    assert res_so["n_divergences"] <= 5

    with pm.Model():
        mu = pm.Normal("mu", 0.0, 5.0)
        tau = pm.HalfCauchy("tau", 5.0)
        z = pm.Normal("z", 0.0, 1.0, shape=8)
        theta = pm.Deterministic("theta", mu + tau * z)
        pm.Normal("y", mu=theta, sigma=sigma, observed=y)
        id_pm = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            cores=4,
            target_accept=0.9,
            random_seed=42,
            progressbar=False,
            compile_kwargs={"mode": "FAST_COMPILE"},
        )

    summ_map = {row["name"]: row for row in res_so["summary"]}
    for name in ["mu", "tau"] + [f"theta[{j}]" for j in range(8)]:
        assert summ_map[name]["r_hat"] < 1.03, f"R-hat too high for {name}"

    pm_pairs = [
        ("mu", id_pm.posterior["mu"].values),
        ("tau", id_pm.posterior["tau"].values),
    ] + [(f"theta[{j}]", id_pm.posterior["theta"].values[:, :, j]) for j in range(8)]
    for name, pm_arr in pm_pairs:
        row = summ_map[name]
        pm_mean = float(np.mean(pm_arr))
        pm_sd = float(np.std(pm_arr, ddof=1))
        assert abs(row["mean"] - pm_mean) < max(0.40, 6.0 * row["mcse_mean"]), (
            f"{name} mean: SO={row['mean']:.3f} vs PyMC={pm_mean:.3f}"
        )
        assert abs(row["sd"] - pm_sd) < max(0.40, 6.0 * row["mcse_sd"]), (
            f"{name} sd: SO={row['sd']:.3f} vs PyMC={pm_sd:.3f}"
        )
