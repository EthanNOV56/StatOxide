"""Slice 6C Python surface tests for cross-domain composable inference:
`so-causal` (DML PLR/IRM), `so-panel` (HDFE `fe_ols` / `PreparedFeOls`), and
`so-survival` (`cox_ph` / `cox_ph_formula` / `cox_time_varying`) on `statoxide.infer.Sample`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import statoxide as so


def test_slice6c_dml_plr_and_irm_python_surface() -> None:
    rng = np.random.default_rng(20260611)
    n = 200
    g_clusters = 20
    clusters = np.repeat(np.arange(g_clusters, dtype=np.int64), n // g_clusters)
    unit_ids = np.arange(100, 100 + n, dtype=np.int64)

    u = rng.normal(0.0, 0.7, size=g_clusters)[clusters]
    X = rng.normal(0.0, 1.0, size=(n, 3))
    d1 = 0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.4 * u + rng.normal(0.0, 0.9, size=n)
    d2 = -0.2 * X[:, 1] + 0.6 * X[:, 2] + rng.normal(0.0, 0.9, size=n)
    y = 1.6 * d1 - 0.7 * d2 + 0.5 * X[:, 0] + u + rng.normal(0.0, 0.7, size=n)

    sample = so.infer.sample_from_ids(unit_ids, cluster_ids=clusters)
    D = np.column_stack([d1, d2])

    # PLR PartiallingOut & IvType on clustered Sample (auto cluster-grouped cross-fitting!)
    est_po = sample.dml_plr(y, d1, X, score="partialling_out", n_folds=4, seed=42)
    fit_po = so.causal.fit_dml_plr(
        y, d1, X, score="partialling_out", n_folds=4, seed=42, clusters=clusters.tolist()
    )
    inf_po_cr0 = est_po.infer("cr0")
    cr1_scale = math.sqrt(g_clusters / (g_clusters - 1.0))
    assert math.isclose(inf_po_cr0.estimate, float(fit_po["coef"][0]), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        inf_po_cr0.std_error * cr1_scale,
        float(fit_po["std_error"][0]),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    est_iv0 = sample.dml_plr(y, D, X, target_col=0, score="iv_type", n_folds=4, seed=42)
    est_iv1 = sample.dml_plr(y, D, X, target_col=1, score="iv_type", n_folds=4, seed=42)
    diff_iv = est_iv0 - est_iv1
    fit_iv = so.causal.fit_dml_plr(
        y, D, X, score="iv_type", n_folds=4, seed=42, clusters=clusters.tolist()
    )
    v_iv = np.asarray(fit_iv["vcov"])
    expected_se = math.sqrt(v_iv[0, 0] + v_iv[1, 1] - 2.0 * v_iv[0, 1]) / cr1_scale
    assert math.isclose(
        diff_iv.infer("cr0").std_error, expected_se, rel_tol=1e-12, abs_tol=1e-12
    )

    # IRM ATE & ATTE + EvidenceReport checks
    logits = 0.4 * X[:, 0] - 0.45 * X[:, 1]
    d_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-logits))).astype(np.float64)
    y_irm = (2.0 + 0.5 * X[:, 0]) * d_bin + 0.6 * X[:, 1] + u + rng.normal(0.0, 0.6, size=n)

    est_ate = sample.dml_irm(y_irm, d_bin, X, score="ate", trim=0.02, n_folds=4, seed=11)
    est_atte = sample.dml_irm(y_irm, d_bin, X, score="atte", trim=0.02, n_folds=4, seed=11)
    ev_irm = (est_ate - est_atte).evidence("cr0")
    assert ev_irm["schema_version"] == 1
    check_codes = {c["code"] for c in ev_irm["verified_checks"]}
    asm_codes = {a["code"] for a in ev_irm["unverified_assumptions"]}
    assert check_codes.isdisjoint(asm_codes)
    assert "dml_cluster_grouped_cross_fitting" in check_codes
    assert "dml_propensity_overlap" in check_codes
    assert "dml_conditional_unconfoundedness" in asm_codes

    # Strict positivity violation rejected loudly
    with pytest.raises(so.StatOxideError):
        sample.dml_irm(y_irm, d_bin, X, score="ate", trim=0.45, n_folds=4, seed=11)

    # Cross-domain contrast `dml_plr - ols`
    X_ols = np.column_stack([np.ones(n), d1, X])
    est_ols = sample.ols_xy(X_ols, y, 1)
    assert (est_po - est_ols).infer("cr0").status == "ok"


def test_slice6c_panel_hdfe_and_prepared_python_surface() -> None:
    rng = np.random.default_rng(20260612)
    firms, years, states, weights, uids = [], [], [], [], []
    uid = 1000
    for f in range(18):
        for t in range(8):
            uids.append(uid)
            firms.append(f)
            years.append(2000 + t)
            states.append(f // 3)
            weights.append(1.0 + 0.25 * (f % 4))
            uid += 1
    # Inject direct singleton + zero-weight cascading singleton
    uids.extend([uid, uid + 1, uid + 2])
    firms.extend([18, 19, 19])
    years.extend([2003, 2004, 2005])
    states.extend([0, 1, 1])
    weights.extend([2.0, 1.5, 0.0])

    n = len(uids)
    firms_arr = np.array(firms, dtype=np.int64)
    years_arr = np.array(years, dtype=np.int64)
    states_arr = np.array(states, dtype=np.int64)
    w_arr = np.array(weights, dtype=np.float64)

    x1 = rng.normal(size=n) + 0.2 * (firms_arr % 4)
    x2 = rng.normal(size=n) - 0.1 * (years_arr - 2000)
    X = np.column_stack([x1, x2])
    y1 = 1.4 * x1 - 0.6 * x2 + 0.5 * firms_arr + 0.3 * (years_arr - 2000) + rng.normal(size=n)
    y2 = 0.7 * x1 + 0.2 * x2 + 0.2 * firms_arr - 0.1 * (years_arr - 2000) + rng.normal(size=n)

    data = {
        "id": np.array(uids, dtype=np.int64),
        "state": states_arr,
        "year": years_arr,
        "firm": firms_arr,
        "y1": y1,
        "y2": y2,
        "x1": x1,
        "x2": x2,
    }
    sample = so.infer.sample(data, unit="id", cluster="state", time="year")
    sample_time = so.infer.sample_from_ids(uids, cluster_ids=years_arr, time_ids=years_arr)

    # PreparedFeOls amortized multi-outcome SUR + formula parity + DK(0) == CR0(time)!
    prep = sample.prepare_fe_ols_xy(X, [firms, (years_arr - 2000).tolist()], weights=w_arr)
    assert prep.n_obs_input == 147
    assert prep.n_obs == 144
    assert prep.n_singletons_dropped == 2
    assert prep.n_features == 2
    assert prep.rank == 2
    assert prep.absorbed_dof > 0

    est1_all = prep.estimate_outcome_all(y1)
    assert len(est1_all) == 2
    est1 = prep.estimate_outcome(y1, target_col=0)
    est2 = prep.estimate_outcome(y2, target_col=0)
    est_formula = sample.fe_ols("y1 ~ x1 + x2 | firm + year", "x1", weights=w_arr)
    est_xy = sample.fe_ols_xy(y1, X, [firms, (years_arr - 2000).tolist()], weights=w_arr)
    est_time = sample_time.fe_ols_xy(y1, X, [firms, (years_arr - 2000).tolist()], weights=w_arr)

    assert math.isclose(est1.value, est_formula.value, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(est1.value, est_xy.value, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        est1.infer("driscoll_kraay", kernel="bartlett", lags=0).std_error,
        est_time.infer("cr0").std_error,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )
    assert (est1 - est2).infer("cr0").status == "ok"
    ev = est1.evidence("cr0")
    assert ev["schema_version"] == 1
    assert ev["method"]["excluded_root_units"] == 3
    assert any(c["code"] == "hdfe_projection_and_full_rank" for c in ev["verified_checks"])

    # Conley-Taber single-treated-cluster TWFE guard (pi_0 = 0.90)
    n_ct = 20 * 6
    f_ct = np.repeat(np.arange(20), 6)
    t_ct = np.tile(np.arange(6), 20)
    s_ct = np.array([0] * (18 * 6) + [1] * 6 + [2] * 6, dtype=np.int64)
    d_ct = ((s_ct == 0) & (t_ct >= 3)).astype(np.float64)[:, None]
    y_ct = 1.2 * d_ct[:, 0] + rng.normal(size=n_ct)
    s_ct_sample = so.infer.sample_from_ids(
        np.arange(n_ct, dtype=np.int64), cluster_ids=s_ct, time_ids=2010 + t_ct
    )
    est_ct = s_ct_sample.fe_ols_xy(y_ct, d_ct, [f_ct.tolist(), t_ct.tolist()])
    assert est_ct.infer("hc0").status == "ok"
    with pytest.raises(so.StatOxideError):
        est_ct.infer("cr0")


def test_slice6c_cox_ph_and_time_varying_python_surface() -> None:
    rng = np.random.default_rng(20260613)
    n = 120
    clusters = np.repeat(np.arange(15, dtype=np.int64), 8)
    strata = (np.arange(n) % 2).astype(np.int64)
    unit_ids = np.arange(9000, 9000 + n, dtype=np.int64)

    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.45, size=n).astype(np.float64) - 0.3 * x1
    X = np.column_stack([x1, x2])
    rate = np.exp(0.75 * x1 - 0.55 * x2 + 0.25 * strata)
    durations = np.clip(np.ceil(rng.exponential(1.0 / rate) * 6.0), 1.0, 12.0)
    events = (rng.uniform(size=n) < 0.78).tolist()
    weights = 0.5 + 1.5 * rng.uniform(size=n)

    data = {
        "id": unit_ids,
        "cluster": clusters,
        "time": durations,
        "event": np.array(events, dtype=bool),
        "x1": x1,
        "x2": x2,
    }
    sample = so.infer.sample(data, unit="id", cluster="cluster")

    est_efron = sample.cox_ph(
        durations, events, X, target_col=0, ties="efron", strata=strata, weights=weights, tol=1e-13
    )
    est_formula = sample.cox_ph_formula(
        "x1 + x2",
        "time",
        "event",
        "x1",
        ties="efron",
        strata=strata,
        weights=weights,
        tol=1e-13,
    )
    fit_cl = so.survival.fit_cox_ph(
        durations,
        events,
        X,
        ties="efron",
        strata=strata.tolist(),
        weights=weights,
        clusters=clusters.tolist(),
        tol=1e-13,
    )
    assert math.isclose(est_efron.value, float(fit_cl["coef"][0]), rel_tol=1e-11, abs_tol=1e-12)
    assert math.isclose(
        est_efron.infer("cr0").std_error, float(fit_cl["se"][0]), rel_tol=1e-11, abs_tol=1e-12
    )
    assert math.isclose(est_formula.value, est_efron.value, rel_tol=1e-12, abs_tol=1e-12)

    est_breslow = sample.cox_ph(
        durations, events, X, target_col=0, ties="breslow", strata=strata, weights=weights, tol=1e-13
    )
    assert (est_efron - est_breslow).infer("cr0").status == "ok"

    # Reject TieMethod::Exact
    with pytest.raises(so.StatOxideError):
        sample.cox_ph(durations, events, X, ties="exact")

    # Counting-process Andersen-Gill subject aggregation + clinic CR0
    n_subj = 40
    subj_ids = np.arange(500, 500 + n_subj, dtype=np.int64)
    clinics = np.arange(n_subj, dtype=np.int64) // 4
    ep_start, ep_stop, ep_ev, ep_sid, ep_x = [], [], [], [], []
    for s in range(n_subj):
        t0 = 0.0
        for ep in range(2 if s % 3 == 0 else 3):
            t1 = t0 + float(rng.integers(1, 5))
            ep_start.append(t0)
            ep_stop.append(t1)
            ep_ev.append(bool(rng.uniform() < 0.35))
            ep_sid.append(int(subj_ids[s]))
            ep_x.append([float(rng.normal()), float(rng.binomial(1, 0.5))])
            t0 = t1
    sample_subj = so.infer.sample_from_ids(subj_ids, cluster_ids=clinics)
    est_ag = sample_subj.cox_time_varying(
        np.array(ep_start),
        np.array(ep_stop),
        ep_ev,
        np.array(ep_x),
        np.array(ep_sid, dtype=np.int64),
        target_col=0,
        ties="efron",
        tol=1e-13,
    )
    fit_ag = so.survival.fit_cox_time_varying(
        np.array(ep_start),
        np.array(ep_stop),
        ep_ev,
        np.array(ep_x),
        clusters=[s - 500 for s in ep_sid],
        ties="efron",
        robust=True,
        tol=1e-13,
    )
    assert math.isclose(
        est_ag.infer("hc0").std_error, float(fit_ag["se"][0]), rel_tol=1e-11, abs_tol=1e-12
    )
    assert est_ag.infer("cr0").status == "ok"
    ev_ag = est_ag.evidence("cr0")
    assert ev_ag["schema_version"] == 1
    assert any(
        c["code"] == "cox_counting_process_non_overlapping_episodes"
        for c in ev_ag["verified_checks"]
    )

    # 2D partial separation rejected loudly (never SE = 0.0)
    t_sep = np.arange(1.0, 41.0)
    ev_sep = [True] * 38 + [False, False]
    X_sep = np.column_stack([np.array([0.0] * 38 + [1.0, 1.0]), rng.normal(size=40)])
    s_sep = so.infer.sample_from_ids(np.arange(40, dtype=np.int64))
    with pytest.raises(so.StatOxideError):
        s_sep.cox_ph(t_sep, ev_sep, X_sep, ties="efron")


def test_slice6c_round2_audit_regressions_python_surface() -> None:
    """Permanent regressions for Phase C audit findings S6C-F1..F4 in Python."""
    rng = np.random.default_rng(20260617)

    # S6C-F1: Conley-Taber single-control-cluster TWFE symmetry (D_B = 1{year>=3} - D_A)
    n_firms, t_len = 99, 6
    n_ct = n_firms * t_len
    firms = np.repeat(np.arange(n_firms, dtype=np.int64), t_len)
    years = np.tile(np.arange(t_len, dtype=np.int64), n_firms)
    states = np.where(firms < 90, 0, firms - 89).astype(np.int64)
    d_a = ((states == 0) & (years >= 3)).astype(float)
    d_b = ((states != 0) & (years >= 3)).astype(float)
    y_ct = 2.2 * d_a + 0.5 * np.sin(firms) + 0.7 * years + rng.normal(0.0, 0.5, size=n_ct)
    s_ct = so.infer.sample_from_ids(np.arange(n_ct, dtype=np.int64), cluster_ids=states)
    est_a = s_ct.fe_ols_xy(y_ct, d_a[:, None], [firms, years])
    est_b = s_ct.fe_ols_xy(y_ct, d_b[:, None], [firms, years])
    assert math.isclose(est_a.value, -est_b.value, rel_tol=1e-12, abs_tol=1e-12)
    assert est_b.infer("hc0").status == "ok"
    with pytest.raises(so.StatOxideError):
        est_a.infer("cr0")
    with pytest.raises(so.StatOxideError):
        est_b.infer("cr0")

    # S6C-F2: Trap 2A (censored-only risk-set carrier) & Trap 2B (G=35 linear combo)
    z = rng.normal(size=60)
    cl_2a = np.array([0] * 20 + [1] * 20 + [2] * 20, dtype=np.int64)
    dur_2a = np.array([1.0 + (i % 10) for i in range(40)] + [100.0] * 20)
    ev_2a = [True] * 40 + [False] * 20
    d_2a = np.array([0.0] * 40 + [1.0 if i % 2 == 0 else -1.0 for i in range(20)])
    X_2a = np.column_stack([d_2a + z, z])
    s_2a = so.infer.sample_from_ids(np.arange(60, dtype=np.int64), cluster_ids=cl_2a)
    est_2a = s_2a.cox_ph(dur_2a, ev_2a, X_2a, target_col=0, ties="efron")
    assert est_2a.infer("hc0").status == "ok"
    with pytest.raises(so.StatOxideError):
        est_2a.infer("cr0")

    # S6C-F3: G=20 single-cluster treatment D in DmlPlr must reject CR0 (never SE ~ 1e-16)
    n_dml = 160
    cl_dml = np.repeat(np.arange(20, dtype=np.int64), 8)
    X_dml = rng.normal(size=(n_dml, 2))
    d_ind = np.zeros(n_dml)
    d_ind[:4] = 1.0
    y_dml = 1.8 * d_ind + 0.5 * X_dml[:, 0] + rng.normal(0.0, 0.5, size=n_dml)
    s_dml = so.infer.sample_from_ids(np.arange(n_dml, dtype=np.int64), cluster_ids=cl_dml)
    for score in ("partialling_out", "iv_type"):
        est_dml = s_dml.dml_plr(y_dml, d_ind, X_dml, score=score, n_folds=4, seed=42)
        assert est_dml.infer("hc0").status == "ok"
        with pytest.raises(so.StatOxideError):
            est_dml.infer("cr0")

    # S6C-F4: (a) unsupported formula clauses, (b) lossless i64 > 2^53 vs 64-bit IDs,
    #         (c) where + weights/strata slicing parity!
    n_w = 40
    big_base = 1_000_000_000_000_000_000
    uid_w = big_base + np.arange(n_w, dtype=np.int64)
    keep = np.array([i < 30 for i in range(n_w)], dtype=bool)
    firm_w = big_base + (np.arange(n_w, dtype=np.int64) % 6)
    year_w = big_base + 100 + (np.arange(n_w, dtype=np.int64) // 6)
    x1_w = rng.normal(size=n_w)
    x2_w = rng.normal(size=n_w)
    y_w = 1.4 * x1_w - 0.5 * x2_w + rng.normal(0.0, 0.4, size=n_w)
    time_w = rng.uniform(1.0, 12.0, size=n_w)
    ev_w = (rng.uniform(size=n_w) < 0.75)
    weights_full = rng.uniform(0.5, 2.5, size=n_w)
    strata_full = (np.arange(n_w, dtype=np.int64) % 2)
    big_num = (1 << 53) + 1 + np.arange(n_w, dtype=np.int64)
    tbl = {
        "uid": uid_w,
        "keep": keep,
        "firm": firm_w,
        "year": year_w,
        "x1": x1_w,
        "x2": x2_w,
        "y": y_w,
        "time": time_w,
        "event": ev_w,
        "big_num": big_num,
    }
    samp_w = so.infer.sample(tbl, unit="uid")

    # (c) where="keep" + full-length weights/strata MUST slice cleanly and match manual subset!
    est_fe_where = samp_w.fe_ols(
        "y ~ x1 + x2 | firm + year", "x1", where="keep", weights=weights_full
    )
    tbl_sub = {k: v[keep] for k, v in tbl.items()}
    samp_sub = so.infer.sample(tbl_sub, unit="uid")
    est_fe_sub = samp_sub.fe_ols(
        "y ~ x1 + x2 | firm + year", "x1", weights=weights_full[keep]
    )
    assert math.isclose(est_fe_where.value, est_fe_sub.value, rel_tol=1e-13, abs_tol=1e-13)
    assert math.isclose(
        est_fe_where.infer("hc0").std_error,
        est_fe_sub.infer("hc0").std_error,
        rel_tol=1e-13,
        abs_tol=1e-13,
    )

    est_cox_where = samp_w.cox_ph_formula(
        "x1 + x2",
        "time",
        "event",
        "x1",
        where="keep",
        weights=weights_full,
        strata=strata_full,
        tol=1e-13,
    )
    est_cox_sub = samp_sub.cox_ph_formula(
        "x1 + x2",
        "time",
        "event",
        "x1",
        weights=weights_full[keep],
        strata=strata_full[keep],
        tol=1e-13,
    )
    assert math.isclose(est_cox_where.value, est_cox_sub.value, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        est_cox_where.infer("hc0").std_error,
        est_cox_sub.infer("hc0").std_error,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # (a) Unsupported formula clauses rejected loudly
    with pytest.raises(so.StatOxideError):
        samp_w.fe_ols("y ~ x1 + offset(x2) | firm", "x1")
    with pytest.raises(so.StatOxideError):
        samp_w.fe_ols("y ~ x1 | firm | (x2 ~ year)", "x1")
    with pytest.raises(so.StatOxideError):
        samp_w.cox_ph_formula("x1 + offset(x2)", "time", "event", "x1")
    with pytest.raises(so.StatOxideError):
        samp_w.cox_ph_formula("x1 | firm", "time", "event", "x1")
    with pytest.raises(so.StatOxideError):
        samp_w.cox_ph_formula("y ~ x1", "time", "event", "x1")

    # (b) Lossy numeric i64 > 2^53 rejected loudly
    with pytest.raises(so.StatOxideError):
        samp_w.fe_ols("y ~ x1 + big_num | firm", "x1")
    with pytest.raises(so.StatOxideError):
        samp_w.cox_ph_formula("x1 + big_num", "time", "event", "x1")
    with pytest.raises(so.StatOxideError):
        samp_w.cox_ph_formula("x1", "big_num", "event", "x1")
