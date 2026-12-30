use so_core::SoRng;
use so_linalg::{Mat, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_survival::{
    AalenJohansen, CoxConfig, CoxTimeVarying, KaplanMeier, MultiStateCoxConfig, MultiStateEpisode,
    MultiStateModel, RecurrentConfig, RecurrentEventModel, RecurrentMethod,
    TransitionCovariateMode, TransitionGraph, mcf_ghosh_lin, mcf_nelson_aalen,
};

fn mat_to_col_major(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

#[test]
fn multistate_aj_reduces_identically_to_kaplan_meier_and_competing_risks() {
    // 1. 2-state survival (0 -> 1): must match KaplanMeier survival, Greenwood SE, and RMST SE to ~1e-14!
    let durations = [1.0, 2.0, 2.0, 3.5, 4.0, 5.0, 6.0, 7.5, 8.0, 10.0];
    let events = [
        true, true, false, true, true, false, true, true, false, true,
    ];

    let km = KaplanMeier::fit(&durations, &events, None, 0.05).expect("km ok");
    let km_rmst = km.rmst(8.5).expect("km rmst ok");

    let graph2 = TransitionGraph::new(2, &[(0, 1)]).expect("graph2");
    let episodes2: Vec<MultiStateEpisode> = durations
        .iter()
        .zip(events.iter())
        .enumerate()
        .map(|(i, (&t, &ev))| MultiStateEpisode::new(i, 0.0, t, 0, ev.then_some(1)))
        .collect();
    let aj2 = MultiStateModel::fit_aalen_johansen(&episodes2, &graph2, 0.0).expect("aj2 ok");

    for &t in &[0.5, 1.0, 2.0, 3.5, 4.0, 6.0, 7.5, 9.0, 10.0] {
        let p = aj2.transition_prob_at(t);
        let se = aj2.std_error_at(t);
        let s_km = km.survival_at(t);
        assert!(
            (p[(0, 0)] - s_km).abs() < 1e-14,
            "survival mismatch at t={t}"
        );
        assert!((p[(0, 0)] + p[(0, 1)] - 1.0).abs() < 1e-14);
        assert!(
            (se[(0, 0)] * se[(0, 0)] - se[(0, 1)] * se[(0, 1)]).abs() < 1e-14,
            "Greenwood variance symmetry mismatch at t={t}"
        );
        if t < 10.0 {
            assert!((se[(0, 0)] - se[(0, 1)]).abs() < 1e-14);
        } else {
            assert!((se[(0, 0)] - se[(0, 1)]).abs() < 1e-7);
        }
    }
    // Check Greenwood SE directly at every KM event time.
    for (idx, &t) in km.timeline.iter().enumerate() {
        if km.n_events[idx] > 0.0 {
            let se = aj2.std_error_at(t);
            assert!(
                (se[(0, 0)] - km.std_error[idx]).abs() < 1e-13,
                "Greenwood SE mismatch at t={t}: aj={} km={}",
                se[(0, 0)],
                km.std_error[idx]
            );
        }
    }

    let aj2_rmst = aj2.rmst(8.5, 0.05).expect("aj2 rmst ok");
    assert!((aj2_rmst.rmst[(0, 0)] - km_rmst.rmst).abs() < 1e-13);
    assert!(
        (aj2_rmst.std_errors[(0, 0)] - km_rmst.std_error).abs() < 1e-13,
        "RMST SE mismatch: aj={} km={}",
        aj2_rmst.std_errors[(0, 0)],
        km_rmst.std_error
    );
    assert!((aj2_rmst.rmst[(0, 0)] + aj2_rmst.rmst[(0, 1)] - 8.5).abs() < 1e-13);

    // 2. 3-state competing risks (0 -> 1, 0 -> 2): must match AalenJohansen CIF & SE to ~1e-13!
    let cr_times = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 4.0, 5.5, 6.0, 7.0, 8.0, 9.0];
    let cr_types = [1, 2, 0, 1, 2, 1, 2, 0, 1, 2, 0, 1];
    let cif1 = AalenJohansen::fit(&cr_times, &cr_types, 1, 0.05).expect("cif1");
    let cif2 = AalenJohansen::fit(&cr_times, &cr_types, 2, 0.05).expect("cif2");

    let graph_cr = TransitionGraph::competing_risks(2).expect("graph_cr");
    let eps_cr: Vec<MultiStateEpisode> = cr_times
        .iter()
        .zip(cr_types.iter())
        .enumerate()
        .map(|(i, (&t, &ty))| MultiStateEpisode::new(i, 0.0, t, 0, (ty > 0).then_some(ty)))
        .collect();
    let aj_cr = MultiStateModel::fit_aalen_johansen(&eps_cr, &graph_cr, 0.0).expect("aj_cr");

    for (idx, &t) in cif1.timeline.iter().enumerate() {
        let p = aj_cr.transition_prob_at(t);
        let se = aj_cr.std_error_at(t);
        assert!((p[(0, 1)] - cif1.cif[idx]).abs() < 1e-13);
        assert!((p[(0, 2)] - cif2.cif[idx]).abs() < 1e-13);
        assert!((se[(0, 1)] - cif1.std_error[idx]).abs() < 1e-12);
        assert!((se[(0, 2)] - cif2.std_error[idx]).abs() < 1e-12);
    }
}

#[test]
fn multistate_reversible_illness_death_and_cox_shared_vs_specific_catch_331_4() {
    // Reversible 3-state illness-death (0 <-> 1, 0 -> 2, 1 -> 2), with NO observed 1 -> 0 events
    // in the Cox test to explicitly verify catch #331 #4 zero-event transition guard + x_mean centering!
    let graph = TransitionGraph::illness_death(true);
    let mut rng = SoRng::seed(42);
    let mut episodes = Vec::new();
    let mut cov_rows = Vec::new();

    for sid in 0..80 {
        let x0 = rng.standard_normal();
        let x1: f64 = if sid % 2 == 0 { 1.0 } else { -1.0 };
        let t_ill = rng.standard_exponential() / (0.4 + 0.3 * x0).exp();
        let t_die0 = rng.standard_exponential() / (-0.4 + 0.25 * x1).exp();
        let c = 2.0 + 3.0 * rng.next_f64();

        if t_ill < t_die0 && t_ill < c {
            episodes.push(MultiStateEpisode::new(sid, 0.0, t_ill, 0, Some(1)));
            cov_rows.push([x0, x1]);
            // After becoming ill, either die (1 -> 2) or censor; zero 1 -> 0 transitions!
            let dt_die1 = rng.standard_exponential() / (0.2 + 0.4 * x0 - 0.3 * x1).exp();
            if t_ill + dt_die1 < c {
                episodes.push(MultiStateEpisode::new(
                    sid,
                    t_ill,
                    t_ill + dt_die1,
                    1,
                    Some(2),
                ));
            } else {
                episodes.push(MultiStateEpisode::new(sid, t_ill, c, 1, None));
            }
            cov_rows.push([x0, x1]);
        } else if t_die0 < c {
            episodes.push(MultiStateEpisode::new(sid, 0.0, t_die0, 0, Some(2)));
            cov_rows.push([x0, x1]);
        } else {
            episodes.push(MultiStateEpisode::new(sid, 0.0, c, 0, None));
            cov_rows.push([x0, x1]);
        }
    }

    // Non-parametric AJ + state occupation + RMST invariants.
    let aj = MultiStateModel::fit_aalen_johansen(&episodes, &graph, 0.0).expect("aj ok");
    let occ = aj.state_occupation(&[0.8, 0.2, 0.0], 2.5).expect("occ ok");
    let occ_sum: f64 = occ.probs.iter().sum();
    assert!((occ_sum - 1.0).abs() < 1e-12);
    assert!(occ.std_errors.iter().all(|&s| s.is_finite() && s >= 0.0));
    let rmst = aj.rmst(2.5, 0.05).expect("rmst ok");
    for i in 0..3 {
        let row_sum = rmst.rmst[(i, 0)] + rmst.rmst[(i, 1)] + rmst.rmst[(i, 2)];
        assert!((row_sum - 2.5).abs() < 1e-12);
    }

    // Markov Cox: TransitionSpecific and Shared with zero-event transition (1 -> 0).
    let x_mat = Mat::from_fn(cov_rows.len(), 2, |r, c| cov_rows[r][c]);
    let cfg_spec =
        MultiStateCoxConfig::default().with_mode(TransitionCovariateMode::TransitionSpecific);
    let fit_spec = MultiStateModel::fit_cox(&episodes, x_mat.as_ref(), &graph, &cfg_spec)
        .expect("fit_cox TransitionSpecific ok");
    // Transition (1 -> 0) has 0 events -> fit is None, no error!
    let rec_entry = fit_spec
        .transitions
        .iter()
        .find(|e| e.from_state == 1 && e.to_state == 0)
        .expect("1->0 edge present");
    assert_eq!(rec_entry.n_events, 0);
    assert!(rec_entry.fit.is_none());

    let p_spec = fit_spec
        .predict_transition_probs(&[0.5, 1.0], 0.0, 2.0)
        .expect("predict TransitionSpecific ok");
    for i in 0..3 {
        let row_sum = p_spec[(i, 0)] + p_spec[(i, 1)] + p_spec[(i, 2)];
        assert!((row_sum - 1.0).abs() < 1e-12);
        for h in 0..3 {
            assert!((0.0..=1.0).contains(&p_spec[(i, h)]));
        }
    }
    assert_eq!(
        p_spec[(1, 0)],
        0.0,
        "zero-event transition 1->0 must have prob 0"
    );

    let cfg_shared = MultiStateCoxConfig::default().with_mode(TransitionCovariateMode::Shared);
    let fit_shared = MultiStateModel::fit_cox(&episodes, x_mat.as_ref(), &graph, &cfg_shared)
        .expect("fit_cox Shared ok");
    let shared_inner = fit_shared.shared_fit.as_ref().expect("shared_fit present");
    let p_shared_mean = fit_shared
        .predict_transition_probs(&shared_inner.x_mean, 0.0, 2.0)
        .expect("predict Shared at global x_mean ok");
    for i in 0..3 {
        let row_sum = p_shared_mean[(i, 0)] + p_shared_mean[(i, 1)] + p_shared_mean[(i, 2)];
        assert!((row_sum - 1.0).abs() < 1e-12);
    }
    assert_eq!(p_shared_mean[(1, 0)], 0.0);

    // Row-major vs col-major layout parity on fit_cox.
    let row_buf = mat_to_row_major(x_mat.as_ref());
    let col_buf = mat_to_col_major(&x_mat);
    let xr = mat_ref_row_major(&row_buf, x_mat.nrows(), 2).expect("xr");
    let xc = mat_ref_col_major(&col_buf, x_mat.nrows(), 2).expect("xc");
    let f_r = MultiStateModel::fit_cox(&episodes, xr, &graph, &cfg_shared).expect("fr");
    let f_c = MultiStateModel::fit_cox(&episodes, xc, &graph, &cfg_shared).expect("fc");
    let b_r = &f_r.shared_fit.as_ref().expect("s").coefficients;
    let b_c = &f_c.shared_fit.as_ref().expect("s").coefficients;
    for j in 0..2 {
        assert!((b_r[j] - b_c[j]).abs() < 1e-12);
    }
}

#[test]
fn recurrent_event_models_and_mcf_exact_identities() {
    // Simulate recurrent Poisson process with covariate effect beta = [0.6, -0.4].
    let mut rng = SoRng::seed(314);
    let n_subj = 70usize;
    let mut subject_id = Vec::new();
    let mut start = Vec::new();
    let mut stop = Vec::new();
    let mut event = Vec::new();
    let mut x_rows = Vec::new();

    let mut followups = Vec::with_capacity(n_subj);
    let mut terminal_ev = Vec::with_capacity(n_subj);
    let mut rec_lists: Vec<Vec<f64>> = Vec::with_capacity(n_subj);

    for sid in 0..n_subj {
        let x0 = rng.standard_normal();
        let x1 = if sid % 2 == 0 { 1.0 } else { 0.0 };
        let rate = (0.6 * x0 - 0.4 * x1).exp() * 0.45;
        let c_i = 2.0 + 3.0 * rng.next_f64();
        let mut t = 0.0_f64;
        let mut recs = Vec::new();
        while recs.len() < 4 {
            let dt = rng.standard_exponential() / rate;
            if t + dt < c_i {
                subject_id.push(sid);
                start.push(t);
                stop.push(t + dt);
                event.push(true);
                x_rows.push([x0, x1]);
                t += dt;
                recs.push(t);
            } else {
                break;
            }
        }
        subject_id.push(sid);
        start.push(t);
        stop.push(c_i);
        event.push(false);
        x_rows.push([x0, x1]);

        followups.push(c_i);
        terminal_ev.push(false);
        rec_lists.push(recs);
    }

    let x_mat = Mat::from_fn(x_rows.len(), 2, |r, c| x_rows[r][c]);

    // 1. Andersen-Gill matches CoxTimeVarying directly.
    let ag = RecurrentEventModel::fit(
        x_mat.as_ref(),
        &subject_id,
        &start,
        &stop,
        &event,
        &RecurrentConfig::new(RecurrentMethod::AndersenGill),
    )
    .expect("AG ok");
    let direct_ag = CoxTimeVarying::fit(
        x_mat.as_ref(),
        &start,
        &stop,
        &event,
        Some(&subject_id),
        &CoxConfig::default().with_robust(true),
    )
    .expect("direct AG ok");
    for j in 0..2 {
        assert!((ag.coefficients[j] - direct_ag.coefficients[j]).abs() < 1e-13);
        assert!((ag.std_errors[j] - direct_ag.std_errors[j]).abs() < 1e-13);
    }
    assert!(ag.coefficients[0] > 0.2);

    // 2. PWP-TotalTime, PWP-GapTime, and WLW-Marginal (both common and stratum-specific).
    for method in [
        RecurrentMethod::PwpTotalTime,
        RecurrentMethod::PwpGapTime,
        RecurrentMethod::WlwMarginal,
    ] {
        let fit = RecurrentEventModel::fit(
            x_mat.as_ref(),
            &subject_id,
            &start,
            &stop,
            &event,
            &RecurrentConfig::new(method).with_max_order(Some(3)),
        )
        .expect("recurrent method ok");
        assert!(fit.converged);
        assert_eq!(fit.coefficients.len(), 2);
        assert!(fit.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));
        assert!(fit.coefficients[0] > 0.15);
    }

    let wlw_strat = RecurrentEventModel::fit(
        x_mat.as_ref(),
        &subject_id,
        &start,
        &stop,
        &event,
        &RecurrentConfig::new(RecurrentMethod::WlwMarginal)
            .with_max_order(Some(2))
            .with_stratum_specific_coefs(true),
    )
    .expect("WLW stratum-specific ok");
    assert_eq!(wlw_strat.coefficients.len(), 4);
    assert!(
        wlw_strat
            .std_errors
            .iter()
            .all(|&s| s.is_finite() && s > 0.0)
    );

    // 3. MCF Nelson-Aalen vs Ghosh-Lin identity when terminal mortality is zero!
    let na = mcf_nelson_aalen(&subject_id, &start, &stop, &event, 0.05).expect("mcf NA ok");
    let gl_no_death =
        mcf_ghosh_lin(&followups, &terminal_ev, &rec_lists, 0.05).expect("mcf GL no death ok");
    assert_eq!(na.timeline.len(), gl_no_death.timeline.len());
    for k in 0..na.timeline.len() {
        assert!((na.mcf[k] - gl_no_death.mcf[k]).abs() < 1e-12);
        assert!((na.std_error[k] - gl_no_death.std_error[k]).abs() < 1e-12);
        assert!(na.ci_lower[k] <= na.mcf[k] + 1e-12 && na.mcf[k] <= na.ci_upper[k] + 1e-12);
    }

    // 4. Exact Duhamel KM Greenwood identity for Ghosh-Lin when dN^R === dN^D!
    let d_times = [1.0, 1.5, 2.0, 2.0, 3.0, 4.5, 5.0, 6.0, 7.0, 8.5];
    let d_ev = [
        true, false, true, true, false, true, true, false, true, true,
    ];
    let km = KaplanMeier::fit(&d_times, &d_ev, None, 0.05).expect("km ok");
    let rec_as_death: Vec<Vec<f64>> = d_times
        .iter()
        .zip(d_ev.iter())
        .map(|(&t, &ev)| if ev { vec![t] } else { Vec::new() })
        .collect();
    let gl_km = mcf_ghosh_lin(&d_times, &d_ev, &rec_as_death, 0.05).expect("gl km ok");

    for (idx, &t) in gl_km.timeline.iter().enumerate() {
        let s_km = km.survival_at(t);
        let km_pos = km
            .timeline
            .iter()
            .position(|&kt| kt == t)
            .expect("time in km timeline");
        assert!(
            (gl_km.mcf[idx] - (1.0 - s_km)).abs() < 1e-13,
            "GL MCF != 1 - S_KM at t={t}"
        );
        assert!(
            (gl_km.std_error[idx] - km.std_error[km_pos]).abs() < 1e-13,
            "GL SE != KM Greenwood SE at t={t}: gl={} km={}",
            gl_km.std_error[idx],
            km.std_error[km_pos]
        );
    }
}
