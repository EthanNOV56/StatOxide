//! Phase 4B end-to-end composable HAC & Panel Driscoll–Kraay fixtures (H1–H5),
//! Joint Posterior Pairing Identity fixtures (P1 + real `so-bayes::sample_nuts`),
//! and structured machine-readable `EvidenceReport` JSON round-trip fixtures (E1).
//!
//! Uses the public `statoxide` umbrella facade (`statoxide::prelude::*`) to verify:
//! - H1: Fixed-lag & fixed-bandwidth OLS HAC vs pinned `statsmodels 0.15.0` & R `sandwich 3.1.3` (`< 1e-13`),
//!   including `OlsStage::infer_contrasts` / `LogitStage::infer_contrasts` and `compute_sandwich_vcov` QS parity.
//! - H2: Scale-invariant 1D `AutoAndrews1991` & `AutoNeweyWest1994` across `1e-200..1e200` (`< 1e-12`).
//! - H3: 2-stage generated-regressor pullback + subgroup (`where`) asymmetric cross-equation ratio matching
//!   full $2 \times 2$ asymmetric stacked HAC (`< 1e-14`) + 0-ULP scrambled root `Sample` invariance.
//! - H4: Subgroup (`where`) calendar zero-padding exactness vs row-compaction corruption (`< 1e-15`).
//! - H5: Panel duplicate-timestamp rejection in 1D `Hac`, `DriscollKraay(0) == CR0(time)` (`< 1e-15`),
//!   panel `DriscollKraay(3)` parity, `Explanation` audit checks, and all explicit failure contracts.
//! - P1: Correlated `(C=4, D=500)` joint posterior pairing (`PosteriorDrawPlan` + `PosteriorEstimate`),
//!   exact 1D chain-diagnostic parity with `so-bayes::diagnostics`, skewed HDI < ETI width, separate
//!   `seed=42` rejection, zero-draw & Cauchy-tail `UnstableDenominator` guards, plus real `sample_nuts`
//!   end-to-end pairing & `serde_json` deserialization fresh-plan isolation.
//! - E1: `EvidenceReport` `serde_json` round-trips across `FirstOrderAsymptotic`, `ResamplingBootstrap`,
//!   and `BayesianPosterior`, strict `verified_checks` vs `unverified_assumptions` disjointness,
//!   and zero raw unit-ID / contribution / replicate / draw leakage.

#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every umbrella dependency directly"
)]

#[cfg(all(
    feature = "infer",
    feature = "stats",
    feature = "reg",
    feature = "linalg",
    feature = "bayes"
))]
mod phase4b {
    use std::collections::HashSet;
    use std::sync::Arc;

    use statoxide::prelude::*;

    const X1: [f64; 60] = [
        0.000_000_000_000_000_00e0,
        4.894_443_407_920_413e-1,
        3.996_745_111_471_793e-1,
        8.352_033_104_091_542e-1,
        9.336_723_746_395_863e-1,
        1.152_568_617_498_363_2e0,
        1.665_602_772_006_856_5e0,
        1.376_547_873_092_803_8e-2,
        5.932_910_920_924_429e-1,
        9.944_708_386_949_577e-1,
        -1.003_172_328_128_267e0,
        -5.853_336_651_551_911e-1,
        -2.184_498_717_266_461_5e-1,
        9.544_689_512_874_147e-2,
        -3.115_688_538_791_722_7e-1,
        -1.440_552_839_588_107_3e0,
        -9.986_983_628_548_763e-1,
        1.452_215_650_335_761_3e0,
        1.028_153_425_805_856e0,
        9.725_389_843_957_498e-1,
        1.274_467_897_601_653_2e0,
        1.020_168_468_647_557_6e0,
        8.540_663_524_148_487e-1,
        2.471_431_939_555_823_7e-1,
        -9.713_827_753_443_968e-2,
        -3.934_751_463_951_168e-2,
        1.204_161_875_746_650_6e0,
        -6.931_703_444_145_81e-1,
        -7.917_699_967_255_42e-2,
        -1.509_991_061_510_227_2e0,
        -8.141_914_489_328_228e-1,
        3.100_893_055_947_939_7e-2,
        -2.404_433_135_947_367e-2,
        3.815_840_398_757_742e-1,
        8.183_818_182_200_967e-1,
        -1.814_542_136_235_344_7e0,
        -3.049_832_769_386_027e-1,
        5.976_297_790_440_266e-2,
        1.869_336_899_022_312_7e0,
        3.761_273_358_063_166_3e-1,
        8.903_793_908_433_209e-1,
        -2.570_601_295_397_796_4e-1,
        8.271_758_061_244_178e-2,
        1.357_884_171_556_194e0,
        1.677_066_194_071_538_3e0,
        1.020_910_750_254_918_6e-1,
        1.823_100_155_629_732_6e0,
        -1.292_273_438_081_612_6e-1,
        -1.897_214_648_400_693_5e0,
        -1.934_353_382_361_524_4e0,
        -2.236_978_718_781_494_5e0,
        -1.191_692_977_739_508_7e0,
        -1.393_082_558_051_179_6e-1,
        -7.876_308_524_591_71e-2,
        -2.606_705_956_396_384e-1,
        2.923_098_406_957_568_3e-1,
        1.112_997_461_698_138e0,
        -1.368_861_958_758_406,
        -2.348_728_758_596_692e-1,
        -1.455_805_314_490_796_5e-1,
    ];

    const Z_INST: [f64; 60] = [
        0.000_000_000_000_000_00e0,
        -3.651_112_524_211_320_7e-1,
        -5.916_661_764_419_733e-1,
        2.360_063_870_699_016_2e0,
        1.037_036_450_929_714_5e0,
        -1.748_701_734_230_279e-1,
        1.141_973_414_125_811_4e-1,
        1.731_029_729_405_136_7e0,
        1.459_779_859_368_37e0,
        -1.731_713_417_315_136e-1,
        1.777_610_194_099_696_5e0,
        7.854_219_633_585_992e-1,
        8.078_617_301_819_846e-1,
        -6.114_480_440_905_49e-2,
        1.407_159_502_174_324_7e-1,
        -2.567_255_048_621_302_5e-1,
        -1.938_783_532_861_347_9e-1,
        -1.698_805_151_823_156e-1,
        -2.244_305_333_105_871_6e-1,
        -2.452_852_558_569_598_7e-1,
        4.257_501_275_067_934e-1,
        4.351_129_559_824_153e-1,
        6.694_575_093_055_803e-1,
        -5.253_313_099_731_546e-1,
        5.172_736_198_632_26e-1,
        -9.332_931_929_351_909e-1,
        -1.250_688_763_450_394_5e0,
        -1.588_520_791_764_460_2e0,
        -1.927_908_118_018_103_7e0,
        -1.943_645_495_409_681_4e0,
        -9.681_436_777_173_38e-1,
        -1.492_857_270_146_486e-1,
        -1.724_644_246_217_245e-1,
        -9.989_408_608_041_87e-1,
        4.190_364_618_608_801_7e-1,
        -1.734_206_538_074_08e-1,
        -8.870_876_641_823_755e-1,
        -3.818_736_103_745_109e-1,
        4.078_695_291_663_717_6e-1,
        -7.350_232_741_989_204e-1,
        -1.694_110_407_692_082e0,
        -1.099_550_879_450_846_4e0,
        -9.630_341_452_757_787e-1,
        -1.733_537_675_013_151_3e0,
        -1.644_704_283_194_528e-1,
        1.541_655_105_364_008_6e0,
        1.711_572_895_431_416_9e0,
        2.415_605_701_506_416_7e0,
        9.590_880_087_746_486e-1,
        1.711_095_110_285_787e0,
        6.532_843_467_727_244e-1,
        1.916_451_157_259_294_8e0,
        -4.545_526_516_650_344_5e-2,
        9.069_830_635_101_719e-1,
        -2.639_546_502_624_339e-1,
        -1.332_222_077_869_598_1e0,
        5.638_969_397_354_556e-1,
        -4.301_701_311_581_424e-1,
        8.402_269_912_841_789e-1,
        4.863_228_115_922_318_4e-1,
    ];

    const U1: [f64; 60] = [
        0.000_000_000_000_000_00e0,
        8.871_123_002_069_731e-1,
        1.478_386_228_824_108e0,
        1.311_755_671_733_500_2e0,
        -1.016_428_773_405_389e-1,
        -8.909_624_746_469_358e-2,
        -7.895_108_057_420_244e-1,
        -5.904_640_389_025_139e-1,
        -7.443_916_758_311_897e-2,
        1.457_062_031_898_923_4e0,
        1.562_959_730_333_590_7e0,
        2.128_319_866_961_655_7e0,
        4.843_051_692_747_449e-1,
        -3.550_939_732_106_133e-1,
        -5.600_452_347_632_89e-1,
        -1.327_059_544_068_950_6e-1,
        -3.897_749_196_001_738_5e-1,
        6.472_879_079_211_518e-1,
        2.968_340_448_580_328e-1,
        2.275_002_200_933_064_5e-1,
        1.312_857_919_352_765_6e0,
        1.593_009_661_756_618_3e0,
        2.874_043_594_227_967_4e-1,
        1.502_913_512_971_034e0,
        -3.361_763_836_973_115e-1,
        -1.134_414_592_051_877_3e0,
        -9.567_034_084_734_84e-1,
        7.873_846_258_461_792e-1,
        4.930_461_417_887_2e-1,
        1.593_590_788_562_899_7e0,
        1.744_912_362_426_732e0,
        3.202_746_733_285_146_7e0,
        1.752_049_372_948_608_9e0,
        2.058_250_894_330_656e0,
        2.338_134_089_172_705e0,
        1.834_288_833_363_670_7e0,
        -3.366_161_170_587_884_7e-1,
        -2.598_157_980_313_182_7e-1,
        -1.952_509_376_679_310_6e-1,
        -9.463_496_864_529_088e-1,
        -5.876_793_930_313_636e-1,
        4.850_761_995_014_473e-1,
        1.860_756_533_825_641_3e0,
        1.779_695_308_253_503_4e0,
        -3.643_248_249_916_844e-1,
        5.061_414_296_427_397e-1,
        -9.706_181_666_418_507e-1,
        -5.953_638_003_241_479e-1,
        -1.988_786_082_179_012_2e0,
        -4.721_514_149_127_430_4e-1,
        -1.498_177_800_238_828_6e0,
        -1.259_846_154_292_413_5e0,
        -7.498_447_725_812_689e-1,
        -1.934_762_010_890_750_4e0,
        -1.262_087_257_271_140_1e0,
        -8.432_756_480_330_653e-1,
        -1.046_998_604_195_467_8e0,
        1.795_041_960_241_594_6e0,
        -6.865_461_925_741_552e-1,
        -3.895_686_518_354_437e-1,
    ];

    const U2: [f64; 60] = [
        0.000_000_000_000_000_00e0,
        -1.944_842_811_149_167_5e-1,
        -2.856_959_611_830_848e-1,
        1.376_788_461_233_148e0,
        1.121_166_611_458_737e0,
        1.383_901_544_154_342_3e-2,
        -7.203_950_790_604_498e-2,
        -1.533_638_289_682_366_8e0,
        -1.868_856_591_377_787_3e0,
        -7.123_468_993_597_717e-1,
        1.205_359_991_549_468e0,
        1.183_791_724_021_123_5e0,
        2.161_590_933_003_081_4e0,
        1.738_253_128_602_355e0,
        1.269_400_387_518_210_7e0,
        2.430_294_038_901_958_7e-1,
        -9.801_048_417_033_811e-1,
        -1.291_875_627_112_507_6e-1,
        1.746_132_756_625_872_2e-1,
        9.356_585_338_208_583e-1,
        5.227_625_874_058_135e-1,
        1.217_370_200_649_361_4e0,
        2.041_805_069_020_76e0,
        6.294_668_980_126_686e-1,
        1.224_254_646_422_198_4e0,
        -1.206_493_967_323_070_1e-1,
        -1.285_311_237_672_825_5e0,
        -9.816_252_224_926_828e-1,
        -2.615_221_455_164_092e-1,
        -8.081_031_434_227_647e-1,
        9.441_194_807_995_08e-1,
        1.644_986_052_967_078_1e0,
        2.525_463_322_351_203e0,
        1.776_526_643_835_190_5e0,
        2.075_139_721_651_154e0,
        3.426_528_002_770_237e0,
        2.896_653_702_114_935e0,
        1.936_527_743_128_809e0,
        6.353_773_405_199_309e-1,
        -6.652_164_925_026_385e-1,
        -1.084_867_758_684_727e0,
        -1.330_867_492_804_797_9e0,
        3.280_102_327_323_67e-1,
        1.844_193_594_603_458e0,
        1.638_920_090_479_603_7e0,
        -3.396_844_164_003_861e-1,
        2.637_185_144_670_528_6e-2,
        -9.028_050_731_399_189e-1,
        -2.315_477_346_577_528e-1,
        -8.593_803_063_189_55e-1,
        2.808_485_660_479_475e-1,
        -9.752_935_298_034_161e-1,
        -1.921_112_695_048_004_2e0,
        -1.931_313_996_503_513e0,
        -1.916_780_243_701_725_2e0,
        -1.306_001_607_632_004_5e0,
        -1.816_204_784_056_156_4e0,
        -1.214_270_261_279_709_2e0,
        1.154_874_063_249_672_8e0,
        4.603_478_152_037_765_5e-3,
    ];

    fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
        assert!(
            got.is_finite() && expected.is_finite(),
            "{ctx}: non-finite comparison got={got}, expected={expected}"
        );
        let diff = (got - expected).abs();
        assert!(
            diff <= tol,
            "{ctx}: got={got:.16e}, expected={expected:.16e}, |diff|={diff:.3e} > tol={tol:.3e}"
        );
    }

    fn make_ts_sample_60() -> SoResult<Sample> {
        let ids: Vec<i64> = (100..160).collect();
        let ts: Vec<i64> = (0..60).map(|t| 1000 + 7 * t).collect();
        Sample::new(&ids, None)?.with_time_axis(&ts)
    }

    #[test]
    fn h1_fixed_lag_and_fixed_bw_ols_hac_parity_statsmodels_r_sandwich_and_stages() {
        let sample = make_ts_sample_60().expect("ts sample");
        let rows = sample.rows();
        let x_mat = Mat::from_fn(60, 2, |t, j| if j == 0 { 1.0 } else { X1[t] });
        let y_ols: Vec<f64> = (0..60).map(|t| 2.0 + 1.5 * X1[t] + U1[t]).collect();

        let est_b1 = OlsModel::estimate(&rows, x_mat.as_ref(), &y_ols, 1).expect("est");

        // 1. Bartlett(L=4): matches statsmodels 0.15.0 & R sandwich::NeweyWest(lag=4, prewhite=F, adjust=F) < 1e-13.
        let req_b4 = InferenceRequest::new(InferenceVcov::Hac(HacSpec::newey_west(4)));
        let inf_b4 = est_b1.infer(&req_b4).expect("bartlett 4");
        assert_eq!(inf_b4.status, InferenceStatus::Ok);
        assert_close(
            inf_b4.std_error.expect("se"),
            2.087_877_801_554_810_5e-1,
            1e-13,
            "H1 Bartlett(L=4)",
        );

        // 2. Parzen(bw=5.0): matches R sandwich::kernHAC(kernel="Parzen", bw=5, prewhite=F, adjust=F) < 1e-13.
        let req_p5 = InferenceRequest::new(InferenceVcov::Hac(HacSpec::with_bandwidth(
            HacKernel::Parzen,
            5.0,
        )));
        let inf_p5 = est_b1.infer(&req_p5).expect("parzen bw 5");
        assert_close(
            inf_p5.std_error.expect("se"),
            2.062_972_223_486_2e-1,
            1e-13,
            "H1 Parzen(bw=5)",
        );

        // 3. QuadraticSpectral(bw=4.0) & FixedLags(4): both sum full 1..=59 lags, matching R kernHAC(bw=4) < 1e-13.
        let req_qs_bw4 = InferenceRequest::new(InferenceVcov::Hac(HacSpec::with_bandwidth(
            HacKernel::QuadraticSpectral,
            4.0,
        )));
        let req_qs_l4 = InferenceRequest::new(InferenceVcov::Hac(HacSpec {
            kernel: HacKernel::QuadraticSpectral,
            bandwidth: HacBandwidth::FixedLags(4),
        }));
        let se_qs_bw4 = est_b1
            .infer(&req_qs_bw4)
            .expect("qs bw 4")
            .std_error
            .expect("se");
        let se_qs_l4 = est_b1
            .infer(&req_qs_l4)
            .expect("qs l 4")
            .std_error
            .expect("se");
        assert_close(se_qs_bw4, 2.163_008_355_324_203_8e-1, 1e-13, "H1 QS(bw=4)");
        assert_eq!(se_qs_bw4.to_bits(), se_qs_l4.to_bits());

        // Verify so-reg compute_sandwich_vcov Bug HAC-1 fix matches R kernHAC QS(bw=4) to < 1e-13!
        let fit = OlsModel::fit(x_mat.as_ref(), &y_ols, None).expect("fit");
        let scores = Mat::from_fn(60, 2, |t, j| x_mat[(t, j)] * fit.residuals[t]);
        let bread = ColPivQrSolver::factor(x_mat.as_ref(), None)
            .expect("qr")
            .xtx_pinv()
            .expect("pinv");
        let vcov_qs = compute_sandwich_vcov(
            bread.as_ref(),
            scores.as_ref(),
            &VcovRequest::new(
                VcovKind::HAC {
                    kernel: HacKernel::QuadraticSpectral,
                    lags: Some(4),
                    small_sample_correction: false,
                },
                fit.df_resid,
            ),
        )
        .expect("vcov qs");
        assert_close(
            vcov_qs[(1, 1)].sqrt(),
            2.163_008_355_324_203_8e-1,
            1e-13,
            "H1 so-reg Bug HAC-1 QS(lags=4) vs R kernHAC",
        );

        // 4. OlsStage::infer_contrasts / infer_coefs routing matches Estimate::infer bit-for-bit!
        let stage = OlsModel::fit_stage(&rows, x_mat.as_ref(), &y_ols, "ols_stage").expect("stage");
        let stage_infs = stage.infer_coefs(&req_b4).expect("stage infer_coefs");
        assert_eq!(stage_infs.len(), 2);
        assert_eq!(
            stage_infs[1].std_error.expect("stage se").to_bits(),
            inf_b4.std_error.expect("est se").to_bits()
        );
        // Empty contrast matrix still validates TimeAxis / HAC design cleanly.
        let empty_c = Mat::<f64>::zeros(2, 0);
        assert!(
            stage
                .infer_contrasts(empty_c.as_ref(), &req_b4)
                .expect("empty contrasts")
                .is_empty()
        );

        // 5. LogitStage::infer_coefs HAC routing matches LogitStage::estimate_coef(j).infer(req) bit-for-bit!
        let y_bin: Vec<f64> = (0..60)
            .map(|t| {
                if 0.5 * X1[t] + 0.4 * U1[t] > 0.0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let logit_stage = LogitModel::fit_stage(&rows, x_mat.as_ref(), &y_bin, "logit_stage")
            .expect("logit stage");
        let logit_infs = logit_stage.infer_coefs(&req_b4).expect("logit infer_coefs");
        let logit_b1_inf = logit_stage
            .estimate_coef(1)
            .expect("logit b1")
            .infer(&req_b4)
            .expect("logit b1 hac");
        assert_eq!(
            logit_infs[1].std_error.expect("se").to_bits(),
            logit_b1_inf.std_error.expect("se").to_bits()
        );
    }

    #[test]
    fn h2_scale_invariant_auto_andrews_and_nw94_across_binary64_range() {
        let sample = make_ts_sample_60().expect("ts sample");
        let rows = sample.rows();
        let x_mat = Mat::from_fn(60, 2, |t, j| if j == 0 { 1.0 } else { X1[t] });
        let y_ols: Vec<f64> = (0..60).map(|t| 2.0 + 1.5 * X1[t] + U1[t]).collect();
        let est_b1 = OlsModel::estimate(&rows, x_mat.as_ref(), &y_ols, 1).expect("est");

        // Pinned R sandwich::bwAndrews & bwNeweyWest 1D oracle values (< 1e-12).
        let expected_auto = [
            (
                HacSpec::andrews(HacKernel::Bartlett),
                1.979_856_864_205_146_5e-1,
                "H2 AutoAndrews1991 Bartlett",
            ),
            (
                HacSpec::andrews(HacKernel::Parzen),
                2.092_618_821_570_123_6e-1,
                "H2 AutoAndrews1991 Parzen",
            ),
            (
                HacSpec::andrews(HacKernel::QuadraticSpectral),
                2.081_875_067_029_790_3e-1,
                "H2 AutoAndrews1991 QS",
            ),
            (
                HacSpec::newey_west_auto(),
                2.069_952_839_504_249e-1,
                "H2 AutoNeweyWest1994 Bartlett",
            ),
            (
                HacSpec {
                    kernel: HacKernel::Parzen,
                    bandwidth: HacBandwidth::AutoNeweyWest1994,
                },
                2.130_633_768_737_048_3e-1,
                "H2 AutoNeweyWest1994 Parzen",
            ),
            (
                HacSpec {
                    kernel: HacKernel::QuadraticSpectral,
                    bandwidth: HacBandwidth::AutoNeweyWest1994,
                },
                2.110_485_438_338_545_7e-1,
                "H2 AutoNeweyWest1994 QS",
            ),
        ];

        for (spec, exp_se, label) in expected_auto {
            let req = InferenceRequest::new(InferenceVcov::Hac(spec));
            let se = est_b1.infer(&req).expect(label).std_error.expect("se");
            assert_close(se, exp_se, 1e-12, label);

            // Scale equivariance across 1e-200 .. 1e200.
            for scale in [1e-200_f64, 1e-15, 1e15, 1e200] {
                let scaled_est = est_b1.try_mul_const(scale).expect("scale");
                let se_sc = scaled_est
                    .infer(&req)
                    .expect("scaled hac")
                    .std_error
                    .expect("se");
                assert_close(
                    se_sc / scale,
                    exp_se,
                    1e-12 * exp_se,
                    &format!("{label} scale={scale:e}"),
                );
            }
        }

        // Subnormal contributions (`1e-315`) also stay finite and scale-equivariant!
        let base_c: Vec<f64> = U1.iter().map(|&u| if u == 0.0 { 0.1 } else { u }).collect();
        let est_norm_c = Estimate::from_contributions(&rows, 0.0, &base_c, "base").expect("base");
        let req_qs = InferenceRequest::new(InferenceVcov::Hac(HacSpec::andrews(
            HacKernel::QuadraticSpectral,
        )));
        let se_norm_c = est_norm_c
            .infer(&req_qs)
            .expect("norm qs")
            .std_error
            .expect("se");
        let sub_scale = 1.0e-315_f64;
        let sub_contribs: Vec<f64> = base_c.iter().map(|&c| c * sub_scale).collect();
        let est_sub =
            Estimate::from_contributions(&rows, 0.0, &sub_contribs, "subnormal").expect("sub est");
        let se_sub = est_sub
            .infer(&req_qs)
            .expect("subnormal qs")
            .std_error
            .expect("se");
        assert!(se_sub.is_finite() && se_sub > 0.0);
        assert_close(
            se_sub / sub_scale,
            se_norm_c,
            1e-5 * se_norm_c,
            "H2 subnormal QS",
        );
    }

    #[test]
    fn h3_two_stage_pullback_subgroup_asymmetric_ratio_and_zero_ulp_row_permutation() {
        let sample = make_ts_sample_60().expect("ts sample");
        let rows = sample.rows();

        // Stage 1: w_stage1 = 1 + 1.2 * z_inst + u1  ->  hat_w = stage1.predict(&rows, x1_mat)
        let x1_mat = Mat::from_fn(60, 2, |t, j| if j == 0 { 1.0 } else { Z_INST[t] });
        let w_stage1: Vec<f64> = (0..60).map(|t| 1.0 + 1.2 * Z_INST[t] + U1[t]).collect();
        let stage1 =
            OlsModel::fit_stage(&rows, x1_mat.as_ref(), &w_stage1, "stage1").expect("stage1");
        let hat_w = stage1.predict(&rows, x1_mat.as_ref()).expect("predict");

        // Stage 2: y2 = 0.5 + 0.9 * hat_w - 0.4 * x1 + u2 (asymmetric cross-lags via u2_t <- 0.8 * u1_{t-1})
        let ones = vec![1.0_f64; 60];
        let y2: Vec<f64> = (0..60)
            .map(|t| 0.5 + 0.9 * hat_w.values()[t] - 0.4 * X1[t] + U2[t])
            .collect();
        let est_stage2 = OlsModel::estimate_columns(
            &rows,
            &[
                DesignColumn::Fixed(&ones),
                DesignColumn::Generated(&hat_w),
                DesignColumn::Fixed(&X1),
            ],
            &y2,
            1,
            "stage2:alpha1",
        )
        .expect("stage2 alpha1");

        // Subgroup (`where`) mean on non-contiguous calendar dates where z_inst > -0.2 (|S| = 37).
        let sub_mask: Vec<bool> = Z_INST.iter().map(|&z| z > -0.2).collect();
        let sub_rows = rows.filter(&sub_mask).expect("sub_rows");
        assert_eq!(sub_rows.len(), 37);
        let sub_vals: Vec<f64> = (0..60)
            .filter(|&t| sub_mask[t])
            .map(|t| 4.0 + w_stage1[t])
            .collect();
        let est_sub = mean_estimate(&sub_rows, &sub_vals).expect("sub mean");

        let est_ratio = est_stage2.try_div(&est_sub).expect("paired ratio");
        let req = InferenceRequest::new(InferenceVcov::Hac(HacSpec::newey_west(5)));
        let inf_ratio = est_ratio.infer(&req).expect("ratio hac");
        let se_1d = inf_ratio.std_error.expect("se");

        // Independent 2x2 asymmetric stacked M-estimation HAC sandwich computed from first principles:
        // Omega = Gamma_0 + sum_{l=1}^5 (1 - l/6) * (Gamma_l + Gamma_l^T)
        let fit1 = OlsModel::fit(x1_mat.as_ref(), &w_stage1, None).expect("fit1");
        let x2_mat = Mat::from_fn(60, 3, |t, j| match j {
            0 => 1.0,
            1 => hat_w.values()[t],
            _ => X1[t],
        });
        let fit2 = OlsModel::fit(x2_mat.as_ref(), &y2, None).expect("fit2");
        let x1tx1_inv = ColPivQrSolver::factor(x1_mat.as_ref(), None)
            .expect("qr1")
            .xtx_pinv()
            .expect("inv1");
        let x2tx2_inv = ColPivQrSolver::factor(x2_mat.as_ref(), None)
            .expect("qr2")
            .xtx_pinv()
            .expect("inv2");

        let z2: Vec<f64> = (0..60)
            .map(|t| {
                (0..3)
                    .map(|j| x2_mat[(t, j)] * x2tx2_inv[(j, 1)])
                    .sum::<f64>()
            })
            .collect();
        let mut adj_g = [0.0_f64; 2];
        for t in 0..60 {
            for (j, slot) in adj_g.iter_mut().enumerate() {
                *slot += -fit2.coefficients[1] * x1_mat[(t, j)] * z2[t];
            }
        }
        let mut x1_inv_adj = [0.0_f64; 2];
        for (j, slot) in x1_inv_adj.iter_mut().enumerate() {
            *slot = (0..2).map(|k| x1tx1_inv[(j, k)] * adj_g[k]).sum();
        }
        let c1: Vec<f64> = (0..60)
            .map(|t| {
                let direct = z2[t] * fit2.residuals[t];
                let pullback = (x1_mat[(t, 0)] * x1_inv_adj[0] + x1_mat[(t, 1)] * x1_inv_adj[1])
                    * fit1.residuals[t];
                direct + pullback
            })
            .collect();
        let sub_mean_val = statoxide::stats::mean(&sub_vals).expect("sub mean val");
        let c2: Vec<f64> = (0..60)
            .map(|t| {
                if sub_mask[t] {
                    (4.0 + w_stage1[t] - sub_mean_val) / 37.0
                } else {
                    0.0
                }
            })
            .collect();

        let mut omega = [[0.0_f64; 2]; 2];
        for t in 0..60 {
            omega[0][0] += c1[t] * c1[t];
            omega[0][1] += c1[t] * c2[t];
            omega[1][0] += c2[t] * c1[t];
            omega[1][1] += c2[t] * c2[t];
        }
        let mut saw_asymmetry = false;
        for lag in 1..=5 {
            let w = 1.0 - (lag as f64) / 6.0;
            let mut g00 = 0.0_f64;
            let mut g01 = 0.0_f64;
            let mut g10 = 0.0_f64;
            let mut g11 = 0.0_f64;
            for t in lag..60 {
                g00 += c1[t] * c1[t - lag];
                g01 += c1[t] * c2[t - lag];
                g10 += c2[t] * c1[t - lag];
                g11 += c2[t] * c2[t - lag];
            }
            if (g01 - g10).abs() > 1e-4 {
                saw_asymmetry = true;
            }
            omega[0][0] += w * (g00 + g00);
            omega[0][1] += w * (g01 + g10);
            omega[1][0] += w * (g10 + g01);
            omega[1][1] += w * (g11 + g11);
        }
        assert!(
            saw_asymmetry,
            "H3 must exercise asymmetric cross-lag Gamma_l"
        );

        let j0 = 1.0 / sub_mean_val;
        let j1 = -fit2.coefficients[1] / (sub_mean_val * sub_mean_val);
        let var_2x2 = j0 * j0 * omega[0][0] + 2.0 * j0 * j1 * omega[0][1] + j1 * j1 * omega[1][1];
        let se_2x2 = var_2x2.sqrt();

        assert_close(se_1d, se_2x2, 1e-14, "H3 1D vs 2x2 asymmetric stacked HAC");
        assert_close(
            se_1d,
            0.029_403_904_109_355,
            1e-13,
            "H3 pinned phase4b_probe oracle",
        );

        // 0-ULP invariance to scrambled root Sample order!
        let c_ratio_exact: Vec<f64> = (0..60).map(|t| j0 * c1[t] + j1 * c2[t]).collect();
        let est_ratio_direct =
            Estimate::from_contributions(&rows, est_ratio.value(), &c_ratio_exact, "ratio_direct")
                .expect("ratio direct");
        let se_direct = est_ratio_direct
            .infer(&req)
            .expect("direct hac")
            .std_error
            .expect("se");
        let mut perm: Vec<usize> = (0..60).collect();
        let mut rng = SoRng::seed(9_876);
        rng.shuffle(&mut perm);
        let shuf_ids: Vec<i64> = perm.iter().map(|&t| 100 + t as i64).collect();
        let shuf_ts: Vec<i64> = perm.iter().map(|&t| 1000 + 7 * (t as i64)).collect();
        let shuf_sample = Sample::new(&shuf_ids, None)
            .expect("shuf sample")
            .with_time_axis(&shuf_ts)
            .expect("shuf ts");
        let shuf_c: Vec<f64> = perm.iter().map(|&t| c_ratio_exact[t]).collect();
        let est_shuf =
            Estimate::from_contributions(&shuf_sample.rows(), est_ratio.value(), &shuf_c, "shuf")
                .expect("shuf est");
        let se_shuf = est_shuf
            .infer(&req)
            .expect("shuf hac")
            .std_error
            .expect("se");
        assert_eq!(se_shuf.to_bits(), se_direct.to_bits());

        // End-to-end scrambled 2-stage pipeline also agrees to < 1e-14!
        let shuf_rows = shuf_sample.rows();
        let shuf_x1 = Mat::from_fn(60, 2, |r, j| if j == 0 { 1.0 } else { Z_INST[perm[r]] });
        let shuf_w1: Vec<f64> = perm.iter().map(|&t| w_stage1[t]).collect();
        let shuf_s1 = OlsModel::fit_stage(&shuf_rows, shuf_x1.as_ref(), &shuf_w1, "s1_shuf")
            .expect("s1 shuf");
        let shuf_hat_w = shuf_s1
            .predict(&shuf_rows, shuf_x1.as_ref())
            .expect("pred shuf");
        let shuf_x1_col: Vec<f64> = perm.iter().map(|&t| X1[t]).collect();
        let shuf_y2: Vec<f64> = perm.iter().map(|&t| y2[t]).collect();
        let shuf_s2 = OlsModel::estimate_columns(
            &shuf_rows,
            &[
                DesignColumn::Fixed(&ones),
                DesignColumn::Generated(&shuf_hat_w),
                DesignColumn::Fixed(&shuf_x1_col),
            ],
            &shuf_y2,
            1,
            "s2_shuf",
        )
        .expect("s2 shuf");
        let shuf_sub_mask: Vec<bool> = perm.iter().map(|&t| sub_mask[t]).collect();
        let shuf_sub_rows = shuf_rows.filter(&shuf_sub_mask).expect("shuf sub rows");
        let shuf_sub_vals: Vec<f64> = perm
            .iter()
            .copied()
            .filter(|&t| sub_mask[t])
            .map(|t| 4.0 + w_stage1[t])
            .collect();
        let shuf_sub_est = mean_estimate(&shuf_sub_rows, &shuf_sub_vals).expect("shuf sub mean");
        let shuf_ratio_se = shuf_s2
            .try_div(&shuf_sub_est)
            .expect("shuf ratio")
            .infer(&req)
            .expect("shuf ratio hac")
            .std_error
            .expect("se");
        assert_close(shuf_ratio_se, se_1d, 1e-14, "H3 scrambled full pipeline");
    }

    #[test]
    fn h4_subgroup_calendar_zero_padding_matches_hc0_whereas_compaction_corrupts() {
        let sample = make_ts_sample_60().expect("ts sample");
        let rows = sample.rows();
        let mask_every5: Vec<bool> = (0..60).map(|t| t % 5 == 0).collect();
        let sub_rows = rows.filter(&mask_every5).expect("every5 rows");
        assert_eq!(sub_rows.len(), 12);

        let y_every5: Vec<f64> = (0..60)
            .filter(|&t| t % 5 == 0)
            .map(|t| 3.0 + U1[t])
            .collect();
        let est_every5 = mean_estimate(&sub_rows, &y_every5).expect("every5 mean");

        let se_hc0 = est_every5
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .expect("hc0")
            .std_error
            .expect("se");
        let se_hac3 = est_every5
            .infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::newey_west(3),
            )))
            .expect("hac 3")
            .std_error
            .expect("se");

        // Every pair of active dates is >= 5 > 3 periods apart -> Bartlett(L=3) weight == 0 -> exact HC0!
        assert_close(se_hac3, se_hc0, 1e-15, "H4 calendar zero-pad vs HC0");
        assert_close(se_hac3, 0.321_117_248_964_856, 1e-6, "H4 pinned SE");

        // Demonstrate that naive row-compaction fabricates false lags and corrupts SE by > 5%.
        let comp_ids: Vec<i64> = (0..12).collect();
        let comp_sample = Sample::new(&comp_ids, None)
            .expect("comp sample")
            .with_time_axis(&comp_ids)
            .expect("comp ts");
        let est_comp = mean_estimate(&comp_sample.rows(), &y_every5).expect("comp mean");
        let se_comp = est_comp
            .infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::newey_west(3),
            )))
            .expect("comp hac")
            .std_error
            .expect("se");
        assert!(
            (se_comp - se_hc0).abs() > 0.05 * se_hc0,
            "compacted SE {se_comp:.6} should visibly diverge from exact zero-padded SE {se_hc0:.6}"
        );
    }

    #[test]
    fn h5_panel_driscoll_kraay_duplicate_rejection_cr0_parity_and_adversarial_contracts() {
        // 1. Panel: 8 firms x 25 quarters (N = 200, T = 25), with cluster_ids == timestamps for CR0 parity!
        let n_firms = 8usize;
        let t_pan = 25usize;
        let n_tot = n_firms * t_pan;
        let ids: Vec<i64> = (0..n_tot as i64).collect();
        let pan_ts: Vec<i64> = (0..n_tot).map(|i| 2000 + (i % t_pan) as i64).collect();
        let pan_sample = Sample::new(&ids, Some(&pan_ts))
            .expect("panel sample")
            .with_time_axis(&pan_ts)
            .expect("panel time axis");

        let mut rng = SoRng::seed(202_625);
        let raw_c: Vec<f64> = (0..n_tot).map(|_| 0.1 * rng.standard_normal()).collect();
        let pan_est = Estimate::from_contributions(&pan_sample.rows(), 1.25, &raw_c, "panel:beta")
            .expect("est");

        // 1D Hac MUST reject duplicate timestamps with InvalidInput.
        let err_dup = pan_est
            .infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::newey_west(3),
            )))
            .expect_err("1D HAC must reject duplicate timestamps");
        assert!(
            matches!(&err_dup, SoError::InvalidInput(msg) if msg.contains("duplicate timestamps")),
            "unexpected duplicate error: {err_dup:?}"
        );

        // DriscollKraay(FixedLags(0)) MUST match one-way time CR0 to < 1e-15 (and 0 ULP here!).
        let se_dk0 = pan_est
            .infer(&InferenceRequest::new(InferenceVcov::DriscollKraay(
                HacSpec::newey_west(0),
            )))
            .expect("dk 0")
            .std_error
            .expect("se");
        let se_cr0_time = pan_est
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .expect("cr0 time")
            .std_error
            .expect("se");
        assert_close(se_dk0, se_cr0_time, 1e-15, "H5 DK(0) vs CR0(time)");
        assert_eq!(se_dk0.to_bits(), se_cr0_time.to_bits());

        // DriscollKraay(FixedLags(3)) matches explicit period-summed Bartlett(3) and so-reg compute_sandwich_vcov!
        let req_dk3 = InferenceRequest::new(InferenceVcov::DriscollKraay(HacSpec::newey_west(3)));
        let se_dk3 = pan_est
            .infer(&req_dk3)
            .expect("dk 3")
            .std_error
            .expect("se");

        let mut period_sums = vec![0.0_f64; t_pan];
        for (i, &c) in raw_c.iter().enumerate() {
            period_sums[i % t_pan] += c;
        }
        let mut var_dk3 = period_sums.iter().map(|&v| v * v).sum::<f64>();
        for lag in 1..=3 {
            let w = 1.0 - (lag as f64) / 4.0;
            let gl: f64 = (lag..t_pan)
                .map(|t| period_sums[t] * period_sums[t - lag])
                .sum();
            var_dk3 += 2.0 * w * gl;
        }
        assert_close(se_dk3, var_dk3.sqrt(), 1e-14, "H5 DK(3) exact formula");

        let scores_1d = Mat::from_fn(n_tot, 1, |i, _| raw_c[i]);
        let bread_1d = Mat::from_fn(1, 1, |_, _| 1.0);
        let time_usize: Vec<usize> = pan_ts.iter().map(|&t| t as usize).collect();
        let vcov_dk = compute_sandwich_vcov(
            bread_1d.as_ref(),
            scores_1d.as_ref(),
            &VcovRequest::new(
                VcovKind::DriscollKraay { lags: Some(3) },
                (n_tot - 1) as f64,
            )
            .with_cluster(ClusterSpec::DriscollKraay {
                time_ids: &time_usize,
                lags: Some(3),
            }),
        )
        .expect("so-reg dk");
        assert_close(
            se_dk3,
            vcov_dk[(0, 0)].sqrt(),
            1e-14,
            "H5 DK(3) vs so-reg compute_sandwich_vcov",
        );

        // Explanation audit trail includes resolved HAC/DK details and assumptions.
        let exp_dk = pan_est.explain(&req_dk3).expect("explain dk");
        assert_eq!(
            exp_dk.vcov,
            InferenceVcov::DriscollKraay(HacSpec::newey_west(3))
        );
        assert!(
            exp_dk
                .checked_inputs
                .iter()
                .any(|s| s.contains("T = 25") && s.contains("max_lag = 3"))
        );
        assert!(
            exp_dk
                .assumptions
                .iter()
                .any(|s| s.contains("large-T panel"))
        );

        // DriscollKraay on 1-unit-per-period time series matches 1D Hac bit-for-bit!
        let ts_sample = make_ts_sample_60().expect("ts60");
        let ts_est = mean_estimate(&ts_sample.rows(), &U1).expect("mean u1");
        let se_1d_hac = ts_est
            .infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::newey_west(4),
            )))
            .expect("1d hac")
            .std_error
            .expect("se");
        let se_1d_dk = ts_est
            .infer(&InferenceRequest::new(InferenceVcov::DriscollKraay(
                HacSpec::newey_west(4),
            )))
            .expect("1d dk")
            .std_error
            .expect("se");
        assert_eq!(se_1d_hac.to_bits(), se_1d_dk.to_bits());

        // 2. Explicit failure contracts:
        // (a) Missing TimeAxis -> InvalidInput
        let no_ts_sample = Sample::new(&[1, 2, 3], None).expect("no ts");
        let no_ts_est =
            Estimate::from_contributions(&no_ts_sample.rows(), 1.0, &[1.0, -0.5, -0.5], "a")
                .expect("est");
        assert!(matches!(
            no_ts_est.infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::newey_west(1)
            ))),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            no_ts_est.infer(&InferenceRequest::new(InferenceVcov::DriscollKraay(
                HacSpec::newey_west(1)
            ))),
            Err(SoError::InvalidInput(_))
        ));

        // (b) Gapped TimeAxis -> InvalidInput
        let gap_sample = Sample::new(&[1, 2, 3], None)
            .expect("gap")
            .with_time_axis(&[10, 20, 35])
            .expect("ts");
        let gap_est =
            Estimate::from_contributions(&gap_sample.rows(), 1.0, &[1.0, -0.5, -0.5], "gap")
                .expect("e");
        assert!(matches!(
            gap_est.infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::newey_west(1)
            ))),
            Err(SoError::InvalidInput(_))
        ));

        // (c) Single distinct period (T < 2) -> InsufficientObservations
        let one_t_sample = Sample::new(&[1, 2], None)
            .expect("1t")
            .with_time_axis(&[10, 10])
            .expect("ts");
        let one_t_est =
            Estimate::from_contributions(&one_t_sample.rows(), 1.0, &[0.5, -0.5], "1t").expect("e");
        assert!(matches!(
            one_t_est.infer(&InferenceRequest::new(InferenceVcov::DriscollKraay(
                HacSpec::newey_west(0)
            ))),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));

        // (d) L >= T -> InvalidInput
        assert!(matches!(
            ts_est.infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::newey_west(60)
            ))),
            Err(SoError::InvalidInput(_))
        ));

        // (e) Non-positive / NaN FixedBandwidth -> InvalidInput / NonFiniteInput
        assert!(matches!(
            ts_est.infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::with_bandwidth(HacKernel::Bartlett, 0.0)
            ))),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            ts_est.infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::with_bandwidth(HacKernel::Bartlett, f64::NAN)
            ))),
            Err(SoError::NonFiniteInput { .. })
        ));

        // (f) T < 3 on automatic bandwidth -> InsufficientObservations
        let two_t_sample = Sample::new(&[1, 2], None)
            .expect("2t")
            .with_time_axis(&[10, 20])
            .expect("ts");
        let two_t_est =
            Estimate::from_contributions(&two_t_sample.rows(), 1.0, &[1.0, -1.0], "2t").expect("e");
        assert!(matches!(
            two_t_est.infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::andrews(HacKernel::Bartlett)
            ))),
            Err(SoError::InsufficientObservations {
                required: 3,
                actual: 2,
                ..
            })
        ));

        // (g) Unit-root trend (rho = +1) & alternating (rho = -1) in AutoAndrews1991 -> NumericalInstability
        let trend_c: Vec<f64> = (1..=60).map(|t| t as f64).collect();
        let trend_est =
            Estimate::from_contributions(&ts_sample.rows(), 1.0, &trend_c, "trend").expect("trend");
        assert!(matches!(
            trend_est.infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::andrews(HacKernel::Bartlett)
            ))),
            Err(SoError::NumericalInstability(_))
        ));
        let alt_c: Vec<f64> = (0..60)
            .map(|t| if t % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let alt_est =
            Estimate::from_contributions(&ts_sample.rows(), 0.0, &alt_c, "alt").expect("alt");
        assert!(matches!(
            alt_est.infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::andrews(HacKernel::QuadraticSpectral)
            ))),
            Err(SoError::NumericalInstability(_))
        ));

        // (h) Non-positive HAC long-run variance despite nonzero contributions -> NumericalInstability (NEVER clamped to 0!)
        //     For c = [1, -1] and Bartlett FixedBandwidth(1e20), w_1 = 1 - 1e-20 == 1.0 in f64 so v_norm == 0.0!
        assert!(matches!(
            two_t_est.infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::with_bandwidth(HacKernel::Bartlett, 1.0e20)
            ))),
            Err(SoError::NumericalInstability(_))
        ));

        // (h2) QuadraticSpectral cancellation & subnormal/overflow boundary regression suite on c = [1, -1]:
        //  - bw = 1e6 (z = 1e-6): 4-term Horner Taylor avoids sin(x)/x - cos(x) cancellation overshoot > 1.0!
        let se_qs_1e6 = two_t_est
            .infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::with_bandwidth(HacKernel::QuadraticSpectral, 1.0e6),
            )))
            .expect("QS bw=1e6 must yield finite positive SE")
            .std_error
            .expect("se");
        assert_close(se_qs_1e6, 1.685_955_5e-6, 1e-9, "H5 QS bw=1e6 Taylor");

        //  - bw = 1e10 (z = 1e-10): w_1 rounds cleanly to 1.0 (not 0.0!), catching collapsed v_norm == 0.0!
        assert!(matches!(
            two_t_est.infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::with_bandwidth(HacKernel::QuadraticSpectral, 1.0e10)
            ))),
            Err(SoError::NumericalInstability(_))
        ));

        //  - bw = 1e-310 (subnormal positive bw): lag / bw -> +Inf maps cleanly to w = 0.0 -> se == sqrt(2)!
        let se_qs_sub = two_t_est
            .infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::with_bandwidth(HacKernel::QuadraticSpectral, 1.0e-310),
            )))
            .expect("QS subnormal bw=1e-310 must yield HC0 sqrt(2)")
            .std_error
            .expect("se");
        assert_close(
            se_qs_sub,
            std::f64::consts::SQRT_2,
            1e-15,
            "H5 QS bw=1e-310",
        );

        //  - Direct shared kernel guard checks (NaN preserved, x >= 1e153 finite without x*x overflow, |z| >= 1e162 -> 0).
        assert!(
            statoxide::infer::hac_kernel_weight(HacKernel::QuadraticSpectral, f64::NAN).is_nan()
        );
        assert_eq!(
            statoxide::infer::hac_kernel_weight(HacKernel::QuadraticSpectral, 1.0e162),
            0.0
        );
        let w_large = statoxide::infer::hac_kernel_weight(HacKernel::QuadraticSpectral, 1.0e154);
        assert!(w_large.is_finite() && w_large.abs() < 1e-300);

        // (i) Confirmed exact zero contributions -> InferenceStatus::Degenerate, se == Some(0.0).
        let zero_est =
            Estimate::from_contributions(&ts_sample.rows(), 4.25, &vec![0.0; 60], "zero")
                .expect("zero");
        let inf_zero = zero_est
            .infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::newey_west(4),
            )))
            .expect("zero hac");
        assert_eq!(inf_zero.status, InferenceStatus::Degenerate);
        assert_eq!(inf_zero.std_error, Some(0.0));
        assert!(inf_zero.conf_int.is_none());

        // (j) Unstable denominator under HAC -> InferenceStatus::UnstableDenominator (SE/CI withheld).
        let near_zero_den = ts_est
            .try_add_const(-ts_est.value() + 1e-4)
            .expect("near zero den");
        let unstable_ratio = ts_est.try_div(&near_zero_den).expect("ratio");
        let inf_un = unstable_ratio
            .infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::newey_west(4),
            )))
            .expect("unstable hac");
        assert_eq!(inf_un.status, InferenceStatus::UnstableDenominator);
        assert!(inf_un.std_error.is_none());
        assert!(inf_un.conf_int.is_none());
    }

    // =============================================================================
    // Slice 4B-2: Pillar 2 (Joint Posterior Pairing) & Pillar 3 (`EvidenceReport`)
    // =============================================================================

    fn flat_to_chains(flat: &[f64], n_chains: usize, n_draws: usize) -> Vec<Vec<f64>> {
        (0..n_chains)
            .map(|c| flat[c * n_draws..(c + 1) * n_draws].to_vec())
            .collect()
    }

    fn assert_no_forbidden_keys_recursive(val: &serde_json::Value) {
        const FORBIDDEN: [&str; 9] = [
            "unit_ids",
            "cluster_ids",
            "timestamps",
            "contributions",
            "residuals",
            "draws",
            "replicates",
            "unconstrained_draws",
            "jackknife_loo",
        ];
        match val {
            serde_json::Value::Object(map) => {
                for (k, v) in map {
                    assert!(
                        !FORBIDDEN.contains(&k.as_str()),
                        "EvidenceReport JSON leaked forbidden raw-data key `{k}`"
                    );
                    assert_no_forbidden_keys_recursive(v);
                }
            }
            serde_json::Value::Array(arr) => {
                for elem in arr {
                    assert_no_forbidden_keys_recursive(elem);
                }
            }
            _ => {}
        }
    }

    fn assert_opt_close(actual: Option<f64>, expected: Option<f64>, tol: f64, label: &str) {
        assert_eq!(
            actual.is_some(),
            expected.is_some(),
            "{label}: option mismatch actual={actual:?} vs expected={expected:?}"
        );
        if let (Some(a), Some(e)) = (actual, expected) {
            assert_close(a, e, tol, label);
        }
    }

    fn roundtrip_evidence_json(
        report: &EvidenceReport,
    ) -> Result<(serde_json::Value, EvidenceReport), serde_json::Error> {
        let json = serde_json::to_string(report)?;
        let raw_val: serde_json::Value = serde_json::from_str(&json)?;
        let parsed: EvidenceReport = serde_json::from_str(&json)?;
        Ok((raw_val, parsed))
    }

    fn assert_evidence_contract(
        report: &EvidenceReport,
        raw_val: &serde_json::Value,
        parsed: &EvidenceReport,
    ) {
        assert_eq!(report.schema_version, EVIDENCE_SCHEMA_VERSION);
        assert!(!report.label.is_empty());

        let check_codes: HashSet<&str> = report
            .verified_checks
            .iter()
            .map(|c| c.code.as_str())
            .collect();
        let assump_codes: HashSet<&str> = report
            .unverified_assumptions
            .iter()
            .map(|a| a.code.as_str())
            .collect();
        assert!(!check_codes.is_empty(), "verified_checks must be non-empty");
        assert!(
            !assump_codes.is_empty(),
            "unverified_assumptions must be non-empty"
        );
        assert!(
            check_codes.is_disjoint(&assump_codes),
            "verified_checks and unverified_assumptions codes must be strictly disjoint"
        );

        assert_no_forbidden_keys_recursive(raw_val);
        assert_eq!(parsed.schema_version, report.schema_version);
        assert_eq!(parsed.label, report.label);
        assert_eq!(parsed.paradigm, report.paradigm);
        let est_tol = 4.0 * f64::EPSILON * report.estimate.abs().max(1.0);
        assert_close(parsed.estimate, report.estimate, est_tol, "estimate");
        let sd_tol = 4.0 * f64::EPSILON * report.std_error_or_sd.unwrap_or(1.0).abs().max(1.0);
        assert_opt_close(
            parsed.std_error_or_sd,
            report.std_error_or_sd,
            sd_tol,
            "std_error_or_sd",
        );
        assert_eq!(
            parsed.interval.is_some(),
            report.interval.is_some(),
            "interval presence mismatch after serde_json round-trip"
        );
        if let (Some(a), Some(e)) = (parsed.interval, report.interval) {
            assert_close(
                a.lower,
                e.lower,
                4.0 * f64::EPSILON * e.lower.abs().max(1.0),
                "interval.lower",
            );
            assert_close(
                a.upper,
                e.upper,
                4.0 * f64::EPSILON * e.upper.abs().max(1.0),
                "interval.upper",
            );
            assert_close(a.level, e.level, 4.0 * f64::EPSILON, "interval.level");
        }
        assert_eq!(parsed.verified_checks, report.verified_checks);
        assert_eq!(parsed.unverified_assumptions, report.unverified_assumptions);
        assert_eq!(parsed.diagnostics, report.diagnostics);
    }

    #[test]
    fn p1_joint_posterior_pairing_diagnostics_and_adversarial_contracts() {
        let c_cnt = 4usize;
        let d_cnt = 500usize;
        let plan = PosteriorDrawPlan::new(c_cnt, d_cnt, 500, 1, Some(42), "nuts", 0).expect("plan");

        // Strongly correlated bivariate AR(1) chains matching the Fixture P1 DGP:
        let mut rng = SoRng::seed(202_608);
        let mut th1 = Vec::with_capacity(c_cnt * d_cnt);
        let mut th2 = Vec::with_capacity(c_cnt * d_cnt);
        for _c in 0..c_cnt {
            let mut z_common = 0.0_f64;
            let mut z_diff = 0.0_f64;
            for _d in 0..d_cnt {
                z_common = 0.55 * z_common + 0.6 * rng.standard_normal();
                z_diff = 0.20 * z_diff + 0.12 * rng.standard_normal();
                th1.push(5.0 + z_common + 0.5 * z_diff);
                th2.push(3.5 + z_common - 0.5 * z_diff);
            }
        }

        let p1 =
            PosteriorEstimate::from_draws(plan.clone(), th1.clone(), "beta_treat_30d").expect("p1");
        let p2 =
            PosteriorEstimate::from_draws(plan.clone(), th2.clone(), "beta_treat_7d").expect("p2");

        // 1. Joint pairing preserves cross-parameter correlation (paired diff SD < 0.25 * unpaired SD).
        let p_diff = p1.try_sub(&p2).expect("paired sub");
        let sd_paired = p_diff.sd();
        let sd_unpaired = p1.sd().hypot(p2.sd());
        assert!(
            sd_paired < 0.25 * sd_unpaired,
            "paired diff SD={sd_paired:.5} should be < 0.25 * unpaired SD={sd_unpaired:.5}"
        );
        assert_close(p_diff.mean(), 1.5, 0.05, "P1 paired diff mean");

        // 2. Paired nonlinear ratio preserves 2D (C, D) chain geometry & matches so-bayes::diagnostics < 1e-12.
        let p_ratio = p1.try_div(&p2).expect("paired div");
        assert_eq!(p_ratio.status(), PosteriorStatus::Ok);
        let ratio_chains = flat_to_chains(p_ratio.draws(), c_cnt, d_cnt);

        let rh = p_ratio.r_hat().expect("r_hat");
        let eb = p_ratio.ess_bulk().expect("ess_bulk");
        let et = p_ratio.ess_tail().expect("ess_tail");
        let mm = p_ratio.mcse_mean().expect("mcse_mean").expect("some");
        let ms = p_ratio.mcse_sd().expect("mcse_sd").expect("some");
        let ci_eti = p_ratio
            .credible_interval(PosteriorIntervalKind::EqualTailed, 0.95)
            .expect("eti")
            .expect("some");
        let ci_hdi = p_ratio
            .credible_interval(PosteriorIntervalKind::ShortestHpd, 0.95)
            .expect("hdi")
            .expect("some");

        assert!(rh < 1.03, "ratio r_hat={rh}");
        assert!(eb > 400.0, "ratio ess_bulk={eb}");
        assert!(et > 300.0, "ratio ess_tail={et}");

        assert_close(
            rh,
            r_hat(&ratio_chains).expect("bayes r_hat"),
            1e-12,
            "P1 r_hat parity",
        );
        assert_close(
            eb,
            ess_bulk(&ratio_chains).expect("bayes ess_bulk"),
            1e-12,
            "P1 ess_bulk parity",
        );
        assert_close(
            et,
            ess_tail(&ratio_chains).expect("bayes ess_tail"),
            1e-12,
            "P1 ess_tail parity",
        );
        assert_close(
            mm,
            mcse_mean(&ratio_chains).expect("bayes mcse_mean"),
            1e-12,
            "P1 mcse_mean parity",
        );
        assert_close(
            ms,
            mcse_sd(&ratio_chains).expect("bayes mcse_sd"),
            1e-12,
            "P1 mcse_sd parity",
        );
        let (eti_lo, eti_hi) = eti(p_ratio.draws(), 0.95).expect("bayes eti");
        let (hdi_lo, hdi_hi) = hdi(p_ratio.draws(), 0.95).expect("bayes hdi");
        assert_close(ci_eti.lower, eti_lo, 1e-12, "P1 eti lower parity");
        assert_close(ci_eti.upper, eti_hi, 1e-12, "P1 eti upper parity");
        assert_close(ci_hdi.lower, hdi_lo, 1e-12, "P1 hdi lower parity");
        assert_close(ci_hdi.upper, hdi_hi, 1e-12, "P1 hdi upper parity");

        // 3. Skewed exp transform: Chen-Shao shortest contiguous HDI strictly narrower than ETI (< 0.90x).
        let p_exp = p1
            .try_zip_with(&p2, |a, _| (1.0 * (a - 4.5)).exp())
            .expect("exp transform");
        let eti_exp = p_exp
            .credible_interval(PosteriorIntervalKind::EqualTailed, 0.95)
            .expect("eti exp")
            .expect("some");
        let hdi_exp = p_exp
            .credible_interval(PosteriorIntervalKind::ShortestHpd, 0.95)
            .expect("hdi exp")
            .expect("some");
        let w_eti = eti_exp.upper - eti_exp.lower;
        let w_hdi = hdi_exp.upper - hdi_exp.lower;
        assert!(
            w_hdi < 0.90 * w_eti,
            "skewed HDI width={w_hdi:.4} must be < 0.90 * ETI width={w_eti:.4}"
        );

        // 4. Separate PosteriorDrawPlan with IDENTICAL (C=4, D=500, n_warmup=500, seed=42) MUST fail loudly!
        let other_plan =
            PosteriorDrawPlan::new(c_cnt, d_cnt, 500, 1, Some(42), "nuts", 0).expect("other plan");
        assert!(!plan.is_same_plan(&other_plan));
        let p2_indep = PosteriorEstimate::from_draws(other_plan, th2.clone(), "separate_run")
            .expect("p2_indep");
        for res in [
            p1.try_add(&p2_indep),
            p1.try_sub(&p2_indep),
            p1.try_mul(&p2_indep),
            p1.try_div(&p2_indep),
            p1.try_zip_with(&p2_indep, |a, b| a - b),
            PosteriorEstimate::try_lincomb(&[(&p1, 1.0), (&p2_indep, -1.0)], 0.0),
        ] {
            assert!(
                matches!(&res, Err(SoError::InvalidInput(msg)) if msg.contains("posterior pairing mismatch")),
                "expected pairing mismatch error, got {res:?}"
            );
        }

        // 5. Exact-zero denominator draw -> NumericalInstability naming exact (chain 2, draw 137)!
        let mut th_zero = th2.clone();
        th_zero[2 * d_cnt + 137] = 0.0;
        let p_zero =
            PosteriorEstimate::from_draws(plan.clone(), th_zero, "has_zero").expect("zero");
        let err_zero = p1.try_div(&p_zero).expect_err("zero draw must fail");
        assert!(
            matches!(&err_zero, SoError::NumericalInstability(msg) if msg.contains("chain 2, draw 137")),
            "unexpected zero-draw error: {err_zero:?}"
        );

        // 6. Zero-straddling denominator -> PosteriorStatus::UnstableDenominator (Theorem 4 Cauchy tails).
        let centered_draws: Vec<f64> = th2.iter().map(|&v| v - 3.5).collect();
        let p_centered =
            PosteriorEstimate::from_draws(plan.clone(), centered_draws, "straddles_zero")
                .expect("centered");
        let p_cauchy = p1.try_div(&p_centered).expect("cauchy ratio");
        assert_eq!(p_cauchy.status(), PosteriorStatus::UnstableDenominator);
        assert!(p_cauchy.median().is_finite());
        assert!(
            p_cauchy
                .r_hat()
                .expect("r_hat still inspectable")
                .is_finite()
        );
        assert!(
            p_cauchy
                .credible_interval(PosteriorIntervalKind::EqualTailed, 0.95)
                .expect("eti")
                .is_none()
        );
        assert!(
            p_cauchy
                .credible_interval(PosteriorIntervalKind::ShortestHpd, 0.95)
                .expect("hdi")
                .is_none()
        );
        assert!(p_cauchy.mcse_mean().expect("mcse_mean").is_none());
        assert!(p_cauchy.mcse_sd().expect("mcse_sd").is_none());
        // UnstableDenominator persists across downstream arithmetic!
        let p_cauchy_shift = p_cauchy.try_add(&p1).expect("add unstable");
        assert_eq!(
            p_cauchy_shift.status(),
            PosteriorStatus::UnstableDenominator
        );
        let p_cauchy_lin =
            PosteriorEstimate::try_lincomb(&[(&p_cauchy, 2.0), (&p1, 1.0)], 0.5).expect("lincomb");
        assert_eq!(p_cauchy_lin.status(), PosteriorStatus::UnstableDenominator);

        // 7. n_draws < 4 -> InsufficientObservations on chain diagnostics; evidence withholds cleanly.
        let short_plan = PosteriorDrawPlan::new(2, 3, 10, 1, Some(9), "nuts", 0).expect("short");
        let p_short =
            PosteriorEstimate::from_draws(short_plan, vec![1.0, 2.0, 3.0, 1.5, 2.5, 3.5], "short")
                .expect("p_short");
        assert!(matches!(
            p_short.r_hat(),
            Err(SoError::InsufficientObservations {
                required: 4,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            p_short.ess_bulk(),
            Err(SoError::InsufficientObservations {
                required: 4,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            p_short.ess_tail(),
            Err(SoError::InsufficientObservations {
                required: 4,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            p_short.mcse_mean(),
            Err(SoError::InsufficientObservations {
                required: 4,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            p_short.mcse_sd(),
            Err(SoError::InsufficientObservations {
                required: 4,
                actual: 3,
                ..
            })
        ));
        let rep_short = p_short
            .evidence(PosteriorIntervalKind::EqualTailed, 0.95)
            .expect("short evidence");
        assert!(
            rep_short
                .verified_checks
                .iter()
                .any(|c| c.code == "mcmc_rhat_and_ess" && c.outcome == CheckOutcome::Withheld)
        );

        // 8. Constant degenerate chain -> Degenerate, interval=None, mcse=Some(0.0), r_hat=1.0.
        let p_const =
            PosteriorEstimate::from_draws(plan.clone(), vec![7.5; c_cnt * d_cnt], "const")
                .expect("const");
        assert_eq!(p_const.status(), PosteriorStatus::Degenerate);
        assert!(
            p_const
                .credible_interval(PosteriorIntervalKind::EqualTailed, 0.95)
                .expect("ci")
                .is_none()
        );
        assert_eq!(p_const.mcse_mean().expect("mcse_mean"), Some(0.0));
        assert_eq!(p_const.mcse_sd().expect("mcse_sd"), Some(0.0));
        assert_close(p_const.r_hat().expect("r_hat"), 1.0, 1e-15, "const r_hat");

        // 9. Overflow-safe Chen-Shao HDI and folded split R-hat spanning [-1.7e308, +1.7e308].
        let huge_plan = PosteriorDrawPlan::new(2, 4, 0, 1, None, "test", 0).expect("huge plan");
        let huge_draws = vec![
            -1.7e308, -1.6e308, 1.0e308, 1.5e308, -1.5e308, 1.1e308, 1.6e308, 1.7e308,
        ];
        let p_huge = PosteriorEstimate::from_draws(huge_plan, huge_draws, "huge").expect("huge");
        let hdi_huge = p_huge
            .credible_interval(PosteriorIntervalKind::ShortestHpd, 0.5)
            .expect("huge hdi")
            .expect("some");
        assert!(hdi_huge.lower.is_finite() && hdi_huge.upper.is_finite());
        assert!(hdi_huge.lower <= hdi_huge.upper);
        assert!(p_huge.r_hat().expect("huge r_hat").is_finite());
    }

    #[test]
    fn p1_real_nuts_joint_posterior_pairing_and_serde_identity() {
        // Correlated 2D Gaussian N(mu = [4.0, 2.5], Sigma = 0.09 * [[1.0, 0.92], [0.92, 1.0]]):
        // Marginal SD = 0.30 (theta_b is > 8 sigma above 0), while paired diff SD = 0.30 * sqrt(0.16) = 0.12.
        let rho = 0.92_f64;
        let var = 0.09_f64;
        let det_inv = 1.0 / (var * (1.0 - rho * rho));
        let target = ClosureLogDensity::new(2, move |z: &[f64], grad: &mut [f64]| {
            let d0 = z[0] - 4.0;
            let d1 = z[1] - 2.5;
            let p0 = det_inv * (d0 - rho * d1);
            let p1 = det_inv * (-rho * d0 + d1);
            grad[0] = -p0;
            grad[1] = -p1;
            Ok(-0.5 * (d0 * p0 + d1 * p1))
        })
        .expect("target")
        .with_names(vec!["theta_a".to_owned(), "theta_b".to_owned()])
        .expect("names");

        let cfg = NutsConfig {
            n_chains: 4,
            n_warmup: 200,
            n_draws: 250,
            max_treedepth: 8,
            seed: 42,
            compute_log_lik: false,
            ..NutsConfig::default()
        };
        let idata = sample_nuts(&target, &cfg).expect("sample_nuts");
        assert_eq!(idata.plan().sampler_name(), "nuts");
        assert_eq!(idata.plan().seed(), Some(42));
        assert_eq!(idata.plan().n_chains(), 4);
        assert_eq!(idata.plan().n_draws(), 250);
        assert_eq!(idata.plan().n_warmup(), 200);
        assert_eq!(idata.plan().total_divergences(), idata.total_divergences());

        let p_a = idata.posterior_estimate("theta_a").expect("theta_a");
        let p_b = idata.posterior_estimate("theta_b").expect("theta_b");
        assert!(p_a.plan().is_same_plan(p_b.plan()));

        let diff = p_a.try_sub(&p_b).expect("paired diff");
        let ratio = p_a.try_div(&p_b).expect("paired ratio");
        assert_eq!(ratio.status(), PosteriorStatus::Ok);

        let unpaired_sd = p_a.sd().hypot(p_b.sd());
        assert!(
            diff.sd() < 0.45 * unpaired_sd,
            "NUTS paired diff SD={} must beat unpaired SD={}",
            diff.sd(),
            unpaired_sd
        );
        assert!(diff.r_hat().expect("diff r_hat") < 1.05);
        assert!(ratio.ess_bulk().expect("ratio ess_bulk") > 200.0);

        let ratio_hdi = ratio
            .credible_interval(PosteriorIntervalKind::ShortestHpd, 0.95)
            .expect("ratio hdi")
            .expect("some");
        assert!(
            ratio_hdi.lower < 1.6 && 1.6 < ratio_hdi.upper,
            "true ratio 1.6 should fall inside 95% HDI [{}, {}]",
            ratio_hdi.lower,
            ratio_hdi.upper
        );

        // Second independent sample_nuts with IDENTICAL NutsConfig (seed=42) MUST NOT pair!
        let idata2 = sample_nuts(&target, &cfg).expect("second sample_nuts");
        assert!(!idata.plan().is_same_plan(idata2.plan()));
        let p_b2 = idata2.posterior_estimate("theta_b").expect("theta_b 2");
        assert!(matches!(p_a.try_sub(&p_b2), Err(SoError::InvalidInput(_))));

        // Backwards-compatible serde_json round-trip allocates a fresh nominal PosteriorDrawPlan!
        let json = serde_json::to_string(&idata).expect("serialize InferenceData");
        let idata_back: InferenceData =
            serde_json::from_str(&json).expect("deserialize InferenceData");
        assert_eq!(idata_back.plan().sampler_name(), "deserialized");
        assert_eq!(idata_back.plan().seed(), None);
        assert_eq!(
            idata_back.plan().total_divergences(),
            idata.total_divergences()
        );
        assert!(!idata.plan().is_same_plan(idata_back.plan()));

        let p_a_back = idata_back.posterior_estimate("theta_a").expect("a back");
        let p_b_back = idata_back.posterior_estimate("theta_b").expect("b back");
        let diff_back = p_a_back
            .try_sub(&p_b_back)
            .expect("internal pairing after deser");
        assert_close(diff_back.mean(), diff.mean(), 1e-12, "deser diff mean");
        // Cross-pairing original idata with deserialized idata_back MUST be rejected!
        assert!(matches!(
            p_a.try_sub(&p_b_back),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn e1_evidence_report_all_three_paradigms_json_and_epistemic_split() {
        // 1. Paradigm 1: First-Order Asymptotic (2-stage generated-regressor pullback + subgroup ratio under HAC).
        let sample = make_ts_sample_60().expect("ts60");
        let rows_all = sample.rows();
        let x1_mat = Mat::from_fn(60, 2, |t, j| if j == 0 { 1.0 } else { Z_INST[t] });
        let w_stage1: Vec<f64> = (0..60).map(|t| 1.0 + 1.2 * Z_INST[t] + U1[t]).collect();
        let stage1 =
            OlsModel::fit_stage(&rows_all, x1_mat.as_ref(), &w_stage1, "stage1").expect("stage1");
        let hat_w = stage1.predict(&rows_all, x1_mat.as_ref()).expect("hat_w");
        let ones = vec![1.0_f64; 60];
        let y2: Vec<f64> = (0..60)
            .map(|t| 0.5 + 0.9 * hat_w.values()[t] - 0.4 * X1[t] + U2[t])
            .collect();
        let est_slope = OlsModel::estimate_columns(
            &rows_all,
            &[
                DesignColumn::Fixed(&ones),
                DesignColumn::Generated(&hat_w),
                DesignColumn::Fixed(&X1),
            ],
            &y2,
            1,
            "stage2:alpha1",
        )
        .expect("stage2 alpha1");

        let sub_mask: Vec<bool> = Z_INST.iter().map(|&z| z > -0.2).collect();
        let rows_sub = rows_all.filter(&sub_mask).expect("rows_sub");
        let sub_vals: Vec<f64> = (0..60)
            .filter(|&t| sub_mask[t])
            .map(|t| 4.0 + w_stage1[t])
            .collect();
        let est_sub = mean_estimate(&rows_sub, &sub_vals).expect("sub mean");
        let ratio_est = est_slope.try_div(&est_sub).expect("ratio");

        let req_hac = InferenceRequest::new(InferenceVcov::Hac(HacSpec::newey_west(5)));
        let rep_fo = ratio_est.evidence(&req_hac).expect("first-order evidence");
        let rep_fo_from_explain = ratio_est
            .explain(&req_hac)
            .expect("explain")
            .to_evidence_report();
        assert_eq!(rep_fo, rep_fo_from_explain);
        assert_eq!(rep_fo.paradigm, EvidenceParadigm::FirstOrderAsymptotic);
        assert!(rep_fo.std_error_or_sd.is_some() && rep_fo.interval.is_some());

        let (raw_fo, parsed_fo) = roundtrip_evidence_json(&rep_fo).expect("fo json");
        assert_evidence_contract(&rep_fo, &raw_fo, &parsed_fo);
        match &parsed_fo.method {
            MethodEvidence::FirstOrder {
                vcov,
                status,
                n_root,
                union_support_len,
                excluded_root_units,
                time_periods,
                resolved_hac_bandwidth,
                resolved_hac_max_lag,
                leaves,
                denominator_checks,
                ..
            } => {
                assert_eq!(*vcov, InferenceVcov::Hac(HacSpec::newey_west(5)));
                assert_eq!(*status, InferenceStatus::Ok);
                assert_eq!(*n_root, 60);
                assert_eq!(*union_support_len, 60);
                assert_eq!(*excluded_root_units, 0);
                assert_eq!(*time_periods, Some(60));
                assert_opt_close(*resolved_hac_bandwidth, Some(6.0), 1e-12, "E1 resolved bw");
                assert_eq!(*resolved_hac_max_lag, Some(5));
                assert!(!leaves.is_empty());
                assert_eq!(denominator_checks.len(), 1);
                assert!(denominator_checks[0].stable);
            }
            other => panic!("expected FirstOrder method evidence, got {other:?}"),
        }
        let fo_checks: HashSet<&str> = parsed_fo
            .verified_checks
            .iter()
            .map(|c| c.code.as_str())
            .collect();
        assert!(fo_checks.contains("shared_root_sample"));
        assert!(fo_checks.contains("finite_contributions_and_precision_bound"));
        assert!(fo_checks.contains("time_axis_regularity"));
        assert!(fo_checks.contains("upstream_stage_pullback"));
        assert!(fo_checks.contains("denominator_stability"));
        let fo_assumps: HashSet<&str> = parsed_fo
            .unverified_assumptions
            .iter()
            .map(|a| a.code.as_str())
            .collect();
        assert!(fo_assumps.contains("weak_stationarity_and_mixing_decay"));
        assert!(fo_assumps.contains("predeclared_subset_selection"));

        // Subgroup-only first-order evidence tracks excluded_root_units = 60 - 37 = 23.
        let rep_sub = est_sub.evidence(&req_hac).expect("sub evidence");
        match &rep_sub.method {
            MethodEvidence::FirstOrder {
                n_root,
                union_support_len,
                excluded_root_units,
                ..
            } => {
                assert_eq!(*n_root, 60);
                assert_eq!(*union_support_len, 37);
                assert_eq!(*excluded_root_units, 23);
            }
            other => panic!("expected FirstOrder, got {other:?}"),
        }
        let (raw_sub, parsed_sub) = roundtrip_evidence_json(&rep_sub).expect("sub json");
        assert_evidence_contract(&rep_sub, &raw_sub, &parsed_sub);

        // Unstable first-order denominator -> Withheld check outcome, std_error_or_sd=None, interval=None.
        let near_zero = est_sub
            .try_add_const(-est_sub.value() + 1e-4)
            .expect("near_zero");
        let unstable_fo = est_slope
            .try_div(&near_zero)
            .expect("unstable ratio")
            .evidence(&req_hac)
            .expect("unstable evidence");
        assert!(unstable_fo.std_error_or_sd.is_none());
        assert!(unstable_fo.interval.is_none());
        assert!(
            unstable_fo
                .verified_checks
                .iter()
                .any(|c| c.code == "denominator_stability" && c.outcome == CheckOutcome::Withheld)
        );
        let (raw_unfo, parsed_unfo) =
            roundtrip_evidence_json(&unstable_fo).expect("unstable fo json");
        assert_evidence_contract(&unstable_fo, &raw_unfo, &parsed_unfo);

        // 2. Paradigm 2: Resampling Bootstrap (`OneWayCluster` + `Bca`, N=90, G=15, B=199, seed=314).
        let n_bs = 90usize;
        let ids_bs: Vec<i64> = (0..n_bs as i64).collect();
        let cl_bs: Vec<i64> = (0..n_bs).map(|i| (i / 6) as i64).collect();
        let sample_bs = Sample::new(&ids_bs, Some(&cl_bs)).expect("bs sample");
        let mut rng_bs = SoRng::seed(314);
        let y_bs: Vec<f64> = (0..n_bs)
            .map(|i| 2.15 + 0.1 * ((i / 6) as f64 - 7.0) + 0.15 * rng_bs.standard_normal())
            .collect();
        let plan_bs =
            ResamplingPlan::one_way_cluster(&sample_bs.rows(), 199, 314).expect("plan_bs");
        let boot_est = bootstrap_mean_with_plan(&plan_bs, &y_bs).expect("boot_mean");
        let rep_bs = boot_est
            .evidence("beta_treat_1", BootstrapCiMethod::Bca, 0.95)
            .expect("bs evidence");
        assert_eq!(rep_bs.paradigm, EvidenceParadigm::ResamplingBootstrap);
        assert!(rep_bs.std_error_or_sd.is_some() && rep_bs.interval.is_some());

        let (raw_bs, parsed_bs) = roundtrip_evidence_json(&rep_bs).expect("bs json");
        assert_evidence_contract(&rep_bs, &raw_bs, &parsed_bs);
        match &parsed_bs.method {
            MethodEvidence::Bootstrap {
                scheme,
                ci_method,
                status,
                n_root,
                plan_units,
                active_clusters,
                n_replicates,
                seed,
                has_jackknife_acceleration,
                ..
            } => {
                assert_eq!(*scheme, ResamplingScheme::OneWayCluster);
                assert_eq!(*ci_method, BootstrapCiMethod::Bca);
                assert_eq!(*status, BootstrapStatus::Ok);
                assert_eq!(*n_root, 90);
                assert_eq!(*plan_units, 90);
                assert_eq!(*active_clusters, Some(15));
                assert_eq!(*n_replicates, 199);
                assert_eq!(*seed, 314);
                assert!(*has_jackknife_acceleration);
            }
            other => panic!("expected Bootstrap method evidence, got {other:?}"),
        }
        assert!(
            parsed_bs
                .verified_checks
                .iter()
                .any(|c| c.code == "bca_hull_and_pole_positivity"
                    && c.outcome == CheckOutcome::Passed)
        );
        assert!(
            parsed_bs
                .unverified_assumptions
                .iter()
                .any(|a| a.code == "independent_clusters")
        );

        // TimeBlock bootstrap evidence includes time_axis_contiguity and rejects BCa loudly!
        let plan_tb = ResamplingPlan::time_block(
            &rows_all,
            TimeBlockKind::MovingBlock { block_len: 5 },
            99,
            77,
        )
        .expect("plan_tb");
        let tb_est = bootstrap_mean_with_plan(&plan_tb, &U1).expect("tb_mean");
        assert!(matches!(
            tb_est.evidence("ts_mean", BootstrapCiMethod::Bca, 0.95),
            Err(SoError::UnsupportedOperation(_))
        ));
        let rep_tb = tb_est
            .evidence("ts_mean", BootstrapCiMethod::Percentile, 0.95)
            .expect("tb evidence");
        assert!(
            rep_tb
                .verified_checks
                .iter()
                .any(|c| c.code == "time_axis_contiguity" && c.outcome == CheckOutcome::Passed)
        );
        assert!(
            rep_tb
                .unverified_assumptions
                .iter()
                .any(|a| a.code == "stationary_weakly_dependent_blocks")
        );
        let (raw_tb, parsed_tb) = roundtrip_evidence_json(&rep_tb).expect("tb json");
        assert_evidence_contract(&rep_tb, &raw_tb, &parsed_tb);

        // Zero-straddling bootstrap ratio -> UnstableDenominator withholds SE & CI in EvidenceReport.
        let y_zero_bs: Vec<f64> = (0..n_bs)
            .map(|i| 0.02 + 0.8 * (((i / 6) as f64) - 7.0))
            .collect();
        let boot_zero_den = bootstrap_mean_with_plan(&plan_bs, &y_zero_bs).expect("boot zero den");
        let boot_unstable = boot_est.try_div(&boot_zero_den).expect("boot unstable");
        assert_eq!(boot_unstable.status(), BootstrapStatus::UnstableDenominator);
        let rep_bs_un = boot_unstable
            .evidence("unstable_boot_ratio", BootstrapCiMethod::Bca, 0.95)
            .expect("unstable bs evidence");
        assert!(rep_bs_un.std_error_or_sd.is_none());
        assert!(rep_bs_un.interval.is_none());
        assert!(
            rep_bs_un
                .verified_checks
                .iter()
                .any(|c| c.code == "denominator_sign_stability"
                    && c.outcome == CheckOutcome::Withheld)
        );
        let (raw_bs_un, parsed_bs_un) = roundtrip_evidence_json(&rep_bs_un).expect("bs un json");
        assert_evidence_contract(&rep_bs_un, &raw_bs_un, &parsed_bs_un);

        // 3. Paradigm 3: Bayesian Posterior (ShortestHpd with total_divergences=3 + single-chain + Cauchy ratio).
        let plan_div =
            PosteriorDrawPlan::new(4, 200, 200, 1, Some(99), "nuts", 3).expect("plan_div");
        let mut rng_p = SoRng::seed(99);
        let draws_num: Vec<f64> = (0..800)
            .map(|_| 4.0 + 0.25 * rng_p.standard_normal())
            .collect();
        let draws_den: Vec<f64> = (0..800)
            .map(|_| 2.5 + 0.15 * rng_p.standard_normal())
            .collect();
        let pn =
            PosteriorEstimate::from_draws(plan_div.clone(), draws_num, "beta_30d").expect("pn");
        let pd = PosteriorEstimate::from_draws(plan_div.clone(), draws_den, "beta_7d").expect("pd");
        let pr = pn.try_div(&pd).expect("pr");

        let rep_post = pr
            .evidence(PosteriorIntervalKind::ShortestHpd, 0.95)
            .expect("posterior evidence");
        assert_eq!(rep_post.paradigm, EvidenceParadigm::BayesianPosterior);
        assert!(rep_post.std_error_or_sd.is_some() && rep_post.interval.is_some());
        assert!(
            rep_post
                .verified_checks
                .iter()
                .any(|c| c.code == "mcmc_divergences" && c.outcome == CheckOutcome::Warning)
        );
        assert!(
            rep_post.verified_checks.iter().any(
                |c| c.code == "denominator_sign_stability" && c.outcome == CheckOutcome::Passed
            )
        );
        assert!(
            rep_post
                .unverified_assumptions
                .iter()
                .any(|a| a.code == "connected_unimodal_hpd_region")
        );
        assert!(
            rep_post
                .diagnostics
                .iter()
                .any(|d| d.contains("3 post-warmup divergent"))
        );
        let (raw_post, parsed_post) = roundtrip_evidence_json(&rep_post).expect("post json");
        assert_evidence_contract(&rep_post, &raw_post, &parsed_post);
        match &parsed_post.method {
            MethodEvidence::Posterior {
                interval_kind,
                status,
                sampler_name,
                n_chains,
                n_draws_per_chain,
                n_warmup,
                total_draws,
                total_divergences,
                r_hat,
                ess_bulk,
                ess_tail,
                ..
            } => {
                assert_eq!(*interval_kind, PosteriorIntervalKind::ShortestHpd);
                assert_eq!(*status, PosteriorStatus::Ok);
                assert_eq!(sampler_name, "nuts");
                assert_eq!(*n_chains, 4);
                assert_eq!(*n_draws_per_chain, 200);
                assert_eq!(*n_warmup, 200);
                assert_eq!(*total_draws, 800);
                assert_eq!(*total_divergences, 3);
                assert!(r_hat.is_some() && ess_bulk.is_some() && ess_tail.is_some());
            }
            other => panic!("expected Posterior method evidence, got {other:?}"),
        }

        // EqualTailed omits connected_unimodal_hpd_region assumption; single chain flags mcmc_chain_count warning!
        let plan_1c = PosteriorDrawPlan::new(1, 200, 100, 1, Some(1), "hmc", 0).expect("1c");
        let draws_1c: Vec<f64> = (0..200)
            .map(|_| 1.0 + 0.5 * rng_p.standard_normal())
            .collect();
        let p_1c =
            PosteriorEstimate::from_draws(plan_1c.clone(), draws_1c, "single_chain").expect("p_1c");
        let rep_1c = p_1c
            .evidence(PosteriorIntervalKind::EqualTailed, 0.95)
            .expect("1c evidence");
        assert!(
            rep_1c
                .verified_checks
                .iter()
                .any(|c| c.code == "mcmc_chain_count" && c.outcome == CheckOutcome::Warning)
        );
        assert!(
            !rep_1c
                .unverified_assumptions
                .iter()
                .any(|a| a.code == "connected_unimodal_hpd_region")
        );
        let (raw_1c, parsed_1c) = roundtrip_evidence_json(&rep_1c).expect("1c json");
        assert_evidence_contract(&rep_1c, &raw_1c, &parsed_1c);

        // Zero-straddling posterior ratio reports median as estimate and withholds SD & interval!
        let draws_zero_cross: Vec<f64> = (0..200).map(|_| rng_p.standard_normal()).collect();
        let p_cross = PosteriorEstimate::from_draws(plan_1c, draws_zero_cross, "zero_cross")
            .expect("p_cross");
        let p_cauchy = p_1c.try_div(&p_cross).expect("cauchy");
        let rep_cauchy = p_cauchy
            .evidence(PosteriorIntervalKind::ShortestHpd, 0.95)
            .expect("cauchy evidence");
        assert_close(
            rep_cauchy.estimate,
            p_cauchy.median(),
            1e-15,
            "Cauchy evidence estimate reports posterior median",
        );
        assert!(rep_cauchy.std_error_or_sd.is_none());
        assert!(rep_cauchy.interval.is_none());
        assert!(
            rep_cauchy
                .verified_checks
                .iter()
                .any(|c| c.code == "denominator_sign_stability"
                    && c.outcome == CheckOutcome::Withheld)
        );
        let (raw_cauchy, parsed_cauchy) =
            roundtrip_evidence_json(&rep_cauchy).expect("cauchy json");
        assert_evidence_contract(&rep_cauchy, &raw_cauchy, &parsed_cauchy);
    }

    #[test]
    fn p1_e1_round1_audit_regressions_stuck_chains_summarize_scale_and_pullback() {
        // 1a. Constant multi-chain stuck at 1.0..=8.0 with non-power-of-two half-chain length (D=50 -> n=25):
        // must bypass 1-ULP FFT division residual and report exact ess_bulk == 1.0 and ess_basic == 1.0.
        let plan_8x50 = PosteriorDrawPlan::new(8, 50, 20, 1, Some(11), "nuts", 0).expect("8x50");
        let mut stuck_8x50 = Vec::with_capacity(8 * 50);
        for c in 0..8 {
            stuck_8x50.extend(std::iter::repeat_n((c + 1) as f64, 50));
        }
        let p_stuck_8 =
            PosteriorEstimate::from_draws(plan_8x50, stuck_8x50.clone(), "stuck_8x50").expect("p8");
        assert!(p_stuck_8.r_hat().expect("r_hat").is_infinite());
        assert_close(
            p_stuck_8.ess_bulk().expect("ess_bulk"),
            1.0,
            1e-15,
            "8x50 ess_bulk",
        );
        assert_close(
            statoxide::infer::ess_basic_matrix(&stuck_8x50, 8, 50).expect("ess_basic"),
            1.0,
            1e-15,
            "8x50 ess_basic",
        );

        // 1b. Non-dyadic stuck chains [0.1, 0.4, 0.9, 1.7] at C=4, D=50: ess_basic == 1.0 and mcse_mean == sd.
        let plan_4x50 = PosteriorDrawPlan::new(4, 50, 10, 1, Some(12), "hmc", 0).expect("4x50");
        let levels = [0.1_f64, 0.4, 0.9, 1.7];
        let mut stuck_4x50 = Vec::with_capacity(4 * 50);
        for &lv in &levels {
            stuck_4x50.extend(std::iter::repeat_n(lv, 50));
        }
        let p_stuck_4 =
            PosteriorEstimate::from_draws(plan_4x50, stuck_4x50.clone(), "stuck_4x50").expect("p4");
        assert_close(
            statoxide::infer::ess_basic_matrix(&stuck_4x50, 4, 50).expect("4x50 ess_basic"),
            1.0,
            1e-15,
            "4x50 ess_basic",
        );
        assert_close(
            p_stuck_4.ess_bulk().expect("4x50 ess_bulk"),
            1.0,
            1e-15,
            "4x50 ess_bulk",
        );
        let sd_4 = p_stuck_4.sd();
        let mcse_4 = p_stuck_4
            .mcse_mean()
            .expect("4x50 mcse_mean")
            .expect("some");
        assert_close(mcse_4, sd_4, 1e-14 * sd_4, "4x50 mcse_mean == sd");

        // 1c. Extreme range spanning [-1.7e308, +1.7e308] (C=2, D=4):
        //  - Non-mixing half-chains [-1.7e308, -1.7e308, 1.7e308, 1.7e308] have true ESS = 1.0,
        //    so MCSE = SD / sqrt(1) = 1.817e308 legitimately overflows f64 (Err(NumericalInstability)).
        //  - Mixing half-chains [-1.7e308, 1.7e308, -1.7e308, 1.7e308] also have SD = 1.817e308 > f64::MAX,
        //    yet normalized mcse_mean = (rms / sqrt(ess)) * max_abs stays strictly finite and exact!
        let plan_ext = PosteriorDrawPlan::new(2, 4, 0, 1, None, "test", 0).expect("ext plan");
        let stuck_ext = vec![
            -1.7e308, -1.7e308, 1.7e308, 1.7e308, -1.7e308, -1.7e308, 1.7e308, 1.7e308,
        ];
        assert_close(
            statoxide::infer::ess_basic_matrix(&stuck_ext, 2, 4).expect("stuck ext ess"),
            1.0,
            1e-15,
            "1c stuck half-chains exact ESS = 1.0",
        );
        let p_stuck_ext =
            PosteriorEstimate::from_draws(plan_ext.clone(), stuck_ext, "stuck_ext").expect("se");
        assert!(matches!(
            p_stuck_ext.mcse_mean(),
            Err(SoError::NumericalInstability(_))
        ));

        let mix_ext = vec![
            -1.7e308, 1.7e308, -1.7e308, 1.7e308, -1.7e308, 1.7e308, -1.7e308, 1.7e308,
        ];
        let p_ext = PosteriorEstimate::from_draws(plan_ext, mix_ext, "mix_ext").expect("p_ext");
        assert!(p_ext.sd().is_infinite());
        let mcse_ext = p_ext
            .mcse_mean()
            .expect("finite normalized mcse_mean")
            .expect("some");
        let mcse_sd_ext = p_ext
            .mcse_sd()
            .expect("finite normalized mcse_sd")
            .expect("some");
        assert!(mcse_ext.is_finite() && mcse_ext > 0.0);
        assert!(mcse_sd_ext.is_finite() && mcse_sd_ext >= 0.0);
        let unit_draws = vec![-1.7, 1.7, -1.7, 1.7, -1.7, 1.7, -1.7, 1.7];
        let unit_plan = PosteriorDrawPlan::new(2, 4, 0, 1, None, "test", 0).expect("unit plan");
        let p_unit = PosteriorEstimate::from_draws(unit_plan, unit_draws, "unit").expect("p_unit");
        let mcse_unit = p_unit.mcse_mean().expect("unit mcse").expect("some");
        assert_close(
            mcse_ext / 1.0e308,
            mcse_unit,
            1e-12 * mcse_unit,
            "1c normalized mcse_mean scale equivariance at 1.7e308",
        );

        // 2a. `so_bayes::summarize` scale equivariance at 1e-200 and 1e200 with 0-ULP PosteriorEstimate parity
        // and lossless PosteriorSummary serde_json round-trip!
        let target = ClosureLogDensity::new(1, |z: &[f64], grad: &mut [f64]| {
            let d = z[0] - 2.0;
            grad[0] = -d;
            Ok(-0.5 * d * d)
        })
        .expect("target")
        .with_names(vec!["mu".to_owned()])
        .expect("names");
        let idata_base = sample_nuts(
            &target,
            &NutsConfig {
                n_chains: 2,
                n_warmup: 50,
                n_draws: 40,
                max_treedepth: 6,
                seed: 101,
                compute_log_lik: false,
                ..NutsConfig::default()
            },
        )
        .expect("nuts base");
        let base_sum = summarize(&idata_base, 0.95).expect("base summarize");
        let base_row = base_sum.get("mu").expect("mu row");

        for scale in [1.0e-200_f64, 1.0e200] {
            let mut scaled_idata = idata_base.clone();
            for ch in &mut scaled_idata.draws {
                for draw in ch {
                    for v in draw {
                        *v *= scale;
                    }
                }
            }
            let s_sum = summarize(&scaled_idata, 0.95).expect("scaled summarize");
            let s_row = s_sum.get("mu").expect("scaled mu row");
            let pe = scaled_idata.posterior_estimate("mu").expect("pe");
            assert_eq!(s_row.mean.to_bits(), pe.mean().to_bits());
            assert_eq!(s_row.sd.to_bits(), pe.sd().to_bits());
            assert!(s_row.sd.is_finite() && s_row.sd > 0.0);
            assert_close(
                s_row.sd / scale,
                base_row.sd,
                1e-12 * base_row.sd,
                "summarize SD scale equivariance",
            );
            assert_close(
                s_row.mcse_mean / scale,
                base_row.mcse_mean,
                1e-12 * base_row.mcse_mean,
                "summarize mcse_mean scale equivariance",
            );
            let s_json = serde_json::to_string(&s_sum).expect("serialize PosteriorSummary");
            let s_back: PosteriorSummary =
                serde_json::from_str(&s_json).expect("deserialize PosteriorSummary");
            let b_row = s_back.get("mu").expect("back mu row");
            assert!(b_row.sd.is_finite() && b_row.sd > 0.0);
            assert_close(
                b_row.sd / scale,
                s_row.sd / scale,
                1e-12 * base_row.sd,
                "PosteriorSummary serde round-trip",
            );
        }

        // 2b. Malformed/ragged JSON InferenceData deserialization fails loudly with Err (no panic!),
        // and ragged post-construction draws fail cleanly on summarize / param_chains / param_flat / posterior_estimate.
        let mut bad_json: serde_json::Value = serde_json::to_value(&idata_base).expect("to_value");
        if let Some(chains_arr) = bad_json
            .get_mut("draws")
            .and_then(serde_json::Value::as_array_mut)
            && let Some(first_ch) = chains_arr
                .first_mut()
                .and_then(serde_json::Value::as_array_mut)
            && let Some(first_row) = first_ch
                .first_mut()
                .and_then(serde_json::Value::as_array_mut)
        {
            first_row.clear();
        }
        let bad_str = serde_json::to_string(&bad_json).expect("bad_str");
        assert!(
            serde_json::from_str::<InferenceData>(&bad_str).is_err(),
            "ragged InferenceData JSON must fail deserialization cleanly"
        );

        let mut ragged_idata = idata_base.clone();
        ragged_idata.draws[0][0].clear();
        assert!(matches!(
            summarize(&ragged_idata, 0.95),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            ragged_idata.param_chains("mu"),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            ragged_idata.param_flat("mu"),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            ragged_idata.posterior_estimate("mu"),
            Err(SoError::DimensionMismatch { .. })
        ));

        // 3. External UpstreamPullback using Estimate::from_contributions(..., 0.0, ...) still gets
        // defensively tagged by GeneratedColumn::pullback so EvidenceReport emits `upstream_stage_pullback`.
        struct CustomExternalPullback {
            rows: Rows,
        }
        impl UpstreamPullback for CustomExternalPullback {
            fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
                let n = adjoint.len();
                let mean_a = adjoint.iter().sum::<f64>() / (n as f64);
                let contrib: Vec<f64> = adjoint.iter().map(|&a| (a - mean_a) * 0.05).collect();
                Estimate::from_contributions(&self.rows, 0.0, &contrib, "custom_stage1")
            }
        }

        let ids_ext: Vec<i64> = (0..12).collect();
        let sample_ext = Sample::new(&ids_ext, None).expect("sample_ext");
        let rows_ext = sample_ext.rows();
        let gen_col = GeneratedColumn::new(
            rows_ext.clone(),
            vec![1.0, 2.0, 1.5, 2.5, 1.2, 2.8, 1.9, 2.1, 1.4, 2.6, 1.7, 2.3],
            "custom_gen_mean",
            Arc::new(CustomExternalPullback {
                rows: rows_ext.clone(),
            }),
        )
        .expect("gen_col");
        let mean_gen = mean_generated(&gen_col).expect("mean_generated");
        let rep_custom = mean_gen
            .evidence(&InferenceRequest::new(InferenceVcov::Hc0))
            .expect("custom evidence");
        assert!(
            rep_custom
                .verified_checks
                .iter()
                .any(|c| c.code == "upstream_stage_pullback" && c.outcome == CheckOutcome::Passed),
            "external UpstreamPullback must emit upstream_stage_pullback check"
        );
        let (raw_ext, parsed_ext) = roundtrip_evidence_json(&rep_custom).expect("custom json");
        assert_evidence_contract(&rep_custom, &raw_ext, &parsed_ext);
    }
}
