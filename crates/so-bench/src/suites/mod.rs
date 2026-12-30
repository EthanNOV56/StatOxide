//! Registry of all 17 StatOxide Layer-1 benchmark suites (8 kernel + 9 domain).

use crate::harness::{BenchCaseResult, RunConfig};

pub(crate) mod autodiff;
pub(crate) mod bayes;
pub(crate) mod causal;
pub(crate) mod core;
pub(crate) mod dist;
pub(crate) mod formula;
pub(crate) mod infer;
pub(crate) mod learners;
pub(crate) mod linalg;
pub(crate) mod multivar;
pub(crate) mod optim;
pub(crate) mod panel;
pub(crate) mod reg;
pub(crate) mod spatial;
pub(crate) mod special;
pub(crate) mod stats;
pub(crate) mod survey;
pub(crate) mod survival;
pub(crate) mod tsa;

/// Metadata and entrypoint for one registered crate benchmark suite.
pub(crate) struct SuiteEntry {
    pub(crate) short_name: &'static str,
    pub(crate) crate_name: &'static str,
    pub(crate) tier: &'static str,
    pub(crate) run_fn: fn(&RunConfig) -> Result<Vec<BenchCaseResult>, String>,
}

/// All 17 non-surface StatOxide suites in canonical architectural order.
pub(crate) const SUITES: &[SuiteEntry] = &[
    // Kernel tier (8)
    SuiteEntry {
        short_name: "core",
        crate_name: "so-core",
        tier: "kernel",
        run_fn: core::run,
    },
    SuiteEntry {
        short_name: "special",
        crate_name: "so-special",
        tier: "kernel",
        run_fn: special::run,
    },
    SuiteEntry {
        short_name: "linalg",
        crate_name: "so-linalg",
        tier: "kernel",
        run_fn: linalg::run,
    },
    SuiteEntry {
        short_name: "autodiff",
        crate_name: "so-autodiff",
        tier: "kernel",
        run_fn: autodiff::run,
    },
    SuiteEntry {
        short_name: "optim",
        crate_name: "so-optim",
        tier: "kernel",
        run_fn: optim::run,
    },
    SuiteEntry {
        short_name: "dist",
        crate_name: "so-dist",
        tier: "kernel",
        run_fn: dist::run,
    },
    SuiteEntry {
        short_name: "formula",
        crate_name: "so-formula",
        tier: "kernel",
        run_fn: formula::run,
    },
    SuiteEntry {
        short_name: "infer",
        crate_name: "so-infer",
        tier: "kernel",
        run_fn: infer::run,
    },
    // Domain tier (9)
    SuiteEntry {
        short_name: "stats",
        crate_name: "so-stats",
        tier: "domain",
        run_fn: stats::run,
    },
    SuiteEntry {
        short_name: "reg",
        crate_name: "so-reg",
        tier: "domain",
        run_fn: reg::run,
    },
    SuiteEntry {
        short_name: "panel",
        crate_name: "so-panel",
        tier: "domain",
        run_fn: panel::run,
    },
    SuiteEntry {
        short_name: "tsa",
        crate_name: "so-tsa",
        tier: "domain",
        run_fn: tsa::run,
    },
    SuiteEntry {
        short_name: "learners",
        crate_name: "so-learners",
        tier: "domain",
        run_fn: learners::run,
    },
    SuiteEntry {
        short_name: "causal",
        crate_name: "so-causal",
        tier: "domain",
        run_fn: causal::run,
    },
    SuiteEntry {
        short_name: "survival",
        crate_name: "so-survival",
        tier: "domain",
        run_fn: survival::run,
    },
    SuiteEntry {
        short_name: "multivar",
        crate_name: "so-multivar",
        tier: "domain",
        run_fn: multivar::run,
    },
    SuiteEntry {
        short_name: "bayes",
        crate_name: "so-bayes",
        tier: "domain",
        run_fn: bayes::run,
    },
    SuiteEntry {
        short_name: "survey",
        crate_name: "so-survey",
        tier: "domain",
        run_fn: survey::run,
    },
    SuiteEntry {
        short_name: "spatial",
        crate_name: "so-spatial",
        tier: "domain",
        run_fn: spatial::run,
    },
];
