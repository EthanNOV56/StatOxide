"""statoxide: thin Python surface over the native Rust `statoxide._core` extension."""

from __future__ import annotations

import sys as _sys
from collections.abc import Mapping as _Mapping

from . import bayes_dsl as bayes_dsl
from ._core import (
    StatOxideError,
    SummaryTable,
    bayes,
    causal,
    dist,
    etable,
    formula,
    infer,
    ingest_table_summary,
    learners,
    linalg,
    multivar,
    optim,
    panel,
    post,
    reg,
    special,
    stats,
    survival,
    tsa,
    version,
)
from ._core import __version__ as __version__

for _sub_name, _sub_mod in (
    ("special", special),
    ("dist", dist),
    ("linalg", linalg),
    ("formula", formula),
    ("optim", optim),
    ("infer", infer),
    ("post", post),
    ("stats", stats),
    ("reg", reg),
    ("panel", panel),
    ("tsa", tsa),
    ("learners", learners),
    ("causal", causal),
    ("survival", survival),
    ("multivar", multivar),
    ("bayes", bayes),
):
    _sys.modules.setdefault(f"{__name__}.{_sub_name}", _sub_mod)

for _mapping_cls in (
    reg.LinearResult,
    reg.GlmResult,
    panel.FeOlsResult,
    panel.IvResult,
    survival.CoxPhResult,
    survival.AftResult,
    infer.EstimateVec,
    infer.JointVcovReport,
    infer.JointWaldResult,
    infer.SimultaneousCiResult,
    infer.InferenceComparison,
    learners.HistGbdtRegressor,
    learners.HistGbdtClassifier,
    learners.HistGbdtSurvival,
    learners.TreeShapValues,
    learners.TreeShapInteractions,
):
    _Mapping.register(_mapping_cls)

__all__ = [
    "StatOxideError",
    "SummaryTable",
    "bayes",
    "bayes_dsl",
    "causal",
    "dist",
    "etable",
    "formula",
    "infer",
    "ingest_table_summary",
    "learners",
    "linalg",
    "multivar",
    "optim",
    "panel",
    "post",
    "reg",
    "special",
    "stats",
    "survival",
    "tsa",
    "version",
]
