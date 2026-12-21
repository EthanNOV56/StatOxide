"""Three-place Python surface synchronization & smoke tests for `statoxide`."""

from __future__ import annotations

import ast
import importlib
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

import statoxide as so

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_ROOT = REPO_ROOT / "py-statoxide"
SO_PY_SRC = REPO_ROOT / "crates" / "so-py" / "src"

EXPECTED_SUBMODULES = (
    "special",
    "dist",
    "linalg",
    "formula",
    "optim",
    "infer",
    "stats",
    "reg",
    "panel",
    "tsa",
    "learners",
    "causal",
    "survival",
    "multivar",
    "bayes",
)

EXPECTED_PY_SUBMODULES = ("bayes_dsl",)


def _registered_pyclasses(path: Path) -> set[str]:
    source = path.read_text(encoding="utf-8")
    rust_types = set(re.findall(r"\b(?:m|sub)\.add_class::<(\w+)>\(\)\?;", source))
    public_by_rust = {
        rust_type: public_name
        for public_name, rust_type in re.findall(
            r'#\[pyclass\([^\]]*\bname = "([^"]+)"[^\]]*\)\]\s*'
            r"(?:#\[[^\]]+\]\s*)*(?:pub(?:\([^)]+\))?\s+)?struct\s+(\w+)",
            source,
        )
    }
    assert rust_types <= public_by_rust.keys(), (
        f"unmapped PyClass registrations in {path.name}: {rust_types - public_by_rust.keys()}"
    )
    return {public_by_rust[rust_type] for rust_type in rust_types}


def _registered_pyfunctions(path: Path) -> set[str]:
    source = path.read_text(encoding="utf-8")
    return {
        name
        for name in re.findall(
            r"\b(?:m|sub)\.add_function\(\s*wrap_pyfunction!\(\s*"
            r"(?:\w+::)*(\w+),\s*&?(?:m|sub),?\s*\)\?\s*\)\?;",
            source,
        )
        if not name.startswith("_")
    }


def _registered_exceptions(path: Path) -> set[str]:
    source = path.read_text(encoding="utf-8")
    return {
        name
        for name in re.findall(r'm\.add\("(\w+)",\s*py\.get_type::<\w+>\(\)\)\?;', source)
        if not name.startswith("_")
    }


def _registered_submodules(path: Path) -> set[str]:
    source = path.read_text(encoding="utf-8")
    return set(re.findall(r"(\w+)::register\(py,\s*m\)\?;", source))


def _direct_core_imports() -> tuple[set[str], bool]:
    tree = ast.parse((PY_ROOT / "statoxide" / "__init__.py").read_text(encoding="utf-8"))
    public_names: set[str] = set()
    has_version_dunder = False
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module == "_core":
            for alias in node.names:
                bound = alias.asname or alias.name
                if bound == "__version__":
                    has_version_dunder = True
                elif not bound.startswith("_"):
                    public_names.add(bound)
    return public_names, has_version_dunder


def _pyi_surface(pyi_path: Path) -> tuple[set[str], list[str], bool]:
    tree = ast.parse(pyi_path.read_text(encoding="utf-8"))
    declared: set[str] = set()
    all_list: list[str] | None = None
    has_version_dunder = False
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                declared.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and node.module is None:
            for alias in node.names:
                bound = alias.asname or alias.name
                if not bound.startswith("_"):
                    declared.add(bound)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__version__"
        ):
            has_version_dunder = True
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__all__"
        ):
            val = ast.literal_eval(node.value)
            assert isinstance(val, list) and all(isinstance(x, str) for x in val)
            all_list = val
    assert all_list is not None, f"{pyi_path.name} must define __all__"
    return declared, all_list, has_version_dunder


def test_three_place_surface_sync() -> None:
    """Verify exact 3-place sync across `so-py/src/*.rs`, `__init__.py`, and `*.pyi`."""
    import statoxide._core as core_module

    lib_rs = SO_PY_SRC / "lib.rs"
    rust_submods = _registered_submodules(lib_rs)
    assert rust_submods == set(EXPECTED_SUBMODULES)

    rust_registered = (
        _registered_pyclasses(lib_rs)
        | _registered_pyfunctions(lib_rs)
        | _registered_exceptions(lib_rs)
        | rust_submods
    )
    runtime_core = {name for name in dir(core_module) if not name.startswith("_")}
    init_imported, init_has_ver = _direct_core_imports()
    init_all_list = list(so.__all__)
    init_all = set(init_all_list)
    pyi_declared, pyi_all_list, pyi_has_ver = _pyi_surface(PY_ROOT / "statoxide" / "__init__.pyi")
    pyi_all = set(pyi_all_list)

    assert init_has_ver, "statoxide/__init__.py must re-export __version__ from ._core"
    assert pyi_has_ver, "statoxide/__init__.pyi must annotate __version__: str"
    assert runtime_core == rust_registered
    assert init_imported == runtime_core
    assert len(init_all_list) == len(init_all), "duplicate entries in statoxide.__all__"
    assert init_all == init_imported | set(EXPECTED_PY_SUBMODULES)
    assert pyi_declared == init_all
    assert len(pyi_all_list) == len(pyi_all), "duplicate entries in __init__.pyi __all__"
    assert pyi_all == init_all
    assert init_all == {
        "StatOxideError",
        "version",
        "ingest_table_summary",
        *EXPECTED_SUBMODULES,
        *EXPECTED_PY_SUBMODULES,
    }
    for py_sub in EXPECTED_PY_SUBMODULES:
        assert getattr(so, py_sub) is importlib.import_module(f"statoxide.{py_sub}")

    # Verify exact 3-place sync for every mounted submodule
    for sub_name in EXPECTED_SUBMODULES:
        rs_path = SO_PY_SRC / f"{sub_name}.rs"
        pyi_path = PY_ROOT / "statoxide" / f"{sub_name}.pyi"
        assert rs_path.is_file(), f"missing Rust submodule {rs_path}"
        assert pyi_path.is_file(), f"missing type stub {pyi_path}"

        rust_exports = _registered_pyclasses(rs_path) | _registered_pyfunctions(rs_path)
        core_sub = getattr(core_module, sub_name)
        top_sub = getattr(so, sub_name)
        imported_sub = importlib.import_module(f"statoxide.{sub_name}")
        assert core_sub is top_sub is imported_sub

        runtime_exports = {name for name in dir(top_sub) if not name.startswith("_")}
        stub_declared, stub_all_list, _ = _pyi_surface(pyi_path)
        stub_all = set(stub_all_list)

        assert runtime_exports == rust_exports, (
            f"submodule `{sub_name}` runtime vs Rust mismatch: "
            f"extra={runtime_exports - rust_exports}, missing={rust_exports - runtime_exports}"
        )
        assert len(stub_all_list) == len(stub_all), f"duplicate entries in {sub_name}.pyi __all__"
        assert stub_declared == rust_exports, f"submodule `{sub_name}` stub decls vs Rust mismatch"
        assert stub_all == rust_exports, f"submodule `{sub_name}` stub __all__ vs Rust mismatch"


def test_infer_class_member_and_text_signature_parity() -> None:
    """Verify every `statoxide.infer` class matches `infer.pyi` members and exposes signatures."""
    import inspect

    pyi_path = PY_ROOT / "statoxide" / "infer.pyi"
    tree = ast.parse(pyi_path.read_text(encoding="utf-8"))
    stub_classes: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            members = {
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not item.name.startswith("_")
            }
            stub_classes[node.name] = members

    assert stub_classes, "expected class definitions in infer.pyi"
    for cls_name, expected_members in stub_classes.items():
        cls = getattr(so.infer, cls_name)
        runtime_members = {name for name in dir(cls) if not name.startswith("_")}
        assert runtime_members == expected_members, (
            f"statoxide.infer.{cls_name} runtime vs infer.pyi member mismatch: "
            f"extra={runtime_members - expected_members}, "
            f"missing={expected_members - runtime_members}"
        )

    # Every callable method on the primary handle classes and every module function must expose
    # an inspectable `__text_signature__`.
    for cls_name in ("Sample", "OlsStage", "LogitStage", "GeneratedColumn", "Estimate"):
        cls = getattr(so.infer, cls_name)
        for member_name in stub_classes[cls_name]:
            attr = getattr(cls, member_name)
            if callable(attr):
                sig_text = getattr(attr, "__text_signature__", None)
                assert sig_text is not None, (
                    f"statoxide.infer.{cls_name}.{member_name} is missing __text_signature__"
                )
                sig = inspect.signature(attr)
                assert sig is not None

    for fn_name in ("sample", "sample_from_ids", "mean_generated", "residual_mean_values"):
        fn = getattr(so.infer, fn_name)
        assert getattr(fn, "__text_signature__", None) is not None, (
            f"statoxide.infer.{fn_name} is missing __text_signature__"
        )
        assert inspect.signature(fn) is not None


def test_version_and_exception_runtime_contract() -> None:
    import statoxide._core as core_module

    cargo_ver = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"][
        "package"
    ]["version"]
    pyproject_ver = tomllib.loads((PY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["version"]
    cargo_pep440 = re.sub(
        r"-(alpha|beta|rc)\.(\d+)$",
        lambda m: {"alpha": "a", "beta": "b", "rc": "rc"}[m.group(1)] + m.group(2),
        cargo_ver,
    )

    assert so.__version__ == core_module.__version__ == cargo_ver
    assert so.version() == cargo_ver
    assert cargo_pep440 == pyproject_ver
    assert issubclass(so.StatOxideError, RuntimeError)


def test_special_submodule_scalar_array_and_broadcast() -> None:
    from statoxide.special import autocovariance_fft, betainc, lgamma, norm_cdf, norm_ppf

    assert abs(lgamma(5.0) - np.log(24.0)) < 1e-14
    arr = np.array([-1.96, 0.0, 1.96], dtype=np.float64)
    cdfs = norm_cdf(arr)
    assert isinstance(cdfs, np.ndarray)
    assert np.allclose(norm_ppf(cdfs), arr, atol=1e-12)

    # Scalar + array broadcasting
    bi = betainc(2.0, 3.0, np.array([0.2, 0.5, 0.8]))
    assert bi.shape == (3,)
    assert np.allclose(bi, [0.1808, 0.6875, 0.9728], atol=1e-12)

    acov = autocovariance_fft(np.array([1.0, 2.0, 3.0, 4.0]))
    assert acov.shape == (4,)
    assert abs(acov[0] - 1.25) < 1e-13


def test_dist_submodule_continuous_discrete_and_multivariate() -> None:
    continuous_cases = [
        ("normal", {"mu": 1.0, "sigma": 2.0}, [1.0, 2.0]),
        ("student_t", {"df": 5.0}, [0.0, 1.5]),
        ("noncentral_t", {"df": 5.0, "nc": 1.2}, [0.5, 2.0]),
        ("chi2", {"df": 4.0}, [1.0, 4.0]),
        ("noncentral_chi2", {"df": 4.0, "nc": 2.0}, [2.0, 6.0]),
        ("f", {"df1": 4.0, "df2": 10.0}, [0.5, 2.0]),
        ("noncentral_f", {"df1": 4.0, "df2": 10.0, "nc": 2.0}, [1.0, 3.0]),
        ("gamma", {"shape": 2.5, "rate": 1.5}, [0.5, 2.0]),
        ("invgamma", {"shape": 3.0, "scale": 2.0}, [0.5, 1.5]),
        ("beta", {"alpha": 2.0, "beta": 3.0}, [0.2, 0.7]),
        ("weibull", {"shape": 1.5, "scale": 2.0}, [0.5, 2.0]),
        ("loglogistic", {"shape": 2.5, "scale": 1.5}, [0.5, 2.0]),
        ("invgauss", {"mu": 1.5, "lambda": 2.0}, [0.5, 2.0]),
        ("skewnorm", {"loc": 0.0, "scale": 1.0, "alpha": 2.0}, [-0.5, 1.0]),
        ("hansen_skew_t", {"nu": 6.0, "lambda": -0.2}, [-0.5, 0.5]),
        ("ged", {"loc": 0.0, "scale": 1.0, "beta": 1.5}, [-0.5, 1.0]),
        ("gev", {"loc": 0.0, "scale": 1.0, "shape": 0.1}, [-0.5, 1.0]),
        ("gpd", {"loc": 0.0, "scale": 1.0, "shape": 0.2}, [0.5, 2.0]),
        ("vonmises", {"mu": 0.0, "kappa": 2.0}, [-1.0, 1.0]),
        ("laplace", {"loc": 0.0, "scale": 1.5}, [-1.0, 1.0]),
        ("logistic", {"loc": 0.0, "scale": 1.0}, [-1.0, 1.0]),
        ("lognormal", {"mu": 0.0, "sigma": 0.5}, [0.5, 2.0]),
        ("cauchy", {"loc": 0.0, "scale": 1.0}, [-1.0, 1.0]),
        ("pareto", {"scale": 1.0, "shape": 3.0}, [1.5, 3.0]),
        ("gumbel", {"loc": 0.0, "scale": 1.0}, [-0.5, 1.5]),
        ("rayleigh", {"scale": 1.5}, [0.5, 2.0]),
    ]
    for name, params, xs in continuous_cases:
        res = so.dist.eval_continuous(name, params, xs, [0.25, 0.75])
        assert np.all(np.isfinite(res["pdf"])), f"{name} pdf"
        assert np.allclose(res["cdf"] + res["sf"], 1.0, atol=1e-11), f"{name} cdf+sf"
        assert np.all(np.isfinite(res["ppf"])), f"{name} ppf"
        assert np.all(np.isfinite(res["isf"])), f"{name} isf"

    discrete_cases = [
        ("bernoulli", {"p": 0.3}, [0, 1]),
        ("binomial", {"n": 10, "p": 0.4}, [2, 5]),
        ("betabinom", {"n": 10, "alpha": 2.0, "beta": 3.0}, [2, 5]),
        ("poisson", {"lambda": 3.5}, [0, 3, 5]),
        ("negbin", {"r": 4.0, "p": 0.5}, [0, 3, 6]),
        ("zip", {"pi": 0.2, "lambda": 3.0}, [0, 2, 4]),
        ("zinb", {"pi": 0.2, "r": 4.0, "p": 0.5}, [0, 2, 5]),
        ("geometric", {"p": 0.3}, [1, 3, 5]),
        ("hypergeom", {"population": 20, "successes": 7, "draws": 5}, [1, 3]),
        ("skellam", {"mu1": 3.0, "mu2": 2.0}, [-1, 0, 2]),
        ("zipf", {"a": 2.5}, [1, 2, 4]),
        ("cmp", {"lambda": 2.0, "nu": 1.2}, [0, 2, 4]),
    ]
    for name, params, ks in discrete_cases:
        res = so.dist.eval_discrete(name, params, ks, [0.25, 0.75])
        assert np.all(np.isfinite(res["pmf"])), f"{name} pmf"
        assert np.allclose(res["cdf"] + res["sf"], 1.0, atol=1e-11), f"{name} cdf+sf"

    mv = so.dist.eval_multivariate(
        "mvn",
        {"mean": [0.0, 0.0], "cov": [[1.0, 0.2], [0.2, 2.0]]},
        [0.0, 0.0],
    )
    assert np.isfinite(mv["log_pdf"])
    assert mv["mean"].shape == (2,)
    assert mv["cov"].shape == (2, 2)

    mvt = so.dist.eval_multivariate(
        "mvt",
        {"loc": [0.0, 0.0], "scale": [[1.0, 0.2], [0.2, 2.0]], "df": 5.0},
        [[0.0, 0.0], [1.0, -0.5]],
    )
    assert mvt["log_pdf"].shape == (2,)

    diri = so.dist.eval_multivariate("dirichlet", {"alpha": [2.0, 3.0, 4.0]}, [0.2, 0.3, 0.5])
    assert np.isfinite(diri["log_pdf"])

    wish = so.dist.eval_multivariate("wishart", {"df": 5.0, "scale": np.eye(2)}, np.eye(2))
    assert np.isfinite(wish["log_pdf"])

    lkj = so.dist.eval_multivariate("lkj_cholesky", {"dim": 2, "eta": 2.0}, np.eye(2))
    assert np.isfinite(lkj["log_pdf"])


def test_linalg_formula_and_optim_submodules() -> None:
    # C-contiguous, Fortran-contiguous, and non-contiguous strided views in linalg
    x_c = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]], dtype=np.float64)
    x_f = np.asfortranarray(x_c)
    x_padded = np.zeros((8, 4), dtype=np.float64)
    x_padded[::2, ::2] = x_c
    x_strided = x_padded[::2, ::2]
    y = np.array([3.0, 5.0, 7.0, 9.0], dtype=np.float64)
    res_c = so.linalg.col_piv_qr_ls(x_c, y)
    res_f = so.linalg.col_piv_qr_ls(x_f, y)
    res_s = so.linalg.col_piv_qr_ls(x_strided, y)
    assert res_c["rank"] == 2
    assert np.allclose(res_c["beta"], [1.0, 2.0], atol=1e-12)
    assert np.allclose(res_f["beta"], res_c["beta"], atol=1e-14)
    assert np.allclose(res_s["beta"], res_c["beta"], atol=1e-14)
    assert abs(np.sum(res_c["hat_diag"]) - 2.0) < 1e-12

    a_spd = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64)
    assert abs(so.linalg.cholesky_logdet(a_spd) - np.log(11.0)) < 1e-13
    evals, evecs = so.linalg.sym_eig(a_spd)
    assert np.allclose(evecs @ np.diag(evals) @ evecs.T, a_spd, atol=1e-12)
    pinv = so.linalg.svd_pinv(x_c)
    assert np.allclose(pinv @ x_c, np.eye(2), atol=1e-12)
    # The two rows give the intercept and slope weights for x = 1, 2, 3, 4.
    expected = [[1.0, 0.5, 0.0, -0.5], [-0.3, -0.1, 0.1, 0.3]]
    for result in (pinv, so.linalg.svd_pinv(x_f)):
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-13)
    with pytest.raises(so.StatOxideError, match="invalid input"):
        so.linalg.svd_pinv(x_f, tol=-1.0)
    with pytest.raises(so.StatOxideError, match="non-finite input"):
        so.linalg.svd_pinv(x_c, tol=np.nan)
    with pytest.raises(ValueError, match="tol"):
        so.linalg.svd_rank(x_c, tol=np.inf)
    lyap_a = np.array([[0.5, 0.1], [0.0, 0.4]], dtype=np.float64)
    lyap_q = np.eye(2)
    lyap_x = so.linalg.solve_discrete_lyapunov(lyap_a, lyap_q)
    assert np.allclose(lyap_a @ lyap_x @ lyap_a.T + lyap_q, lyap_x, atol=1e-12)
    banded_sol = so.linalg.solve_banded_spd([[4.0, 4.0, 4.0], [-1.0, -1.0]], [3.0, 2.0, 3.0])
    assert np.allclose(banded_sol, [1.0, 1.0, 1.0], atol=1e-12)

    # Basis constructors
    grid = np.linspace(0.0, 1.0, 25)
    bs = so.formula.bspline_basis(grid, df=5, degree=3, include_intercept=True)
    assert bs.shape == (25, 5)
    assert np.allclose(bs.sum(axis=1), 1.0, atol=1e-12)
    ns = so.formula.natural_spline_basis(grid, df=4, include_intercept=False)
    assert ns.shape == (25, 4)
    poly = so.formula.poly_basis(grid, degree=3, raw=False)
    assert np.allclose(poly.T @ poly, np.eye(3), atol=1e-12)

    # Optim solvers (LP, Quantile LP, QP, ElasticNet)
    lp = so.optim.solve_lp(
        c=[-1.0, -2.0, 0.0, 0.0],
        a=[[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]],
        b=[4.0, 2.0],
    )
    assert lp["converged"]
    assert np.allclose(lp["x"][:2], [0.0, 4.0], atol=1e-6)

    qres = so.optim.solve_quantile_lp(x_c, y, 0.5)
    assert qres["converged"]
    assert np.allclose(qres["coef"], [1.0, 2.0], atol=1e-6)

    qp = so.optim.solve_qp(
        h=np.eye(2),
        c=[-1.0, -3.0],
        a_eq=[[1.0, 1.0]],
        b_eq=[1.0],
        g_ineq=-np.eye(2),
        h_ineq=[0.0, 0.0],
    )
    assert qp["converged"]
    assert np.allclose(qp["x"], [0.0, 1.0], atol=1e-8)

    en = so.optim.solve_elastic_net_cd(x_c[:, 1:2], y, lam=0.0, alpha=1.0, standardize=True)
    assert en["converged"]
    assert abs(en["intercept"] - 1.0) < 1e-6
    assert abs(en["coef"][0] - 2.0) < 1e-6

    # Native kernel errors raise StatOxideError
    with pytest.raises(so.StatOxideError):
        so.linalg.cholesky_logdet(np.array([[1.0, 2.0], [2.0, 1.0]]))


@pytest.mark.parametrize("product", ["kronecker", "khatri_rao"])
def test_linalg_product_overflow_raises_statoxide_error(product: str) -> None:
    largest = np.array([[np.finfo(np.float64).max]])
    with pytest.raises(so.StatOxideError, match="numerical instability"):
        getattr(so.linalg, product)(largest, np.array([[2.0]]))


def test_stats_and_reg_submodules_smoke() -> None:
    rng = np.random.default_rng(2026)
    x = rng.normal(0.0, 1.0, size=60)
    y = rng.normal(1.5, 1.0, size=60)

    desc = so.stats.describe(x)
    assert desc["count"] == 60
    assert abs(so.stats.quantile(x, 0.5, method="r7") - desc["median"]) < 1e-14

    tt = so.stats.t_test_ind(x, y, equal_var=False)
    assert tt["p_value"] < 0.05
    sw = so.stats.shapiro_wilk(x)
    assert 0.0 < sw["statistic"] <= 1.0

    adj = so.stats.adjust_pvalues([0.001, 0.02, 0.4], alpha=0.05, method="bh")
    assert adj["rejected"].tolist() == [True, True, False]

    kde = so.stats.kde1d_eval(x, method="fft", bw="silverman", n_grid=128)
    assert kde["grid"].shape == (128,)
    assert kde["density"].shape == (128,)

    n = 80
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y_lin = 1.0 + 2.0 * x1 - 1.5 * x2 + rng.normal(0.0, 0.3, size=n)
    X = np.column_stack([np.ones(n), x1, x2])

    ols = so.reg.fit_ols(X, y_lin, vcov_kind="hc3")
    assert np.allclose(ols["coefficients"], [1.0, 2.0, -1.5], atol=0.25)
    assert ols["vcov"].shape == (3, 3)
    assert "Linear Regression Results" in ols["summary"]

    ols_f = so.reg.fit_ols_formula("y ~ x1 + x2", {"y": y_lin, "x1": x1, "x2": x2}, vcov_kind="hc1")
    assert np.allclose(ols_f["coefficients"], ols["coefficients"], atol=1e-12)
    assert ols_f["col_names"] == ["(Intercept)", "x1", "x2"]

    y_bin = (1.0 / (1.0 + np.exp(-(0.2 + 1.2 * x1 - 0.8 * x2))) > rng.uniform(size=n)).astype(float)
    glm = so.reg.fit_glm(X, y_bin, family="binomial", link="logit")
    assert glm["converged"]
    assert glm["ame"] is not None

    groups = np.arange(n) % 10
    lmm = so.reg.fit_lmm(X, y_lin, np.ones((n, 1)), groups, reml=True)
    assert lmm["converged"]
    assert lmm["n_groups"] == 10

    qr = so.reg.fit_quantreg(X, y_lin, tau=0.5)
    assert qr["converged"]
    assert np.allclose(qr["coefficients"], [1.0, 2.0, -1.5], atol=0.35)


def test_panel_and_tsa_submodules_smoke() -> None:
    rng = np.random.default_rng(2026)

    # Panel smoke: 2-way FE + formula + IV + RDD
    n_ent, n_t = 25, 6
    n = n_ent * n_t
    ent = np.repeat(np.arange(n_ent), n_t)
    tim = np.tile(np.arange(n_t), n_ent)
    z = rng.normal(size=n)
    u = rng.normal(0.0, 0.2, size=n)
    x = 0.8 * z + 0.3 * u + rng.normal(0.0, 0.3, size=n)
    y = 0.5 * ent + 0.3 * tim + 2.0 * x + u

    fe = so.panel.fit_fe_ols(y, x[:, None], [ent, tim], vcov="clustered", clusters=ent)
    assert abs(fe["coefficients"][0] - 2.0) < 0.25
    assert "HDFE Panel OLS Results" in fe["summary"]

    fe_f = so.panel.fit_fe_ols_formula(
        "y ~ x | ent + tim",
        {"y": y, "x": x, "ent": ent, "tim": tim},
        vcov="clustered",
        clusters="ent",
    )
    assert np.allclose(fe_f["coefficients"], fe["coefficients"], atol=1e-10)

    iv = so.panel.fit_iv(y, x[:, None], z[:, None], fe_groups=[ent, tim], estimator="2sls")
    assert abs(iv["coefficients"][0] - 2.0) < 0.25

    r_var = np.linspace(-1.0, 1.0, 200)
    y_rdd = 1.0 + 0.5 * r_var + 2.0 * (r_var >= 0.0) + rng.normal(0.0, 0.1, size=200)
    rdd = so.panel.fit_rdd(y_rdd, r_var, cutoff=0.0)
    assert abs(rdd["tau_conventional"] - 2.0) < 0.25

    # TSA smoke: ACF, ADF, HP filter, ARIMA, VAR, GARCH, stationary bootstrap
    t_len = 250
    ar1 = np.zeros(t_len)
    for t in range(1, t_len):
        ar1[t] = 0.6 * ar1[t - 1] + 0.5 * rng.normal()
    ac = so.tsa.acf(ar1, nlags=5)
    assert abs(ac["values"][0] - 1.0) < 1e-12
    assert so.tsa.adf_test(ar1, trend="c", lags=1)["statistic"] < -2.5
    assert so.tsa.hp_filter(ar1, lam=1600.0)["trend"].shape == (t_len,)

    arima = so.tsa.fit_arima(ar1, order=(1, 0, 0), forecast_steps=4)
    assert abs(arima["ar_coefs"][0] - 0.6) < 0.25
    assert arima["forecast"]["mean"].shape == (4,)

    y_var = np.zeros((t_len, 2))
    for t in range(1, t_len):
        y_var[t, 0] = 0.5 * y_var[t - 1, 0] + 0.3 * rng.normal()
        y_var[t, 1] = 0.3 * y_var[t - 1, 0] + 0.4 * y_var[t - 1, 1] + 0.3 * rng.normal()
    vfit = so.tsa.fit_var(y_var, lags=1, irf_steps=4, fevd_steps=4, granger_pairs=[([1], [0])])
    assert vfit["is_stable"]
    assert vfit["oirf"]["responses"].shape == (5, 2, 2)
    assert vfit["fevd"].shape == (4, 2, 2)
    assert len(vfit["granger"]) == 1

    garch = so.tsa.fit_garch(ar1, vol="garch", p=1, q=1, dist="normal", forecast_steps=5)
    assert np.isfinite(garch["log_likelihood"])
    assert garch["forecast"]["variance"].shape == (5,)

    sb = so.tsa.stationary_bootstrap_mean_ci(ar1, avg_block_len=5.0, n_boot=200, seed=42)
    assert sb["lower"] < sb["estimate"] < sb["upper"]


def test_wave4_and_wave5_surface_smoke() -> None:
    """Smoke tests for learners, causal, survival, multivar, bayes, and bayes_dsl.Model."""
    from statoxide.bayes_dsl import Model

    assert so.bayes_dsl.Model is Model

    rng = np.random.default_rng(2026)

    # 1. Learners: HistGBDT + GRF CausalForest
    n = 160
    x = rng.normal(size=(n, 3))
    w = (x[:, 0] + rng.normal(scale=0.5, size=n) > 0.0).astype(float)
    tau_true = 1.5 + 0.5 * x[:, 0]
    y = 2.0 * x[:, 0] - x[:, 1] + tau_true * w + rng.normal(scale=0.3, size=n)

    gbdt = so.learners.fit_hist_gbdt_regressor(x, y, n_estimators=30, learning_rate=0.1, seed=42)
    preds = gbdt.predict(x[:10])
    assert preds.shape == (10,) and np.all(np.isfinite(preds))

    cf = so.learners.fit_grf_causal_forest(x, y, w, n_trees=40, seed=42)
    cf_pred = cf.predict(x[:5])
    assert cf_pred["predictions"].shape == (5,)
    assert np.all(cf_pred["std_errors"] >= 0.0)

    # 2. Causal: SCM identification + DoubleML PLR (built-in Rust + Python callback!)
    g = so.causal.CausalGraph.from_edges([("Z", "D"), ("Z", "Y"), ("D", "Y")])
    ident = g.identify("D", "Y")
    assert ident["identified"]
    assert "Z" in ident["adjustment_set"]

    d_cont = 0.5 * x[:, 0] + rng.normal(size=n)
    y_plr = 2.0 * d_cont + 1.5 * x[:, 0] - 0.8 * x[:, 1] + rng.normal(scale=0.4, size=n)
    plr = so.causal.fit_dml_plr(y_plr, d_cont, x, ml_l="ridge", ml_m="ridge", n_folds=3, seed=42)
    assert abs(plr["coef"][0] - 2.0) < 0.25

    class _TinyOls:
        def fit(self, X: np.ndarray, target: np.ndarray) -> _TinyOls:
            X_aug = np.column_stack([np.ones(len(target)), X])
            self._beta = np.linalg.lstsq(X_aug, target, rcond=None)[0]
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            X_aug = np.column_stack([np.ones(X.shape[0]), X])
            return X_aug @ self._beta

    plr_py = so.causal.fit_dml_plr(
        y_plr, d_cont, x, ml_l=_TinyOls, ml_m=_TinyOls, n_folds=3, seed=42
    )
    assert abs(plr_py["coef"][0] - 2.0) < 0.25

    # 3. Survival: Kaplan-Meier + Cox PH + Harrell C-index (`predicted_scores` kwarg)
    t_surv = rng.exponential(scale=np.exp(-0.5 * x[:, 0]), size=n)
    e_surv = (rng.uniform(size=n) < 0.8).astype(float)
    km = so.survival.kaplan_meier(t_surv, e_surv)
    assert km["survival"][0] <= 1.0 and km["survival"][-1] >= 0.0
    cox = so.survival.fit_cox_ph(t_surv, e_surv, x[:, :2])
    assert cox["converged"] and cox["concordance"] > 0.55
    c_idx = so.survival.concordance_index(
        time=t_surv, event=e_surv, predicted_scores=-x[:, 0]
    )
    c_det = so.survival.concordance_index_details(
        time=t_surv, event=e_surv, predicted_scores=-x[:, 0]
    )
    assert abs(c_idx - c_det["c_index"]) < 1e-12 and c_idx > 0.5

    # 4. Multivar: PCA + SEM + GEV
    pca = so.multivar.fit_pca(x, n_components=2)
    assert pca["components"].shape == (3, 2)
    gev = so.multivar.fit_gev(rng.gumbel(loc=10.0, scale=2.0, size=120))
    assert abs(gev["loc"] - 10.0) < 1.0

    # 5. Bayes: Ergonomic `with so.bayes_dsl.Model() as m:` + NUTS + ArviZ summary/PSIS-LOO
    y_norm = rng.normal(loc=3.0, scale=1.0, size=40)
    with so.bayes_dsl.Model() as m:
        mu = m.normal("mu", 0.0, 10.0)
        sigma = m.half_normal("sigma", 5.0)
        m.observe_normal("y", mu, sigma, y_norm)
        assert m.param_names == ["mu", "sigma"]
        assert len(m.unconstrained_names) == 2
        assert m.unconstrained_dim == 2
        assert m.n_obs == len(y_norm)
        assert m.obs_names == ["y"]
        prior_u = m.sample_prior_unconstrained(n_draws=4, seed=42)
        assert prior_u.shape == (4, 2)
        idata = m.sample_nuts(n_draws=200, n_warmup=200, n_chains=2, seed=42)
        pw_ll = m.eval_pointwise_log_lik(idata)
        assert pw_ll.shape == (2, 200, len(y_norm))
    summ = idata.summary()
    mu_row = next(row for row in summ if row["name"] == "mu")
    assert abs(mu_row["mean"] - float(np.mean(y_norm))) < 0.35
    assert mu_row["r_hat"] < 1.15
    loo = idata.psis_loo()
    assert np.isfinite(loo["elpd_loo"])
