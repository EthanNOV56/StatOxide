"""Type stubs for `statoxide.formula` (backed by native Rust `so-formula`)."""

from typing import Any

class FormulaEncoding:
    @staticmethod
    def fit(formula: str, data: Any, missing: str = "omit") -> FormulaEncoding: ...
    def transform(self, data: Any, missing: str = "omit") -> dict[str, Any]: ...
    @property
    def col_names(self) -> list[str]: ...
    @property
    def has_intercept(self) -> bool: ...
    @property
    def n_cols(self) -> int: ...
    @property
    def raw(self) -> str: ...

class BSplineBasis:
    @staticmethod
    def fit(
        x: Any,
        df: int,
        degree: int = 3,
        include_intercept: bool = False,
    ) -> BSplineBasis: ...
    def eval(self, x_new: Any) -> Any: ...
    @property
    def df(self) -> int: ...
    @property
    def degree(self) -> int: ...
    @property
    def include_intercept(self) -> bool: ...
    @property
    def boundary_knots(self) -> tuple[float, float]: ...
    @property
    def interior_knots(self) -> Any: ...
    @property
    def knots(self) -> Any: ...

class NaturalSplineBasis:
    @staticmethod
    def fit(
        x: Any,
        df: int,
        include_intercept: bool = False,
    ) -> NaturalSplineBasis: ...
    def eval(self, x_new: Any) -> Any: ...
    def eval_second_deriv(self, x_new: Any) -> Any: ...
    @property
    def df(self) -> int: ...
    @property
    def include_intercept(self) -> bool: ...
    @property
    def boundary_knots(self) -> tuple[float, float]: ...
    @property
    def interior_knots(self) -> Any: ...

class PolyState:
    @staticmethod
    def fit(x: Any, degree: int, raw: bool = False) -> PolyState: ...
    def eval(self, x_new: Any) -> Any: ...
    @property
    def degree(self) -> int: ...
    @property
    def raw(self) -> bool: ...

def materialize_formula(
    formula: str,
    data: Any,
    missing: str = "omit",
) -> tuple[Any | None, Any, list[str], dict[str, Any], list[int]]: ...
def fit_formula(
    formula: str,
    data: Any,
    missing: str = "omit",
) -> FormulaEncoding: ...
def parse_multi(formula: str) -> dict[str, Any]: ...
def bspline_basis(
    x: Any,
    df: int,
    degree: int = 3,
    include_intercept: bool = False,
) -> Any: ...
def fit_bspline_basis(
    x: Any,
    df: int,
    degree: int = 3,
    include_intercept: bool = False,
) -> BSplineBasis: ...
def natural_spline_basis(
    x: Any,
    df: int,
    include_intercept: bool = False,
) -> Any: ...
def fit_natural_spline_basis(
    x: Any,
    df: int,
    include_intercept: bool = False,
) -> NaturalSplineBasis: ...
def poly_basis(
    x: Any,
    degree: int,
    raw: bool = False,
) -> Any: ...
def fit_poly_basis(
    x: Any,
    degree: int,
    raw: bool = False,
) -> PolyState: ...
def contrast_matrix(
    kind: str,
    n_levels: int,
    ref_level: int = 0,
    full_rank: bool = False,
) -> dict[str, Any]: ...

__all__ = [
    "BSplineBasis",
    "FormulaEncoding",
    "NaturalSplineBasis",
    "PolyState",
    "bspline_basis",
    "contrast_matrix",
    "fit_bspline_basis",
    "fit_formula",
    "fit_natural_spline_basis",
    "fit_poly_basis",
    "materialize_formula",
    "natural_spline_basis",
    "parse_multi",
    "poly_basis",
]
