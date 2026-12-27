//! Zero-copy NumPy <-> `so-linalg` / Rust slice marshaling helpers.
//!
//! All conversions preserve both C-contiguous (row-major) and Fortran-contiguous
//! (column-major) 2D NumPy views without copying, falling back to safe owned copies
//! only for non-contiguous strided slices or non-`float64` Python sequences.
//! Borrows (`&[f64]`, `MatRef<'_, f64>`) are `Send + Sync`, enabling safe GIL release
//! via `py.detach(...)` while pinned buffers stay alive in the calling frame.

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

use crate::so_err_to_py;

/// Return `true` if `obj` is a NumPy `MaskedArray`, `MaskedConstant` (`np.ma.masked`),
/// or any Python subclass thereof.
///
/// Ordinary dense `numpy.ndarray` and built-in Python types hit the O(1) type-name
/// fast path with zero Python imports, attribute lookups, or allocations.
pub(crate) fn is_numpy_masked(obj: &Bound<'_, PyAny>) -> bool {
    let ty = obj.get_type();
    if let Ok(name) = ty.name() {
        if name == "ndarray"
            || name == "list"
            || name == "tuple"
            || name == "int"
            || name == "float"
            || name == "bool"
            || name == "str"
            || name == "NoneType"
        {
            return false;
        }
        if name == "MaskedArray" || name == "MaskedConstant" {
            return true;
        }
    }
    if let Ok(mro) = ty.getattr("__mro__")
        && let Ok(iter) = mro.try_iter()
    {
        for base in iter.flatten() {
            if let Ok(bname) = base.getattr("__name__").and_then(|n| n.extract::<String>())
                && (bname == "MaskedArray" || bname == "MaskedConstant")
            {
                return true;
            }
        }
    }
    false
}

/// Reject NumPy `MaskedArray` / `MaskedConstant` inputs before reading raw `.data` buffers.
pub(crate) fn reject_numpy_masked(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if is_numpy_masked(obj) {
        return Err(so_err_to_py(so_core::SoError::InvalidInput(format!(
            "`{name}` is a NumPy MaskedArray/MaskedConstant; StatOxide requires explicit non-missing dense arrays"
        ))));
    }
    Ok(())
}

/// Zero-copy holder for a 1D `f64` input (borrowed contiguous NumPy buffer or owned fallback).
pub(crate) enum Array1F64<'py> {
    Borrowed(PyReadonlyArray1<'py, f64>),
    Owned(Vec<f64>),
}

impl<'py> Array1F64<'py> {
    /// Extract a 1D `f64` sequence from a NumPy array (zero-copy if contiguous `float64`)
    /// or any Python iterable of numbers.
    pub(crate) fn extract(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        reject_numpy_masked(obj, "array")?;
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
            if arr.as_slice().is_ok() {
                return Ok(Self::Borrowed(arr));
            }
            let owned: Vec<f64> = arr.as_array().iter().copied().collect();
            return Ok(Self::Owned(owned));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, i64>>() {
            let owned: Vec<f64> = arr.as_array().iter().map(|&v| v as f64).collect();
            return Ok(Self::Owned(owned));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, i32>>() {
            let owned: Vec<f64> = arr.as_array().iter().map(|&v| f64::from(v)).collect();
            return Ok(Self::Owned(owned));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
            let owned: Vec<f64> = arr.as_array().iter().map(|&v| f64::from(v)).collect();
            return Ok(Self::Owned(owned));
        }
        if let Ok(v) = obj.extract::<Vec<f64>>() {
            return Ok(Self::Owned(v));
        }
        Err(PyTypeError::new_err(
            "expected a 1D float64 NumPy array or numeric sequence",
        ))
    }

    /// Borrow the underlying contiguous `&[f64]` slice (valid across `py.detach`).
    pub(crate) fn as_slice(&self) -> PyResult<&[f64]> {
        match self {
            Self::Borrowed(arr) => arr
                .as_slice()
                .map_err(|e| PyValueError::new_err(format!("non-contiguous 1D array: {e}"))),
            Self::Owned(v) => Ok(v.as_slice()),
        }
    }
}

/// Extract a 1D `i64` vector from a NumPy integer array or Python sequence of ints.
pub(crate) fn extract_i64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    reject_numpy_masked(obj, "integer array")?;
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        if let Ok(s) = arr.as_slice() {
            return Ok(s.to_vec());
        }
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr.as_array().iter().map(|&v| i64::from(v)).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u32>>() {
        return Ok(arr.as_array().iter().map(|&v| i64::from(v)).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u64>>() {
        return arr
            .as_array()
            .iter()
            .map(|&v| {
                i64::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("unsigned integer {v} exceeds i64::MAX"))
                })
            })
            .collect();
    }
    if let Ok(v) = obj.extract::<Vec<i64>>() {
        return Ok(v);
    }
    if let Ok(scalar) = obj.extract::<i64>() {
        return Ok(vec![scalar]);
    }
    Err(PyTypeError::new_err(
        "expected an integer or 1D integer array/sequence",
    ))
}

/// Zero-copy holder for a 2D `f64` matrix respecting both C-order (row-major) and
/// Fortran-order (column-major) NumPy strides.
pub(crate) enum Array2F64<'py> {
    RowMajor {
        arr: PyReadonlyArray2<'py, f64>,
        nrows: usize,
        ncols: usize,
    },
    ColMajor {
        arr: PyReadonlyArray2<'py, f64>,
        nrows: usize,
        ncols: usize,
    },
    Owned(Mat<f64>),
}

/// Return `true` if `obj` is a DataFrame, Arrow table/stream, Polars LazyFrame, or Python
/// `dict` that represents columnar tabular data rather than a numeric matrix.
pub(crate) fn is_tabular_object(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    if obj.is_instance_of::<PyDict>() {
        return Ok(true);
    }
    if obj.hasattr("__arrow_c_stream__")? {
        return Ok(true);
    }
    if obj.hasattr("columns")? && obj.hasattr("__getitem__")? {
        return Ok(true);
    }
    if let Ok(mod_name) = obj.get_type().module()
        && mod_name.to_str().is_ok_and(|m| m.starts_with("polars"))
        && obj.hasattr("collect")?
    {
        return Ok(true);
    }
    Ok(false)
}

impl<'py> Array2F64<'py> {
    /// Extract a 2D `f64` matrix from a NumPy 2D array (zero-copy for C- or Fortran-contiguous
    /// `float64`) or nested Python numeric sequences.
    ///
    /// Strictly rejects tabular objects (`polars.DataFrame`, `pandas.DataFrame`, `pyarrow.Table`,
    /// Arrow C stream/array producers, and Python `dict`) so column-iterable DataFrames are never
    /// silently transposed via `Vec<Vec<f64>>`.
    pub(crate) fn extract(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        reject_numpy_masked(obj, "matrix")?;
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
            let shape = arr.shape();
            let nrows = shape[0];
            let ncols = shape[1];
            if arr.is_c_contiguous() && arr.as_slice().is_ok() {
                return Ok(Self::RowMajor { arr, nrows, ncols });
            }
            if arr.is_fortran_contiguous() && arr.as_array().reversed_axes().to_slice().is_some() {
                return Ok(Self::ColMajor { arr, nrows, ncols });
            }
            let view = arr.as_array();
            let mat = Mat::from_fn(nrows, ncols, |i, j| view[(i, j)]);
            return Ok(Self::Owned(mat));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, i64>>() {
            let view = arr.as_array();
            let shape = arr.shape();
            let mat = Mat::from_fn(shape[0], shape[1], |i, j| view[(i, j)] as f64);
            return Ok(Self::Owned(mat));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f32>>() {
            let view = arr.as_array();
            let shape = arr.shape();
            let mat = Mat::from_fn(shape[0], shape[1], |i, j| f64::from(view[(i, j)]));
            return Ok(Self::Owned(mat));
        }
        if is_tabular_object(obj)? || obj.hasattr("__arrow_c_array__")? {
            return Err(PyTypeError::new_err(
                "expected a 2D numeric array/matrix, not a DataFrame, Arrow table/array, or dict; pass a 2D NumPy array or use a `*_formula` entry point",
            ));
        }
        if let Ok(rows) = obj.extract::<Vec<Vec<f64>>>() {
            let nrows = rows.len();
            let ncols = rows.first().map_or(0, Vec::len);
            for (r, row) in rows.iter().enumerate() {
                if row.len() != ncols {
                    return Err(PyValueError::new_err(format!(
                        "ragged 2D input: row {r} has length {}, expected {ncols}",
                        row.len()
                    )));
                }
            }
            let mat = Mat::from_fn(nrows, ncols, |i, j| rows[i][j]);
            return Ok(Self::Owned(mat));
        }
        Err(PyTypeError::new_err(
            "expected a 2D float64 NumPy array or rectangular nested sequence",
        ))
    }

    /// Borrow a zero-copy `so_linalg::MatRef<'_, f64>` valid across `py.detach`.
    pub(crate) fn as_mat_ref(&self) -> PyResult<MatRef<'_, f64>> {
        match self {
            Self::RowMajor { arr, nrows, ncols } => {
                let slice = arr.as_slice().map_err(|e| {
                    PyValueError::new_err(format!("non-contiguous row-major 2D array: {e}"))
                })?;
                mat_ref_row_major(slice, *nrows, *ncols).map_err(so_err_to_py)
            }
            Self::ColMajor { arr, nrows, ncols } => {
                let slice =
                    arr.as_array().reversed_axes().to_slice().ok_or_else(|| {
                        PyValueError::new_err("non-contiguous column-major 2D array")
                    })?;
                mat_ref_col_major(slice, *nrows, *ncols).map_err(so_err_to_py)
            }
            Self::Owned(mat) => Ok(mat.as_ref()),
        }
    }
}

/// Scalar-or-1D-array float64 input supporting NumPy-style broadcasting in `special` wrappers.
pub(crate) enum ScalarOrArray1<'py> {
    Scalar(f64),
    Array(Array1F64<'py>),
}

impl<'py> ScalarOrArray1<'py> {
    /// Extract either a scalar float/int (including 0-d NumPy scalar) or a 1D float64 array.
    ///
    /// Fast-paths Python `float`/`int` and contiguous 1D `float64` NumPy arrays without
    /// constructing intermediate Python exceptions.
    pub(crate) fn extract(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if obj.is_instance_of::<PyFloat>() || obj.is_instance_of::<PyInt>() {
            return Ok(Self::Scalar(obj.extract::<f64>()?));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
            if arr.as_slice().is_ok() {
                return Ok(Self::Array(Array1F64::Borrowed(arr)));
            }
            let owned: Vec<f64> = arr.as_array().iter().copied().collect();
            return Ok(Self::Array(Array1F64::Owned(owned)));
        }
        if let Ok(val) = obj.extract::<f64>() {
            return Ok(Self::Scalar(val));
        }
        Ok(Self::Array(Array1F64::extract(obj)?))
    }

    /// Return `Some(len)` for array inputs or `None` for scalar inputs.
    pub(crate) fn array_len(&self) -> PyResult<Option<usize>> {
        match self {
            Self::Scalar(_) => Ok(None),
            Self::Array(a) => Ok(Some(a.as_slice()?.len())),
        }
    }
}

/// Borrowed scalar-or-slice view that is `Send + Sync` (safe to move into `py.detach`).
#[derive(Clone, Copy)]
pub(crate) enum ScalarOrSlice<'a> {
    Scalar(f64),
    Slice(&'a [f64]),
}

impl<'a> ScalarOrSlice<'a> {
    #[inline]
    pub(crate) fn get(self, idx: usize) -> f64 {
        match self {
            Self::Scalar(v) => v,
            Self::Slice(s) => s[idx],
        }
    }
}

impl<'py> ScalarOrArray1<'py> {
    pub(crate) fn as_view(&self) -> PyResult<ScalarOrSlice<'_>> {
        match self {
            Self::Scalar(v) => Ok(ScalarOrSlice::Scalar(*v)),
            Self::Array(a) => Ok(ScalarOrSlice::Slice(a.as_slice()?)),
        }
    }
}

/// Resolve a common broadcast length across scalar/1D arguments (`None` iff all are scalar).
pub(crate) fn resolve_broadcast_len(lens: &[Option<usize>]) -> PyResult<Option<usize>> {
    let mut target: Option<usize> = None;
    for &len_opt in lens {
        if let Some(len) = len_opt {
            match target {
                None => target = Some(len),
                Some(existing) if existing == len => {}
                Some(existing) => {
                    return Err(PyValueError::new_err(format!(
                        "broadcast length mismatch: expected length {existing}, got {len}"
                    )));
                }
            }
        }
    }
    Ok(target)
}

/// Convert an owned `Vec<f64>` into a 1D NumPy `float64` array with zero copy.
pub(crate) fn vec_f64_to_pyarray1<'py>(
    py: Python<'py>,
    data: Vec<f64>,
) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, data)
}

/// Convert an owned `Vec<i64>` into a 1D NumPy `int64` array with zero copy.
pub(crate) fn vec_i64_to_pyarray1<'py>(
    py: Python<'py>,
    data: Vec<i64>,
) -> Bound<'py, PyArray1<i64>> {
    PyArray1::from_vec(py, data)
}

/// Convert an owned `Vec<bool>` into a 1D NumPy `bool` array with zero copy.
pub(crate) fn vec_bool_to_pyarray1<'py>(
    py: Python<'py>,
    data: Vec<bool>,
) -> Bound<'py, PyArray1<bool>> {
    PyArray1::from_vec(py, data)
}

/// Convert a `so_linalg::MatRef<'_, f64>` into a C-contiguous 2D NumPy `float64` array.
pub(crate) fn mat_to_pyarray2<'py>(
    py: Python<'py>,
    m: MatRef<'_, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nrows = m.nrows();
    let ncols = m.ncols();
    let flat = mat_to_row_major(m);
    PyArray1::from_vec(py, flat).reshape([nrows, ncols])
}

/// Extract a 1D `usize` vector from a NumPy integer array or Python sequence of non-negative ints.
pub(crate) fn extract_usize_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, usize>>() {
        if let Ok(s) = arr.as_slice() {
            return Ok(s.to_vec());
        }
        return Ok(arr.as_array().iter().copied().collect());
    }
    let vals = extract_i64_vec(obj)?;
    vals.into_iter()
        .map(|v| {
            usize::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("expected non-negative integer id, got {v}"))
            })
        })
        .collect()
}

/// Extract a 1D `bool` vector from a NumPy bool/int array or Python sequence of booleans.
pub(crate) fn extract_bool_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
        if let Ok(s) = arr.as_slice() {
            return Ok(s.to_vec());
        }
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(v) = obj.extract::<Vec<bool>>() {
        return Ok(v);
    }
    if let Ok(ints) = extract_i64_vec(obj) {
        return ints
            .into_iter()
            .map(|v| match v {
                0 => Ok(false),
                1 => Ok(true),
                other => Err(PyValueError::new_err(format!(
                    "expected boolean or 0/1 indicator, got {other}"
                ))),
            })
            .collect();
    }
    if let Ok(floats) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return floats
            .as_array()
            .iter()
            .map(|&v| {
                if v == 0.0 {
                    Ok(false)
                } else if v == 1.0 {
                    Ok(true)
                } else {
                    Err(PyValueError::new_err(format!(
                        "expected boolean or 0/1 indicator, got {v}"
                    )))
                }
            })
            .collect();
    }
    if let Ok(floats) = obj.extract::<Vec<f64>>() {
        return floats
            .into_iter()
            .map(|v| {
                if v == 0.0 {
                    Ok(false)
                } else if v == 1.0 {
                    Ok(true)
                } else {
                    Err(PyValueError::new_err(format!(
                        "expected boolean or 0/1 indicator, got {v}"
                    )))
                }
            })
            .collect();
    }
    Err(PyTypeError::new_err(
        "expected a 1D boolean NumPy array or sequence of booleans/0-1 indicators",
    ))
}

/// Convert an owned `Vec<usize>` into a 1D NumPy `int64` array.
pub(crate) fn vec_usize_to_pyarray1<'py>(
    py: Python<'py>,
    data: Vec<usize>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let converted: Vec<i64> = data
        .into_iter()
        .map(|v| {
            i64::try_from(v)
                .map_err(|_| PyValueError::new_err(format!("integer {v} exceeds i64::MAX")))
        })
        .collect::<PyResult<Vec<i64>>>()?;
    Ok(PyArray1::from_vec(py, converted))
}

/// Convert a slice of equal-shape `so_linalg::Mat<f64>` into a 3D C-contiguous NumPy array
/// of shape `(len, nrows, ncols)`.
pub(crate) fn vec_mat_to_pyarray3<'py>(
    py: Python<'py>,
    mats: &[Mat<f64>],
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let n = mats.len();
    let (nrows, ncols) = mats.first().map_or((0, 0), |m| (m.nrows(), m.ncols()));
    let mut flat = Vec::with_capacity(n * nrows * ncols);
    for m in mats {
        if m.nrows() != nrows || m.ncols() != ncols {
            return Err(PyValueError::new_err(format!(
                "inconsistent matrix shape in 3D stack: expected ({nrows}, {ncols}), got ({}, {})",
                m.nrows(),
                m.ncols()
            )));
        }
        flat.extend(mat_to_row_major(m.as_ref()));
    }
    PyArray1::from_vec(py, flat).reshape([n, nrows, ncols])
}

/// Convert a rectangular `Vec<Vec<f64>>` into a 2D C-contiguous NumPy array of shape `(rows, cols)`.
pub(crate) fn vec_vec_f64_to_pyarray2<'py>(
    py: Python<'py>,
    rows: &[Vec<f64>],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nrows = rows.len();
    let ncols = rows.first().map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(nrows * ncols);
    for r in rows {
        if r.len() != ncols {
            return Err(PyValueError::new_err(format!(
                "ragged 2D output: expected row length {ncols}, got {}",
                r.len()
            )));
        }
        flat.extend_from_slice(r);
    }
    PyArray1::from_vec(py, flat).reshape([nrows, ncols])
}

/// Extract 1-way or multi-way non-negative integer group/cluster identifiers from a 1D array,
/// 2D array (columns = ways), or sequence of 1D arrays.
pub(crate) fn extract_cluster_ways(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
        let view = arr2.as_array();
        let shape = arr2.shape();
        let (n, d) = (shape[0], shape[1]);
        let mut ways = Vec::with_capacity(d);
        for j in 0..d {
            let mut col = Vec::with_capacity(n);
            for i in 0..n {
                let v = view[(i, j)];
                col.push(usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("group/cluster id must be non-negative, got {v}"))
                })?);
            }
            ways.push(col);
        }
        return Ok(ways);
    }
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'_, i32>>() {
        let view = arr2.as_array();
        let shape = arr2.shape();
        let (n, d) = (shape[0], shape[1]);
        let mut ways = Vec::with_capacity(d);
        for j in 0..d {
            let mut col = Vec::with_capacity(n);
            for i in 0..n {
                let v = view[(i, j)];
                col.push(usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("group/cluster id must be non-negative, got {v}"))
                })?);
            }
            ways.push(col);
        }
        return Ok(ways);
    }
    if let Ok(single) = extract_usize_vec(obj) {
        return Ok(vec![single]);
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "expected a 1D integer array, 2D integer array, or sequence of 1D integer arrays",
        )
    })?;
    let mut ways = Vec::new();
    for item in iter {
        let elem = item?;
        ways.push(extract_usize_vec(&elem)?);
    }
    if ways.is_empty() {
        return Err(PyValueError::new_err(
            "group/cluster sequence must contain at least one dimension",
        ));
    }
    Ok(ways)
}

/// Extract a 2D design matrix, also accepting a 1D array as an `(n, 1)` column matrix.
pub(crate) fn extract_design_2d<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Array2F64<'py>> {
    if is_tabular_object(obj)? {
        return Err(PyTypeError::new_err(
            "expected a 1D or 2D numeric array/matrix, not a DataFrame, Arrow table, or dict; pass a NumPy array or use a `*_formula` entry point",
        ));
    }
    if let Ok(m) = Array2F64::extract(obj) {
        return Ok(m);
    }
    let v = Array1F64::extract(obj)?;
    let s = v.as_slice()?;
    let mat = Mat::from_fn(s.len(), 1, |i, _| s[i]);
    Ok(Array2F64::Owned(mat))
}
