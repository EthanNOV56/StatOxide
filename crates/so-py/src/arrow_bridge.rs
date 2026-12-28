//! Zero-copy tabular ingestion over the Apache Arrow C Data & Stream PyCapsule ABI
//! (`__arrow_c_stream__` / `__arrow_c_array__`), NumPy dicts, and DataFrame columns.
//!
//! This file is the **sole** audited `unsafe` boundary in the StatOxide workspace
//! (registered in `tools/policy.toml` `[unsafe_audit.allowed_files]`). It implements
//! the standard Apache Arrow C ABI directly without pulling the heavy `arrow` crate
//! or importing `pyarrow`, `polars`, or `pandas` from Rust.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::Arc;

use indexmap::IndexMap;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyCapsule, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use so_bayes::InferenceData;
use so_core::{OwnedColumn, Table};

use crate::numpy_bridge::reject_numpy_masked;
use crate::so_err_to_py;

const MAX_IMPORT_ROWS: usize = 200_000_000;

// ============================================================================
// Apache Arrow C Data Interface & C Stream Interface ABI structs
// ============================================================================

#[repr(C)]
#[allow(
    dead_code,
    reason = "exact C ABI layout required by the Apache Arrow C Data Interface specification"
)]
struct ArrowSchema {
    format: *const c_char,
    name: *const c_char,
    metadata: *const c_char,
    flags: i64,
    n_children: i64,
    children: *mut *mut ArrowSchema,
    dictionary: *mut ArrowSchema,
    release: Option<unsafe extern "C" fn(*mut ArrowSchema)>,
    private_data: *mut c_void,
}

impl ArrowSchema {
    const fn empty() -> Self {
        Self {
            format: std::ptr::null(),
            name: std::ptr::null(),
            metadata: std::ptr::null(),
            flags: 0,
            n_children: 0,
            children: std::ptr::null_mut(),
            dictionary: std::ptr::null_mut(),
            release: None,
            private_data: std::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[allow(
    dead_code,
    reason = "exact C ABI layout required by the Apache Arrow C Data Interface specification"
)]
struct ArrowArray {
    length: i64,
    null_count: i64,
    offset: i64,
    n_buffers: i64,
    n_children: i64,
    buffers: *mut *const c_void,
    children: *mut *mut ArrowArray,
    dictionary: *mut ArrowArray,
    release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    private_data: *mut c_void,
}

impl ArrowArray {
    const fn empty() -> Self {
        Self {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: std::ptr::null_mut(),
            children: std::ptr::null_mut(),
            dictionary: std::ptr::null_mut(),
            release: None,
            private_data: std::ptr::null_mut(),
        }
    }
}

#[repr(C)]
struct ArrowArrayStream {
    get_schema: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowSchema) -> c_int>,
    get_next: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int>,
    get_last_error: Option<unsafe extern "C" fn(*mut ArrowArrayStream) -> *const c_char>,
    release: Option<unsafe extern "C" fn(*mut ArrowArrayStream)>,
    private_data: *mut c_void,
}

impl ArrowArrayStream {
    const fn empty() -> Self {
        Self {
            get_schema: None,
            get_next: None,
            get_last_error: None,
            release: None,
            private_data: std::ptr::null_mut(),
        }
    }
}

/// RAII owner for an `ArrowSchema` that always invokes its `release` callback on drop.
struct OwnedArrowSchema(ArrowSchema);

impl Drop for OwnedArrowSchema {
    fn drop(&mut self) {
        if let Some(release) = self.0.release {
            #[allow(
                unsafe_code,
                reason = "Apache Arrow C Data Interface requires invoking the schema release callback"
            )]
            // SAFETY: `self.0` was obtained by ownership transfer from a producer following the
            // Arrow C Data Interface ABI, and `release` is only invoked once during Drop.
            unsafe {
                release(&mut self.0);
            }
        }
    }
}

/// RAII owner for an `ArrowArray` that always invokes its `release` callback on drop.
struct OwnedArrowArray(ArrowArray);

impl Drop for OwnedArrowArray {
    fn drop(&mut self) {
        if let Some(release) = self.0.release {
            #[allow(
                unsafe_code,
                reason = "Apache Arrow C Data Interface requires invoking the array release callback"
            )]
            // SAFETY: `self.0` was obtained by ownership transfer from a producer following the
            // Arrow C Data Interface ABI, and `release` is only invoked once during Drop.
            unsafe {
                release(&mut self.0);
            }
        }
    }
}

/// RAII owner for an `ArrowArrayStream` that always invokes its `release` callback on drop.
struct OwnedArrowArrayStream(ArrowArrayStream);

impl Drop for OwnedArrowArrayStream {
    fn drop(&mut self) {
        if let Some(release) = self.0.release {
            #[allow(
                unsafe_code,
                reason = "Apache Arrow C Stream Interface requires invoking the stream release callback"
            )]
            // SAFETY: `self.0` was moved out of a validated PyCapsule via `ptr::replace(..., empty())`,
            // transferring exclusive ownership to this guard so `release` runs exactly once.
            unsafe {
                release(&mut self.0);
            }
        }
    }
}

impl OwnedArrowArrayStream {
    fn last_error_string(&mut self) -> String {
        let Some(get_err) = self.0.get_last_error else {
            return "unknown Arrow stream error".to_owned();
        };
        #[allow(
            unsafe_code,
            reason = "Apache Arrow C Stream Interface `get_last_error` FFI callback"
        )]
        // SAFETY: `self.0` is a live, unreleased `ArrowArrayStream`; the returned C string
        // (if non-null) is valid until the next stream call or release.
        let ptr = unsafe { get_err(&mut self.0) };
        if ptr.is_null() {
            "unknown Arrow stream error".to_owned()
        } else {
            #[allow(
                unsafe_code,
                reason = "Apache Arrow C Stream Interface guarantees NUL-terminated error message"
            )]
            // SAFETY: `ptr` is non-null and NUL-terminated per the Arrow C Stream ABI.
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    fn get_schema(&mut self) -> PyResult<OwnedArrowSchema> {
        let get_schema = self.0.get_schema.ok_or_else(|| {
            PyRuntimeError::new_err("ArrowArrayStream has null get_schema callback")
        })?;
        let mut raw = ArrowSchema::empty();
        #[allow(
            unsafe_code,
            reason = "Apache Arrow C Stream Interface `get_schema` FFI callback"
        )]
        // SAFETY: `self.0` is an active owned stream and `&mut raw` is valid writable storage.
        let code = unsafe { get_schema(&mut self.0, &mut raw) };
        if code != 0 {
            let msg = self.last_error_string();
            return Err(PyRuntimeError::new_err(format!(
                "Arrow stream get_schema failed (errno={code}): {msg}"
            )));
        }
        Ok(OwnedArrowSchema(raw))
    }

    fn get_next(&mut self) -> PyResult<Option<OwnedArrowArray>> {
        let get_next = self.0.get_next.ok_or_else(|| {
            PyRuntimeError::new_err("ArrowArrayStream has null get_next callback")
        })?;
        let mut raw = ArrowArray::empty();
        #[allow(
            unsafe_code,
            reason = "Apache Arrow C Stream Interface `get_next` FFI callback"
        )]
        // SAFETY: `self.0` is an active owned stream and `&mut raw` is valid writable storage.
        let code = unsafe { get_next(&mut self.0, &mut raw) };
        if code != 0 {
            let msg = self.last_error_string();
            return Err(PyRuntimeError::new_err(format!(
                "Arrow stream get_next failed (errno={code}): {msg}"
            )));
        }
        if raw.release.is_none() {
            Ok(None)
        } else {
            Ok(Some(OwnedArrowArray(raw)))
        }
    }
}

// ============================================================================
// Arrow C Schema & Buffer Decoding (Safe Rust wrappers around audited FFI reads)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrowIntIndexKind {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrowStringKind {
    Utf8,
    LargeUtf8,
    Utf8View,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrowColKind {
    F64,
    F32,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
    String(ArrowStringKind),
    Dictionary {
        index: ArrowIntIndexKind,
        value: ArrowStringKind,
    },
}

fn cstr_opt<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    #[allow(
        unsafe_code,
        reason = "Apache Arrow C Data Interface guarantees NUL-terminated format/name strings"
    )]
    // SAFETY: Caller verified `ptr` is non-null and originates from a live `ArrowSchema`.
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

fn parse_string_kind(fmt: &str) -> Option<ArrowStringKind> {
    match fmt {
        "u" => Some(ArrowStringKind::Utf8),
        "U" => Some(ArrowStringKind::LargeUtf8),
        "vu" => Some(ArrowStringKind::Utf8View),
        _ => None,
    }
}

fn parse_index_kind(fmt: &str) -> Option<ArrowIntIndexKind> {
    match fmt {
        "c" => Some(ArrowIntIndexKind::I8),
        "C" => Some(ArrowIntIndexKind::U8),
        "s" => Some(ArrowIntIndexKind::I16),
        "S" => Some(ArrowIntIndexKind::U16),
        "i" => Some(ArrowIntIndexKind::I32),
        "I" => Some(ArrowIntIndexKind::U32),
        "l" => Some(ArrowIntIndexKind::I64),
        "L" => Some(ArrowIntIndexKind::U64),
        _ => None,
    }
}

fn parse_arrow_col_kind(schema: &ArrowSchema, col_name: &str) -> PyResult<ArrowColKind> {
    let fmt = cstr_opt(schema.format).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Arrow column `{col_name}` has null or non-UTF8 format string"
        ))
    })?;

    if !schema.dictionary.is_null() {
        let idx_kind = parse_index_kind(fmt).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Arrow dictionary column `{col_name}` has unsupported index format `{fmt}`"
            ))
        })?;
        #[allow(
            unsafe_code,
            reason = "Apache Arrow C Data Interface dictionary schema pointer dereference"
        )]
        // SAFETY: `schema.dictionary` was verified non-null and lives as long as `schema`.
        let dict_schema = unsafe { &*schema.dictionary };
        let dict_fmt = cstr_opt(dict_schema.format).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Arrow dictionary column `{col_name}` has invalid dictionary value format"
            ))
        })?;
        let val_kind = parse_string_kind(dict_fmt).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Arrow dictionary column `{col_name}` has unsupported value format `{dict_fmt}` (expected utf8/large_utf8/utf8_view)"
            ))
        })?;
        return Ok(ArrowColKind::Dictionary {
            index: idx_kind,
            value: val_kind,
        });
    }

    match fmt {
        "g" => Ok(ArrowColKind::F64),
        "f" => Ok(ArrowColKind::F32),
        "l" => Ok(ArrowColKind::I64),
        "i" => Ok(ArrowColKind::I32),
        "s" => Ok(ArrowColKind::I16),
        "c" => Ok(ArrowColKind::I8),
        "L" => Ok(ArrowColKind::U64),
        "I" => Ok(ArrowColKind::U32),
        "S" => Ok(ArrowColKind::U16),
        "C" => Ok(ArrowColKind::U8),
        "b" => Ok(ArrowColKind::Bool),
        "u" => Ok(ArrowColKind::String(ArrowStringKind::Utf8)),
        "U" => Ok(ArrowColKind::String(ArrowStringKind::LargeUtf8)),
        "vu" => Ok(ArrowColKind::String(ArrowStringKind::Utf8View)),
        other => Err(PyTypeError::new_err(format!(
            "unsupported Arrow column `{col_name}` format `{other}`"
        ))),
    }
}

fn validate_array_bounds(arr: &ArrowArray, col_name: &str) -> PyResult<(usize, usize, usize)> {
    let len = usize::try_from(arr.length).map_err(|_| {
        PyValueError::new_err(format!(
            "Arrow column `{col_name}` has negative length {}",
            arr.length
        ))
    })?;
    let offset = usize::try_from(arr.offset).map_err(|_| {
        PyValueError::new_err(format!(
            "Arrow column `{col_name}` has negative offset {}",
            arr.offset
        ))
    })?;
    let n_buffers = usize::try_from(arr.n_buffers).map_err(|_| {
        PyValueError::new_err(format!(
            "Arrow column `{col_name}` has negative n_buffers {}",
            arr.n_buffers
        ))
    })?;
    if n_buffers > 0 && arr.buffers.is_null() {
        return Err(PyValueError::new_err(format!(
            "Arrow column `{col_name}` has null buffers pointer with n_buffers={n_buffers}"
        )));
    }
    Ok((len, offset, n_buffers))
}

fn arrow_buffers(arr: &ArrowArray, n_buffers: usize) -> &[*const c_void] {
    if n_buffers == 0 {
        &[]
    } else {
        #[allow(
            unsafe_code,
            reason = "Apache Arrow C Data Interface guarantees `buffers` holds `n_buffers` pointers"
        )]
        // SAFETY: `validate_array_bounds` verified `arr.buffers` is non-null when `n_buffers > 0`.
        unsafe {
            std::slice::from_raw_parts(arr.buffers, n_buffers)
        }
    }
}

fn bit_is_set(bitmap: *const u8, bit_idx: usize) -> bool {
    #[allow(
        unsafe_code,
        reason = "Apache Arrow C Data Interface validity/boolean bitmap byte read"
    )]
    // SAFETY: Caller verified `bitmap` is non-null and covers at least `(offset + len + 7) / 8` bytes.
    let byte = unsafe { *bitmap.add(bit_idx >> 3) };
    ((byte >> (bit_idx & 7)) & 1) != 0
}

fn validity_ptr(arr: &ArrowArray, buffers: &[*const c_void]) -> Option<*const u8> {
    if arr.null_count == 0 || buffers.is_empty() || buffers[0].is_null() {
        None
    } else {
        Some(buffers[0].cast::<u8>())
    }
}

fn read_primitive_slice<'a, T: Copy>(
    ptr: *const c_void,
    offset: usize,
    len: usize,
    col_name: &str,
) -> PyResult<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(PyValueError::new_err(format!(
            "Arrow column `{col_name}` has null value buffer for length {len}"
        )));
    }
    let typed = ptr.cast::<T>();
    if !typed.is_aligned() {
        return Err(PyValueError::new_err(format!(
            "Arrow column `{col_name}` value buffer is misaligned"
        )));
    }
    let end = offset
        .checked_add(len)
        .ok_or_else(|| PyMemoryError::new_err("Arrow buffer offset + len overflow"))?;
    #[allow(
        unsafe_code,
        reason = "Apache Arrow C Data Interface contiguous typed value buffer borrow"
    )]
    // SAFETY: `typed` was verified non-null and aligned for `T`, and the Arrow ABI guarantees
    // at least `offset + len` elements live in buffer 1 for the lifetime of `ArrowArray`.
    let full = unsafe { std::slice::from_raw_parts(typed, end) };
    Ok(&full[offset..end])
}

/// Decode any Arrow string buffer (`Utf8`, `LargeUtf8`, `Utf8View`) into `Vec<Option<String>>`.
fn decode_arrow_strings(
    arr: &ArrowArray,
    kind: ArrowStringKind,
    col_name: &str,
) -> PyResult<Vec<Option<String>>> {
    let (len, offset, n_buffers) = validate_array_bounds(arr, col_name)?;
    if len == 0 {
        return Ok(Vec::new());
    }
    let buffers = arrow_buffers(arr, n_buffers);
    let val_ptr = validity_ptr(arr, buffers);
    let mut out = Vec::with_capacity(len);

    match kind {
        ArrowStringKind::Utf8 => {
            if n_buffers < 3 {
                return Err(PyValueError::new_err(format!(
                    "Arrow Utf8 column `{col_name}` requires 3 buffers, got {n_buffers}"
                )));
            }
            let offsets = read_primitive_slice::<i32>(buffers[1], offset, len + 1, col_name)?;
            let data_ptr = buffers[2].cast::<u8>();
            for i in 0..len {
                if val_ptr.is_some_and(|vp| !bit_is_set(vp, offset + i)) {
                    out.push(None);
                    continue;
                }
                let start = usize::try_from(offsets[i]).map_err(|_| {
                    PyValueError::new_err(format!("negative Utf8 offset in `{col_name}`"))
                })?;
                let end = usize::try_from(offsets[i + 1]).map_err(|_| {
                    PyValueError::new_err(format!("negative Utf8 end offset in `{col_name}`"))
                })?;
                if end < start {
                    return Err(PyValueError::new_err(format!(
                        "non-monotonic Utf8 offsets ({start} > {end}) in `{col_name}`"
                    )));
                }
                let nbytes = end - start;
                if nbytes == 0 {
                    out.push(Some(String::new()));
                } else {
                    if data_ptr.is_null() {
                        return Err(PyValueError::new_err(format!(
                            "Arrow Utf8 column `{col_name}` has null data buffer"
                        )));
                    }
                    #[allow(
                        unsafe_code,
                        reason = "Apache Arrow C Data Interface Utf8 data slice indexed by validated offsets"
                    )]
                    // SAFETY: `data_ptr` is non-null and Arrow Utf8 ABI guarantees offsets `[start..end]`
                    // lie within buffer 2.
                    let bytes = unsafe { std::slice::from_raw_parts(data_ptr.add(start), nbytes) };
                    let s = std::str::from_utf8(bytes).map_err(|e| {
                        PyValueError::new_err(format!("invalid UTF-8 in `{col_name}`: {e}"))
                    })?;
                    out.push(Some(s.to_owned()));
                }
            }
        }
        ArrowStringKind::LargeUtf8 => {
            if n_buffers < 3 {
                return Err(PyValueError::new_err(format!(
                    "Arrow LargeUtf8 column `{col_name}` requires 3 buffers, got {n_buffers}"
                )));
            }
            let offsets = read_primitive_slice::<i64>(buffers[1], offset, len + 1, col_name)?;
            let data_ptr = buffers[2].cast::<u8>();
            for i in 0..len {
                if val_ptr.is_some_and(|vp| !bit_is_set(vp, offset + i)) {
                    out.push(None);
                    continue;
                }
                let start = usize::try_from(offsets[i]).map_err(|_| {
                    PyValueError::new_err(format!("negative LargeUtf8 offset in `{col_name}`"))
                })?;
                let end = usize::try_from(offsets[i + 1]).map_err(|_| {
                    PyValueError::new_err(format!("negative LargeUtf8 end offset in `{col_name}`"))
                })?;
                if end < start {
                    return Err(PyValueError::new_err(format!(
                        "non-monotonic LargeUtf8 offsets ({start} > {end}) in `{col_name}`"
                    )));
                }
                let nbytes = end - start;
                if nbytes == 0 {
                    out.push(Some(String::new()));
                } else {
                    if data_ptr.is_null() {
                        return Err(PyValueError::new_err(format!(
                            "Arrow LargeUtf8 column `{col_name}` has null data buffer"
                        )));
                    }
                    #[allow(
                        unsafe_code,
                        reason = "Apache Arrow C Data Interface LargeUtf8 data slice indexed by validated offsets"
                    )]
                    // SAFETY: `data_ptr` is non-null and Arrow LargeUtf8 ABI guarantees `[start..end]`
                    // lies within buffer 2.
                    let bytes = unsafe { std::slice::from_raw_parts(data_ptr.add(start), nbytes) };
                    let s = std::str::from_utf8(bytes).map_err(|e| {
                        PyValueError::new_err(format!("invalid UTF-8 in `{col_name}`: {e}"))
                    })?;
                    out.push(Some(s.to_owned()));
                }
            }
        }
        ArrowStringKind::Utf8View => {
            if n_buffers < 3 {
                return Err(PyValueError::new_err(format!(
                    "Arrow Utf8View column `{col_name}` requires at least 3 buffers, got {n_buffers}"
                )));
            }
            let views = read_primitive_slice::<[u8; 16]>(buffers[1], offset, len, col_name)?;
            let n_variadic = n_buffers - 3;
            let variadic_sizes = if n_variadic > 0 {
                read_primitive_slice::<i64>(buffers[n_buffers - 1], 0, n_variadic, col_name)?
            } else {
                &[]
            };

            for (i, raw) in views.iter().enumerate() {
                if val_ptr.is_some_and(|vp| !bit_is_set(vp, offset + i)) {
                    out.push(None);
                    continue;
                }
                let slen_i32 = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                let slen = usize::try_from(slen_i32).map_err(|_| {
                    PyValueError::new_err(format!(
                        "negative Utf8View string length {slen_i32} in `{col_name}`"
                    ))
                })?;
                if slen <= 12 {
                    let s = std::str::from_utf8(&raw[4..4 + slen]).map_err(|e| {
                        PyValueError::new_err(format!(
                            "invalid inline UTF-8 in Utf8View `{col_name}`: {e}"
                        ))
                    })?;
                    out.push(Some(s.to_owned()));
                } else {
                    let buf_idx_i32 = i32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
                    let buf_off_i32 = i32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
                    let buf_idx = usize::try_from(buf_idx_i32).map_err(|_| {
                        PyValueError::new_err(format!(
                            "negative Utf8View variadic buffer index in `{col_name}`"
                        ))
                    })?;
                    let buf_off = usize::try_from(buf_off_i32).map_err(|_| {
                        PyValueError::new_err(format!(
                            "negative Utf8View variadic buffer offset in `{col_name}`"
                        ))
                    })?;
                    if buf_idx >= n_variadic {
                        return Err(PyValueError::new_err(format!(
                            "Utf8View buffer index {buf_idx} out of range ({n_variadic}) in `{col_name}`"
                        )));
                    }
                    let buf_size = usize::try_from(variadic_sizes[buf_idx]).map_err(|_| {
                        PyValueError::new_err(format!(
                            "negative Utf8View variadic buffer size in `{col_name}`"
                        ))
                    })?;
                    let end = buf_off.checked_add(slen).ok_or_else(|| {
                        PyMemoryError::new_err("Utf8View buffer offset + length overflow")
                    })?;
                    if end > buf_size {
                        return Err(PyValueError::new_err(format!(
                            "Utf8View slice [{buf_off}..{end}] exceeds variadic buffer size {buf_size} in `{col_name}`"
                        )));
                    }
                    let data_ptr = buffers[2 + buf_idx].cast::<u8>();
                    if data_ptr.is_null() {
                        return Err(PyValueError::new_err(format!(
                            "Utf8View variadic data buffer {buf_idx} is null in `{col_name}`"
                        )));
                    }
                    #[allow(
                        unsafe_code,
                        reason = "Apache Arrow C Data Interface Utf8View variadic buffer slice checked against variadic_sizes"
                    )]
                    // SAFETY: `buf_idx < n_variadic`, `data_ptr` is non-null, and `buf_off + slen <= buf_size`
                    // was verified against the producer's variadic buffer sizes buffer.
                    let bytes = unsafe { std::slice::from_raw_parts(data_ptr.add(buf_off), slen) };
                    let s = std::str::from_utf8(bytes).map_err(|e| {
                        PyValueError::new_err(format!(
                            "invalid UTF-8 in Utf8View `{col_name}`: {e}"
                        ))
                    })?;
                    out.push(Some(s.to_owned()));
                }
            }
        }
    }

    Ok(out)
}

/// Multi-chunk column accumulator for Arrow C Streams.
enum ColumnAcc {
    F64(Vec<f64>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
    Strings(Vec<Option<String>>),
    Dictionary {
        levels: Vec<String>,
        level_map: HashMap<String, i32>,
        codes: Vec<i32>,
    },
}

impl ColumnAcc {
    fn new(kind: ArrowColKind) -> Self {
        match kind {
            ArrowColKind::F64 | ArrowColKind::F32 => Self::F64(Vec::new()),
            ArrowColKind::I64
            | ArrowColKind::I32
            | ArrowColKind::I16
            | ArrowColKind::I8
            | ArrowColKind::U64
            | ArrowColKind::U32
            | ArrowColKind::U16
            | ArrowColKind::U8 => Self::I64(Vec::new()),
            ArrowColKind::Bool => Self::Bool(Vec::new()),
            ArrowColKind::String(_) => Self::Strings(Vec::new()),
            ArrowColKind::Dictionary { .. } => Self::Dictionary {
                levels: Vec::new(),
                level_map: HashMap::new(),
                codes: Vec::new(),
            },
        }
    }

    fn push_f64_values(&mut self, values: &[f64], val_ptr: Option<*const u8>, offset: usize) {
        if let Self::F64(dst) = self {
            dst.reserve(values.len());
            if let Some(vp) = val_ptr {
                for (i, &v) in values.iter().enumerate() {
                    if bit_is_set(vp, offset + i) {
                        dst.push(v);
                    } else {
                        dst.push(f64::NAN);
                    }
                }
            } else {
                dst.extend_from_slice(values);
            }
        }
    }

    fn push_int_chunk<T, F>(
        &mut self,
        values: &[T],
        val_ptr: Option<*const u8>,
        offset: usize,
        to_i64: F,
    ) -> PyResult<()>
    where
        T: Copy,
        F: Fn(T) -> PyResult<i64>,
    {
        let has_nulls =
            val_ptr.is_some_and(|vp| (0..values.len()).any(|i| !bit_is_set(vp, offset + i)));

        if has_nulls && let Self::I64(prev) = self {
            let mut promoted: Vec<f64> = prev.iter().map(|&v| v as f64).collect();
            promoted.reserve(values.len());
            *self = Self::F64(promoted);
        }

        match self {
            Self::I64(dst) => {
                dst.reserve(values.len());
                for &v in values {
                    dst.push(to_i64(v)?);
                }
            }
            Self::F64(dst) => {
                dst.reserve(values.len());
                for (i, &v) in values.iter().enumerate() {
                    if val_ptr.is_some_and(|vp| !bit_is_set(vp, offset + i)) {
                        dst.push(f64::NAN);
                    } else {
                        dst.push(to_i64(v)? as f64);
                    }
                }
            }
            _ => {
                return Err(PyRuntimeError::new_err(
                    "internal accumulator mismatch for integer Arrow column",
                ));
            }
        }
        Ok(())
    }

    fn push_chunk(&mut self, arr: &ArrowArray, kind: ArrowColKind, col_name: &str) -> PyResult<()> {
        let (len, offset, n_buffers) = validate_array_bounds(arr, col_name)?;
        if len == 0 {
            return Ok(());
        }
        let buffers = arrow_buffers(arr, n_buffers);
        let val_ptr = validity_ptr(arr, buffers);

        match kind {
            ArrowColKind::F64 => {
                if n_buffers < 2 {
                    return Err(PyValueError::new_err(format!(
                        "Arrow Float64 column `{col_name}` requires 2 buffers, got {n_buffers}"
                    )));
                }
                let vals = read_primitive_slice::<f64>(buffers[1], offset, len, col_name)?;
                self.push_f64_values(vals, val_ptr, offset);
            }
            ArrowColKind::F32 => {
                if n_buffers < 2 {
                    return Err(PyValueError::new_err(format!(
                        "Arrow Float32 column `{col_name}` requires 2 buffers, got {n_buffers}"
                    )));
                }
                let vals = read_primitive_slice::<f32>(buffers[1], offset, len, col_name)?;
                if let Self::F64(dst) = self {
                    dst.reserve(len);
                    for (i, &v) in vals.iter().enumerate() {
                        if val_ptr.is_some_and(|vp| !bit_is_set(vp, offset + i)) {
                            dst.push(f64::NAN);
                        } else {
                            dst.push(f64::from(v));
                        }
                    }
                }
            }
            ArrowColKind::I64 => {
                if n_buffers < 2 {
                    return Err(PyValueError::new_err(format!(
                        "Arrow Int64 column `{col_name}` requires 2 buffers, got {n_buffers}"
                    )));
                }
                let vals = read_primitive_slice::<i64>(buffers[1], offset, len, col_name)?;
                self.push_int_chunk(vals, val_ptr, offset, Ok)?;
            }
            ArrowColKind::I32 => {
                if n_buffers < 2 {
                    return Err(PyValueError::new_err(format!(
                        "Arrow Int32 column `{col_name}` requires 2 buffers, got {n_buffers}"
                    )));
                }
                let vals = read_primitive_slice::<i32>(buffers[1], offset, len, col_name)?;
                self.push_int_chunk(vals, val_ptr, offset, |v| Ok(i64::from(v)))?;
            }
            ArrowColKind::I16 => {
                if n_buffers < 2 {
                    return Err(PyValueError::new_err(format!(
                        "Arrow Int16 column `{col_name}` requires 2 buffers, got {n_buffers}"
                    )));
                }
                let vals = read_primitive_slice::<i16>(buffers[1], offset, len, col_name)?;
                self.push_int_chunk(vals, val_ptr, offset, |v| Ok(i64::from(v)))?;
            }
            ArrowColKind::I8 => {
                if n_buffers < 2 {
                    return Err(PyValueError::new_err(format!(
                        "Arrow Int8 column `{col_name}` requires 2 buffers, got {n_buffers}"
                    )));
                }
                let vals = read_primitive_slice::<i8>(buffers[1], offset, len, col_name)?;
                self.push_int_chunk(vals, val_ptr, offset, |v| Ok(i64::from(v)))?;
            }
            ArrowColKind::U64 => {
                if n_buffers < 2 {
                    return Err(PyValueError::new_err(format!(
                        "Arrow UInt64 column `{col_name}` requires 2 buffers, got {n_buffers}"
                    )));
                }
                let vals = read_primitive_slice::<u64>(buffers[1], offset, len, col_name)?;
                self.push_int_chunk(vals, val_ptr, offset, |v| {
                    i64::try_from(v).map_err(|_| {
                        PyValueError::new_err(format!(
                            "Arrow UInt64 value {v} in `{col_name}` exceeds i64::MAX"
                        ))
                    })
                })?;
            }
            ArrowColKind::U32 => {
                if n_buffers < 2 {
                    return Err(PyValueError::new_err(format!(
                        "Arrow UInt32 column `{col_name}` requires 2 buffers, got {n_buffers}"
                    )));
                }
                let vals = read_primitive_slice::<u32>(buffers[1], offset, len, col_name)?;
                self.push_int_chunk(vals, val_ptr, offset, |v| Ok(i64::from(v)))?;
            }
            ArrowColKind::U16 => {
                if n_buffers < 2 {
                    return Err(PyValueError::new_err(format!(
                        "Arrow UInt16 column `{col_name}` requires 2 buffers, got {n_buffers}"
                    )));
                }
                let vals = read_primitive_slice::<u16>(buffers[1], offset, len, col_name)?;
                self.push_int_chunk(vals, val_ptr, offset, |v| Ok(i64::from(v)))?;
            }
            ArrowColKind::U8 => {
                if n_buffers < 2 {
                    return Err(PyValueError::new_err(format!(
                        "Arrow UInt8 column `{col_name}` requires 2 buffers, got {n_buffers}"
                    )));
                }
                let vals = read_primitive_slice::<u8>(buffers[1], offset, len, col_name)?;
                self.push_int_chunk(vals, val_ptr, offset, |v| Ok(i64::from(v)))?;
            }
            ArrowColKind::Bool => {
                if n_buffers < 2 || buffers[1].is_null() {
                    return Err(PyValueError::new_err(format!(
                        "Arrow Boolean column `{col_name}` missing data buffer"
                    )));
                }
                let data_bits = buffers[1].cast::<u8>();
                let has_nulls =
                    val_ptr.is_some_and(|vp| (0..len).any(|i| !bit_is_set(vp, offset + i)));
                if has_nulls && let Self::Bool(prev) = self {
                    let mut promoted: Vec<f64> =
                        prev.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
                    promoted.reserve(len);
                    *self = Self::F64(promoted);
                }
                match self {
                    Self::Bool(dst) => {
                        dst.reserve(len);
                        for i in 0..len {
                            dst.push(bit_is_set(data_bits, offset + i));
                        }
                    }
                    Self::F64(dst) => {
                        dst.reserve(len);
                        for i in 0..len {
                            if val_ptr.is_some_and(|vp| !bit_is_set(vp, offset + i)) {
                                dst.push(f64::NAN);
                            } else if bit_is_set(data_bits, offset + i) {
                                dst.push(1.0);
                            } else {
                                dst.push(0.0);
                            }
                        }
                    }
                    _ => {
                        return Err(PyRuntimeError::new_err(
                            "internal accumulator mismatch for boolean Arrow column",
                        ));
                    }
                }
            }
            ArrowColKind::String(str_kind) => {
                let strings = decode_arrow_strings(arr, str_kind, col_name)?;
                if let Self::Strings(dst) = self {
                    dst.extend(strings);
                }
            }
            ArrowColKind::Dictionary { index, value } => {
                if arr.dictionary.is_null() {
                    return Err(PyValueError::new_err(format!(
                        "Arrow dictionary column `{col_name}` has null dictionary array"
                    )));
                }
                if n_buffers < 2 {
                    return Err(PyValueError::new_err(format!(
                        "Arrow dictionary column `{col_name}` requires 2 buffers, got {n_buffers}"
                    )));
                }
                #[allow(
                    unsafe_code,
                    reason = "Apache Arrow C Data Interface dictionary array pointer dereference"
                )]
                // SAFETY: `arr.dictionary` was verified non-null and lives as long as `arr`.
                let dict_arr = unsafe { &*arr.dictionary };
                let dict_vals = decode_arrow_strings(dict_arr, value, col_name)?;

                let Self::Dictionary {
                    levels,
                    level_map,
                    codes,
                } = self
                else {
                    return Err(PyRuntimeError::new_err(
                        "internal accumulator mismatch for dictionary Arrow column",
                    ));
                };

                // Map chunk-local dictionary entries into the unified level table, preserving
                // explicit dictionary ordering.
                let mut local_to_global: Vec<i32> = Vec::with_capacity(dict_vals.len());
                for entry in dict_vals {
                    if let Some(label) = entry {
                        if let Some(&existing) = level_map.get(&label) {
                            local_to_global.push(existing);
                        } else {
                            let new_code = i32::try_from(levels.len()).map_err(|_| {
                                PyValueError::new_err("dictionary category count exceeds i32::MAX")
                            })?;
                            levels.push(label.clone());
                            level_map.insert(label, new_code);
                            local_to_global.push(new_code);
                        }
                    } else {
                        local_to_global.push(-1);
                    }
                }

                let raw_indices: Vec<Option<usize>> = match index {
                    ArrowIntIndexKind::I8 => {
                        let s = read_primitive_slice::<i8>(buffers[1], offset, len, col_name)?;
                        s.iter()
                            .enumerate()
                            .map(|(i, &v)| decode_dict_idx(i, i64::from(v), val_ptr, offset))
                            .collect()
                    }
                    ArrowIntIndexKind::U8 => {
                        let s = read_primitive_slice::<u8>(buffers[1], offset, len, col_name)?;
                        s.iter()
                            .enumerate()
                            .map(|(i, &v)| decode_dict_idx(i, i64::from(v), val_ptr, offset))
                            .collect()
                    }
                    ArrowIntIndexKind::I16 => {
                        let s = read_primitive_slice::<i16>(buffers[1], offset, len, col_name)?;
                        s.iter()
                            .enumerate()
                            .map(|(i, &v)| decode_dict_idx(i, i64::from(v), val_ptr, offset))
                            .collect()
                    }
                    ArrowIntIndexKind::U16 => {
                        let s = read_primitive_slice::<u16>(buffers[1], offset, len, col_name)?;
                        s.iter()
                            .enumerate()
                            .map(|(i, &v)| decode_dict_idx(i, i64::from(v), val_ptr, offset))
                            .collect()
                    }
                    ArrowIntIndexKind::I32 => {
                        let s = read_primitive_slice::<i32>(buffers[1], offset, len, col_name)?;
                        s.iter()
                            .enumerate()
                            .map(|(i, &v)| decode_dict_idx(i, i64::from(v), val_ptr, offset))
                            .collect()
                    }
                    ArrowIntIndexKind::U32 => {
                        let s = read_primitive_slice::<u32>(buffers[1], offset, len, col_name)?;
                        s.iter()
                            .enumerate()
                            .map(|(i, &v)| decode_dict_idx(i, i64::from(v), val_ptr, offset))
                            .collect()
                    }
                    ArrowIntIndexKind::I64 => {
                        let s = read_primitive_slice::<i64>(buffers[1], offset, len, col_name)?;
                        s.iter()
                            .enumerate()
                            .map(|(i, &v)| decode_dict_idx(i, v, val_ptr, offset))
                            .collect()
                    }
                    ArrowIntIndexKind::U64 => {
                        let s = read_primitive_slice::<u64>(buffers[1], offset, len, col_name)?;
                        s.iter()
                            .enumerate()
                            .map(|(i, &v)| {
                                if val_ptr.is_some_and(|vp| !bit_is_set(vp, offset + i)) {
                                    None
                                } else {
                                    usize::try_from(v).ok()
                                }
                            })
                            .collect()
                    }
                };

                codes.reserve(len);
                for idx_opt in raw_indices {
                    match idx_opt {
                        None => codes.push(-1),
                        Some(idx) => {
                            let code = local_to_global.get(idx).copied().ok_or_else(|| {
                                PyValueError::new_err(format!(
                                    "Arrow dictionary index {idx} out of bounds for dictionary len {} in `{col_name}`",
                                    local_to_global.len()
                                ))
                            })?;
                            codes.push(code);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn finish(self) -> OwnedColumn {
        match self {
            Self::F64(v) => OwnedColumn::F64(v),
            Self::I64(v) => OwnedColumn::I64(v),
            Self::Bool(v) => OwnedColumn::Bool(v),
            Self::Strings(vals) => encode_optional_strings(vals),
            Self::Dictionary { levels, codes, .. } => OwnedColumn::Categorical { codes, levels },
        }
    }
}

fn decode_dict_idx(i: usize, raw: i64, val_ptr: Option<*const u8>, offset: usize) -> Option<usize> {
    if val_ptr.is_some_and(|vp| !bit_is_set(vp, offset + i)) || raw < 0 {
        None
    } else {
        usize::try_from(raw).ok()
    }
}

/// Encode `Vec<Option<String>>` deterministically with lexicographically sorted levels and `-1` for nulls.
fn encode_optional_strings(values: Vec<Option<String>>) -> OwnedColumn {
    let unique: BTreeSet<String> = values.iter().flatten().cloned().collect();
    let levels: Vec<String> = unique.into_iter().collect();
    let code_map: BTreeMap<&str, i32> = levels
        .iter()
        .enumerate()
        .map(|(idx, s)| (s.as_str(), idx as i32))
        .collect();
    let codes: Vec<i32> = values
        .iter()
        .map(|opt| match opt {
            Some(s) => code_map.get(s.as_str()).copied().unwrap_or(-1),
            None => -1,
        })
        .collect();
    OwnedColumn::Categorical { codes, levels }
}

/// Parse top-level Arrow struct schema into `(column_name, Option<ArrowColKind>)` pairs.
/// When `wanted` is `Some`, columns absent from `wanted` are marked `None` and skipped during
/// batch decoding.
fn parse_struct_schema(
    schema: &ArrowSchema,
    wanted: Option<&HashSet<&str>>,
) -> PyResult<Vec<(String, Option<ArrowColKind>)>> {
    let fmt = cstr_opt(schema.format)
        .ok_or_else(|| PyValueError::new_err("Arrow top-level schema has invalid format"))?;
    if fmt != "+s" {
        return Err(PyTypeError::new_err(format!(
            "expected Arrow struct schema (`+s`) for table ingestion, got `{fmt}`"
        )));
    }
    let n_children = usize::try_from(schema.n_children).map_err(|_| {
        PyValueError::new_err(format!(
            "Arrow struct schema has negative n_children {}",
            schema.n_children
        ))
    })?;
    if n_children == 0 {
        return Ok(Vec::new());
    }
    if schema.children.is_null() {
        return Err(PyValueError::new_err(
            "Arrow struct schema has null children pointer",
        ));
    }

    #[allow(
        unsafe_code,
        reason = "Apache Arrow C Data Interface guarantees `children` holds `n_children` pointers"
    )]
    // SAFETY: `schema.children` is non-null and holds `n_children` child schema pointers.
    let child_ptrs = unsafe { std::slice::from_raw_parts(schema.children, n_children) };
    let mut specs = Vec::with_capacity(n_children);
    for (idx, &child_ptr) in child_ptrs.iter().enumerate() {
        if child_ptr.is_null() {
            return Err(PyValueError::new_err(format!(
                "Arrow struct schema child {idx} is null"
            )));
        }
        #[allow(
            unsafe_code,
            reason = "Apache Arrow C Data Interface child schema pointer dereference"
        )]
        // SAFETY: `child_ptr` was verified non-null and is owned by the parent `ArrowSchema`.
        let child = unsafe { &*child_ptr };
        let name = cstr_opt(child.name)
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("col_{idx}"), str::to_owned);
        let kind = if wanted.is_none_or(|w| w.contains(name.as_str())) {
            Some(parse_arrow_col_kind(child, &name)?)
        } else {
            None
        };
        specs.push((name, kind));
    }
    Ok(specs)
}

fn push_struct_batch(
    batch: &ArrowArray,
    specs: &[(String, Option<ArrowColKind>)],
    accs: &mut [Option<ColumnAcc>],
    total_rows: &mut usize,
) -> PyResult<()> {
    let batch_rows = usize::try_from(batch.length).map_err(|_| {
        PyValueError::new_err(format!(
            "Arrow RecordBatch has negative length {}",
            batch.length
        ))
    })?;
    let n_children = usize::try_from(batch.n_children).map_err(|_| {
        PyValueError::new_err(format!(
            "Arrow RecordBatch has negative n_children {}",
            batch.n_children
        ))
    })?;
    if n_children != specs.len() {
        return Err(PyValueError::new_err(format!(
            "Arrow RecordBatch child count ({n_children}) does not match schema ({})",
            specs.len()
        )));
    }
    *total_rows = total_rows
        .checked_add(batch_rows)
        .ok_or_else(|| PyMemoryError::new_err("Arrow table row count overflow"))?;
    if *total_rows > MAX_IMPORT_ROWS {
        return Err(PyMemoryError::new_err(format!(
            "Arrow table row count ({total_rows}) exceeds limit ({MAX_IMPORT_ROWS})"
        )));
    }
    if n_children == 0 {
        return Ok(());
    }
    if batch.children.is_null() {
        return Err(PyValueError::new_err(
            "Arrow RecordBatch has null children pointer",
        ));
    }

    #[allow(
        unsafe_code,
        reason = "Apache Arrow C Data Interface guarantees `children` holds `n_children` pointers"
    )]
    // SAFETY: `batch.children` is non-null and holds `n_children` child array pointers.
    let child_ptrs = unsafe { std::slice::from_raw_parts(batch.children, n_children) };
    for (idx, ((name, kind_opt), acc_opt)) in specs.iter().zip(accs.iter_mut()).enumerate() {
        let child_ptr = child_ptrs[idx];
        if child_ptr.is_null() {
            return Err(PyValueError::new_err(format!(
                "Arrow RecordBatch child `{name}` is null"
            )));
        }
        #[allow(
            unsafe_code,
            reason = "Apache Arrow C Data Interface child array pointer dereference"
        )]
        // SAFETY: `child_ptr` was verified non-null and is owned by `batch`.
        let child_arr = unsafe { &*child_ptr };
        let (Some(kind), Some(acc)) = (*kind_opt, acc_opt.as_mut()) else {
            let child_len = usize::try_from(child_arr.length).map_err(|_| {
                PyValueError::new_err(format!(
                    "Arrow column `{name}` has negative length {}",
                    child_arr.length
                ))
            })?;
            if child_len != batch_rows {
                return Err(PyValueError::new_err(format!(
                    "Arrow RecordBatch child `{name}` length ({child_len}) does not match batch length ({batch_rows})"
                )));
            }
            continue;
        };
        acc.push_chunk(child_arr, kind, name)?;
    }
    Ok(())
}

/// Preserve table row count when column pruning skipped every column (e.g. intercept-only model
/// `y ~ 1`, or when all requested columns are absent and downstream should report `ColumnNotFound`
/// rather than `InsufficientObservations(0)`).
fn insert_row_anchor_if_empty(
    table: &mut Table,
    nrows: usize,
    wanted: Option<&HashSet<&str>>,
) -> PyResult<()> {
    if !table.is_empty() || nrows == 0 {
        return Ok(());
    }
    let Some(wanted_set) = wanted else {
        return Ok(());
    };
    let mut anchor = "__so_row_anchor__".to_owned();
    while wanted_set.contains(anchor.as_str()) {
        anchor.push('_');
    }
    table
        .insert(anchor, OwnedColumn::Bool(vec![false; nrows]))
        .map_err(so_err_to_py)?;
    Ok(())
}

/// Consume an object implementing `__arrow_c_stream__` directly into a `so_core::Table`.
fn extract_from_arrow_c_stream(
    obj: &Bound<'_, PyAny>,
    wanted: Option<&HashSet<&str>>,
) -> PyResult<Option<Table>> {
    if !obj.hasattr("__arrow_c_stream__")? {
        return Ok(None);
    }
    let py = obj.py();
    let capsule_any = obj.call_method0("__arrow_c_stream__")?;
    let capsule = capsule_any
        .cast::<PyCapsule>()
        .map_err(|_| PyTypeError::new_err("__arrow_c_stream__() did not return a PyCapsule"))?;
    let ptr = capsule
        .pointer_checked(Some(c"arrow_array_stream"))
        .map_err(|e| PyRuntimeError::new_err(format!("invalid arrow_array_stream PyCapsule: {e}")))?
        .cast::<ArrowArrayStream>();
    if !ptr.is_aligned() {
        return Err(PyValueError::new_err(
            "arrow_array_stream PyCapsule pointer is misaligned",
        ));
    }

    #[allow(
        unsafe_code,
        reason = "Arrow C Stream PyCapsule ABI requires ptr::replace ownership transfer after pointer_checked and alignment validation"
    )]
    // SAFETY: `pointer_checked(Some(c"arrow_array_stream"))` verified non-null pointer and exact
    // capsule name, and `ptr.is_aligned()` verified alignment for `ArrowArrayStream`. Replacing
    // with `ArrowArrayStream::empty()` leaves `release = None` in the capsule so Python GC does
    // a safe no-op while `OwnedArrowArrayStream` exclusively owns and releases the stream.
    let mut stream = OwnedArrowArrayStream(unsafe {
        std::ptr::replace(ptr.as_ptr(), ArrowArrayStream::empty())
    });

    let schema = stream.get_schema()?;
    let specs = parse_struct_schema(&schema.0, wanted)?;
    let mut accs: Vec<Option<ColumnAcc>> =
        specs.iter().map(|(_, k)| k.map(ColumnAcc::new)).collect();
    let mut total_rows = 0usize;

    while let Some(batch) = stream.get_next()? {
        py.check_signals()?;
        push_struct_batch(&batch.0, &specs, &mut accs, &mut total_rows)?;
    }

    let mut table = Table::new();
    for ((name, _), acc_opt) in specs.into_iter().zip(accs) {
        if let Some(acc) = acc_opt {
            table.insert(name, acc.finish()).map_err(so_err_to_py)?;
        }
    }
    insert_row_anchor_if_empty(&mut table, total_rows, wanted)?;
    Ok(Some(table))
}

/// Consume a single `(arrow_schema, arrow_array)` pair from `__arrow_c_array__`.
fn take_arrow_c_array(obj: &Bound<'_, PyAny>) -> PyResult<(OwnedArrowSchema, OwnedArrowArray)> {
    let pair = obj.call_method0("__arrow_c_array__")?;
    let (schema_any, array_any): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
    let schema_cap = schema_any
        .cast::<PyCapsule>()
        .map_err(|_| PyTypeError::new_err("__arrow_c_array__()[0] is not a PyCapsule"))?;
    let array_cap = array_any
        .cast::<PyCapsule>()
        .map_err(|_| PyTypeError::new_err("__arrow_c_array__()[1] is not a PyCapsule"))?;

    let schema_ptr = schema_cap
        .pointer_checked(Some(c"arrow_schema"))
        .map_err(|e| PyRuntimeError::new_err(format!("invalid arrow_schema PyCapsule: {e}")))?
        .cast::<ArrowSchema>();
    let array_ptr = array_cap
        .pointer_checked(Some(c"arrow_array"))
        .map_err(|e| PyRuntimeError::new_err(format!("invalid arrow_array PyCapsule: {e}")))?
        .cast::<ArrowArray>();

    if !schema_ptr.is_aligned() || !array_ptr.is_aligned() {
        return Err(PyValueError::new_err(
            "arrow_schema or arrow_array PyCapsule pointer is misaligned",
        ));
    }

    #[allow(
        unsafe_code,
        reason = "Arrow C Data PyCapsule ABI requires ptr::replace ownership transfer after pointer_checked and alignment validation"
    )]
    // SAFETY: Both capsule names, non-null pointers, and alignments were verified above.
    // Replacing with empty structs leaves `release = None` in the capsules so Python GC performs
    // a safe no-op while `OwnedArrowSchema` / `OwnedArrowArray` own and release both structs.
    let (schema, array) = unsafe {
        (
            OwnedArrowSchema(std::ptr::replace(schema_ptr.as_ptr(), ArrowSchema::empty())),
            OwnedArrowArray(std::ptr::replace(array_ptr.as_ptr(), ArrowArray::empty())),
        )
    };
    Ok((schema, array))
}

/// Consume a struct-typed `__arrow_c_array__` object directly into a `so_core::Table`.
fn extract_from_arrow_c_array_table(
    obj: &Bound<'_, PyAny>,
    wanted: Option<&HashSet<&str>>,
) -> PyResult<Option<Table>> {
    if !obj.hasattr("__arrow_c_array__")? {
        return Ok(None);
    }
    let (schema, array) = take_arrow_c_array(obj)?;
    let specs = parse_struct_schema(&schema.0, wanted)?;
    let mut accs: Vec<Option<ColumnAcc>> =
        specs.iter().map(|(_, k)| k.map(ColumnAcc::new)).collect();
    let mut total_rows = 0usize;
    push_struct_batch(&array.0, &specs, &mut accs, &mut total_rows)?;

    let mut table = Table::new();
    for ((name, _), acc_opt) in specs.into_iter().zip(accs) {
        if let Some(acc) = acc_opt {
            table.insert(name, acc.finish()).map_err(so_err_to_py)?;
        }
    }
    insert_row_anchor_if_empty(&mut table, total_rows, wanted)?;
    Ok(Some(table))
}

/// Consume a single-column `__arrow_c_array__` object directly into an `OwnedColumn`.
fn extract_arrow_c_array_column(obj: &Bound<'_, PyAny>, col_name: &str) -> PyResult<OwnedColumn> {
    let (schema, array) = take_arrow_c_array(obj)?;
    let kind = parse_arrow_col_kind(&schema.0, col_name)?;
    let mut acc = ColumnAcc::new(kind);
    acc.push_chunk(&array.0, kind, col_name)?;
    Ok(acc.finish())
}

// ============================================================================
// NumPy / Python Sequence / Pandas Column Ingestion (Zero unsafe!)
// ============================================================================

fn is_missing_py_scalar(val: &Bound<'_, PyAny>) -> bool {
    if val.is_none() {
        return true;
    }
    if let Ok(f) = val.extract::<f64>()
        && f.is_nan()
    {
        return true;
    }
    // Recognize pandas.NA / NAType without importing pandas.
    if let Ok(ty_name) = val.get_type().name()
        && ty_name == "NAType"
    {
        return true;
    }
    false
}

/// Remap discovery-order categorical codes into exact lexicographical level order matching
/// `encode_optional_strings`.
fn finish_indexed_strings(mut codes: Vec<i32>, level_map: IndexMap<String, i32>) -> OwnedColumn {
    let k = level_map.len();
    let mut order: Vec<(usize, String)> = level_map.into_keys().enumerate().collect();
    if order.windows(2).all(|w| w[0].1 <= w[1].1) {
        let levels: Vec<String> = order.into_iter().map(|(_, s)| s).collect();
        return OwnedColumn::Categorical { codes, levels };
    }
    order.sort_by(|a, b| a.1.cmp(&b.1));
    let mut remap = vec![0i32; k];
    let mut levels = Vec::with_capacity(k);
    for (new_idx, (old_idx, s)) in order.into_iter().enumerate() {
        remap[old_idx] = new_idx as i32;
        levels.push(s);
    }
    for c in &mut codes {
        if *c >= 0 {
            *c = remap[*c as usize];
        }
    }
    OwnedColumn::Categorical { codes, levels }
}

/// Fast single-pass homogeneous exact-type sequence extractor (`PyString|None`, `PyFloat|PyInt|None`,
/// `PyInt`, `PyBool`). Returns `Ok(None)` if any non-matching or non-exact element appears so the
/// caller falls back seamlessly to the full mixed-type / masked-array / NAType validator.
fn try_extract_homogeneous_seq<'py, I>(mut iter: I, len: usize) -> PyResult<Option<OwnedColumn>>
where
    I: Iterator<Item = Bound<'py, PyAny>>,
{
    if len == 0 {
        return Ok(Some(OwnedColumn::F64(Vec::new())));
    }

    let mut leading_none = 0usize;
    let first = loop {
        match iter.next() {
            None => return Ok(Some(OwnedColumn::F64(vec![f64::NAN; leading_none]))),
            Some(item) if item.is_none() => leading_none += 1,
            Some(item) => break item,
        }
    };

    if first.is_exact_instance_of::<PyString>() {
        let Ok(first_s) = first.cast::<PyString>()?.to_str() else {
            return Ok(None);
        };
        let mut codes = Vec::with_capacity(len);
        codes.resize(leading_none, -1);
        let mut level_map: IndexMap<String, i32> = IndexMap::new();
        level_map.insert(first_s.to_owned(), 0);
        codes.push(0);
        for item in iter {
            if item.is_none() {
                codes.push(-1);
            } else if item.is_exact_instance_of::<PyString>() {
                let Ok(s) = item.cast::<PyString>()?.to_str() else {
                    return Ok(None);
                };
                if let Some(&code) = level_map.get(s) {
                    codes.push(code);
                } else {
                    let new_code = i32::try_from(level_map.len()).map_err(|_| {
                        PyValueError::new_err("categorical level count exceeds i32::MAX")
                    })?;
                    level_map.insert(s.to_owned(), new_code);
                    codes.push(new_code);
                }
            } else {
                return Ok(None);
            }
        }
        return Ok(Some(finish_indexed_strings(codes, level_map)));
    }

    if first.is_exact_instance_of::<PyFloat>() {
        let first_v = first.extract::<f64>()?;
        let mut vals = Vec::with_capacity(len);
        vals.resize(leading_none, f64::NAN);
        vals.push(first_v);
        for item in iter {
            if item.is_exact_instance_of::<PyFloat>() {
                vals.push(item.extract::<f64>()?);
            } else if item.is_none() {
                vals.push(f64::NAN);
            } else if item.is_exact_instance_of::<PyInt>() {
                let Ok(v) = item.extract::<f64>() else {
                    return Ok(None);
                };
                vals.push(v);
            } else {
                return Ok(None);
            }
        }
        return Ok(Some(OwnedColumn::F64(vals)));
    }

    if first.is_exact_instance_of::<PyInt>() {
        if leading_none == 0 {
            let Ok(first_i) = first.extract::<i64>() else {
                return Ok(None);
            };
            let mut vals = Vec::with_capacity(len);
            vals.push(first_i);
            for item in iter {
                if item.is_exact_instance_of::<PyInt>()
                    && let Ok(v) = item.extract::<i64>()
                {
                    vals.push(v);
                } else {
                    return Ok(None);
                }
            }
            return Ok(Some(OwnedColumn::I64(vals)));
        }
        let Ok(first_v) = first.extract::<f64>() else {
            return Ok(None);
        };
        let mut vals = Vec::with_capacity(len);
        vals.resize(leading_none, f64::NAN);
        vals.push(first_v);
        for item in iter {
            if item.is_exact_instance_of::<PyInt>() || item.is_exact_instance_of::<PyFloat>() {
                let Ok(v) = item.extract::<f64>() else {
                    return Ok(None);
                };
                vals.push(v);
            } else if item.is_none() {
                vals.push(f64::NAN);
            } else {
                return Ok(None);
            }
        }
        return Ok(Some(OwnedColumn::F64(vals)));
    }

    if first.is_exact_instance_of::<PyBool>() {
        if leading_none == 0 {
            let mut vals = Vec::with_capacity(len);
            vals.push(first.is_truthy()?);
            for item in iter {
                if item.is_exact_instance_of::<PyBool>() {
                    vals.push(item.is_truthy()?);
                } else {
                    return Ok(None);
                }
            }
            return Ok(Some(OwnedColumn::Bool(vals)));
        }
        let mut vals = Vec::with_capacity(len);
        vals.resize(leading_none, f64::NAN);
        vals.push(if first.is_truthy()? { 1.0 } else { 0.0 });
        for item in iter {
            if item.is_exact_instance_of::<PyBool>() {
                vals.push(if item.is_truthy()? { 1.0 } else { 0.0 });
            } else if item.is_none() {
                vals.push(f64::NAN);
            } else {
                return Ok(None);
            }
        }
        return Ok(Some(OwnedColumn::F64(vals)));
    }

    Ok(None)
}

fn extract_mixed_items(items: &[Bound<'_, PyAny>], col_name: &str) -> PyResult<OwnedColumn> {
    let mut has_str = false;
    let mut has_float = false;
    let mut has_int = false;
    let mut has_bool = false;
    let mut has_missing = false;

    for item in items {
        if item.is_none() {
            has_missing = true;
            continue;
        }
        if item.is_exact_instance_of::<PyString>() {
            has_str = true;
            continue;
        }
        if item.is_exact_instance_of::<PyFloat>() {
            if item.extract::<f64>()?.is_nan() {
                has_missing = true;
            } else {
                has_float = true;
            }
            continue;
        }
        if item.is_exact_instance_of::<PyBool>() {
            has_bool = true;
            continue;
        }
        if item.is_exact_instance_of::<PyInt>() {
            has_int = true;
            continue;
        }

        reject_numpy_masked(item, col_name)?;
        if is_missing_py_scalar(item) {
            has_missing = true;
            continue;
        }
        if item.is_instance_of::<PyBool>() {
            has_bool = true;
        } else if item.is_instance_of::<PyInt>() {
            has_int = true;
        } else if item.is_instance_of::<PyFloat>() {
            has_float = true;
        } else if item.is_instance_of::<PyString>() {
            has_str = true;
        } else if item.extract::<bool>().is_ok()
            && item
                .get_type()
                .name()
                .is_ok_and(|n| n == "bool" || n == "bool_")
        {
            has_bool = true;
        } else if item.extract::<i64>().is_ok()
            && item.get_type().name().is_ok_and(|n| {
                n.to_string().starts_with("int") || n.to_string().starts_with("uint")
            })
        {
            has_int = true;
        } else if item.extract::<f64>().is_ok() {
            has_float = true;
        } else {
            has_str = true;
        }
    }

    if !has_str && has_bool && (has_int || has_float) {
        return Err(so_err_to_py(so_core::SoError::InvalidInput(format!(
            "column `{col_name}` mixes boolean and numeric values; convert explicitly"
        ))));
    }

    if has_str {
        let mut codes = Vec::with_capacity(items.len());
        let mut level_map: IndexMap<String, i32> = IndexMap::new();
        for item in items {
            if item.is_none() {
                codes.push(-1);
            } else if item.is_exact_instance_of::<PyString>()
                && let Ok(s) = item.cast::<PyString>()?.to_str()
            {
                if let Some(&code) = level_map.get(s) {
                    codes.push(code);
                } else {
                    let new_code = i32::try_from(level_map.len()).map_err(|_| {
                        PyValueError::new_err("categorical level count exceeds i32::MAX")
                    })?;
                    level_map.insert(s.to_owned(), new_code);
                    codes.push(new_code);
                }
            } else if is_missing_py_scalar(item) {
                codes.push(-1);
            } else {
                let s_owned = item.str()?.to_string();
                if let Some(&code) = level_map.get(s_owned.as_str()) {
                    codes.push(code);
                } else {
                    let new_code = i32::try_from(level_map.len()).map_err(|_| {
                        PyValueError::new_err("categorical level count exceeds i32::MAX")
                    })?;
                    level_map.insert(s_owned, new_code);
                    codes.push(new_code);
                }
            }
        }
        Ok(finish_indexed_strings(codes, level_map))
    } else if has_float || (has_missing && (has_int || has_bool)) {
        let mut vals = Vec::with_capacity(items.len());
        for item in items {
            if item.is_none() {
                vals.push(f64::NAN);
            } else if item.is_exact_instance_of::<PyFloat>() {
                vals.push(item.extract::<f64>()?);
            } else if item.is_exact_instance_of::<PyBool>() {
                vals.push(if item.is_truthy()? { 1.0 } else { 0.0 });
            } else if item.is_exact_instance_of::<PyInt>() {
                vals.push(item.extract::<f64>()?);
            } else if is_missing_py_scalar(item) {
                vals.push(f64::NAN);
            } else if item.is_instance_of::<PyBool>() {
                vals.push(if item.extract::<bool>()? { 1.0 } else { 0.0 });
            } else {
                vals.push(item.extract::<f64>()?);
            }
        }
        Ok(OwnedColumn::F64(vals))
    } else if has_int {
        let mut vals = Vec::with_capacity(items.len());
        for item in items {
            vals.push(item.extract::<i64>()?);
        }
        Ok(OwnedColumn::I64(vals))
    } else if has_bool {
        let mut vals = Vec::with_capacity(items.len());
        for item in items {
            vals.push(item.extract::<bool>()?);
        }
        Ok(OwnedColumn::Bool(vals))
    } else {
        // Empty or all-missing sequence defaults to F64 (NaN for missing rows)
        Ok(OwnedColumn::F64(vec![f64::NAN; items.len()]))
    }
}

fn extract_column_from_py(obj: &Bound<'_, PyAny>, col_name: &str) -> PyResult<OwnedColumn> {
    // 0. Exact Python `list` / `tuple` fast path: bypasses Arrow/Pandas/NumPy attribute probes
    //    and runs a zero-exception single-pass exact-type encoder with seamless mixed fallback.
    if obj.is_exact_instance_of::<PyList>() {
        let list = obj.cast::<PyList>()?;
        if let Some(col) = try_extract_homogeneous_seq(list.iter(), list.len())? {
            return Ok(col);
        }
        let items: Vec<Bound<'_, PyAny>> = list.iter().collect();
        return extract_mixed_items(&items, col_name);
    }
    if obj.is_exact_instance_of::<PyTuple>() {
        let tuple = obj.cast::<PyTuple>()?;
        if let Some(col) = try_extract_homogeneous_seq(tuple.iter(), tuple.len())? {
            return Ok(col);
        }
        let items: Vec<Bound<'_, PyAny>> = tuple.iter().collect();
        return extract_mixed_items(&items, col_name);
    }

    reject_numpy_masked(obj, col_name)?;

    // 1. Direct Arrow C Array column (PyArrow Array, Polars Series, Arrow-backed Pandas Series)
    if obj.hasattr("__arrow_c_array__")? {
        return extract_arrow_c_array_column(obj, col_name);
    }

    // 2. Pandas Categorical Series (`dtype.name == "category"`) without importing pandas
    if obj.hasattr("dtype")?
        && let Ok(dtype) = obj.getattr("dtype")
        && let Ok(name_attr) = dtype.getattr("name")
        && let Ok(name_str) = name_attr.str()
        && name_str == "category"
        && obj.hasattr("cat")?
    {
        let cat = obj.getattr("cat")?;
        let categories = cat.getattr("categories")?;
        let mut levels: Vec<String> = Vec::new();
        for lv in categories.try_iter()? {
            levels.push(lv?.str()?.to_string());
        }
        let codes_np = cat.getattr("codes")?.call_method0("to_numpy")?;
        let codes: Vec<i32> = if let Ok(a) = codes_np.extract::<PyReadonlyArray1<'_, i8>>() {
            a.as_array().iter().map(|&v| i32::from(v)).collect()
        } else if let Ok(a) = codes_np.extract::<PyReadonlyArray1<'_, i16>>() {
            a.as_array().iter().map(|&v| i32::from(v)).collect()
        } else if let Ok(a) = codes_np.extract::<PyReadonlyArray1<'_, i32>>() {
            a.as_array().iter().copied().collect()
        } else if let Ok(a) = codes_np.extract::<PyReadonlyArray1<'_, i64>>() {
            a.as_array()
                .iter()
                .map(|&v| {
                    i32::try_from(v).map_err(|_| {
                        PyValueError::new_err(format!(
                            "categorical code {v} out of i32 range in `{col_name}`"
                        ))
                    })
                })
                .collect::<PyResult<Vec<i32>>>()?
        } else {
            codes_np.extract::<Vec<i32>>()?
        };
        return Ok(OwnedColumn::Categorical { codes, levels });
    }

    // 3. Unwrap Series-like objects exposing `.to_numpy()` (e.g. Pandas Series)
    let target = if obj.hasattr("to_numpy")? && !obj.is_instance_of::<PyString>() {
        obj.call_method0("to_numpy")?
    } else {
        obj.clone()
    };
    reject_numpy_masked(&target, col_name)?;

    // 4. Zero-copy typed 1D NumPy arrays
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, f64>>() {
        let data = match arr.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => arr.as_array().iter().copied().collect(),
        };
        return Ok(OwnedColumn::F64(data));
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, f32>>() {
        let data: Vec<f64> = arr.as_array().iter().map(|&v| f64::from(v)).collect();
        return Ok(OwnedColumn::F64(data));
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, i64>>() {
        let data = match arr.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => arr.as_array().iter().copied().collect(),
        };
        return Ok(OwnedColumn::I64(data));
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, i32>>() {
        let data: Vec<i64> = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok(OwnedColumn::I64(data));
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, i16>>() {
        let data: Vec<i64> = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok(OwnedColumn::I64(data));
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, i8>>() {
        let data: Vec<i64> = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok(OwnedColumn::I64(data));
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, u32>>() {
        let data: Vec<i64> = arr.as_array().iter().map(|&v| i64::from(v)).collect();
        return Ok(OwnedColumn::I64(data));
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, bool>>() {
        let data = match arr.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => arr.as_array().iter().copied().collect(),
        };
        return Ok(OwnedColumn::Bool(data));
    }

    // Check if NumPy unicode string array (`dtype.kind in ('U', 'S')`) or generic object/sequence
    if target.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "column `{col_name}` must be a 1D array or sequence, not a scalar str"
        )));
    }

    let items: Vec<Bound<'_, PyAny>> = target
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "column `{col_name}` is not a supported NumPy array, Arrow array, or sequence"
            ))
        })?
        .collect::<PyResult<Vec<_>>>()?;

    extract_mixed_items(&items, col_name)
}

/// Extract a `so_core::Table` from any supported Python tabular source:
///
/// 1. Any Arrow C Stream PyCapsule producer (`__arrow_c_stream__`: Polars `DataFrame`,
///    PyArrow `Table`/`RecordBatch`, Pandas 3.x `DataFrame`, DuckDB, etc.).
/// 2. Polars `LazyFrame` (`.collect()` -> `__arrow_c_stream__`).
/// 3. Any Arrow C Data struct array (`__arrow_c_array__`).
/// 4. Python `dict[str, np.ndarray | Sequence]` with zero-copy NumPy extraction.
/// 5. DataFrame-like objects exposing `.columns` and `.__getitem__` (e.g. Pandas 2.x).
pub(crate) fn extract_table(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Table> {
    extract_table_inner(py, obj, None)
}

/// Extract only columns named in `wanted` from any supported Python tabular source while
/// preserving full row-count consistency validation across all columns (rejecting ragged dicts
/// cleanly).
pub(crate) fn extract_table_selected(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    wanted: &HashSet<&str>,
) -> PyResult<Table> {
    extract_table_inner(py, obj, Some(wanted))
}

/// Validate an unreferenced column in scoped table extraction (`extract_table_selected`) in
/// O(1) for standard dense arrays/lists/Series while preserving `MaskedArray`, scalar-`str`,
/// and row-count consistency checks.
fn validate_skipped_py_column(v: &Bound<'_, PyAny>, col_name: &str) -> PyResult<usize> {
    if v.is_exact_instance_of::<PyList>() {
        return Ok(v.cast::<PyList>()?.len());
    }
    if v.is_exact_instance_of::<PyTuple>() {
        return Ok(v.cast::<PyTuple>()?.len());
    }
    reject_numpy_masked(v, col_name)?;
    if v.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "column `{col_name}` must be a 1D array or sequence, not a scalar str"
        )));
    }
    if let Ok(n) = v.len() {
        Ok(n)
    } else {
        Ok(extract_column_from_py(v, col_name)?.len())
    }
}

fn check_col_len(expected_len: &mut Option<usize>, col_name: &str, len: usize) -> PyResult<()> {
    if let Some(exp) = *expected_len {
        if len != exp {
            return Err(so_err_to_py(so_core::SoError::DimensionMismatch {
                context: format!("table column '{col_name}'"),
                expected: exp,
                actual: len,
            }));
        }
    } else {
        *expected_len = Some(len);
    }
    Ok(())
}

fn extract_table_inner(
    _py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    wanted: Option<&HashSet<&str>>,
) -> PyResult<Table> {
    // 1. Arrow C Stream PyCapsule (Polars DataFrame, PyArrow Table/RecordBatch, Pandas 3.x, DuckDB)
    if let Some(table) = extract_from_arrow_c_stream(obj, wanted)? {
        return Ok(table);
    }

    // 2. Polars LazyFrame (`.collect()` -> `__arrow_c_stream__`)
    if let Ok(mod_name) = obj.get_type().module()
        && mod_name.to_str().is_ok_and(|m| m.starts_with("polars"))
        && obj.hasattr("collect")?
    {
        let collected = obj.call_method0("collect")?;
        if let Some(table) = extract_from_arrow_c_stream(&collected, wanted)? {
            return Ok(table);
        }
    }

    // 3. Arrow C Array struct PyCapsule
    if let Some(table) = extract_from_arrow_c_array_table(obj, wanted)? {
        return Ok(table);
    }

    // 4. Python dict[str, array | sequence]
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut table = Table::new();
        let mut expected_len: Option<usize> = None;
        for (k, v) in dict.iter() {
            if let Some(wanted_set) = wanted {
                let key_owned: String;
                let col_name: &str = if k.is_exact_instance_of::<PyString>()
                    && let Ok(s) = k.cast::<PyString>()?.to_str()
                {
                    s
                } else {
                    key_owned = k.str()?.to_string();
                    key_owned.as_str()
                };
                if !wanted_set.contains(col_name) {
                    let len = validate_skipped_py_column(&v, col_name)?;
                    check_col_len(&mut expected_len, col_name, len)?;
                    continue;
                }
                let col = extract_column_from_py(&v, col_name)?;
                check_col_len(&mut expected_len, col_name, col.len())?;
                table
                    .insert(col_name.to_owned(), col)
                    .map_err(so_err_to_py)?;
            } else {
                let col_name = k.str()?.to_string();
                let col = extract_column_from_py(&v, &col_name)?;
                table.insert(col_name, col).map_err(so_err_to_py)?;
            }
        }
        if let Some(n) = expected_len {
            insert_row_anchor_if_empty(&mut table, n, wanted)?;
        }
        return Ok(table);
    }

    // 5. DataFrame-like object with `.columns` and `.__getitem__` (Pandas 2.x without Arrow stream)
    if obj.hasattr("columns")? && obj.hasattr("__getitem__")? {
        let cols_attr = obj.getattr("columns")?;
        let mut table = Table::new();
        let df_len = obj.len().ok();
        let mut expected_len: Option<usize> = None;
        for col_any in cols_attr.try_iter()? {
            let col_key = col_any?;
            if let Some(wanted_set) = wanted {
                let key_owned: String;
                let col_name: &str = if col_key.is_exact_instance_of::<PyString>()
                    && let Ok(s) = col_key.cast::<PyString>()?.to_str()
                {
                    s
                } else {
                    key_owned = col_key.str()?.to_string();
                    key_owned.as_str()
                };
                let series = obj.get_item(col_name)?;
                if !wanted_set.contains(col_name) {
                    let len = validate_skipped_py_column(&series, col_name)?;
                    check_col_len(&mut expected_len, col_name, len)?;
                    if let Some(dl) = df_len
                        && len != dl
                    {
                        return Err(so_err_to_py(so_core::SoError::DimensionMismatch {
                            context: format!("table column '{col_name}'"),
                            expected: dl,
                            actual: len,
                        }));
                    }
                    continue;
                }
                let col = extract_column_from_py(&series, col_name)?;
                let len = col.len();
                check_col_len(&mut expected_len, col_name, len)?;
                if let Some(dl) = df_len
                    && len != dl
                {
                    return Err(so_err_to_py(so_core::SoError::DimensionMismatch {
                        context: format!("table column '{col_name}'"),
                        expected: dl,
                        actual: len,
                    }));
                }
                table
                    .insert(col_name.to_owned(), col)
                    .map_err(so_err_to_py)?;
            } else {
                let col_name = col_key.str()?.to_string();
                let series = obj.get_item(col_name.as_str())?;
                let col = extract_column_from_py(&series, &col_name)?;
                table.insert(col_name, col).map_err(so_err_to_py)?;
            }
        }
        if let Some(n) = expected_len.or(df_len) {
            insert_row_anchor_if_empty(&mut table, n, wanted)?;
        }
        return Ok(table);
    }

    let ty = obj
        .get_type()
        .name()
        .map_or_else(|_| "unknown".to_owned(), |s| s.to_string());
    Err(PyTypeError::new_err(format!(
        "expected an Arrow PyCapsule DataFrame/Table (Polars, PyArrow, Pandas), or dict[str, array], got {ty}"
    )))
}

// ============================================================================
// Zero-Copy Apache Arrow C Stream Export for `InferenceData`
// ============================================================================

/// `Send` transparent wrapper so `PyCapsule::new_with_destructor` carries a valid
/// `*mut ArrowArrayStream` directly as the capsule pointer.
#[repr(transparent)]
struct ExportedArrowStream(ArrowArrayStream);

#[allow(
    unsafe_code,
    reason = "ArrowArrayStream private_data holds Send Arc<InferenceData> and is exclusively owned by the capsule"
)]
// SAFETY: `ExportedArrowStream`'s `private_data` exclusively owns `InferenceDataStreamState`,
// which contains only `Arc<InferenceData>` (`Send + Sync`) and `Vec<CString>` / `bool`.
unsafe impl Send for ExportedArrowStream {}

struct ExportSchemaLeafPrivate {
    name: CString,
    format: CString,
}

struct ExportSchemaStructPrivate {
    name: CString,
    format: CString,
    children_ptrs: Box<[*mut ArrowSchema]>,
}

struct ExportArrayI64Private {
    data: Box<[i64]>,
    buffers: [*const c_void; 2],
}

struct ExportArrayF64SlicePrivate {
    owner: Arc<InferenceData>,
    buffers: [*const c_void; 2],
}

struct ExportArrayStructPrivate {
    buffers: [*const c_void; 1],
    children_ptrs: Box<[*mut ArrowArray]>,
}

struct InferenceDataStreamState {
    owner: Arc<InferenceData>,
    param_cnames: Vec<CString>,
    emitted: bool,
    last_error: Option<CString>,
}

#[allow(
    unsafe_code,
    reason = "Apache Arrow C Data Interface schema release callback with unwind barrier"
)]
unsafe extern "C" fn release_export_schema_leaf(schema: *mut ArrowSchema) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if schema.is_null() {
            return;
        }
        // SAFETY: `schema` was created by `build_leaf_schema` and `release` is called at most once.
        unsafe {
            if (*schema).release.is_none() {
                return;
            }
            let priv_ptr = (*schema).private_data.cast::<ExportSchemaLeafPrivate>();
            if !priv_ptr.is_null() {
                drop(Box::from_raw(priv_ptr));
            }
            (*schema).name = std::ptr::null();
            (*schema).format = std::ptr::null();
            (*schema).private_data = std::ptr::null_mut();
            (*schema).release = None;
        }
    }));
}

#[allow(
    unsafe_code,
    reason = "Apache Arrow C Data Interface struct schema release callback with unwind barrier"
)]
unsafe extern "C" fn release_export_schema_struct(schema: *mut ArrowSchema) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if schema.is_null() {
            return;
        }
        // SAFETY: `schema` was created by `idata_stream_get_schema` and owns its heap-allocated children.
        unsafe {
            if (*schema).release.is_none() {
                return;
            }
            let priv_ptr = (*schema).private_data.cast::<ExportSchemaStructPrivate>();
            if !priv_ptr.is_null() {
                let priv_box = Box::from_raw(priv_ptr);
                for &child in &priv_box.children_ptrs {
                    if !child.is_null() {
                        if let Some(rel) = (*child).release {
                            rel(child);
                        }
                        drop(Box::from_raw(child));
                    }
                }
                drop(priv_box);
            }
            (*schema).name = std::ptr::null();
            (*schema).format = std::ptr::null();
            (*schema).children = std::ptr::null_mut();
            (*schema).private_data = std::ptr::null_mut();
            (*schema).release = None;
        }
    }));
}

#[allow(
    unsafe_code,
    reason = "Apache Arrow C Data Interface i64 array release callback with unwind barrier"
)]
unsafe extern "C" fn release_export_array_i64(array: *mut ArrowArray) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if array.is_null() {
            return;
        }
        // SAFETY: `array` was created by `build_i64_array` and `release` is called at most once.
        unsafe {
            if (*array).release.is_none() {
                return;
            }
            let priv_ptr = (*array).private_data.cast::<ExportArrayI64Private>();
            if !priv_ptr.is_null() {
                drop(Box::from_raw(priv_ptr));
            }
            (*array).buffers = std::ptr::null_mut();
            (*array).private_data = std::ptr::null_mut();
            (*array).release = None;
        }
    }));
}

#[allow(
    unsafe_code,
    reason = "Apache Arrow C Data Interface zero-copy f64 slice array release callback with unwind barrier"
)]
unsafe extern "C" fn release_export_array_f64_slice(array: *mut ArrowArray) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if array.is_null() {
            return;
        }
        // SAFETY: `array` was created by `build_f64_slice_array` and owns one `Arc<InferenceData>` ref.
        unsafe {
            if (*array).release.is_none() {
                return;
            }
            let priv_ptr = (*array).private_data.cast::<ExportArrayF64SlicePrivate>();
            if !priv_ptr.is_null() {
                drop(Box::from_raw(priv_ptr));
            }
            (*array).buffers = std::ptr::null_mut();
            (*array).private_data = std::ptr::null_mut();
            (*array).release = None;
        }
    }));
}

#[allow(
    unsafe_code,
    reason = "Apache Arrow C Data Interface struct array release callback with unwind barrier"
)]
unsafe extern "C" fn release_export_array_struct(array: *mut ArrowArray) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if array.is_null() {
            return;
        }
        // SAFETY: `array` was created by `idata_stream_get_next` and owns its heap-allocated child arrays.
        unsafe {
            if (*array).release.is_none() {
                return;
            }
            let priv_ptr = (*array).private_data.cast::<ExportArrayStructPrivate>();
            if !priv_ptr.is_null() {
                let priv_box = Box::from_raw(priv_ptr);
                for &child in &priv_box.children_ptrs {
                    if !child.is_null() {
                        if let Some(rel) = (*child).release {
                            rel(child);
                        }
                        drop(Box::from_raw(child));
                    }
                }
                drop(priv_box);
            }
            (*array).buffers = std::ptr::null_mut();
            (*array).children = std::ptr::null_mut();
            (*array).private_data = std::ptr::null_mut();
            (*array).release = None;
        }
    }));
}

fn build_leaf_schema(name: CString, fmt: CString) -> *mut ArrowSchema {
    let priv_ptr = Box::into_raw(Box::new(ExportSchemaLeafPrivate { name, format: fmt }));
    #[allow(
        unsafe_code,
        reason = "Derive C string pointers after Box::into_raw freezes heap address and provenance"
    )]
    // SAFETY: `priv_ptr` was just allocated via `Box::into_raw`; deriving `name`/`format` pointers
    // post-move preserves Stacked/Tree Borrows provenance for the entire lifetime until release.
    let (name_ptr, fmt_ptr) = unsafe { ((*priv_ptr).name.as_ptr(), (*priv_ptr).format.as_ptr()) };
    Box::into_raw(Box::new(ArrowSchema {
        format: fmt_ptr,
        name: name_ptr,
        metadata: std::ptr::null(),
        flags: 0,
        n_children: 0,
        children: std::ptr::null_mut(),
        dictionary: std::ptr::null_mut(),
        release: Some(release_export_schema_leaf),
        private_data: priv_ptr.cast::<c_void>(),
    }))
}

fn build_i64_array(data: Vec<i64>, len_i64: i64) -> *mut ArrowArray {
    let priv_ptr = Box::into_raw(Box::new(ExportArrayI64Private {
        data: data.into_boxed_slice(),
        buffers: [std::ptr::null(), std::ptr::null()],
    }));
    #[allow(
        unsafe_code,
        reason = "Derive data and buffers pointers after Box::into_raw freezes heap address and provenance"
    )]
    // SAFETY: `priv_ptr` is exclusively owned and pinned on the heap; deriving `data.as_ptr()` and
    // `buffers.as_mut_ptr()` post-move guarantees valid provenance until `release_export_array_i64`.
    let buffers_ptr = unsafe {
        let data_ptr = (*priv_ptr).data.as_ptr().cast::<c_void>();
        (*priv_ptr).buffers[1] = data_ptr;
        (*priv_ptr).buffers.as_mut_ptr()
    };
    Box::into_raw(Box::new(ArrowArray {
        length: len_i64,
        null_count: 0,
        offset: 0,
        n_buffers: 2,
        n_children: 0,
        buffers: buffers_ptr,
        children: std::ptr::null_mut(),
        dictionary: std::ptr::null_mut(),
        release: Some(release_export_array_i64),
        private_data: priv_ptr.cast::<c_void>(),
    }))
}

fn build_f64_slice_array(
    owner: Arc<InferenceData>,
    param_idx: usize,
    expected_len: usize,
    len_i64: i64,
) -> Option<*mut ArrowArray> {
    let priv_ptr = Box::into_raw(Box::new(ExportArrayF64SlicePrivate {
        owner,
        buffers: [std::ptr::null(), std::ptr::null()],
    }));
    #[allow(
        unsafe_code,
        reason = "Derive zero-copy Arc<InferenceData> slice and buffers pointers post Box::into_raw"
    )]
    // SAFETY: `priv_ptr` is exclusively owned on the heap; deriving both the immutable parameter
    // slice pointer from `(*priv_ptr).owner` and `(*priv_ptr).buffers.as_mut_ptr()` after
    // `Box::into_raw` guarantees stable provenance until `release_export_array_f64_slice`.
    let buffers_ptr = unsafe {
        let Ok(slice) = (*priv_ptr).owner.param_slice_at(param_idx) else {
            drop(Box::from_raw(priv_ptr));
            return None;
        };
        if slice.len() != expected_len {
            drop(Box::from_raw(priv_ptr));
            return None;
        }
        (*priv_ptr).buffers[1] = slice.as_ptr().cast::<c_void>();
        (*priv_ptr).buffers.as_mut_ptr()
    };
    Some(Box::into_raw(Box::new(ArrowArray {
        length: len_i64,
        null_count: 0,
        offset: 0,
        n_buffers: 2,
        n_children: 0,
        buffers: buffers_ptr,
        children: std::ptr::null_mut(),
        dictionary: std::ptr::null_mut(),
        release: Some(release_export_array_f64_slice),
        private_data: priv_ptr.cast::<c_void>(),
    })))
}

#[allow(
    unsafe_code,
    reason = "Apache Arrow C Stream Interface get_schema FFI callback with unwind barrier"
)]
unsafe extern "C" fn idata_stream_get_schema(
    stream: *mut ArrowArrayStream,
    out: *mut ArrowSchema,
) -> c_int {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if stream.is_null() || out.is_null() {
            return 22; // EINVAL
        }
        // SAFETY: `stream` is live and `private_data` points to `InferenceDataStreamState`.
        unsafe {
            let state_ptr = (*stream).private_data.cast::<InferenceDataStreamState>();
            if state_ptr.is_null() {
                return 22;
            }
            let state = &mut *state_ptr;
            let n_params = state.param_cnames.len();
            let mut children = Vec::with_capacity(2 + n_params);
            children.push(build_leaf_schema(
                CString::from(c"chain"),
                CString::from(c"l"),
            ));
            children.push(build_leaf_schema(
                CString::from(c"draw"),
                CString::from(c"l"),
            ));
            for cname in &state.param_cnames {
                children.push(build_leaf_schema(cname.clone(), CString::from(c"g")));
            }
            let children_ptrs = children.into_boxed_slice();
            let Ok(n_children) = i64::try_from(children_ptrs.len()) else {
                for &child in &children_ptrs {
                    if let Some(rel) = (*child).release {
                        rel(child);
                    }
                    drop(Box::from_raw(child));
                }
                state.last_error = Some(CString::from(c"Arrow schema child count overflow"));
                return 12; // ENOMEM
            };
            let priv_ptr = Box::into_raw(Box::new(ExportSchemaStructPrivate {
                name: CString::from(c""),
                format: CString::from(c"+s"),
                children_ptrs,
            }));
            let root_name_ptr = (*priv_ptr).name.as_ptr();
            let root_fmt_ptr = (*priv_ptr).format.as_ptr();
            let children_raw = (*priv_ptr).children_ptrs.as_mut_ptr();
            *out = ArrowSchema {
                format: root_fmt_ptr,
                name: root_name_ptr,
                metadata: std::ptr::null(),
                flags: 0,
                n_children,
                children: children_raw,
                dictionary: std::ptr::null_mut(),
                release: Some(release_export_schema_struct),
                private_data: priv_ptr.cast::<c_void>(),
            };
            0
        }
    }));
    result.unwrap_or(5) // EIO on unexpected unwind
}

#[allow(
    unsafe_code,
    reason = "Apache Arrow C Stream Interface get_next FFI callback with unwind barrier"
)]
unsafe extern "C" fn idata_stream_get_next(
    stream: *mut ArrowArrayStream,
    out: *mut ArrowArray,
) -> c_int {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if stream.is_null() || out.is_null() {
            return 22; // EINVAL
        }
        // SAFETY: `stream` is live and `private_data` points to `InferenceDataStreamState`.
        unsafe {
            let state_ptr = (*stream).private_data.cast::<InferenceDataStreamState>();
            if state_ptr.is_null() {
                return 22;
            }
            let state = &mut *state_ptr;
            if state.emitted {
                *out = ArrowArray::empty();
                return 0;
            }
            state.emitted = true;

            let n_chains = state.owner.n_chains;
            let n_draws = state.owner.n_draws;
            let Some(total_rows) = n_chains.checked_mul(n_draws) else {
                state.last_error = Some(CString::from(c"InferenceData row count overflow"));
                return 12; // ENOMEM
            };
            let Ok(total_rows_i64) = i64::try_from(total_rows) else {
                state.last_error = Some(CString::from(c"InferenceData row count exceeds i64::MAX"));
                return 12; // ENOMEM
            };
            let (Ok(n_chains_i64), Ok(n_draws_i64)) =
                (i64::try_from(n_chains), i64::try_from(n_draws))
            else {
                state.last_error = Some(CString::from(
                    c"InferenceData chain/draw index exceeds i64::MAX",
                ));
                return 12; // ENOMEM
            };
            let n_params = state.owner.param_names.len();

            let mut chain_col = Vec::with_capacity(total_rows);
            let mut draw_col = Vec::with_capacity(total_rows);
            for c in 0..n_chains_i64 {
                for d in 0..n_draws_i64 {
                    chain_col.push(c);
                    draw_col.push(d);
                }
            }

            let mut children = Vec::with_capacity(2 + n_params);
            children.push(build_i64_array(chain_col, total_rows_i64));
            children.push(build_i64_array(draw_col, total_rows_i64));
            for p_idx in 0..n_params {
                let Some(child_ptr) = build_f64_slice_array(
                    Arc::clone(&state.owner),
                    p_idx,
                    total_rows,
                    total_rows_i64,
                ) else {
                    for child in children {
                        if let Some(rel) = (*child).release {
                            rel(child);
                        }
                        drop(Box::from_raw(child));
                    }
                    state.last_error = Some(CString::from(
                        c"InferenceData parameter slice length mismatch",
                    ));
                    return 22;
                };
                children.push(child_ptr);
            }

            let children_ptrs = children.into_boxed_slice();
            let Ok(n_children) = i64::try_from(children_ptrs.len()) else {
                for &child in &children_ptrs {
                    if let Some(rel) = (*child).release {
                        rel(child);
                    }
                    drop(Box::from_raw(child));
                }
                state.last_error = Some(CString::from(c"Arrow struct child count overflow"));
                return 12; // ENOMEM
            };
            let priv_ptr = Box::into_raw(Box::new(ExportArrayStructPrivate {
                buffers: [std::ptr::null()],
                children_ptrs,
            }));
            let root_buffers_ptr = (*priv_ptr).buffers.as_mut_ptr();
            let children_raw = (*priv_ptr).children_ptrs.as_mut_ptr();
            *out = ArrowArray {
                length: total_rows_i64,
                null_count: 0,
                offset: 0,
                n_buffers: 1,
                n_children,
                buffers: root_buffers_ptr,
                children: children_raw,
                dictionary: std::ptr::null_mut(),
                release: Some(release_export_array_struct),
                private_data: priv_ptr.cast::<c_void>(),
            };
            0
        }
    }));
    result.unwrap_or(5) // EIO on unexpected unwind
}

#[allow(
    unsafe_code,
    reason = "Apache Arrow C Stream Interface get_last_error FFI callback with unwind barrier"
)]
unsafe extern "C" fn idata_stream_get_last_error(stream: *mut ArrowArrayStream) -> *const c_char {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if stream.is_null() {
            return std::ptr::null();
        }
        // SAFETY: `stream` is live and `private_data` points to `InferenceDataStreamState`.
        unsafe {
            let state_ptr = (*stream).private_data.cast::<InferenceDataStreamState>();
            if state_ptr.is_null() {
                return std::ptr::null();
            }
            match &(*state_ptr).last_error {
                Some(msg) => msg.as_ptr(),
                None => std::ptr::null(),
            }
        }
    }));
    result.unwrap_or(std::ptr::null())
}

#[allow(
    unsafe_code,
    reason = "Apache Arrow C Stream Interface release FFI callback with unwind barrier"
)]
unsafe extern "C" fn idata_stream_release(stream: *mut ArrowArrayStream) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if stream.is_null() {
            return;
        }
        // SAFETY: `stream` owns `InferenceDataStreamState` and `release` runs at most once.
        unsafe {
            if (*stream).release.is_none() {
                return;
            }
            let state_ptr = (*stream).private_data.cast::<InferenceDataStreamState>();
            if !state_ptr.is_null() {
                drop(Box::from_raw(state_ptr));
            }
            (*stream).private_data = std::ptr::null_mut();
            (*stream).release = None;
        }
    }));
}

fn destroy_exported_arrow_stream(mut exported: ExportedArrowStream, _ctx: *mut c_void) {
    if let Some(release) = exported.0.release {
        #[allow(
            unsafe_code,
            reason = "Apache Arrow C Stream PyCapsule destructor releases unconsumed stream"
        )]
        // SAFETY: If the consumer did not take ownership (setting `release = None`), the
        // PyCapsule destructor owns the stream and invokes its `release` callback once.
        unsafe {
            release(&mut exported.0);
        }
    }
}

/// Export an immutable [`InferenceData`] posterior trace as a zero-copy Apache Arrow C Stream
/// PyCapsule (`"arrow_array_stream"`).
///
/// The emitted table has columns `chain: int64`, `draw: int64`, and one `float64` column per
/// constrained parameter backed directly by `InferenceData::param_slice_at` with zero copies
/// of posterior draw values.
pub(crate) fn export_inference_data_arrow_stream<'py>(
    py: Python<'py>,
    owner: Arc<InferenceData>,
) -> PyResult<Bound<'py, PyCapsule>> {
    let mut param_cnames = Vec::with_capacity(owner.param_names.len());
    for name in &owner.param_names {
        if name == "chain" || name == "draw" {
            return Err(PyValueError::new_err(format!(
                "parameter name `{name}` collides with reserved Arrow stream coordinate column `{name}`; rename the parameter or use `idata.posterior()` directly"
            )));
        }
        let cname = CString::new(name.as_str()).map_err(|_| {
            PyValueError::new_err(format!(
                "parameter name `{name}` contains an interior NUL byte"
            ))
        })?;
        param_cnames.push(cname);
    }
    let state_ptr = Box::into_raw(Box::new(InferenceDataStreamState {
        owner,
        param_cnames,
        emitted: false,
        last_error: None,
    }));
    let stream = ExportedArrowStream(ArrowArrayStream {
        get_schema: Some(idata_stream_get_schema),
        get_next: Some(idata_stream_get_next),
        get_last_error: Some(idata_stream_get_last_error),
        release: Some(idata_stream_release),
        private_data: state_ptr.cast::<c_void>(),
    });
    PyCapsule::new_with_destructor(
        py,
        stream,
        Some(CString::from(c"arrow_array_stream")),
        destroy_exported_arrow_stream,
    )
}
