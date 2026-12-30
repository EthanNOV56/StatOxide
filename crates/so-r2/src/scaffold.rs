//! Turnkey R package (`--emit-savvy`) and PyO3 wheel (`--emit-pyo3`) scaffolder
//! (`so-r2 scaffold-rpkg <dir> --emit-savvy [--emit-pyo3]`).
//!
//! Emits zero-boilerplate, `#![forbid(unsafe_code)]` R package skeletons
//! (`DESCRIPTION`, `NAMESPACE`, `src/Makevars`, `src/rust/{Cargo.toml,src/lib.rs,src/estimator.rs}`,
//! `R/<pkg>.R`) with `#[savvy]` FFI shims and/or PyO3 wheel skeletons
//! (`pyproject.toml`, `Cargo.toml`, `src/{lib.rs,estimator.rs}`) directly from a
//! lowered [`IrModule`] and [`GeneratedArtifact`].

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::codegen::GeneratedArtifact;
use crate::error::SoR2Error;
use crate::ir::{IrFunction, IrModule, IrStruct, IrType, to_rust_ident};

/// Configuration for [`generate_rpkg_scaffold`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScaffoldConfig {
    /// Package name (sanitized to valid R/Cargo/Python identifier).
    pub package_name: String,
    /// SemVer package version (default `"0.1.0"`).
    pub version: String,
    /// Package short title for `DESCRIPTION` / `pyproject.toml`.
    pub title: String,
    /// Package description.
    pub description: String,
    /// Emit turnkey R package with `#[savvy]` shims (`--emit-savvy`).
    pub emit_savvy: bool,
    /// Emit turnkey PyO3/maturin wheel skeleton (`--emit-pyo3`).
    pub emit_pyo3: bool,
    /// Target StatOxide crates.io version (default `"0.9.0"`).
    pub statoxide_version: String,
    /// Include `rayon` dependency when compiled with `--parallel`.
    pub enable_parallel: bool,
}

impl Default for ScaffoldConfig {
    fn default() -> Self {
        Self {
            package_name: "so_r2_estimator".to_owned(),
            version: "0.1.0".to_owned(),
            title: "StatOxide Compiled Statistical Estimator".to_owned(),
            description:
                "Zero-boilerplate Rust-accelerated statistical estimator compiled from R by so-r2."
                    .to_owned(),
            emit_savvy: true,
            emit_pyo3: false,
            statoxide_version: "0.9.0".to_owned(),
            enable_parallel: false,
        }
    }
}

/// Single generated file inside a [`ScaffoldBundle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScaffoldFile {
    /// Relative POSIX path within the output directory.
    pub rel_path: String,
    /// Complete UTF-8 file contents.
    pub content: String,
}

/// Complete collection of generated package/wheel scaffold files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScaffoldBundle {
    /// Generated files in deterministic order.
    pub files: Vec<ScaffoldFile>,
}

impl ScaffoldBundle {
    /// Write all scaffold files into `out_dir`, creating parent directories automatically.
    ///
    /// # Errors
    ///
    /// Returns [`SoR2Error::Io`] if directory creation or file writing fails.
    pub fn write_to_dir(&self, out_dir: &Path) -> Result<(), SoR2Error> {
        for f in &self.files {
            let full = out_dir.join(&f.rel_path);
            if let Some(parent) = full.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            fs::write(&full, &f.content)?;
        }
        Ok(())
    }

    /// Look up a generated file by relative path.
    #[must_use]
    pub fn get(&self, rel_path: &str) -> Option<&str> {
        self.files
            .iter()
            .find(|f| f.rel_path == rel_path)
            .map(|f| f.content.as_str())
    }
}

/// Generate a turnkey R package (`--emit-savvy`) and/or PyO3 wheel (`--emit-pyo3`)
/// from a lowered [`IrModule`] and its compiled [`GeneratedArtifact`].
#[must_use]
pub fn generate_rpkg_scaffold(
    module: &IrModule,
    artifact: &GeneratedArtifact,
    cfg: &ScaffoldConfig,
) -> ScaffoldBundle {
    let mut files = Vec::new();
    let pkg_ident = to_rust_ident(&cfg.package_name);

    if cfg.emit_savvy {
        files.push(ScaffoldFile {
            rel_path: "DESCRIPTION".to_owned(),
            content: emit_r_description(&pkg_ident, cfg),
        });
        files.push(ScaffoldFile {
            rel_path: "NAMESPACE".to_owned(),
            content: emit_r_namespace(&pkg_ident, module),
        });
        files.push(ScaffoldFile {
            rel_path: "src/Makevars".to_owned(),
            content: emit_r_makevars(&pkg_ident),
        });
        files.push(ScaffoldFile {
            rel_path: "src/rust/Cargo.toml".to_owned(),
            content: emit_savvy_cargo_toml(&pkg_ident, cfg),
        });
        files.push(ScaffoldFile {
            rel_path: "src/rust/src/estimator.rs".to_owned(),
            content: artifact.rust_source.clone(),
        });
        files.push(ScaffoldFile {
            rel_path: "src/rust/src/lib.rs".to_owned(),
            content: emit_savvy_lib_rs(module),
        });
        files.push(ScaffoldFile {
            rel_path: format!("R/{pkg_ident}.R"),
            content: emit_r_wrappers(&pkg_ident, module),
        });
    }

    if cfg.emit_pyo3 {
        let prefix = if cfg.emit_savvy { "python/" } else { "" };
        files.push(ScaffoldFile {
            rel_path: format!("{prefix}pyproject.toml"),
            content: emit_pyo3_pyproject(&pkg_ident, cfg),
        });
        files.push(ScaffoldFile {
            rel_path: format!("{prefix}Cargo.toml"),
            content: emit_pyo3_cargo_toml(&pkg_ident, cfg),
        });
        files.push(ScaffoldFile {
            rel_path: format!("{prefix}src/estimator.rs"),
            content: artifact.rust_source.clone(),
        });
        files.push(ScaffoldFile {
            rel_path: format!("{prefix}src/lib.rs"),
            content: emit_pyo3_lib_rs(&pkg_ident, module),
        });
    }

    ScaffoldBundle { files }
}

fn emit_r_description(pkg: &str, cfg: &ScaffoldConfig) -> String {
    format!(
        "Package: {pkg}\n\
         Type: Package\n\
         Title: {}\n\
         Version: {}\n\
         Description: {}\n\
         License: MIT\n\
         Encoding: UTF-8\n\
         SystemRequirements: Cargo (rustc >= 1.85)\n\
         Config/so-r2/generated: true\n",
        cfg.title, cfg.version, cfg.description
    )
}

fn emit_r_namespace(pkg: &str, module: &IrModule) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Generated by so-r2 scaffold-rpkg: do not edit by hand"
    );
    let _ = writeln!(out, "useDynLib({pkg}, .registration = TRUE)");
    for f in &module.functions {
        if let Some(s3) = &f.s3_method {
            let _ = writeln!(out, "S3method({}, {})", s3.generic, s3.class_name);
        } else {
            let _ = writeln!(out, "export({})", f.r_name);
        }
    }
    out
}

fn emit_r_makevars(pkg: &str) -> String {
    format!(
        "TARGET_DIR = ./rust/target\n\
         LIBDIR = $(TARGET_DIR)/release\n\
         STATLIB = $(LIBDIR)/lib{pkg}.a\n\
         PKG_LIBS = -L$(LIBDIR) -l{pkg}\n\
         \n\
         all: $(SHLIB)\n\
         \n\
         $(SHLIB): $(STATLIB)\n\
         \n\
         $(STATLIB):\n\
         \tcargo build --lib --release --manifest-path=./rust/Cargo.toml --target-dir $(TARGET_DIR)\n"
    )
}

fn emit_statoxide_deps(cfg: &ScaffoldConfig) -> String {
    let v = &cfg.statoxide_version;
    let mut out = format!(
        "serde = {{ version = \"1\", features = [\"derive\"] }}\n\
         so-core = \"{v}\"\n\
         so-linalg = \"{v}\"\n\
         so-special = \"{v}\"\n\
         so-dist = \"{v}\"\n\
         so-autodiff = \"{v}\"\n\
         so-optim = \"{v}\"\n\
         so-formula = \"{v}\"\n\
         so-reg = \"{v}\"\n"
    );
    if cfg.enable_parallel {
        out.push_str("rayon = \"1\"\n");
    }
    out
}

fn emit_savvy_cargo_toml(pkg: &str, cfg: &ScaffoldConfig) -> String {
    let deps = emit_statoxide_deps(cfg);
    format!(
        "[package]\n\
         name = \"{pkg}\"\n\
         version = \"{}\"\n\
         edition = \"2024\"\n\
         \n\
         [lib]\n\
         crate-type = [\"staticlib\"]\n\
         \n\
         [dependencies]\n\
         savvy = \"0.8\"\n\
         {deps}",
        cfg.version
    )
}

fn emit_savvy_lib_rs(module: &IrModule) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "//! Auto-generated `#[savvy]` R bridge for `so-r2` compiled module."
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "#![forbid(unsafe_code)]");
    let _ = writeln!(out);
    let _ = writeln!(out, "mod estimator;");
    let _ = writeln!(out);
    let _ = writeln!(out, "use savvy::{{");
    let _ = writeln!(
        out,
        "    IntegerSexp, LogicalSexp, OwnedListSexp, OwnedLogicalSexp, OwnedRealSexp, RealSexp, Sexp, StringSexp, savvy,"
    );
    let _ = writeln!(out, "}};");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "fn map_so_err(err: so_core::SoError) -> savvy::Error {{\n    savvy::Error::new(&err.to_string())\n}}"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "fn mat_to_r(m: &so_linalg::Mat<f64>) -> savvy::Result<Sexp> {{\n\
             let mut out = OwnedRealSexp::new_matrix(m.nrows(), m.ncols())?;\n\
             for j in 0..m.ncols() {{\n\
                 for i in 0..m.nrows() {{\n\
                     out[j * m.nrows() + i] = m[(i, j)];\n\
                 }}\n\
             }}\n\
             out.into()\n\
         }}"
    );
    let _ = writeln!(out);

    let structs_map: std::collections::HashMap<&str, &IrStruct> = module
        .structs
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();

    for f in &module.functions {
        if f.s3_method.is_some() {
            continue;
        }
        emit_savvy_wrapper_fn(&mut out, f, &structs_map);
        let _ = writeln!(out);
    }

    out
}

fn emit_savvy_wrapper_fn(
    out: &mut String,
    f: &IrFunction,
    structs_map: &std::collections::HashMap<&str, &IrStruct>,
) {
    let mut sig_params = Vec::new();
    let mut conv_lines = Vec::new();
    let mut call_args = Vec::new();

    for p in &f.params {
        let pname = &p.rust_name;
        match &p.ty {
            IrType::ScalarF64 => {
                sig_params.push(format!("{pname}: f64"));
                call_args.push(pname.clone());
            }
            IrType::ScalarI64 => {
                sig_params.push(format!("{pname}: i32"));
                call_args.push(format!("i64::from({pname})"));
            }
            IrType::ScalarBool => {
                sig_params.push(format!("{pname}: bool"));
                call_args.push(pname.clone());
            }
            IrType::ScalarStr | IrType::Formula => {
                sig_params.push(format!("{pname}: StringSexp"));
                conv_lines.push(format!(
                    "    let {pname}_str = {pname}.iter().next().ok_or_else(|| savvy::Error::new(\"empty string argument `{pname}`\"))?;"
                ));
                call_args.push(format!("{pname}_str"));
            }
            IrType::VecF64 => {
                sig_params.push(format!("{pname}: RealSexp"));
                call_args.push(format!("{pname}.as_slice()"));
            }
            IrType::VecI64 => {
                sig_params.push(format!("{pname}: IntegerSexp"));
                conv_lines.push(format!(
                    "    let {pname}_vec: Vec<i64> = {pname}.as_slice().iter().map(|&v| i64::from(v)).collect();"
                ));
                call_args.push(format!("&{pname}_vec"));
            }
            IrType::VecBool => {
                sig_params.push(format!("{pname}: LogicalSexp"));
                conv_lines.push(format!(
                    "    let {pname}_vec: Vec<bool> = {pname}.iter().collect();"
                ));
                call_args.push(format!("&{pname}_vec"));
            }
            IrType::MatF64 => {
                sig_params.push(format!("{pname}: RealSexp"));
                conv_lines.push(format!(
                    "    let {pname}_dim = {pname}.dim().ok_or_else(|| savvy::Error::new(\"argument `{pname}` must be an R matrix\"))?;\n    let {pname}_mat = so_linalg::mat_ref_col_major({pname}.as_slice(), {pname}_dim[0] as usize, {pname}_dim[1] as usize).map_err(map_so_err)?;"
                ));
                call_args.push(format!("{pname}_mat"));
            }
            _ => {
                sig_params.push(format!("{pname}: f64"));
                call_args.push(pname.clone());
            }
        }
    }

    if f.uses_rng {
        sig_params.push("seed: i32".to_owned());
        conv_lines.push("    let mut rng = so_core::SoRng::seed(seed as u64);".to_owned());
        call_args.push("&mut rng".to_owned());
    }

    let _ = writeln!(out, "/// Savvy R entrypoint for `{}`.", f.r_name);
    let _ = writeln!(out, "#[savvy]");
    let _ = writeln!(
        out,
        "fn {}({}) -> savvy::Result<Sexp> {{",
        f.rust_name,
        sig_params.join(", ")
    );
    for line in conv_lines {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(
        out,
        "    let res = estimator::{}({}).map_err(map_so_err)?;",
        f.rust_name,
        call_args.join(", ")
    );
    emit_savvy_return_conv(out, &f.return_ty, "res", structs_map);
    let _ = writeln!(out, "}}");
}

fn emit_savvy_return_conv(
    out: &mut String,
    ty: &IrType,
    expr: &str,
    structs_map: &std::collections::HashMap<&str, &IrStruct>,
) {
    match ty {
        IrType::ScalarF64 => {
            let _ = writeln!(out, "    OwnedRealSexp::try_from_scalar({expr})?.into()");
        }
        IrType::ScalarI64 => {
            let _ = writeln!(
                out,
                "    OwnedRealSexp::try_from_scalar({expr} as f64)?.into()"
            );
        }
        IrType::ScalarBool => {
            let _ = writeln!(out, "    OwnedLogicalSexp::try_from_scalar({expr})?.into()");
        }
        IrType::VecF64 => {
            let _ = writeln!(out, "    OwnedRealSexp::try_from_slice(&{expr})?.into()");
        }
        IrType::VecBool => {
            let _ = writeln!(out, "    OwnedLogicalSexp::try_from_slice(&{expr})?.into()");
        }
        IrType::MatF64 => {
            let _ = writeln!(out, "    mat_to_r(&{expr})");
        }
        IrType::Struct(sname) => {
            if let Some(st) = structs_map.get(sname.as_str()) {
                let _ = writeln!(
                    out,
                    "    let mut list = OwnedListSexp::new({}, true)?;",
                    st.fields.len()
                );
                for (idx, (rfield, orig, fty)) in st.fields.iter().enumerate() {
                    let field_sexp = match fty {
                        IrType::ScalarF64 => {
                            format!(
                                "OwnedRealSexp::try_from_scalar({expr}.{rfield})?.as_read_only()"
                            )
                        }
                        IrType::ScalarI64 => {
                            format!(
                                "OwnedRealSexp::try_from_scalar({expr}.{rfield} as f64)?.as_read_only()"
                            )
                        }
                        IrType::ScalarBool => {
                            format!(
                                "OwnedLogicalSexp::try_from_scalar({expr}.{rfield})?.as_read_only()"
                            )
                        }
                        IrType::VecF64 => {
                            format!(
                                "OwnedRealSexp::try_from_slice(&{expr}.{rfield})?.as_read_only()"
                            )
                        }
                        IrType::VecBool => {
                            format!(
                                "OwnedLogicalSexp::try_from_slice(&{expr}.{rfield})?.as_read_only()"
                            )
                        }
                        IrType::MatF64 => format!("mat_to_r(&{expr}.{rfield})?"),
                        _ => "OwnedRealSexp::try_from_scalar(0.0_f64)?.as_read_only()".to_owned(),
                    };
                    let _ = writeln!(
                        out,
                        "    list.set_name_and_value({idx}, {orig:?}, {field_sexp})?;"
                    );
                }
                let _ = writeln!(out, "    list.into()");
            } else {
                let _ = writeln!(out, "    OwnedListSexp::new(0, true)?.into()");
            }
        }
        _ => {
            let _ = writeln!(out, "    OwnedRealSexp::try_from_scalar(0.0_f64)?.into()");
        }
    }
}

fn emit_r_wrappers(pkg: &str, module: &IrModule) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Auto-generated R wrappers for `{pkg}` (emitted by so-r2 scaffold-rpkg)"
    );
    let _ = writeln!(out);
    for f in &module.functions {
        if f.s3_method.is_some() {
            continue;
        }
        let mut r_params: Vec<String> = f.params.iter().map(|p| p.r_name.clone()).collect();
        let mut call_params = r_params.clone();
        if f.uses_rng {
            r_params.push("seed = 42L".to_owned());
            call_params.push("as.integer(seed)".to_owned());
        }
        let _ = writeln!(out, "{} <- function({}) {{", f.r_name, r_params.join(", "));
        let _ = writeln!(
            out,
            "  .Call(savvy_{}__impl, {})",
            f.rust_name,
            call_params.join(", ")
        );
        let _ = writeln!(out, "}}");
        let _ = writeln!(out);
    }
    out
}

fn emit_pyo3_pyproject(pkg: &str, cfg: &ScaffoldConfig) -> String {
    format!(
        "[build-system]\n\
         requires = [\"maturin>=1.7,<2.0\"]\n\
         build-backend = \"maturin\"\n\
         \n\
         [project]\n\
         name = \"{pkg}\"\n\
         version = \"{}\"\n\
         description = \"{}\"\n\
         requires-python = \">=3.11\"\n\
         \n\
         [tool.maturin]\n\
         features = [\"pyo3/extension-module\"]\n",
        cfg.version, cfg.description
    )
}

fn emit_pyo3_cargo_toml(pkg: &str, cfg: &ScaffoldConfig) -> String {
    let deps = emit_statoxide_deps(cfg);
    format!(
        "[package]\n\
         name = \"{pkg}\"\n\
         version = \"{}\"\n\
         edition = \"2024\"\n\
         \n\
         [lib]\n\
         name = \"{pkg}\"\n\
         crate-type = [\"cdylib\"]\n\
         \n\
         [dependencies]\n\
         pyo3 = {{ version = \"0.28\", features = [\"extension-module\", \"abi3-py311\"] }}\n\
         {deps}",
        cfg.version
    )
}

fn emit_pyo3_lib_rs(pkg: &str, module: &IrModule) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "//! Auto-generated PyO3 Python extension for `so-r2` compiled module `{pkg}`."
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "#![forbid(unsafe_code)]");
    let _ = writeln!(out);
    let _ = writeln!(out, "mod estimator;");
    let _ = writeln!(out);
    let _ = writeln!(out, "use pyo3::exceptions::PyValueError;");
    let _ = writeln!(out, "use pyo3::prelude::*;");
    let _ = writeln!(out, "use pyo3::types::PyDict;");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "fn map_so_err(err: so_core::SoError) -> PyErr {{\n    PyValueError::new_err(err.to_string())\n}}"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "fn mat_from_rows(rows: &[Vec<f64>]) -> PyResult<so_linalg::Mat<f64>> {{\n\
             let nrows = rows.len();\n\
             let ncols = rows.first().map_or(0, Vec::len);\n\
             let mut flat = Vec::with_capacity(nrows * ncols);\n\
             for row in rows {{\n\
                 if row.len() != ncols {{\n\
                     return Err(PyValueError::new_err(\"ragged 2D matrix input\"));\n\
                 }}\n\
                 flat.extend_from_slice(row);\n\
             }}\n\
             so_linalg::mat_from_row_major(&flat, nrows, ncols).map_err(map_so_err)\n\
         }}"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "fn mat_to_rows(m: &so_linalg::Mat<f64>) -> Vec<Vec<f64>> {{\n\
             (0..m.nrows()).map(|i| (0..m.ncols()).map(|j| m[(i, j)]).collect()).collect()\n\
         }}"
    );
    let _ = writeln!(out);

    let structs_map: std::collections::HashMap<&str, &IrStruct> = module
        .structs
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();

    let mut exported_fns = Vec::new();
    for f in &module.functions {
        if f.s3_method.is_some() {
            continue;
        }
        exported_fns.push(f.rust_name.clone());
        emit_pyo3_wrapper_fn(&mut out, f, &structs_map);
        let _ = writeln!(out);
    }

    let _ = writeln!(out, "#[pymodule]");
    let _ = writeln!(out, "fn {pkg}(m: &Bound<'_, PyModule>) -> PyResult<()> {{");
    for name in exported_fns {
        let _ = writeln!(out, "    m.add_function(wrap_pyfunction!({name}, m)?)?;");
    }
    let _ = writeln!(out, "    Ok(())");
    let _ = writeln!(out, "}}");
    out
}

fn emit_pyo3_wrapper_fn(
    out: &mut String,
    f: &IrFunction,
    structs_map: &std::collections::HashMap<&str, &IrStruct>,
) {
    let mut sig_params = vec!["py: Python<'_>".to_owned()];
    let mut conv_lines = Vec::new();
    let mut call_args = Vec::new();

    for p in &f.params {
        let pname = &p.rust_name;
        match &p.ty {
            IrType::ScalarF64 => {
                sig_params.push(format!("{pname}: f64"));
                call_args.push(pname.clone());
            }
            IrType::ScalarI64 => {
                sig_params.push(format!("{pname}: i64"));
                call_args.push(pname.clone());
            }
            IrType::ScalarBool => {
                sig_params.push(format!("{pname}: bool"));
                call_args.push(pname.clone());
            }
            IrType::ScalarStr | IrType::Formula => {
                sig_params.push(format!("{pname}: &str"));
                call_args.push(pname.clone());
            }
            IrType::VecF64 => {
                sig_params.push(format!("{pname}: Vec<f64>"));
                call_args.push(format!("&{pname}"));
            }
            IrType::VecI64 => {
                sig_params.push(format!("{pname}: Vec<i64>"));
                call_args.push(format!("&{pname}"));
            }
            IrType::VecBool => {
                sig_params.push(format!("{pname}: Vec<bool>"));
                call_args.push(format!("&{pname}"));
            }
            IrType::MatF64 => {
                sig_params.push(format!("{pname}: Vec<Vec<f64>>"));
                conv_lines.push(format!("    let {pname}_mat = mat_from_rows(&{pname})?;"));
                call_args.push(format!("{pname}_mat.as_ref()"));
            }
            _ => {
                sig_params.push(format!("{pname}: f64"));
                call_args.push(pname.clone());
            }
        }
    }

    if f.uses_rng {
        sig_params.push("seed: u64".to_owned());
        conv_lines.push("    let mut rng = so_core::SoRng::seed(seed);".to_owned());
        call_args.push("&mut rng".to_owned());
    }

    let _ = writeln!(out, "#[pyfunction]");
    let _ = writeln!(
        out,
        "fn {}({}) -> PyResult<Py<PyAny>> {{",
        f.rust_name,
        sig_params.join(", ")
    );
    for line in conv_lines {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(
        out,
        "    let res = estimator::{}({}).map_err(map_so_err)?;",
        f.rust_name,
        call_args.join(", ")
    );

    match &f.return_ty {
        IrType::MatF64 => {
            let _ = writeln!(
                out,
                "    Ok(mat_to_rows(&res).into_pyobject(py)?.into_any().unbind())"
            );
        }
        IrType::Struct(sname) => {
            let _ = writeln!(out, "    let d = PyDict::new(py);");
            if let Some(st) = structs_map.get(sname.as_str()) {
                for (rfield, orig, fty) in &st.fields {
                    if *fty == IrType::MatF64 {
                        let _ = writeln!(
                            out,
                            "    d.set_item({orig:?}, mat_to_rows(&res.{rfield}))?;"
                        );
                    } else {
                        let _ = writeln!(out, "    d.set_item({orig:?}, res.{rfield})?;");
                    }
                }
            }
            let _ = writeln!(out, "    Ok(d.into_any().unbind())");
        }
        _ => {
            let _ = writeln!(out, "    Ok(res.into_pyobject(py)?.into_any().unbind())");
        }
    }
    let _ = writeln!(out, "}}");
}
