//! Shared integration test harness helpers for `so-r2`.
//!
//! Resolves the exact compiled kernel `.rlib`s linked into the running test binary
//! (matching Cargo's dependency fingerprint hashes across both per-unit `build/`
//! and classic `deps/` layouts) so `rustc --test` never mixes incompatible crate
//! builds when multiple profiles or targets coexist in `target/`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Reference every kernel dev-dependency + `serde` so Cargo is guaranteed to build
/// their `.rlib`s and record exact dependency fingerprints for the running test binary.
#[inline(never)]
fn ensure_kernel_crates_linked() {
    let _ = std::any::type_name::<so_core::SoError>();
    let _ = std::any::type_name::<so_linalg::Mat<f64>>();
    let _ = std::any::type_name::<so_special::NeumaierSum>();
    let _ = std::any::type_name::<so_dist::StudentT>();
    let _ = std::any::type_name::<so_autodiff::GraphBuilder>();
    let _ = std::any::type_name::<so_optim::LbfgsConfig>();
    let _ = std::any::type_name::<so_infer::Sample>();
    let _ = std::any::type_name::<serde::de::value::Error>();
    let _ = std::any::type_name::<serde_json::Value>();
}

fn parse_le_hex_u64(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.len() != 16 {
        return None;
    }
    let mut bytes = [0_u8; 8];
    for (i, slot) in bytes.iter_mut().enumerate() {
        let pair = s.get(i * 2..i * 2 + 2)?;
        *slot = u8::from_str_radix(pair, 16).ok()?;
    }
    Some(u64::from_le_bytes(bytes))
}

fn parse_deps_from_fingerprint_dir(fp_dir: &Path, out: &mut HashMap<String, u64>) {
    let Ok(entries) = fs::read_dir(fp_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let Some(deps) = val.get("deps").and_then(serde_json::Value::as_array) else {
            continue;
        };
        for dep in deps {
            let Some(arr) = dep.as_array() else {
                continue;
            };
            if let (Some(name), Some(hash)) = (
                arr.get(1).and_then(serde_json::Value::as_str),
                arr.get(3).and_then(serde_json::Value::as_u64),
            ) {
                out.insert(name.to_owned(), hash);
            }
        }
    }
}

fn read_exe_dep_fingerprints(exe: &Path, profile_dir: &Path) -> HashMap<String, u64> {
    let mut deps = HashMap::new();

    // Per-unit layout: `<profile>/build/<pkg>/<unit_hash>/out/<exe>`
    if let Some(unit_dir) = exe.parent().and_then(Path::parent) {
        let fp_dir = unit_dir.join("fingerprint");
        if fp_dir.is_dir() {
            parse_deps_from_fingerprint_dir(&fp_dir, &mut deps);
        }
    }
    if !deps.is_empty() {
        return deps;
    }

    // Classic layout: `<profile>/deps/<test_name>-<hash>` -> `<profile>/.fingerprint/*-<hash>/`
    let stem = exe.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
    if let Some((_, suffix)) = stem.rsplit_once('-') {
        let fp_root = profile_dir.join(".fingerprint");
        if let Ok(entries) = fs::read_dir(&fp_root) {
            let needle = format!("-{suffix}");
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir()
                    && path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.ends_with(&needle))
                {
                    parse_deps_from_fingerprint_dir(&path, &mut deps);
                }
            }
        }
    }

    deps
}

fn rlib_fingerprint(rlib_path: &Path, krate: &str, profile_dir: &Path) -> Option<u64> {
    let fp_name = format!("lib-{krate}");

    // Per-unit layout: `<unit_dir>/out/lib<krate>-<hash>.rlib`
    if let Some(unit_dir) = rlib_path.parent().and_then(Path::parent) {
        let fp_file = unit_dir.join("fingerprint").join(&fp_name);
        if let Ok(raw) = fs::read_to_string(&fp_file)
            && let Some(val) = parse_le_hex_u64(&raw)
        {
            return Some(val);
        }
    }

    // Classic layout: `<profile>/deps/lib<krate>-<hash>.rlib`
    let stem = rlib_path.file_stem()?.to_str()?;
    let prefix = format!("lib{krate}-");
    let hash = stem.strip_prefix(&prefix)?;
    let fp_root = profile_dir.join(".fingerprint");
    for pkg in [krate.replace('_', "-"), krate.to_owned()] {
        let fp_file = fp_root.join(format!("{pkg}-{hash}")).join(&fp_name);
        if let Ok(raw) = fs::read_to_string(&fp_file)
            && let Some(val) = parse_le_hex_u64(&raw)
        {
            return Some(val);
        }
    }

    None
}

/// Locate exact `.rlib` paths and all `dependency` search directories matching the
/// running test binary across both classic (`target/<profile>/deps`) and per-unit
/// (`target/<profile>/build/<pkg>/<hash>/out`) Cargo layouts.
#[allow(clippy::expect_used, reason = "test harness helper")]
pub(crate) fn discover_kernel_rlibs() -> (Vec<PathBuf>, HashMap<String, PathBuf>) {
    ensure_kernel_crates_linked();
    let exe = std::env::current_exe().expect("current test executable path");
    let exe_mtime = fs::metadata(&exe)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH);

    let mut profile_dir = exe.parent().expect("exe parent").to_path_buf();
    for anc in exe.ancestors() {
        let name = anc.file_name().and_then(|s| s.to_str());
        if matches!(name, Some("deps" | "build"))
            && let Some(p) = anc.parent()
        {
            profile_dir = p.to_path_buf();
            break;
        }
    }

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    let deps_dir = profile_dir.join("deps");
    if deps_dir.is_dir() {
        search_dirs.push(deps_dir);
    }
    let build_dir = profile_dir.join("build");
    if build_dir.is_dir()
        && let Ok(pkgs) = fs::read_dir(&build_dir)
    {
        for pkg in pkgs.flatten() {
            let pkg_path = pkg.path();
            if !pkg_path.is_dir() {
                continue;
            }
            if let Ok(hashes) = fs::read_dir(&pkg_path) {
                for h in hashes.flatten() {
                    let out_dir = h.path().join("out");
                    if out_dir.is_dir() {
                        search_dirs.push(out_dir);
                    }
                }
            }
        }
    }

    let expected_deps = read_exe_dep_fingerprints(&exe, &profile_dir);

    let needed = [
        "so_core",
        "so_linalg",
        "so_special",
        "so_dist",
        "so_autodiff",
        "so_optim",
        "so_infer",
        "serde",
        "serde_json",
    ];
    let mut candidates: HashMap<String, Vec<(SystemTime, PathBuf)>> = HashMap::new();

    for dir in &search_dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("rlib") {
                continue;
            }
            if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                for &krate in &needed {
                    let prefix = format!("lib{krate}-");
                    if fname.starts_with(&prefix) {
                        let mtime = entry
                            .metadata()
                            .and_then(|m| m.modified())
                            .unwrap_or(SystemTime::UNIX_EPOCH);
                        candidates
                            .entry(krate.to_owned())
                            .or_default()
                            .push((mtime, p.clone()));
                    }
                }
            }
        }
    }

    let mut found: HashMap<String, PathBuf> = HashMap::new();
    for (krate, mut list) in candidates {
        if let Some(&want_fp) = expected_deps.get(&krate)
            && let Some((_, exact)) = list.iter().find(|(_, p)| {
                rlib_fingerprint(p, &krate, &profile_dir).is_some_and(|fp| fp == want_fp)
            })
        {
            found.insert(krate, exact.clone());
            continue;
        }
        // Fallback if Cargo fingerprint metadata is unavailable: prefer the newest rlib
        // built at or before this test executable so newer unrelated profile builds are ignored.
        list.sort_by_key(|(t, _)| *t);
        if let Some((_, best)) = list.iter().rev().find(|(t, _)| *t <= exe_mtime) {
            found.insert(krate, best.clone());
        } else if let Some((_, newest)) = list.pop() {
            found.insert(krate, newest);
        }
    }

    for &krate in &needed {
        assert!(
            found.contains_key(krate),
            "could not locate compiled rlib for `{krate}` under {}",
            profile_dir.display()
        );
    }

    (search_dirs, found)
}
