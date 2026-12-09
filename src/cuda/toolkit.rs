//! Where an installed CUDA toolkit keeps its headers, for checking the
//! hand-written declarations against `cuda.h` (tests only; the crate never
//! needs the toolkit).

use std::path::PathBuf;

/// The `include` folder with `cuda.h`: `CUDA_PATH`'s, else the newest
/// under `%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA` (Windows) or
/// `/usr/local/cuda`, `/opt/cuda` (Linux).
pub(crate) fn include() -> Option<PathBuf> {
    let has = |d: &PathBuf| d.join("cuda.h").is_file();
    let from_env = std::env::var_os("CUDA_PATH").map(|p| PathBuf::from(p).join("include"));
    from_env
        .filter(has)
        .or_else(|| installed().into_iter().find(has))
}

#[cfg(windows)]
fn installed() -> Vec<PathBuf> {
    // A 32-bit process sees `ProgramFiles` as `Program Files (x86)`; the
    // toolkit is in the 64-bit folder, which `ProgramW6432` always names.
    let Some(root) = std::env::var_os("ProgramW6432")
        .or_else(|| std::env::var_os("ProgramFiles"))
        .map(|p| PathBuf::from(p).join(r"NVIDIA GPU Computing Toolkit\CUDA"))
    else {
        return Vec::new();
    };
    let mut versions: Vec<PathBuf> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    // `v13.5` after `v12.8`, `v12.10` after `v12.9`.
    versions.sort_by_key(|p| {
        p.file_name().and_then(|n| n.to_str()).map_or_default(|n| {
            n.trim_start_matches('v')
                .split('.')
                .filter_map(|x| x.parse::<u32>().ok())
                .collect::<Vec<_>>()
        })
    });
    versions
        .into_iter()
        .rev()
        .map(|v| v.join("include"))
        .collect()
}

#[cfg(not(windows))]
fn installed() -> Vec<PathBuf> {
    ["/usr/local/cuda/include", "/opt/cuda/include"]
        .into_iter()
        .map(PathBuf::from)
        .collect()
}
