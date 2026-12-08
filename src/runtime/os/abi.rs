//! Test helper: checks hand-written declarations against the platform's C
//! headers: the kernel UAPI headers on Linux, the Windows SDK on Windows.
//! Each Rust value (a struct size, a field offset, an ioctl request number,
//! an enum value) becomes a `_Static_assert` in a C file that clang only
//! type-checks (`-fsyntax-only`) for the target the test runs on, so i686
//! and other 32-bit layouts are checked as well, without linking or running
//! anything. Skips without clang or the header.
//!
//! The headers only check: the declarations are written from the
//! documentation, never copied from them.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

/// clang's triple for the target this test binary was built for.
fn target() -> Option<&'static str> {
    if cfg!(windows) {
        return Some(match () {
            () if cfg!(target_arch = "x86_64") => "x86_64-pc-windows-msvc",
            () if cfg!(target_arch = "x86") => "i686-pc-windows-msvc",
            () if cfg!(target_arch = "aarch64") => "aarch64-pc-windows-msvc",
            () => return None,
        });
    }
    if !cfg!(target_os = "linux") {
        return None;
    }
    Some(match () {
        () if cfg!(target_arch = "x86_64") => "x86_64-linux-gnu",
        () if cfg!(target_arch = "x86") => "i686-linux-gnu",
        () if cfg!(target_arch = "aarch64") => "aarch64-linux-gnu",
        () if cfg!(target_arch = "arm") => "armv7-linux-gnueabihf",
        () if cfg!(target_arch = "riscv64") => "riscv64-linux-gnu",
        () if cfg!(all(target_arch = "powerpc64", target_endian = "little")) => {
            "powerpc64le-linux-gnu"
        }
        () => return None,
    })
}

/// The folders clang searches for the headers: `/usr/include` on Linux; on
/// Windows the newest SDK's `um` and `shared` (clang finds the SDK itself,
/// the folders only tell a missing header from a wrong value).
fn include_dirs() -> Vec<PathBuf> {
    if !cfg!(windows) {
        return vec![PathBuf::from("/usr/include")];
    }
    let Some(kits) = std::env::var_os("ProgramFiles(x86)")
        .map(|p| PathBuf::from(p).join(r"Windows Kits\10\Include"))
    else {
        return Vec::new();
    };
    let newest = std::fs::read_dir(&kits)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("um").is_dir())
        .max_by_key(|p| sdk_version(p));
    newest.map_or_default(|v| vec![v.join("um"), v.join("shared")])
}

/// `10.0.26100.0` as numbers, so that `10.0.9` sorts before `10.0.10`.
fn sdk_version(dir: &std::path::Path) -> Vec<u32> {
    dir.file_name()
        .and_then(|n| n.to_str())
        .map_or_default(|n| n.split('.').filter_map(|p| p.parse().ok()).collect())
}

/// `clang` from the `PATH`; on Windows, without one there, the one where the
/// LLVM installer puts it (`%ProgramFiles%\LLVM\bin`).
fn clang() -> PathBuf {
    let on_path = Command::new("clang")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !on_path && cfg!(windows) {
        let installed = std::env::var_os("ProgramFiles")
            .map(|p| PathBuf::from(p).join(r"LLVM\bin\clang.exe"))
            .filter(|p| p.is_file());
        if let Some(p) = installed {
            return p;
        }
    }
    PathBuf::from("clang")
}

/// Asserts `expr == value` in C for every pair, after `#include`-ing
/// `headers` (in order; on Windows `windows.h` first). Skips with a note
/// when clang, a header or a clang triple for this target is missing.
pub(crate) fn check(headers: &[&str], pairs: &[(String, u64)]) {
    match compare(headers, pairs) {
        Err(skip) => eprintln!("skipped: {skip}"),
        Ok(Err(diff)) => panic!("C layout differs:\n{diff}"),
        Ok(Ok(())) => {}
    }
}

/// `Err(why)` when the check cannot run here, `Ok(Err(clang output))`
/// when a value differs.
fn compare(headers: &[&str], pairs: &[(String, u64)]) -> Result<Result<(), String>, String> {
    let triple = target().ok_or("no clang triple for this target")?;
    let dirs = include_dirs();
    if let Some(h) = headers
        .iter()
        .find(|h| !dirs.iter().any(|d| d.join(h).exists()))
    {
        return Err(format!("{h} missing in {dirs:?}"));
    }
    let mut src = String::from("#include <stddef.h>\n");
    for h in headers {
        let _ = writeln!(src, "#include <{h}>");
    }
    for (expr, v) in pairs {
        let _ = writeln!(
            src,
            "_Static_assert((unsigned long long)({expr}) == {v}ULL, \"{}: Rust says {v}\");",
            expr.replace('"', "'")
        );
    }
    let dir = std::env::temp_dir().join(format!(
        "numerobis-abi-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let file = dir.join("abi.c");
    std::fs::write(&file, src).map_err(|e| e.to_string())?;
    let out = Command::new(clang())
        .arg("-fsyntax-only")
        .arg(format!("--target={triple}"))
        .arg(&file)
        .output();
    let _ = std::fs::remove_dir_all(&dir);
    let out = out.map_err(|_| "clang missing".to_string())?;
    Ok(if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "({triple}) {}",
            String::from_utf8_lossy(&out.stderr)
        ))
    })
}

/// Checks Rust structs against their C counterparts (size, alignment on
/// Windows, and each named field's offset). A Rust field carries the C name, or names it after `=`
/// (a member path such as `"NodeData.EngineType"` is fine):
/// `abi_check!(["drm/drm.h"]; "struct drm_gem_close" => GemClose { handle, pad }, ...)`,
/// `abi_check!(["windows.h", "d3dkmthk.h"]; "LUID" => Luid { low = "LowPart", high = "HighPart" })`.
macro_rules! abi_check {
    ([$($h:literal),* $(,)?];
     $($c:literal => $t:ty { $($f:ident $(= $cf:literal)?),* $(,)? }),+ $(,)?) => {{
        let mut pairs: Vec<(String, u64)> = Vec::new();
        $(
            pairs.push((format!("sizeof({})", $c), size_of::<$t>() as u64));
            // The alignment too (a packed SDK struct has the right offsets
            // and only differs here). Windows only for now: the Linux UAPI
            // structs were last run without it.
            if cfg!(windows) {
                pairs.push((format!("_Alignof({})", $c), align_of::<$t>() as u64));
            }
            $(
                pairs.push((
                    format!(
                        "offsetof({}, {})",
                        $c,
                        $crate::runtime::os::abi::abi_field!($f $(, $cf)?)
                    ),
                    core::mem::offset_of!($t, $f) as u64,
                ));
            )*
        )+
        $crate::runtime::os::abi::check(&[$($h),*], &pairs);
    }};
}
pub(crate) use abi_check;

/// The C name of a field in [`abi_check!`]: the given one, else the Rust one.
macro_rules! abi_field {
    ($f:ident) => {
        stringify!($f)
    };
    ($f:ident, $c:literal) => {
        $c
    };
}
pub(crate) use abi_field;

/// Checks constants (ioctl request macros, enum values) against the C side.
pub(crate) fn check_constants(headers: &[&str], want: &[(&str, u64)]) {
    let pairs: Vec<(String, u64)> = want.iter().map(|(c, v)| ((*c).to_string(), *v)).collect();
    check(headers, &pairs);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A struct every platform's headers have, its size and a wrong one.
    fn probe() -> (&'static [&'static str], &'static str, u64) {
        if cfg!(windows) {
            (&["windows.h"], "sizeof(LUID)", 8)
        } else {
            (&["drm/drm.h"], "sizeof(struct drm_gem_close)", 8)
        }
    }

    #[test]
    fn a_wrong_value_is_caught() {
        let (headers, expr, size) = probe();
        let right = [(expr.to_string(), size)];
        let wrong = [(expr.to_string(), size + 1)];
        match compare(headers, &right) {
            Err(skip) => eprintln!("skipped: {skip}"),
            Ok(r) => {
                assert_eq!(r, Ok(()));
                let e = compare(headers, &wrong).unwrap().unwrap_err();
                assert!(e.contains(&format!("Rust says {}", size + 1)), "{e}");
            }
        }
    }

    #[test]
    fn sdk_versions_sort_as_numbers() {
        let v = |s: &str| sdk_version(std::path::Path::new(s));
        assert!(v(r"C:\Kits\10.0.9.0") < v(r"C:\Kits\10.0.10.0"));
        assert!(v(r"C:\Kits\10.0.22621.0") < v(r"C:\Kits\10.0.26100.0"));
    }
}
