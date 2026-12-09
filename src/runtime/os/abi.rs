//! Test helper: checks hand-written declarations against the platform's C
//! headers: the kernel UAPI headers on Linux, the Windows SDK on Windows.
//!
//! - Sizes, alignments, field offsets and constants become `_Static_assert`s
//!   in a C file that clang only type-checks (`-fsyntax-only`) for the
//!   target the test runs on, so i686 and other 32-bit layouts are checked
//!   as well, without linking or running anything ([`check`],
//!   [`abi_check!`], [`check_constants`]).
//! - Bit-field positions are no constant expressions in C; [`run`] builds
//!   and runs a small program for them ([`abi_bits!`]).
//!
//! Each skips with a note without clang, the header or a clang triple for
//! this target. The headers only check: the declarations are written from
//! the documentation, never copied from them.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

mod run;

#[cfg_attr(
    not(windows),
    allow(
        unused_imports,
        reason = "only the Windows declarations have bit-fields so far"
    )
)]
pub(crate) use run::{abi_bits, bit_expr, check_bits};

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
fn sdk_version(dir: &Path) -> Vec<u32> {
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

/// The triple, once every header is there (in the system folders or
/// `extra`); `Err(why)` to skip.
fn ready(extra: &[PathBuf], headers: &[&str]) -> Result<&'static str, String> {
    let triple = target().ok_or("no clang triple for this target")?;
    let mut dirs = include_dirs();
    dirs.extend_from_slice(extra);
    if let Some(h) = headers
        .iter()
        .find(|h| !dirs.iter().any(|d| d.join(h).exists()))
    {
        return Err(format!("{h} missing in {dirs:?}"));
    }
    Ok(triple)
}

/// `#include`s of `extra` system headers, then of `headers`, in order.
fn includes(extra: &[&str], headers: &[&str]) -> String {
    let mut src = String::new();
    for h in extra.iter().chain(headers) {
        let _ = writeln!(src, "#include <{h}>");
    }
    src
}

/// A folder of its own for one check, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Result<Scratch, String> {
        let dir = std::env::temp_dir().join(format!(
            "numerobis-abi-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        Ok(Scratch(dir))
    }

    /// Writes `src` as `abi.c`, its path.
    fn source(&self, src: &str) -> Result<PathBuf, String> {
        let file = self.0.join("abi.c");
        std::fs::write(&file, src).map_err(|e| e.to_string())?;
        Ok(file)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// clang on `file` for `triple` with `args`; `Err` without clang.
fn clang_on(triple: &str, file: &Path, args: &[&str]) -> Result<Output, String> {
    Command::new(clang())
        .arg(format!("--target={triple}"))
        .args(args)
        .arg(file)
        .output()
        .map_err(|_| "clang missing".to_string())
}

/// clang's complaint, with the triple in front.
fn complaint(triple: &str, out: &Output) -> String {
    format!("({triple}) {}", String::from_utf8_lossy(&out.stderr))
}

/// Asserts `expr == value` in C for every pair, after `#include`-ing
/// `headers` (in order; on Windows `windows.h` first). Skips with a note
/// when clang, a header or a clang triple for this target is missing.
pub(crate) fn check(headers: &[&str], pairs: &[(String, u64)]) {
    report(compare(&[], headers, pairs));
}

/// Skip, panic or pass, by what a comparison found.
fn report(found: Result<Result<(), String>, String>) {
    match found {
        Err(skip) => eprintln!("skipped: {skip}"),
        Ok(Err(diff)) => panic!("C layout differs:\n{diff}"),
        Ok(Ok(())) => {}
    }
}

/// `Err(why)` when the check cannot run here, `Ok(Err(clang output))`
/// when a value differs.
fn compare(
    extra: &[PathBuf],
    headers: &[&str],
    pairs: &[(String, u64)],
) -> Result<Result<(), String>, String> {
    let triple = ready(extra, headers)?;
    let mut src = includes(&["stddef.h"], headers);
    for (expr, v) in pairs {
        let _ = writeln!(
            src,
            "_Static_assert((unsigned long long)({expr}) == {v}ULL, \"{}: Rust says {v}\");",
            expr.replace('"', "'")
        );
    }
    let scratch = Scratch::new()?;
    let mut args = vec!["-fsyntax-only".to_string()];
    args.extend(extra.iter().map(|d| format!("-I{}", d.display())));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = clang_on(triple, &scratch.source(&src)?, &args)?;
    Ok(if out.status.success() {
        Ok(())
    } else {
        Err(complaint(triple, &out))
    })
}

/// Checks Rust structs against their C counterparts (size, alignment on
/// Windows, and each named field's offset). A Rust field carries the C
/// name, or names it after `=`. Fields may be paths into nested structs and
/// unions on both sides:
/// `abi_check!(["drm/drm.h"]; "struct drm_gem_close" => GemClose { handle, pad }, ...)`,
/// `abi_check!(["windows.h", "d3dkmthk.h"]; "LUID" => Luid { low = "LowPart", high = "HighPart" })`,
/// `... => Sync { info.payload.monitored.cpu_va = "Info.MonitoredFence.FenceValueCPUVirtualAddress" }`.
macro_rules! abi_check {
    ([$($h:literal),* $(,)?];
     $($c:literal => $t:ty { $($($f:ident).+ $(= $cf:literal)?),* $(,)? }),+ $(,)?) => {{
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
                        $crate::runtime::os::abi::abi_field!($($f).+ $(, $cf)?)
                    ),
                    core::mem::offset_of!($t, $($f).+) as u64,
                ));
            )*
        )+
        $crate::runtime::os::abi::check(&[$($h),*], &pairs);
    }};
}
pub(crate) use abi_check;

/// The C name of a field in [`abi_check!`]: the given one, else the Rust one.
macro_rules! abi_field {
    ($($f:ident).+, $c:literal) => {
        $c
    };
    ($($f:ident).+) => {
        stringify!($($f).+)
    };
}
pub(crate) use abi_field;

/// Checks constants (ioctl request macros, enum values) against the C side.
pub(crate) fn check_constants(headers: &[&str], want: &[(&str, u64)]) {
    let pairs: Vec<(String, u64)> = want.iter().map(|(c, v)| ((*c).to_string(), *v)).collect();
    check(headers, &pairs);
}

/// [`check_constants`] with headers from `dir` as well (`-I`): a
/// toolkit's own, such as `cuda.h`. Skips without the folder.
pub(crate) fn check_constants_in(dir: Option<PathBuf>, headers: &[&str], want: &[(&str, u64)]) {
    let Some(dir) = dir else {
        eprintln!("skipped: no include folder for {headers:?}");
        return;
    };
    let pairs: Vec<(String, u64)> = want.iter().map(|(c, v)| ((*c).to_string(), *v)).collect();
    report(compare(&[dir], headers, &pairs));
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
        match compare(&[], headers, &right) {
            Err(skip) => eprintln!("skipped: {skip}"),
            Ok(r) => {
                assert_eq!(r, Ok(()));
                let e = compare(&[], headers, &wrong).unwrap().unwrap_err();
                assert!(e.contains(&format!("Rust says {}", size + 1)), "{e}");
            }
        }
    }

    #[test]
    fn sdk_versions_sort_as_numbers() {
        let v = |s: &str| sdk_version(Path::new(s));
        assert!(v(r"C:\Kits\10.0.9.0") < v(r"C:\Kits\10.0.10.0"));
        assert!(v(r"C:\Kits\10.0.22621.0") < v(r"C:\Kits\10.0.26100.0"));
    }

    #[test]
    fn nested_fields_name_their_c_path() {
        assert_eq!(abi_field!(a.b, "A.B"), "A.B");
        assert_eq!(abi_field!(a), "a");
    }
}
