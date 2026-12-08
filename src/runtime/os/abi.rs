//! Test helper: checks hand-written UAPI declarations against the installed
//! kernel headers. Each Rust value (a struct size, a field offset, an ioctl
//! request number) becomes a `_Static_assert` in a C file that clang only
//! type-checks (`-fsyntax-only`) for the target the test runs on, so i686
//! and other 32-bit layouts are checked as well, without linking or running
//! anything. Skips without clang or the header.

use std::fmt::Write as _;
use std::process::Command;

/// clang's triple for the target this test binary was built for.
fn target() -> Option<&'static str> {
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

/// Asserts `expr == value` in C for every pair, after `#include`-ing
/// `headers` (relative to `/usr/include`). Skips with a note when clang,
/// a header or a clang triple for this target is missing.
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
    if let Some(h) = headers
        .iter()
        .find(|h| !std::path::Path::new("/usr/include").join(h).exists())
    {
        return Err(format!("/usr/include/{h} missing"));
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
    let out = Command::new("clang")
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

/// Checks Rust structs against their C counterparts (size and each named
/// field's offset; the Rust fields carry the C names):
/// `abi_check!(["drm/drm.h"]; "struct drm_gem_close" => GemClose { handle, pad }, ...)`.
macro_rules! abi_check {
    ([$($h:literal),* $(,)?]; $($c:literal => $t:ty { $($f:ident),* $(,)? }),+ $(,)?) => {{
        let mut pairs: Vec<(String, u64)> = Vec::new();
        $(
            pairs.push((format!("sizeof({})", $c), size_of::<$t>() as u64));
            $(
                pairs.push((
                    format!("offsetof({}, {})", $c, stringify!($f)),
                    core::mem::offset_of!($t, $f) as u64,
                ));
            )*
        )+
        $crate::runtime::os::abi::check(&[$($h),*], &pairs);
    }};
}
pub(crate) use abi_check;

/// Checks constants (ioctl request macros) against the C side.
pub(crate) fn check_constants(headers: &[&str], want: &[(&str, u64)]) {
    let pairs: Vec<(String, u64)> = want.iter().map(|(c, v)| ((*c).to_string(), *v)).collect();
    check(headers, &pairs);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wrong_value_is_caught() {
        let right = [("sizeof(struct drm_gem_close)".to_string(), 8)];
        let wrong = [("sizeof(struct drm_gem_close)".to_string(), 9)];
        match compare(&["drm/drm.h"], &right) {
            Err(skip) => eprintln!("skipped: {skip}"),
            Ok(r) => {
                assert_eq!(r, Ok(()));
                let e = compare(&["drm/drm.h"], &wrong).unwrap().unwrap_err();
                assert!(e.contains("Rust says 9"), "{e}");
            }
        }
    }
}
