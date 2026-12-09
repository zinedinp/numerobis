//! Bit-field positions, checked by running C: C has no constant expression
//! for where a bit-field sits, so a small program sets each field to 1 in an
//! otherwise zeroed value and prints the value's bits, and the test
//! compares them with the Rust masks.
//!
//! An unknown type or field fails as a layout difference (the program does
//! not type-check); only a missing linker skips.

use std::fmt::Write as _;

use super::{Scratch, clang_on, complaint, includes, ready, report};

/// The C expression for the bits of `ty` with only `field` set to 1 (a GNU
/// statement expression; the first 8 bytes, little-endian, as a number).
pub(crate) fn bit_expr(ty: &str, field: &str) -> String {
    format!(
        "({{ {ty} t; memset(&t, 0, sizeof t); t.{field} = 1; \
         unsigned long long v = 0; memcpy(&v, &t, sizeof t < 8 ? sizeof t : 8); v; }})"
    )
}

/// Asserts that each expression (see [`bit_expr`]) evaluates to its value
/// when run; skips where nothing can be linked or run.
pub(crate) fn check_bits(headers: &[&str], pairs: &[(String, u64)]) {
    report(compare(headers, pairs));
}

fn compare(headers: &[&str], pairs: &[(String, u64)]) -> Result<Result<(), String>, String> {
    let triple = ready(&[], headers)?;
    let scratch = Scratch::new()?;
    let file = scratch.source(&program(headers, pairs))?;
    let syntax = clang_on(triple, &file, &["-fsyntax-only", "-w"])?;
    if !syntax.status.success() {
        return Ok(Err(complaint(triple, &syntax)));
    }
    let exe = scratch
        .0
        .join(if cfg!(windows) { "abi.exe" } else { "abi" });
    let exe_arg = exe.to_string_lossy().into_owned();
    let built = clang_on(triple, &file, &["-w", "-o", &exe_arg])?;
    if !built.status.success() {
        return Err(format!("cannot link: {}", complaint(triple, &built)));
    }
    let ran = std::process::Command::new(&exe)
        .output()
        .map_err(|e| format!("cannot run {exe_arg}: {e}"))?;
    Ok(differences(pairs, &String::from_utf8_lossy(&ran.stdout)))
}

/// A `main` printing each expression on a line of its own.
fn program(headers: &[&str], pairs: &[(String, u64)]) -> String {
    let mut src = includes(&[], headers);
    src.push_str("#include <stdio.h>\n#include <string.h>\nint main(void) {\n");
    for (expr, _) in pairs {
        let _ = writeln!(
            src,
            "    printf(\"%llu\\n\", (unsigned long long)({expr}));"
        );
    }
    src.push_str("    return 0;\n}\n");
    src
}

/// Every pair whose printed value differs, one line each.
fn differences(pairs: &[(String, u64)], printed: &str) -> Result<(), String> {
    let mut lines = printed.lines();
    let mut diff = String::new();
    for (expr, want) in pairs {
        let got = lines.next().and_then(|l| l.trim().parse::<u64>().ok());
        if got != Some(*want) {
            let _ = writeln!(diff, "{expr}: C gives {got:?}, Rust says {want:#x}");
        }
    }
    if diff.is_empty() { Ok(()) } else { Err(diff) }
}

/// Checks bit-field masks against the C bit-fields, by type:
/// `abi_bits!(["windows.h", "d3dkmthk.h"]; "D3DKMT_ADAPTERTYPE" => { ComputeOnly = adapter_type::COMPUTE_ONLY })`.
/// The C field is an identifier; the value anything `u64::from` takes.
#[cfg_attr(
    not(windows),
    allow(
        unused_macros,
        reason = "only the Windows declarations have bit-fields so far"
    )
)]
macro_rules! abi_bits {
    ([$($h:literal),* $(,)?];
     $($c:literal => { $($f:ident = $v:expr),* $(,)? }),+ $(,)?) => {{
        let mut pairs: Vec<(String, u64)> = Vec::new();
        $($(
            pairs.push((
                $crate::runtime::os::abi::bit_expr($c, stringify!($f)),
                u64::from($v),
            ));
        )*)+
        $crate::runtime::os::abi::check_bits(&[$($h),*], &pairs);
    }};
}
pub(crate) use abi_bits;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn printed_values_are_compared_line_by_line() {
        let pairs = [("a".to_string(), 1), ("b".to_string(), 8)];
        assert_eq!(differences(&pairs, "1\n8\n"), Ok(()));
        let e = differences(&pairs, "1\n4\n").unwrap_err();
        assert!(e.contains("b: C gives Some(4), Rust says 0x8"), "{e}");
        assert!(differences(&pairs, "1\n").is_err());
    }

    #[test]
    fn a_wrong_bit_is_caught() {
        if !cfg!(windows) {
            return;
        }
        let h = ["windows.h", "d3dkmthk.h"];
        let right = [(bit_expr("D3DKMT_ADAPTERTYPE", "ComputeOnly"), 1 << 11)];
        let wrong = [(bit_expr("D3DKMT_ADAPTERTYPE", "ComputeOnly"), 1 << 10)];
        match compare(&h, &right) {
            Err(skip) => eprintln!("skipped: {skip}"),
            Ok(r) => {
                assert_eq!(r, Ok(()));
                assert!(compare(&h, &wrong).unwrap().is_err());
                let unknown = [(bit_expr("D3DKMT_ADAPTERTYPE", "NoSuchField"), 1)];
                assert!(compare(&h, &unknown).unwrap().is_err());
            }
        }
    }
}
