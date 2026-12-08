//! `NUMEROBIS_TRACE=1`: every submission of a raw backend on stderr.

use std::sync::OnceLock;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NUMEROBIS_TRACE").is_some_and(|v| v != "0"))
}

macro_rules! trace {
    ($($t:tt)*) => {
        if $crate::runtime::raw::trace::on() {
            eprintln!("numerobis: {}", format_args!($($t)*));
        }
    };
}
pub(crate) use trace;
