//! A Win32 event: what a `D3DKMT` wait sets instead of blocking
//! (`hAsyncEvent`), so that the wait can end at a timeout.

use core::ffi::c_void;
use std::time::Duration;

use crate::runtime::error::{Error, Result};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateEventW(
        attributes: *const c_void,
        manual_reset: i32,
        initial_state: i32,
        name: *const u16,
    ) -> *mut c_void;
    fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
    fn CloseHandle(handle: *mut c_void) -> i32;
}

const WAIT_OBJECT_0: u32 = 0;
const WAIT_TIMEOUT: u32 = 0x102;
/// `INFINITE`: no timeout.
const INFINITE: u32 = u32::MAX;

/// An unnamed auto-reset event, closed on drop.
#[derive(Debug)]
pub(crate) struct Event(*mut c_void);

impl Event {
    pub(crate) fn new() -> Result<Event> {
        // SAFETY: no attributes, no name; the handle is checked.
        let h = unsafe { CreateEventW(core::ptr::null(), 0, 0, core::ptr::null()) };
        if h.is_null() {
            return Err(last_error());
        }
        Ok(Event(h))
    }

    /// The handle for `hAsyncEvent`.
    pub(crate) fn raw(&self) -> *mut c_void {
        self.0
    }

    /// Blocks until the event is set: `Ok(true)`, or `Ok(false)` at
    /// `timeout` (`None`: no timeout).
    pub(crate) fn wait(&self, timeout: Option<Duration>) -> Result<bool> {
        // SAFETY: our open event handle.
        match unsafe { WaitForSingleObject(self.0, milliseconds(timeout)) } {
            WAIT_OBJECT_0 => Ok(true),
            WAIT_TIMEOUT => Ok(false),
            _ => Err(last_error()),
        }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: our handle, closed once. A kernel wait that still holds
        // the event keeps its own reference.
        unsafe { CloseHandle(self.0) };
    }
}

/// `timeout` in whole milliseconds, rounded up so that a short timeout
/// does not become a poll; `INFINITE` for `None`, and the longest finite
/// wait below it for anything longer.
fn milliseconds(timeout: Option<Duration>) -> u32 {
    timeout.map_or(INFINITE, |t| {
        let ms = t.as_nanos().div_ceil(1_000_000);
        u32::try_from(ms).unwrap_or(INFINITE - 1).min(INFINITE - 1)
    })
}

fn last_error() -> Error {
    Error::Os(std::io::Error::last_os_error().raw_os_error().unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeouts_round_up_to_milliseconds() {
        assert_eq!(milliseconds(None), INFINITE);
        assert_eq!(milliseconds(Some(Duration::ZERO)), 0);
        assert_eq!(milliseconds(Some(Duration::from_micros(1))), 1);
        assert_eq!(milliseconds(Some(Duration::from_millis(5))), 5);
        assert_eq!(milliseconds(Some(Duration::MAX)), INFINITE - 1);
    }

    #[test]
    fn an_unset_event_times_out() {
        let e = Event::new().expect("event");
        assert_eq!(e.wait(Some(Duration::from_millis(1))), Ok(false));
    }
}
