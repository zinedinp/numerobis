//! Waiting on memory the device writes: spin, then yield, then sleep.

use std::time::{Duration, Instant};

use crate::runtime::error::{Error, Result};

/// Calls `ready` until it says yes, at most `timeout` long.
///
/// # Errors
///
/// [`Error::Timeout`] after `timeout`; errors of `ready` pass through.
pub(crate) fn poll_until(timeout: Duration, mut ready: impl FnMut() -> Result<bool>) -> Result<()> {
    let t0 = Instant::now();
    let mut spins = 0u32;
    loop {
        if ready()? {
            return Ok(());
        }
        if t0.elapsed() > timeout {
            return Err(Error::Timeout(timeout));
        }
        spins = spins.saturating_add(1);
        if spins < 1000 {
            core::hint::spin_loop();
        } else if spins < 2000 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_micros(20));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polls_until_ready_or_timeout() {
        let mut n = 0;
        poll_until(Duration::from_secs(5), || {
            n += 1;
            Ok(n == 3000)
        })
        .unwrap();
        assert_eq!(n, 3000);
        assert_eq!(
            poll_until(Duration::from_millis(1), || Ok(false)),
            Err(Error::Timeout(Duration::from_millis(1)))
        );
        assert_eq!(
            poll_until(Duration::from_secs(1), || Err(Error::DeviceLost)),
            Err(Error::DeviceLost)
        );
    }
}
