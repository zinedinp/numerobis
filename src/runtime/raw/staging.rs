//! Staging memory kept for the next copies: allocating it costs ioctls and
//! a page fault per page on first touch.

/// Staging kept for reuse, at most this many bytes.
pub(crate) const POOL_BYTES: u64 = 256 << 20;
/// Uploads and downloads go through staging chunks of this many bytes.
pub(crate) const CHUNK: usize = 32 << 20;

/// What a staging allocation for `len` bytes is made as, so that it fits
/// later copies of about that size: a power of two up to 64 MiB, a
/// multiple of 64 MiB above (a power of two would waste up to half).
pub(crate) fn staging_size(len: u64) -> u64 {
    const STEP: u64 = 64 << 20;
    if len <= STEP {
        len.next_power_of_two().max(4096)
    } else {
        len.next_multiple_of(STEP)
    }
}

/// Allocations with their sizes, at most `limit` bytes of them.
pub(crate) struct Pool<M> {
    free: Vec<(M, u64)>,
    bytes: u64,
    limit: u64,
}

impl<M> Pool<M> {
    pub(crate) fn new(limit: u64) -> Pool<M> {
        Pool {
            free: Vec::new(),
            bytes: 0,
            limit,
        }
    }

    /// A kept allocation of at least `len` bytes, at most twice that.
    pub(crate) fn take(&mut self, len: u64) -> Option<(M, u64)> {
        let i = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, (_, size))| *size >= len && *size <= len.max(4096) * 2)
            .min_by_key(|(_, (_, size))| *size)
            .map(|(i, _)| i)?;
        let (m, size) = self.free.swap_remove(i);
        self.bytes -= size;
        Some((m, size))
    }

    /// Keeps `m` of `size` bytes; hands it back when the pool is full.
    pub(crate) fn give(&mut self, m: M, size: u64) -> Option<M> {
        if self.bytes + size > self.limit {
            return Some(m);
        }
        self.bytes += size;
        self.free.push((m, size));
        None
    }

    pub(crate) fn drain(&mut self) -> impl Iterator<Item = M> + '_ {
        self.bytes = 0;
        self.free.drain(..).map(|(m, _)| m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_sizes_fit_again_without_wasting_half() {
        assert_eq!(staging_size(1), 4096);
        assert_eq!(staging_size(48 << 20), 64 << 20);
        assert_eq!(staging_size((64 << 20) + 1), 128 << 20);
        // 1.25 GiB: 1.25 GiB, not 2.
        assert_eq!(staging_size(5 << 28), 5 << 28);
    }

    #[test]
    fn the_pool_hands_out_close_fits_and_stays_under_its_limit() {
        let mut p = Pool::new(3 << 20);
        assert!(p.give('a', 1 << 20).is_none());
        assert!(p.give('b', 2 << 20).is_none());
        assert_eq!(p.give('c', 4096), Some('c'));
        // 1 MiB fits 600 KiB (not more than twice); nothing fits 4 KiB.
        assert_eq!(p.take(600 << 10), Some(('a', 1 << 20)));
        assert_eq!(p.take(4096), None);
        assert_eq!(p.take(2 << 20), Some(('b', 2 << 20)));
        assert_eq!(p.drain().count(), 0);
    }
}
