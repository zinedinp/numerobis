//! First-fit allocator over an address range (device virtual addresses,
//! Tenstorrent DRAM, Intel arenas).

use std::collections::BTreeMap;

/// Free ranges, start -> length, merged on release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Ranges {
    free: BTreeMap<u64, u64>,
    align: u64,
}

impl Ranges {
    /// `start..start + len`, handed out in multiples of `align` (a power
    /// of two; `start` should be aligned to it).
    pub(crate) fn new(start: u64, len: u64, align: u64) -> Ranges {
        debug_assert!(align.is_power_of_two());
        let mut free = BTreeMap::new();
        if len > 0 {
            free.insert(start, len);
        }
        Ranges { free, align }
    }

    fn rounded(&self, size: u64) -> Option<u64> {
        size.max(1).checked_next_multiple_of(self.align)
    }

    /// The start of `size` bytes (rounded up to the alignment), or `None`.
    pub(crate) fn alloc(&mut self, size: u64) -> Option<u64> {
        let size = self.rounded(size)?;
        let (&start, &len) = self.free.iter().find(|&(_, &len)| len >= size)?;
        self.free.remove(&start);
        if len > size {
            self.free.insert(start + size, len - size);
        }
        Some(start)
    }

    /// Gives back what [`alloc`](Self::alloc) returned for `size`.
    pub(crate) fn release(&mut self, start: u64, size: u64) {
        let Some(mut size) = self.rounded(size) else {
            return;
        };
        let mut start = start;
        if let Some((&s, &l)) = self.free.range(..start).next_back()
            && s + l == start
        {
            self.free.remove(&s);
            start = s;
            size += l;
        }
        if let Some(l) = self.free.remove(&(start + size)) {
            size += l;
        }
        self.free.insert(start, size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbours_merge_back_into_one_range() {
        let mut r = Ranges::new(0, 1024, 64);
        let a = r.alloc(1).unwrap();
        let b = r.alloc(100).unwrap();
        let c = r.alloc(0).unwrap();
        assert_eq!((a, b, c), (0, 64, 192));
        r.release(b, 100);
        r.release(a, 1);
        r.release(c, 0);
        assert_eq!(r, Ranges::new(0, 1024, 64));
    }

    #[test]
    fn too_large_requests_fail_without_overflow() {
        let mut r = Ranges::new(0x1000, 0x2000, 0x1000);
        assert_eq!(r.alloc(0x2001), None);
        assert_eq!(r.alloc(u64::MAX), None);
        assert_eq!(r.alloc(0x2000), Some(0x1000));
        assert_eq!(r.alloc(1), None);
    }
}
