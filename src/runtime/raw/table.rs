//! Handle tables: what a `BufId`/`KernelId` stands for, and checked ranges.

use std::collections::HashMap;

use crate::runtime::error::{Error, Result};

/// Values under ids counted up from 1 (an id is never reused).
pub(crate) struct Table<T> {
    next: u64,
    map: HashMap<u64, T>,
    what: &'static str,
}

impl<T> Table<T> {
    /// An empty table of `what`s (named in errors).
    pub(crate) fn new(what: &'static str) -> Table<T> {
        Table {
            next: 0,
            map: HashMap::new(),
            what,
        }
    }

    pub(crate) fn insert(&mut self, v: T) -> u64 {
        self.next += 1;
        self.map.insert(self.next, v);
        self.next
    }

    fn unknown(&self) -> Error {
        Error::InvalidArgument(format!("unknown {}", self.what))
    }

    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for an id that is not in the table.
    pub(crate) fn get(&self, id: u64) -> Result<&T> {
        self.map.get(&id).ok_or_else(|| self.unknown())
    }

    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for an id that is not in the table.
    pub(crate) fn get_mut(&mut self, id: u64) -> Result<&mut T> {
        let e = self.unknown();
        self.map.get_mut(&id).ok_or(e)
    }

    pub(crate) fn remove(&mut self, id: u64) -> Option<T> {
        self.map.remove(&id)
    }

    pub(crate) fn drain(&mut self) -> impl Iterator<Item = T> + '_ {
        self.map.drain().map(|(_, v)| v)
    }

    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }
}

/// Checks `offset..offset + len` lies in `size` bytes, without overflow.
///
/// # Errors
///
/// [`Error::InvalidArgument`] when it does not.
pub(crate) fn span(offset: usize, len: usize, size: u64) -> Result<()> {
    let end = offset.checked_add(len).and_then(|e| u64::try_from(e).ok());
    if end.is_none_or(|e| e > size) {
        return Err(Error::InvalidArgument(format!(
            "range {offset}+{len} outside a buffer of {size} bytes"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_not_reused_and_unknown_ids_are_errors() {
        let mut t = Table::new("buffer");
        let a = t.insert('a');
        assert_eq!(t.remove(a), Some('a'));
        let b = t.insert('b');
        assert_ne!(a, b);
        assert_eq!(
            t.get(a).unwrap_err(),
            Error::InvalidArgument("unknown buffer".into())
        );
        assert_eq!(*t.get(b).unwrap(), 'b');
    }

    #[test]
    fn ranges_are_checked_without_overflow() {
        assert!(span(0, 16, 16).is_ok());
        assert!(span(16, 0, 16).is_ok());
        assert!(span(8, 9, 16).is_err());
        assert!(span(17, 0, 16).is_err());
        assert!(span(usize::MAX, 2, u64::MAX).is_err());
    }
}
