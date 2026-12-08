//! RAII for driver objects while a device opens: whatever was made before
//! a later step fails is released again.

use core::ops::{Deref, DerefMut};

/// `value`, released by `release` on drop unless [`keep`](Self::keep) took it.
pub(crate) struct Owned<T, F: FnOnce(T)> {
    inner: Option<(T, F)>,
}

impl<T, F: FnOnce(T)> Owned<T, F> {
    pub(crate) fn new(value: T, release: F) -> Self {
        Owned {
            inner: Some((value, release)),
        }
    }

    /// The value, no longer released here.
    pub(crate) fn keep(mut self) -> T {
        self.inner.take().expect("taken only here").0
    }
}

impl<T, F: FnOnce(T)> Deref for Owned<T, F> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.inner.as_ref().expect("taken only by keep").0
    }
}

impl<T, F: FnOnce(T)> DerefMut for Owned<T, F> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.inner.as_mut().expect("taken only by keep").0
    }
}

impl<T, F: FnOnce(T)> Drop for Owned<T, F> {
    fn drop(&mut self) {
        if let Some((v, release)) = self.inner.take() {
            release(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn released_on_drop_unless_kept() {
        let released = Cell::new(0);
        {
            let mut a = Owned::new(1, |v| released.set(released.get() + v));
            *a += 1;
        }
        assert_eq!(released.get(), 2);
        let b = Owned::new(5, |v| released.set(released.get() + v));
        assert_eq!(b.keep(), 5);
        assert_eq!(released.get(), 2);
    }
}
