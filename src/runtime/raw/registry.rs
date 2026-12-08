//! One open backend per device per process: opening one costs driver
//! objects, queues and a kernel upload, and the device may be shared with
//! a display. Every vendor keys its devices here.

use std::sync::{Arc, Mutex, PoisonError, Weak};

use crate::runtime::Device;
use crate::runtime::backend::Backend;
use crate::runtime::error::Result;

type Open = Vec<((&'static str, String), Weak<dyn Backend>)>;

static OPEN: Mutex<Open> = Mutex::new(Vec::new());

/// The open backend under `(vendor, key)`, or a new one from `open`.
///
/// # Errors
///
/// Errors of `open` pass through (and are not remembered).
pub(crate) fn open_once(
    vendor: &'static str,
    key: String,
    open: impl FnOnce() -> Result<Arc<dyn Backend>>,
) -> Result<Device> {
    let mut list = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
    list.retain(|(_, w)| w.strong_count() > 0);
    let key = (vendor, key);
    if let Some(b) = list
        .iter()
        .find(|(k, _)| *k == key)
        .and_then(|(_, w)| w.upgrade())
    {
        return Ok(Device::from_backend(b));
    }
    let b = open()?;
    list.push((key, Arc::downgrade(&b)));
    Ok(Device::from_backend(b))
}

#[cfg(all(test, feature = "mock"))]
mod tests {
    use super::*;
    use crate::engine::DeviceClass;
    use crate::mock::MockBackend;

    #[test]
    fn a_key_opens_once_while_its_device_lives() {
        let opened = std::cell::Cell::new(0);
        let open = || {
            opened.set(opened.get() + 1);
            Ok(Arc::new(MockBackend::new(DeviceClass::Gpu)) as Arc<dyn Backend>)
        };
        let a = open_once("test", "0".into(), open).unwrap();
        let b = open_once("test", "0".into(), open).unwrap();
        let c = open_once("test", "1".into(), open).unwrap();
        assert_eq!(opened.get(), 2);
        assert!(Arc::ptr_eq(&a.inner.backend, &b.inner.backend));
        assert!(!Arc::ptr_eq(&a.inner.backend, &c.inner.backend));
        drop((a, b));
        let _ = open_once("test", "0".into(), open).unwrap();
        assert_eq!(opened.get(), 3);
        assert!(open_once("test", "2".into(), || Err(crate::Error::DeviceLost)).is_err());
    }
}
