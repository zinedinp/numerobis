//! [`XeTransport`]: one xe VM with buffer objects bound at the driver's
//! addresses, an exec queue per engine and a timeline syncobj per queue.
//!
//! - The VM runs in dma-fence mode (no `LR_MODE`), so exec out-syncs are
//!   timeline syncobjs, and with `SCRATCH_PAGE`, so a stray read of an
//!   unbound address returns the scratch page instead of faulting.
//! - Binds go through the VM's default bind queue with an out-sync on a
//!   timeline of their own and are waited for: an allocation is resident
//!   and bound when `alloc` returns.
//! - Each engine's queue signals point `n` of its timeline with its `n`-th
//!   batch; waits on the other engine are in-syncs on that one's timeline.

use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::device::{Layout, XeDevice};
use super::query::{self, RegionClass};
use super::{Op, map_err, sys};
use crate::intel::transport::{Engine, Place, Transport, TransportInfo};
use crate::runtime::error::{Error, Result, invalid};
use crate::runtime::mem::View;
use crate::runtime::os::drm;
use crate::runtime::os::{Fd, Map, RW};
use crate::runtime::sync::{SyncFile, Timeline};

/// How long a bind or unbind may take.
const BIND_TIMEOUT: Duration = Duration::from_secs(10);

/// PAT indices for `VM_BIND`. Their meaning is platform-defined (uAPI,
/// `drm_xe_vm_bind_op.pat_index`: "The exact meaning of the `pat_index`
/// is platform specific and defined in the Bspec and PRMs"), so they come
/// from the platform tables (`intel::platform`), not from the transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pat {
    /// For [`Place::Device`]: VRAM, or on integrated parts system memory,
    /// both write-combined on the CPU. Any coherency mode.
    pub(crate) device: u16,
    /// For [`Place::System`], write-back on the CPU: at least 1-way
    /// coherent, the kernel refuses other entries for WB objects.
    pub(crate) system: u16,
}

/// How [`XeTransport::open`] sets up the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Options {
    pub(crate) pat: Pat,
    /// Create buffer objects outside the VM so that
    /// [`export`](Transport::export) works. The uAPI forbids exporting a
    /// VM-private object (`drm_xe_gem_create.vm_id`); private ones are
    /// cheaper, since the kernel tracks every external object at each exec.
    pub(crate) exportable: bool,
}

/// One exec queue and the timeline its batches signal.
#[derive(Debug)]
struct Queue {
    id: u32,
    timeline: Timeline,
    /// The last value submitted; the lock orders submissions, so points
    /// reach the timeline in order.
    last: Mutex<u64>,
}

/// A buffer object, bound at `va` until [`Transport::free`].
#[derive(Debug)]
pub(crate) struct XeBo {
    handle: u32,
    va: u64,
    bytes: u64,
    map: Option<Map>,
}

impl XeBo {
    /// The GEM handle on the transport's fd.
    pub(crate) fn handle(&self) -> u32 {
        self.handle
    }
}

/// The xe transport.
#[derive(Debug)]
pub(crate) struct XeTransport {
    fd: Arc<Fd>,
    info: TransportInfo,
    layout: Layout,
    options: Options,
    vm: u32,
    bind: Timeline,
    bind_last: Mutex<u64>,
    compute: Queue,
    copy: Option<Queue>,
    lost: AtomicBool,
    closed: AtomicBool,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl XeTransport {
    /// The first xe device ([`XeDevice::open_first`]) as a transport.
    ///
    /// # Errors
    ///
    /// As [`XeDevice::open_first`] and [`open`](Self::open).
    pub(crate) fn open_first(options: Options) -> Result<XeTransport> {
        XeTransport::open(XeDevice::open_first()?, options)
    }

    /// Creates the VM and the exec queues on `device`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a device the layout rejects or a kernel
    /// without timeline syncobjs; errors of the ioctls.
    pub(crate) fn open(device: XeDevice, options: Options) -> Result<XeTransport> {
        let layout = device.layout()?;
        let pci = device.pci();
        let eus = super::device::eus(&device.topology, layout.compute.gt);
        let XeDevice { fd, config, .. } = device;
        if drm::get_cap(&*fd, drm::CAP_SYNCOBJ_TIMELINE).unwrap_or(0) == 0 {
            return Err(Error::Unsupported(
                "xe without timeline syncobjs (DRM_CAP_SYNCOBJ_TIMELINE)".into(),
            ));
        }
        let mut c = sys::VmCreate {
            flags: sys::vm::SCRATCH_PAGE,
            ..Default::default()
        };
        // SAFETY: VmCreate matches DRM_IOCTL_XE_VM_CREATE.
        unsafe { fd.ioctl(sys::IOCTL_VM_CREATE, &raw mut c) }.map_err(|e| map_err(e, Op::Setup))?;
        let vm = c.vm_id;
        let parts = (|| {
            let bind = Timeline::new_on(fd.clone())?;
            let compute = Queue::new(&fd, vm, layout.compute)?;
            let copy = match layout.copy.map(|e| Queue::new(&fd, vm, e)).transpose() {
                Ok(c) => c,
                Err(e) => {
                    compute.destroy(&fd);
                    return Err(e);
                }
            };
            Ok((bind, compute, copy))
        })();
        let (bind, compute, copy) = match parts {
            Ok(p) => p,
            Err(e) => {
                vm_destroy(&fd, vm);
                return Err(e);
            }
        };
        let info = TransportInfo {
            name: format!("Intel GPU {:#06x}", config.device_id),
            driver: driver(),
            device_id: config.device_id,
            revision: config.revision,
            ip: layout.ip,
            timestamp_hz: layout.timestamp_hz,
            va: layout.va.clone(),
            va_align: layout.va_align,
            vram: layout.vram,
            eus,
            copy_engine: copy.is_some(),
            render_compute: layout.render_compute,
            pci,
        };
        Ok(XeTransport {
            fd,
            info,
            layout,
            options,
            vm,
            bind,
            bind_last: Mutex::new(0),
            compute,
            copy,
            lost: AtomicBool::new(false),
            closed: AtomicBool::new(false),
        })
    }

    /// The command streamer cycle counter of the compute engine, with the
    /// `CLOCK_MONOTONIC` time read next to it (ns).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] on a kernel without the query.
    pub(crate) fn engine_cycles(&self) -> Result<(u64, u64)> {
        let c = query::engine_cycles(&*self.fd, self.layout.compute, libc::CLOCK_MONOTONIC)?;
        Ok((c.engine_cycles, c.cpu_timestamp))
    }

    fn queue(&self, engine: Engine) -> Result<&Queue> {
        match engine {
            Engine::Compute => Ok(&self.compute),
            Engine::Copy => self
                .copy
                .as_ref()
                .ok_or_else(|| Error::Unsupported("this Intel GPU has no copy engine".into())),
        }
    }

    /// `Ok` while the device works and the transport is open.
    fn alive(&self) -> Result<()> {
        if self.lost.load(Ordering::Acquire) {
            return Err(Error::DeviceLost);
        }
        if self.closed.load(Ordering::Acquire) {
            return Err(invalid("the xe transport is closed"));
        }
        Ok(())
    }

    /// `e`, remembering a lost device.
    fn note(&self, e: Error) -> Error {
        if e == Error::DeviceLost {
            self.lost.store(true, Ordering::Release);
        }
        e
    }

    /// `bytes` at `va`: aligned and inside the window.
    fn check(&self, bytes: u64, va: u64) -> Result<()> {
        let a = self.info.va_align;
        let fits = va
            .checked_add(bytes)
            .is_some_and(|end| va >= self.info.va.start && end <= self.info.va.end);
        if bytes == 0 || !bytes.is_multiple_of(a) || !va.is_multiple_of(a) || !fits {
            return Err(invalid(format!(
                "xe allocation of {bytes:#x} bytes at {va:#x}: needs multiples of {a:#x} inside {:#x?}",
                self.info.va
            )));
        }
        Ok(())
    }

    /// One bind operation through the default bind queue, waited for.
    fn bind(&self, op: u32, obj: u32, va: u64, range: u64, pat: u16, why: Op) -> Result<()> {
        let point = {
            let mut last = lock(&self.bind_last);
            let point = *last + 1;
            let mut sync = sys::Sync::timeline(self.bind.handle(), point, true);
            let mut b = sys::VmBind {
                vm_id: self.vm,
                num_binds: 1,
                bind: sys::VmBindOp {
                    obj,
                    pat_index: pat,
                    range,
                    addr: va,
                    op,
                    ..Default::default()
                },
                num_syncs: 1,
                syncs: (&raw mut sync) as u64,
                ..Default::default()
            };
            // SAFETY: VmBind matches DRM_IOCTL_XE_VM_BIND; `sync` is alive
            // for the call.
            unsafe { self.fd.ioctl(sys::IOCTL_VM_BIND, &raw mut b) }
                .map_err(|e| self.note(map_err(e, why)))?;
            *last = point;
            point
        };
        self.bind
            .wait(point, BIND_TIMEOUT)
            .map_err(|e| self.note(map_err(e, Op::Wait(BIND_TIMEOUT))))
    }

    /// The CPU mapping of `bo` (`GEM_MMAP_OFFSET`, then `mmap` on the fd).
    fn mmap(&self, bo: &XeBo) -> Result<Map> {
        let len = usize::try_from(bo.bytes)
            .map_err(|_| invalid(format!("{:#x} bytes do not fit the CPU", bo.bytes)))?;
        let mut m = sys::GemMmapOffset {
            handle: bo.handle,
            ..Default::default()
        };
        // SAFETY: GemMmapOffset matches DRM_IOCTL_XE_GEM_MMAP_OFFSET.
        unsafe { self.fd.ioctl(sys::IOCTL_GEM_MMAP_OFFSET, &raw mut m) }
            .map_err(|e| map_err(e, Op::Setup))?;
        Map::new(0, len, RW, libc::MAP_SHARED, self.fd.0, m.offset)
    }
}

impl Queue {
    fn new(fd: &Arc<Fd>, vm: u32, engine: query::Engine) -> Result<Queue> {
        let mut eci = engine.eci();
        let mut c = sys::ExecQueueCreate {
            width: 1,
            num_placements: 1,
            vm_id: vm,
            instances: (&raw mut eci) as u64,
            ..Default::default()
        };
        // SAFETY: ExecQueueCreate matches DRM_IOCTL_XE_EXEC_QUEUE_CREATE;
        // `instances` points at one engine, alive for the call.
        unsafe { fd.ioctl(sys::IOCTL_EXEC_QUEUE_CREATE, &raw mut c) }
            .map_err(|e| map_err(e, Op::Setup))?;
        let id = c.exec_queue_id;
        match Timeline::new_on(fd.clone()) {
            Ok(timeline) => Ok(Queue {
                id,
                timeline,
                last: Mutex::new(0),
            }),
            Err(e) => {
                exec_queue_destroy(fd, id);
                Err(e)
            }
        }
    }

    fn destroy(&self, fd: &Fd) {
        exec_queue_destroy(fd, self.id);
    }

    /// Has the kernel banned the queue (a hang, a reset)? Its fences then
    /// signal with an error that a syncobj wait does not report. `false`
    /// from a kernel without the property.
    fn banned(&self, fd: &Fd) -> bool {
        let mut p = sys::ExecQueueGetProperty {
            exec_queue_id: self.id,
            property: sys::EXEC_QUEUE_GET_PROPERTY_BAN,
            ..Default::default()
        };
        // SAFETY: matches DRM_IOCTL_XE_EXEC_QUEUE_GET_PROPERTY.
        let r = unsafe { fd.ioctl(sys::IOCTL_EXEC_QUEUE_GET_PROPERTY, &raw mut p) };
        r.is_ok() && p.value != 0
    }
}

fn exec_queue_destroy(fd: &Fd, id: u32) {
    let mut d = sys::ExecQueueDestroy {
        exec_queue_id: id,
        ..Default::default()
    };
    // SAFETY: matches DRM_IOCTL_XE_EXEC_QUEUE_DESTROY.
    let _ = unsafe { fd.ioctl(sys::IOCTL_EXEC_QUEUE_DESTROY, &raw mut d) };
}

fn vm_destroy(fd: &Fd, vm: u32) {
    let mut d = sys::VmDestroy {
        vm_id: vm,
        ..Default::default()
    };
    // SAFETY: matches DRM_IOCTL_XE_VM_DESTROY.
    let _ = unsafe { fd.ioctl(sys::IOCTL_VM_DESTROY, &raw mut d) };
}

/// `xe, Linux <release>`.
fn driver() -> String {
    match std::fs::read_to_string("/proc/sys/kernel/osrelease") {
        Ok(r) => format!("xe, Linux {}", r.trim()),
        Err(_) => "xe".into(),
    }
}

impl Transport for XeTransport {
    type Bo = XeBo;

    fn info(&self) -> &TransportInfo {
        &self.info
    }

    fn alloc(&self, bytes: u64, place: Place, va: u64, cpu: bool) -> Result<XeBo> {
        self.alive()?;
        self.check(bytes, va)?;
        // VRAM must be WC on the CPU; system memory WB, coherent (uAPI,
        // `drm_xe_gem_create.cpu_caching`).
        let (region, caching, pat) = match place {
            Place::Device => (
                self.layout.device,
                sys::gem::CPU_CACHING_WC,
                self.options.pat.device,
            ),
            Place::System => (
                self.layout.system,
                sys::gem::CPU_CACHING_WB,
                self.options.pat.system,
            ),
        };
        let small_bar = region.class == RegionClass::Vram && cpu;
        let mut c = sys::GemCreate {
            size: bytes,
            placement: region.placement()?,
            flags: if small_bar {
                sys::gem::FLAG_NEEDS_VISIBLE_VRAM
            } else {
                0
            },
            vm_id: if self.options.exportable { 0 } else { self.vm },
            cpu_caching: caching,
            ..Default::default()
        };
        // SAFETY: GemCreate matches DRM_IOCTL_XE_GEM_CREATE.
        unsafe { self.fd.ioctl(sys::IOCTL_GEM_CREATE, &raw mut c) }
            .map_err(|e| map_err(e, Op::Alloc(bytes)))?;
        let mut bo = XeBo {
            handle: c.handle,
            va,
            bytes,
            map: None,
        };
        let bound = self.bind(
            sys::bind::OP_MAP,
            bo.handle,
            va,
            bytes,
            pat,
            Op::Alloc(bytes),
        );
        if let Err(e) = bound {
            let _ = drm::gem_close(&*self.fd, bo.handle);
            return Err(e);
        }
        if cpu {
            match self.mmap(&bo) {
                Ok(m) => bo.map = Some(m),
                Err(e) => {
                    self.free(bo);
                    return Err(e);
                }
            }
        }
        Ok(bo)
    }

    fn free(&self, bo: XeBo) {
        drop(bo.map);
        if !self.closed.load(Ordering::Acquire) {
            let _ = self.bind(sys::bind::OP_UNMAP, 0, bo.va, bo.bytes, 0, Op::Device);
        }
        let _ = drm::gem_close(&*self.fd, bo.handle);
    }

    fn cpu(&self, bo: &XeBo) -> Option<View> {
        bo.map.as_ref().map(|m| **m)
    }

    /// xe takes only the batch's start; its end is its
    /// `MI_BATCH_BUFFER_END`, so `len` is not passed on.
    fn submit(
        &self,
        engine: Engine,
        batch_va: u64,
        _len: u32,
        after: &[(Engine, u64)],
    ) -> Result<u64> {
        self.alive()?;
        let q = self.queue(engine)?;
        let mut syncs = Vec::with_capacity(after.len() + 1);
        for &(e, v) in after.iter().filter(|&&(e, v)| e != engine && v > 0) {
            let other = self.queue(e)?;
            let have = *lock(&other.last);
            if v > have {
                return Err(invalid(format!(
                    "waits for {e:?} {v}, submitted up to {have}"
                )));
            }
            syncs.push(sys::Sync::timeline(other.timeline.handle(), v, false));
        }
        let mut last = lock(&q.last);
        // The queue runs in order: its own earlier points need no in-sync.
        if let Some(&(_, v)) = after.iter().find(|&&(e, v)| e == engine && v > *last) {
            return Err(invalid(format!(
                "waits for {engine:?} {v}, submitted up to {}",
                *last
            )));
        }
        let next = *last + 1;
        syncs.push(sys::Sync::timeline(q.timeline.handle(), next, true));
        let mut x = sys::Exec {
            exec_queue_id: q.id,
            num_syncs: u32::try_from(syncs.len()).map_err(|_| invalid("too many waits"))?,
            syncs: syncs.as_mut_ptr() as u64,
            address: batch_va,
            num_batch_buffer: 1,
            ..Default::default()
        };
        // SAFETY: Exec matches DRM_IOCTL_XE_EXEC; `syncs` is alive for the
        // call and `num_syncs` long.
        unsafe { self.fd.ioctl(sys::IOCTL_EXEC, &raw mut x) }
            .map_err(|e| self.note(map_err(e, Op::Device)))?;
        *last = next;
        Ok(next)
    }

    fn done(&self, engine: Engine, value: u64) -> bool {
        value == 0
            || self
                .queue(engine)
                .ok()
                .and_then(|q| q.timeline.value().ok())
                .is_some_and(|v| v >= value)
    }

    fn wait(&self, engine: Engine, value: u64, timeout: Duration) -> Result<()> {
        if self.lost.load(Ordering::Acquire) {
            return Err(Error::DeviceLost);
        }
        let q = self.queue(engine)?;
        if value == 0 {
            return Ok(());
        }
        let r = q.timeline.wait(value, timeout);
        if q.banned(&self.fd) {
            return Err(self.note(Error::DeviceLost));
        }
        r.map_err(|e| self.note(map_err(e, Op::Wait(timeout))))
    }

    fn close(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        for q in [Some(&self.compute), self.copy.as_ref()]
            .into_iter()
            .flatten()
        {
            q.destroy(&self.fd);
        }
        vm_destroy(&self.fd, self.vm);
    }

    fn export(&self, bo: &XeBo) -> Result<OwnedFd> {
        if !self.options.exportable {
            return Err(Error::Unsupported(
                "dma-buf export of an xe buffer private to its VM (open with `exportable`)".into(),
            ));
        }
        drm::prime_handle_to_fd(&*self.fd, bo.handle)
    }

    fn sync_file(&self, engine: Engine, value: u64) -> Option<OwnedFd> {
        let q = self.queue(engine).ok()?;
        q.timeline.sync_file(value).ok().map(SyncFile::into_fd)
    }
}

impl Drop for XeTransport {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `MI_BATCH_BUFFER_END`: command type MI (bits 31:29 = 0) with MI
    /// opcode 0Ah in bits 28:23, nothing else. Intel Graphics PRM, Volume
    /// 2a "Command Reference: Instructions", `MI_BATCH_BUFFER_END`.
    const MI_BATCH_BUFFER_END: u32 = 0x0A << 23;
    /// `MI_NOOP`: all zero (same volume), pads the batch to a qword.
    const MI_NOOP: u32 = 0;

    #[test]
    fn mi_batch_buffer_end_is_opcode_0ah() {
        assert_eq!(MI_BATCH_BUFFER_END, 0x0500_0000);
    }

    /// Without an xe node, opening says why instead of failing elsewhere.
    #[test]
    fn opening_without_xe_says_why() {
        if drm::render_nodes().iter().any(|n| n.driver == "xe") {
            eprintln!("skipped: this machine has an xe device");
            return;
        }
        let pat = Pat {
            device: 0,
            system: 0,
        };
        let options = Options {
            pat,
            exportable: false,
        };
        match XeTransport::open_first(options) {
            Err(Error::NoDevice | Error::Unsupported(_)) => {}
            r => panic!("{r:?}"),
        }
    }

    /// The PAT indices for the hardware test, `NUMEROBIS_XE_PAT=<device>,<system>`
    /// (the platform's entries: any for device memory, a coherent one for
    /// system memory).
    fn pat_from_env() -> Pat {
        let s = std::env::var("NUMEROBIS_XE_PAT")
            .expect("set NUMEROBIS_XE_PAT=<device>,<system> to this platform's PAT indices");
        let (d, s) = s
            .split_once(',')
            .expect("NUMEROBIS_XE_PAT=<device>,<system>");
        Pat {
            device: d.trim().parse().expect("device PAT index"),
            system: s.trim().parse().expect("system PAT index"),
        }
    }

    /// Run on Intel hardware with the xe driver:
    /// `NUMEROBIS_XE_PAT=<device>,<system> cargo test --features intel -- --ignored xe_round_trip`.
    /// Opens the first xe device, writes and reads memory through the CPU
    /// and runs an empty batch (`MI_BATCH_BUFFER_END`) on each engine.
    #[test]
    #[ignore = "run on Intel hardware with the xe driver"]
    fn xe_round_trip() {
        let options = Options {
            pat: pat_from_env(),
            exportable: false,
        };
        let xe = XeTransport::open_first(options).unwrap();
        let info = xe.info().clone();
        eprintln!("{info:#?}");
        let (align, va) = (info.va_align, info.va.start);

        let data = xe.alloc(align, Place::System, va, true).unwrap();
        let view = xe.cpu(&data).unwrap();
        view.write32(0, 0xdead_beef);
        view.write64(8, 0x0123_4567_89ab_cdef);
        assert_eq!(view.read32(0), 0xdead_beef);
        assert_eq!(view.read64(8), 0x0123_4567_89ab_cdef);

        let batch = xe.alloc(align, Place::Device, va + align, true).unwrap();
        let batch_view = xe.cpu(&batch).unwrap();
        batch_view.write32(0, MI_BATCH_BUFFER_END);
        batch_view.write32(4, MI_NOOP);
        let n = xe.submit(Engine::Compute, va + align, 8, &[]).unwrap();
        assert_eq!(n, 1);
        xe.wait(Engine::Compute, n, Duration::from_secs(5)).unwrap();
        assert!(xe.done(Engine::Compute, n));
        assert!(xe.sync_file(Engine::Compute, n).is_some());
        if info.copy_engine {
            let copied = xe
                .submit(Engine::Copy, va + align, 8, &[(Engine::Compute, n)])
                .unwrap();
            xe.wait(Engine::Copy, copied, Duration::from_secs(5))
                .unwrap();
        }
        let (cycles, _) = xe.engine_cycles().unwrap();
        assert!(cycles > 0);
        assert!(
            xe.export(&data).is_err(),
            "VM-private objects do not export"
        );

        xe.free(batch);
        xe.free(data);
        xe.close();
    }
}
