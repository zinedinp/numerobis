//! `DRM_IOCTL_XE_DEVICE_QUERY`: the two-call protocol and parsers from
//! the replies into plain Rust types.
//!
//! The protocol (uAPI, `struct drm_xe_device_query`): with `size` 0 the
//! kernel fills in the size the reply needs; called again with exactly that
//! size and a buffer in `data`, it copies the reply. Any other size is
//! `EINVAL`.
//!
//! The parsers read the bytes at the documented offsets and take the
//! element size of an array from the reply itself (`(size - header) / n`),
//! so a kernel whose elements grew still parses, and fields a kernel
//! leaves 0 (reserved before it knew them) read as "unknown".

use std::os::fd::AsRawFd;

use super::sys::{self, query};
use super::{Op, map_err};
use crate::intel::transport::Ip;
use crate::runtime::error::{Error, Result};
use crate::runtime::os::ioctl;

/// The reply to query `kind` (`DRM_XE_DEVICE_QUERY_*`).
///
/// # Errors
///
/// [`Error::Unsupported`] for a query this kernel does not know; errors of
/// the ioctl otherwise.
pub(crate) fn raw(fd: &impl AsRawFd, kind: u32) -> Result<Vec<u8>> {
    // The size may change between the calls only for queries that report
    // live state; a second round settles it.
    for _ in 0..2 {
        let mut q = sys::DeviceQuery {
            query: kind,
            ..Default::default()
        };
        // SAFETY: DeviceQuery matches DRM_IOCTL_XE_DEVICE_QUERY; `data` 0
        // with `size` 0 asks only for the size.
        unsafe { ioctl(fd.as_raw_fd(), sys::IOCTL_DEVICE_QUERY, &raw mut q) }
            .map_err(|e| map_err(e, Op::Query))?;
        let mut buf = vec![0u8; q.size as usize];
        q.data = buf.as_mut_ptr() as u64;
        // SAFETY: `buf` is `size` bytes, alive for the call.
        match unsafe { ioctl(fd.as_raw_fd(), sys::IOCTL_DEVICE_QUERY, &raw mut q) } {
            Ok(_) => return Ok(buf),
            Err(Error::Os(libc::EINVAL)) => {}
            Err(e) => return Err(map_err(e, Op::Query)),
        }
    }
    Err(Error::Os(libc::EINVAL))
}

/// `drm_xe_query_config`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Config {
    pub(crate) device_id: u16,
    pub(crate) revision: u16,
    /// `DRM_XE_QUERY_CONFIG_FLAG_*`.
    pub(crate) flags: u64,
    /// Bytes every size and GPU address is aligned to (4 KiB or 64 KiB).
    pub(crate) min_alignment: u64,
    /// Bits of a GPU virtual address.
    pub(crate) va_bits: u32,
    /// Highest exec queue priority; `None` from a kernel that omits it.
    pub(crate) max_priority: Option<u64>,
}

impl Config {
    /// Does the device have usable VRAM (a discrete GPU)?
    pub(crate) fn has_vram(&self) -> bool {
        self.flags & sys::config::FLAG_HAS_VRAM != 0
    }
}

/// What a GT is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GtKind {
    /// Render, compute and copy engines.
    Main,
    Media,
    Other(u16),
}

/// `drm_xe_gt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Gt {
    pub(crate) kind: GtKind,
    pub(crate) tile: u16,
    pub(crate) id: u16,
    /// Hz of the command streamer timestamp.
    pub(crate) reference_clock: u32,
    /// Region instances near to / far from this GT's engines (bit masks).
    pub(crate) near_mem: u64,
    pub(crate) far_mem: u64,
    /// The IP version on `GMD_ID` parts with a kernel that reports it;
    /// `None` before (Xe-LP, DG2) or from an older kernel.
    pub(crate) ip: Option<Ip>,
}

/// One engine: `drm_xe_engine_class_instance`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Engine {
    /// `DRM_XE_ENGINE_CLASS_*` ([`sys::class`]).
    pub(crate) class: u16,
    pub(crate) instance: u16,
    pub(crate) gt: u16,
}

impl Engine {
    /// As exec queue creation takes it.
    pub(crate) fn eci(self) -> sys::EngineClassInstance {
        sys::EngineClassInstance {
            engine_class: self.class,
            engine_instance: self.instance,
            gt_id: self.gt,
            pad: 0,
        }
    }
}

/// The class of a memory region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegionClass {
    System,
    Vram,
    Other(u16),
}

/// `drm_xe_mem_region`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Region {
    pub(crate) class: RegionClass,
    /// The region's bit in `drm_xe_gem_create.placement`.
    pub(crate) instance: u16,
    /// Sizes and GPU addresses of objects that may live here are multiples.
    pub(crate) min_page_size: u32,
    pub(crate) total: u64,
    pub(crate) used: u64,
    /// The CPU-visible part (VRAM only; 0 for system memory).
    pub(crate) cpu_visible: u64,
    pub(crate) cpu_visible_used: u64,
}

impl Region {
    /// The region as a `placement` mask.
    pub(crate) fn placement(&self) -> Result<u32> {
        1u32.checked_shl(self.instance.into()).ok_or_else(|| {
            Error::Unsupported(format!("xe memory region instance {}", self.instance))
        })
    }
}

/// One `drm_xe_query_topology_mask`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Topology {
    pub(crate) gt: u16,
    /// `DRM_XE_TOPO_*` ([`sys::topo`]).
    pub(crate) kind: u16,
    /// Little-endian bit mask.
    pub(crate) mask: Vec<u8>,
}

impl Topology {
    /// Set bits: DSS, L3 banks or EUs per DSS, by [`kind`](Self::kind).
    pub(crate) fn count(&self) -> u32 {
        self.mask.iter().map(|b| b.count_ones()).sum()
    }
}

/// A reply shorter than its own header or count says.
fn short(what: &str, len: usize) -> Error {
    Error::Unsupported(format!(
        "xe {what} query: reply of {len} bytes does not match its count"
    ))
}

fn bytes<const N: usize>(b: &[u8], off: usize) -> Option<[u8; N]> {
    b.get(off..off.checked_add(N)?)?.try_into().ok()
}
fn u16_at(b: &[u8], off: usize) -> Option<u16> {
    bytes(b, off).map(u16::from_ne_bytes)
}
fn u32_at(b: &[u8], off: usize) -> Option<u32> {
    bytes(b, off).map(u32::from_ne_bytes)
}
fn u64_at(b: &[u8], off: usize) -> Option<u64> {
    bytes(b, off).map(u64::from_ne_bytes)
}

/// The elements of a `{ __u32 num; __u32 pad; T items[]; }` reply, each at
/// least `min` bytes: the element size is what the reply holds per count.
fn array<'a>(reply: &'a [u8], min: usize, what: &str) -> Result<Vec<&'a [u8]>> {
    const HEADER: usize = 8;
    let n = u32_at(reply, 0).ok_or_else(|| short(what, reply.len()))? as usize;
    if n == 0 {
        return Ok(Vec::new());
    }
    let body = reply.len().saturating_sub(HEADER);
    let stride = body / n;
    if stride < min || !body.is_multiple_of(n) {
        return Err(short(what, reply.len()));
    }
    Ok(reply[HEADER..].chunks_exact(stride).collect())
}

/// Parses a `DRM_XE_DEVICE_QUERY_CONFIG` reply.
///
/// # Errors
///
/// [`Error::Unsupported`] for a reply without the id, flags, alignment and
/// VA size.
pub(crate) fn config(reply: &[u8]) -> Result<Config> {
    use sys::config as c;
    let n = u32_at(reply, 0).ok_or_else(|| short("config", reply.len()))? as usize;
    let info = |i: usize| (i < n).then(|| u64_at(reply, 8 + 8 * i)).flatten();
    let need = |i: usize| info(i).ok_or_else(|| short("config", reply.len()));
    let id = need(c::REV_AND_DEVICE_ID)?;
    let va_bits = need(c::VA_BITS)?;
    Ok(Config {
        device_id: (id & 0xffff) as u16,
        revision: ((id >> 16) & 0xff) as u16,
        flags: need(c::FLAGS)?,
        min_alignment: need(c::MIN_ALIGNMENT)?,
        va_bits: u32::try_from(va_bits).map_err(|_| short("config", reply.len()))?,
        max_priority: info(c::MAX_EXEC_QUEUE_PRIORITY),
    })
}

/// Parses a `DRM_XE_DEVICE_QUERY_GT_LIST` reply.
///
/// # Errors
///
/// [`Error::Unsupported`] for a reply that does not hold its count.
pub(crate) fn gt_list(reply: &[u8]) -> Result<Vec<Gt>> {
    // Offsets in `struct drm_xe_gt`; the IP words need 38 bytes.
    const REFERENCE_CLOCK: usize = 12;
    const NEAR: usize = 16;
    const FAR: usize = 24;
    const IP: usize = 32;
    array(reply, IP, "GT list")?
        .into_iter()
        .map(|g| {
            let r16 = |o| u16_at(g, o).unwrap_or(0);
            let ip = Ip {
                major: r16(IP),
                minor: r16(IP + 2),
                revision: r16(IP + 4),
            };
            Ok(Gt {
                kind: match r16(0) {
                    sys::GT_TYPE_MAIN => GtKind::Main,
                    sys::GT_TYPE_MEDIA => GtKind::Media,
                    t => GtKind::Other(t),
                },
                tile: r16(2),
                id: r16(4),
                reference_clock: u32_at(g, REFERENCE_CLOCK).unwrap_or(0),
                near_mem: u64_at(g, NEAR).unwrap_or(0),
                far_mem: u64_at(g, FAR).unwrap_or(0),
                ip: (ip.major != 0).then_some(ip),
            })
        })
        .collect()
}

/// Parses a `DRM_XE_DEVICE_QUERY_ENGINES` reply.
///
/// # Errors
///
/// [`Error::Unsupported`] for a reply that does not hold its count.
pub(crate) fn engines(reply: &[u8]) -> Result<Vec<Engine>> {
    Ok(
        array(reply, size_of::<sys::EngineClassInstance>(), "engines")?
            .into_iter()
            .map(|e| Engine {
                class: u16_at(e, 0).unwrap_or(u16::MAX),
                instance: u16_at(e, 2).unwrap_or(0),
                gt: u16_at(e, 4).unwrap_or(0),
            })
            .collect(),
    )
}

/// Parses a `DRM_XE_DEVICE_QUERY_MEM_REGIONS` reply.
///
/// # Errors
///
/// [`Error::Unsupported`] for a reply that does not hold its count.
pub(crate) fn mem_regions(reply: &[u8]) -> Result<Vec<Region>> {
    // Through `cpu_visible_used` in `struct drm_xe_mem_region`.
    const MIN: usize = 40;
    Ok(array(reply, MIN, "memory region")?
        .into_iter()
        .map(|r| {
            let r64 = |o| u64_at(r, o).unwrap_or(0);
            Region {
                class: match u16_at(r, 0).unwrap_or(u16::MAX) {
                    sys::MEM_REGION_CLASS_SYSMEM => RegionClass::System,
                    sys::MEM_REGION_CLASS_VRAM => RegionClass::Vram,
                    c => RegionClass::Other(c),
                },
                instance: u16_at(r, 2).unwrap_or(0),
                min_page_size: u32_at(r, 4).unwrap_or(0),
                total: r64(8),
                used: r64(16),
                cpu_visible: r64(24),
                cpu_visible_used: r64(32),
            }
        })
        .collect())
}

/// Parses a `DRM_XE_DEVICE_QUERY_GT_TOPOLOGY` reply: masks back to back,
/// each an 8-byte header and `num_bytes` of mask.
///
/// # Errors
///
/// [`Error::Unsupported`] when a mask runs past the reply.
pub(crate) fn topology(reply: &[u8]) -> Result<Vec<Topology>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < reply.len() {
        let bad = || short("topology", reply.len());
        let n = u32_at(reply, at + 4).ok_or_else(bad)? as usize;
        let mask = reply.get(at + 8..at + 8 + n).ok_or_else(bad)?;
        out.push(Topology {
            gt: u16_at(reply, at).ok_or_else(bad)?,
            kind: u16_at(reply, at + 2).ok_or_else(bad)?,
            mask: mask.to_vec(),
        });
        at += 8 + n;
    }
    Ok(out)
}

/// The command streamer cycle counter of `engine` with the CPU time
/// (`clockid`) read next to it: `DRM_XE_DEVICE_QUERY_ENGINE_CYCLES`, whose
/// `data` the caller provides.
///
/// # Errors
///
/// [`Error::Unsupported`] on a kernel without the query.
pub(crate) fn engine_cycles(
    fd: &impl AsRawFd,
    engine: Engine,
    clockid: i32,
) -> Result<sys::QueryEngineCycles> {
    let mut c = sys::QueryEngineCycles {
        eci: engine.eci(),
        clockid,
        ..Default::default()
    };
    let mut q = sys::DeviceQuery {
        query: query::ENGINE_CYCLES,
        size: u32::try_from(size_of::<sys::QueryEngineCycles>()).unwrap_or(u32::MAX),
        data: (&raw mut c) as u64,
        ..Default::default()
    };
    // SAFETY: `data` points at a QueryEngineCycles of `size` bytes.
    unsafe { ioctl(fd.as_raw_fd(), sys::IOCTL_DEVICE_QUERY, &raw mut q) }
        .map_err(|e| map_err(e, Op::Query))?;
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reply assembled from the documented layout: a header of `n` and a
    /// pad word, then the elements.
    fn reply(n: u32, items: &[Vec<u8>]) -> Vec<u8> {
        let mut b = n.to_ne_bytes().to_vec();
        b.extend_from_slice(&0u32.to_ne_bytes());
        for i in items {
            b.extend_from_slice(i);
        }
        b
    }

    /// Writes `v` at `off` of `b` in native byte order.
    fn put(b: &mut [u8], off: usize, v: &[u8]) {
        b[off..off + v.len()].copy_from_slice(v);
    }

    #[test]
    fn config_reads_id_revision_and_sizes() {
        let info: [u64; 5] = [0x05_e20b, 1, 0x1_0000, 48, 2];
        let items: Vec<Vec<u8>> = info.iter().map(|v| v.to_ne_bytes().to_vec()).collect();
        let c = config(&reply(5, &items)).unwrap();
        assert_eq!(c.device_id, 0xe20b);
        assert_eq!(c.revision, 5);
        assert!(c.has_vram());
        assert_eq!(c.min_alignment, 64 << 10);
        assert_eq!(c.va_bits, 48);
        assert_eq!(c.max_priority, Some(2));
        // An older kernel without the priority word.
        let c = config(&reply(4, &items[..4])).unwrap();
        assert_eq!(c.max_priority, None);
        // Too few words for the VA size.
        assert!(config(&reply(3, &items[..3])).is_err());
        // A count beyond the reply.
        assert!(config(&reply(5, &items[..2])).is_err());
    }

    fn gt(kind: u16, id: u16, clock: u32, near: u64, ip: (u16, u16, u16)) -> Vec<u8> {
        let mut g = vec![0u8; size_of::<sys::Gt>()];
        put(&mut g, 0, &kind.to_ne_bytes());
        put(&mut g, 4, &id.to_ne_bytes());
        put(&mut g, 12, &clock.to_ne_bytes());
        put(&mut g, 16, &near.to_ne_bytes());
        put(&mut g, 24, &(!near & 0b11).to_ne_bytes());
        put(&mut g, 32, &ip.0.to_ne_bytes());
        put(&mut g, 34, &ip.1.to_ne_bytes());
        put(&mut g, 36, &ip.2.to_ne_bytes());
        g
    }

    #[test]
    fn gt_list_reads_clock_regions_and_ip() {
        let main = gt(sys::GT_TYPE_MAIN, 0, 19_200_000, 0b10, (20, 1, 4));
        let media = gt(sys::GT_TYPE_MEDIA, 1, 19_200_000, 0b01, (0, 0, 0));
        let list = gt_list(&reply(2, &[main, media])).unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].kind, GtKind::Main);
        assert_eq!(list[0].reference_clock, 19_200_000);
        assert_eq!(list[0].near_mem, 0b10);
        assert_eq!(list[0].far_mem, 0b01);
        let ip = list[0].ip.unwrap();
        assert_eq!((ip.major, ip.minor, ip.revision), (20, 1, 4));
        // IP words left 0 (Xe-LP, DG2, or a kernel from before them).
        assert_eq!(list[1].kind, GtKind::Media);
        assert_eq!(list[1].id, 1);
        assert_eq!(list[1].ip, None);
    }

    #[test]
    fn arrays_take_the_element_size_from_the_reply() {
        // A future kernel with 32 more bytes per GT still parses.
        let mut big = gt(sys::GT_TYPE_MAIN, 0, 12_500_000, 1, (12, 70, 0));
        big.extend_from_slice(&[0xAA; 32]);
        let list = gt_list(&reply(1, &[big])).unwrap();
        assert_eq!(list[0].reference_clock, 12_500_000);
        assert_eq!(list[0].ip.unwrap().minor, 70);
        // Elements too short for the fields, or a ragged reply, do not.
        assert!(gt_list(&reply(1, &[vec![0; 16]])).is_err());
        assert!(gt_list(&reply(2, &[vec![0; 96], vec![0; 95]])).is_err());
        assert!(gt_list(&[0, 0]).is_err());
        assert_eq!(gt_list(&reply(0, &[])).unwrap(), Vec::<Gt>::new());
    }

    fn engine(class: u16, instance: u16, gt: u16) -> Vec<u8> {
        let mut e = vec![0u8; size_of::<sys::Engine>()];
        put(&mut e, 0, &class.to_ne_bytes());
        put(&mut e, 2, &instance.to_ne_bytes());
        put(&mut e, 4, &gt.to_ne_bytes());
        e
    }

    #[test]
    fn engines_read_class_instance_and_gt() {
        let list = engines(&reply(
            3,
            &[
                engine(sys::class::RENDER, 0, 0),
                engine(sys::class::COPY, 0, 0),
                engine(sys::class::COMPUTE, 1, 0),
            ],
        ))
        .unwrap();
        assert_eq!(
            list[2],
            Engine {
                class: sys::class::COMPUTE,
                instance: 1,
                gt: 0
            }
        );
        let eci = list[1].eci();
        assert_eq!(
            (eci.engine_class, eci.engine_instance),
            (sys::class::COPY, 0)
        );
    }

    fn region(class: u16, instance: u16, page: u32, sizes: [u64; 4]) -> Vec<u8> {
        let mut r = vec![0u8; size_of::<sys::MemRegion>()];
        put(&mut r, 0, &class.to_ne_bytes());
        put(&mut r, 2, &instance.to_ne_bytes());
        put(&mut r, 4, &page.to_ne_bytes());
        for (i, s) in sizes.iter().enumerate() {
            put(&mut r, 8 + 8 * i, &s.to_ne_bytes());
        }
        r
    }

    #[test]
    fn mem_regions_read_class_page_and_sizes() {
        let sys_mem = region(
            sys::MEM_REGION_CLASS_SYSMEM,
            0,
            4096,
            [32 << 30, 1 << 30, 0, 0],
        );
        let vram = region(
            sys::MEM_REGION_CLASS_VRAM,
            1,
            64 << 10,
            [12 << 30, 1 << 20, 256 << 20, 0],
        );
        let list = mem_regions(&reply(2, &[sys_mem, vram])).unwrap();
        assert_eq!(list[0].class, RegionClass::System);
        assert_eq!(list[0].placement().unwrap(), 0b01);
        assert_eq!(list[1].class, RegionClass::Vram);
        assert_eq!(list[1].min_page_size, 64 << 10);
        assert_eq!(list[1].total, 12 << 30);
        assert_eq!(list[1].used, 1 << 20);
        assert_eq!(list[1].cpu_visible, 256 << 20);
        assert_eq!(list[1].placement().unwrap(), 0b10);
        let far = Region {
            instance: 40,
            ..list[0]
        };
        assert!(far.placement().is_err());
    }

    #[test]
    fn topology_reads_masks_back_to_back() {
        let mut b = Vec::new();
        for (kind, mask) in [
            (sys::topo::DSS_GEOMETRY, &[0xff, 0xff, 0, 0, 0, 0, 0, 0][..]),
            (
                sys::topo::DSS_COMPUTE,
                &[0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0],
            ),
            (sys::topo::EU_PER_DSS, &[0xff, 0]),
        ] {
            b.extend_from_slice(&0u16.to_ne_bytes());
            b.extend_from_slice(&kind.to_ne_bytes());
            b.extend_from_slice(&u32::try_from(mask.len()).unwrap().to_ne_bytes());
            b.extend_from_slice(mask);
        }
        let t = topology(&b).unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(t[1].kind, sys::topo::DSS_COMPUTE);
        assert_eq!(t[1].count(), 32);
        assert_eq!(t[2].count(), 8);
        // A mask that runs past the end.
        b.truncate(b.len() - 1);
        assert!(topology(&b).is_err());
    }
}
