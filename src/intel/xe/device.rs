//! Finding an xe render node and what its queries say: the engines the
//! transport submits to, the memory regions it allocates from, the VA
//! window and alignment it hands the driver.

use std::ops::Range;
use std::sync::Arc;

use super::query::{self, Config, Engine, Gt, GtKind, Region, RegionClass, Topology};
use super::sys;
use crate::intel::transport::Ip;
use crate::pci::PciAddress;
use crate::runtime::error::{Error, Result};
use crate::runtime::os::Fd;
use crate::runtime::os::drm::{self, RenderNode};

/// The smallest VA alignment the transport hands out: 64 KiB keeps every
/// allocation on a 64 KiB page on every part, VRAM or not.
const MIN_VA_ALIGN: u64 = 64 << 10;
/// The first address of [`Layout::va`]: the low 4 GiB stay unused, so a
/// null or small pointer never hits an allocation.
const VA_START: u64 = 1 << 32;

/// An open xe render node and its query replies.
#[derive(Debug)]
pub(crate) struct XeDevice {
    pub(crate) fd: Arc<Fd>,
    pub(crate) node: RenderNode,
    pub(crate) config: Config,
    pub(crate) gts: Vec<Gt>,
    pub(crate) engines: Vec<Engine>,
    pub(crate) regions: Vec<Region>,
    /// The GT topology masks; empty where the query failed (it is only
    /// needed for [`eus`]).
    pub(crate) topology: Vec<Topology>,
}

impl XeDevice {
    /// The first render node driven by xe.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when the Intel GPUs here run i915 (the raw
    /// path needs xe), [`Error::NoDevice`] without any Intel render node;
    /// errors of [`open`](Self::open).
    pub(crate) fn open_first() -> Result<XeDevice> {
        let nodes = drm::render_nodes();
        if let Some(node) = nodes.iter().find(|n| n.driver == "xe") {
            return XeDevice::open(node);
        }
        match nodes.iter().find(|n| n.driver == "i915") {
            Some(n) => Err(i915(n)),
            None => Err(Error::NoDevice),
        }
    }

    /// Opens `node` and runs the queries.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a node of another driver (with a hint for
    /// i915) or replies the transport cannot use; errors of the ioctls.
    pub(crate) fn open(node: &RenderNode) -> Result<XeDevice> {
        match node.driver.as_str() {
            "xe" => {}
            "i915" => return Err(i915(node)),
            d => {
                return Err(Error::Unsupported(format!(
                    "{} is driven by {d}, not xe",
                    node.path
                )));
            }
        }
        let fd = Fd::open(&node.path)?;
        let config = query::config(&query::raw(&fd, sys::query::CONFIG)?)?;
        let gts = query::gt_list(&query::raw(&fd, sys::query::GT_LIST)?)?;
        let engines = query::engines(&query::raw(&fd, sys::query::ENGINES)?)?;
        let regions = query::mem_regions(&query::raw(&fd, sys::query::MEM_REGIONS)?)?;
        let topology = query::raw(&fd, sys::query::GT_TOPOLOGY)
            .and_then(|r| query::topology(&r))
            .unwrap_or_default();
        Ok(XeDevice {
            fd: Arc::new(fd),
            node: node.clone(),
            config,
            gts,
            engines,
            regions,
            topology,
        })
    }

    /// What the transport makes of the replies.
    ///
    /// # Errors
    ///
    /// As [`layout`].
    pub(crate) fn layout(&self) -> Result<Layout> {
        layout(&self.config, &self.gts, &self.engines, &self.regions)
    }

    /// The PCI address from sysfs (the node's `device` link).
    pub(crate) fn pci(&self) -> Option<PciAddress> {
        let link =
            std::fs::read_link(format!("/sys/class/drm/renderD{}/device", self.node.minor)).ok()?;
        link.file_name()?.to_str()?.parse().ok()
    }
}

/// The error for an Intel GPU on i915.
fn i915(node: &RenderNode) -> Error {
    Error::Unsupported(format!(
        "{} is driven by i915; the raw Intel path needs the xe driver \
         (on parts both support, boot with `i915.force_probe=!<id> xe.force_probe=<id>`)",
        node.path
    ))
}

/// The device as the transport uses it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Layout {
    /// The engine of [`Engine::Compute`](crate::intel::transport::Engine).
    pub(crate) compute: Engine,
    /// `compute` is the render engine (no CCS, Xe-LP).
    pub(crate) render_compute: bool,
    /// The blitter, if the main GT has one.
    pub(crate) copy: Option<Engine>,
    /// Where [`Place::Device`](crate::intel::transport::Place) allocates:
    /// the VRAM nearest the main GT, system memory on integrated parts.
    pub(crate) device: Region,
    /// Where [`Place::System`](crate::intel::transport::Place) allocates.
    pub(crate) system: Region,
    pub(crate) timestamp_hz: u64,
    /// 0.0.0 where the kernel does not report it (pre-`GMD_ID` parts, older
    /// kernels): the platform derives it from the device id then.
    pub(crate) ip: Ip,
    pub(crate) va: Range<u64>,
    pub(crate) va_align: u64,
    /// Bytes of VRAM in [`device`](Self::device); 0 on integrated parts.
    pub(crate) vram: u64,
}

/// Picks engines, regions and the VA window from the query replies.
///
/// - The main GT is the first of type main; its engines only.
/// - Compute: its first CCS, else its render engine in GPGPU mode.
/// - Copy: its first BCS.
/// - Device memory: on a part with VRAM the VRAM region in the main GT's
///   near mask (else the first VRAM region), otherwise system memory.
/// - VA: [`va_window`]; alignment the largest of 64 KiB, the device's
///   minimum alignment and both regions' minimum page sizes.
///
/// # Errors
///
/// [`Error::Unsupported`] without a main GT, a render or compute engine on
/// it, a system memory region, or with too few VA bits.
pub(crate) fn layout(
    config: &Config,
    gts: &[Gt],
    engines: &[Engine],
    regions: &[Region],
) -> Result<Layout> {
    let unsupported = |what: &str| Error::Unsupported(format!("xe device without {what}"));
    let main = gts
        .iter()
        .find(|g| g.kind == GtKind::Main)
        .ok_or_else(|| unsupported("a main GT"))?;
    let first = |class: u16| {
        engines
            .iter()
            .filter(|e| e.gt == main.id && e.class == class)
            .min_by_key(|e| e.instance)
            .copied()
    };
    let (compute, render_compute) = match first(sys::class::COMPUTE) {
        Some(e) => (e, false),
        None => (
            first(sys::class::RENDER).ok_or_else(|| unsupported("a render or compute engine"))?,
            true,
        ),
    };
    let system = *regions
        .iter()
        .filter(|r| r.class == RegionClass::System)
        .min_by_key(|r| r.instance)
        .ok_or_else(|| unsupported("a system memory region"))?;
    let vram = |near: bool| {
        regions
            .iter()
            .filter(|r| r.class == RegionClass::Vram)
            .filter(|r| {
                !near
                    || main
                        .near_mem
                        .checked_shr(r.instance.into())
                        .is_some_and(|m| m & 1 == 1)
            })
            .min_by_key(|r| r.instance)
            .copied()
    };
    let device = if config.has_vram() {
        vram(true)
            .or_else(|| vram(false))
            .ok_or_else(|| unsupported("a VRAM region, though it reports VRAM"))?
    } else {
        system
    };
    let va_align = [
        MIN_VA_ALIGN,
        config.min_alignment,
        device.min_page_size.into(),
        system.min_page_size.into(),
    ]
    .into_iter()
    .max()
    .unwrap_or(MIN_VA_ALIGN);
    if !va_align.is_power_of_two() {
        return Err(Error::Unsupported(format!(
            "xe alignment {va_align:#x} is no power of two"
        )));
    }
    Ok(Layout {
        compute,
        render_compute,
        copy: first(sys::class::COPY),
        device,
        system,
        timestamp_hz: main.reference_clock.into(),
        ip: main.ip.unwrap_or(Ip {
            major: 0,
            minor: 0,
            revision: 0,
        }),
        va: va_window(config.va_bits)?,
        va_align,
        vram: if device.class == RegionClass::Vram {
            device.total
        } else {
            0
        },
    })
}

/// Execution units of GT `gt`: its dual subslices (the union of the
/// geometry and compute masks) times the EUs per DSS. The uAPI
/// (`drm_xe_query_topology_mask`) gives `DRM_XE_TOPO_EU_PER_DSS` as the
/// SIMD8 EUs per DSS and `DRM_XE_TOPO_SIMD16_EU_PER_DSS` as the SIMD16 ones
/// ("may be omitted if device doesn't have SIMD16 EUs"). 0 when a mask is
/// missing, and when both EU masks are there: whether they then count the
/// same EUs is not said.
// open: a GT reporting both EU masks; refused (0) until documented.
pub(crate) fn eus(topology: &[Topology], gt: u16) -> u32 {
    // Set bits of the union of `kinds`' masks of `gt`; `None` without one.
    let bits = |kinds: &[u16]| {
        let masks: Vec<&[u8]> = topology
            .iter()
            .filter(|t| t.gt == gt && kinds.contains(&t.kind))
            .map(|t| t.mask.as_slice())
            .collect();
        let len = masks.iter().map(|m| m.len()).max()?;
        Some(
            (0..len)
                .map(|i| {
                    masks
                        .iter()
                        .fold(0u8, |a, m| a | m.get(i).copied().unwrap_or(0))
                })
                .map(u8::count_ones)
                .sum::<u32>(),
        )
    };
    let Some(dss) = bits(&[sys::topo::DSS_GEOMETRY, sys::topo::DSS_COMPUTE]) else {
        return 0;
    };
    match (
        bits(&[sys::topo::EU_PER_DSS]),
        bits(&[sys::topo::SIMD16_EU_PER_DSS]),
    ) {
        (Some(n), None) | (None, Some(n)) => dss.saturating_mul(n),
        _ => 0,
    }
}

/// The window the driver places allocations in: from 4 GiB up to the
/// lower half of the VM. Below `1 << (va_bits - 1)` an address needs no
/// sign extension to be canonical (48-bit addresses in commands carry bit
/// 47 up to bit 63), so the driver can write it into a command as is.
///
/// # Errors
///
/// [`Error::Unsupported`] when that leaves less than 4 GiB (`va_bits` < 34).
pub(crate) fn va_window(va_bits: u32) -> Result<Range<u64>> {
    if !(34..=64).contains(&va_bits) {
        return Err(Error::Unsupported(format!(
            "xe VM of {va_bits} address bits"
        )));
    }
    Ok(VA_START..1u64 << (va_bits - 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(gt: u16, kind: u16, mask: &[u8]) -> Topology {
        Topology {
            gt,
            kind,
            mask: mask.to_vec(),
        }
    }

    /// A Tiger Lake GT2 shape: 6 DSS (some for geometry, some for compute,
    /// overlapping), 16 EUs each: 96 EUs.
    #[test]
    fn eus_are_dss_times_eus_per_dss() {
        let t = [
            mask(0, sys::topo::DSS_GEOMETRY, &[0x0f]),
            mask(0, sys::topo::DSS_COMPUTE, &[0x3c, 0]),
            mask(0, sys::topo::EU_PER_DSS, &[0xff, 0xff]),
            mask(1, sys::topo::DSS_GEOMETRY, &[0xff]),
            mask(0, sys::topo::L3_BANK, &[0xff]),
        ];
        assert_eq!(eus(&t, 0), 96);
        // GT 1 has no EU mask, GT 2 nothing.
        assert_eq!(eus(&t, 1), 0);
        assert_eq!(eus(&t, 2), 0);
        let simd16 = [
            mask(0, sys::topo::DSS_COMPUTE, &[0xff, 0x0f]),
            mask(0, sys::topo::SIMD16_EU_PER_DSS, &[0xff]),
        ];
        assert_eq!(eus(&simd16, 0), 96);
        let both = [simd16[0].clone(), simd16[1].clone(), t[2].clone()];
        assert_eq!(eus(&both, 0), 0);
    }

    fn config(vram: bool) -> Config {
        Config {
            device_id: 0xe20b,
            revision: 0,
            flags: if vram { sys::config::FLAG_HAS_VRAM } else { 0 },
            min_alignment: 4096,
            va_bits: 48,
            max_priority: Some(2),
        }
    }

    fn gt(kind: GtKind, id: u16, near: u64) -> Gt {
        Gt {
            kind,
            tile: 0,
            id,
            reference_clock: 19_200_000,
            near_mem: near,
            far_mem: !near & 0b111,
            ip: None,
        }
    }

    fn engine(class: u16, instance: u16, gt: u16) -> Engine {
        Engine {
            class,
            instance,
            gt,
        }
    }

    fn region(class: RegionClass, instance: u16, page: u32) -> Region {
        Region {
            class,
            instance,
            min_page_size: page,
            total: 8 << 30,
            used: 0,
            cpu_visible: 0,
            cpu_visible_used: 0,
        }
    }

    /// A discrete part: VRAM on two tiles, CCS and BCS on the main GT, a
    /// media GT with its own engines.
    #[test]
    fn a_discrete_part_computes_on_ccs_in_near_vram() {
        let gts = [gt(GtKind::Media, 1, 0b010), gt(GtKind::Main, 0, 0b100)];
        let engines = [
            engine(sys::class::RENDER, 0, 0),
            engine(sys::class::COMPUTE, 1, 0),
            engine(sys::class::COMPUTE, 0, 0),
            engine(sys::class::COPY, 0, 0),
            engine(sys::class::VIDEO_DECODE, 0, 1),
        ];
        let regions = [
            region(RegionClass::System, 0, 4096),
            region(RegionClass::Vram, 1, 64 << 10),
            region(RegionClass::Vram, 2, 64 << 10),
        ];
        let l = layout(&config(true), &gts, &engines, &regions).unwrap();
        assert_eq!(l.compute, engine(sys::class::COMPUTE, 0, 0));
        assert!(!l.render_compute);
        assert_eq!(l.copy, Some(engine(sys::class::COPY, 0, 0)));
        assert_eq!(l.device.instance, 2, "the VRAM near the main GT");
        assert_eq!(l.system.instance, 0);
        assert_eq!(l.vram, 8 << 30);
        assert_eq!(l.va_align, 64 << 10);
        assert_eq!(l.timestamp_hz, 19_200_000);
        assert_eq!(l.va, (1 << 32)..(1 << 47));
    }

    /// Xe-LP: no CCS, so compute runs on the render engine; integrated, so
    /// device memory is system memory.
    #[test]
    fn an_integrated_part_without_ccs_computes_on_render() {
        let gts = [gt(GtKind::Main, 0, 0b1)];
        let engines = [
            engine(sys::class::RENDER, 0, 0),
            engine(sys::class::COPY, 0, 0),
        ];
        let regions = [region(RegionClass::System, 0, 4096)];
        let l = layout(&config(false), &gts, &engines, &regions).unwrap();
        assert_eq!(l.compute.class, sys::class::RENDER);
        assert!(l.render_compute);
        assert_eq!(l.device, l.system);
        assert_eq!(l.vram, 0);
        assert_eq!(l.va_align, 64 << 10, "never below 64 KiB");
        assert_eq!(
            l.ip,
            Ip {
                major: 0,
                minor: 0,
                revision: 0
            }
        );
    }

    #[test]
    fn missing_pieces_are_unsupported() {
        let regions = [region(RegionClass::System, 0, 4096)];
        let main = [gt(GtKind::Main, 0, 1)];
        let copy_only = [engine(sys::class::COPY, 0, 0)];
        assert!(layout(&config(false), &main, &copy_only, &regions).is_err());
        let render = [engine(sys::class::RENDER, 0, 0)];
        let media = [gt(GtKind::Media, 0, 1)];
        assert!(layout(&config(false), &media, &render, &regions).is_err());
        assert!(layout(&config(false), &main, &render, &[]).is_err());
        // VRAM reported, but no region for it.
        assert!(layout(&config(true), &main, &render, &regions).is_err());
        // No blitter: no copy engine, still usable.
        let l = layout(&config(false), &main, &render, &regions).unwrap();
        assert_eq!(l.copy, None);
    }

    #[test]
    fn the_largest_page_size_sets_the_alignment() {
        let main = [gt(GtKind::Main, 0, 0b10)];
        let render = [engine(sys::class::RENDER, 0, 0)];
        let regions = [
            region(RegionClass::System, 0, 4096),
            region(RegionClass::Vram, 1, 2 << 20),
        ];
        let l = layout(&config(true), &main, &render, &regions).unwrap();
        assert_eq!(l.va_align, 2 << 20);
        let odd = [region(RegionClass::System, 0, 96 << 10)];
        assert!(layout(&config(false), &main, &render, &odd).is_err());
    }

    #[test]
    fn the_va_window_starts_at_4_gib_below_the_sign_bit() {
        assert_eq!(va_window(48).unwrap(), (1 << 32)..(1 << 47));
        assert_eq!(va_window(57).unwrap(), (1 << 32)..(1 << 56));
        assert_eq!(va_window(34).unwrap(), (1 << 32)..(1 << 33));
        assert!(va_window(33).is_err());
        assert!(va_window(65).is_err());
    }
}
