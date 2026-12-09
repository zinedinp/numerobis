//! What the encoder needs to know per graphics IP version, each fact from a
//! public Intel PRM (see [`cmd`](super::cmd) for the documents). IP versions
//! no public PRM covers are refused, never guessed.

use super::cmd::gen20;
use super::transport::Ip;
use crate::runtime::error::{Error, Result};

/// The command family an IP version speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Gen {
    /// Xe-LP: `MEDIA_VFE_STATE` and `GPGPU_WALKER` on the render engine.
    Gen12,
    /// Xe-HPG (and, without a public PRM, Xe-LPG): `CFE_STATE` and
    /// `COMPUTE_WALKER`.
    Gen125,
    /// Xe2: no public PRM; refused.
    Gen20,
}

impl Gen {
    /// The family of `ip`, or `None` for an IP this crate does not know.
    pub(crate) const fn of(ip: Ip) -> Option<Self> {
        match (ip.major, ip.minor) {
            (12, 0 | 10) => Some(Self::Gen12),
            (12, 55 | 70 | 71 | 74) => Some(Self::Gen125),
            (20, 1 | 2 | 4) => Some(Self::Gen20),
            _ => None,
        }
    }
}

/// The SIMD widths `GPGPU_WALKER` and `COMPUTE_WALKER` dispatch (TGL Vol
/// 2a p. 467, ACM Vol 2a p. 488: SIMD Size 0/1/2).
const SIMD_8_16_32: &[u32] = &[8, 16, 32];

/// Facts about one graphics IP version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Platform {
    pub(crate) ip: Ip,
    pub(crate) generation: Gen,
    /// Short name, for messages.
    pub(crate) name: &'static str,
    /// MOCS table index for uncached (and so CPU-coherent) accesses, put in
    /// every `STATE_BASE_ADDRESS` MOCS field. `None` where no public PRM
    /// names one; the encoder then refuses.
    pub(crate) mocs_uncached: Option<u8>,
    /// PAT index (`xe` VM bind) for uncached memory; `None` where no public
    /// PRM gives the table.
    pub(crate) pat_uncached: Option<u16>,
    /// PAT index for write-back, CPU-coherent memory.
    pub(crate) pat_write_back: Option<u16>,
    /// Hardware threads per EU.
    pub(crate) threads_per_eu: u32,
    /// SIMD widths a kernel may be compiled for.
    pub(crate) simd: &'static [u32],
    /// General registers per thread, and their size in bytes.
    pub(crate) grf_count: u32,
    pub(crate) grf_bytes: u32,
    /// Bytes of inline data the walker passes to each thread; 0 for none.
    pub(crate) inline_bytes: u32,
    /// Alignment of a kernel's start in the instruction heap.
    pub(crate) isa_align: u32,
    /// Bytes past the end of the last kernel the EUs may prefetch; the
    /// instruction heap needs them mapped.
    pub(crate) isa_padding: u32,
    /// Is there a compute engine (CCS)? `None` where the PRM leaves it
    /// open; the transport's engine query decides.
    pub(crate) ccs: Option<bool>,
}

impl Platform {
    /// The facts for `ip`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for every IP version without a public PRM,
    /// and for unknown ones.
    pub(crate) fn for_ip(ip: Ip) -> Result<Self> {
        match (ip.major, ip.minor) {
            (12, 0) => Ok(Self::xe_lp(ip)),
            (12, 55) => Ok(Self::xe_hpg(ip)),
            // open: DG1 (12.10). Its PRM (IHD-OS-DG1-Vol *-2.21, see
            // docs/intel-prm-sources.md) gives every command the Xe-LP
            // encoder emits with the TGL layouts, and Threads / EU = 7 (Vol 4
            // p. 3), 128 GRFs (Vol 9 p. 339), 512 bytes of prefetch padding
            // (Vol 9 p. 426). But it prints no "Required PAT & MOCS Tables"
            // (Vol 6 has none, Vol 2c no PAT_INDEX registers), so the
            // uncached MOCS index and the PAT table are unpublished.
            (12, 10) => Err(Error::Unsupported(
                "Intel DG1 (12.10): no public PRM names the uncached MOCS index or the PAT table"
                    .into(),
            )),
            // open: Xe-LPG (Meteor Lake 12.70/12.71, Arrow Lake 12.74): no
            // public PRM; the layouts are likely those of 12.55, but the
            // MOCS/PAT tables and any field changes are unpublished.
            (12, 70 | 71 | 74) => Err(gen20::unsupported(&format!("Xe-LPG ({ip})"))),
            (20, 1 | 2 | 4) => Err(gen20::unsupported(&format!("Xe2 ({ip})"))),
            (30, _) => Err(gen20::unsupported(&format!("Xe3 ({ip})"))),
            _ => Err(Error::Unsupported(format!(
                "Intel graphics IP {ip}: unknown to this crate"
            ))),
        }
    }

    /// Xe-LP, 12.0 (Tiger Lake; the Rocket Lake PRM points to the Tiger
    /// Lake one, and the transport reports 12.0 for every Xe-LP iGPU).
    fn xe_lp(ip: Ip) -> Self {
        Self {
            ip,
            generation: Gen::Gen12,
            name: "Xe-LP",
            // TGL Vol 6 pp. 20-21, "Required PAT & MOCS Tables" (Intel
            // requires every driver to program these): MOCS 3 "Uncached",
            // L3CC = 1 (UC) and LeCC = 1 (UC).
            mocs_uncached: Some(3),
            // Same table: PAT 3 is UC, PAT 0 is WB.
            pat_uncached: Some(3),
            pat_write_back: Some(0),
            // TGL Vol 4 p. 3, "Device Attributes": Threads / EU = 7.
            threads_per_eu: 7,
            simd: SIMD_8_16_32,
            // TGL Vol 9 p. 333: 128 GRFs of 32 bytes per thread.
            grf_count: 128,
            grf_bytes: 32,
            // GPGPU_WALKER has no inline data (TGL Vol 2a pp. 465-468).
            inline_bytes: 0,
            // INTERFACE_DESCRIPTOR_DATA DW0 31:6 (TGL Vol 2d p. 647).
            isa_align: 64,
            // TGL Vol 9 p. 418, "Instruction Prefetch": pad the end of all
            // kernels with 512 bytes (8 cache lines).
            isa_padding: 512,
            // open: TGL Vol 8 p. 30 lists a CCS0 register base among the
            // command streamers while Vol 4 lists no compute engine.
            ccs: None,
        }
    }

    /// Xe-HPG, 12.55 (DG2: Arc A-series, Data Center GPU Flex).
    fn xe_hpg(ip: Ip) -> Self {
        Self {
            ip,
            generation: Gen::Gen125,
            name: "Xe-HPG",
            // open: the ACM PRM has no "Required MOCS table" (Vol 6 has
            // none, Vol 2c only the register format); Vol 2d p. 745 allows
            // indices 0..=3 without naming the uncached one.
            mocs_uncached: None,
            // open: ACM Vol 2c pp. 986-987 gives the PAT_INDEX registers
            // (reset value WB) but not the table drivers program.
            pat_uncached: None,
            pat_write_back: None,
            // ACM Vol 4 p. 3, "Device Attributes XeHPG": Threads / EU = 8.
            threads_per_eu: 8,
            simd: SIMD_8_16_32,
            // 128 registers unless STATE_COMPUTE_MODE selects Large GRF,
            // which needs Run Alone mode (ACM Vol 2a p. 1304).
            grf_count: 128,
            grf_bytes: 32,
            // COMPUTE_WALKER DW31..38 Inline Data, U32[8] (ACM Vol 2a
            // p. 494).
            inline_bytes: 32,
            // INTERFACE_DESCRIPTOR_DATA DW0 31:6 (ACM Vol 2d p. 714).
            isa_align: 64,
            // ACM Vol 9 p. 401, "Instruction Prefetch": 512 bytes.
            isa_padding: 512,
            // ACM Vol 8 p. 33: CCS0..CCS3 command streamers.
            ccs: Some(true),
        }
    }

    /// The MOCS index, or the refusal while it is open.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] where no public PRM names it.
    pub(crate) fn mocs(&self) -> Result<u8> {
        self.mocs_uncached.ok_or_else(|| {
            Error::Unsupported(format!(
                "Intel {} ({}): no public PRM names the uncached MOCS index",
                self.name, self.ip
            ))
        })
    }
}

impl core::fmt::Display for Ip {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}.{:02}", self.major, self.minor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn ip(major: u16, minor: u16) -> Ip {
        Ip {
            major,
            minor,
            revision: 0,
        }
    }

    fn refused(ip: Ip) -> String {
        match Platform::for_ip(ip) {
            Err(Error::Unsupported(text)) => text,
            other => panic!("{ip}: {other:?}"),
        }
    }

    #[test]
    fn xe_lp_is_described_by_the_tgl_prm() {
        let p = Platform::for_ip(ip(12, 0)).unwrap();
        assert_eq!(p.generation, Gen::Gen12);
        assert_eq!(p.mocs().unwrap(), 3);
        assert_eq!((p.pat_uncached, p.pat_write_back), (Some(3), Some(0)));
        assert_eq!(p.threads_per_eu, 7);
        assert_eq!(p.inline_bytes, 0);
        assert_eq!((p.isa_align, p.isa_padding), (64, 512));
    }

    #[test]
    fn xe_hpg_leaves_mocs_and_pat_open() {
        let p = Platform::for_ip(ip(12, 55)).unwrap();
        assert_eq!(p.generation, Gen::Gen125);
        assert_eq!(p.threads_per_eu, 8);
        assert_eq!(p.inline_bytes, 32);
        assert_eq!(p.ccs, Some(true));
        assert!(matches!(p.mocs(), Err(Error::Unsupported(_))));
        assert_eq!(p.pat_uncached, None);
    }

    #[test]
    fn ips_without_a_public_prm_are_refused() {
        for v in [ip(12, 10), ip(12, 70), ip(12, 71), ip(12, 74), ip(20, 1)] {
            assert!(refused(v).contains("no public"), "{v}");
        }
        assert!(refused(ip(12, 10)).contains("MOCS"));
        assert!(refused(ip(20, 4)).contains("Xe2 (20.04)"));
        assert!(refused(ip(30, 0)).contains("Xe3"));
        assert!(refused(ip(12, 60)).contains("unknown"));
        assert!(refused(ip(11, 0)).contains("unknown"));
    }

    #[test]
    fn generations_by_ip() {
        assert_eq!(Gen::of(ip(12, 0)), Some(Gen::Gen12));
        assert_eq!(Gen::of(ip(12, 74)), Some(Gen::Gen125));
        assert_eq!(Gen::of(ip(20, 2)), Some(Gen::Gen20));
        assert_eq!(Gen::of(ip(30, 0)), None);
    }

    #[test]
    fn ip_versions_print_with_two_minor_digits() {
        assert_eq!(ip(12, 55).to_string(), "12.55");
        assert_eq!(ip(20, 1).to_string(), "20.01");
    }
}
