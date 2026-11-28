//! What a DXGI swap chain's pixels mean (`DXGI_COLOR_SPACE_TYPE`, for
//! `IDXGISwapChain3::SetColorSpace1`) as a [`keinbonus`] colour
//! description, and HDR10 metadata in DXGI's coding
//! (`DXGI_HDR_METADATA_HDR10`, for `IDXGISwapChain4::SetHDRMetaData`).
//! With the `vulkan` feature too, `directx::vulkan::color_space` converts
//! to Vulkan's colour spaces.
//!
//! ```
//! use numerobis::directx::modern::color::{self, HdrMetadataHdr10, space};
//! use numerobis::keinbonus::cicp::{Cicp, MatrixCoefficients};
//! use numerobis::keinbonus::hdr::formats::Hdr10;
//! use numerobis::keinbonus::hdr::{ContentLight, MasteringDisplay};
//!
//! // HDR10's signal, as RGB (no matrix) in full range.
//! let rgb = Cicp { matrix: MatrixCoefficients::Identity, full_range: true, ..Cicp::HDR10 };
//! assert_eq!(color::cicp(space::RGB_FULL_G2084_NONE_P2020), Some(rgb));
//! let stream = Hdr10 {
//!     mastering: MasteringDisplay { max_luminance: 1000.0, min_luminance: 0.001, ..Default::default() },
//!     content: ContentLight { max_cll: 2000, max_fall: 500 },
//! };
//! let m = HdrMetadataHdr10::from(&stream);
//! assert_eq!((m.max_mastering_luminance, m.min_mastering_luminance), (1000, 10));
//! ```

use keinbonus::cicp::{
    Cicp, ColourPrimaries as P, MatrixCoefficients, TransferCharacteristics as T,
};
use keinbonus::hdr::formats::{Hdr10, MasteringDisplay};
use keinbonus::primaries::Chromaticities;

/// The RGB `DXGI_COLOR_SPACE_TYPE` values: what a swap chain takes. The
/// YCbCr ones (video surfaces) aren't listed yet.
pub mod space {
    /// sRGB: "intended to be implemented with sRGB gamma (linear segment +
    /// 2.4 power)". The default.
    pub const RGB_FULL_G22_NONE_P709: u32 = 0;
    /// scRGB: linear BT.709, float formats, 1.0 at 80 cd/m².
    pub const RGB_FULL_G10_NONE_P709: u32 = 1;
    /// BT.709 RGB, limited range.
    pub const RGB_STUDIO_G22_NONE_P709: u32 = 2;
    /// BT.2020 RGB, limited range, "gamma 2.2".
    pub const RGB_STUDIO_G22_NONE_P2020: u32 = 3;
    /// HDR10 RGB: BT.2020, PQ, full range.
    pub const RGB_FULL_G2084_NONE_P2020: u32 = 12;
    /// BT.2020, PQ, limited range.
    pub const RGB_STUDIO_G2084_NONE_P2020: u32 = 14;
    /// BT.2020 RGB, full range, "gamma 2.2".
    pub const RGB_FULL_G22_NONE_P2020: u32 = 17;
    /// BT.709 RGB, limited range, gamma 2.4.
    pub const RGB_STUDIO_G24_NONE_P709: u32 = 20;
    /// BT.2020 RGB, limited range, gamma 2.4.
    pub const RGB_STUDIO_G24_NONE_P2020: u32 = 21;
    pub const CUSTOM: u32 = 0xFFFF_FFFF;
}

/// `DXGI_HDR_METADATA_TYPE`.
pub mod metadata_type {
    pub const NONE: u32 = 0;
    pub const HDR10: u32 = 1;
    pub const HDR10PLUS: u32 = 2;
}

const fn rgb(primaries: P, transfer: T, full_range: bool) -> Cicp {
    Cicp {
        primaries,
        transfer,
        matrix: MatrixCoefficients::Identity,
        full_range,
    }
}

/// The H.273 description of a DXGI colour space where DXGI's text makes it
/// unambiguous: sRGB, scRGB (linear BT.709), BT.709 studio RGB, and PQ in
/// BT.2020 both ranges. `None` for the "gamma 2.2" BT.2020 ones (DXGI
/// says only "commonly used for sRGB and BT.709") and the gamma 2.4 ones
/// (a display gamma, not a signal's curve: BT.1886 showing the BT.709
/// curve comes closest), and for the rest.
#[must_use]
pub const fn cicp(space: u32) -> Option<Cicp> {
    Some(match space {
        space::RGB_FULL_G22_NONE_P709 => rgb(P::Bt709, T::Srgb, true),
        space::RGB_FULL_G10_NONE_P709 => rgb(P::Bt709, T::Linear, true),
        space::RGB_STUDIO_G22_NONE_P709 => rgb(P::Bt709, T::Bt709, false),
        space::RGB_FULL_G2084_NONE_P2020 => rgb(P::Bt2020, T::Pq, true),
        space::RGB_STUDIO_G2084_NONE_P2020 => rgb(P::Bt2020, T::Pq, false),
        _ => return None,
    })
}

/// `DXGI_HDR_METADATA_HDR10`: chromaticities normalized to 50 000, the
/// mastering peak in whole cd/m², its black in 0.0001 cd/m², the content
/// light levels in cd/m².
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct HdrMetadataHdr10 {
    /// x, y.
    pub red_primary: [u16; 2],
    pub green_primary: [u16; 2],
    pub blue_primary: [u16; 2],
    pub white_point: [u16; 2],
    pub max_mastering_luminance: u32,
    pub min_mastering_luminance: u32,
    pub max_content_light_level: u16,
    pub max_frame_average_light_level: u16,
}

const _: () = assert!(size_of::<HdrMetadataHdr10>() == 28);

impl From<&Hdr10> for HdrMetadataHdr10 {
    /// The chromaticities and the black level code as HEVC's SEI does
    /// (keinbonus's [`hevc`](keinbonus::hdr::MasteringDisplay::hevc)); the
    /// peak rounds to whole cd/m².
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to the field"
    )]
    fn from(m: &Hdr10) -> Self {
        let h = m.mastering.hevc();
        // HEVC lists green, blue, red.
        let xy = |i: usize| [h.display_primaries_x[i], h.display_primaries_y[i]];
        Self {
            red_primary: xy(2),
            green_primary: xy(0),
            blue_primary: xy(1),
            white_point: [h.white_point_x, h.white_point_y],
            max_mastering_luminance: m
                .mastering
                .max_luminance
                .round()
                .clamp(0.0, f64::from(u32::MAX)) as u32,
            min_mastering_luminance: h.min_display_mastering_luminance,
            max_content_light_level: m.content.max_cll,
            max_frame_average_light_level: m.content.max_fall,
        }
    }
}

/// `DXGI_OUTPUT_DESC1`, as `IDXGIOutput6::GetDesc1` fills it: what a
/// display output says about its colour (the OS's colour space for it, its
/// primaries and luminances, from the display's EDID or an override).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OutputDesc1 {
    /// The adapter output's device name (`\\.\DISPLAY1`), UTF-16, NUL-terminated.
    pub device_name: [u16; 32],
    /// `RECT`: left, top, right, bottom.
    pub desktop_coordinates: [i32; 4],
    pub attached_to_desktop: i32,
    /// `DXGI_MODE_ROTATION`.
    pub rotation: u32,
    /// `HMONITOR`.
    pub monitor: usize,
    pub bits_per_color: u32,
    /// `DXGI_COLOR_SPACE_TYPE`: [`space::RGB_FULL_G2084_NONE_P2020`] while
    /// the OS runs the output in HDR.
    pub color_space: u32,
    /// x, y.
    pub red_primary: [f32; 2],
    pub green_primary: [f32; 2],
    pub blue_primary: [f32; 2],
    pub white_point: [f32; 2],
    /// cd/m².
    pub min_luminance: f32,
    pub max_luminance: f32,
    pub max_full_frame_luminance: f32,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<OutputDesc1>() == 152);
#[cfg(target_pointer_width = "32")]
const _: () = assert!(size_of::<OutputDesc1>() == 144);

impl OutputDesc1 {
    /// [`device_name`](Self::device_name) up to its NUL.
    #[must_use]
    pub fn name(&self) -> String {
        let end = self.device_name.iter().position(|&c| c == 0).unwrap_or(32);
        String::from_utf16_lossy(&self.device_name[..end])
    }

    /// Whether the OS runs the output in HDR (PQ in BT.2020).
    #[must_use]
    pub const fn hdr(&self) -> bool {
        self.color_space == space::RGB_FULL_G2084_NONE_P2020
    }

    /// The output's colour space as H.273, where [`cicp`] knows it.
    #[must_use]
    pub const fn cicp(&self) -> Option<Cicp> {
        cicp(self.color_space)
    }

    /// Its primaries and white.
    #[must_use]
    pub fn chromaticities(&self) -> Chromaticities {
        let xy = |c: [f32; 2]| keinbonus::primaries::xy(f64::from(c[0]), f64::from(c[1]));
        Chromaticities {
            red: xy(self.red_primary),
            green: xy(self.green_primary),
            blue: xy(self.blue_primary),
            white: xy(self.white_point),
        }
    }

    /// The display as ST 2086 describes one: primaries, peak and black.
    #[must_use]
    pub fn mastering(&self) -> MasteringDisplay {
        MasteringDisplay {
            primaries: self.chromaticities(),
            max_luminance: f64::from(self.max_luminance),
            min_luminance: f64::from(self.min_luminance),
        }
    }
}

#[cfg(test)]
mod tests {
    use keinbonus::hdr::{ContentLight, MasteringDisplay};

    use super::*;

    #[test]
    fn swap_chain_spaces_describe_as_rgb() {
        assert_eq!(cicp(space::RGB_FULL_G22_NONE_P709), Some(Cicp::SRGB));
        let hdr10 = cicp(space::RGB_STUDIO_G2084_NONE_P2020).unwrap();
        assert_eq!((hdr10.transfer, hdr10.full_range), (T::Pq, false));
        assert_eq!(cicp(space::RGB_FULL_G22_NONE_P2020), None);
        assert_eq!(cicp(space::RGB_STUDIO_G24_NONE_P709), None);
        assert_eq!(cicp(space::CUSTOM), None);
    }

    #[test]
    fn hdr10_metadata_codes_as_dxgi_documents_it() {
        // Microsoft's example: a DCI-P3 D65 mastering display of
        // 1000 / 0.001 cd/m², content up to 2000, frames up to 500.
        let m = Hdr10 {
            mastering: MasteringDisplay {
                primaries: P::Smpte432.chromaticities().unwrap(),
                max_luminance: 1000.0,
                min_luminance: 0.001,
            },
            content: ContentLight {
                max_cll: 2000,
                max_fall: 500,
            },
        };
        let d = HdrMetadataHdr10::from(&m);
        assert_eq!(d.red_primary, [34_000, 16_000]);
        assert_eq!(d.green_primary, [13_250, 34_500]);
        assert_eq!(d.blue_primary, [7_500, 3_000]);
        assert_eq!(d.white_point, [15_635, 16_450]);
        assert_eq!(
            (d.max_mastering_luminance, d.min_mastering_luminance),
            (1000, 10)
        );
        assert_eq!(
            (d.max_content_light_level, d.max_frame_average_light_level),
            (2000, 500)
        );
    }

    #[test]
    fn an_hdr_outputs_description_decodes() {
        let mut name = [0u16; 32];
        for (slot, c) in name.iter_mut().zip("\\\\.\\DISPLAY1".encode_utf16()) {
            *slot = c;
        }
        let desc = OutputDesc1 {
            device_name: name,
            bits_per_color: 10,
            color_space: space::RGB_FULL_G2084_NONE_P2020,
            red_primary: [0.68, 0.32],
            green_primary: [0.265, 0.69],
            blue_primary: [0.15, 0.06],
            white_point: [0.3127, 0.329],
            min_luminance: 0.05,
            max_luminance: 1015.0,
            max_full_frame_luminance: 600.0,
            ..OutputDesc1::default()
        };
        assert_eq!(desc.name(), "\\\\.\\DISPLAY1");
        assert!(desc.hdr());
        assert_eq!(desc.cicp().map(|c| c.transfer), Some(T::Pq));
        let m = desc.mastering();
        assert_eq!(m.max_luminance, 1015.0);
        assert!((m.primaries.red.x - 0.68).abs() < 1e-6);
        assert!(!OutputDesc1::default().hdr());
    }
}
