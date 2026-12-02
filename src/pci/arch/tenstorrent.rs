//! Tenstorrent cards.

/// Tenstorrent cards (tt-kmd's `/dev/tenstorrent/N`), shared with the raw
/// [`tt`](crate::tt) backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TtArch {
    Grayskull,
    Wormhole,
    Blackhole,
}

impl TtArch {
    pub(super) const fn from_device(device: u32) -> Option<Self> {
        Some(match device {
            0xFACA => Self::Grayskull,
            0x401E => Self::Wormhole,
            0xB140 => Self::Blackhole,
            _ => return None,
        })
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Grayskull => "Grayskull",
            Self::Wormhole => "Wormhole",
            Self::Blackhole => "Blackhole",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards_are_named_by_their_ids() {
        assert_eq!(TtArch::from_device(0xB140), Some(TtArch::Blackhole)); // p150a
        assert_eq!(TtArch::from_device(0x401E), Some(TtArch::Wormhole)); // n300
        assert_eq!(TtArch::from_device(0x0001), None);
    }
}
