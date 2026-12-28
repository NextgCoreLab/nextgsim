//! Paging in extended DRX in RRC_IDLE (TS 38.304 §7.4, nextgcore #3632).
//!
//! With a cycle of at most 1024 radio frames the UE has one paging frame in that cycle. With a
//! longer one it has its usual paging frames, but only in the Paging Time Window, which comes
//! once in each cycle.
//!
//! As in [`super::paging_occasion`] there is no clock here. A frame is counted from the start
//! of the GPS time (`nextgsim_common::frame_clock::current_frame`), so that its number holds
//! the SFN and the Hyper-SFN.

use super::paging_occasion::{
    paging_occasion, ue_id_from_s_tmsi, PagingCycleConfig, PagingOccasion, SFN_CYCLE,
};

/// The coded value of the longest cycle, 10485.76 s (TS 24.008 §10.5.5.32, N1 mode).
const LAST_CYCLE: u8 = 12;

/// The coded value of the longest Paging Time Window, 40.96 s.
const LAST_WINDOW: u8 = 31;

const HYPERFRAME: u64 = SFN_CYCLE as u64;

/// PTW_start is a multiple of this, and the length of the window too: 1.28 s.
const WINDOW_STEP: u64 = 128;

/// The extended DRX that the AMF gave the UE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtendedDrx {
    /// 2.56 s doubled so many times.
    cycle: u8,
    /// So many times 1.28 s, less one. Used with a cycle above 10.24 s only.
    window: Option<u8>,
}

impl ExtendedDrx {
    /// From the coded values, which are the same in the Extended DRX parameters IE (TS 24.008
    /// §10.5.5.32) and in the NR Paging eDRX Information IE (TS 38.413 §9.3.1.227).
    pub fn new(cycle: u8, window: Option<u8>) -> Self {
        Self {
            // "All other values shall be interpreted as 0000".
            cycle: if cycle > LAST_CYCLE { 0 } else { cycle },
            window: window.map(|window| window.min(LAST_WINDOW)),
        }
    }

    /// From the value of an Extended DRX parameters IE. The first octet has the Paging Time
    /// Window of other modes in its upper half, that of NR is in the second one.
    pub fn from_nas(value: &[u8]) -> Option<Self> {
        let cycle = value.first()? & 0x0F;
        Some(Self::new(cycle, value.get(1).copied()))
    }

    /// The value of the IE with which a UE asks for a cycle of `cycle_ms`. `None`: there is no
    /// such cycle.
    pub fn to_ask_for(cycle_ms: u32) -> Option<Vec<u8>> {
        let cycle = (0..=LAST_CYCLE).find(|cycle| 2_560 << cycle == cycle_ms)?;
        Some(vec![cycle])
    }

    /// The cycle, in radio frames.
    pub fn cycle_frames(self) -> u64 {
        256 << self.cycle
    }

    /// The Paging Time Window, in radio frames. `None`: the cycle has none, or the AMF did not
    /// say how long it is.
    pub fn window_frames(self) -> Option<u64> {
        let window = self.window.filter(|_| self.cycle_frames() > HYPERFRAME)?;
        Some(WINDOW_STEP * (u64::from(window) + 1))
    }

    /// How many frames before `frame` the last window began.
    fn since_window_start(self, s_tmsi: &[u8; 6], frame: u64) -> u64 {
        let cycle = self.cycle_frames();
        let hyperframes = cycle / HYPERFRAME;
        let id = ue_id_h(s_tmsi);
        // The Paging Hyperframe, and PTW_start in it.
        let start = id % hyperframes * HYPERFRAME + id / hyperframes % 8 * WINDOW_STEP;
        (frame % cycle + cycle - start) % cycle
    }
}

impl std::fmt::Display for ExtendedDrx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cycle {} ms", self.cycle_frames() * 10)?;
        match self.window_frames() {
            Some(frames) => write!(f, ", Paging Time Window {} ms", frames * 10),
            None => Ok(()),
        }
    }
}

/// `UE_ID_H`: the 13 most significant bits of the Hashed ID of the 5G-TMSI, which is the last
/// four octets of the 5G-S-TMSI. The Hashed ID is a CRC-32 with the generator polynomial of
/// ITU-T V.42, most significant bit first.
fn ue_id_h(s_tmsi: &[u8; 6]) -> u64 {
    let [_, _, tmsi @ ..] = *s_tmsi;
    let mut crc = !u32::from_be_bytes(tmsi);
    for _ in 0..32 {
        let carry = crc >> 31 != 0;
        crc = crc << 1 ^ if carry { 0x04C1_1DB7 } else { 0 };
    }
    u64::from(!crc >> 19)
}

/// When the network pages a UE, and the UE listens.
#[derive(Debug, Clone, Copy)]
pub struct PagingFrames {
    s_tmsi: [u8; 6],
    occasion: PagingOccasion,
    /// Extended DRX with a Paging Time Window.
    windowed: Option<ExtendedDrx>,
}

impl PagingFrames {
    /// `cycle` is the one without extended DRX, which a UE also has in the Paging Time Window.
    pub fn new(
        s_tmsi: [u8; 6],
        cycle: &PagingCycleConfig,
        extended_drx: Option<ExtendedDrx>,
    ) -> Self {
        let windowed = extended_drx.filter(|drx| drx.window_frames().is_some());
        // A long cycle without a window: the UE cannot know when to sleep, so it listens as
        // without extended DRX.
        let short = extended_drx.filter(|drx| drx.cycle_frames() <= HYPERFRAME);
        let occasion = match short {
            Some(drx) => {
                let ue_id = u16::from_be_bytes([s_tmsi[4], s_tmsi[5]]) % 4096;
                paging_occasion(ue_id, &PagingCycleConfig::extended(drx))
            }
            None => paging_occasion(ue_id_from_s_tmsi(&s_tmsi), cycle),
        };
        Self {
            s_tmsi,
            occasion,
            windowed,
        }
    }

    /// The paging occasion, of which only those in the Paging Time Window count.
    pub fn occasion(&self) -> PagingOccasion {
        self.occasion
    }

    fn is_in_window(&self, frame: u64) -> bool {
        self.windowed.is_none_or(|drx| {
            let since = drx.since_window_start(&self.s_tmsi, frame);
            drx.window_frames().is_some_and(|length| since < length)
        })
    }

    fn next_occasion(&self, frame: u64) -> u64 {
        let sfn = (frame % HYPERFRAME) as u16;
        let next = self.occasion.next_paging_frame_at_or_after(sfn);
        frame + u64::from((next + SFN_CYCLE - sfn) % SFN_CYCLE)
    }

    /// The first paging frame at or after `frame`. `None`: the window is shorter than the DRX
    /// cycle and has no paging frame.
    pub fn next_at_or_after(&self, frame: u64) -> Option<u64> {
        let next = self.next_occasion(frame);
        if self.is_in_window(next) {
            return Some(next);
        }
        let drx = self.windowed?;
        let start = frame + drx.cycle_frames() - drx.since_window_start(&self.s_tmsi, frame);
        Some(self.next_occasion(start)).filter(|next| self.is_in_window(*next))
    }

    /// Whether `frame` is a paging frame, or at most `tolerance` frames after one.
    pub fn is_near(&self, frame: u64, tolerance: u16) -> bool {
        (0..=u64::from(tolerance.min(self.occasion.t() - 1)))
            .filter_map(|back| frame.checked_sub(back))
            .any(|frame| {
                self.occasion.is_paging_frame((frame % HYPERFRAME) as u16)
                    && self.is_in_window(frame)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 5G-TMSI 0x12341234: its Hashed ID is 0x259DD322 (computed with another program), so
    /// that `UE_ID_H` is 1203.
    const S_TMSI: [u8; 6] = [0x00, 0x41, 0x12, 0x34, 0x12, 0x34];

    fn cycle(frames: u16) -> PagingCycleConfig {
        PagingCycleConfig::with_default_spreading(frames).expect("a cycle")
    }

    fn frames(t: u16, drx: ExtendedDrx) -> PagingFrames {
        PagingFrames::new(S_TMSI, &cycle(t), Some(drx))
    }

    #[test]
    fn the_hashed_id_3632() {
        assert_eq!(ue_id_h(&S_TMSI), 0x259D_D322 >> 19);
        assert_eq!(ue_id_h(&S_TMSI), 1203);
        // The AMF Set ID and the AMF Pointer have no part in it.
        assert_eq!(ue_id_h(&[0xFF, 0xFF, 0x12, 0x34, 0x12, 0x34]), 1203);
    }

    #[test]
    fn the_octets_of_the_ie_3632() {
        let of = |value: &[u8]| {
            let drx = ExtendedDrx::from_nas(value)?;
            Some((drx.cycle_frames(), drx.window_frames()))
        };
        assert_eq!(of(&[]), None);
        assert_eq!(of(&[0x00]), Some((256, None)));
        assert_eq!(of(&[0x02]), Some((1024, None)));
        // The window is for a longer cycle only.
        assert_eq!(of(&[0x02, 0x07]), Some((1024, None)));
        assert_eq!(of(&[0x05, 0x0F]), Some((8192, Some(2048))));
        // The upper half of the first octet is for other modes.
        assert_eq!(of(&[0xF3, 0x00]), Some((2048, Some(128))));
        assert_eq!(of(&[0x0C, 0x1F]), Some((1_048_576, Some(4096))));
        assert_eq!(of(&[0x0D]), Some((256, None)));
        assert_eq!(of(&[0x05]), Some((8192, None)));
    }

    #[test]
    fn what_a_ue_can_ask_for_3632() {
        assert_eq!(ExtendedDrx::to_ask_for(2_560), Some(vec![0x00]));
        assert_eq!(ExtendedDrx::to_ask_for(81_920), Some(vec![0x05]));
        assert_eq!(ExtendedDrx::to_ask_for(10_485_760), Some(vec![0x0C]));
        for wrong in [0, 1_280, 5_000, 20_971_520, u32::MAX] {
            assert_eq!(ExtendedDrx::to_ask_for(wrong), None, "{wrong}");
        }
    }

    /// `T` is the extended cycle: one paging frame in 1024.
    #[test]
    fn a_cycle_of_one_hyperframe_3632() {
        let paging = frames(32, ExtendedDrx::new(2, Some(0)));
        assert_eq!(paging.occasion().t(), 1024);
        // 5G-S-TMSI mod 4096 = 0x234, mod N = 0x234.
        assert_eq!(paging.next_at_or_after(0), Some(0x234));
        assert_eq!(paging.next_at_or_after(0x234), Some(0x234));
        assert_eq!(paging.next_at_or_after(0x235), Some(1024 + 0x234));
        assert!(paging.is_near(0x234, 0) && paging.is_near(0x238, 4));
        assert!(!paging.is_near(0x239, 4) && !paging.is_near(0x233, 4));
        // Each is a paging frame of the usual cycle too: a UE that listens as usual hears it.
        let usual = PagingFrames::new(S_TMSI, &cycle(32), None);
        assert!(usual.is_near(0x234, 0));
    }

    /// The cycle of 40.96 s has 4 hyperframes: PH = 1203 mod 4 = 3, and PTW_start =
    /// 128 * (300 mod 8) = 512.
    #[test]
    fn a_page_waits_for_the_window_3632() {
        const START: u64 = 3 * 1024 + 512;
        let paging = frames(128, ExtendedDrx::new(4, Some(1)));
        // The paging frame of each 128: 0x1234 mod 128 = 0x34.
        let first = START + 0x34;
        for epoch in [0, 4096 * 25_600] {
            for (at, next) in [
                (0, first),
                (START - 1, first),
                (first, first),
                (first + 1, first + 128),
                // The window ends after 256 frames.
                (first + 129, first + 4096),
            ] {
                assert_eq!(
                    paging.next_at_or_after(epoch + at),
                    Some(epoch + next),
                    "{at}"
                );
            }
            assert!(paging.is_near(epoch + first, 0));
            assert!(paging.is_near(epoch + first + 128 + 9, 9));
            assert!(!paging.is_near(epoch + first + 256, 16));
            assert!(!paging.is_near(epoch + first - 128, 16));
        }
    }

    /// A window can begin in one cycle and go on into the next.
    #[test]
    fn a_window_over_the_end_of_the_cycle_3632() {
        let paging = frames(128, ExtendedDrx::new(4, Some(7)));
        assert!(paging.is_near(0x34, 0), "3584 + 1024 - 4096 = 512 of it");
        assert!(paging.is_near(384 + 0x34, 0));
        assert!(!paging.is_near(512 + 0x34, 0));
    }

    #[test]
    fn a_window_without_a_paging_frame_3632() {
        // PTW_start = 1536 + 2 * 1024 mod 256 = 0, and the paging frame is 0x34 of 256.
        let of = |tmsi: u32| {
            let [a, b, c, d] = tmsi.to_be_bytes();
            let drx = ExtendedDrx::new(4, Some(0));
            PagingFrames::new([0, 0, a, b, c, d], &cycle(256), Some(drx))
        };
        let with = |wanted: bool| {
            (0..1000)
                .map(of)
                .find(|paging| paging.next_at_or_after(0).is_some() == wanted)
                .expect("one of 1000")
        };
        let without = with(false);
        assert!((0..8192).all(|frame| !without.is_near(frame, 0)));
        let one = with(true);
        assert_eq!((0..8192).filter(|frame| one.is_near(*frame, 0)).count(), 2);
    }

    #[test]
    fn as_without_extended_drx_3632() {
        let usual = PagingFrames::new(S_TMSI, &cycle(128), None);
        // The AMF did not say how long the window is.
        let unknown = frames(128, ExtendedDrx::new(5, None));
        for frame in 0..8192 {
            let next = usual.next_at_or_after(frame);
            assert_eq!(next, unknown.next_at_or_after(frame));
            assert!(next.is_some_and(|next| next - frame < 128 && next % 128 == 0x34));
        }
    }
}
