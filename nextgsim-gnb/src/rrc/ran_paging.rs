//! RAN paging: what waits here for UEs in RRC_INACTIVE (TS 38.300 §9.2.2.1).
//!
//! The AMF and the UPF take a suspended UE for a connected one, so its downlink comes to
//! this gNB, which pages the UE by its I-RNTI. Signalling waits in the RRC task, user data
//! in the RLS task, until the UE has resumed.
//!
//! The RAN notification area is this one cell, so there is no Xn paging.
//!
//! **When the page is on the air.** A paging frame follows from the UE's 5G-S-TMSI
//! (TS 38.304 §7.1), which a gNB learns from the Core Network Assistance Information for
//! RRC INACTIVE (TS 38.413 §9.3.1.15). NGAP does not read that IE yet, so the paging frame is
//! not known here, and the page is repeated through the whole paging cycle, close enough
//! together that every UE of the cell's default cycle finds one in its paging window.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use nextgsim_common::{frame_clock, OctetString};
use nextgsim_rls::RrcChannel;
use tokio::task::JoinHandle;
use tracing::debug;

use crate::tasks::{RlsMessage, RrcMessage, TaskHandle};

/// Signalling messages that wait for one UE at most.
pub(super) const HELD_LIMIT: usize = 16;

/// Paging cycles a UE is paged for.
const PAGED_CYCLES: u32 = 3;

/// Pages in one cycle. The UE's paging window is an eighth of the cycle.
const PAGES_PER_CYCLE: u32 = 16;

/// Time for the RRCResumeRequest of a UE that heard the last page.
const ANSWER_TIME: Duration = Duration::from_secs(1);

/// The time between two pages, and how many there are, for a cycle of `cycle_frames`.
fn page_times(cycle_frames: u16) -> (Duration, u32) {
    let cycle = Duration::from_millis(u64::from(cycle_frames) * frame_clock::RADIO_FRAME_MS);
    (cycle / PAGES_PER_CYCLE, PAGED_CYCLES * PAGES_PER_CYCLE)
}

/// A page that is repeated until it is dropped.
struct Page {
    broadcasts: JoinHandle<()>,
    /// When the UE counts as not reachable.
    until: Instant,
}

impl Drop for Page {
    fn drop(&mut self) {
        self.broadcasts.abort();
    }
}

#[derive(Default)]
struct WaitingUe {
    held: Vec<RrcMessage>,
    page: Option<Page>,
    /// The UE did not answer, and NGAP was asked for its release.
    not_reachable: bool,
}

/// The UEs in RRC_INACTIVE that something waits for, by the id of their connection.
#[derive(Default)]
pub(super) struct RanPaging {
    ues: HashMap<i32, WaitingUe>,
}

impl RanPaging {
    /// Keeps `msg` until the UE has resumed. Gives it back when too much waits already or
    /// the UE is not reachable.
    pub(super) fn hold(&mut self, ue_id: i32, msg: RrcMessage) -> Result<(), RrcMessage> {
        let ue = self.ues.entry(ue_id).or_default();
        if ue.not_reachable || ue.held.len() >= HELD_LIMIT {
            return Err(msg);
        }
        ue.held.push(msg);
        Ok(())
    }

    /// Whether the UE has not been paged for what waits.
    pub(super) fn is_page_due(&self, ue_id: i32) -> bool {
        self.ues
            .get(&ue_id)
            .is_none_or(|ue| ue.page.is_none() && !ue.not_reachable)
    }

    /// Broadcasts `pdu`, the encoded Paging message, for some cycles of `cycle_frames`
    /// radio frames.
    pub(super) fn page(
        &mut self,
        ue_id: i32,
        pdu: Vec<u8>,
        cycle_frames: u16,
        rls_tx: TaskHandle<RlsMessage>,
    ) {
        let (period, pages) = page_times(cycle_frames);
        let broadcasts = tokio::spawn(async move {
            let mut next = tokio::time::interval(period);
            for _ in 0..pages {
                next.tick().await;
                let msg = RlsMessage::BroadcastRrc {
                    rrc_channel: RrcChannel::Pcch,
                    pdu_id: 0,
                    data: OctetString::from_slice(&pdu),
                };
                if rls_tx.send(msg).await.is_err() {
                    debug!("The RLS task has ended, and the RAN paging with it");
                    return;
                }
            }
        });
        self.ues.entry(ue_id).or_default().page = Some(Page {
            broadcasts,
            until: Instant::now() + period * pages + ANSWER_TIME,
        });
    }

    /// The UE resumes: the page ends, and what waits goes on waiting.
    pub(super) fn answered(&mut self, ue_id: i32) {
        if let Some(ue) = self.ues.get_mut(&ue_id) {
            ue.page = None;
        }
    }

    /// Forgets the UE and returns what waited, in the order it came.
    pub(super) fn take(&mut self, ue_id: i32) -> Vec<RrcMessage> {
        self.ues
            .remove(&ue_id)
            .map(|mut ue| std::mem::take(&mut ue.held))
            .unwrap_or_default()
    }

    /// The UEs that have not answered their page by `now`, and what waited for each.
    pub(super) fn take_unanswered(&mut self, now: Instant) -> Vec<(i32, Vec<RrcMessage>)> {
        let mut unanswered = Vec::new();
        for (ue_id, ue) in &mut self.ues {
            if ue.page.as_ref().is_some_and(|page| page.until <= now) {
                ue.page = None;
                ue.not_reachable = true;
                unanswered.push((*ue_id, std::mem::take(&mut ue.held)));
            }
        }
        unanswered
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.ues.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wherever the paging frame of a UE is, a page falls in the window after it: 4 frames,
    /// or an eighth of the cycle if that is more.
    #[test]
    fn every_paging_window_of_a_cycle_has_a_page() {
        for cycle_frames in [32u16, 64, 128, 256] {
            let frames = |n: u16| Duration::from_millis(u64::from(n) * frame_clock::RADIO_FRAME_MS);
            let (period, pages) = page_times(cycle_frames);
            assert!(period * 2 <= frames((cycle_frames / 8).max(4)));
            assert_eq!(period * pages, frames(3 * cycle_frames));
        }
    }
}
