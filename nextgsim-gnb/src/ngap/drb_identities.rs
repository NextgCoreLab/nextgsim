//! The DRB identities of one UE (nextgsim #988).
//!
//! TS 38.331 §5.3.1.2: "the network is responsible for avoiding reuse of the COUNT
//! with the same RB identity and with the same key, e.g. due to [...] release and
//! establishment of new RBs", and "may e.g. use different RB identities for RB
//! establishments". A new DRB starts at COUNT 0, so a protected DRB does not get an
//! identity that another DRB had under the current K_gNB.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use nextgsim_gtp::qfi_drb::allocate_drbs;

/// The highest DRB identity in use: 29 DRBs (`maxDRB`, TS 38.331 §6.4), which also
/// have a logical channel identity of their own above the SRBs'.
const HIGHEST_DRB: u8 = 29;

/// How long a released DRB can still get a new key: its release waits while a change of
/// key runs, and the UE then takes the DRB to the new key first. Longer than any change
/// of key and handover of the RRC task takes.
const RELEASE_SETTLES: Duration = Duration::from_secs(60);

/// The DRB identities of one PDU session
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionDrbs {
    /// The default DRB
    pub default_drb: u8,
    /// The DRB of the GBR QoS flows, when the session has one
    pub gbr_drb: Option<u8>,
}

impl SessionDrbs {
    /// The identities, the default DRB first
    pub fn ids(self) -> impl Iterator<Item = u8> {
        std::iter::once(self.default_drb).chain(self.gbr_drb)
    }
}

/// See the module documentation
#[derive(Debug, Clone, Default)]
pub struct DrbIdentities {
    sessions: BTreeMap<u8, SessionDrbs>,
    /// The identities used with the current key, and when their DRB was released
    used: BTreeMap<u8, Option<Instant>>,
}

impl DrbIdentities {
    /// The identities of the DRBs of session `psi`.
    pub fn of_session(&self, psi: u8) -> Option<SessionDrbs> {
        self.sessions.get(&psi).copied()
    }

    /// Gives session `psi` a default DRB and, `with_gbr`, one for its GBR QoS flows,
    /// and keeps those it has. `protected`: the DRBs use the UE's keys.
    ///
    /// `None` when every identity is in use or was used with the current key. When there
    /// is one for the default DRB only, the GBR QoS flows go on that one.
    pub fn assign(&mut self, psi: u8, with_gbr: bool, protected: bool) -> Option<SessionDrbs> {
        let wanted = allocate_drbs(psi);
        let mut drbs = match self.of_session(psi) {
            Some(drbs) => drbs,
            None => SessionDrbs {
                default_drb: self.free(wanted.default_drb_id, None, protected)?,
                gbr_drb: None,
            },
        };
        if with_gbr && drbs.gbr_drb.is_none() {
            drbs.gbr_drb = self.free(wanted.gbr_drb_id, Some(drbs.default_drb), protected);
        }
        self.sessions.insert(psi, drbs);
        if protected {
            self.used_with_key(psi);
        }
        Some(drbs)
    }

    /// The DRBs of session `psi` use the UE's keys.
    pub fn used_with_key(&mut self, psi: u8) {
        for id in self.of_session(psi).into_iter().flat_map(SessionDrbs::ids) {
            self.used.insert(id, None);
        }
    }

    /// Session `psi` has ended. Returns the DRBs it had.
    pub fn release(&mut self, psi: u8, now: Instant) -> Option<SessionDrbs> {
        let drbs = self.sessions.remove(&psi)?;
        for id in drbs.ids() {
            if let Some(released) = self.used.get_mut(&id) {
                *released = Some(now);
            }
        }
        Some(drbs)
    }

    /// The UE has a new K_gNB: the identities released before it are free again.
    pub fn key_changed(&mut self, now: Instant) {
        self.used.retain(|_, released| {
            released.is_none_or(|at| now.saturating_duration_since(at) < RELEASE_SETTLES)
        });
    }

    /// `wanted` if it is free, else the highest free identity: the low ones are those
    /// that the other PDU sessions want.
    fn free(&self, wanted: u8, not: Option<u8>, protected: bool) -> Option<u8> {
        std::iter::once(wanted)
            .chain((1..=HIGHEST_DRB).rev())
            .filter(|id| (1..=HIGHEST_DRB).contains(id) && Some(*id) != not)
            .find(|id| {
                let in_use = self.sessions.values().any(|s| s.ids().any(|i| i == *id));
                let used_with_key = protected && self.used.contains_key(id);
                !(in_use || used_with_key)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_protected_drb_gets_no_identity_used_with_the_key_988() {
        let now = Instant::now();
        let mut ids = DrbIdentities::default();
        let first = ids.assign(1, true, true).expect("free");
        assert_eq!((first.default_drb, first.gbr_drb), (1, Some(17)));
        assert_eq!(ids.assign(1, true, true), Some(first), "kept");
        assert_eq!(ids.release(1, now), Some(first));
        assert_eq!(ids.release(1, now), None);

        let again = ids.assign(1, true, true).expect("free");
        assert_eq!((again.default_drb, again.gbr_drb), (29, Some(28)));

        // Without keys nothing is reused with a key.
        ids.release(1, now);
        let open = ids.assign(1, false, false).expect("free");
        assert_eq!((open.default_drb, open.gbr_drb), (1, None));
    }

    #[test]
    fn a_new_key_frees_the_identities_released_before_it_988() {
        let start = Instant::now();
        let mut ids = DrbIdentities::default();
        for psi in 1..=3 {
            ids.assign(psi, false, true).expect("free");
        }
        ids.release(1, start);
        ids.release(2, start + RELEASE_SETTLES);
        ids.key_changed(start + RELEASE_SETTLES);
        assert_eq!(ids.assign(1, false, true).map(|d| d.default_drb), Some(1));
        // Its release may have waited for the change: the UE took it to the new key.
        assert_ne!(ids.assign(2, false, true).map(|d| d.default_drb), Some(2));
        ids.release(3, start + RELEASE_SETTLES);
        assert_ne!(
            ids.assign(3, false, true).map(|d| d.default_drb),
            Some(3),
            "used with the new key too"
        );
    }

    #[test]
    fn every_identity_is_used_once_and_then_none_is_left_988() {
        let now = Instant::now();
        let mut ids = DrbIdentities::default();
        let mut seen = std::collections::BTreeSet::new();
        while let Some(drbs) = ids.assign(5, false, true) {
            assert!(seen.insert(drbs.default_drb), "used twice");
            ids.release(5, now);
        }
        assert_eq!(seen, (1..=HIGHEST_DRB).collect());
        assert!(ids.of_session(5).is_none());
        // One left: the GBR flows go on the default DRB.
        ids.key_changed(now + RELEASE_SETTLES);
        for psi in 100..128 {
            ids.assign(psi, false, true).expect("free");
        }
        let last = ids.assign(1, true, true).expect("one is left");
        assert_eq!(last.gbr_drb, None);
    }

    /// The identities that the numbering of the session wants can be beyond the highest.
    #[test]
    fn no_two_drbs_share_an_identity_or_a_logical_channel_988() {
        let mut ids = DrbIdentities::default();
        let mut seen = std::collections::BTreeSet::new();
        for psi in 1..=14 {
            for id in ids.assign(psi, true, true).expect("free").ids() {
                assert!(id <= HIGHEST_DRB && seen.insert(id), "DRB {id}");
            }
        }
    }
}
