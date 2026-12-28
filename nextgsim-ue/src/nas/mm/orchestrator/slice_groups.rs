//! Network Slice AS Groups (NSAG) that the network gives the UE (TS 24.501 §4.6.2.2 a1), TS
//! 23.501 §5.15.14, nextgcore #3716). The UE stores them and names them in its log. Cell
//! reselection and random access do not use them.

use super::{parse_nssai_entries, MmOrchestrator};
use tracing::{info, warn};

/// As many as a UE has to store.
const MAX_GROUPS: usize = 32;

/// An entry of the NSAG information IE (TS 24.501 §9.11.3.87).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceGroup {
    /// The NSAG ID.
    pub id: u8,
    /// SST and SD of each S-NSSAI.
    pub slices: Vec<(u8, Option<[u8; 3]>)>,
    /// 0 is the highest priority.
    pub priority: u8,
    /// The value of the TAI list in which the group is valid. `None`: in the whole network.
    pub tai_list: Option<Vec<u8>>,
}

/// What the UE holds.
#[derive(Debug, Default)]
pub(super) struct SliceGroups {
    /// `UeConfig::slice_groups`.
    pub(super) supported: bool,
    groups: Vec<SliceGroup>,
    /// The PLMN, with the NID of an SNPN, that gave them.
    network: ([u8; 3], Option<String>),
}

/// The groups in the value of an NSAG information IE. `None` when it is malformed.
fn parse(mut value: &[u8]) -> Option<Vec<SliceGroup>> {
    let mut groups = Vec::new();
    while let Some((&length, rest)) = value.split_first() {
        let (entry, next) = rest.split_at_checked(usize::from(length))?;
        value = next;
        let (&[id, length], rest) = entry.split_first_chunk()?;
        let (slices, rest) = rest.split_at_checked(usize::from(length))?;
        let (&priority, rest) = rest.split_first()?;
        let tai_list = match rest.split_first() {
            None => None,
            Some((&length, tais)) if tais.len() == usize::from(length) => Some(tais.to_vec()),
            Some(_) => return None,
        };
        let entries = parse_nssai_entries(slices);
        let read: usize = entries.iter().map(|e| e.raw.len()).sum();
        if entries.is_empty() || read != slices.len() {
            return None;
        }
        groups.push(SliceGroup {
            id,
            slices: entries.iter().map(|e| (e.sst, e.sd)).collect(),
            priority,
            tai_list,
        });
    }
    (!groups.is_empty()).then_some(groups)
}

impl MmOrchestrator {
    /// The slice groups of the current PLMN or SNPN.
    pub fn slice_groups(&self) -> &[SliceGroup] {
        let held = &self.slice_groups;
        let is_here = held.network == self.current_network();
        if is_here {
            &held.groups
        } else {
            &[]
        }
    }

    fn current_network(&self) -> ([u8; 3], Option<String>) {
        (self.selected_plmn_bcd(), self.identity.snpn_nid.clone())
    }

    /// Take over the NSAG information of a message, after its configured NSSAI. A new
    /// configured NSSAI without NSAG information deletes the groups.
    pub(super) fn update_slice_groups(&mut self, information: Option<&[u8]>, has_configured: bool) {
        if !self.slice_groups.supported {
            return;
        }
        let groups = match information.map(parse) {
            Some(Some(mut groups)) => {
                groups.truncate(MAX_GROUPS);
                let configured = parse_nssai_entries(self.configured_nssai().unwrap_or_default());
                let is_configured = |(sst, sd): &(u8, Option<[u8; 3]>)| {
                    configured.iter().any(|c| (c.sst, c.sd) == (*sst, *sd))
                };
                for group in &mut groups {
                    group.slices.retain(is_configured);
                }
                groups.retain(|group| !group.slices.is_empty());
                groups
            }
            Some(None) => {
                warn!("Malformed NSAG information: ignored");
                return;
            }
            None if has_configured => Vec::new(),
            None => return,
        };
        if !(groups.is_empty() && self.slice_groups().is_empty()) {
            let named: Vec<String> = groups.iter().map(ToString::to_string).collect();
            info!("Slice groups (NSAG): [{}]", named.join(", "));
        }
        self.slice_groups.network = self.current_network();
        self.slice_groups.groups = groups;
    }
}

impl std::fmt::Display for SliceGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} with priority {} for", self.id, self.priority)?;
        for (sst, sd) in &self.slices {
            write!(f, " {sst}")?;
            if let Some([a, b, c]) = sd {
                write!(f, "-{a:02x}{b:02x}{c:02x}")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
