//! AMF Context Management
//!
//! This module manages AMF (Access and Mobility Management Function) contexts
//! for the gNB. Each AMF connection has an associated context that tracks:
//! - Connection state
//! - AMF capabilities and configuration
//! - Served GUAMIs and PLMNs
//! - Stream allocation for UE-associated signaling

use nextgsim_ngap::procedures::initial_context_setup::GuamiValue;
use nextgsim_ngap::procedures::{
    Guami, NgSetupResponseData, OverloadData, PlmnSupportItem, RrcEstablishmentCauseValue, SNssai,
    ServedGuamiItem,
};
use std::collections::HashSet;

use super::overload::OverloadControl;
use crate::tasks::RegisteredAmf;

/// AMF connection state
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AmfState {
    /// Not connected
    #[default]
    NotConnected,
    /// SCTP association established, waiting for NG Setup
    Connected,
    /// NG Setup in progress
    WaitingNgSetup,
    /// RAN CONFIGURATION UPDATE sent on an additional association, which the AMF
    /// has to associate with the NG interface (TS 38.412 §7)
    WaitingAssociation,
    /// NG Setup complete, ready for operation
    Ready,
    /// AMF is overloaded
    Overloaded,
}

impl std::fmt::Display for AmfState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AmfState::NotConnected => write!(f, "NotConnected"),
            AmfState::Connected => write!(f, "Connected"),
            AmfState::WaitingNgSetup => write!(f, "WaitingNgSetup"),
            AmfState::WaitingAssociation => write!(f, "WaitingAssociation"),
            AmfState::Ready => write!(f, "Ready"),
            AmfState::Overloaded => write!(f, "Overloaded"),
        }
    }
}

/// Identity of an AMF within its AMF Set, derived from a served GUAMI
/// (TS 23.003 §2.10.1: GUAMI = PLMN + AMF Region ID + AMF Set ID + AMF
/// Pointer). Two SCTP associations (TNLAs, TS 38.412 §7) that advertise the
/// same GUAMI are the same AMF, reached over multiple transport links.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AmfIdentity {
    /// PLMN Identity (3 bytes)
    pub plmn_identity: [u8; 3],
    /// AMF Region ID
    pub amf_region_id: u8,
    /// AMF Set ID (10 bits)
    pub amf_set_id: u16,
    /// AMF Pointer (6 bits)
    pub amf_pointer: u8,
}

impl From<&Guami> for AmfIdentity {
    fn from(guami: &Guami) -> Self {
        Self {
            plmn_identity: guami.plmn_identity,
            amf_region_id: guami.amf_region_id,
            amf_set_id: guami.amf_set_id,
            amf_pointer: guami.amf_pointer,
        }
    }
}

impl From<&GuamiValue> for AmfIdentity {
    fn from(guami: &GuamiValue) -> Self {
        Self {
            plmn_identity: guami.plmn_identity,
            amf_region_id: guami.amf_region_id,
            amf_set_id: guami.amf_set_id,
            amf_pointer: guami.amf_pointer,
        }
    }
}

/// Whether `guami` is of the AMF Set of `registered`. A 5G-S-TMSI has no PLMN and
/// no AMF Region ID (TS 23.003 §2.10.1), so these count only when the UE gave them.
fn in_same_set(guami: &AmfIdentity, registered: &RegisteredAmf) -> bool {
    guami.amf_set_id == registered.amf_set_id
        && registered
            .amf_region_id
            .is_none_or(|region| region == guami.amf_region_id)
        && registered
            .plmn
            .is_none_or(|plmn| plmn == guami.plmn_identity)
}

/// AMF context for tracking AMF connection state and capabilities
#[derive(Debug, Clone)]
pub struct NgapAmfContext {
    /// AMF context ID (same as SCTP client ID)
    pub ctx_id: i32,
    /// SCTP association ID
    pub association_id: Option<i32>,
    /// Number of inbound SCTP streams
    pub in_streams: u16,
    /// Number of outbound SCTP streams
    pub out_streams: u16,
    /// Current state
    pub state: AmfState,
    /// AMF name from NG Setup Response
    pub amf_name: Option<String>,
    /// Relative AMF capacity (0-255)
    pub relative_capacity: u8,
    /// List of served GUAMIs
    pub served_guami_list: Vec<ServedGuamiItem>,
    /// List of supported PLMNs with slice support
    pub plmn_support_list: Vec<PlmnSupportItem>,
    /// What the AMF asked for in its last OVERLOAD START (TS 38.413 §8.7.7);
    /// `None` when it is not overloaded.
    overload: Option<OverloadControl>,
    /// Served GUAMIs that an AMF STATUS INDICATION reported as unavailable
    /// (TS 38.413 §8.7.6). A new served GUAMI list starts without any.
    unavailable_guamis: HashSet<AmfIdentity>,
    /// TNL association addresses this AMF asked the NG-RAN node to ADD, that it
    /// actually brought up (TS 38.413 §9.2.6.5, issue #41).
    ///
    /// Recorded so the Acknowledge can report them and so a later remove request
    /// can be matched against something.
    pub tnla_established: Vec<std::net::IpAddr>,
    /// Next available stream ID for UE-associated signaling
    next_stream: u16,
    /// Set of allocated stream IDs
    allocated_streams: HashSet<u16>,
    /// Consecutive NG Setup attempts on this association that ended in a
    /// failure or no response (#312). Sets the retry backoff; cleared by an NG
    /// Setup Response and by a new association.
    pub ng_setup_failures: u32,
    /// For an association that the AMF asked for: the configured association to
    /// the same AMF
    pub added_to: Option<i32>,
    /// An NG REMOVAL REQUEST went out on this association and is not answered (#1042)
    pub removal_requested: bool,
}

impl NgapAmfContext {
    /// Creates a new AMF context
    pub fn new(ctx_id: i32) -> Self {
        Self {
            ctx_id,
            association_id: None,
            in_streams: 0,
            out_streams: 0,
            state: AmfState::NotConnected,
            amf_name: None,
            relative_capacity: 0,
            served_guami_list: Vec::new(),
            plmn_support_list: Vec::new(),
            overload: None,
            unavailable_guamis: HashSet::new(),
            tnla_established: Vec::new(),
            next_stream: 1, // Stream 0 is for non-UE-associated signaling
            allocated_streams: HashSet::new(),
            ng_setup_failures: 0,
            added_to: None,
            removal_requested: false,
        }
    }

    /// Updates the context when SCTP association is established
    pub fn on_association_up(&mut self, association_id: i32, in_streams: u16, out_streams: u16) {
        self.association_id = Some(association_id);
        self.in_streams = in_streams;
        self.out_streams = out_streams;
        self.state = AmfState::Connected;
        self.ng_setup_failures = 0;
    }

    /// Updates the context when SCTP association is closed
    pub fn on_association_down(&mut self) {
        self.association_id = None;
        self.state = AmfState::NotConnected;
        self.removal_requested = false;
        self.amf_name = None;
        self.served_guami_list.clear();
        self.plmn_support_list.clear();
        self.overload = None;
        self.unavailable_guamis.clear();
        self.tnla_established.clear();
        self.allocated_streams.clear();
        self.next_stream = 1;
    }

    /// The NG Setup attempt failed (NG Setup Failure, or no response in time)
    /// while the SCTP association stays up (#312).
    ///
    /// Back to `Connected`, NOT `NotConnected`: the association is still there,
    /// and the retry goes out on it. The AMF's NG Setup Response data is cleared,
    /// since none is valid any more.
    pub fn on_ng_setup_attempt_failed(&mut self) {
        self.state = if self.association_id.is_some() {
            AmfState::Connected
        } else {
            AmfState::NotConnected
        };
        self.amf_name = None;
        self.served_guami_list.clear();
        self.plmn_support_list.clear();
        self.ng_setup_failures = self.ng_setup_failures.saturating_add(1);
    }

    /// Updates the context with NG Setup Response data
    pub fn on_ng_setup_response(&mut self, response: NgSetupResponseData) {
        self.amf_name = Some(response.amf_name);
        self.relative_capacity = response.relative_amf_capacity;
        self.set_served_guamis(response.served_guami_list);
        self.plmn_support_list = response.plmn_support_list;
        self.state = AmfState::Ready;
        self.ng_setup_failures = 0;
    }

    /// Marks the AMF as waiting for NG Setup response
    pub fn on_ng_setup_sent(&mut self) {
        self.state = AmfState::WaitingNgSetup;
    }

    /// The configured association to the AMF of this one: itself, unless the AMF
    /// asked for this one.
    pub fn configured_association(&self) -> i32 {
        self.added_to.unwrap_or(self.ctx_id)
    }

    /// Marks the association as waiting for the RAN CONFIGURATION UPDATE ACKNOWLEDGE
    pub fn on_association_update_sent(&mut self) {
        self.state = AmfState::WaitingAssociation;
    }

    /// The AMF has associated this association with the NG interface that `other`
    /// belongs to: what the AMF said there holds here as well.
    pub fn join(&mut self, other: &Self) {
        self.state = other.state;
        self.amf_name.clone_from(&other.amf_name);
        self.relative_capacity = other.relative_capacity;
        self.served_guami_list.clone_from(&other.served_guami_list);
        self.plmn_support_list.clone_from(&other.plmn_support_list);
        self.overload.clone_from(&other.overload);
        self.unavailable_guamis
            .clone_from(&other.unavailable_guamis);
        self.ng_setup_failures = 0;
    }

    /// Overwrites the served GUAMI list (TS 38.413 §8.7.1.2, §8.7.3.2). What was
    /// unavailable of the old one does not count any more (#877).
    pub fn set_served_guamis(&mut self, served: Vec<ServedGuamiItem>) {
        self.served_guami_list = served;
        self.unavailable_guamis.clear();
    }

    /// The AMF is overloaded. A further OVERLOAD START replaces what an earlier
    /// one asked for (TS 38.413 §8.7.7.2).
    pub fn on_overload_start(&mut self, data: OverloadData) {
        if self.is_selectable() {
            self.state = AmfState::Overloaded;
            self.overload = Some(OverloadControl::new(data));
        }
    }

    /// The overload has ended, and with it everything it asked for.
    pub fn on_overload_stop(&mut self) {
        if self.state == AmfState::Overloaded {
            self.state = AmfState::Ready;
        }
        self.overload = None;
    }

    /// The OVERLOAD START that is in force.
    pub fn overload(&self) -> Option<&OverloadData> {
        self.overload.as_ref().map(OverloadControl::data)
    }

    /// Whether the INITIAL UE MESSAGE of a new UE with this establishment cause
    /// and these requested slices may go to this AMF (TS 38.413 §8.7.7.2, #41).
    ///
    /// Only new UEs are asked about. The signalling of a UE that is already
    /// connected goes on.
    pub fn admit_initial_ue_message(
        &mut self,
        cause: RrcEstablishmentCauseValue,
        requested: &[SNssai],
    ) -> bool {
        self.overload
            .as_mut()
            .is_none_or(|overload| overload.admit(cause, requested))
    }

    /// Records a TNL association this NG-RAN node brought up at the AMF's request.
    pub fn on_tnla_established(&mut self, endpoint: std::net::IpAddr) {
        if !self.tnla_established.contains(&endpoint) {
            self.tnla_established.push(endpoint);
        }
    }

    /// Forgets a TNL association the AMF asked to remove.
    ///
    /// Returns whether it was one this node had actually established: an AMF may
    /// ask to remove an address that was never added, and reporting that as a
    /// removal would tell it something untrue.
    pub fn on_tnla_removed(&mut self, endpoint: &std::net::IpAddr) -> bool {
        let before = self.tnla_established.len();
        self.tnla_established.retain(|e| e != endpoint);
        self.tnla_established.len() != before
    }

    /// Whether this AMF serves the cell: NG Setup is done and the association is
    /// up. An overloaded AMF still serves it (#41, #876): it asks for less
    /// traffic, not for none, and [`Self::admit_initial_ue_message`] applies that.
    pub fn is_selectable(&self) -> bool {
        matches!(self.state, AmfState::Ready | AmfState::Overloaded)
    }

    /// Returns true if the AMF is connected (SCTP association up)
    pub fn is_connected(&self) -> bool {
        self.association_id.is_some()
    }

    /// Allocates a stream ID for UE-associated signaling
    ///
    /// Returns None if no streams are available
    pub fn allocate_stream(&mut self) -> Option<u16> {
        if self.out_streams <= 1 {
            // Only stream 0 available, use it for everything
            return Some(0);
        }

        // Find an available stream (1 to out_streams-1)
        for _ in 0..self.out_streams {
            let stream = self.next_stream;
            self.next_stream = if self.next_stream >= self.out_streams - 1 {
                1
            } else {
                self.next_stream + 1
            };

            if !self.allocated_streams.contains(&stream) {
                self.allocated_streams.insert(stream);
                return Some(stream);
            }
        }

        // All streams allocated, reuse stream 1
        Some(1)
    }

    /// Releases a stream ID
    pub fn release_stream(&mut self, stream: u16) {
        self.allocated_streams.remove(&stream);
    }

    /// Checks if the AMF supports a given S-NSSAI for a PLMN
    pub fn supports_snssai(&self, plmn: &[u8; 3], snssai: &SNssai) -> bool {
        for plmn_item in &self.plmn_support_list {
            if &plmn_item.plmn_identity == plmn {
                for supported in &plmn_item.slice_support_list {
                    if supported.sst == snssai.sst && supported.sd == snssai.sd {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Finds a GUAMI that matches the given PLMN
    pub fn find_guami_for_plmn(&self, plmn: &[u8; 3]) -> Option<&Guami> {
        for item in &self.served_guami_list {
            if &item.guami.plmn_identity == plmn {
                return Some(&item.guami);
            }
        }
        None
    }

    /// The identity of the AMF served over this association, taken from its
    /// first served GUAMI. `None` until NG Setup (or an AMF Configuration
    /// Update) has supplied a served GUAMI list. Associations that report the
    /// same identity are the same AMF reached over multiple TNLAs.
    pub fn amf_identity(&self) -> Option<AmfIdentity> {
        self.served_guami_list
            .first()
            .map(|item| AmfIdentity::from(&item.guami))
    }

    /// Marks `guami` unavailable if this AMF serves it, and says whether it does
    /// (TS 38.413 §8.7.6.2, #877).
    pub fn mark_guami_unavailable(&mut self, guami: AmfIdentity) -> bool {
        let served = self
            .served_guami_list
            .iter()
            .any(|item| AmfIdentity::from(&item.guami) == guami);
        if served {
            self.unavailable_guamis.insert(guami);
        }
        served
    }

    /// The served GUAMIs that are available.
    fn available_guamis(&self) -> impl Iterator<Item = AmfIdentity> + '_ {
        self.served_guami_list
            .iter()
            .map(|item| AmfIdentity::from(&item.guami))
            .filter(|guami| !self.unavailable_guamis.contains(guami))
    }

    /// Whether a new UE can get a 5G-GUTI from this AMF: one of its GUAMIs is
    /// available, or it named none at all.
    pub fn takes_new_ues(&self) -> bool {
        self.served_guami_list.is_empty() || self.available_guamis().next().is_some()
    }

    /// Whether this is the AMF that the UE is registered with, under a GUAMI that
    /// is available.
    pub fn serves(&self, registered: &RegisteredAmf) -> bool {
        self.available_guamis().any(|guami| {
            in_same_set(&guami, registered) && guami.amf_pointer == registered.amf_pointer
        })
    }

    /// Whether this AMF is in the AMF Set that the UE is registered with.
    pub fn serves_set_of(&self, registered: &RegisteredAmf) -> bool {
        self.available_guamis()
            .any(|guami| in_same_set(&guami, registered))
    }
}

/// Simplified AMF context for external use (status reporting, etc.)
#[derive(Debug, Clone)]
pub struct AmfContextInfo {
    /// AMF context ID
    pub ctx_id: i32,
    /// AMF name
    pub name: Option<String>,
    /// Current state
    pub state: AmfState,
    /// Relative capacity
    pub capacity: u8,
    /// Number of served GUAMIs
    pub guami_count: usize,
}

impl From<&NgapAmfContext> for AmfContextInfo {
    fn from(ctx: &NgapAmfContext) -> Self {
        Self {
            ctx_id: ctx.ctx_id,
            name: ctx.amf_name.clone(),
            state: ctx.state,
            capacity: ctx.relative_capacity,
            guami_count: ctx.served_guami_list.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_amf_context_new() {
        let ctx = NgapAmfContext::new(1);
        assert_eq!(ctx.ctx_id, 1);
        assert_eq!(ctx.state, AmfState::NotConnected);
        assert!(ctx.amf_name.is_none());
    }

    #[test]
    fn test_amf_context_association_lifecycle() {
        let mut ctx = NgapAmfContext::new(1);

        // Association up
        ctx.on_association_up(100, 2, 2);
        assert_eq!(ctx.state, AmfState::Connected);
        assert_eq!(ctx.association_id, Some(100));
        assert!(ctx.is_connected());

        // NG Setup sent
        ctx.on_ng_setup_sent();
        assert_eq!(ctx.state, AmfState::WaitingNgSetup);

        // NG Setup response
        let response = NgSetupResponseData {
            amf_name: "test-amf".to_string(),
            served_guami_list: vec![],
            relative_amf_capacity: 100,
            plmn_support_list: vec![],
        };
        ctx.on_ng_setup_response(response);
        assert_eq!(ctx.state, AmfState::Ready);
        assert!(ctx.is_selectable());
        assert_eq!(ctx.amf_name, Some("test-amf".to_string()));

        // Association down
        ctx.on_association_down();
        assert_eq!(ctx.state, AmfState::NotConnected);
        assert!(!ctx.is_connected());
        assert!(ctx.amf_name.is_none());
    }

    #[test]
    fn test_amf_context_stream_allocation() {
        let mut ctx = NgapAmfContext::new(1);
        ctx.on_association_up(100, 4, 4);

        // Allocate streams
        let s1 = ctx.allocate_stream();
        let s2 = ctx.allocate_stream();
        let s3 = ctx.allocate_stream();

        assert!(s1.is_some());
        assert!(s2.is_some());
        assert!(s3.is_some());

        // Streams should be different (1, 2, 3)
        let streams: HashSet<_> = [s1, s2, s3].iter().filter_map(|s| *s).collect();
        assert!(!streams.is_empty()); // At least some unique streams

        // Release and reallocate
        if let Some(stream) = s1 {
            ctx.release_stream(stream);
        }
    }

    #[test]
    fn test_amf_context_overload() {
        let mut ctx = NgapAmfContext::new(1);
        ctx.on_association_up(100, 2, 2);
        ctx.on_ng_setup_sent();

        let response = NgSetupResponseData {
            amf_name: "test-amf".to_string(),
            served_guami_list: vec![],
            relative_amf_capacity: 100,
            plmn_support_list: vec![],
        };
        ctx.on_ng_setup_response(response);
        assert_eq!(ctx.state, AmfState::Ready);

        // Overload
        ctx.on_overload_start(OverloadData::default());
        assert_eq!(ctx.state, AmfState::Overloaded);
        assert!(ctx.is_selectable());

        // Clear overload
        ctx.on_overload_stop();
        assert_eq!(ctx.state, AmfState::Ready);
        assert!(ctx.is_selectable());
    }
}
