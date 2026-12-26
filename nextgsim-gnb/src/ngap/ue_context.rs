//! UE Context Management for NGAP
//!
//! This module manages UE contexts within the NGAP task. Each UE has an associated
//! context that tracks:
//! - NGAP IDs (RAN UE NGAP ID and AMF UE NGAP ID)
//! - Associated AMF
//! - PDU sessions
//! - UE state

use std::collections::HashMap;

use crate::ngap::location_reporting::LocationReporting;
use crate::ngap::up_security::DrbSecurityDecision;
use crate::rrc::transaction::RrcTransactionAllocator;
use crate::tasks::QosFlow;
use nextgsim_ngap::procedures::initial_context_setup::{
    UeAggregateMaxBitRate, UeSecurityCapabilitiesValue,
};
use nextgsim_ngap::procedures::transfer::UpSecurityPolicy;
use nextgsim_rrc::procedures::rrc_reconfiguration::DrbSpec;

/// UE state within NGAP
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UeState {
    /// Initial state, waiting for Initial Context Setup
    #[default]
    Initial,
    /// Initial Context Setup in progress
    InitialContextSetup,
    /// UE context is established and active
    Active,
    /// UE context release in progress
    Releasing,
}

impl std::fmt::Display for UeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UeState::Initial => write!(f, "Initial"),
            UeState::InitialContextSetup => write!(f, "InitialContextSetup"),
            UeState::Active => write!(f, "Active"),
            UeState::Releasing => write!(f, "Releasing"),
        }
    }
}

/// PDU session information within NGAP UE context, including the user-plane
/// security the gNB applies to its DRB
#[derive(Debug, Clone)]
pub struct NgapPduSession {
    /// PDU Session ID (1-15)
    pub psi: u8,
    /// The user-plane security policy in force for this session's DRB
    /// (TS 38.413 §9.3.1.27, issue #32).
    ///
    /// The *effective* policy: the SMF's `SecurityIndication` when it sent one, and
    /// [`UpSecurityPolicy::locally_configured_default`] when it did not. Resolved
    /// once here rather than at each reader, because a reader that forgot the
    /// fallback would treat a session the SMF said nothing about as unprotected.
    pub up_security_policy: UpSecurityPolicy,
    /// What the gNB actually applies to the DRB, after the negotiated algorithms
    /// and this build's capability. Not derivable from `up_security_policy` alone —
    /// a `preferred` policy with NEA0 selected protects nothing.
    pub up_security: DrbSecurityDecision,
    /// The QFI of the session's default QoS flow, which an uplink packet without an
    /// SDAP header is sent on: the first flow of the setup, for as long as the
    /// session has it (#869)
    pub qfi: Option<u8>,
    /// Every QoS flow admitted on the session, the default one included (#952, #953)
    pub qos_flows: Vec<QosFlow>,
    /// Uplink TEID (gNB -> UPF)
    pub uplink_teid: u32,
    /// Downlink TEID (UPF -> gNB)
    pub downlink_teid: u32,
    /// UPF transport layer address
    pub upf_address: std::net::IpAddr,
    /// The DRBs set up for this session, as `(DRB identity, LCID)`, from the
    /// RRCReconfiguration that established them; what a release of the session's
    /// resources releases (TS 38.331 §5.3.5.6.4, nextgsim #605). Empty until the
    /// DRB reconfiguration is handed to RRC.
    pub drbs: Vec<(u8, u8)>,
    /// The QoS flow to DRB mapping the UE was told, one [`DrbSpec`] per DRB: by
    /// the RRCReconfiguration that established them, and by each later one that
    /// changed the mapping (TS 38.331 SDAP-Config, nextgsim #701). What a PDU
    /// Session Resource Modify that adds or releases QoS flows changes. Empty
    /// until the DRB reconfiguration is handed to RRC.
    pub drb_specs: Vec<DrbSpec>,
}

impl NgapPduSession {
    /// The identities of the session's DRBs.
    pub fn drb_ids(&self) -> Vec<u8> {
        self.drbs.iter().map(|(drb_id, _)| *drb_id).collect()
    }

    /// The QFIs of the session: the default one if no flow is known.
    pub fn qfis(&self) -> Vec<u8> {
        if self.qos_flows.is_empty() {
            vec![self.qfi.unwrap_or(1)]
        } else {
            self.qos_flows.iter().map(|flow| flow.qfi).collect()
        }
    }
}

/// Access-Stratum security context established at Initial Context Setup
/// (TS 33.501 §6.7 / Annex A.8). Derived from the `KgNB` (SecurityKey IE) and
/// the algorithms selected from the UE Security Capabilities. The AS keys feed
/// PDCP ciphering/integrity for SRBs/DRBs.
#[derive(Clone)]
pub struct AsSecurityContext {
    /// KgNB received in the InitialContextSetupRequest SecurityKey IE.
    pub kgnb: [u8; 32],
    /// K_RRCenc (128-bit) — SRB ciphering.
    pub k_rrc_enc: [u8; 16],
    /// K_RRCint (128-bit) — SRB integrity.
    pub k_rrc_int: [u8; 16],
    /// K_UPenc (128-bit) — DRB ciphering.
    pub k_up_enc: [u8; 16],
    /// K_UPint (128-bit) — DRB integrity.
    pub k_up_int: [u8; 16],
    /// Selected NR ciphering algorithm identity (0=NEA0 .. 3=NEA3).
    pub ciphering_alg_id: u8,
    /// Selected NR integrity algorithm identity (0=NIA0 .. 3=NIA3).
    pub integrity_alg_id: u8,
}

impl AsSecurityContext {
    /// Derive the four AS keys from a `KgNB` (TS 33.501 Annex A.8).
    ///
    /// Named because a handover re-keys from a `KgNB*` and an Initial Context Setup keys
    /// from the AMF's `SecurityKey`, and both must produce the four keys the same way
    /// (issue #39). Two copies of the four `derive_rrc_up_key` calls is how a re-keyed
    /// UE ends up with a `K_RRCint` its peer does not hold.
    ///
    /// The algorithm identities come from the caller because a handover does **not**
    /// renegotiate them (TS 33.501 §6.9.2.3.1): the UE keeps the NEA/NIA it agreed at
    /// activation, and only the key underneath changes.
    pub fn from_kgnb(kgnb: [u8; 32], ciphering_alg_id: u8, integrity_alg_id: u8) -> Self {
        use nextgsim_crypto::kdf::{derive_rrc_up_key, AlgorithmTypeDistinguisher};
        Self {
            kgnb,
            k_rrc_enc: derive_rrc_up_key(
                &kgnb,
                AlgorithmTypeDistinguisher::RrcEnc,
                ciphering_alg_id,
            ),
            k_rrc_int: derive_rrc_up_key(
                &kgnb,
                AlgorithmTypeDistinguisher::RrcInt,
                integrity_alg_id,
            ),
            k_up_enc: derive_rrc_up_key(&kgnb, AlgorithmTypeDistinguisher::UpEnc, ciphering_alg_id),
            k_up_int: derive_rrc_up_key(&kgnb, AlgorithmTypeDistinguisher::UpInt, integrity_alg_id),
            ciphering_alg_id,
            integrity_alg_id,
        }
    }
}

impl std::fmt::Debug for AsSecurityContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print key material.
        f.debug_struct("AsSecurityContext")
            .field("ciphering_alg_id", &self.ciphering_alg_id)
            .field("integrity_alg_id", &self.integrity_alg_id)
            .finish_non_exhaustive()
    }
}

/// A UE CONTEXT MODIFICATION REQUEST without an answer (#994). A request with a new
/// key is answered when the UE has taken the key, and the later ones after it: the
/// answer does not say which request it is for.
#[derive(Debug, Clone)]
pub struct OpenModification {
    /// The AMF association and stream of the request
    pub amf_id: i32,
    /// The stream of the request
    pub stream: u16,
    /// The change of key it waits for
    pub waits_for: Option<u32>,
    /// Whether [`Self::failure`] is the answer
    pub refused: bool,
    /// The encoded UE CONTEXT MODIFICATION RESPONSE
    pub response: Vec<u8>,
    /// The encoded UE CONTEXT MODIFICATION FAILURE
    pub failure: Vec<u8>,
}

/// NGAP UE context
#[derive(Debug, Clone)]
pub struct NgapUeContext {
    /// UE ID (internal, same as RRC UE ID)
    pub ue_id: i32,
    /// RAN UE NGAP ID (assigned by gNB)
    pub ran_ue_ngap_id: i64,
    /// AMF UE NGAP ID (assigned by AMF)
    pub amf_ue_ngap_id: Option<i64>,
    /// Associated AMF context ID
    pub amf_ctx_id: i32,
    /// SCTP stream ID for this UE
    pub stream_id: u16,
    /// Current state
    pub state: UeState,
    /// PDU sessions indexed by PSI
    pub pdu_sessions: HashMap<u8, NgapPduSession>,
    /// Requested NSSAI (slice type)
    pub requested_nssai: Option<i32>,
    /// AS security context (established at Initial Context Setup).
    pub as_security: Option<AsSecurityContext>,
    /// UE Aggregate Maximum Bit Rate, as last provided by the AMF (at Initial
    /// Context Setup and replaced by UE Context Modification, TS 38.413 §8.3.4).
    pub ue_ambr: Option<UeAggregateMaxBitRate>,
    /// UE Security Capabilities, as last provided by the AMF (at Initial Context
    /// Setup and updated by UE Context Modification, TS 38.413 §8.3.4).
    pub ue_security_capabilities: Option<UeSecurityCapabilitiesValue>,
    /// The GUAMI of the UE's AMF, as last provided by the AMF (at Initial Context Setup
    /// and replaced by UE Context Modification, TS 38.413 §8.3.4.2).
    pub guami: Option<super::amf_context::AmfIdentity>,
    /// The Mobility Restriction List, as last provided by the AMF (at Initial Context
    /// Setup or handover, and replaced by a DOWNLINK NAS TRANSPORT that has one; #1022).
    /// `None`: no restriction applies.
    pub mobility_restrictions: Option<nextgsim_ngap::procedures::MobilityRestrictions>,
    /// The forbidden neighbours RRC was last told, by NR Cell Identity.
    pub forbidden_neighbours: Vec<u64>,
    /// Per-UE RRC transaction-identifier allocator (TS 38.331 §6.3.2, Wave-6
    /// C4-final) for the DL-DCCH procedures the NGAP task drives:
    /// SecurityModeCommand and RRCReconfiguration. Independent per UE — never a
    /// gNB-global counter.
    pub transactions: RrcTransactionAllocator,
    /// The UE radio capability (an encoded TS 38.331
    /// `UERadioAccessCapabilityInformation`), however the gNB obtained it: from the
    /// AMF, from the RACS cache, by ID mapping, or from the UE.
    pub ue_radio_capability: Option<Vec<u8>>,
    /// The UE Radio Capability ID the AMF gave for this UE (RACS), kept so a
    /// mapping response and a later handover can be matched to it.
    pub ue_radio_capability_id: Option<Vec<u8>>,
    /// The radio link was lost while a handover preparation ran (#915): the UE is
    /// released if the preparation fails, as it is then not leaving for a target.
    pub release_if_handover_fails: bool,
    /// The active location requests of the AMF (TS 38.413 §8.12).
    pub location_reporting: LocationReporting,
    /// Set while the UE is in RRC_INACTIVE: when it went there, as the Time Stamp
    /// of its last known location (TS 38.413 §9.3.1.75).
    pub inactive_since: Option<[u8; 4]>,
    /// The DRB identities of the UE's PDU sessions, and those used with its key (#988).
    pub drb_identities: super::drb_identities::DrbIdentities,
    /// The UE CONTEXT MODIFICATION REQUESTs without an answer, oldest first.
    pub open_modifications: std::collections::VecDeque<OpenModification>,
    /// Demo D440A (nextgsim#462): when this context was created (the UE's
    /// arrival in this cell, by connection or handover), for *Time Stayed in
    /// Cell* (TS 38.413 §9.3.1.71) in the paging recommendation.
    #[cfg(feature = "demo-d440a-ai-paging")]
    pub d440a_since: std::time::Instant,
}

impl NgapUeContext {
    /// Creates a new UE context
    pub fn new(ue_id: i32, ran_ue_ngap_id: i64, amf_ctx_id: i32, stream_id: u16) -> Self {
        Self {
            ue_id,
            ran_ue_ngap_id,
            amf_ue_ngap_id: None,
            amf_ctx_id,
            stream_id,
            state: UeState::Initial,
            pdu_sessions: HashMap::new(),
            requested_nssai: None,
            as_security: None,
            ue_ambr: None,
            ue_security_capabilities: None,
            guami: None,
            mobility_restrictions: None,
            forbidden_neighbours: Vec::new(),
            transactions: RrcTransactionAllocator::new(),
            ue_radio_capability: None,
            ue_radio_capability_id: None,
            release_if_handover_fails: false,
            location_reporting: LocationReporting::default(),
            inactive_since: None,
            drb_identities: Default::default(),
            open_modifications: Default::default(),
            #[cfg(feature = "demo-d440a-ai-paging")]
            d440a_since: std::time::Instant::now(),
        }
    }

    /// Sets the AMF UE NGAP ID
    pub fn set_amf_ue_ngap_id(&mut self, id: i64) {
        self.amf_ue_ngap_id = Some(id);
    }

    /// Returns true if the UE has both RAN and AMF NGAP IDs
    pub fn has_ngap_id_pair(&self) -> bool {
        self.amf_ue_ngap_id.is_some()
    }

    /// Transitions to Initial Context Setup state
    pub fn on_initial_context_setup(&mut self) {
        self.state = UeState::InitialContextSetup;
    }

    /// Transitions to Active state
    pub fn on_context_setup_complete(&mut self) {
        self.state = UeState::Active;
    }

    /// Transitions to Releasing state
    pub fn on_context_release(&mut self) {
        self.state = UeState::Releasing;
    }

    /// Adds a PDU session
    pub fn add_pdu_session(&mut self, session: NgapPduSession) {
        self.pdu_sessions.insert(session.psi, session);
    }

    /// Removes a PDU session. Its DRBs are the caller's to release.
    pub fn remove_pdu_session(&mut self, psi: u8) -> Option<NgapPduSession> {
        self.pdu_sessions.remove(&psi)
    }

    /// Gets a PDU session by PSI
    pub fn get_pdu_session(&self, psi: u8) -> Option<&NgapPduSession> {
        self.pdu_sessions.get(&psi)
    }

    /// The UE runs on `security` from now on (#988).
    pub fn set_as_security(&mut self, security: AsSecurityContext) {
        self.as_security = Some(security);
        self.drb_identities.key_changed(std::time::Instant::now());
    }

    /// Why this UE may not be handed over to a cell of `plmn` in the tracking area `tac`.
    /// `None` when it may: also without a list, and while one of its QoS flows has the ARP
    /// of emergency services (TS 38.413 §8.3.1.2, §8.4.2.2).
    pub fn handover_refusal(
        &self,
        plmn: [u8; 3],
        tac: [u8; 3],
        emergency_arp: Option<u8>,
    ) -> Option<&'static str> {
        let emergency = emergency_arp.is_some()
            && self
                .pdu_sessions
                .values()
                .flat_map(|session| &session.qos_flows)
                .any(|flow| flow.arp_priority_level == emergency_arp);
        self.mobility_restrictions
            .as_ref()
            .filter(|_| !emergency)?
            .refusal(plmn, tac)
    }

    /// Returns the number of active PDU sessions
    pub fn pdu_session_count(&self) -> usize {
        self.pdu_sessions.len()
    }

    /// Returns true if the UE is in an active state
    pub fn is_active(&self) -> bool {
        self.state == UeState::Active
    }
}

/// NGAP ID pair for UE identification
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NgapIdPair {
    /// RAN UE NGAP ID
    pub ran_ue_ngap_id: i64,
    /// AMF UE NGAP ID
    pub amf_ue_ngap_id: i64,
}

impl NgapIdPair {
    /// Creates a new NGAP ID pair
    #[allow(dead_code)]
    pub fn new(ran_ue_ngap_id: i64, amf_ue_ngap_id: i64) -> Self {
        Self {
            ran_ue_ngap_id,
            amf_ue_ngap_id,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ue_context_new() {
        let ctx = NgapUeContext::new(1, 100, 1, 1);
        assert_eq!(ctx.ue_id, 1);
        assert_eq!(ctx.ran_ue_ngap_id, 100);
        assert_eq!(ctx.amf_ctx_id, 1);
        assert_eq!(ctx.stream_id, 1);
        assert_eq!(ctx.state, UeState::Initial);
        assert!(ctx.amf_ue_ngap_id.is_none());
        assert!(!ctx.has_ngap_id_pair());
    }

    #[test]
    fn test_ue_context_state_transitions() {
        let mut ctx = NgapUeContext::new(1, 100, 1, 1);
        ctx.set_amf_ue_ngap_id(200);
        assert!(ctx.has_ngap_id_pair());

        ctx.on_initial_context_setup();
        assert_eq!(ctx.state, UeState::InitialContextSetup);

        ctx.on_context_setup_complete();
        assert_eq!(ctx.state, UeState::Active);
        assert!(ctx.is_active());

        ctx.on_context_release();
        assert_eq!(ctx.state, UeState::Releasing);
        assert!(!ctx.is_active());
    }

    #[test]
    fn test_ue_context_pdu_sessions() {
        let mut ctx = NgapUeContext::new(1, 100, 1, 1);

        let session = NgapPduSession {
            qos_flows: Vec::new(),
            psi: 1,
            qfi: Some(1),
            uplink_teid: 0x12345678,
            downlink_teid: 0x87654321,
            upf_address: "10.0.0.1".parse().unwrap(),
            drbs: Vec::new(),
            drb_specs: Vec::new(),
            up_security_policy: UpSecurityPolicy::locally_configured_default(),
            up_security: DrbSecurityDecision::default(),
        };

        ctx.add_pdu_session(session.clone());
        assert_eq!(ctx.pdu_session_count(), 1);

        let retrieved = ctx.get_pdu_session(1);
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().psi, 1);

        let removed = ctx.remove_pdu_session(1);
        assert!(removed.is_some());
        assert_eq!(ctx.pdu_session_count(), 0);
    }

    #[test]
    fn test_ngap_id_pair() {
        let pair = NgapIdPair::new(100, 200);
        assert_eq!(pair.ran_ue_ngap_id, 100);
        assert_eq!(pair.amf_ue_ngap_id, 200);
    }
}
