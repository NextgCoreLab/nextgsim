//! The gNB side of demo d447a-nkef-live (nextgsim#488): the tees that feed NKEF
//! live facts, and the helpers they share.
//!
//! A tee sends only while the demo is active in mode `on`. In a build without
//! the `nkef-sba` feature the demo is not registered, so [`tees_on`] is always
//! false and no tee ever sends: the default gNB is unchanged. A tee never waits
//! on NKEF: a full or closed inbox drops the fact.

use nextgsim_common::Plmn;
use nextgsim_nkef::live::catalogue::{Catalogue, Grant, Source};
use nextgsim_nkef::live::{Consumer, Domain, Fact, FactKind};

use std::sync::atomic::Ordering;

use crate::demo::{D447A_KEY, D447F_KEY};
use crate::tasks::{GnbTaskBase, NkefMessage};

/// The demo's active mode, if it is active.
pub fn mode() -> Option<String> {
    nextgsim_demo::active_mode(D447A_KEY)
}

/// Whether the tees feed NKEF: the demo is active in mode `on`.
pub fn tees_on() -> bool {
    mode().as_deref() == Some("on")
}

/// The knowledge demo's active mode (nextgsim#491), if it is active.
pub fn knowledge_mode() -> Option<String> {
    #[cfg(test)]
    if let Some(mode) = KNOWLEDGE_MODE_IN_TEST.get() {
        return Some(mode.to_string());
    }
    nextgsim_demo::active_mode(D447F_KEY)
}

#[cfg(test)]
thread_local! {
    /// The demo's mode for one test: the installed state is one per process, and
    /// the tests of D447A need it without this demo.
    static KNOWLEDGE_MODE_IN_TEST: std::cell::Cell<Option<&'static str>> =
        const { std::cell::Cell::new(None) };
}

/// The knowledge demo's mode for as long as this lives. Tests may share a thread,
/// so a test that ends, or panics, must not leave its mode behind.
#[cfg(test)]
pub struct KnowledgeModeInTest(());

#[cfg(test)]
impl KnowledgeModeInTest {
    pub fn new(mode: &'static str) -> Self {
        KNOWLEDGE_MODE_IN_TEST.set(Some(mode));
        Self(())
    }

    /// A runtime switch.
    pub fn switch(&self, mode: &'static str) {
        KNOWLEDGE_MODE_IN_TEST.set(Some(mode));
    }
}

#[cfg(test)]
impl Drop for KnowledgeModeInTest {
    fn drop(&mut self) {
        KNOWLEDGE_MODE_IN_TEST.set(None);
    }
}

/// Tee messages this gNB dropped because NKEF's inbox was full or closed. Only
/// the knowledge demo shows it.
pub fn tees_dropped(base: &GnbTaskBase) -> u64 {
    base.sixg
        .as_ref()
        .map_or(0, |sixg| sixg.nkef_tees_dropped.load(Ordering::Relaxed))
}

/// Hand `message` to NKEF without waiting.
fn try_send(base: &GnbTaskBase, message: NkefMessage) {
    if let Some(sixg) = &base.sixg {
        if sixg.nkef_tx.try_send(message).is_err() {
            sixg.nkef_tees_dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The knowledge sources and who may read them, or why the config is refused.
pub fn catalogue(config: &nextgsim_common::config::NkefLiveConfig) -> Result<Catalogue, String> {
    if config.max_budget_tokens == 0 {
        return Err("nkef_live.max_budget_tokens must be at least 1".to_string());
    }
    let grants: Vec<Grant> = config
        .consumers
        .iter()
        .map(|c| {
            let class = Consumer::parse(&c.class).ok_or_else(|| {
                format!(
                    "consumer {:?}: class {:?} is neither internal nor external",
                    c.name, c.class
                )
            })?;
            let source = |s: &String| {
                Source::parse(s)
                    .ok_or_else(|| format!("consumer {:?}: there is no source {s:?}", c.name))
            };
            Ok(Grant {
                consumer: c.name.clone(),
                class,
                sources: c.sources.iter().map(source).collect::<Result<_, _>>()?,
            })
        })
        .collect::<Result<_, String>>()?;
    Catalogue::new(grants).map_err(|e| e.to_string())
}

/// What the tees of the knowledge demo see (nextgsim#491).
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// A UE got a context on this gNB.
    UeCame,
    /// A UE lost its context here. `successful_handover` is whether the AMF
    /// released it with that cause (TS 38.413 §9.3.1.2).
    UeLeft {
        /// The AMF's cause was "Successful handover".
        successful_handover: bool,
    },
    /// A heartbeat this cell answered.
    Heartbeat {
        /// The UE's RLS identifier, which a handover does not change.
        sti: u64,
        /// Where the UE says it is along the route, in metres.
        x_m: f64,
        /// This cell's level there.
        rsrp_dbm: i32,
    },
    /// A measurement report: the serving level and the neighbours', by physical
    /// cell id.
    A3Report {
        /// The serving cell's level.
        serving_dbm: i32,
        /// The neighbours'.
        neighbours: Vec<(u16, i32)>,
    },
    /// HANDOVER REQUIRED was sent. It is what names the target cell; the
    /// HANDOVER COMMAND does not.
    HandoverRequired {
        /// The cell the UE is to go to.
        target_nci: u64,
    },
    /// A HANDOVER COMMAND came.
    HandoverCommand,
    /// The handover is off: HANDOVER CANCEL was sent, or the UE came back.
    HandoverCancelled,
    /// The UE arrived here by a handover, and HANDOVER NOTIFY was sent.
    Arrived,
}

impl Event {
    /// Whether only the handover boundaries need it.
    pub fn is_of_a_route(&self) -> bool {
        !matches!(self, Self::UeCame | Self::UeLeft { .. })
    }
}

/// A moment on both clocks. A tee reads it where something happens, because NKEF
/// may get to the message later.
#[derive(Debug, Clone, Copy)]
pub struct Seen {
    /// Milliseconds since the Unix epoch.
    pub wall_ms: u64,
    /// The monotonic clock.
    pub instant: std::time::Instant,
}

impl Seen {
    /// Now.
    pub fn now() -> Self {
        Self {
            wall_ms: now_ms(),
            instant: std::time::Instant::now(),
        }
    }
}

/// Why this gNB derives no handover boundaries, if it does not: another demo
/// starts handovers here, so where they happen says nothing about the cells.
/// Which demos are active is fixed at startup.
pub fn boundary_off() -> Option<String> {
    boundary_off_if(|key| nextgsim_demo::active_mode(key).is_some())
}

fn boundary_off_if(active: impl Fn(&str) -> bool) -> Option<String> {
    crate::demo::HANDOVER_DEMOS
        .iter()
        .find(|key| active(key))
        .map(|key| format!("{key} triggers handovers"))
}

/// The knowledge demo's tee. It sends in every mode, so that a switch to `on`
/// knows who is there, and sends nothing while the demo is not active.
pub fn offer_event(base: &GnbTaskBase, ue_id: i32, event: Event) {
    if knowledge_mode().is_some() {
        let seen = Seen::now();
        try_send(base, NkefMessage::Saw { ue_id, event, seen });
    }
}

/// The heartbeat tee of the knowledge demo.
pub fn offer_heartbeat(
    base: &GnbTaskBase,
    ue_id: i32,
    heartbeat: &nextgsim_rls::RlsHeartbeat,
    rsrp_dbm: i32,
) {
    let [x_m, ..] = heartbeat.position_m();
    let sti = heartbeat.sti;
    offer_event(base, ue_id, Event::Heartbeat { sti, x_m, rsrp_dbm });
}

/// The measurement report tee of the knowledge demo.
pub fn offer_a3_report(
    base: &GnbTaskBase,
    ue_id: i32,
    report: &crate::rrc::handover::MeasurementReport,
) {
    let neighbours = report
        .neighbors
        .iter()
        .filter_map(|n| Some((u16::try_from(n.pci).ok()?, n.rsrp)))
        .collect();
    offer_event(
        base,
        ue_id,
        Event::A3Report {
            serving_dbm: report.serving_rsrp,
            neighbours,
        },
    );
}

/// Now, in ms since the Unix epoch.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Hand `fact` to NKEF without waiting, if the tees are on.
pub fn offer(base: &GnbTaskBase, fact: Fact) {
    if !tees_on() {
        return;
    }
    try_send(base, NkefMessage::LiveFact(fact));
}

/// The GUAMI as both N2 and the NRF can name it: `<mcc>-<mnc>-<amfId>`, the
/// AMF ID as TS 29.571 `AmfId` (6 hex digits: region, set, pointer).
pub fn guami_key(mcc: &str, mnc: &str, amf_id_hex: &str) -> String {
    format!("{mcc}-{mnc}-{}", amf_id_hex.to_ascii_lowercase())
}

/// [`guami_key`] of an NGAP GUAMI (TS 38.413 §9.3.3.3).
pub fn ngap_guami_key(plmn: [u8; 3], region: u8, set: u16, pointer: u8) -> String {
    let p = Plmn::from_ran_octets(plmn);
    let mnc = if p.long_mnc {
        format!("{:03}", p.mnc)
    } else {
        format!("{:02}", p.mnc)
    };
    let amf_id =
        (u32::from(region) << 16) | (u32::from(set & 0x3ff) << 6) | u32::from(pointer & 0x3f);
    guami_key(&format!("{:03}", p.mcc), &mnc, &format!("{amf_id:06x}"))
}

/// RLS tee: the cell's measured load over the last window.
pub fn offer_cell_load(base: &GnbTaskBase, connected_ues: u32, throughput_mbps: Option<f32>) {
    if !tees_on() {
        return;
    }
    let nci = base.config.nci;
    offer(
        base,
        Fact::new(
            Domain::Ran,
            FactKind::CellLoad,
            "gnb-rls",
            format!("cell-{nci}"),
            now_ms(),
        )
        .with("connected_ues", connected_ues)
        .with(
            "throughput_mbps",
            format!("{:.3}", throughput_mbps.unwrap_or(0.0)),
        ),
    );
}

/// RLS tee: a UE's serving cell and received power.
pub fn offer_ue_radio(base: &GnbTaskBase, ue_id: i32, rsrp_dbm: i32) {
    if !tees_on() {
        return;
    }
    offer(
        base,
        Fact::new(
            Domain::Ran,
            FactKind::UeRadio,
            "gnb-rls",
            format!("ue-{ue_id}"),
            now_ms(),
        )
        .with("cell", base.config.nci)
        .with("rsrp_dbm", rsrp_dbm),
    );
}

/// N2 tee: this gNB and the AMF it set up NG with.
pub fn offer_ng_setup(
    base: &GnbTaskBase,
    amf_id: i32,
    response: &nextgsim_ngap::procedures::NgSetupResponseData,
) {
    if !tees_on() {
        return;
    }
    let now = now_ms();
    offer(
        base,
        Fact::new(
            Domain::N2,
            FactKind::Gnb,
            "gnb-ngap",
            format!("gnb-{}", base.config.gnb_id()),
            now,
        )
        .with("nci", base.config.nci)
        .with("tac", base.config.tac),
    );
    let mut amf = Fact::new(
        Domain::N2,
        FactKind::Amf,
        "gnb-ngap",
        format!("amf-{amf_id}"),
        now,
    )
    .with("amf_name", &response.amf_name);
    if let Some(item) = response.served_guami_list.first() {
        let g = &item.guami;
        amf = amf.with(
            "guami",
            ngap_guami_key(
                g.plmn_identity,
                g.amf_region_id,
                g.amf_set_id,
                g.amf_pointer,
            ),
        );
    }
    offer(base, amf);
}

/// N2 tee: a UE's association with the AMF.
pub fn offer_ue_n2(base: &GnbTaskBase, ue_id: i32, amf_ctx_id: i32, amf_ue_ngap_id: i64) {
    if !tees_on() {
        return;
    }
    offer(
        base,
        Fact::new(
            Domain::N2,
            FactKind::UeN2,
            "gnb-ngap",
            format!("ue-{ue_id}"),
            now_ms(),
        )
        .with("amf", format!("amf-{amf_ctx_id}"))
        .with("amf_ue_ngap_id", amf_ue_ngap_id),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_demo_that_hands_over_turns_the_boundaries_off() {
        assert_eq!(boundary_off_if(|_| false), None);
        assert_eq!(
            boundary_off_if(|key| key == crate::demo::D442S_KEY),
            Some("d442s-sense-to-connect triggers handovers".to_string())
        );
        assert_eq!(boundary_off_if(|key| key == D447A_KEY), None);
    }

    #[test]
    fn a_test_leaves_no_mode_behind_even_when_it_panics() {
        let panicked = std::panic::catch_unwind(|| {
            let mode = KnowledgeModeInTest::new("on");
            assert_eq!(knowledge_mode().as_deref(), Some("on"));
            mode.switch("legacy");
            assert_eq!(knowledge_mode().as_deref(), Some("legacy"));
            panic!("a failed test");
        });
        assert!(panicked.is_err());
        assert_eq!(KNOWLEDGE_MODE_IN_TEST.get(), None);
    }

    #[test]
    fn an_ngap_guami_keys_as_the_nrf_names_it() {
        // PLMN 001/01, region 2, set 0x155, pointer 0x2a: AmfId 0x02556a.
        let plmn = Plmn::new(1, 1, false).to_ran_octets();
        assert_eq!(ngap_guami_key(plmn, 2, 0x155, 0x2a), "001-01-02556a");
        assert_eq!(guami_key("001", "01", "02556A"), "001-01-02556a");
    }

    #[test]
    #[cfg(not(feature = "nkef-sba"))]
    fn without_the_demo_no_tee_is_on() {
        assert!(!tees_on());
    }
}
