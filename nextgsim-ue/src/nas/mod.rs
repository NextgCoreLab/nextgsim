//! NAS (Non-Access Stratum) Protocol Handling
//!
//! This module implements the UE-side NAS protocol handling including:
//! - 5GMM (Mobility Management) procedures
//! - 5GSM (Session Management) procedures
//!
//! # Architecture
//!
//! The NAS layer is organized into:
//! - `mm`: Mobility Management procedures (registration, deregistration, authentication, etc.)
//! - `sm`: Session Management procedures (PDU session establishment, modification, release)
//! - `lpp`: LPP positioning procedures carried in the NAS payload container
//! - `lcs`: periodic and triggered location events, reported to the LMF
//! - `sms`: the short message service over NAS
//!
//! # Reference
//!
//! Based on 3GPP TS 24.501 and UERANSIM's `src/ue/nas/` implementation.

pub mod lcs;
pub mod lpp;
pub mod mm;
pub mod slpp;
pub mod sm;
pub mod sms;

/// The SM timers of a subscription with its own NAS signalling connection
/// (the primary), once a second (#409 follow-up).
///
/// A procedure timer's retransmission (TS 24.501 §6.4.1.6 a), §6.4.2.6 a),
/// §6.4.3.6 a)) goes in UL NAS TRANSPORT, which needs 5GMM-CONNECTED. In
/// 5GMM-IDLE the SM orchestrator holds it, and the UE in
/// 5GMM-REGISTERED.NORMAL-SERVICE sends a SERVICE REQUEST for the pending
/// uplink signalling (§5.6.1.1, service type "signalling", §5.6.1.2); the MM
/// orchestrator holds that back while T3346 or another bar is in force. The
/// held retransmission goes on the first call with the connection up. Before,
/// a retransmission from 5GMM-IDLE went to RRC as if it were an initial NAS
/// message. Returns the MM and SM outputs to deliver, in that order.
pub fn drive_sm_timers(
    mm: &mut mm::MmOrchestrator,
    sm: &mut sm::SmOrchestrator,
) -> (Vec<mm::MmOutput>, Vec<sm::SmOutput>) {
    let connected = mm.state().is_connected();
    let sm_outs = sm.tick_with_transport(connected, sm_transport_ready(mm));
    (connection_for_held_sm(mm, sm), sm_outs)
}

/// What goes now of `outs`, the start of a UE-requested 5GSM procedure (nextgsim#1091).
///
/// In 5GMM-IDLE an UL NAS TRANSPORT is not an initial NAS message (TS 24.501 §5.3.1.1), so
/// the AMF would drop it. The request is held as a retransmission is ([`drive_sm_timers`]),
/// and the UE sends a SERVICE REQUEST first (§5.6.1.1). Returns the MM and SM outputs to
/// deliver, in that order.
pub fn send_or_hold_sm(
    mm: &mut mm::MmOrchestrator,
    sm: &mut sm::SmOrchestrator,
    outs: Vec<sm::SmOutput>,
) -> (Vec<mm::MmOutput>, Vec<sm::SmOutput>) {
    let sm_outs = sm.hold_unsent(outs, mm.state().is_connected(), sm_transport_ready(mm));
    (connection_for_held_sm(mm, sm), sm_outs)
}

/// RRC could not send the ciphered message `pdu`, as its connection had ended
/// (nextgsim#1098). Returns the messages that go instead.
///
/// The request of a 5GSM procedure is held as in [`send_or_hold_sm`], and a registration goes
/// again. The release itself ends a SERVICE REQUEST and a de-registration, a location report
/// has its own repetition, and an answer to the network ends with the connection.
pub fn uplink_not_sent(
    mm: &mut mm::MmOrchestrator,
    sm: &mut sm::SmOrchestrator,
    pdu: &[u8],
) -> Vec<mm::MmOutput> {
    use nextgsim_nas::enums::MmMessageType;

    let Some(plain) = mm.take_unsent(pdu) else {
        return Vec::new();
    };
    match plain.get(2).map(|kind| MmMessageType::try_from(*kind)) {
        Some(Ok(MmMessageType::RegistrationRequest)) => mm.registration_not_sent(),
        Some(Ok(MmMessageType::UlNasTransport)) => {
            if let Some(container) = sms_container(&plain) {
                if let Some(sms) = mm.sms_mut() {
                    sms.not_sent(&container);
                }
                return connection_for_sms(mm);
            }
            // Held also when the NAS has not heard of the release yet.
            sm.hold_unsent(vec![sm::SmOutput::SendNasPdu(plain)], false, false);
            connection_for_held_sm(mm, sm)
        }
        _ => Vec::new(),
    }
}

/// The SERVICE REQUEST for the 5GSM messages that wait for a connection, if any.
fn connection_for_held_sm(
    mm: &mut mm::MmOrchestrator,
    sm: &sm::SmOrchestrator,
) -> Vec<mm::MmOutput> {
    use nextgsim_nas::ies::ie1::ServiceType;

    let substate = mm.state().mm_substate();
    if mm.state().is_connected() || !sm.has_held_retransmission() {
        Vec::new()
    } else if sm.has_held_emergency_retransmission()
        && matches!(
            substate,
            mm::MmSubState::RegisteredNormalService | mm::MmSubState::RegisteredLimitedService
        )
    {
        // §5.6.1.1 / §5.6.1.2: service type "emergency services", which a UE
        // in 5GMM-REGISTERED.LIMITED-SERVICE may still ask for (#424 review)
        mm.start_service_request(ServiceType::EmergencyServices, None)
    } else {
        signalling_connection(mm)
    }
}

/// A SERVICE REQUEST for signalling, from 5GMM-IDLE in 5GMM-REGISTERED.NORMAL-SERVICE.
fn signalling_connection(mm: &mut mm::MmOrchestrator) -> Vec<mm::MmOutput> {
    use nextgsim_nas::ies::ie1::ServiceType;

    if mm.state().is_connected()
        || mm.state().mm_substate() != mm::MmSubState::RegisteredNormalService
    {
        return Vec::new();
    }
    mm.start_service_request(ServiceType::Signalling, None)
}

/// Whether a 5GSM message can go now: a NAS signalling connection, and not
/// while the SERVICE REQUEST that asked for it is still unanswered (#420
/// review), nor during a registration or deregistration procedure (#426
/// review): 5GMM-REGISTERED, any substate, LIMITED-SERVICE included (#424
/// review); only the lack of a connection holds a retransmission back there.
fn sm_transport_ready(mm: &mm::MmOrchestrator) -> bool {
    mm.state().is_connected() && mm.state().mm_state() == mm::MmState::Registered
}

/// Look for the location events that the network asked for, and report them; call once a
/// second (nextgsim#974, TS 23.273 §6.3.1 steps 22 to 25). `position` is the simulated
/// position in metres, `now` the time since any fixed moment.
///
/// A report needs a NAS signalling connection. From 5GMM-IDLE the UE asks for one with a
/// SERVICE REQUEST for signalling (step 24), which the MM orchestrator holds back while
/// T3346 or another bar is in force; the report goes on a later call.
pub fn drive_location_events(
    mm: &mut mm::MmOrchestrator,
    now: std::time::Duration,
    position: [f64; 3],
) -> Vec<mm::MmOutput> {
    mm.observe_location(now, position);
    if !mm.has_location_report() {
        Vec::new()
    } else if sm_transport_ready(mm) {
        mm.take_location_reports()
    } else {
        signalling_connection(mm)
    }
}

/// Send the UAV tracking report that is `due`, which `build` makes; call once a second
/// (nextgsim#1091). From 5GMM-IDLE the UE asks for a connection first, as for a location
/// report.
pub fn drive_uav_report(
    mm: &mut mm::MmOrchestrator,
    due: &mut bool,
    build: impl FnOnce(&mut mm::MmOrchestrator) -> Option<Vec<u8>>,
) -> Vec<mm::MmOutput> {
    if !*due {
        Vec::new()
    } else if sm_transport_ready(mm) {
        *due = false;
        build(mm)
            .map(mm::MmOutput::SendNasPdu)
            .into_iter()
            .collect()
    } else {
        signalling_connection(mm)
    }
}

/// Send and repeat the short messages of the UE; call once a second, and at once after a new one
/// (nextgcore #3865, TS 24.011 §5.3.2.2). `now` is the time since any fixed moment.
///
/// From 5GMM-IDLE the UE asks for a connection first, as for a location report.
pub fn drive_sms(mm: &mut mm::MmOrchestrator, now: std::time::Duration) -> Vec<mm::MmOutput> {
    let ready = sm_transport_ready(mm);
    let Some(sms) = mm.sms_mut() else {
        return Vec::new();
    };
    let containers = sms.poll(now, ready);
    if ready {
        mm.sms_uplink(containers)
    } else {
        connection_for_sms(mm)
    }
}

/// The SERVICE REQUEST for the short messages that wait for a connection, if any.
fn connection_for_sms(mm: &mut mm::MmOrchestrator) -> Vec<mm::MmOutput> {
    let waits = mm.sms().is_some_and(sms::SmsEndpoint::needs_connection);
    if !waits
        || mm.state().is_connected()
        || mm.state().mm_substate() != mm::MmSubState::RegisteredNormalService
    {
        return Vec::new();
    }
    mm.start_service_request_for_sms()
}

/// The SMS container of the plain UL NAS TRANSPORT `plain`, if it has one.
fn sms_container(plain: &[u8]) -> Option<Vec<u8>> {
    use nextgsim_nas::ies::ie1::PayloadContainerType;
    use nextgsim_nas::messages::mm::UlNasTransport;

    let ul = UlNasTransport::decode(&mut plain.get(3..)?).ok()?;
    (ul.payload_container_type == PayloadContainerType::Sms).then_some(ul.payload_container)
}

/// The held 5GSM retransmissions, once the connection a SERVICE REQUEST asked
/// for is up (#420 review): call after each downlink NAS message, so they go
/// on the Service Accept rather than on the next tick.
pub fn flush_held_sm(mm: &mm::MmOrchestrator, sm: &mut sm::SmOrchestrator) -> Vec<sm::SmOutput> {
    if !sm.has_held_retransmission() {
        Vec::new()
    } else if sm_transport_ready(mm) {
        sm.take_held_retransmissions()
    } else if mm.state().is_connected() {
        // An emergency PDU session's goes on any connection (#424 review)
        sm.take_held_emergency()
    } else {
        Vec::new()
    }
}

/// Drive the re-attempt of configured PDU sessions whose establishment failed
/// (#379, TS 24.501 §6.4.1.4.2); call once a second after the SM tick.
///
/// A due re-attempt goes out once the UE is in 5GMM-REGISTERED.NORMAL-SERVICE
/// with a NAS signalling connection. From 5GMM-IDLE it first asks for one with
/// a SERVICE REQUEST for signalling (TS 24.501 §5.6.1.2), which the MM
/// orchestrator holds back while T3346 or another bar is in force (§5.6.1.7);
/// the next call after T3346 expires asks again. Returns the MM and SM outputs
/// to deliver, in that order.
pub fn drive_session_retries(
    mm: &mut mm::MmOrchestrator,
    sm: &mut sm::SmOrchestrator,
) -> (Vec<mm::MmOutput>, Vec<sm::SmOutput>) {
    if !sm.has_due_retry() || mm.state().mm_substate() != mm::MmSubState::RegisteredNormalService {
        return (Vec::new(), Vec::new());
    }
    if mm.state().is_connected() {
        return (Vec::new(), sm.retry_wanted_sessions());
    }
    (signalling_connection(mm), Vec::new())
}
