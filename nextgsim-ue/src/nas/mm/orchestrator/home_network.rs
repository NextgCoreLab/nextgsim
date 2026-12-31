//! Steering of roaming and UE parameters update: containers that the home network
//! sends through the AMF, protected with K_AUSF (TS 24.501 §5.4.5.3.3 d) and i),
//! TS 33.501 §6.14, §6.15, TS 23.122 Annex C).

use nextgsim_crypto::kdf::{sor_mac_iausf, sor_mac_iue, upu_mac_iausf, upu_mac_iue};
use nextgsim_nas::messages::mm::UlNasTransport;

use super::{
    info, parse_nssai_entries, warn, MmOrchestrator, MmOutput, PayloadContainerType,
    MAX_CONFIGURED_S_NSSAIS,
};
use crate::nas::mm::persistence::StoredHomeNetwork;
use crate::nas::mm::DeregistrationCause;
use crate::rrc::cell_selection::{plmn_from_bcd, PlmnSelector};

/// Header, MAC and counter: octets 4 to 22 of both containers
const PROTECTED_HEADER_LEN: usize = 19;
/// PLMN ID and access technology identifier (TS 31.102 §4.2.5)
const SOR_ENTRY_LEN: usize = 5;
/// Table 9.11.3.51.1
const MAX_SOR_ENTRIES: usize = 16;
/// NG-RAN and satellite NG-RAN in octet 1 of an access technology identifier
const NG_RAN: u8 = 0x0C;

/// What the home network has sent, and the counters that protect it.
#[derive(Default)]
pub(super) struct HomeNetwork {
    /// What stays when the registration goes
    stored: StoredHomeNetwork,
    /// The K_AUSF that the counters of `stored` belong to: "for lifetime of the
    /// K_AUSF" (TS 33.501 §6.14.2.3, §6.15.2.2)
    kausf: Option<[u8; 32]>,
    /// The operator controlled PLMN list of the configuration, which steering of
    /// roaming changes first
    configured_plmns: Vec<[u8; 3]>,
}

/// Octets 4 to 22 of a container of the network, and the rest of it.
struct Protected<'a> {
    header: u8,
    mac: &'a [u8],
    counter: u16,
    data: &'a [u8],
}

impl<'a> Protected<'a> {
    /// `None` if it is too short or an acknowledgement (data type 1).
    fn parse(container: &'a [u8]) -> Option<Self> {
        let (fixed, data) = container.split_at_checked(PROTECTED_HEADER_LEN)?;
        (fixed[0] & 0x01 == 0).then_some(Self {
            header: fixed[0],
            mac: &fixed[1..17],
            counter: u16::from_be_bytes([fixed[17], fixed[18]]),
            data,
        })
    }
}

/// The steering information of a SOR transparent container.
#[derive(Debug, PartialEq, Eq)]
enum Steering {
    /// "no change of the "Operator Controlled PLMN Selector ..." list"
    NoChange,
    /// For the USIM
    SecuredPacket,
    /// The PLMNs in decreasing priority, and whether NG-RAN is meant
    Plmns(Vec<([u8; 3], bool)>),
}

impl Steering {
    /// Figures 9.11.3.51.1 to 9.11.3.51.3. `None` if the list is malformed.
    fn parse(header: u8, data: &[u8]) -> Option<Self> {
        let provided = header & 0x02 != 0;
        let is_plmn_list = header & 0x04 != 0;
        let has_more = header & 0x10 != 0;
        if !provided && (is_plmn_list || data.is_empty()) {
            return Some(Self::NoChange);
        }
        if !is_plmn_list {
            return Some(Self::SecuredPacket);
        }
        // The additional parameters, which follow, are for an ME that says it
        // supports them.
        let list = if has_more {
            let (len, rest) = data.split_first()?;
            rest.get(..usize::from(*len))?
        } else {
            data
        };
        if list.len() % SOR_ENTRY_LEN != 0 || list.len() > MAX_SOR_ENTRIES * SOR_ENTRY_LEN {
            return None;
        }
        list.chunks_exact(SOR_ENTRY_LEN)
            .map(|entry| {
                let plmn = [entry[0], entry[1], entry[2]];
                let digits = [entry[0] & 0x0F, entry[0] >> 4, entry[1] & 0x0F]
                    .into_iter()
                    .chain([entry[2] & 0x0F, entry[2] >> 4]);
                // No identifier: any access technology
                let ng_ran = entry[3] & NG_RAN != 0 || entry[3..] == [0, 0];
                (digits.into_iter().all(|d| d <= 9) && matches!(entry[1] >> 4, 0..=9 | 0x0F))
                    .then_some((plmn, ng_ran))
            })
            .collect::<Option<_>>()
            .map(Self::Plmns)
    }
}

/// The data sets of a UE parameters update list (figure 9.11.3.53A.2).
#[derive(Debug, Default, PartialEq, Eq)]
struct ParametersUpdate {
    /// A secured packet with the routing indicator, for the USIM
    routing_indicator_for_usim: bool,
    default_configured_nssai: Option<Vec<u8>>,
    /// Octet d of the disaster roaming information
    disaster_roaming: Option<u8>,
    /// The header that the MAC covers
    protected_header: Option<u8>,
}

impl ParametersUpdate {
    /// `None` if the list is malformed. A data set of another type is skipped.
    fn parse(mut list: &[u8]) -> Option<Self> {
        let mut update = Self::default();
        while !list.is_empty() {
            let (head, rest) = list.split_at_checked(3)?;
            let len = usize::from(u16::from_be_bytes([head[1], head[2]]));
            let (set, rest) = rest.split_at_checked(len)?;
            list = rest;
            match head[0] & 0x0F {
                1 => update.routing_indicator_for_usim = true,
                2 => {
                    let nssai: Vec<u8> = parse_nssai_entries(set)
                        .into_iter()
                        .take(MAX_CONFIGURED_S_NSSAIS)
                        .flat_map(|entry| entry.raw)
                        .collect();
                    if nssai.is_empty() {
                        return None;
                    }
                    update.default_configured_nssai = Some(nssai);
                }
                3 => update.disaster_roaming = Some(*set.first()?),
                5 => update.protected_header = Some(*set.first()?),
                other => info!("UE parameters update data set of type {other}: not used"),
            }
        }
        Some(update)
    }
}

impl MmOrchestrator {
    /// Set what the state file has.
    pub(super) fn restore_home_network(&mut self, stored: StoredHomeNetwork) {
        self.home_network.kausf = self.sec.keys().kausf().copied();
        self.home_network.stored = stored;
    }

    /// What goes into the state file. The counters go with the K_AUSF.
    pub(super) fn stored_home_network(&self) -> StoredHomeNetwork {
        let mut stored = self.home_network.stored.clone();
        if self.home_network.kausf.is_none()
            || self.home_network.kausf.as_ref() != self.sec.keys().kausf()
        {
            stored.sor_counter = 0;
            stored.upu_counter = 0;
        }
        stored
    }

    /// The USIM is gone, and with it what its home network sent.
    pub(super) fn forget_home_network(&mut self) {
        self.home_network.stored = StoredHomeNetwork::default();
        self.home_network.kausf = None;
    }

    /// The default configured NSSAI that the home network sent.
    pub(super) fn default_configured_nssai(&self) -> Option<&[u8]> {
        self.home_network.stored.default_configured_nssai.as_deref()
    }

    #[cfg(test)]
    pub(super) fn set_default_configured_nssai_for_test(&mut self, nssai: &[u8]) {
        self.home_network.stored.default_configured_nssai = Some(nssai.to_vec());
    }

    /// Whether the home network has disabled disaster roaming.
    pub(super) fn disaster_roaming_disabled(&self) -> bool {
        self.home_network.stored.disaster_roaming_enabled == Some(false)
    }

    /// Set the operator controlled PLMN list of the configuration, BCD-encoded, the
    /// highest priority first. Steering of roaming changes it.
    pub fn set_configured_operator_plmns(&mut self, configured: Vec<[u8; 3]>) {
        self.home_network.configured_plmns = configured;
    }

    /// The operator controlled PLMN list in use: the one that steering of roaming
    /// left, else that of the configuration.
    pub fn operator_plmns(&self) -> &[[u8; 3]] {
        self.home_network
            .stored
            .operator_plmns
            .as_deref()
            .unwrap_or(&self.home_network.configured_plmns)
    }

    /// Whether to select a PLMN now: the search for one of higher priority is due (TS
    /// 23.122 §4.4.3.3), or steering of roaming asks for one and the UE is idle (§C.2,
    /// §C.3). `selector` gets the forbidden PLMNs of this moment first: a steering list
    /// has taken its PLMNs off that list, and the UE has to see them.
    pub fn plmn_search_due(&self, selector: &mut PlmnSelector) -> bool {
        selector.set_forbidden(self.forbidden_plmns.iter().map(plmn_from_bcd).collect());
        let idle = self.state.is_registered() && self.state.is_idle();
        selector.tick() || selector.take_steering_search(idle)
    }

    /// The UE is switched off or its USIM is removed: `selector` forgets what steering of
    /// roaming left in it (TS 23.122 §C.2). To call after
    /// [`Self::start_deregistration_for`], for any `cause`.
    pub fn end_steering_of_roaming(&self, cause: DeregistrationCause, selector: &mut PlmnSelector) {
        if matches!(
            cause,
            DeregistrationCause::SwitchOff | DeregistrationCause::UsimRemoval
        ) {
            selector.forget_steering_of_roaming();
            selector
                .set_operator_preferred(self.operator_plmns().iter().map(plmn_from_bcd).collect());
        }
    }

    /// The valid K_AUSF. The counters start at 0 with a new one.
    fn home_network_key(&mut self) -> Option<[u8; 32]> {
        let kausf = self.sec.keys().kausf().copied();
        if self.home_network.kausf != kausf {
            self.home_network.kausf = kausf;
            self.home_network.stored.sor_counter = 0;
            self.home_network.stored.upu_counter = 0;
        }
        kausf
    }

    /// A DL NAS TRANSPORT with a SOR transparent container or a UE parameters update
    /// transparent container (#867).
    pub(super) fn handle_home_network_container(
        &mut self,
        container_type: PayloadContainerType,
        container: &[u8],
    ) -> Vec<MmOutput> {
        let (ack, mut outs) = if container_type == PayloadContainerType::SorTransparentContainer {
            self.apply_steering_of_roaming(container, false)
        } else {
            (self.apply_parameters_update(container), Vec::new())
        };
        if let Some(ack) = ack {
            let mut plain = Vec::new();
            UlNasTransport::new(container_type, ack).encode(&mut plain);
            info!("Sending the acknowledgement of a {container_type:?}");
            outs.insert(0, MmOutput::SendNasPdu(self.protect_if_active(plain)));
        }
        outs
    }

    /// Check and apply a SOR transparent container (TS 24.501 §5.4.5.3.3 d),
    /// §5.5.1.2.4). Returns the acknowledgement, if one is due.
    pub(super) fn apply_steering_of_roaming(
        &mut self,
        container: &[u8],
        in_registration: bool,
    ) -> (Option<Vec<u8>>, Vec<MmOutput>) {
        let emergency = self.registered_for_emergency || self.in_emergency_context();
        // An emergency service keeps the UE on its PLMN (TS 23.122 §C.2, §C.3).
        let search = |failed| {
            (!emergency).then_some(MmOutput::SteeringOfRoaming {
                failed,
                in_registration,
            })
        };
        let (Some(kausf), Some(sor)) = (self.home_network_key(), Protected::parse(container))
        else {
            warn!("SOR transparent container not usable: discarded");
            return (None, search(true).into_iter().collect());
        };
        if sor.counter <= self.home_network.stored.sor_counter
            || sor.mac != sor_mac_iausf(&kausf, sor.header, sor.counter, sor.data)
        {
            warn!("SOR transparent container fails the security check: discarded");
            return (None, search(true).into_iter().collect());
        }
        self.home_network.stored.sor_counter = sor.counter;
        let steering = Steering::parse(sor.header, sor.data);
        let mut outs = vec![MmOutput::SteeringCheckPassed];
        // An acknowledgement says that the UE uses what it got.
        let applied = match steering {
            Some(Steering::NoChange) => true,
            Some(Steering::Plmns(plmns)) => {
                info!("Steering of roaming: {} preferred PLMN(s)", plmns.len());
                self.forbidden_plmns
                    .retain(|forbidden| !plmns.iter().any(|(plmn, _)| plmn == forbidden));
                self.replace_highest_operator_plmns(&plmns);
                outs.push(MmOutput::OperatorPlmnsUpdated(
                    self.operator_plmns().to_vec(),
                ));
                outs.extend(search(false));
                true
            }
            // Acknowledged when "the UICC has received the secured packet
            // successfully": there is no UICC.
            Some(Steering::SecuredPacket) => {
                warn!("Steering of roaming in a secured packet for the USIM: not supported");
                false
            }
            None => {
                warn!("SOR transparent container with a malformed list: not used");
                false
            }
        };
        self.persist_state();
        let ack = (applied && sor.header & 0x08 != 0).then(|| {
            // Without "SOR-CMCI supported by the ME"
            let mut ack = vec![0x01];
            ack.extend(sor_mac_iue(&kausf, sor.counter));
            ack
        });
        (ack, outs)
    }

    /// "the ME shall replace the highest priority entries in the "Operator
    /// Controlled PLMN Selector with Access Technology" list" (§5.4.5.3.3 d) 1) i)).
    fn replace_highest_operator_plmns(&mut self, received: &[([u8; 3], bool)]) {
        let old = self.operator_plmns().to_vec();
        let mut list: Vec<[u8; 3]> = Vec::new();
        let new = received
            .iter()
            .filter(|(_, ng_ran)| *ng_ran)
            .map(|(plmn, _)| *plmn);
        for plmn in new.chain(old.into_iter().skip(received.len())) {
            if !list.contains(&plmn) {
                list.push(plmn);
            }
        }
        self.home_network.stored.operator_plmns = Some(list);
    }

    /// Check and apply a UE parameters update transparent container (TS 24.501
    /// §5.4.5.3.3 i)). Returns the acknowledgement, if one is due.
    fn apply_parameters_update(&mut self, container: &[u8]) -> Option<Vec<u8>> {
        let (Some(kausf), Some(upu)) = (self.home_network_key(), Protected::parse(container))
        else {
            warn!("UE parameters update transparent container not usable: discarded");
            return None;
        };
        if upu.counter <= self.home_network.stored.upu_counter
            || upu.mac != upu_mac_iausf(&kausf, upu.data, upu.counter)
        {
            warn!("UE parameters update transparent container fails the security check: discarded");
            return None;
        }
        self.home_network.stored.upu_counter = upu.counter;
        let Some(update) = ParametersUpdate::parse(upu.data) else {
            warn!("UE parameters update list malformed: not used");
            self.persist_state();
            return None;
        };
        let header = update.protected_header.unwrap_or(upu.header);
        let (ack, reregister) = (header & 0x02 != 0, header & 0x04 != 0);
        let mut applied = false;
        if let Some(octet) = update.disaster_roaming {
            let enabled = octet & 0x01 != 0;
            info!("The home network sets disaster roaming to enabled={enabled}");
            self.home_network.stored.disaster_roaming_enabled = Some(enabled);
            applied = true;
        }
        if let Some(nssai) = update.default_configured_nssai {
            info!("The home network sent a new default configured NSSAI");
            // ii) last paragraph: the UE asked with the old one and is allowed an
            // S-NSSAI that the new one does not have.
            let new = parse_nssai_entries(&nssai);
            let allowed_is_outdated = self.configured_nssai_of_network().is_none()
                && self.allowed_nssai().is_some_and(|allowed| {
                    parse_nssai_entries(allowed)
                        .iter()
                        .any(|a| !new.iter().any(|n| n.sst == a.sst && n.sd == a.sd))
                });
            self.home_network.stored.default_configured_nssai = Some(nssai);
            applied = true;
            self.mobility_registration_on_release |=
                allowed_is_outdated && !update.routing_indicator_for_usim;
        }
        if update.routing_indicator_for_usim {
            warn!("Routing indicator in a secured packet for the USIM: not supported");
        } else if applied && reregister {
            self.mobility_registration_on_release = true;
        }
        self.persist_state();
        // With a secured packet the acknowledgement waits for the UICC, and there is
        // none.
        (ack && applied && !update.routing_indicator_for_usim).then(|| {
            // UPU data type 1, header protection supported
            let mut ack = vec![0x03];
            ack.extend(upu_mac_iue(&kausf, upu.counter));
            ack
        })
    }
}

#[cfg(test)]
mod tests;
