//! The NAS container of a handover (TS 24.501 §4.4.2.3, §9.11.2.6, TS 33.501 §6.9.2.3.4, #1041):
//! the target AMF changes K_AMF or the NAS algorithms without a SECURITY MODE COMMAND.

use nextgsim_crypto::kdf::{derive_kamf_prime, KAMF_PRIME_DIRECTION_HANDOVER};
use nextgsim_nas::security::{verify_container_mac, NasSecurityAlgorithms};
use tracing::info;

use super::{
    alg_in_capability, IntegrityAlgorithm, MmOrchestrator, NasCount, NasKeySetIdentifier,
    NasSecurityContext,
};

/// `K_AMF_change_flag` in the octet with the ngKSI.
const KACF: u8 = 0x10;
/// The uplink NAS COUNT for the K_gNB of a K_AMF that a handover derived (TS 33.501 §6.9.2.3.4).
const COUNT_OF_NEW_KAMF: u32 = u32::MAX;

/// The keys for the AS after a NAS container was taken.
#[derive(Clone, PartialEq, Eq)]
pub struct HandoverKeys {
    /// The K_AMF in use now.
    pub kamf: [u8; 32],
    /// The temporary K_gNB for a `keySetChangeIndicator` that is true (TS 33.501 §6.9.4.4).
    pub security_mode_kgnb: Option<[u8; 32]>,
}

impl std::fmt::Debug for HandoverKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print key material.
        f.debug_struct("HandoverKeys").finish_non_exhaustive()
    }
}

/// What the UE goes back to when the handover fails.
pub(super) struct BeforeHandover {
    sec: NasSecurityContext,
    security_mode_count: Option<u32>,
}

/// The value part of an Intra N1 mode NAS transparent container.
struct Container<'a> {
    mac: [u8; 4],
    /// All octets that the MAC covers, those of a later release too (TS 24.501 §4.4.3.3 NOTE).
    protected: &'a [u8],
    algorithms: NasSecurityAlgorithms,
    ng_ksi: NasKeySetIdentifier,
    has_new_kamf: bool,
    sequence_number: u8,
}

impl<'a> Container<'a> {
    fn read(value: &'a [u8]) -> Result<Self, String> {
        let (mac, protected) = value.split_first_chunk().ok_or("too short")?;
        let [algorithms, key, sequence_number, ..] = *protected else {
            return Err("too short".to_string());
        };
        Ok(Self {
            mac: *mac,
            protected,
            algorithms: NasSecurityAlgorithms::decode(algorithms).map_err(|e| e.to_string())?,
            ng_ksi: NasKeySetIdentifier::decode(key & 0x0F).map_err(|e| e.to_string())?,
            has_new_kamf: key & KACF != 0,
            sequence_number,
        })
    }
}

impl MmOrchestrator {
    /// Takes the security context of the NAS container `value` of a handover command into use,
    /// until [`Self::handover_ended`]. With an error the context in use stays.
    pub fn take_handover_container(&mut self, value: &[u8]) -> Result<HandoverKeys, String> {
        let container = Container::read(value)?;
        let NasSecurityAlgorithms {
            ciphering,
            integrity,
        } = container.algorithms;
        if !self.sec.is_active() || container.ng_ksi != self.sec.nas_ksi() {
            return Err("its ngKSI is not the one in use".to_string());
        }
        let is_null = integrity == IntegrityAlgorithm::Nia0;
        let has_integrity = match is_null {
            true => self.in_emergency_context(),
            false => alg_in_capability(self.identity.ia_cap, integrity as u8),
        };
        if !has_integrity || !alg_in_capability(self.identity.ea_cap, ciphering as u8) {
            return Err(format!(
                "NEA{}/NIA{} is not for this UE",
                ciphering as u8, integrity as u8
            ));
        }
        let count = self.sec.estimate_downlink_count(container.sequence_number);
        if !is_null && !self.sec.is_acceptable_downlink_count(&count) {
            return Err("its downlink NAS COUNT was used before".to_string());
        }

        let mut new = self.sec.clone();
        if container.has_new_kamf {
            let kamf = new.keys().kamf().ok_or("no K_AMF")?;
            let kamf = derive_kamf_prime(kamf, KAMF_PRIME_DIRECTION_HANDOVER, count.to_u32());
            new.keys_mut().set_kamf(&kamf);
        }
        new.derive_nas_keys(ciphering, integrity)
            .map_err(|e| e.to_string())?;
        let keys = new.keys();
        let (kamf, knas_int) = (
            *keys.kamf().ok_or("no K_AMF")?,
            *keys.knas_int().ok_or("no K_NASint")?,
        );
        verify_container_mac(integrity, &knas_int, container.protected, &container.mac)
            .map_err(|e| e.to_string())?;

        // Not again, also after a failed handover (TS 33.501 §6.9.2.3.3).
        self.sec.update_downlink_count(&count);
        if container.has_new_kamf {
            new.reset_counts();
        } else {
            new.update_downlink_count(&count);
        }
        self.before_handover = Some(BeforeHandover {
            sec: std::mem::replace(&mut self.sec, new),
            security_mode_count: self.security_mode_count,
        });
        if container.has_new_kamf {
            self.security_mode_count = Some(COUNT_OF_NEW_KAMF);
        }
        info!(
            "The NAS container of the handover: NEA{}/NIA{}, new K_AMF: {}",
            ciphering as u8, integrity as u8, container.has_new_kamf
        );
        Ok(HandoverKeys {
            kamf,
            security_mode_kgnb: self.security_mode_kgnb(),
        })
    }

    /// The handover with a NAS container has ended. Without success the security context from
    /// before it is in use again, unless another one has replaced the one of the container.
    pub fn handover_ended(&mut self, is_complete: bool) {
        let Some(mut before) = self.before_handover.take() else {
            return;
        };
        if is_complete || !self.sec.is_active() || self.sec.nas_ksi() != before.sec.nas_ksi() {
            return;
        }
        if self.sec.keys().kamf() == before.sec.keys().kamf() {
            // The same keys may have protected messages since: no uplink COUNT twice.
            let used: NasCount = *self.sec.uplink_count();
            before.sec.set_uplink_count(used);
        }
        info!("The handover failed: the NAS security context from before it is in use again");
        self.sec = before.sec;
        self.security_mode_count = before.security_mode_count;
    }
}

#[cfg(test)]
mod tests;
