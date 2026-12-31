//! Non-volatile storage of the 5GMM parameters TS 24.501 Annex C.1 requires
//! the ME to keep across power-off.
//!
//! Annex C.1 names the 5G-GUTI, the last visited registered TAI, the 5GS
//! update status and the 5G NAS security context. Holding them in process
//! memory only means every restart re-registers with a SUCI and runs a fresh
//! primary authentication, so GUTI-first identification (§5.5.1.2.2), native
//! security-context re-use (§4.4.2.1.3) and NAS COUNT continuity are all
//! unobservable — exactly the behaviours a reconnect or load test cares about.
//!
//! The file also has SQN_MS, which a real USIM keeps (TS 33.102 §6.3.3).
//!
//! # This is off by default, and deliberately
//!
//! The snapshot contains K_AMF and the NAS keys derived from it. Writing those
//! to disk is an operator decision, not a default: without
//! [`UeConfig::state_file`] set, nothing is ever written or read and the UE
//! behaves byte-for-byte as before. When it *is* set, the file is created
//! `0600` on Unix.
//!
//! # Why the snapshot is defined here rather than derived on the NAS types
//!
//! `NasSecurityContext` and `UeKeys` deliberately do not implement
//! `Serialize`: a `Serialize` on a type holding K_AMF is one careless
//! `serde_json::to_string` in a log statement away from printing the key. The
//! snapshot is an explicit, separate shape populated through the public
//! accessors, so every field that leaves the security context does so at a
//! site that names it.

use std::path::Path;

use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use nextgsim_nas::ies::ie1::NssaiInclusionMode;
use nextgsim_nas::messages::mm::{Ie5gsMobileIdentity, MobileIdentityType};
use nextgsim_nas::security::{
    CipheringAlgorithm, IntegrityAlgorithm, NasCount, NasSecurityContext, SecurityContextType,
};

use super::UpdateStatus;

/// How many uplink NAS COUNT values one write of the state file covers. A UE that is killed
/// skips at most this many. The AMF takes a step of up to 128, half of the 8-bit sequence number.
pub const UPLINK_COUNT_RESERVE: u32 = 16;

/// The NAS COUNT has 24 bits (TS 24.501 §4.4.3.1).
pub(super) const NAS_COUNT_MAX: u32 = 0x00FF_FFFF;

/// Errors from reading or writing the stored 5GMM state.
#[derive(Debug)]
pub enum StateFileError {
    /// The file could not be read or written.
    Io(std::io::Error),
    /// The file exists but is not a valid snapshot.
    Malformed(String),
}

impl std::fmt::Display for StateFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "state file I/O error: {e}"),
            Self::Malformed(e) => write!(f, "state file is malformed: {e}"),
        }
    }
}

impl std::error::Error for StateFileError {}

/// The 5G NAS security context as stored, per TS 24.501 §4.4.2.1.3.
///
/// The `recent_sequence_numbers` replay window is deliberately NOT stored: it
/// is an anti-replay cache, and restoring an empty one is the conservative
/// choice — a restored context accepts a downlink COUNT it would previously
/// have rejected as a replay, but the stored `downlink_count` still floors
/// what is acceptable, so a replay below the floor is refused regardless.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityContextSnapshot {
    /// NAS key set identifier (ngKSI, 3 bits; 7 = no key available)
    pub ng_ksi: u8,
    /// `true` when the context is native, `false` when mapped from EPS
    pub native: bool,
    /// K_AMF (256-bit)
    pub kamf: Option<[u8; 32]>,
    /// K_AUSF (256-bit)
    pub kausf: Option<[u8; 32]>,
    /// K_SEAF (256-bit)
    pub kseaf: Option<[u8; 32]>,
    /// K_NASint (128-bit)
    pub knas_int: Option<[u8; 16]>,
    /// K_NASenc (128-bit)
    pub knas_enc: Option<[u8; 16]>,
    /// Uplink NAS COUNT as (overflow, sqn): the one for the next message (TS 24.501
    /// §4.4.3.1). It is above all that were used, also while the UE runs
    /// ([`UeStateSnapshot::reserve_uplink_counts`])
    pub uplink_count: (u16, u8),
    /// Downlink NAS COUNT as (overflow, sqn)
    pub downlink_count: (u16, u8),
    /// Selected integrity algorithm (NIA number, 0-3)
    pub integrity_algorithm: u8,
    /// Selected ciphering algorithm (NEA number, 0-3)
    pub ciphering_algorithm: u8,
}

impl SecurityContextSnapshot {
    /// Capture an ACTIVE security context. Returns `None` for a context that
    /// is not active or has no K_AMF: there is nothing worth restoring, and a
    /// half-populated context would be worse than none — the UE would take the
    /// GUTI-first branch believing it has a native context and then fail every
    /// integrity check.
    pub fn capture(sec: &NasSecurityContext) -> Option<Self> {
        // A 5G-IA0 context is the emergency one the UE derived locally, with
        // no K_AMF of an authentication (TS 24.501 §5.4.2.3). It is not a "full
        // native 5G NAS security context" (Annex C.1 d)), and its K_AMF is a
        // placeholder: never stored (#677).
        if !sec.is_active() || sec.integrity_algorithm() == IntegrityAlgorithm::Nia0 {
            return None;
        }
        let keys = sec.keys();
        let kamf = keys.kamf().copied()?;
        Some(Self {
            ng_ksi: sec.ng_ksi(),
            native: sec.tsc() == SecurityContextType::Native,
            kamf: Some(kamf),
            kausf: keys.kausf().copied(),
            kseaf: keys.kseaf().copied(),
            knas_int: keys.knas_int().copied(),
            knas_enc: keys.knas_enc().copied(),
            uplink_count: (sec.uplink_count().overflow, sec.uplink_count().sqn),
            downlink_count: (sec.downlink_count().overflow, sec.downlink_count().sqn),
            integrity_algorithm: sec.integrity_algorithm() as u8,
            ciphering_algorithm: sec.ciphering_algorithm() as u8,
        })
    }

    /// Rebuild an active security context from this snapshot.
    ///
    /// Refuses rather than half-restores when the integrity or ciphering
    /// algorithm number is not one this build implements: silently substituting
    /// NIA0/NEA0 would downgrade the restored context to null security, which
    /// is the opposite of what restoring it is for.
    pub fn restore(&self) -> Result<NasSecurityContext, StateFileError> {
        let integrity = integrity_from_u8(self.integrity_algorithm).ok_or_else(|| {
            StateFileError::Malformed(format!(
                "unknown integrity algorithm NIA{}",
                self.integrity_algorithm
            ))
        })?;
        let ciphering = ciphering_from_u8(self.ciphering_algorithm).ok_or_else(|| {
            StateFileError::Malformed(format!(
                "unknown ciphering algorithm NEA{}",
                self.ciphering_algorithm
            ))
        })?;
        let Some(kamf) = self.kamf else {
            return Err(StateFileError::Malformed(
                "security context without K_AMF".to_string(),
            ));
        };

        let mut sec = NasSecurityContext::new_3gpp();
        sec.set_ng_ksi(self.ng_ksi);
        sec.set_tsc(if self.native {
            SecurityContextType::Native
        } else {
            SecurityContextType::Mapped
        });
        sec.set_algorithms(ciphering, integrity);
        {
            let keys = sec.keys_mut();
            keys.set_kamf(&kamf);
            if let Some(ref k) = self.kausf {
                keys.set_kausf(k);
            }
            if let Some(ref k) = self.kseaf {
                keys.set_kseaf(k);
            }
            if let Some(ref k) = self.knas_int {
                keys.set_knas_int(k);
            }
            if let Some(ref k) = self.knas_enc {
                keys.set_knas_enc(k);
            }
        }
        sec.set_uplink_count(NasCount::new(self.uplink_count.0, self.uplink_count.1));
        sec.set_downlink_count(NasCount::new(self.downlink_count.0, self.downlink_count.1));
        sec.activate();
        Ok(sec)
    }
}

fn integrity_from_u8(n: u8) -> Option<IntegrityAlgorithm> {
    match n {
        0 => Some(IntegrityAlgorithm::Nia0),
        1 => Some(IntegrityAlgorithm::Nia1),
        2 => Some(IntegrityAlgorithm::Nia2),
        3 => Some(IntegrityAlgorithm::Nia3),
        _ => None,
    }
}

fn ciphering_from_u8(n: u8) -> Option<CipheringAlgorithm> {
    match n {
        0 => Some(CipheringAlgorithm::Nea0),
        1 => Some(CipheringAlgorithm::Nea1),
        2 => Some(CipheringAlgorithm::Nea2),
        3 => Some(CipheringAlgorithm::Nea3),
        _ => None,
    }
}

/// The configured NSSAI that a network gave the UE (TS 24.501 §4.6.2.2), with the
/// PLMN or SNPN that it is for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredConfiguredNssai {
    /// The PLMN identity, coded as in a TAI
    pub plmn: [u8; 3],
    /// The NID of an SNPN. `None` for a PLMN
    #[serde(default)]
    pub nid: Option<String>,
    /// The value of the Configured NSSAI IE, mapped S-NSSAIs included
    pub nssai: Vec<u8>,
}

/// The NSSAI inclusion mode for 3GPP access in a PLMN or SNPN (TS 24.501 §4.6.2.3, #1103).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredInclusionMode {
    /// The PLMN identity, coded as in a TAI
    pub plmn: [u8; 3],
    /// The NID of an SNPN. `None` for a PLMN
    #[serde(default)]
    pub nid: Option<String>,
    /// The mode
    pub mode: StoredMode,
}

/// An NSSAI inclusion mode as stored: its letter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StoredMode {
    /// Mode A
    A,
    /// Mode B
    B,
    /// Mode C
    C,
    /// Mode D
    D,
}

impl From<NssaiInclusionMode> for StoredMode {
    fn from(mode: NssaiInclusionMode) -> Self {
        match mode {
            NssaiInclusionMode::A => Self::A,
            NssaiInclusionMode::B => Self::B,
            NssaiInclusionMode::C => Self::C,
            NssaiInclusionMode::D => Self::D,
        }
    }
}

impl From<StoredMode> for NssaiInclusionMode {
    fn from(mode: StoredMode) -> Self {
        match mode {
            StoredMode::A => Self::A,
            StoredMode::B => Self::B,
            StoredMode::C => Self::C,
            StoredMode::D => Self::D,
        }
    }
}

/// The 5GMM parameters TS 24.501 Annex C.1 requires to survive a restart.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UeStateSnapshot {
    /// The assigned 5G-GUTI, as the raw 5GS mobile identity IE value.
    ///
    /// Stored as the IE octets rather than as parsed fields so a GUTI this
    /// build cannot fully parse still round-trips: the identity is opaque to
    /// the UE and is echoed back to the network verbatim.
    pub guti: Option<Vec<u8>>,
    /// The NID of the SNPN that assigned the 5G-GUTI (#860). `None` for a PLMN, and
    /// in a file written before it was kept.
    #[serde(default)]
    pub guti_nid: Option<String>,
    /// The TAI list assigned in the last Registration Accept (IE value).
    pub tai_list: Option<Vec<u8>>,
    /// The last visited registered TAI (PLMN + TAC, 6 octets).
    pub last_visited_tai: Option<[u8; 6]>,
    /// 5GS update status: `U1`, `U2` or `U3` (TS 24.501 §5.1.3.2.2).
    pub update_status: StoredUpdateStatus,
    /// The native 5G NAS security context, when one was active.
    pub security: Option<SecurityContextSnapshot>,
    /// The SUPI of the USIM these parameters belong to. Annex C.1 stores them
    /// in the ME "together with the SUPI from the USIM", and they "can only be
    /// used if the SUPI from the USIM matches the SUPI stored in the
    /// non-volatile memory; else the UE shall delete the 5GMM parameters"
    /// (#686). `None` in a file written before #686, which therefore matches
    /// no SUPI.
    #[serde(default)]
    pub supi: Option<String>,
    /// The TS 24.501 §5.3.20.2 e) counter for "SIM/USIM considered invalid for
    /// GPRS services" events, which the UE keeps "in its non-volatile memory".
    /// 0 in a file written before it was kept.
    #[serde(default)]
    pub usim_invalid_events: u8,
    /// The SNPN-specific attempt counter for 3GPP access (TS 24.501 §5.3.20.3, #1034).
    /// 0 in a file written before it was kept.
    #[serde(default)]
    pub snpn_attempts: u8,
    /// The NID of the SNPN that `usim_invalid_events` and `snpn_attempts` are of. `None`
    /// for a PLMN, and in a file written before it was kept.
    #[serde(default)]
    pub counters_nid: Option<String>,
    /// SQN_MS, the highest SQN that the USIM has accepted (TS 33.102 §6.3.3). The
    /// USIM keeps it over a power-off, so that a challenge is good only once (#861).
    /// 0 in a file written before it was kept.
    #[serde(default)]
    pub sqn_ms: [u8; 6],
    /// The configured NSSAI of each network that sent one (#858). No part of a
    /// registration: it stays when the 5G-GUTI goes. Empty in a file written before
    /// it was kept.
    #[serde(default)]
    pub configured_nssai: Vec<StoredConfiguredNssai>,
    /// The NSSAI inclusion mode of each network that has one (#1103). They stay as the
    /// configured NSSAIs do. Empty in a file written before they were kept.
    #[serde(default)]
    pub inclusion_modes: Vec<StoredInclusionMode>,
    /// What the home network sent to the UE through the AMF (#867). Empty in a file
    /// written before it was kept.
    #[serde(default)]
    pub home_network: StoredHomeNetwork,
}

/// Parameters from the home network: steering of roaming and UE parameters update
/// (TS 24.501 §5.4.5.3.3 d) and i), Annex C.1).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct StoredHomeNetwork {
    /// The highest Counter_SoR accepted with the stored K_AUSF
    pub sor_counter: u16,
    /// The highest Counter_UPU accepted with the stored K_AUSF
    pub upu_counter: u16,
    /// The operator controlled PLMN list, BCD-encoded, the highest priority first.
    /// `None` until a container changed it.
    pub operator_plmns: Option<Vec<[u8; 3]>>,
    /// The default configured NSSAI (NSSAI IE value)
    pub default_configured_nssai: Option<Vec<u8>>,
    /// Whether disaster roaming is enabled in the UE
    pub disaster_roaming_enabled: Option<bool>,
}

/// 5GS update status as stored. A separate enum from [`UpdateStatus`] so the
/// on-disk spelling is stable if the in-memory enum is ever reordered — an
/// integer discriminant written by one build and read as a different state by
/// the next would silently change registration behaviour.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum StoredUpdateStatus {
    /// U1 UPDATED
    #[default]
    #[serde(rename = "U1")]
    Updated,
    /// U2 NOT UPDATED
    #[serde(rename = "U2")]
    NotUpdated,
    /// U3 ROAMING NOT ALLOWED
    #[serde(rename = "U3")]
    RoamingNotAllowed,
}

impl From<UpdateStatus> for StoredUpdateStatus {
    fn from(status: UpdateStatus) -> Self {
        match status {
            UpdateStatus::Updated => Self::Updated,
            UpdateStatus::NotUpdated => Self::NotUpdated,
            UpdateStatus::RoamingNotAllowed => Self::RoamingNotAllowed,
        }
    }
}

impl From<StoredUpdateStatus> for UpdateStatus {
    fn from(status: StoredUpdateStatus) -> Self {
        match status {
            StoredUpdateStatus::Updated => Self::Updated,
            StoredUpdateStatus::NotUpdated => Self::NotUpdated,
            StoredUpdateStatus::RoamingNotAllowed => Self::RoamingNotAllowed,
        }
    }
}

impl UeStateSnapshot {
    /// The stored 5G-GUTI as a 5GS mobile identity IE, if any.
    pub fn guti_ie(&self) -> Option<Ie5gsMobileIdentity> {
        let data = self.guti.as_ref()?;
        // A GUTI mobile identity is type(1) + PLMN(3) + AMF region(1) +
        // AMF set/ptr(2) + 5G-TMSI(4). Anything shorter cannot yield a
        // 5G-S-TMSI for a Service Request, so it is not a usable GUTI.
        if data.len() < 11 {
            warn!(
                "stored 5G-GUTI is {} octets, too short to be one: ignoring",
                data.len()
            );
            return None;
        }
        Some(Ie5gsMobileIdentity::new(
            MobileIdentityType::Guti,
            data.clone(),
        ))
    }

    /// Whether this snapshot carries anything worth writing.
    ///
    /// A snapshot with no GUTI and no security context would produce a file
    /// whose only effect on the next start is a SUCI registration — which is
    /// what happens with no file at all — so it is not written. `sqn_ms` alone does
    /// not count: it has its own writes ([`Self::store_sqn_ms`]).
    pub fn is_empty(&self) -> bool {
        self.guti.is_none()
            && self.security.is_none()
            && self.usim_invalid_events == 0
            && self.snpn_attempts == 0
    }

    /// Read a snapshot from `path`.
    ///
    /// A missing file is `Ok(None)`: a first run is not an error. A file that
    /// exists but does not parse is an `Err`, never a silently fresh state —
    /// see [`Self::store`] for why that distinction is load-bearing.
    pub fn load(path: &Path) -> Result<Option<Self>, StateFileError> {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(StateFileError::Io(e)),
        };
        // Without the text of the error, which can quote a value of the file, and the
        // callers log it
        let snapshot: Self = serde_json::from_slice(&bytes).map_err(|e| {
            StateFileError::Malformed(format!(
                "{:?} error in line {}, column {}",
                e.classify(),
                e.line(),
                e.column()
            ))
        })?;
        Ok(Some(snapshot))
    }

    /// Write this snapshot to `path`, creating parent directories, and set
    /// `0600` on Unix.
    ///
    /// The snapshot goes to a new file beside it, which is synced and then takes the
    /// name `path`. A UE killed at any point leaves the old file or the new one,
    /// each complete.
    ///
    /// The permissions are applied to the file as CREATED, not afterwards:
    /// setting them after the write leaves a window in which K_AMF is
    /// world-readable.
    pub fn store(&self, path: &Path) -> Result<(), StateFileError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(StateFileError::Io)?;
            }
        }
        let json = serde_json::to_vec_pretty(self)
            .map_err(|e| StateFileError::Malformed(e.to_string()))?;

        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        // A symbolic link stays one: the file that it names is replaced.
        let path = &std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let new = new_file_beside(path);
        let write = || {
            use std::io::Write;
            let mut file = options.open(&new)?;
            file.write_all(&json)?;
            file.sync_all()?;
            std::fs::rename(&new, path)?;
            sync_directory_of(path)
        };
        write().map_err(|e| {
            // Not there any more if the rename was done
            let _ = std::fs::remove_file(&new);
            StateFileError::Io(e)
        })
    }

    /// Write `sqn_ms` of the USIM with `supi` into the file at `path` and leave the
    /// rest of the file as it is. A file that is missing, does not parse or is of
    /// another SUPI is replaced by one with these two alone.
    pub fn store_sqn_ms(path: &Path, supi: &str, sqn_ms: [u8; 6]) -> Result<(), StateFileError> {
        let snapshot = Self::load(path)
            .unwrap_or_else(|e| {
                warn!(
                    "stored 5GMM state at {} not usable ({e}): replaced by the SQN alone",
                    path.display()
                );
                None
            })
            .filter(|snapshot| snapshot.supi.as_deref() == Some(supi))
            .unwrap_or_else(|| Self {
                supi: Some(supi.to_string()),
                ..Self::default()
            });
        Self { sqn_ms, ..snapshot }.store(path)
    }

    /// Before the uplink NAS COUNT of `sec` is used: move the one in the file at `path`
    /// [`UPLINK_COUNT_RESERVE`] ahead, so that a UE that is killed uses none twice. The downlink
    /// one is written with it, the rest of the file stays as it is.
    ///
    /// Gives the stored COUNT. `None` when the file does not have the K_AMF of `sec`, or not any
    /// more: near the wrap of the COUNT (§4.4.3.5) the context is taken out of the file, and a
    /// UE that starts from it is authenticated.
    pub fn reserve_uplink_counts(
        path: &Path,
        sec: &NasSecurityContext,
    ) -> Result<Option<u32>, StateFileError> {
        let Some(mut snapshot) = Self::load(path)? else {
            return Ok(None);
        };
        let Some(stored) = snapshot.security.as_mut() else {
            return Ok(None);
        };
        if stored.kamf.as_ref() != sec.keys().kamf() {
            return Ok(None);
        }
        let ahead = sec.uplink_count().to_u32() + UPLINK_COUNT_RESERVE;
        let reserved = (ahead <= NAS_COUNT_MAX).then_some(ahead);
        if let Some(ahead) = reserved {
            let (up, down) = (NasCount::from_u32(ahead), sec.downlink_count());
            stored.uplink_count = (up.overflow, up.sqn);
            stored.downlink_count = (down.overflow, down.sqn);
        } else {
            snapshot.security = None;
        }
        snapshot.store(path)?;
        Ok(reserved)
    }

    /// Delete the parameters of the registration stored at `path`. SQN_MS, which is
    /// the USIM's, and the configured NSSAIs, which are kept until the network sends
    /// new ones (TS 24.501 §4.6.2.2 a)), stay, with the NSSAI inclusion modes and the SUPI. So does what the home
    /// network sent, without the counters, which go with the K_AUSF.
    pub fn delete_registration(
        path: &Path,
        supi: &str,
        sqn_ms: [u8; 6],
        configured_nssai: &[StoredConfiguredNssai],
        inclusion_modes: &[StoredInclusionMode],
        home_network: &StoredHomeNetwork,
    ) -> Result<(), StateFileError> {
        let home_network = StoredHomeNetwork {
            sor_counter: 0,
            upu_counter: 0,
            ..home_network.clone()
        };
        if sqn_ms == [0; 6]
            && configured_nssai.is_empty()
            && inclusion_modes.is_empty()
            && home_network == StoredHomeNetwork::default()
        {
            return Self::remove(path);
        }
        Self {
            supi: Some(supi.to_string()),
            sqn_ms,
            configured_nssai: configured_nssai.to_vec(),
            inclusion_modes: inclusion_modes.to_vec(),
            home_network,
            ..Self::default()
        }
        .store(path)
    }

    /// Remove what a UE killed in the middle of [`Self::store`] left beside `path`.
    pub fn remove_left_over(path: &Path) {
        let path = &std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let Some(name) = path.file_name().map(|name| name.to_string_lossy()) else {
            return;
        };
        let start = format!("{name}.");
        let Ok(entries) = std::fs::read_dir(directory_of(path)) else {
            return;
        };
        for entry in entries.flatten() {
            let entry_name = entry.file_name();
            let entry_name = entry_name.to_string_lossy();
            let ours = entry_name
                .strip_prefix(start.as_str())
                .and_then(|rest| rest.strip_suffix(NEW_FILE_SUFFIX))
                .is_some_and(|id| id.chars().all(|c| c.is_ascii_digit() || c == '-'));
            let old = entry
                .metadata()
                .and_then(|metadata| metadata.modified())
                .is_ok_and(|at| at.elapsed().is_ok_and(|age| age >= LEFT_OVER_AFTER));
            if ours && old {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    /// Remove the stored state at `path`. A missing file is success.
    ///
    /// Called when the registration context is deleted, so a subsequent
    /// restart cannot present a 5G-GUTI or reuse a security context the UE has
    /// been told to forget (TS 24.501 §5.5.1.2.5 / §5.6.1.5).
    pub fn remove(path: &Path) -> Result<(), StateFileError> {
        match std::fs::remove_file(path) {
            Ok(()) => {
                info!("stored 5GMM state removed: {}", path.display());
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(StateFileError::Io(e)),
        }
    }
}

/// The end of the name of a file that a snapshot is written to first.
const NEW_FILE_SUFFIX: &str = ".new";

/// How old a file that a killed UE left behind is before another one removes it. A
/// write takes much less.
const LEFT_OVER_AFTER: std::time::Duration = std::time::Duration::from_secs(60);

/// The file that a snapshot for `path` is written to first: in the same directory,
/// with a name that no other write uses, in this process or in another one.
fn new_file_beside(path: &Path) -> std::path::PathBuf {
    static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let write = WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    let mut name = path.as_os_str().to_owned();
    name.push(format!(
        ".{}-{nanos}-{write}{NEW_FILE_SUFFIX}",
        std::process::id()
    ));
    name.into()
}

/// The directory of `path`.
fn directory_of(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

/// Sync the directory of `path`, so that a rename in it survives a power failure.
#[cfg(unix)]
fn sync_directory_of(path: &Path) -> std::io::Result<()> {
    std::fs::File::open(directory_of(path))?.sync_all()
}

#[cfg(not(unix))]
fn sync_directory_of(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A per-test subdirectory, so the tests also exercise `store`'s
    /// parent-directory creation. PID- and nanosecond-tagged because these
    /// tests run concurrently in one process and a shared path would make them
    /// race each other rather than test the code.
    fn temp_path(name: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir()
            .join(format!(
                "nextgsim-ue-state-{}-{name}-{nanos}",
                std::process::id()
            ))
            .join("state.json")
    }

    fn sample_security() -> SecurityContextSnapshot {
        SecurityContextSnapshot {
            ng_ksi: 3,
            native: true,
            kamf: Some([0xA5; 32]),
            kausf: Some([0x11; 32]),
            kseaf: Some([0x22; 32]),
            knas_int: Some([0x33; 16]),
            knas_enc: Some([0x44; 16]),
            uplink_count: (2, 7),
            downlink_count: (1, 9),
            integrity_algorithm: 2,
            ciphering_algorithm: 1,
        }
    }

    fn sample_snapshot() -> UeStateSnapshot {
        let mut guti = vec![0xF2, 0x99, 0xF9, 0x07, 0x01, 0x00, 0x40];
        guti.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        UeStateSnapshot {
            home_network: StoredHomeNetwork {
                sor_counter: 3,
                operator_plmns: Some(vec![[0x99, 0xF9, 0x07]]),
                ..StoredHomeNetwork::default()
            },
            guti: Some(guti),
            guti_nid: Some("7AB01234567".to_string()),
            tai_list: Some(vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]),
            last_visited_tai: Some([0x99, 0xF9, 0x07, 0x00, 0x00, 0x01]),
            update_status: StoredUpdateStatus::Updated,
            security: Some(sample_security()),
            supi: Some("999700000000001".to_string()),
            usim_invalid_events: 2,
            snpn_attempts: 3,
            counters_nid: Some("7AB01234567".to_string()),
            sqn_ms: [0, 0, 0, 0, 1, 0x20],
            configured_nssai: vec![StoredConfiguredNssai {
                plmn: [0x99, 0xF9, 0x07],
                nid: Some("7AB01234567".to_string()),
                nssai: vec![0x01, 0x01, 0x04, 0x02, 0x00, 0x00, 0x07],
            }],
            inclusion_modes: vec![StoredInclusionMode {
                plmn: [0x99, 0xF9, 0x07],
                nid: Some("7AB01234567".to_string()),
                mode: StoredMode::C,
            }],
        }
    }

    /// TS 24.501 §5.3.20.2: the event counter is kept in non-volatile memory.
    /// A file without it parses with 0, and one holding only it is not empty.
    ///
    /// REVERT-VERIFIED: without the counter in `is_empty`, this fails at "a
    /// counter alone is kept".
    #[test]
    fn the_usim_invalid_event_counter_is_kept_in_the_file() {
        let json = r#"{"guti":null,"tai_list":null,"last_visited_tai":null,
            "update_status":"U1","security":null,"supi":"999700000000001"}"#;
        let snapshot: UeStateSnapshot = serde_json::from_str(json).unwrap();
        assert_eq!(snapshot.usim_invalid_events, 0);
        assert_eq!(snapshot.sqn_ms, [0; 6]);
        assert_eq!(snapshot.guti_nid, None);
        assert!(snapshot.is_empty());
        let counted = UeStateSnapshot {
            usim_invalid_events: 1,
            ..snapshot
        };
        assert!(!counted.is_empty(), "a counter alone is kept");
    }

    #[test]
    fn a_snapshot_round_trips_through_a_file() {
        let path = temp_path("roundtrip");
        let snapshot = sample_snapshot();
        snapshot.store(&path).expect("store");

        let loaded = UeStateSnapshot::load(&path)
            .expect("load")
            .expect("the file exists");
        assert_eq!(loaded, snapshot, "every Annex C.1 field must survive");
        UeStateSnapshot::remove(&path).expect("remove");
    }

    /// The security context must come back ACTIVE with its COUNTs intact —
    /// that is the whole point of storing it. A context restored inactive
    /// would take the SUCI branch anyway, and one restored with zeroed COUNTs
    /// would replay NAS sequence numbers the network has already seen.
    #[test]
    fn a_restored_security_context_is_active_with_its_counts() {
        let sec = sample_security().restore().expect("restore");
        assert!(sec.is_active(), "a restored context must be usable");
        assert_eq!(sec.ng_ksi(), 3, "the stored ngKSI is what identifies it");
        assert_eq!(sec.tsc(), SecurityContextType::Native);
        assert_eq!(sec.uplink_count(), &NasCount::new(2, 7));
        assert_eq!(sec.downlink_count(), &NasCount::new(1, 9));
        assert_eq!(sec.keys().kamf(), Some(&[0xA5; 32]));
        assert_eq!(sec.keys().knas_int(), Some(&[0x33; 16]));
        assert_eq!(sec.integrity_algorithm(), IntegrityAlgorithm::Nia2);
        assert_eq!(sec.ciphering_algorithm(), CipheringAlgorithm::Nea1);
    }

    /// An unknown algorithm number is refused, not silently downgraded.
    /// Substituting NIA0/NEA0 would turn a restored context into null
    /// security — worse than not restoring at all.
    #[test]
    fn an_unknown_algorithm_is_refused_rather_than_downgraded() {
        let mut snap = sample_security();
        snap.integrity_algorithm = 9;
        assert!(matches!(
            snap.restore(),
            Err(StateFileError::Malformed(ref m)) if m.contains("NIA9")
        ));

        let mut snap = sample_security();
        snap.ciphering_algorithm = 7;
        assert!(matches!(
            snap.restore(),
            Err(StateFileError::Malformed(ref m)) if m.contains("NEA7")
        ));
    }

    /// A context with no K_AMF cannot be restored: every NAS key derives from
    /// it, so a context without it authenticates nothing.
    #[test]
    fn a_context_without_kamf_is_refused() {
        let mut snap = sample_security();
        snap.kamf = None;
        assert!(matches!(snap.restore(), Err(StateFileError::Malformed(_))));
    }

    /// An inactive context is not captured. Capturing one would write a file
    /// that makes the next start claim a native context it cannot use. Nor is
    /// a 5G-IA0 one: the emergency context the UE derived locally, whose K_AMF
    /// is a placeholder (TS 24.501 §5.4.2.3, Annex C.1 d), #677).
    ///
    /// REVERT-VERIFIED: with a 5G-IA0 context captured, this fails at "5G-IA0:
    /// not captured".
    #[test]
    fn only_an_active_context_is_captured() {
        let inactive = NasSecurityContext::new_3gpp();
        assert!(!inactive.is_active());
        assert!(SecurityContextSnapshot::capture(&inactive).is_none());

        let mut active = NasSecurityContext::new_3gpp();
        active.keys_mut().set_kamf(&[0x01; 32]);
        active.activate();
        active.set_algorithms(CipheringAlgorithm::Nea2, IntegrityAlgorithm::Nia2);
        assert!(SecurityContextSnapshot::capture(&active).is_some());

        active.set_algorithms(CipheringAlgorithm::Nea0, IntegrityAlgorithm::Nia0);
        assert!(
            SecurityContextSnapshot::capture(&active).is_none(),
            "5G-IA0: not captured"
        );
    }

    /// A missing file is a first run, not a failure; a file that exists and
    /// does not parse is a failure, not a fresh start.
    #[test]
    fn a_missing_file_is_none_and_a_corrupt_one_is_an_error() {
        let path = temp_path("missing");
        assert!(UeStateSnapshot::load(&path)
            .expect("a missing file is not an error")
            .is_none());

        let corrupt = temp_path("corrupt");
        std::fs::create_dir_all(corrupt.parent().unwrap()).unwrap();
        std::fs::write(&corrupt, b"{not json").unwrap();
        assert!(
            matches!(
                UeStateSnapshot::load(&corrupt),
                Err(StateFileError::Malformed(_))
            ),
            "a corrupt file must not read as a fresh state"
        );
        UeStateSnapshot::remove(&corrupt).expect("remove");
    }

    /// The file holds K_AMF, so it is owner-only from the moment it exists.
    #[cfg(unix)]
    #[test]
    fn the_state_file_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let path = temp_path("perms");
        sample_snapshot().store(&path).expect("store");
        let mode = std::fs::metadata(&path)
            .expect("metadata")
            .permissions()
            .mode();
        assert_eq!(
            mode & 0o777,
            0o600,
            "K_AMF must not be group/world readable"
        );
        UeStateSnapshot::remove(&path).expect("remove");
    }

    /// #861: a write of SQN_MS leaves the rest of the file; what is not a file of
    /// this USIM is replaced.
    #[test]
    fn sqn_ms_is_written_beside_the_rest_861() {
        let path = temp_path("sqn-861");
        let sqn_ms = [0, 0, 0, 0, 2, 0x40];
        let supi = sample_snapshot().supi.unwrap();
        let alone = UeStateSnapshot {
            supi: Some(supi.clone()),
            sqn_ms,
            ..Default::default()
        };
        let load = || UeStateSnapshot::load(&path).unwrap();

        UeStateSnapshot::store_sqn_ms(&path, &supi, sqn_ms).unwrap();
        assert_eq!(load(), Some(alone.clone()), "no file before");

        sample_snapshot().store(&path).unwrap();
        UeStateSnapshot::store_sqn_ms(&path, &supi, sqn_ms).unwrap();
        let expected = UeStateSnapshot {
            sqn_ms,
            ..sample_snapshot()
        };
        assert_eq!(load(), Some(expected));

        let other = UeStateSnapshot {
            supi: Some("999700000000002".to_string()),
            ..sample_snapshot()
        };
        other.store(&path).unwrap();
        UeStateSnapshot::store_sqn_ms(&path, &supi, sqn_ms).unwrap();
        assert_eq!(load(), Some(alone.clone()), "another USIM's file");

        std::fs::write(&path, b"{").unwrap();
        UeStateSnapshot::store_sqn_ms(&path, &supi, sqn_ms).unwrap();
        assert_eq!(load(), Some(alone.clone()), "a damaged file");

        sample_snapshot().store(&path).unwrap();
        UeStateSnapshot::delete_registration(
            &path,
            &supi,
            sqn_ms,
            &[],
            &[],
            &StoredHomeNetwork::default(),
        )
        .unwrap();
        assert_eq!(load(), Some(alone), "only SQN_MS is kept");
        let configured = sample_snapshot().configured_nssai;
        let modes = sample_snapshot().inclusion_modes;
        UeStateSnapshot::delete_registration(
            &path,
            &supi,
            [0; 6],
            &configured,
            &modes,
            &StoredHomeNetwork::default(),
        )
        .unwrap();
        let expected = UeStateSnapshot {
            supi: Some(supi.clone()),
            configured_nssai: configured,
            inclusion_modes: modes,
            ..UeStateSnapshot::default()
        };
        assert_eq!(
            load(),
            Some(expected),
            "the configured NSSAIs and the modes are kept"
        );
        UeStateSnapshot::delete_registration(
            &path,
            &supi,
            [0; 6],
            &[],
            &[],
            &StoredHomeNetwork::default(),
        )
        .unwrap();
        assert_eq!(load(), None, "nothing to keep");
    }

    fn files_beside(path: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// #861: a write that fails leaves the old file as it was, and nothing beside it.
    #[cfg(unix)]
    #[test]
    fn a_failed_write_leaves_the_old_file_861() {
        use std::os::unix::fs::PermissionsExt;
        let path = temp_path("failed-861");
        let directory = path.parent().unwrap();
        let allow = |mode| {
            std::fs::set_permissions(directory, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        sample_snapshot().store(&path).unwrap();
        assert_eq!(files_beside(&path), ["state.json"]);

        allow(0o500);
        // Permissions do not hold for root
        let enforced = std::fs::File::create(directory.join("probe")).is_err();
        if enforced {
            assert!(UeStateSnapshot::store_sqn_ms(&path, "999700000000001", [1; 6]).is_err());
            assert_eq!(
                UeStateSnapshot::load(&path).unwrap(),
                Some(sample_snapshot())
            );
            assert_eq!(files_beside(&path), ["state.json"]);
        }
        allow(0o700);
        let _ = std::fs::remove_file(directory.join("probe"));

        // The write works and the rename fails
        let taken = directory.join("taken");
        std::fs::create_dir(&taken).unwrap();
        assert!(sample_snapshot().store(&taken).is_err());
        assert_eq!(files_beside(&path), ["state.json", "taken"]);
        std::fs::remove_dir_all(directory).unwrap();
    }

    /// #861: the start of a UE removes what a killed one left beside its file, and
    /// not the file of a write that goes on, nor anything else.
    #[test]
    fn a_left_over_file_is_removed_at_the_start_861() {
        let path = temp_path("left-over-861");
        sample_snapshot().store(&path).unwrap();
        let (old, now) = (new_file_beside(&path), new_file_beside(&path));
        assert_ne!(old, now);
        let other = path.with_file_name("state.json.backup.new");
        for file in [&old, &now, &other] {
            std::fs::write(file, b"{\"guti\": [1, ").unwrap();
        }
        let long_ago = std::time::SystemTime::now() - 2 * LEFT_OVER_AFTER;
        for file in [&old, &other, &path] {
            let file = std::fs::File::options().write(true).open(file).unwrap();
            file.set_modified(long_ago).unwrap();
        }
        UeStateSnapshot::remove_left_over(&path);
        assert!(!old.exists());
        assert!(now.exists() && other.exists());
        assert_eq!(
            UeStateSnapshot::load(&path).unwrap(),
            Some(sample_snapshot())
        );
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    /// #861: a symbolic link as the state file stays one.
    #[cfg(unix)]
    #[test]
    fn a_linked_state_file_is_replaced_at_its_place_861() {
        let path = temp_path("link-861");
        sample_snapshot().store(&path).unwrap();
        let link = path.with_file_name("link.json");
        std::os::unix::fs::symlink("state.json", &link).unwrap();
        UeStateSnapshot::store_sqn_ms(&link, "999700000000001", [1; 6]).unwrap();
        assert!(link.symlink_metadata().unwrap().is_symlink());
        assert_eq!(
            UeStateSnapshot::load(&path).unwrap().unwrap().sqn_ms,
            [1; 6]
        );
        assert_eq!(files_beside(&path), ["link.json", "state.json"]);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    /// #861: the error of a damaged file, which is logged, quotes nothing of it.
    #[test]
    fn the_error_of_a_damaged_file_has_none_of_its_values_861() {
        let path = temp_path("damaged-861");
        sample_snapshot().store(&path).unwrap();
        std::fs::write(&path, br#"{"security": "a5a5a5a5"}"#).unwrap();
        let error = UeStateSnapshot::load(&path).unwrap_err().to_string();
        assert!(error.contains("line 1"), "{error}");
        assert!(!error.contains("a5a5"), "{error}");
        UeStateSnapshot::remove(&path).unwrap();
    }

    /// #861: the file is 0600 also when one with other permissions was there.
    #[cfg(unix)]
    #[test]
    fn a_rewritten_state_file_is_owner_only_861() {
        use std::os::unix::fs::PermissionsExt;
        let path = temp_path("mode-861");
        sample_snapshot().store(&path).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        UeStateSnapshot::store_sqn_ms(&path, "999700000000001", [1; 6]).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        UeStateSnapshot::remove(&path).unwrap();
    }

    /// A GUTI too short to yield a 5G-S-TMSI is ignored rather than handed to
    /// the registration builder, which would slice past the end of it.
    #[test]
    fn a_truncated_stored_guti_is_ignored() {
        let snap = UeStateSnapshot {
            guti: Some(vec![0xF2, 0x99, 0xF9]),
            ..Default::default()
        };
        assert!(snap.guti_ie().is_none());
    }

    /// The on-disk update status is a NAME, so reordering the in-memory enum
    /// cannot silently turn U3 into U1.
    #[test]
    fn the_update_status_is_stored_by_name() {
        let snap = UeStateSnapshot {
            update_status: StoredUpdateStatus::RoamingNotAllowed,
            ..Default::default()
        };
        let json = serde_json::to_string(&snap).unwrap();
        assert!(json.contains("\"U3\""), "got {json}");
        assert_eq!(
            UpdateStatus::from(StoredUpdateStatus::RoamingNotAllowed),
            UpdateStatus::RoamingNotAllowed
        );
    }

    /// #686: a file written before the SUPI was stored still parses, with no
    /// SUPI, so the orchestrator deletes it rather than failing on it.
    #[test]
    fn a_file_without_a_supi_parses_with_none_686() {
        let mut json = serde_json::to_value(sample_snapshot()).unwrap();
        json.as_object_mut().unwrap().remove("supi");
        let snap: UeStateSnapshot = serde_json::from_value(json).expect("parses");
        assert_eq!(snap.supi, None);
        assert_eq!(snap.guti, sample_snapshot().guti);
    }

    /// A snapshot with nothing to restore is not written: the next start would
    /// take the SUCI branch either way, so the file would be noise that also
    /// has to be kept in step.
    #[test]
    fn an_empty_snapshot_is_recognised_as_empty() {
        assert!(UeStateSnapshot::default().is_empty());
        assert!(!sample_snapshot().is_empty());
        assert!(!UeStateSnapshot {
            guti: Some(vec![0xF2]),
            ..Default::default()
        }
        .is_empty());
    }
}
