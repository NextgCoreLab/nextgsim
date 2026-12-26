//! Key derivation functions for 5G security
//!
//! Implements key derivation functions as specified in 3GPP TS 33.501.
//! These functions are used to derive various keys in the 5G security architecture:
//! - KAUSF: Key for AUSF (Authentication Server Function)
//! - KSEAF: Key for SEAF (Security Anchor Function)
//! - KAMF: Key for AMF (Access and Mobility Management Function)
//! - KNASint/KNASenc: Keys for NAS integrity and encryption
//! - `KgNB`: Key for gNB (Next Generation Node B)

use hmac::{Hmac, Mac};
use sha2::Sha256;
use unicode_normalization::UnicodeNormalization;

/// HMAC-SHA256 output size in bytes
pub const HMAC_SHA256_SIZE: usize = 32;

/// Key size for 256-bit keys
pub const KEY_256_SIZE: usize = 32;

/// Key size for 128-bit keys
pub const KEY_128_SIZE: usize = 16;

/// FC values for key derivation as defined in 3GPP TS 33.501 Annex A
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FcValue {
    /// FC = 0x6A: Derivation of KAUSF from CK and IK
    Kausf = 0x6A,
    /// FC = 0x6C: Derivation of KSEAF from KAUSF
    Kseaf = 0x6C,
    /// FC = 0x6D: Derivation of KAMF from KSEAF
    Kamf = 0x6D,
    /// FC = 0x69: Derivation of `KNASint` and `KNASenc` from KAMF
    KnasIntEnc = 0x69,
    /// FC = 0x6E: Derivation of `KgNB` from KAMF
    Kgnb = 0x6E,
    /// FC = 0x6B: Derivation of RES* from CK || IK (5G-AKA, TS 33.501 Annex A.4)
    ResStar = 0x6B,
    /// FC = 0x6F: Derivation of NH (Next Hop) from KAMF and sync input
    /// (TS 33.501 Annex A.10)
    Nh = 0x6F,
    /// FC = 0x70: Derivation of `KNG-RAN*` (`KgNB*`) for the target NG-RAN node on
    /// handover, from the current `KgNB` or a fresh NH (TS 33.501 Annex A.11).
    KngRanStar = 0x70,
    /// FC = 0x72: Derivation of K'AMF from KAMF in mobility (TS 33.501 Annex
    /// A.13).
    KamfPrime = 0x72,
    /// FC = 0x77: SoR-MAC-I_AUSF (TS 33.501 Annex A.17)
    SorMacIausf = 0x77,
    /// FC = 0x78: SoR-MAC-I_UE (TS 33.501 Annex A.18)
    SorMacIue = 0x78,
    /// FC = 0x7B: UPU-MAC-I_AUSF (TS 33.501 Annex A.19)
    UpuMacIausf = 0x7B,
    /// FC = 0x7C: UPU-MAC-I_UE (TS 33.501 Annex A.20)
    UpuMacIue = 0x7C,
}

/// DIRECTION of a K'AMF derivation at idle mode mobility, which takes the
/// uplink NAS COUNT (TS 33.501 Annex A.13).
pub const KAMF_PRIME_DIRECTION_IDLE_MOBILITY: u8 = 0x00;
/// DIRECTION of a K'AMF derivation at handover, which takes the downlink NAS
/// COUNT (TS 33.501 Annex A.13).
pub const KAMF_PRIME_DIRECTION_HANDOVER: u8 = 0x01;

/// Algorithm type distinguisher for NAS key derivation (TS 33.501 A.8)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AlgorithmTypeDistinguisher {
    /// NAS encryption algorithm
    NasEnc = 0x01,
    /// NAS integrity algorithm
    NasInt = 0x02,
    /// RRC encryption algorithm
    RrcEnc = 0x03,
    /// RRC integrity algorithm
    RrcInt = 0x04,
    /// UP encryption algorithm
    UpEnc = 0x05,
    /// UP integrity algorithm
    UpInt = 0x06,
}

/// Compute HMAC-SHA256
///
/// # Arguments
/// * `key` - The HMAC key
/// * `input` - The input data to authenticate
///
/// # Returns
/// 32-byte HMAC-SHA256 output
pub fn hmac_sha256(key: &[u8], input: &[u8]) -> [u8; HMAC_SHA256_SIZE] {
    // HMAC-SHA256 accepts keys of any size, so this should never fail
    let mut mac = Hmac::<Sha256>::new_from_slice(key)
        .unwrap_or_else(|_| unreachable!("HMAC-SHA256 accepts keys of any size"));
    mac.update(input);
    let result = mac.finalize();
    let mut output = [0u8; HMAC_SHA256_SIZE];
    output.copy_from_slice(&result.into_bytes());
    output
}

/// Calculate KDF key using HMAC-SHA256 as specified in 3GPP TS 33.220
///
/// The input string S is constructed as:
/// S = FC || P0 || L0 || P1 || L1 || ... || Pn || Ln
///
/// Where:
/// - FC is a single octet function code
/// - Pi are the input parameters
/// - Li are the lengths of Pi encoded as 2 octets (big-endian)
///
/// # Arguments
/// * `key` - The 256-bit key
/// * `fc` - Function code
/// * `parameters` - Slice of input parameters
///
/// # Returns
/// 32-byte derived key
pub fn calculate_kdf_key(
    key: &[u8; KEY_256_SIZE],
    fc: u8,
    parameters: &[&[u8]],
) -> [u8; KEY_256_SIZE] {
    let mut input = Vec::new();
    input.push(fc);

    for param in parameters {
        input.extend_from_slice(param);
        // Length encoded as 2 octets (big-endian)
        let len = param.len() as u16;
        input.push((len >> 8) as u8);
        input.push((len & 0xff) as u8);
    }

    hmac_sha256(key, &input)
}

/// Calculate PRF' (Pseudo-Random Function Prime) as specified in 3GPP TS 33.501 Annex B
///
/// PRF' is used for key expansion when the output length exceeds 256 bits.
/// It uses HMAC-SHA256 in a counter mode construction.
///
/// # Arguments
/// * `key` - 256-bit key
/// * `input` - Input data
/// * `output_length` - Desired output length in bytes
///
/// # Returns
/// Derived key material of the requested length
///
/// # Panics
/// Panics if `output_length` would require more than 254 rounds
pub fn calculate_prf_prime(
    key: &[u8; KEY_256_SIZE],
    input: &[u8],
    output_length: usize,
) -> Vec<u8> {
    let round = output_length.div_ceil(32); // Ceiling division
    assert!(round > 0 && round <= 254, "Invalid output_length for PRF'");

    let mut t_values: Vec<[u8; HMAC_SHA256_SIZE]> = Vec::with_capacity(round);

    for i in 0..round {
        let mut s = Vec::new();
        if i > 0 {
            s.extend_from_slice(&t_values[i - 1]);
        }
        s.extend_from_slice(input);
        s.push((i + 1) as u8);

        t_values.push(hmac_sha256(key, &s));
    }

    let mut result = Vec::with_capacity(round * HMAC_SHA256_SIZE);
    for t in &t_values {
        result.extend_from_slice(t);
    }
    result.truncate(output_length);
    result
}

/// Derive KAUSF from CK and IK (3GPP TS 33.501 Annex A.2)
///
/// KAUSF = KDF(CK || IK, FC, SN name, SQN ⊕ AK)
///
/// # Arguments
/// * `ck` - 128-bit Cipher Key from AKA
/// * `ik` - 128-bit Integrity Key from AKA
/// * `sn_name` - Serving Network Name (e.g., "5G:mnc001.mcc001.3gppnetwork.org")
/// * `sqn_xor_ak` - SQN XOR AK (6 bytes)
///
/// # Returns
/// 256-bit KAUSF
pub fn derive_kausf(
    ck: &[u8; KEY_128_SIZE],
    ik: &[u8; KEY_128_SIZE],
    sn_name: &[u8],
    sqn_xor_ak: &[u8; 6],
) -> [u8; KEY_256_SIZE] {
    // Concatenate CK || IK to form the 256-bit key
    let mut key = [0u8; KEY_256_SIZE];
    key[..KEY_128_SIZE].copy_from_slice(ck);
    key[KEY_128_SIZE..].copy_from_slice(ik);

    calculate_kdf_key(&key, FcValue::Kausf as u8, &[sn_name, sqn_xor_ak])
}

/// Derive KSEAF from KAUSF (3GPP TS 33.501 Annex A.6)
///
/// KSEAF = KDF(KAUSF, FC, SN name)
///
/// # Arguments
/// * `kausf` - 256-bit KAUSF
/// * `sn_name` - Serving Network Name
///
/// # Returns
/// 256-bit KSEAF
pub fn derive_kseaf(kausf: &[u8; KEY_256_SIZE], sn_name: &[u8]) -> [u8; KEY_256_SIZE] {
    calculate_kdf_key(kausf, FcValue::Kseaf as u8, &[sn_name])
}

/// Derive KAMF from KSEAF (3GPP TS 33.501 Annex A.7)
///
/// KAMF = KDF(KSEAF, FC, SUPI, ABBA)
///
/// # Arguments
/// * `kseaf` - 256-bit KSEAF
/// * `supi` - Subscription Permanent Identifier (as bytes)
/// * `abba` - Anti-Bidding down Between Architectures parameter
///
/// # Returns
/// 256-bit KAMF
pub fn derive_kamf(kseaf: &[u8; KEY_256_SIZE], supi: &[u8], abba: &[u8]) -> [u8; KEY_256_SIZE] {
    calculate_kdf_key(kseaf, FcValue::Kamf as u8, &[supi, abba])
}

/// The 128 least significant bits of a KDF output.
fn low_128(output: [u8; KEY_256_SIZE]) -> [u8; 16] {
    let mut mac = [0; 16];
    mac.copy_from_slice(&output[16..]);
    mac
}

/// SoR-MAC-I_AUSF, with which the home network protects steering of roaming
/// information (3GPP TS 33.501 Annex A.17). `data` is what follows octet 22 of the
/// SOR transparent container; it is no input if there is none.
pub fn sor_mac_iausf(
    kausf: &[u8; KEY_256_SIZE],
    header: u8,
    counter: u16,
    data: &[u8],
) -> [u8; 16] {
    let (header, counter) = ([header], counter.to_be_bytes());
    let parameters: [&[u8]; 3] = [&header, &counter, data];
    let used = if data.is_empty() { 2 } else { 3 };
    low_128(calculate_kdf_key(
        kausf,
        FcValue::SorMacIausf as u8,
        &parameters[..used],
    ))
}

/// SoR-MAC-I_UE, the acknowledgement of the UE (3GPP TS 33.501 Annex A.18).
pub fn sor_mac_iue(kausf: &[u8; KEY_256_SIZE], counter: u16) -> [u8; 16] {
    low_128(calculate_kdf_key(
        kausf,
        FcValue::SorMacIue as u8,
        &[&[0x01], &counter.to_be_bytes()],
    ))
}

/// UPU-MAC-I_AUSF, with which the home network protects a UE parameters update list
/// (3GPP TS 33.501 Annex A.19).
pub fn upu_mac_iausf(kausf: &[u8; KEY_256_SIZE], list: &[u8], counter: u16) -> [u8; 16] {
    low_128(calculate_kdf_key(
        kausf,
        FcValue::UpuMacIausf as u8,
        &[list, &counter.to_be_bytes()],
    ))
}

/// UPU-MAC-I_UE, the acknowledgement of the UE (3GPP TS 33.501 Annex A.20).
pub fn upu_mac_iue(kausf: &[u8; KEY_256_SIZE], counter: u16) -> [u8; 16] {
    low_128(calculate_kdf_key(
        kausf,
        FcValue::UpuMacIue as u8,
        &[&[0x01], &counter.to_be_bytes()],
    ))
}

/// Derive NAS keys (`KNASint` and `KNASenc`) from KAMF (3GPP TS 33.501 Annex A.8)
///
/// KNASint/KNASenc = KDF(KAMF, FC, algorithm type distinguisher, algorithm identity)
///
/// # Arguments
/// * `kamf` - 256-bit KAMF
/// * `algorithm_type` - Algorithm type distinguisher (NAS enc or NAS int)
/// * `algorithm_id` - Algorithm identity (0-7)
///
/// # Returns
/// 128-bit NAS key (lower 128 bits of the KDF output)
pub fn derive_nas_key(
    kamf: &[u8; KEY_256_SIZE],
    algorithm_type: AlgorithmTypeDistinguisher,
    algorithm_id: u8,
) -> [u8; KEY_128_SIZE] {
    let type_byte = [algorithm_type as u8];
    let id_byte = [algorithm_id];

    let kdf_output = calculate_kdf_key(kamf, FcValue::KnasIntEnc as u8, &[&type_byte, &id_byte]);

    // Take the least significant 128 bits (last 16 bytes)
    let mut key = [0u8; KEY_128_SIZE];
    key.copy_from_slice(&kdf_output[KEY_128_SIZE..]);
    key
}

/// Derive `KNASenc` (NAS encryption key) from KAMF
///
/// # Arguments
/// * `kamf` - 256-bit KAMF
/// * `algorithm_id` - NAS encryption algorithm identity (0=NULL, 1=NEA1, 2=NEA2, 3=NEA3)
///
/// # Returns
/// 128-bit `KNASenc`
pub fn derive_knas_enc(kamf: &[u8; KEY_256_SIZE], algorithm_id: u8) -> [u8; KEY_128_SIZE] {
    derive_nas_key(kamf, AlgorithmTypeDistinguisher::NasEnc, algorithm_id)
}

/// Derive `KNASint` (NAS integrity key) from KAMF
///
/// # Arguments
/// * `kamf` - 256-bit KAMF
/// * `algorithm_id` - NAS integrity algorithm identity (0=NULL, 1=NIA1, 2=NIA2, 3=NIA3)
///
/// # Returns
/// 128-bit `KNASint`
pub fn derive_knas_int(kamf: &[u8; KEY_256_SIZE], algorithm_id: u8) -> [u8; KEY_128_SIZE] {
    derive_nas_key(kamf, AlgorithmTypeDistinguisher::NasInt, algorithm_id)
}

/// Derive `KgNB` from KAMF (3GPP TS 33.501 Annex A.9)
///
/// `KgNB` = KDF(KAMF, FC, uplink NAS COUNT, access type distinguisher)
///
/// # Arguments
/// * `kamf` - 256-bit KAMF
/// * `uplink_nas_count` - Uplink NAS COUNT (4 bytes)
/// * `access_type` - Access type distinguisher (0x01 for 3GPP access, 0x02 for non-3GPP access)
///
/// # Returns
/// 256-bit `KgNB`
pub fn derive_kgnb(
    kamf: &[u8; KEY_256_SIZE],
    uplink_nas_count: u32,
    access_type: u8,
) -> [u8; KEY_256_SIZE] {
    let nas_count_bytes = uplink_nas_count.to_be_bytes();
    let access_type_byte = [access_type];

    calculate_kdf_key(
        kamf,
        FcValue::Kgnb as u8,
        &[&nas_count_bytes, &access_type_byte],
    )
}

/// Derive RRC/UP keys from `KgNB` (3GPP TS 33.501 Annex A.8)
///
/// # Arguments
/// * `kgnb` - 256-bit `KgNB`
/// * `algorithm_type` - Algorithm type distinguisher
/// * `algorithm_id` - Algorithm identity
///
/// # Returns
/// 128-bit derived key
pub fn derive_rrc_up_key(
    kgnb: &[u8; KEY_256_SIZE],
    algorithm_type: AlgorithmTypeDistinguisher,
    algorithm_id: u8,
) -> [u8; KEY_128_SIZE] {
    let type_byte = [algorithm_type as u8];
    let id_byte = [algorithm_id];

    let kdf_output = calculate_kdf_key(kgnb, FcValue::KnasIntEnc as u8, &[&type_byte, &id_byte]);

    // Take the least significant 128 bits (last 16 bytes)
    let mut key = [0u8; KEY_128_SIZE];
    key.copy_from_slice(&kdf_output[KEY_128_SIZE..]);
    key
}

/// Derive NH (Next Hop) from KAMF (3GPP TS 33.501 Annex A.10)
///
/// NH = KDF(KAMF, FC, Sync-Input)
///
/// # Arguments
/// * `kamf` - 256-bit KAMF
/// * `sync_input` - Synchronization input (`KgNB` or previous NH, 256 bits)
///
/// # Returns
/// 256-bit NH
pub fn derive_nh(kamf: &[u8; KEY_256_SIZE], sync_input: &[u8; KEY_256_SIZE]) -> [u8; KEY_256_SIZE] {
    calculate_kdf_key(kamf, FcValue::Nh as u8, &[sync_input])
}

/// Derive K'AMF from KAMF in mobility (3GPP TS 33.501 Annex A.13): the
/// horizontal KAMF derivation that a SECURITY MODE COMMAND with the horizontal
/// derivation parameter asks of the UE (TS 24.501 §5.4.2.3, TS 33.501 §6.9.3).
///
/// K'AMF = KDF(KAMF, FC = 0x72, P0 = DIRECTION, P1 = COUNT)
///
/// # Arguments
/// * `kamf` - 256-bit KAMF
/// * `direction` - [`KAMF_PRIME_DIRECTION_IDLE_MOBILITY`] (0x00), with the
///   uplink NAS COUNT of the 3GPP access used in the REGISTRATION REQUEST, or
///   [`KAMF_PRIME_DIRECTION_HANDOVER`] (0x01), with the downlink NAS COUNT
/// * `nas_count` - that NAS COUNT (4 octets, big-endian)
///
/// # Returns
/// 256-bit K'AMF
pub fn derive_kamf_prime(
    kamf: &[u8; KEY_256_SIZE],
    direction: u8,
    nas_count: u32,
) -> [u8; KEY_256_SIZE] {
    calculate_kdf_key(
        kamf,
        FcValue::KamfPrime as u8,
        &[&[direction], &nas_count.to_be_bytes()],
    )
}

/// Which key a `KgNB*` is chained from (TS 33.501 §6.9.2.3.1, issue #39).
///
/// The **only** difference on the wire is the `nextHopChainingCount` the AMF sends
/// with the handover: an NCC the target has not seen before means a fresh NH is
/// available and the derivation is *vertical*; an NCC it already holds means there is
/// no fresh NH and the derivation is *horizontal*, from the currently active `KgNB`.
///
/// Modelled as an enum rather than an `Option<NH>` because the distinction is a
/// **security property**, not a missing value: only the vertical case gives forward
/// security against a compromised source gNB, and a caller that silently fell back to
/// horizontal would lose that with nothing to show for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KgnbStarChaining {
    /// Vertical: chained from a fresh NH the AMF supplied. Forward-secure.
    Vertical,
    /// Horizontal: chained from the currently active `KgNB`, because no fresh NH was
    /// available. A source gNB that knows `KgNB` can compute the target's key.
    Horizontal,
}

/// Length in octets of the ARFCN-DL input to the `KgNB*` derivation
/// (TS 33.501 Annex A.11: P1 is the target `ARFCN-DL`, 3 octets — `ARFCN-ValueNR`
/// spans 0..3279165, which needs 22 bits).
pub const ARFCN_DL_LEN: usize = 3;

/// Derive `KNG-RAN*` (`KgNB*`) for the target NG-RAN node on handover
/// (3GPP TS 33.501 §6.9.2.3.1, Annex A.11).
///
/// `KgNB* = KDF(key, FC=0x70, P0 = target PCI, P1 = target ARFCN-DL)`
///
/// # The `key` argument decides forward security
///
/// Pass the fresh **NH** for a vertical derivation and the current **`KgNB`** for a
/// horizontal one; [`KgnbStarChaining`] exists so a caller states which it meant.
/// This function cannot tell them apart — both are 256-bit keys — which is exactly
/// why the *caller* must decide from the `nextHopChainingCount` the AMF sent and not
/// from whatever key it happens to have.
///
/// # Both ends must agree on the inputs
///
/// The UE derives this too (TS 38.331 §5.3.5.3, on `reconfigurationWithSync`), from
/// the `physCellId` and frequency of the target cell it was told to go to. If the
/// network binds the key to a different PCI or ARFCN than the one it signalled, every
/// PDCP MAC on the target fails and the UE declares handover failure — with no
/// indication that a key, rather than the radio, was the problem.
///
/// # Arguments
/// * `key` - the 256-bit NH (vertical) or current `KgNB` (horizontal)
/// * `target_phys_cell_id` - the target cell's `physCellId` (0..1007)
/// * `target_arfcn_dl` - the target cell's downlink `ARFCN-ValueNR` (0..3279165)
///
/// # Returns
/// The 256-bit `KgNB*` the target NG-RAN node will use as its `KgNB`.
pub fn derive_kgnb_star(
    key: &[u8; KEY_256_SIZE],
    target_phys_cell_id: u16,
    target_arfcn_dl: u32,
) -> [u8; KEY_256_SIZE] {
    let pci_bytes = target_phys_cell_id.to_be_bytes();
    // Three octets, big-endian: the high octet of a `u32` is dropped because
    // ARFCN-ValueNR never reaches it, and Annex A.11 fixes L1 at 3.
    let arfcn_be = target_arfcn_dl.to_be_bytes();
    let arfcn_bytes: [u8; ARFCN_DL_LEN] = [arfcn_be[1], arfcn_be[2], arfcn_be[3]];

    calculate_kdf_key(key, FcValue::KngRanStar as u8, &[&pci_bytes, &arfcn_bytes])
}

/// Derive RES* from CK and IK for 5G-AKA (3GPP TS 33.501 Annex A.4)
///
/// RES* = KDF(CK || IK, FC=0x6B, SN name, RAND, RES)
///
/// Note: for **5G-AKA** the key is the plain CK || IK produced by AKA (TS 33.102).
/// CK' / IK' are an EAP-AKA' concept (RFC 5448 §3.4) and are NOT used on this path;
/// see the `eap_aka_prime` module for the EAP-AKA' transform.
///
/// # Arguments
/// * `ck` - 128-bit Cipher Key from AKA
/// * `ik` - 128-bit Integrity Key from AKA
/// * `sn_name` - Serving Network Name
/// * `rand` - RAND (16 bytes)
/// * `res` - RES from AKA (variable length, typically 8-16 bytes)
///
/// # Returns
/// 128-bit RES* (lower 128 bits of the KDF output)
pub fn derive_res_star(
    ck: &[u8; KEY_128_SIZE],
    ik: &[u8; KEY_128_SIZE],
    sn_name: &[u8],
    rand: &[u8; KEY_128_SIZE],
    res: &[u8],
) -> [u8; KEY_128_SIZE] {
    // Concatenate CK || IK to form the 256-bit key
    let mut key = [0u8; KEY_256_SIZE];
    key[..KEY_128_SIZE].copy_from_slice(ck);
    key[KEY_128_SIZE..].copy_from_slice(ik);

    let kdf_output = calculate_kdf_key(&key, FcValue::ResStar as u8, &[sn_name, rand, res]);

    // Take the least significant 128 bits (last 16 bytes)
    let mut result = [0u8; KEY_128_SIZE];
    result.copy_from_slice(&kdf_output[KEY_128_SIZE..]);
    result
}

/// Encode a string for KDF input as specified in 3GPP TS 33.501 Annex B.2.1.2
///
/// Character strings are first normalized using NFKC (Normalization Form
/// Compatibility Composition) and then encoded to octet strings according
/// to UTF-8 encoding rules.
pub fn encode_kdf_string(s: &str) -> Vec<u8> {
    let normalized: String = s.nfkc().collect();
    normalized.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hmac_sha256() {
        // RFC 4231 Test Case 1
        let key = [0x0b; 20];
        let data = b"Hi There";
        let expected: [u8; 32] = [
            0xb0, 0x34, 0x4c, 0x61, 0xd8, 0xdb, 0x38, 0x53, 0x5c, 0xa8, 0xaf, 0xce, 0xaf, 0x0b,
            0xf1, 0x2b, 0x88, 0x1d, 0xc2, 0x00, 0xc9, 0x83, 0x3d, 0xa7, 0x26, 0xe9, 0x37, 0x6c,
            0x2e, 0x32, 0xcf, 0xf7,
        ];

        let result = hmac_sha256(&key, data);
        assert_eq!(result, expected);
    }

    #[test]
    fn test_hmac_sha256_rfc4231_case2() {
        // RFC 4231 Test Case 2 - Key = "Jefe"
        let key = b"Jefe";
        let data = b"what do ya want for nothing?";
        let expected: [u8; 32] = [
            0x5b, 0xdc, 0xc1, 0x46, 0xbf, 0x60, 0x75, 0x4e, 0x6a, 0x04, 0x24, 0x26, 0x08, 0x95,
            0x75, 0xc7, 0x5a, 0x00, 0x3f, 0x08, 0x9d, 0x27, 0x39, 0x83, 0x9d, 0xec, 0x58, 0xb9,
            0x64, 0xec, 0x38, 0x43,
        ];

        let result = hmac_sha256(key, data);
        assert_eq!(result, expected);
    }

    /// TS 33.501 Annex A.17 to A.20, against HMAC-SHA-256 of the input strings computed
    /// with another implementation (#867).
    #[test]
    fn macs_of_steering_of_roaming_and_parameters_update_867() {
        let kausf: [u8; 32] = std::array::from_fn(|i| i as u8);
        let list = [0x99, 0xF9, 0x07, 0x08, 0x00];
        let update = [0x02, 0x00, 0x02, 0x01, 0x01];
        let cases = [
            (
                sor_mac_iausf(&kausf, 0x0E, 1, &list),
                "57de0bcd27137776164e1fd85ea6ef2f",
            ),
            (
                sor_mac_iausf(&kausf, 0x08, 1, &[]),
                "24fc4033c6cec080186ff68a11eb7db4",
            ),
            (sor_mac_iue(&kausf, 1), "4a67dd7f904e7c8f668238aa702c4a9f"),
            (
                upu_mac_iausf(&kausf, &update, 1),
                "3fd1ddcfdfd23d160a20fb9d54ba031c",
            ),
            (upu_mac_iue(&kausf, 1), "c954bbe60cbf81b3be14051c2b21116c"),
        ];
        for (mac, expected) in cases {
            let hex: String = mac.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(hex, expected);
        }
    }

    #[test]
    fn test_calculate_kdf_key_structure() {
        // Test that the KDF input is constructed correctly
        // S = FC || P0 || L0 || P1 || L1
        let key = [0u8; 32];
        let fc = 0x6C; // KSEAF
        let param1 = b"test";

        let result = calculate_kdf_key(&key, fc, &[param1]);

        // The result should be deterministic for the same inputs
        let result2 = calculate_kdf_key(&key, fc, &[param1]);
        assert_eq!(result, result2);

        // Different FC should produce different result
        let result3 = calculate_kdf_key(&key, 0x6D, &[param1]);
        assert_ne!(result, result3);
    }

    // --- Known-answer vectors (ngsc-01) ---------------------------------------
    //
    // Provenance: TS 33.501 Annex A defines the generic KDF as HMAC-SHA-256
    // (TS 33.220 Annex B) over the input string S = FC || P0 || L0 || ... || Pn
    // || Ln, with Li the 2-octet big-endian length of Pi. 3GPP does NOT publish
    // numeric example outputs for the 5G key hierarchy, so the `expected_*` byte
    // arrays below were produced by an INDEPENDENT RFC 2104 / FIPS-198 HMAC-SHA-256
    // reference (CPython `hashlib`, a different implementation than the `hmac`/
    // `sha2` crates under test) building S exactly per the relevant Annex A clause.
    // The HMAC-SHA-256 primitive itself is independently anchored by the RFC 4231
    // vectors in `test_hmac_sha256*`. These vectors are cross-implementation, NOT
    // self-generated by this crate and NOT sourced from any single 5GC stack.
    // Flipping any byte order (e.g. NAS COUNT to little-endian) or length encoding
    // changes S and breaks these tests.

    #[test]
    fn test_calculate_kdf_key_s_encoding() {
        // Pin S = FC || P0 || L0 byte-for-byte for the KSEAF single-parameter case
        // (TS 33.501 Annex A.6 / TS 33.220 Annex B). sn_name is 32 octets => L0=0x0020.
        let sn_name = b"5G:mnc001.mcc001.3gppnetwork.org";
        let mut hand_built_s: Vec<u8> = vec![0x6c];
        hand_built_s.extend_from_slice(sn_name);
        hand_built_s.push(0x00);
        hand_built_s.push(0x20);

        let expected_s_kseaf: [u8; 35] = [
            0x6c, 0x35, 0x47, 0x3a, 0x6d, 0x6e, 0x63, 0x30, 0x30, 0x31, 0x2e, 0x6d, 0x63, 0x63,
            0x30, 0x30, 0x31, 0x2e, 0x33, 0x67, 0x70, 0x70, 0x6e, 0x65, 0x74, 0x77, 0x6f, 0x72,
            0x6b, 0x2e, 0x6f, 0x72, 0x67, 0x00, 0x20,
        ];
        assert_eq!(hand_built_s.as_slice(), &expected_s_kseaf[..]);

        // calculate_kdf_key must build exactly this S internally: its output for
        // (key, 0x6C, [sn_name]) must equal HMAC-SHA-256(key, hand_built_s).
        let key = [0x33u8; 32];
        assert_eq!(
            calculate_kdf_key(&key, 0x6C, &[sn_name]),
            hmac_sha256(&key, &hand_built_s)
        );
    }

    #[test]
    fn test_calculate_prf_prime_32_bytes() {
        // Test PRF' with 32-byte output (single round)
        let key = [0x01u8; 32];
        let input = b"test input";

        let result = calculate_prf_prime(&key, input, 32);
        assert_eq!(result.len(), 32);

        // Should be deterministic
        let result2 = calculate_prf_prime(&key, input, 32);
        assert_eq!(result, result2);
    }

    #[test]
    fn test_calculate_prf_prime_64_bytes() {
        // Test PRF' with 64-byte output (two rounds)
        let key = [0x02u8; 32];
        let input = b"test input for longer output";

        let result = calculate_prf_prime(&key, input, 64);
        assert_eq!(result.len(), 64);
    }

    #[test]
    fn test_calculate_prf_prime_48_bytes() {
        // Test PRF' with non-aligned output
        let key = [0x03u8; 32];
        let input = b"test";

        let result = calculate_prf_prime(&key, input, 48);
        assert_eq!(result.len(), 48);
    }

    #[test]
    fn test_derive_kausf() {
        // Test KAUSF derivation
        let ck = [0x11u8; 16];
        let ik = [0x22u8; 16];
        let sn_name = b"5G:mnc001.mcc001.3gppnetwork.org";
        let sqn_xor_ak = [0x00, 0x00, 0x00, 0x00, 0x00, 0x01];

        let kausf = derive_kausf(&ck, &ik, sn_name, &sqn_xor_ak);
        assert_eq!(kausf.len(), 32);

        // KAT (TS 33.501 Annex A.2): KAUSF = KDF(CK||IK, 0x6A, sn_name, SQN^AK).
        let expected_kausf: [u8; 32] = [
            0xa6, 0x76, 0x8f, 0x2b, 0x4e, 0x1e, 0x2b, 0x04, 0x1a, 0x50, 0x9f, 0xed, 0xf3, 0xf7,
            0x63, 0x4c, 0xf6, 0xa8, 0xad, 0x95, 0xb9, 0x77, 0xed, 0x77, 0xc2, 0x68, 0xc6, 0xd3,
            0x59, 0xb2, 0x40, 0xbd,
        ];
        assert_eq!(kausf, expected_kausf);

        // Should be deterministic
        let kausf2 = derive_kausf(&ck, &ik, sn_name, &sqn_xor_ak);
        assert_eq!(kausf, kausf2);
    }

    #[test]
    fn test_derive_kseaf() {
        let kausf = [0x33u8; 32];
        let sn_name = b"5G:mnc001.mcc001.3gppnetwork.org";

        let kseaf = derive_kseaf(&kausf, sn_name);
        assert_eq!(kseaf.len(), 32);

        // KAT (TS 33.501 Annex A.6): KSEAF = KDF(KAUSF, 0x6C, sn_name).
        let expected_kseaf: [u8; 32] = [
            0xb3, 0xbe, 0xe1, 0x34, 0x46, 0xe8, 0x96, 0x70, 0x90, 0x5f, 0xa7, 0xf2, 0x74, 0x5e,
            0x2d, 0x23, 0x94, 0x85, 0xa9, 0xd1, 0xfa, 0x1e, 0x88, 0xdb, 0x81, 0x7f, 0x9c, 0x19,
            0xbc, 0x66, 0xa8, 0xb8,
        ];
        assert_eq!(kseaf, expected_kseaf);

        // Different SN name should produce different KSEAF
        let kseaf2 = derive_kseaf(&kausf, b"5G:mnc002.mcc002.3gppnetwork.org");
        assert_ne!(kseaf, kseaf2);
    }

    #[test]
    fn test_derive_kamf() {
        let kseaf = [0x44u8; 32];
        let supi = b"imsi-001010000000001";
        let abba = [0x00, 0x00];

        let kamf = derive_kamf(&kseaf, supi, &abba);
        assert_eq!(kamf.len(), 32);

        // KAT (TS 33.501 Annex A.7): KAMF = KDF(KSEAF, 0x6D, SUPI, ABBA).
        let expected_kamf: [u8; 32] = [
            0xb7, 0x4f, 0x7c, 0x3a, 0x84, 0x32, 0x0f, 0x67, 0x1f, 0x1b, 0xb1, 0x71, 0xad, 0xc8,
            0x12, 0x6f, 0xd1, 0x48, 0xad, 0x0a, 0x5a, 0xfa, 0x75, 0x38, 0x9a, 0x4a, 0x10, 0xa2,
            0x9d, 0x1e, 0x8e, 0xad,
        ];
        assert_eq!(kamf, expected_kamf);

        // Different SUPI should produce different KAMF
        let kamf2 = derive_kamf(&kseaf, b"imsi-001010000000002", &abba);
        assert_ne!(kamf, kamf2);
    }

    #[test]
    fn test_derive_knas_enc() {
        let kamf = [0x55u8; 32];

        // Test with different algorithm IDs
        let knas_enc_null = derive_knas_enc(&kamf, 0);
        let knas_enc_nea1 = derive_knas_enc(&kamf, 1);
        let knas_enc_nea2 = derive_knas_enc(&kamf, 2);
        let knas_enc_nea3 = derive_knas_enc(&kamf, 3);

        assert_eq!(knas_enc_null.len(), 16);
        assert_eq!(knas_enc_nea1.len(), 16);
        assert_eq!(knas_enc_nea2.len(), 16);
        assert_eq!(knas_enc_nea3.len(), 16);

        // KAT (TS 33.501 Annex A.8): KNASenc = LSB128(KDF(KAMF, 0x69, type=0x01, id)).
        // KAMF = 0x55*32, algorithm id = 2 (NEA2).
        let expected_knas_enc: [u8; 16] = [
            0x8e, 0x1a, 0x71, 0x7e, 0x13, 0xd4, 0x9f, 0xff, 0x63, 0x1e, 0x42, 0xe5, 0x00, 0xd5,
            0xf0, 0x2a,
        ];
        assert_eq!(knas_enc_nea2, expected_knas_enc);

        // Different algorithm IDs should produce different keys
        assert_ne!(knas_enc_null, knas_enc_nea1);
        assert_ne!(knas_enc_nea1, knas_enc_nea2);
        assert_ne!(knas_enc_nea2, knas_enc_nea3);
    }

    #[test]
    fn test_derive_knas_int() {
        let kamf = [0x66u8; 32];

        let knas_int_null = derive_knas_int(&kamf, 0);
        let knas_int_nia1 = derive_knas_int(&kamf, 1);
        let knas_int_nia2 = derive_knas_int(&kamf, 2);

        assert_eq!(knas_int_null.len(), 16);
        assert_eq!(knas_int_nia1.len(), 16);
        assert_eq!(knas_int_nia2.len(), 16);

        // KAT (TS 33.501 Annex A.8): KNASint = LSB128(KDF(KAMF, 0x69, type=0x02, id)).
        // KAMF = 0x66*32, algorithm id = 2 (NIA2).
        let expected_knas_int: [u8; 16] = [
            0xad, 0xbb, 0x4d, 0x80, 0x21, 0xb2, 0x00, 0x4c, 0x8e, 0xd7, 0x60, 0xe0, 0xf2, 0xf4,
            0x10, 0x5c,
        ];
        assert_eq!(knas_int_nia2, expected_knas_int);

        // Different algorithm IDs should produce different keys
        assert_ne!(knas_int_null, knas_int_nia1);
        assert_ne!(knas_int_nia1, knas_int_nia2);
    }

    #[test]
    fn test_derive_knas_enc_vs_int() {
        // Encryption and integrity keys should be different even with same algorithm ID
        let kamf = [0x77u8; 32];

        let knas_enc = derive_knas_enc(&kamf, 2);
        let knas_int = derive_knas_int(&kamf, 2);

        assert_ne!(knas_enc, knas_int);
    }

    #[test]
    fn test_derive_kgnb() {
        let kamf = [0x88u8; 32];
        let uplink_nas_count = 0x00000001u32;
        let access_type_3gpp = 0x01u8;

        let kgnb = derive_kgnb(&kamf, uplink_nas_count, access_type_3gpp);
        assert_eq!(kgnb.len(), 32);

        // KAT (TS 33.501 Annex A.9): KgNB = KDF(KAMF, 0x6E, UL-NAS-COUNT[be32], access).
        // KAMF = 0x88*32, COUNT = 1 (big-endian => 00 00 00 01), access = 0x01 (3GPP).
        let expected_kgnb: [u8; 32] = [
            0x02, 0xd8, 0x04, 0x59, 0x21, 0xe2, 0x66, 0xc1, 0xaf, 0x83, 0xa9, 0x29, 0x2f, 0x70,
            0x21, 0xba, 0xc8, 0xca, 0xda, 0xd0, 0xdb, 0x07, 0x3d, 0x02, 0xd3, 0xdd, 0xd6, 0x10,
            0x7f, 0x56, 0x25, 0x7d,
        ];
        assert_eq!(kgnb, expected_kgnb);

        // Different NAS count should produce different KgNB
        let kgnb2 = derive_kgnb(&kamf, 0x00000002, access_type_3gpp);
        assert_ne!(kgnb, kgnb2);

        // Different access type should produce different KgNB
        let kgnb3 = derive_kgnb(&kamf, uplink_nas_count, 0x02);
        assert_ne!(kgnb, kgnb3);
    }

    #[test]
    fn test_derive_rrc_up_key() {
        let kgnb = [0x99u8; 32];

        let krrc_enc = derive_rrc_up_key(&kgnb, AlgorithmTypeDistinguisher::RrcEnc, 2);
        let krrc_int = derive_rrc_up_key(&kgnb, AlgorithmTypeDistinguisher::RrcInt, 2);
        let kup_enc = derive_rrc_up_key(&kgnb, AlgorithmTypeDistinguisher::UpEnc, 2);
        let kup_int = derive_rrc_up_key(&kgnb, AlgorithmTypeDistinguisher::UpInt, 2);

        assert_eq!(krrc_enc.len(), 16);
        assert_eq!(krrc_int.len(), 16);
        assert_eq!(kup_enc.len(), 16);
        assert_eq!(kup_int.len(), 16);

        // All keys should be different
        assert_ne!(krrc_enc, krrc_int);
        assert_ne!(krrc_enc, kup_enc);
        assert_ne!(krrc_enc, kup_int);
        assert_ne!(krrc_int, kup_enc);
        assert_ne!(krrc_int, kup_int);
        assert_ne!(kup_enc, kup_int);
    }

    #[test]
    fn test_derive_nh() {
        let kamf = [0xAAu8; 32];
        let kgnb = [0xBBu8; 32];

        let nh = derive_nh(&kamf, &kgnb);
        assert_eq!(nh.len(), 32);

        // KAT (TS 33.501 Annex A.10): NH = KDF(KAMF, 0x6F, SYNC-input[32]).
        // KAMF = 0xAA*32, SYNC-input = 0xBB*32.
        let expected_nh: [u8; 32] = [
            0x87, 0xc5, 0xc9, 0x73, 0x3a, 0x65, 0x18, 0x5a, 0x9a, 0x2e, 0xf6, 0x84, 0xe7, 0x6e,
            0xfe, 0x82, 0xdd, 0x51, 0x76, 0xa1, 0xb8, 0x41, 0x93, 0x8f, 0x39, 0xd9, 0xd8, 0xd9,
            0x80, 0xbd, 0x2d, 0xe7,
        ];
        assert_eq!(nh, expected_nh);

        // NH should be different from both inputs
        assert_ne!(nh, kamf);
        assert_ne!(nh, kgnb);

        // Chained NH derivation
        let nh2 = derive_nh(&kamf, &nh);
        assert_ne!(nh, nh2);
    }

    #[test]
    fn test_derive_res_star() {
        // 5G-AKA: key = CK || IK (plain AKA keys, not CK'/IK').
        let ck = [0xCCu8; 16];
        let ik = [0xDDu8; 16];
        let sn_name = b"5G:mnc001.mcc001.3gppnetwork.org";
        let rand = [0xEEu8; 16];
        let res = [0xFFu8; 8];

        let res_star = derive_res_star(&ck, &ik, sn_name, &rand, &res);
        assert_eq!(res_star.len(), 16);

        // KAT (TS 33.501 Annex A.4): RES* = LSB128(KDF(CK||IK, 0x6B, sn_name, RAND, RES)).
        // CK = 0xCC*16, IK = 0xDD*16, RAND = 0xEE*16, RES = 0xFF*8.
        let expected_res_star: [u8; 16] = [
            0x07, 0xd6, 0x8a, 0x2b, 0xa3, 0x56, 0xc1, 0xb0, 0x27, 0x01, 0x08, 0xeb, 0xc2, 0x95,
            0x64, 0xa7,
        ];
        assert_eq!(res_star, expected_res_star);

        // Different RES should produce different RES*
        let res2 = [0x00u8; 8];
        let res_star2 = derive_res_star(&ck, &ik, sn_name, &rand, &res2);
        assert_ne!(res_star, res_star2);
    }

    #[test]
    fn test_encode_kdf_string() {
        let s = "5G:mnc001.mcc001.3gppnetwork.org";
        let encoded = encode_kdf_string(s);
        assert_eq!(encoded, s.as_bytes());
    }

    #[test]
    fn test_encode_kdf_string_nfkc_normalization() {
        // NFKC should decompose compatibility characters
        // U+2126 (OHM SIGN) -> U+03A9 (GREEK CAPITAL LETTER OMEGA)
        let s_ohm = "\u{2126}";
        let encoded = encode_kdf_string(s_ohm);
        let expected: Vec<u8> = "\u{03A9}".as_bytes().to_vec();
        assert_eq!(encoded, expected);
    }

    #[test]
    fn test_encode_kdf_string_nfkc_fi_ligature() {
        // U+FB01 (LATIN SMALL LIGATURE FI) -> "fi"
        let s = "\u{FB01}";
        let encoded = encode_kdf_string(s);
        assert_eq!(encoded, b"fi");
    }

    #[test]
    fn test_encode_kdf_string_ascii_unchanged() {
        // Pure ASCII should pass through unchanged
        let s = "hello world 12345";
        let encoded = encode_kdf_string(s);
        assert_eq!(encoded, s.as_bytes());
    }

    #[test]
    fn test_full_key_derivation_chain() {
        // Test the full key derivation chain: CK/IK -> KAUSF -> KSEAF -> KAMF -> KNASenc/KNASint -> KgNB
        let ck = [0x01u8; 16];
        let ik = [0x02u8; 16];
        let sn_name = b"5G:mnc001.mcc001.3gppnetwork.org";
        let sqn_xor_ak = [0x00, 0x00, 0x00, 0x00, 0x00, 0x01];
        let supi = b"imsi-001010000000001";
        let abba = [0x00, 0x00];

        // Derive KAUSF
        let kausf = derive_kausf(&ck, &ik, sn_name, &sqn_xor_ak);

        // Derive KSEAF
        let kseaf = derive_kseaf(&kausf, sn_name);

        // Derive KAMF
        let kamf = derive_kamf(&kseaf, supi, &abba);

        // Derive NAS keys
        let knas_enc = derive_knas_enc(&kamf, 2); // NEA2
        let knas_int = derive_knas_int(&kamf, 2); // NIA2

        // Derive KgNB
        let kgnb = derive_kgnb(&kamf, 0, 0x01);

        // All keys should be valid (non-zero)
        assert!(kausf.iter().any(|&b| b != 0));
        assert!(kseaf.iter().any(|&b| b != 0));
        assert!(kamf.iter().any(|&b| b != 0));
        assert!(knas_enc.iter().any(|&b| b != 0));
        assert!(knas_int.iter().any(|&b| b != 0));
        assert!(kgnb.iter().any(|&b| b != 0));

        // KAT: pin the chain endpoints (CK=0x01*16, IK=0x02*16, COUNT=0). A regression
        // in any intermediate FC/encoding propagates to these final bytes.
        let expected_chain_kausf: [u8; 32] = [
            0xa7, 0x59, 0x8d, 0xda, 0xe6, 0xd0, 0x24, 0x1d, 0x24, 0x76, 0x65, 0x9f, 0xb3, 0x30,
            0x82, 0x18, 0x65, 0x70, 0x1e, 0xed, 0xae, 0x2f, 0x2a, 0x2d, 0x65, 0x41, 0x96, 0x43,
            0x06, 0xfe, 0x6e, 0xfe,
        ];
        let expected_chain_knas_enc: [u8; 16] = [
            0x1e, 0x22, 0x77, 0x40, 0xb5, 0x6d, 0xbf, 0x69, 0xd8, 0xc0, 0x2c, 0x46, 0x9e, 0xee,
            0x37, 0x7d,
        ];
        let expected_chain_knas_int: [u8; 16] = [
            0xe6, 0x8f, 0x11, 0x48, 0x2d, 0x32, 0x4a, 0xb3, 0x2c, 0x9a, 0xf9, 0xb7, 0x96, 0x0f,
            0xd3, 0x24,
        ];
        let expected_chain_kgnb: [u8; 32] = [
            0xe4, 0x90, 0x27, 0xc5, 0x76, 0x0f, 0xd7, 0x30, 0x26, 0x3d, 0x03, 0x96, 0x4e, 0x10,
            0xac, 0x2c, 0x7e, 0x8d, 0xa9, 0x57, 0xd6, 0x28, 0xb3, 0xb5, 0x62, 0xb2, 0xc6, 0xef,
            0xfd, 0x93, 0xde, 0x6f,
        ];
        assert_eq!(kausf, expected_chain_kausf);
        assert_eq!(knas_enc, expected_chain_knas_enc);
        assert_eq!(knas_int, expected_chain_knas_int);
        assert_eq!(kgnb, expected_chain_kgnb);
    }

    // ========================================================================
    // KgNB* / KNG-RAN* target-gNB derivation (issue #39, TS 33.501 Annex A.11)
    // ========================================================================

    /// #39, criterion 4: `KgNB*` against a hand-computed vector, for both the
    /// horizontal and the vertical case.
    ///
    /// The expected values are `HMAC-SHA256(key, S)` with
    /// `S = FC(0x70) || PCI || L0(0x0002) || ARFCN-DL || L1(0x0003)` computed
    /// independently, not captured from this implementation — otherwise the test would
    /// agree with whatever the code does, including a wrong FC or a truncated ARFCN.
    #[test]
    fn kgnb_star_matches_a_hand_computed_annex_a11_vector() {
        const PCI: u16 = 407;
        const ARFCN_DL: u32 = 632_448;

        // S = 70 0197 0002 09a680 0003
        let kgnb = [0x5Au8; KEY_256_SIZE];
        let horizontal = derive_kgnb_star(&kgnb, PCI, ARFCN_DL);
        let expected_horizontal: [u8; KEY_256_SIZE] = [
            0x17, 0x44, 0x77, 0xB5, 0x76, 0x93, 0x31, 0xCC, 0xA4, 0x57, 0x44, 0x81, 0xD3, 0xC8,
            0xB5, 0xCF, 0x87, 0xEB, 0x51, 0x3B, 0x20, 0xFF, 0xC3, 0x5A, 0x24, 0x07, 0x1E, 0xE9,
            0x37, 0x08, 0xE6, 0xE6,
        ];
        assert_eq!(
            horizontal, expected_horizontal,
            "horizontal KgNB* = HMAC-SHA256(KgNB, 70 0197 0002 09a680 0003)"
        );

        let nh = [0xA5u8; KEY_256_SIZE];
        let vertical = derive_kgnb_star(&nh, PCI, ARFCN_DL);
        let expected_vertical: [u8; KEY_256_SIZE] = [
            0x09, 0xDA, 0xF5, 0xE1, 0x75, 0xFC, 0x5A, 0x28, 0x7B, 0x5A, 0x80, 0xCC, 0x74, 0x85,
            0x62, 0xE8, 0x15, 0xBC, 0xE9, 0x92, 0x9C, 0xB5, 0x68, 0xEA, 0x8D, 0xCA, 0x57, 0x55,
            0x1E, 0x9E, 0x2F, 0xA0,
        ];
        assert_eq!(
            vertical, expected_vertical,
            "vertical KgNB* = HMAC-SHA256(NH, the same S)"
        );
        assert_ne!(
            horizontal, vertical,
            "the two chainings must differ, or forward security is not being provided \
             by the vertical one"
        );
    }

    /// The S string is exactly Annex A.11's, built by hand and compared against the
    /// shared `calculate_kdf_key`. This is what pins FC = 0x70 and the two lengths.
    #[test]
    fn the_kgnb_star_input_string_is_annex_a11s() {
        const PCI: u16 = 407;
        const ARFCN_DL: u32 = 632_448;
        let key = [0x5Au8; KEY_256_SIZE];
        // FC || P0(PCI, 2 octets) || L0 || P1(ARFCN-DL, 3 octets) || L1
        let mut s = vec![FcValue::KngRanStar as u8];
        s.extend_from_slice(&PCI.to_be_bytes());
        s.extend_from_slice(&2u16.to_be_bytes());
        s.extend_from_slice(&[0x09, 0xA6, 0x80]);
        s.extend_from_slice(&3u16.to_be_bytes());
        assert_eq!(
            s,
            vec![0x70, 0x01, 0x97, 0x00, 0x02, 0x09, 0xA6, 0x80, 0x00, 0x03],
            "S = FC || PCI || L0 || ARFCN-DL || L1, exactly Annex A.11's"
        );
        assert_eq!(
            derive_kgnb_star(&key, PCI, ARFCN_DL),
            hmac_sha256(&key, &s),
            "the derivation must be KDF over Annex A.11's S and nothing else"
        );
        assert_eq!(FcValue::KngRanStar as u8, 0x70);
        assert_eq!(ARFCN_DL_LEN, 3);
    }

    /// Both inputs are bound into the key, so a target on a different cell or a
    /// different frequency gets a different `KgNB*`.
    ///
    /// This is the property the handover relies on: without it a captured `KgNB*` would
    /// be valid on every cell the operator runs.
    #[test]
    fn the_target_pci_and_arfcn_both_change_the_key() {
        let key = [0x11u8; KEY_256_SIZE];
        let base = derive_kgnb_star(&key, 100, 632_448);
        assert_ne!(base, derive_kgnb_star(&key, 101, 632_448), "PCI");
        assert_ne!(base, derive_kgnb_star(&key, 100, 632_449), "ARFCN-DL");
        let mut other = key;
        other[0] ^= 0xFF;
        assert_ne!(
            base,
            derive_kgnb_star(&other, 100, 632_448),
            "the key itself"
        );
    }

    /// The ARFCN occupies three octets, so the full `ARFCN-ValueNR` range survives.
    ///
    /// Pinned because a 2-octet P1 would silently truncate every ARFCN above 65535 —
    /// which is most of FR1 — and the two ends would still agree only if they made the
    /// same mistake.
    #[test]
    fn the_full_arfcn_range_reaches_the_derivation() {
        let key = [0x22u8; KEY_256_SIZE];
        // 0x0A0000 and 0x0B0000 differ only above the low 16 bits.
        assert_ne!(
            derive_kgnb_star(&key, 1, 0x0A_0000),
            derive_kgnb_star(&key, 1, 0x0B_0000),
            "a 2-octet ARFCN would make these two frequencies derive the same key"
        );
        // And the top of the ARFCN-ValueNR range is representable.
        let _ = derive_kgnb_star(&key, 1007, 3_279_165);
    }

    /// `KgNB*` is not any of the keys it could be confused with.
    #[test]
    fn kgnb_star_differs_from_the_kgnb_and_nh_it_chains_from() {
        let kamf = [0x33u8; KEY_256_SIZE];
        let kgnb = derive_kgnb(&kamf, 1, 0x01);
        let nh = derive_nh(&kamf, &kgnb);
        let star = derive_kgnb_star(&kgnb, 407, 632_448);
        assert_ne!(star, kgnb, "the target must not reuse the source's KgNB");
        assert_ne!(star, nh, "nor the NH unchanged");
        assert_ne!(
            star,
            derive_kgnb_star(&nh, 407, 632_448),
            "and horizontal must differ from vertical for the same target"
        );
    }

    /// TS 33.501 Annex A.13 (nextgsim #675): K'AMF = HMAC-SHA-256(KAMF, S), S =
    /// 0x72 || DIRECTION || 00 01 || COUNT || 00 04. No 3GPP vector is
    /// published; the expected values were computed apart from this crate, with
    /// Python's `hmac` over that S (`specs/evidence-675/a13.py` in the
    /// workspace). KAMF = 00 01 .. 1f.
    #[test]
    fn test_derive_kamf_prime() {
        let kamf: [u8; 32] = core::array::from_fn(|i| i as u8);
        let hex = |s: &str| -> [u8; 32] {
            core::array::from_fn(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        };
        assert_eq!(
            derive_kamf_prime(&kamf, KAMF_PRIME_DIRECTION_IDLE_MOBILITY, 0x0000_0105),
            hex("3375dcdbfa277f712db45c1999f7b11ec359ad7dc165067654f85d232acb2368"),
            "S = 72 00 0001 00000105 0004"
        );
        assert_eq!(
            derive_kamf_prime(&kamf, KAMF_PRIME_DIRECTION_HANDOVER, 2),
            hex("fc18f831e9ebf05c27cf938de28b0d3cf10c524b2f7c8b45f190f2147b12634e"),
            "S = 72 01 0001 00000002 0004"
        );
    }
}
