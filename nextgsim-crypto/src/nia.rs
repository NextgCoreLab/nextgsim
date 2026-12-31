//! NIA (5G integrity algorithms) implementations
//!
//! This module implements the 5G NAS integrity algorithms:
//! - NIA1: SNOW3G-based integrity (128-EIA1)
//! - NIA2: AES-CMAC based integrity (128-EIA2)
//! - NIA3: ZUC-based integrity (128-EIA3)
//!
//! Reference: 3GPP TS 33.501, TS 33.401, TS 35.222, and TS 35.223

use aes::Aes128;
use cmac::{Cmac, Mac};
use zuc::ZUC128;

use crate::snow3g::uia2_f9;

/// Key size in bytes (128 bits)
pub const KEY_SIZE: usize = 16;

/// MAC size in bytes (32 bits)
pub const MAC_SIZE: usize = 4;

/// NIA1 (128-EIA1) - SNOW3G-based integrity algorithm
///
/// Implements the 5G integrity algorithm NIA1 as specified in 3GPP TS 33.501
/// and TS 35.222. NIA1 uses the SNOW3G stream cipher to generate a MAC.
///
/// # Parameters
/// - `count`: 32-bit counter value (NAS COUNT or PDCP COUNT)
/// - `bearer`: 5-bit bearer identity (0-31)
/// - `direction`: 1-bit direction (0 = uplink, 1 = downlink)
/// - `key`: 128-bit integrity key (`KNASint` or `KUPint`)
/// - `data`: Message data to authenticate
///
/// # Returns
/// 32-bit MAC (Message Authentication Code)
///
/// # Note
/// NIA1 is equivalent to 128-EIA1 (UIA2/F9) with the FRESH value
/// constructed from BEARER and padded with zeros.
pub fn nia1_compute_mac(
    count: u32,
    bearer: u8,
    direction: u8,
    key: &[u8; KEY_SIZE],
    data: &[u8],
) -> [u8; MAC_SIZE] {
    // For NIA1, the FRESH value is constructed from BEARER
    // FRESH = BEARER || 0...0 (BEARER in upper 5 bits, rest are zeros)
    // Per 3GPP TS 33.501, the FRESH value includes BEARER in upper bits
    let fresh: u32 = (bearer as u32 & 0x1F) << 27;

    // Length in bits
    let length_bits = (data.len() * 8) as u64;

    // Call the underlying SNOW3G UIA2 (F9) function
    let mac_value = uia2_f9(key, count, fresh, direction as u32, data, length_bits);

    mac_value.to_be_bytes()
}

/// NIA2 (128-EIA2) - AES-CMAC based integrity algorithm
///
/// Implements the 5G integrity algorithm NIA2 as specified in 3GPP TS 33.501.
/// NIA2 uses AES-128-CMAC with a specific input construction.
///
/// # Input Construction
/// The input to CMAC is: COUNT || BEARER || DIRECTION || MESSAGE
/// ```text
/// | COUNT (32 bits) | BEARER (5 bits) | DIRECTION (1 bit) | 0...0 (26 bits) | MESSAGE |
/// ```
///
/// # Parameters
/// - `count`: 32-bit counter value (NAS COUNT or PDCP COUNT)
/// - `bearer`: 5-bit bearer identity (0-31)
/// - `direction`: 1-bit direction (0 = uplink, 1 = downlink)
/// - `key`: 128-bit integrity key (`KNASint` or `KUPint`)
/// - `data`: Message data to authenticate
///
/// # Returns
/// 32-bit MAC (Message Authentication Code)
pub fn nia2_compute_mac(
    count: u32,
    bearer: u8,
    direction: u8,
    key: &[u8; KEY_SIZE],
    data: &[u8],
) -> [u8; MAC_SIZE] {
    // Build the input: COUNT || BEARER || DIRECTION || padding || MESSAGE
    let mut input = Vec::with_capacity(8 + data.len());

    // COUNT: 32 bits (bytes 0-3)
    input.push((count >> 24) as u8);
    input.push((count >> 16) as u8);
    input.push((count >> 8) as u8);
    input.push(count as u8);

    // BEARER (5 bits) + DIRECTION (1 bit) + padding (26 bits) = 32 bits (bytes 4-7)
    // BEARER in bits 7-3, DIRECTION in bit 2, rest are zeros
    input.push(((bearer & 0x1F) << 3) | ((direction & 0x01) << 2));
    input.push(0);
    input.push(0);
    input.push(0);

    // MESSAGE
    input.extend_from_slice(data);

    // Compute CMAC (key is guaranteed to be 16 bytes from function signature)
    let mut mac = Cmac::<Aes128>::new_from_slice(key)
        .unwrap_or_else(|_| unreachable!("Key is guaranteed to be 16 bytes"));
    mac.update(&input);
    let result = mac.finalize().into_bytes();

    // Return first 4 bytes (32-bit MAC)
    let mut mac_out = [0u8; MAC_SIZE];
    mac_out.copy_from_slice(&result[..MAC_SIZE]);
    mac_out
}

/// NIA3 (128-EIA3) - ZUC-based integrity algorithm
///
/// Implements the 5G integrity algorithm NIA3 as specified in 3GPP TS 33.501
/// and TS 35.223. NIA3 uses the ZUC stream cipher to generate a MAC.
///
/// The IV is not the one of NEA3: see `build_nia3_iv`.
///
/// # Algorithm
/// 1. Initialize ZUC with key and IV
/// 2. Generate the keystream words z\[0\] to z\[L-1\], L = ceil((LENGTH + 64) / 32)
/// 3. T = XOR of the 32 keystream bits from bit i on, for each message bit i that is 1
/// 4. T = T XOR the 32 keystream bits from bit LENGTH on
/// 5. MAC = T XOR z\[L-1\]
///
/// # Parameters
/// - `count`: 32-bit counter value (NAS COUNT or PDCP COUNT)
/// - `bearer`: 5-bit bearer identity (0-31)
/// - `direction`: 1-bit direction (0 = uplink, 1 = downlink)
/// - `key`: 128-bit integrity key (`KNASint` or `KUPint`)
/// - `data`: Message data to authenticate
///
/// # Returns
/// 32-bit MAC (Message Authentication Code)
pub fn nia3_compute_mac(
    count: u32,
    bearer: u8,
    direction: u8,
    key: &[u8; KEY_SIZE],
    data: &[u8],
) -> [u8; MAC_SIZE] {
    let iv = build_nia3_iv(count, bearer, direction);
    let mut zuc = ZUC128::new(key, &iv);

    // Length in bits
    let length_bits = data.len() * 8;

    // z[0] to z[L-1]: LENGTH bits, the word at bit LENGTH, and the last word for the MAC
    let l = (length_bits + 64).div_ceil(32);
    let keystream: Vec<u32> = (0..l).map(|_| zuc.generate()).collect();

    let mut t: u32 = 0;

    for i in 0..length_bits {
        // Check if bit i of message is 1
        let byte_idx = i / 8;
        let bit_idx = 7 - (i % 8); // MSB first
        let bit = (data[byte_idx] >> bit_idx) & 1;

        if bit == 1 {
            // Get 32-bit word from keystream starting at bit position i
            t ^= get_word_from_keystream(&keystream, i);
        }
    }

    t ^= get_word_from_keystream(&keystream, length_bits);
    let mac_value = t ^ keystream[l - 1];

    mac_value.to_be_bytes()
}

/// Build the IV for NIA3 from COUNT, BEARER, and DIRECTION
///
/// Not the IV of NEA3: DIRECTION is not beside BEARER, but the top bit of IV\[8\] and IV\[14\].
/// ```text
/// IV[0..3]   = COUNT[0..3]
/// IV[4]      = BEARER || 000
/// IV[5..7]   = 0
/// IV[8]      = COUNT[0] XOR (DIRECTION << 7)
/// IV[9..11]  = COUNT[1..3]
/// IV[12]     = IV[4]
/// IV[13]     = 0
/// IV[14]     = DIRECTION << 7
/// IV[15]     = 0
/// ```
fn build_nia3_iv(count: u32, bearer: u8, direction: u8) -> [u8; 16] {
    let mut iv = [0u8; 16];
    let direction_bit = (direction & 0x01) << 7;

    iv[..4].copy_from_slice(&count.to_be_bytes());
    iv[4] = (bearer & 0x1F) << 3;

    iv.copy_within(..8, 8);
    iv[8] ^= direction_bit;
    iv[14] = direction_bit;

    iv
}

/// Get a 32-bit word from the keystream starting at bit position i
///
/// This extracts 32 consecutive bits from the keystream starting at bit position i.
/// The keystream is treated as a continuous bit stream where each u32 contributes
/// 32 bits in big-endian order.
fn get_word_from_keystream(keystream: &[u32], bit_pos: usize) -> u32 {
    let word_idx = bit_pos / 32;
    let bit_offset = bit_pos % 32;

    if bit_offset == 0 {
        keystream[word_idx]
    } else {
        // Need to combine bits from two consecutive words
        let high_bits = keystream[word_idx] << bit_offset;
        let low_bits = keystream[word_idx + 1] >> (32 - bit_offset);
        high_bits | low_bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nia1_compute_mac_roundtrip() {
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let count = 0x12345678;
        let bearer = 0x0A;
        let direction = 1;
        let data = b"Hello, 5G World!";

        let mac1 = nia1_compute_mac(count, bearer, direction, &key, data);
        let mac2 = nia1_compute_mac(count, bearer, direction, &key, data);

        // Same inputs should produce same MAC
        assert_eq!(mac1, mac2);
    }

    #[test]
    fn test_nia1_different_data_different_mac() {
        let key: [u8; 16] = [0x2b; 16];
        let count = 0;
        let bearer = 0;
        let direction = 0;

        let mac1 = nia1_compute_mac(count, bearer, direction, &key, b"data1");
        let mac2 = nia1_compute_mac(count, bearer, direction, &key, b"data2");

        assert_ne!(mac1, mac2);
    }

    #[test]
    fn test_nia1_different_counts_different_mac() {
        let key: [u8; 16] = [0x2b; 16];
        let data = b"test data";

        let mac1 = nia1_compute_mac(0, 0, 0, &key, data);
        let mac2 = nia1_compute_mac(1, 0, 0, &key, data);

        assert_ne!(mac1, mac2);
    }

    #[test]
    fn test_nia1_different_directions_different_mac() {
        let key: [u8; 16] = [0x2b; 16];
        let data = b"test data";

        let mac1 = nia1_compute_mac(0, 0, 0, &key, data);
        let mac2 = nia1_compute_mac(0, 0, 1, &key, data);

        assert_ne!(mac1, mac2);
    }

    // Note: NIA1 with empty data panics in underlying SNOW3G implementation
    // This is a known limitation

    #[test]
    fn test_build_nia3_iv() {
        let uplink = [
            0x12, 0x34, 0x56, 0x78, 0x50, 0, 0, 0, 0x12, 0x34, 0x56, 0x78, 0x50, 0, 0, 0,
        ];
        assert_eq!(build_nia3_iv(0x12345678, 0x0A, 0), uplink);

        // DIRECTION changes the top bit of octets 8 and 14, and leaves the BEARER octets.
        let downlink = [
            0x12, 0x34, 0x56, 0x78, 0x50, 0, 0, 0, 0x92, 0x34, 0x56, 0x78, 0x50, 0, 0x80, 0,
        ];
        assert_eq!(build_nia3_iv(0x12345678, 0x0A, 1), downlink);
    }

    #[test]
    fn test_build_nia3_iv_zero_values() {
        assert_eq!(build_nia3_iv(0, 0, 0), [0u8; 16]);
    }

    #[test]
    fn test_get_word_from_keystream_aligned() {
        let keystream = vec![0x12345678, 0xABCDEF01, 0x98765432];

        assert_eq!(get_word_from_keystream(&keystream, 0), 0x12345678);
        assert_eq!(get_word_from_keystream(&keystream, 32), 0xABCDEF01);
        assert_eq!(get_word_from_keystream(&keystream, 64), 0x98765432);
    }

    #[test]
    fn test_get_word_from_keystream_unaligned() {
        let keystream = vec![0x12345678, 0xABCDEF01];

        // At bit position 8: take bits 8-39
        // From 0x12345678: bits 8-31 = 0x345678 (24 bits, shifted left by 8)
        // From 0xABCDEF01: bits 0-7 = 0xAB (8 bits)
        // Result: 0x345678AB
        let word = get_word_from_keystream(&keystream, 8);
        assert_eq!(word, 0x345678AB);
    }

    #[test]
    fn test_nia2_compute_mac_roundtrip() {
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let count = 0x12345678;
        let bearer = 0x0A;
        let direction = 1;
        let data = b"Hello, 5G World!";

        let mac1 = nia2_compute_mac(count, bearer, direction, &key, data);
        let mac2 = nia2_compute_mac(count, bearer, direction, &key, data);

        // Same inputs should produce same MAC
        assert_eq!(mac1, mac2);
    }

    #[test]
    fn test_nia2_different_data_different_mac() {
        let key: [u8; 16] = [0x2b; 16];
        let count = 0;
        let bearer = 0;
        let direction = 0;

        let mac1 = nia2_compute_mac(count, bearer, direction, &key, b"data1");
        let mac2 = nia2_compute_mac(count, bearer, direction, &key, b"data2");

        assert_ne!(mac1, mac2);
    }

    /// 128-EIA2 (NIA2) known-answer vector (ngsc-05).
    ///
    /// Provenance: 128-EIA2 (TS 33.501 / TS 33.401 Annex B.2.3) is AES-128-CMAC
    /// (RFC 4493 / NIST SP 800-38B) over the input
    /// `COUNT[0..31] || BEARER[0..4] || DIRECTION || 0^26 || MESSAGE`. 3GPP's
    /// published EIA2 test sets (TS 35.217) include non-octet-aligned message
    /// lengths this octet-API cannot express, so the expected MAC below was
    /// computed by an INDEPENDENT AES-128-CMAC reference that was first verified
    /// against the RFC 4493 §4 published vectors (M0/M16/M40) byte-exact, then
    /// applied to the octet-aligned NIA2 input. Key = the FIPS-197/RFC 4493 AES
    /// test key 2b7e1516 28aed2a6 abf71588 09cf4f3c. Input bytes:
    /// 38a6f056 2c000000 || "Hello, 5G World!"  (BEARER=5, DIRECTION=1 => 0x2c).
    /// A BEARER or DIRECTION swap changes byte 4 and therefore the MAC.
    #[test]
    fn test_nia2_128eia2_kat() {
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let count = 0x38a6_f056u32;
        let bearer = 0x05u8;
        let direction = 1u8;
        let message = b"Hello, 5G World!";

        let mac = nia2_compute_mac(count, bearer, direction, &key, message);
        let expected_mac: [u8; 4] = [0xbc, 0xe7, 0x6d, 0x3f];
        assert_eq!(mac, expected_mac);

        // A BEARER swap must change the MAC (proves BEARER occupies the high 5 bits).
        let mac_bearer = nia2_compute_mac(count, 0x06, direction, &key, message);
        assert_ne!(mac_bearer, expected_mac);
        // A DIRECTION swap must change the MAC (proves DIRECTION occupies bit 2).
        let mac_dir = nia2_compute_mac(count, bearer, 0, &key, message);
        assert_ne!(mac_dir, expected_mac);
    }

    #[test]
    fn test_nia3_compute_mac_roundtrip() {
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let count = 0x12345678;
        let bearer = 0x0A;
        let direction = 1;
        let data = b"Hello, 5G World!";

        let mac1 = nia3_compute_mac(count, bearer, direction, &key, data);
        let mac2 = nia3_compute_mac(count, bearer, direction, &key, data);

        // Same inputs should produce same MAC
        assert_eq!(mac1, mac2);
    }

    #[test]
    fn test_nia3_different_data_different_mac() {
        let key: [u8; 16] = [0x2b; 16];
        let count = 0;
        let bearer = 0;
        let direction = 0;

        let mac1 = nia3_compute_mac(count, bearer, direction, &key, b"data1");
        let mac2 = nia3_compute_mac(count, bearer, direction, &key, b"data2");

        assert_ne!(mac1, mac2);
    }

    #[test]
    fn test_nia3_different_counts_different_mac() {
        let key: [u8; 16] = [0x2b; 16];
        let data = b"test data";

        let mac1 = nia3_compute_mac(0, 0, 0, &key, data);
        let mac2 = nia3_compute_mac(1, 0, 0, &key, data);

        assert_ne!(mac1, mac2);
    }

    #[test]
    fn test_nia3_different_bearers_different_mac() {
        let key: [u8; 16] = [0x2b; 16];
        let data = b"test data";

        let mac1 = nia3_compute_mac(0, 0, 0, &key, data);
        let mac2 = nia3_compute_mac(0, 1, 0, &key, data);

        assert_ne!(mac1, mac2);
    }

    #[test]
    fn test_nia3_different_directions_different_mac() {
        let key: [u8; 16] = [0x2b; 16];
        let data = b"test data";

        let mac1 = nia3_compute_mac(0, 0, 0, &key, data);
        let mac2 = nia3_compute_mac(0, 0, 1, &key, data);

        assert_ne!(mac1, mac2);
    }

    #[test]
    fn test_nia3_empty_data() {
        let key: [u8; 16] = [0x2b; 16];

        // Should not panic on empty data
        let mac = nia3_compute_mac(0, 0, 0, &key, &[]);
        assert_eq!(mac.len(), 4);
    }

    /// Known answers of 128-NIA3 for whole octets.
    ///
    /// Where they come from: the document with the 3GPP test sets of 128-EIA3 (TS 35.223) was
    /// not at hand, so these are not quoted from it. The first value is also the one in the test
    /// of the EIA3 of the nextgcore project, written apart from this one. All of them were
    /// calculated with a third program, with its own ZUC, that gives the ciphertexts of the two
    /// NEA3 tests in `zuc.rs` too.
    #[test]
    fn test_nia3_known_answers() {
        let key: [u8; 16] = [
            0xc9, 0xe6, 0xce, 0xc4, 0x60, 0x7c, 0x72, 0xdb, 0x00, 0x0a, 0xef, 0xa8, 0x83, 0x85,
            0xab, 0x0a,
        ];
        let message: [u8; 73] = [
            0x98, 0x3b, 0x41, 0xd4, 0x7d, 0x78, 0x0c, 0x9e, 0x1a, 0xd1, 0x1d, 0x7e, 0xb7, 0x03,
            0x91, 0xb1, 0xde, 0x0b, 0x35, 0xda, 0x2d, 0xc6, 0x2f, 0x83, 0xe7, 0xb7, 0x8d, 0x63,
            0x06, 0xca, 0x0e, 0xa0, 0x7e, 0x94, 0x1b, 0x7b, 0xe9, 0x13, 0x48, 0xf9, 0xfc, 0xb1,
            0x70, 0xe2, 0x21, 0x7f, 0xec, 0xd9, 0x7f, 0x9f, 0x68, 0xad, 0xb1, 0x6e, 0x5d, 0x7d,
            0x21, 0xe5, 0x69, 0xd2, 0x80, 0xed, 0x77, 0x5c, 0xeb, 0xde, 0x3f, 0x40, 0x93, 0xc5,
            0x38, 0x81, 0x00,
        ];

        // (COUNT, BEARER, DIRECTION, octets of the message, MAC)
        let answers: [(u32, u8, u8, usize, u32); 7] = [
            (0xa94059da, 0x0a, 1, 73, 0x24a842b3),
            (0xa94059da, 0x0a, 0, 73, 0x248554ba),
            (0, 1, 0, 0, 0x8a6a5129),
            (0, 1, 1, 1, 0xa25ca7e2),
            (1, 1, 0, 4, 0xf9922179),
            (0xff000001, 0x1f, 1, 5, 0x7ad57cf1),
            (2, 1, 0, 8, 0x527b8361),
        ];
        for (count, bearer, direction, octets, mac) in answers {
            assert_eq!(
                nia3_compute_mac(count, bearer, direction, &key, &message[..octets]),
                mac.to_be_bytes(),
                "COUNT {count:#x}, BEARER {bearer}, DIRECTION {direction}, {octets} octets"
            );
        }
    }

    /// The MAC goes on after the last message bit: a zero octet at the end changes it.
    #[test]
    fn test_nia3_covers_the_length() {
        let key: [u8; 16] = [0; 16];
        let short = nia3_compute_mac(0, 0, 0, &key, &[0; 3]);
        assert_ne!(short, nia3_compute_mac(0, 0, 0, &key, &[0; 4]));
    }
}
