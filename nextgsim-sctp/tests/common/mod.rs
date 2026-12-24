//! SCTP packets written and read by hand (RFC 9260 §3), for a peer that does what the
//! library's own endpoint would not.

/// CRC32c (Castagnoli, reflected), as RFC 9260 Appendix A computes it.
fn crc32c(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0x82F6_3B78
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// A chunk: type, flags 0x03 (a whole message, for DATA; ignored otherwise), length, value.
pub fn chunk(kind: u8, value: &[u8]) -> Vec<u8> {
    let flags = if kind == 0 { 3 } else { 0 };
    let mut out = vec![kind, flags];
    let len = u16::try_from(4 + value.len()).expect("a chunk of a test is short");
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(value);
    out.resize(out.len().next_multiple_of(4), 0);
    out
}

/// A packet from and to `ports` with the Verification Tag `tag`.
pub fn packet(ports: (u16, u16), tag: u32, chunks: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&ports.0.to_be_bytes());
    out.extend_from_slice(&ports.1.to_be_bytes());
    out.extend_from_slice(&tag.to_be_bytes());
    out.extend_from_slice(&[0; 4]);
    for c in chunks {
        out.extend_from_slice(c);
    }
    let crc = crc32c(&out);
    out[8..12].copy_from_slice(&crc.to_le_bytes());
    out
}

/// The chunks of `packet`: type and value.
pub fn chunks(packet: &[u8]) -> Vec<(u8, Vec<u8>)> {
    let mut found = Vec::new();
    let mut at = 12;
    while at + 4 <= packet.len() {
        let len = usize::from(u16::from_be_bytes([packet[at + 2], packet[at + 3]]));
        if len < 4 || at + len > packet.len() {
            break;
        }
        found.push((packet[at], packet[at + 4..at + len].to_vec()));
        at += len.next_multiple_of(4);
    }
    found
}

/// The big-endian u32 at `at`.
pub fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}
