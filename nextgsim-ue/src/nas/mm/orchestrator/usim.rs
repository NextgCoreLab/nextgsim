//! The authentication function of the USIM (TS 33.102 §6.3.3). The registration uses it, and with
//! `usim-auth` of nr-cli a SIP client that has no key of its own (nextgcore #3866, TS 33.203
//! §6.1). Both networks challenge the same K and the same SQN.

use std::fmt;

use super::*;

/// `usim-auth <RAND> <AUTN>`
#[derive(Clone, PartialEq, Eq)]
pub struct UsimChallenge {
    rand: [u8; 16],
    autn: [u8; 16],
}

impl UsimChallenge {
    /// The challenge in `input`, or `None` if it is another command. An error repeats nothing of
    /// the input.
    #[must_use]
    pub fn parse(input: &str) -> Option<Result<Self, String>> {
        let mut words = input.split_whitespace();
        if !words.next()?.eq_ignore_ascii_case("usim-auth") {
            return None;
        }
        let mut value = || octets(words.next()?);
        let challenge = value().zip(value()).map(|(rand, autn)| Self { rand, autn });
        let challenge = challenge.filter(|_| words.next().is_none());
        Some(challenge.ok_or_else(|| "usage: usim-auth <RAND> <AUTN>, 32 hex digits each".into()))
    }
}

impl fmt::Debug for UsimChallenge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("usim-auth")
    }
}

/// What the USIM says to a challenge. `Debug` shows no value.
#[derive(Clone, PartialEq, Eq)]
pub enum UsimAnswer {
    /// The network is authentic and the challenge is new.
    Success {
        res: [u8; 8],
        ck: [u8; 16],
        ik: [u8; 16],
    },
    /// The SQN is not in the range.
    SynchronisationFailure { auts: Vec<u8> },
    /// The MAC in the AUTN is wrong.
    MacFailure,
}

impl UsimAnswer {
    fn name(&self) -> &'static str {
        match self {
            Self::Success { .. } => "success",
            Self::SynchronisationFailure { .. } => "synchronisation-failure",
            Self::MacFailure => "mac-failure",
        }
    }

    /// One line of JSON, the octets in hex.
    #[must_use]
    pub fn to_json(&self) -> String {
        let result = self.name();
        match self {
            Self::Success { res, ck, ik } => {
                let [res, ck, ik] = [&res[..], ck, ik].map(hex);
                format!(r#"{{"result":"{result}","res":"{res}","ck":"{ck}","ik":"{ik}"}}"#)
            }
            Self::SynchronisationFailure { auts } => {
                format!(r#"{{"result":"{result}","auts":"{}"}}"#, hex(auts))
            }
            Self::MacFailure => format!(r#"{{"result":"{result}"}}"#),
        }
    }
}

impl fmt::Debug for UsimAnswer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

fn hex(octets: &[u8]) -> String {
    octets.iter().map(|octet| format!("{octet:02x}")).collect()
}

fn octets(digits: &str) -> Option<[u8; 16]> {
    let is_hex = digits.len() == 32 && digits.bytes().all(|digit| digit.is_ascii_hexdigit());
    let value = is_hex.then(|| u128::from_str_radix(digits, 16).ok())??;
    Some(value.to_be_bytes())
}

/// The SQN and the AMF field in `autn` = (SQN xor AK) || AMF || MAC, or `None` if the MAC is
/// wrong or `autn` does not have 16 octets.
pub(super) fn open_autn(m: &Milenage, rand: &[u8; 16], autn: &[u8]) -> Option<([u8; 6], [u8; 2])> {
    let (concealed, rest) = autn.split_first_chunk::<6>()?;
    let (amf, mac) = rest.split_first_chunk::<2>()?;
    let ak = m.f5(rand);
    let sqn = std::array::from_fn(|i| concealed[i] ^ ak[i]);
    (m.f1(rand, &sqn, amf) == mac).then_some((sqn, *amf))
}

impl MmOrchestrator {
    /// Gives `challenge` to the USIM for the IMS. Of the registration only the SQN changes.
    ///
    /// # Errors
    /// With IMS off in the configuration, and when the UE has no valid USIM.
    pub fn usim_authenticate(&mut self, challenge: &UsimChallenge) -> Result<UsimAnswer, String> {
        if self.ims_voice().is_none() {
            return Err("IMS is off in the configuration of the UE".into());
        }
        if self.usim_invalid {
            return Err("the UE has no valid USIM".into());
        }
        let rand = &challenge.rand;
        let m = Milenage::new(&self.identity.k, &self.identity.opc);
        let answer = match open_autn(&m, rand, &challenge.autn) {
            None => UsimAnswer::MacFailure,
            Some((sqn, _)) if !self.sqn_in_range(&sqn) => UsimAnswer::SynchronisationFailure {
                auts: self.compute_auts(&m, rand),
            },
            Some((sqn, _)) => {
                self.accept_sqn(sqn);
                UsimAnswer::Success {
                    res: m.f2(rand),
                    ck: m.f3(rand),
                    ik: m.f4(rand),
                }
            }
        };
        info!("Challenge for the IMS: {answer:?}");
        Ok(answer)
    }
}

#[cfg(test)]
mod tests;
