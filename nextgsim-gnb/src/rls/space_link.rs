//! The delay of the radio link to a satellite cell (#1066).
//!
//! A radio signal takes milliseconds to a satellite and back; the UDP datagrams that
//! stand for it take none. This holds them for the difference, in both directions, so
//! that only the gNB has to know where the satellite is. A cell on the ground holds
//! nothing.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use bytes::Bytes;
use nextgsim_common::delay_line::DelayLine;
use nextgsim_common::satellite::CellSite;
use nextgsim_common::OctetString;
use nextgsim_rls::{codec, RlsMessage};
use tracing::warn;

/// What each direction holds at most. 300 ms at 1 Gbit/s are 37.5 MB.
const MAX_PACKETS: usize = 65_536;
const MAX_OCTETS: usize = 64 * 1024 * 1024;

/// The UEs whose place is kept, and for how long after their last heartbeat.
const MAX_PLACES: usize = 4096;
const PLACE_LIFETIME: Duration = Duration::from_secs(10);

/// The datagrams on their way between the UEs and the satellite. A flow is one UE:
/// its datagrams never overtake each other, also when the way gets shorter.
pub(super) struct SpaceLink {
    site: CellSite,
    uplink: DelayLine<OctetString, SocketAddr>,
    downlink: DelayLine<Bytes, SocketAddr>,
    /// Where each UE said it is, ECEF metres, and when
    places: HashMap<SocketAddr, ([f64; 3], Instant)>,
}

impl SpaceLink {
    pub(super) fn new(site: CellSite) -> Self {
        Self {
            site,
            uplink: DelayLine::new(MAX_PACKETS, MAX_OCTETS),
            downlink: DelayLine::new(MAX_PACKETS, MAX_OCTETS),
            places: HashMap::new(),
        }
    }

    /// How long a datagram from or to `ue` is on its way.
    fn delay(&self, ue: &SocketAddr) -> Duration {
        self.site.satellite().map_or(Duration::ZERO, |satellite| {
            satellite.one_way_delay(self.places.get(ue).map(|(place, _)| *place))
        })
    }

    /// The way of a message to a UE and of its answer.
    pub(super) fn round_trip(&self, ue: &SocketAddr) -> Duration {
        self.delay(ue) * 2
    }

    /// Takes a datagram that `ue` sent at `now`. Returns it if it is there at once.
    pub(super) fn take_uplink(
        &mut self,
        ue: SocketAddr,
        data: OctetString,
        now: Instant,
    ) -> Option<OctetString> {
        if self.site.satellite().is_some() {
            self.note_place(ue, data.data(), now);
        }
        let delay = self.delay(&ue);
        hold(&mut self.uplink, &self.site, ue, data, now, delay)
    }

    /// Takes a datagram for `ue`. Returns it if it goes out at once.
    pub(super) fn take_downlink(
        &mut self,
        ue: SocketAddr,
        data: Bytes,
        now: Instant,
    ) -> Option<Bytes> {
        let delay = self.delay(&ue);
        hold(&mut self.downlink, &self.site, ue, data, now, delay)
    }

    /// When the next uplink datagram arrives.
    pub(super) fn next_uplink(&self) -> Option<Instant> {
        self.uplink.next_due()
    }

    /// When the next downlink datagram arrives.
    pub(super) fn next_downlink(&self) -> Option<Instant> {
        self.downlink.next_due()
    }

    /// An uplink datagram that has arrived at `now`.
    pub(super) fn arrived_uplink(&mut self, now: Instant) -> Option<(SocketAddr, OctetString)> {
        self.uplink.pop_due(now)
    }

    /// A downlink datagram that has arrived at `now`.
    pub(super) fn arrived_downlink(&mut self, now: Instant) -> Option<(SocketAddr, Bytes)> {
        self.downlink.pop_due(now)
    }

    /// Reads where the UE is from its heartbeat, before the delay: the heartbeat
    /// itself is on the way for the time that follows from it.
    fn note_place(&mut self, ue: SocketAddr, data: &[u8], now: Instant) {
        let bytes = Bytes::copy_from_slice(data);
        let Ok(RlsMessage::Heartbeat(heartbeat)) = codec::decode(&bytes) else {
            return;
        };
        self.places
            .retain(|_, (_, heard)| now.saturating_duration_since(*heard) < PLACE_LIFETIME);
        match heartbeat.globe_m {
            Some(m) if self.places.len() < MAX_PLACES || self.places.contains_key(&ue) => {
                self.places.insert(ue, (m.map(f64::from), now));
            }
            _ => {
                self.places.remove(&ue);
            }
        }
    }
}

/// Queues `data`, unless it has no way to go and none of its flow is still queued.
fn hold<P: AsRef<[u8]>>(
    line: &mut DelayLine<P, SocketAddr>,
    site: &CellSite,
    ue: SocketAddr,
    data: P,
    now: Instant,
    delay: Duration,
) -> Option<P> {
    if delay.is_zero() && !line.holds(&ue) {
        return Some(data);
    }
    let len = data.as_ref().len();
    if line.push(now, delay, 0, ue, len, data).is_err() {
        let dropped = site.count_drop();
        if dropped.is_power_of_two() {
            warn!("The queue of the satellite link is full: {dropped} datagram(s) dropped so far");
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_common::geo::GeoLocation;
    use nextgsim_rls::RlsHeartbeat;

    fn ue(port: u16) -> SocketAddr {
        SocketAddr::from(([127, 0, 0, 1], port))
    }

    fn heartbeat(at: Option<GeoLocation>) -> OctetString {
        OctetString::from_slice(&codec::encode(&RlsMessage::Heartbeat(RlsHeartbeat {
            globe_m: at.map(|at| at.to_ecef().map(|v| v.round() as i32)),
            ..RlsHeartbeat::new(7)
        })))
    }

    fn near(got: Duration, want_ms: f64) {
        let got = got.as_secs_f64() * 1e3;
        assert!((got - want_ms).abs() < 0.01, "{got} ms, not {want_ms} ms");
    }

    #[test]
    fn a_cell_on_the_ground_holds_nothing() {
        let now = Instant::now();
        let mut link = SpaceLink::new(CellSite::default());
        let far = heartbeat(Some(GeoLocation::new(50.0, 100.0, None)));
        assert!(link.take_uplink(ue(1), far, now).is_some());
        assert_eq!(
            link.take_downlink(ue(1), Bytes::from_static(&[1]), now),
            Some(Bytes::from_static(&[1]))
        );
        assert_eq!((link.next_uplink(), link.next_downlink()), (None, None));
        assert_eq!(link.round_trip(&ue(1)), Duration::ZERO);
    }

    #[test]
    fn both_directions_take_the_way_between_the_ue_and_the_satellite() {
        let now = Instant::now();
        let site = CellSite::default();
        site.switch_on(None);
        let mut link = SpaceLink::new(site.clone());

        // A UE that does not say where it is stands right below.
        assert!(link.take_uplink(ue(1), heartbeat(None), now).is_none());
        near(link.next_uplink().unwrap() - now, 2.0014);
        // One a quarter of the globe away counts from its first heartbeat on.
        let aside = heartbeat(Some(GeoLocation::new(0.0, 90.0, None)));
        assert!(link.take_uplink(ue(2), aside, now).is_none());
        let ms = 6_978.137_f64.hypot(6_378.137) / 299.792_458;
        near(link.round_trip(&ue(2)), 2.0 * ms);
        near(link.round_trip(&ue(1)), 2.0 * 2.0014);

        assert!(link
            .take_downlink(ue(2), Bytes::from_static(&[9]), now)
            .is_none());
        let due = link.next_downlink().unwrap();
        near(due - now, ms);
        assert_eq!(link.arrived_downlink(due - Duration::from_micros(1)), None);
        assert_eq!(
            link.arrived_downlink(due),
            Some((ue(2), Bytes::from_static(&[9])))
        );

        // The first UE's arrives first.
        let late = now + Duration::from_secs(1);
        assert_eq!(link.arrived_uplink(late).map(|(from, _)| from), Some(ue(1)));
        assert_eq!(link.arrived_uplink(late).map(|(from, _)| from), Some(ue(2)));
    }

    /// From a GEO satellite to a LEO one and then to the ground: what is sent later
    /// has a shorter way, and still arrives later.
    #[test]
    fn nothing_overtakes_when_the_way_gets_shorter() {
        let now = Instant::now();
        let site = CellSite::default();
        site.switch_on(Some(nextgsim_common::satellite::Orbit::Geo));
        let mut link = SpaceLink::new(site.clone());
        assert!(link
            .take_downlink(ue(1), Bytes::from_static(&[1]), now)
            .is_none());
        site.switch_on(Some(nextgsim_common::satellite::Orbit::Leo));
        assert!(link
            .take_downlink(ue(1), Bytes::from_static(&[2]), now)
            .is_none());
        site.switch_off();
        assert!(link
            .take_downlink(ue(1), Bytes::from_static(&[3]), now)
            .is_none());
        // Another UE has nothing on the way.
        assert_eq!(
            link.take_downlink(ue(2), Bytes::from_static(&[4]), now),
            Some(Bytes::from_static(&[4]))
        );

        near(link.next_downlink().unwrap() - now, 119.369);
        let late = now + Duration::from_millis(120);
        let got: Vec<u8> =
            std::iter::from_fn(|| link.arrived_downlink(late).map(|(_, d)| d[0])).collect();
        assert_eq!(got, [1, 2, 3]);
        assert_eq!(
            link.take_downlink(ue(1), Bytes::from_static(&[5]), late),
            Some(Bytes::from_static(&[5]))
        );
    }

    #[test]
    fn a_full_queue_drops_and_counts() {
        let site = CellSite::default();
        site.switch_on(None);
        let mut line = DelayLine::new(1, 100);
        let now = Instant::now();
        let way = Duration::from_millis(2);
        assert_eq!(hold(&mut line, &site, ue(1), vec![1], now, way), None);
        assert_eq!(hold(&mut line, &site, ue(1), vec![2], now, way), None);
        assert_eq!(line.len(), 1);
        assert!(site.describe().contains("dropped_packets: 1"));
    }

    /// The place is kept for a bounded number of UEs. One of these can still move, and
    /// one that comes later counts as right below.
    #[test]
    fn the_places_are_limited() {
        let site = CellSite::default();
        site.switch_on(None);
        let mut link = SpaceLink::new(site);
        let now = Instant::now();
        for port in 1..=MAX_PLACES as u16 {
            link.places.insert(ue(port), ([0.0; 3], now));
        }
        let aside = || heartbeat(Some(GeoLocation::new(0.0, 90.0, None)));
        let ms = 6_978.137_f64.hypot(6_378.137) / 299.792_458;
        let (one_of_them, later) = (ue(1), ue(MAX_PLACES as u16 + 1));
        let _ = link.take_uplink(later, aside(), now);
        let _ = link.take_uplink(one_of_them, aside(), now);
        assert_eq!(link.places.len(), MAX_PLACES);
        near(link.round_trip(&later), 2.0 * 2.0014);
        near(link.round_trip(&one_of_them), 2.0 * ms);
    }

    #[test]
    fn the_place_of_a_ue_is_forgotten_with_its_heartbeats() {
        let site = CellSite::default();
        site.switch_on(None);
        let mut link = SpaceLink::new(site);
        let now = Instant::now();
        let aside = heartbeat(Some(GeoLocation::new(0.0, 90.0, None)));
        let _ = link.take_uplink(ue(1), aside, now);
        assert_eq!(link.places.len(), 1);
        let _ = link.take_uplink(ue(2), heartbeat(None), now + PLACE_LIFETIME);
        assert!(link.places.is_empty());
    }
}
