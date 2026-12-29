//! Whether a cell is on a satellite, and where its antenna is (#1066).
//!
//! The gNB's tasks share one [`CellSite`]: `nr-cli` changes it, and the tasks read
//! it when they need it, so SIB19, the timing advance that the UEs calculate from
//! it and the delay of the radio link always come from the same place.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};
use std::time::{Duration, Instant};

use crate::config::{GnbConfig, NtnConfig};
use crate::geo::{distance_m, GeoLocation, Place, MAX_ALTITUDE_M, SPEED_OF_LIGHT_M_S};

/// The lowest altitude of a satellite cell: that of a platform in the stratosphere
/// (TS 38.300 §16.14.1).
pub const MIN_SATELLITE_ALTITUDE_M: f64 = 8_000.0;

/// The kind of satellite, which gives the usual altitude.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orbit {
    /// Low Earth orbit
    Leo,
    /// Medium Earth orbit
    Meo,
    /// Geostationary orbit
    Geo,
    /// High altitude platform
    Haps,
}

impl Orbit {
    /// The usual altitude in metres.
    #[must_use]
    pub fn altitude_m(self) -> f64 {
        match self {
            Self::Leo => 600_000.0,
            Self::Meo => 10_000_000.0,
            Self::Geo => 35_786_000.0,
            Self::Haps => 20_000.0,
        }
    }
}

impl std::str::FromStr for Orbit {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "leo" => Ok(Self::Leo),
            "meo" => Ok(Self::Meo),
            "geo" => Ok(Self::Geo),
            "haps" => Ok(Self::Haps),
            _ => Err(format!(
                "{name} is not a satellite type: leo, meo, geo or haps"
            )),
        }
    }
}

impl std::fmt::Display for Orbit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Leo => "LEO",
            Self::Meo => "MEO",
            Self::Geo => "GEO",
            Self::Haps => "HAPS",
        })
    }
}

/// The satellite of a cell at one moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Satellite {
    /// Its kind
    pub orbit: Orbit,
    /// Where it is, ECEF metres
    pub position_m: [f64; 3],
    /// How it moves, ECEF m/s
    pub velocity_m_s: [f64; 3],
    /// Its altitude in metres
    pub altitude_m: f64,
    /// Round trip between the satellite and the gNB's ground station, microseconds
    pub common_ta_us: u64,
    /// `cellSpecificKoffset`, in slots of 1 ms
    pub k_offset: u16,
    /// `ntn-UlSyncValidityDuration`, seconds
    pub ul_sync_validity_s: u16,
}

impl Satellite {
    /// How long a signal takes from the gNB to a UE at `ue_m` (ECEF metres), or
    /// back. A UE that does not say where it is counts as right below.
    #[must_use]
    pub fn one_way_delay(&self, ue_m: Option<[f64; 3]>) -> Duration {
        let distance = ue_m.map_or(self.altitude_m, |ue| distance_m(self.position_m, ue));
        Duration::from_secs_f64(distance / SPEED_OF_LIGHT_M_S)
            + Duration::from_micros(self.common_ta_us) / 2
    }
}

/// The smallest `cellSpecificKoffset` that is right for every UE that sees the
/// satellite: "larger or equal to the sum of the service link RTT and the Common TA"
/// (TS 38.300 §16.14.2.1), for a UE that has it at the horizon. The unit is a slot of
/// 15 kHz, 1 ms (TS 38.331).
fn k_offset_for(altitude_m: f64, common_ta_us: u64) -> u16 {
    const RADIUS_M: f64 = 6_371_008.8;
    let horizon_m = (altitude_m * (altitude_m + 2.0 * RADIUS_M)).sqrt();
    let round_trip_ms = 2e3 * horizon_m / SPEED_OF_LIGHT_M_S + common_ta_us as f64 / 1e3;
    round_trip_ms.ceil().clamp(1.0, 1023.0) as u16
}

#[derive(Debug, Clone)]
struct State {
    on: bool,
    orbit: Orbit,
    /// Where the antenna is when it is not on a satellite
    ground: Place,
    /// Where the satellite is; `None` is right above `ground`
    satellite: Option<Place>,
    common_ta_us: u64,
    k_offset: Option<u16>,
    ul_sync_validity_s: u16,
}

impl State {
    fn satellite(&self, now: Instant) -> Option<Satellite> {
        let place = self.satellite.filter(|_| self.on)?;
        let altitude_m = place.location(now).altitude_m.unwrap_or(0.0);
        Some(Satellite {
            orbit: self.orbit,
            position_m: place.position_m(now),
            velocity_m_s: place.velocity_m_s(now),
            altitude_m,
            common_ta_us: self.common_ta_us,
            k_offset: self
                .k_offset
                .unwrap_or_else(|| k_offset_for(altitude_m, self.common_ta_us)),
            ul_sync_validity_s: self.ul_sync_validity_s,
        })
    }

    fn place(&self) -> Place {
        self.satellite.filter(|_| self.on).unwrap_or(self.ground)
    }

    /// Puts the satellite above the place on the ground if it has no place yet, or at
    /// the altitude of `orbit` if that is given.
    fn switch_on(&mut self, orbit: Option<Orbit>, now: Instant) {
        self.on = true;
        self.orbit = orbit.unwrap_or(self.orbit);
        if orbit.is_some() || self.satellite.is_none() {
            let below = self.satellite.unwrap_or(self.ground).location(now);
            let above = GeoLocation {
                altitude_m: Some(self.orbit.altitude_m()),
                ..below
            };
            self.satellite = Some(Place::Location(above, now));
        }
    }
}

fn check_satellite_altitude(altitude_m: f64) -> Result<(), String> {
    if (MIN_SATELLITE_ALTITUDE_M..=MAX_ALTITUDE_M).contains(&altitude_m) {
        return Ok(());
    }
    Err(format!(
        "a satellite at an altitude of {altitude_m:.0} m is not between \
         {MIN_SATELLITE_ALTITUDE_M} and {MAX_ALTITUDE_M} m"
    ))
}

/// The switch and the place of a cell, shared by the gNB's tasks.
#[derive(Debug, Clone)]
pub struct CellSite {
    state: Arc<RwLock<State>>,
    dropped: Arc<AtomicU64>,
}

impl Default for CellSite {
    /// On the ground, at 0 N 0 E.
    fn default() -> Self {
        Self::with_state(State {
            on: false,
            orbit: Orbit::Leo,
            ground: Place::Location(GeoLocation::new(0.0, 0.0, Some(0.0)), Instant::now()),
            satellite: None,
            common_ta_us: 0,
            k_offset: None,
            ul_sync_validity_s: NtnConfig::default().ul_sync_validity_s,
        })
    }
}

impl CellSite {
    fn with_state(state: State) -> Self {
        Self {
            state: Arc::new(RwLock::new(state)),
            dropped: Arc::default(),
        }
    }

    /// The site that a gNB file describes, or why it describes none.
    pub fn from_config(config: &GnbConfig) -> Result<Self, String> {
        let now = Instant::now();
        let ntn = config.ntn_config.clone().unwrap_or_default();
        let on = config.is_satellite();
        let orbit: Orbit = ntn
            .satellite_type
            .parse()
            .map_err(|e| format!("ntn_config.satellite_type: {e}"))?;
        if let Some(location) = &config.location {
            location.validate().map_err(|e| format!("location: {e}"))?;
            if on && ntn.ephemeris.is_some() {
                return Err(
                    "location and ntn_config.ephemeris both say where the satellite is; \
                     set one of them"
                        .to_string(),
                );
            }
        }
        let at = |altitude_m: f64| {
            let location = config
                .location
                .unwrap_or_else(|| GeoLocation::new(0.0, 0.0, None));
            GeoLocation {
                altitude_m: location.altitude_m.or(Some(altitude_m)),
                ..location
            }
        };
        let mut state = State {
            on,
            orbit,
            ground: Place::Location(at(0.0), now),
            satellite: ntn
                .ephemeris
                .map(|e| Place::Ecef(e.position_m, e.velocity_m_s)),
            common_ta_us: ntn.common_ta_us,
            k_offset: ntn.k_offset,
            ul_sync_validity_s: ntn.ul_sync_validity_s,
        };
        if on {
            // `location` is that of the satellite: below it on the ground is where the
            // antenna is after `satellite off`.
            let above = at(orbit.altitude_m());
            state.ground = Place::Location(
                GeoLocation::new(above.latitude_deg, above.longitude_deg, Some(0.0)),
                now,
            );
            state.satellite.get_or_insert(Place::Location(above, now));
        }
        if let Some(place) = state.satellite {
            check_satellite_altitude(place.location(now).altitude_m.unwrap_or(0.0))?;
        }
        Ok(Self::with_state(state))
    }

    fn read<T>(&self, get: impl FnOnce(&State) -> T) -> T {
        get(&self.state.read().unwrap_or_else(PoisonError::into_inner))
    }

    fn write<T>(&self, change: impl FnOnce(&mut State) -> T) -> T {
        change(&mut self.state.write().unwrap_or_else(PoisonError::into_inner))
    }

    /// The satellite of this cell now, or `None` for a cell on the ground.
    #[must_use]
    pub fn satellite(&self) -> Option<Satellite> {
        self.read(|state| state.satellite(Instant::now()))
    }

    /// Where the antenna is now.
    #[must_use]
    pub fn location(&self) -> GeoLocation {
        self.read(|state| state.place().location(Instant::now()))
    }

    /// Puts the cell on a satellite. With `orbit` it goes to the altitude of that one.
    pub fn switch_on(&self, orbit: Option<Orbit>) {
        self.write(|state| state.switch_on(orbit, Instant::now()));
    }

    /// Puts the cell on the ground.
    pub fn switch_off(&self) {
        self.write(|state| state.on = false);
    }

    /// Moves the antenna, or the satellite if the cell is on one. Without an altitude
    /// in `to` it stays at the one it has.
    pub fn move_to(&self, to: GeoLocation) -> Result<(), String> {
        to.validate()?;
        self.write(|state| {
            let now = Instant::now();
            let altitude_m = to.altitude_m.or(state.place().location(now).altitude_m);
            let place = Place::Location(GeoLocation { altitude_m, ..to }, now);
            if state.on {
                check_satellite_altitude(altitude_m.unwrap_or(0.0))?;
                state.satellite = Some(place);
            } else {
                state.ground = place;
            }
            Ok(())
        })
    }

    /// Counts a packet that found the queue of the satellite link full, and returns
    /// how many there are.
    pub fn count_drop(&self) -> u64 {
        self.dropped.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// The answer of `nr-cli` to `satellite`, as YAML.
    #[must_use]
    pub fn describe(&self) -> String {
        let Some(satellite) = self.satellite() else {
            return "satellite: false".to_string();
        };
        let ms = |ue_m| satellite.one_way_delay(ue_m).as_secs_f64() * 1e3;
        format!(
            "satellite: true\ntype: {}\n{}\ncommon_ta_us: {}\nk_offset: {}\n\
             one_way_delay_ms: {:.3}\ndropped_packets: {}",
            satellite.orbit,
            self.location(),
            satellite.common_ta_us,
            satellite.k_offset,
            ms(None),
            self.dropped.load(Ordering::Relaxed)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NtnEphemerisConfig;

    fn site(yaml: &str) -> Result<CellSite, String> {
        CellSite::from_config(&config(yaml))
    }

    fn config(yaml: &str) -> GnbConfig {
        let base = "nci: 16\ngnb_id_length: 32\nplmn: {mcc: 1, mnc: 1, long_mnc: false}\ntac: 1\nnssai: []\n\
                    amf_configs: []\nlink_ip: 127.0.0.1\nngap_ip: 127.0.0.1\ngtp_ip: 127.0.0.1\n";
        GnbConfig::from_yaml(&format!("{base}{yaml}")).expect(yaml)
    }

    fn delay_ms(site: &CellSite, ue: Option<GeoLocation>) -> f64 {
        let satellite = site.satellite().expect("a satellite");
        satellite
            .one_way_delay(ue.map(|ue| ue.to_ecef()))
            .as_secs_f64()
            * 1e3
    }

    fn close(a: f64, b: f64, by: f64) {
        assert!((a - b).abs() <= by, "{a} is not within {by} of {b}");
    }

    #[test]
    fn a_file_without_the_switch_is_a_cell_on_the_ground() {
        for yaml in [
            "",
            "location: {latitude_deg: 48.1, longitude_deg: 11.5, altitude_m: 520}",
            "satellite: false\nntn_config: {satellite_type: GEO}",
        ] {
            let site = site(yaml).expect(yaml);
            assert_eq!(site.satellite(), None, "{yaml}");
            assert_eq!(site.describe(), "satellite: false");
        }
    }

    /// The switch alone is enough, and the type gives the altitude.
    #[test]
    fn the_switch_alone_makes_a_satellite_cell() {
        let leo = site("satellite: true").unwrap();
        let satellite = leo.satellite().unwrap();
        assert_eq!(satellite.position_m, [6_978_137.0, 0.0, 0.0]);
        assert_eq!(satellite.velocity_m_s, [0.0; 3]);
        assert_eq!(satellite.common_ta_us, 0);
        assert_eq!(satellite.ul_sync_validity_s, 30);
        // 600 km at the speed of light.
        close(delay_ms(&leo, None), 2.0014, 1e-3);

        for (kind, altitude, ms) in [
            ("MEO", 10_000_000.0, 33.356),
            ("geo", 35_786_000.0, 119.369),
            ("HAPS", 20_000.0, 0.0667),
        ] {
            let site = site(&format!(
                "satellite: true\nntn_config: {{satellite_type: {kind}}}"
            ))
            .unwrap();
            close(site.location().altitude_m.unwrap(), altitude, 0.001);
            close(delay_ms(&site, None), ms, 1e-3);
        }
    }

    /// The horizon distances of the four orbits, there and back.
    #[test]
    fn k_offset_covers_a_ue_that_has_the_satellite_at_the_horizon() {
        assert_eq!(k_offset_for(600_000.0, 0), 19);
        assert_eq!(k_offset_for(600_000.0, 4_072), 23);
        assert_eq!(k_offset_for(10_000_000.0, 0), 101);
        assert_eq!(k_offset_for(35_786_000.0, 0), 279);
        assert_eq!(k_offset_for(20_000.0, 0), 4);
        let set = site("satellite: true\nntn_config: {k_offset: 478}").unwrap();
        assert_eq!(set.satellite().unwrap().k_offset, 478);
    }

    /// A file of before: `ntn_config` alone is the switch, and every value counts.
    #[test]
    fn an_old_file_keeps_its_satellite() {
        let yaml = "ntn_config:\n  satellite_type: LEO\n  propagation_delay_us: 2001\n  \
                    common_ta_us: 4000\n  k_offset: 478\n  ephemeris:\n    \
                    position_m: [6978137.0, 0.0, 0.0]\n    velocity_m_s: [1000.0, 0.0, 0.0]\n";
        let site = site(yaml).unwrap();
        let satellite = site.satellite().unwrap();
        assert_eq!(satellite.position_m, [6_978_137.0, 0.0, 0.0]);
        assert_eq!(satellite.velocity_m_s, [1000.0, 0.0, 0.0]);
        assert_eq!((satellite.k_offset, satellite.common_ta_us), (478, 4000));
        // The way to the satellite, and half of the Common TA to the ground station.
        close(delay_ms(&site, None), 2.0014 + 2.0, 1e-3);
    }

    /// The delay is that of the way from the satellite to the UE.
    #[test]
    fn the_delay_follows_the_ue_and_the_satellite() {
        let site = site("satellite: true\nlocation: {latitude_deg: 0, longitude_deg: 0}").unwrap();
        let below = GeoLocation::new(0.0, 0.0, None);
        close(delay_ms(&site, Some(below)), 2.0014, 1e-3);
        // The other side of the triangle: 90 degrees away, from the centre of the
        // Earth 6 978.137 km up and 6 378.137 km across.
        let aside = GeoLocation::new(0.0, 90.0, None);
        close(
            delay_ms(&site, Some(aside)),
            6_978.137_f64.hypot(6_378.137) / 299.792_458,
            1e-3,
        );
        site.move_to(GeoLocation::new(0.0, 90.0, None)).unwrap();
        close(delay_ms(&site, Some(aside)), 2.0014, 1e-3);
        assert!(delay_ms(&site, Some(below)) > 30.0);
    }

    #[test]
    fn the_switch_goes_up_and_down_over_the_same_place() {
        let site =
            site("location: {latitude_deg: 48.1, longitude_deg: 11.5, altitude_m: 520}").unwrap();
        site.switch_on(None);
        let up = site.location();
        assert_eq!(up, GeoLocation::new(48.1, 11.5, Some(600_000.0)));
        site.switch_on(Some(Orbit::Geo));
        assert_eq!(site.location().altitude_m, Some(35_786_000.0));
        assert_eq!(site.satellite().unwrap().orbit, Orbit::Geo);

        site.move_to(GeoLocation::new(0.0, 19.2, None)).unwrap();
        assert_eq!(
            site.location(),
            GeoLocation::new(0.0, 19.2, Some(35_786_000.0)),
            "without an altitude it stays at the one it has"
        );
        site.switch_off();
        assert_eq!(site.satellite(), None);
        assert_eq!(site.location(), GeoLocation::new(48.1, 11.5, Some(520.0)));
        // On again: where the satellite was.
        site.switch_on(None);
        assert_eq!(site.location().longitude_deg, 19.2);
        assert_eq!(site.location().altitude_m, Some(35_786_000.0));
    }

    #[test]
    fn a_satellite_too_low_or_too_high_is_refused() {
        let up = site("satellite: true").unwrap();
        for altitude in [7_999.0, 0.0] {
            let to = GeoLocation::new(1.0, 1.0, Some(altitude));
            assert!(up.move_to(to).is_err(), "{altitude}");
        }
        assert_eq!(up.location().latitude_deg, 0.0, "it did not move");
        assert!(up.move_to(GeoLocation::new(91.0, 0.0, None)).is_err());

        for yaml in [
            "satellite: true\nlocation: {latitude_deg: 0, longitude_deg: 0, altitude_m: 100}",
            "satellite: true\nlocation: {latitude_deg: 95, longitude_deg: 0}",
            "satellite: true\nntn_config: {satellite_type: moon}",
            "satellite: true\nlocation: {latitude_deg: 0, longitude_deg: 0}\nntn_config: \
             {ephemeris: {position_m: [6978137, 0, 0], velocity_m_s: [0, 0, 0]}}",
            "ntn_config: {ephemeris: {position_m: [0, 0, 0], velocity_m_s: [0, 0, 0]}}",
        ] {
            assert!(site(yaml).is_err(), "{yaml}");
        }
    }

    /// A moving satellite is somewhere else in SIB19 a moment later.
    #[test]
    fn a_satellite_with_a_speed_moves() {
        let site = site(
            "satellite: true\nlocation: {latitude_deg: 0, longitude_deg: 0, speed_m_s: 7500, \
             heading_deg: 90}",
        )
        .unwrap();
        let first = site.satellite().unwrap();
        close(first.velocity_m_s[1], 7500.0, 10.0);
        std::thread::sleep(Duration::from_millis(20));
        let second = site.satellite().unwrap();
        assert!(second.position_m[1] - first.position_m[1] >= 100.0);
        assert!(site.describe().contains("speed_m_s: 7500.0"));
    }

    #[test]
    fn the_default_ephemeris_is_a_leo_satellite() {
        let old = Place::Ecef(NtnEphemerisConfig::default().position_m, [0.0; 3]);
        close(
            old.location(Instant::now()).altitude_m.unwrap(),
            Orbit::Leo.altitude_m(),
            0.001,
        );
    }
}
