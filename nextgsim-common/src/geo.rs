//! Places on and above the Earth, and how they move (#1066).
//!
//! A [`GeoLocation`] is what a configuration file and `nr-cli` give: latitude,
//! longitude and altitude, and optionally a speed and a heading. A [`Place`] is
//! where that is at a given moment, in the ECEF metres that SIB19 and the timing
//! advance use.

use std::f64::consts::PI;
use std::time::Instant;

use serde::{Deserialize, Serialize};

/// Speed of light, m/s.
pub const SPEED_OF_LIGHT_M_S: f64 = 299_792_458.0;

/// The highest altitude: SIB19 (TS 38.331 `PositionStateVector`) ends at about
/// 43 600 km from the centre of the Earth.
pub const MAX_ALTITUDE_M: f64 = 37_000_000.0;

/// The lowest altitude: below the lowest land.
pub const MIN_ALTITUDE_M: f64 = -500.0;

/// The highest speed: SIB19 (`VelocityStateVector`) ends at 7864 m/s.
pub const MAX_SPEED_M_S: f64 = 7_800.0;

/// WGS84: the equatorial radius in metres, and the first eccentricity squared.
const EQUATOR_M: f64 = 6_378_137.0;
const FLATTENING: f64 = 1.0 / 298.257_223_563;
const ECCENTRICITY2: f64 = FLATTENING * (2.0 - FLATTENING);

/// The mean radius, for movement along a great circle.
const MEAN_RADIUS_M: f64 = 6_371_008.8;

/// A geographic location, above the WGS84 ellipsoid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeoLocation {
    /// Degrees north, -90 to 90.
    pub latitude_deg: f64,
    /// Degrees east, -180 to 180.
    pub longitude_deg: f64,
    /// Metres above the ellipsoid. Left out: the ground, or for a satellite the
    /// usual altitude of its orbit.
    #[serde(default)]
    pub altitude_m: Option<f64>,
    /// Speed over ground in m/s, along a great circle at this altitude.
    #[serde(default)]
    pub speed_m_s: f64,
    /// Degrees clockwise from north, 0 to 360.
    #[serde(default)]
    pub heading_deg: f64,
}

impl GeoLocation {
    /// A location that does not move.
    #[must_use]
    pub fn new(latitude_deg: f64, longitude_deg: f64, altitude_m: Option<f64>) -> Self {
        Self {
            latitude_deg,
            longitude_deg,
            altitude_m,
            speed_m_s: 0.0,
            heading_deg: 0.0,
        }
    }

    /// Why this is not a usable location, if it is not.
    pub fn validate(&self) -> Result<(), String> {
        let altitude = self.altitude_m.unwrap_or(0.0);
        for (name, value, min, max) in [
            ("latitude", self.latitude_deg, -90.0, 90.0),
            ("longitude", self.longitude_deg, -180.0, 180.0),
            ("altitude", altitude, MIN_ALTITUDE_M, MAX_ALTITUDE_M),
            ("speed", self.speed_m_s, 0.0, MAX_SPEED_M_S),
            ("heading", self.heading_deg, 0.0, 360.0),
        ] {
            // Also refuses NaN.
            if !(min..=max).contains(&value) {
                return Err(format!("{name} {value} is not between {min} and {max}"));
            }
        }
        Ok(())
    }

    /// Reads `<latitude> <longitude> [altitude_m] [speed_m_s] [heading_deg]`, the
    /// arguments of the `location` command.
    pub fn parse(args: &[&str]) -> Result<Self, String> {
        const USAGE: &str =
            "Usage: location [<latitude> <longitude> [altitude_m] [speed_m_s] [heading_deg]]";
        if !(2..=5).contains(&args.len()) {
            return Err(USAGE.to_string());
        }
        let numbers = args
            .iter()
            .map(|arg| {
                arg.parse::<f64>()
                    .map_err(|_| format!("{arg} is not a number. {USAGE}"))
            })
            .collect::<Result<Vec<f64>, String>>()?;
        let at = |i: usize| numbers.get(i).copied();
        let location = Self {
            latitude_deg: numbers[0],
            longitude_deg: numbers[1],
            altitude_m: at(2),
            speed_m_s: at(3).unwrap_or(0.0),
            heading_deg: at(4).unwrap_or(0.0),
        };
        location.validate()?;
        Ok(location)
    }

    /// The ECEF position in metres.
    #[must_use]
    pub fn to_ecef(&self) -> [f64; 3] {
        let (sin_lat, cos_lat) = self.latitude_deg.to_radians().sin_cos();
        let (sin_lon, cos_lon) = self.longitude_deg.to_radians().sin_cos();
        let h = self.altitude_m.unwrap_or(0.0);
        let n = EQUATOR_M / (1.0 - ECCENTRICITY2 * sin_lat * sin_lat).sqrt();
        [
            (n + h) * cos_lat * cos_lon,
            (n + h) * cos_lat * sin_lon,
            (n * (1.0 - ECCENTRICITY2) + h) * sin_lat,
        ]
    }

    /// The location of an ECEF position in metres, standing still.
    #[must_use]
    pub fn from_ecef(position_m: [f64; 3]) -> Self {
        let [x, y, z] = position_m;
        let p = x.hypot(y);
        // Each step makes the error about 300 times smaller.
        let mut lat = z.atan2(p * (1.0 - ECCENTRICITY2));
        for _ in 0..6 {
            let sin_lat = lat.sin();
            let n = EQUATOR_M / (1.0 - ECCENTRICITY2 * sin_lat * sin_lat).sqrt();
            lat = (z + ECCENTRICITY2 * n * sin_lat).atan2(p);
        }
        let (sin_lat, cos_lat) = lat.sin_cos();
        // Good at the poles too, where p / cos(lat) is not.
        let altitude = p * cos_lat + z * sin_lat
            - EQUATOR_M * (1.0 - ECCENTRICITY2 * sin_lat * sin_lat).sqrt();
        Self::new(lat.to_degrees(), y.atan2(x).to_degrees(), Some(altitude))
    }

    /// Where this location has moved to after `seconds`, with the heading there.
    #[must_use]
    pub fn after(&self, seconds: f64) -> Self {
        if self.speed_m_s == 0.0 || seconds == 0.0 {
            return *self;
        }
        let radius = MEAN_RADIUS_M + self.altitude_m.unwrap_or(0.0);
        let (sin_d, cos_d) = (self.speed_m_s * seconds / radius).sin_cos();
        let (sin_lat, cos_lat) = self.latitude_deg.to_radians().sin_cos();
        let (sin_h, cos_h) = self.heading_deg.to_radians().sin_cos();
        let sin_lat2 = (sin_lat * cos_d + cos_lat * sin_d * cos_h).clamp(-1.0, 1.0);
        let lon2 = self.longitude_deg.to_radians()
            + (sin_h * sin_d * cos_lat).atan2(cos_d - sin_lat * sin_lat2);
        let heading2 = (sin_h * cos_lat).atan2(cos_lat * cos_d * cos_h - sin_lat * sin_d);
        Self {
            latitude_deg: sin_lat2.asin().to_degrees(),
            longitude_deg: ((lon2 + PI).rem_euclid(2.0 * PI) - PI).to_degrees(),
            heading_deg: heading2.to_degrees().rem_euclid(360.0),
            ..*self
        }
    }
}

impl std::fmt::Display for GeoLocation {
    /// As YAML, for `nr-cli`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "latitude_deg: {:.6}\nlongitude_deg: {:.6}\naltitude_m: {:.0}\n\
             speed_m_s: {:.1}\nheading_deg: {:.1}",
            self.latitude_deg,
            self.longitude_deg,
            self.altitude_m.unwrap_or(0.0),
            self.speed_m_s,
            self.heading_deg
        )
    }
}

/// Where something is, now and later.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Place {
    /// A location, and since when it moves from there.
    Location(GeoLocation, Instant),
    /// An ECEF position in metres that does not change, with the velocity in m/s
    /// that is announced for it: `ntn_config.ephemeris` and `gnss_position_ecef_m`.
    Ecef([f64; 3], [f64; 3]),
}

impl Place {
    /// The location at `now`.
    #[must_use]
    pub fn location(&self, now: Instant) -> GeoLocation {
        match self {
            Self::Location(start, since) => {
                start.after(now.saturating_duration_since(*since).as_secs_f64())
            }
            Self::Ecef(position, _) => GeoLocation::from_ecef(*position),
        }
    }

    /// The ECEF position in metres at `now`.
    #[must_use]
    pub fn position_m(&self, now: Instant) -> [f64; 3] {
        match self {
            Self::Location(..) => self.location(now).to_ecef(),
            Self::Ecef(position, _) => *position,
        }
    }

    /// The ECEF velocity in m/s at `now`.
    #[must_use]
    pub fn velocity_m_s(&self, now: Instant) -> [f64; 3] {
        match self {
            Self::Location(start, _) if start.speed_m_s == 0.0 => [0.0; 3],
            Self::Location(..) => {
                // Over the second around `now`.
                let here = self.location(now);
                let (from, to) = (here.after(-0.5).to_ecef(), here.after(0.5).to_ecef());
                std::array::from_fn(|i| to[i] - from[i])
            }
            Self::Ecef(_, velocity) => *velocity,
        }
    }
}

/// The distance between two ECEF positions, in metres.
#[must_use]
pub fn distance_m(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d: [f64; 3] = std::array::from_fn(|i| a[i] - b[i]);
    d[0].hypot(d[1]).hypot(d[2])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn close(a: f64, b: f64, by: f64) {
        assert!((a - b).abs() <= by, "{a} is not within {by} of {b}");
    }

    /// Points of the WGS84 ellipsoid that can be checked by hand: the axes.
    #[test]
    fn the_axes_of_the_ellipsoid_are_where_they_belong() {
        for (lat, lon, alt, want) in [
            (0.0, 0.0, 600_000.0, [6_978_137.0, 0.0, 0.0]),
            (0.0, 90.0, 0.0, [0.0, 6_378_137.0, 0.0]),
            (90.0, 0.0, 0.0, [0.0, 0.0, 6_356_752.314]),
            (-90.0, 0.0, 1000.0, [0.0, 0.0, -6_357_752.314]),
        ] {
            let got = GeoLocation::new(lat, lon, Some(alt)).to_ecef();
            for i in 0..3 {
                close(got[i], want[i], 0.001);
            }
        }
    }

    #[test]
    fn ecef_and_back_is_the_same_location() {
        for (lat, lon, alt) in [
            (48.14, 11.58, 520.0),
            (-33.9, 151.2, 0.0),
            (89.999, -170.0, 600_000.0),
            (0.0, 0.0, 35_786_000.0),
            (-90.0, 0.0, 20_000.0),
            (12.5, -180.0, -400.0),
        ] {
            let back = GeoLocation::from_ecef(GeoLocation::new(lat, lon, Some(alt)).to_ecef());
            close(back.latitude_deg, lat, 1e-8);
            if lat.abs() < 89.9999 {
                close(back.longitude_deg.abs(), f64::abs(lon), 1e-8);
            }
            close(back.altitude_m.unwrap(), alt, 0.001);
        }
    }

    /// A quarter of the way round, from the equator east and from the equator to
    /// the pole, and over the date line.
    #[test]
    fn a_location_moves_along_a_great_circle() {
        let radius = MEAN_RADIUS_M + 600_000.0;
        let go = |lat, lon, heading_deg, turn: f64| {
            GeoLocation {
                speed_m_s: 7000.0,
                heading_deg,
                ..GeoLocation::new(lat, lon, Some(600_000.0))
            }
            .after(turn * 2.0 * PI * radius / 7000.0)
        };
        let east = go(0.0, 10.0, 90.0, 0.25);
        close(east.latitude_deg, 0.0, 1e-9);
        close(east.longitude_deg, 100.0, 1e-9);
        close(east.heading_deg, 90.0, 1e-9);
        assert_eq!(east.altitude_m, Some(600_000.0));

        let north = go(0.0, 10.0, 0.0, 0.125);
        close(north.latitude_deg, 45.0, 1e-9);
        close(north.longitude_deg, 10.0, 1e-9);

        close(go(0.0, 170.0, 90.0, 0.1).longitude_deg, -154.0, 1e-9);

        // North-east from the equator: after a quarter it is at its highest
        // latitude and flies due east.
        let top = go(0.0, 0.0, 45.0, 0.25);
        close(top.latitude_deg, 45.0, 1e-6);
        close(top.heading_deg, 90.0, 1e-6);
    }

    #[test]
    fn a_place_moves_with_time_and_says_how_fast() {
        let t0 = Instant::now();
        let start = GeoLocation {
            speed_m_s: 7000.0,
            heading_deg: 90.0,
            ..GeoLocation::new(0.0, 0.0, Some(600_000.0))
        };
        let place = Place::Location(start, t0);
        assert_eq!(place.position_m(t0), start.to_ecef());
        // East at the equator is +y. The ellipsoid is 7 km higher there than the
        // mean radius, so the speed is 0.1 % more.
        let v = place.velocity_m_s(t0);
        close(v[1], 7000.0, 10.0);
        close(v[0].abs() + v[2].abs(), 0.0, 0.01);
        let later = place.position_m(t0 + Duration::from_secs(10));
        close(distance_m(later, start.to_ecef()), 70_000.0, 100.0);

        let still = Place::Location(GeoLocation::new(1.0, 2.0, None), t0);
        assert_eq!(still.velocity_m_s(t0), [0.0; 3]);
        let hour = Duration::from_secs(3600);
        assert_eq!(still.position_m(t0 + hour), still.position_m(t0));

        // The old settings: exactly what the file says, at any time.
        let old = Place::Ecef([6_978_137.0, 1.5, 0.0], [1000.0, 0.0, 0.0]);
        assert_eq!(old.position_m(t0 + hour), [6_978_137.0, 1.5, 0.0]);
        assert_eq!(old.velocity_m_s(t0), [1000.0, 0.0, 0.0]);
        close(old.location(t0).altitude_m.unwrap(), 600_000.0, 0.001);
    }

    #[test]
    fn the_command_line_gives_a_location() {
        assert_eq!(
            GeoLocation::parse(&["48.14", "-11.58"]),
            Ok(GeoLocation::new(48.14, -11.58, None))
        );
        let all = GeoLocation::parse(&["1", "2", "600000", "7500", "90"]).unwrap();
        assert_eq!(
            (all.altitude_m, all.speed_m_s, all.heading_deg),
            (Some(600_000.0), 7500.0, 90.0)
        );
        for bad in [
            &["1"][..],
            &["1", "2", "3", "4", "5", "6"],
            &["north", "2"],
            &["91", "0"],
            &["0", "181"],
            &["0", "0", "37000001"],
            &["0", "0", "-501"],
            &["0", "0", "0", "7801"],
            &["0", "0", "0", "-1"],
            &["0", "0", "0", "1", "361"],
            &["NaN", "0"],
            &["0", "0", "inf"],
        ] {
            assert!(GeoLocation::parse(bad).is_err(), "{bad:?}");
        }
    }
}
