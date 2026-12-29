//! Where the UE is on the globe, and the timing it applies there (#1066).
//!
//! Shared by the App task, whose `location` command changes and shows it, the RRC
//! task, which calculates the timing advance from it, and the RLS task, which tells it
//! to the gNB in the heartbeats.

use std::sync::{Arc, PoisonError, RwLock};
use std::time::Instant;

use nextgsim_common::config::UeConfig;
use nextgsim_common::geo::{GeoLocation, Place};
use tracing::error;

/// What the UE applies to its uplink on a satellite cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AppliedTiming {
    /// The timing advance in microseconds
    pub ta_us: f64,
    /// The Doppler pre-compensation in Hz
    pub doppler_hz: f64,
}

#[derive(Debug, Default)]
struct State {
    place: Option<Place>,
    timing: Option<AppliedTiming>,
}

/// The place of the UE and the timing it applies.
#[derive(Debug, Clone, Default)]
pub struct Whereabouts(Arc<RwLock<State>>);

impl Whereabouts {
    /// The place that the UE's file gives. `nr-ue` has refused a file whose place is
    /// not usable; without that check the UE does not know where it is.
    #[must_use]
    pub fn from_config(config: &UeConfig) -> Self {
        let place = config.place().unwrap_or_else(|e| {
            error!("This UE does not know where it is: {e}");
            None
        });
        let whereabouts = Self::default();
        whereabouts.write(|state| state.place = place);
        whereabouts
    }

    fn write<T>(&self, change: impl FnOnce(&mut State) -> T) -> T {
        change(&mut self.0.write().unwrap_or_else(PoisonError::into_inner))
    }

    fn read<T>(&self, get: impl FnOnce(&State) -> T) -> T {
        get(&self.0.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Where the UE is now in ECEF metres, if it knows it.
    #[must_use]
    pub fn position_m(&self) -> Option<[f64; 3]> {
        self.read(|state| state.place.map(|place| place.position_m(Instant::now())))
    }

    /// Moves the UE. Without an altitude in `to` it stays at the one it has.
    pub fn move_to(&self, to: GeoLocation) -> Result<(), String> {
        to.validate()?;
        self.write(|state| {
            let now = Instant::now();
            let here = state.place.and_then(|p| p.location(now).altitude_m);
            let altitude_m = to.altitude_m.or(here).or(Some(0.0));
            state.place = Some(Place::Location(GeoLocation { altitude_m, ..to }, now));
        });
        Ok(())
    }

    /// Records what the UE applies now; `None` on a cell on the ground.
    pub fn set_timing(&self, timing: Option<AppliedTiming>) {
        self.write(|state| state.timing = timing);
    }

    /// The answer of `nr-cli` to `location`, as YAML.
    #[must_use]
    pub fn describe(&self) -> String {
        self.read(|state| {
            let mut yaml = match state.place {
                Some(place) => place.location(Instant::now()).to_string(),
                None => "location: unknown".to_string(),
            };
            if let Some(timing) = state.timing {
                yaml.push_str(&format!(
                    "\ntiming_advance_us: {:.1}\ndoppler_hz: {:.1}",
                    timing.ta_us, timing.doppler_hz
                ));
            }
            yaml
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_gives_the_place_in_one_of_two_ways() {
        let ecef = Whereabouts::from_config(&UeConfig {
            gnss_position_ecef_m: Some([6_378_137.0, 0.0, 0.0]),
            ..Default::default()
        });
        assert_eq!(ecef.position_m(), Some([6_378_137.0, 0.0, 0.0]));
        let location = Whereabouts::from_config(&UeConfig {
            location: Some(GeoLocation::new(0.0, 0.0, None)),
            ..Default::default()
        });
        assert_eq!(location.position_m(), ecef.position_m());
        assert!(UeConfig {
            location: Some(GeoLocation::new(0.0, 0.0, None)),
            gnss_position_ecef_m: Some([6_378_137.0, 0.0, 0.0]),
            ..Default::default()
        }
        .place()
        .is_err());
        assert_eq!(Whereabouts::default().describe(), "location: unknown");
    }

    #[test]
    fn the_ue_moves_and_keeps_its_altitude() {
        let ue = Whereabouts::default();
        ue.move_to(GeoLocation::new(48.1, 11.5, Some(520.0)))
            .unwrap();
        ue.move_to(GeoLocation::new(50.0, 8.0, None)).unwrap();
        assert!(ue.move_to(GeoLocation::new(91.0, 8.0, None)).is_err());
        ue.set_timing(Some(AppliedTiming {
            ta_us: 4002.77,
            doppler_hz: -12.34,
        }));
        assert_eq!(
            ue.describe(),
            "latitude_deg: 50.000000\nlongitude_deg: 8.000000\naltitude_m: 520\n\
             speed_m_s: 0.0\nheading_deg: 0.0\ntiming_advance_us: 4002.8\ndoppler_hz: -12.3"
        );
    }
}
