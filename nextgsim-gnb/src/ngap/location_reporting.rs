//! What the AMF wants to know about the location of a UE (TS 38.413 §8.12,
//! TS 23.502 §4.10).
//!
//! This gNB has one cell, so the serving cell and the presence in an area change
//! only by handover: the target reports when the UE arrives. The state ends with
//! the UE context.

use nextgsim_ngap::codec::generated::CauseRadioNetwork;
use nextgsim_ngap::procedures::location_reporting::{
    LocationEvent, LocationReportingRequest, RequestedArea,
};
use nextgsim_ngap::procedures::ng_setup::{NgSetupFailureCause, ProtocolCause, RadioNetworkCause};

/// maxnoofAoI (TS 38.413 §9.3.1.65): a report can carry no more.
const MAX_AREAS: usize = 64;

/// A LOCATION REPORT to send: the event type it refers to and the areas it covers.
#[derive(Debug, Clone, PartialEq)]
pub struct LocationReportDue {
    /// The event type of the request
    pub event: LocationEvent,
    /// The areas to report the presence in
    pub areas: Vec<RequestedArea>,
}

/// The active location requests of one UE.
#[derive(Debug, Clone, Default)]
pub struct LocationReporting {
    /// One report is due when the UE arrives by handover
    direct: bool,
    /// Report each change of the serving cell
    serving_cell: bool,
    /// Report the presence in these areas; the reference IDs differ
    areas: Vec<RequestedArea>,
    /// Both were asked for in one request, so one report answers both
    combined: bool,
}

impl LocationReporting {
    /// Takes a request of the AMF for a UE that is served here. Returns the report
    /// it asks for now, or the cause for a LOCATION REPORTING FAILURE INDICATION;
    /// a refused request changes nothing.
    pub fn apply(
        &mut self,
        request: &LocationReportingRequest,
    ) -> Result<Option<LocationReportDue>, NgSetupFailureCause> {
        // §8.12.1.3: the areas of another event type are ignored
        let areas = if request.event.has_areas() {
            self.check_areas(&request.areas)?;
            request.areas.clone()
        } else {
            Vec::new()
        };
        match request.event {
            LocationEvent::Direct => {}
            LocationEvent::ChangeOfServingCell => self.serving_cell = true,
            LocationEvent::PresenceInArea => self.store_areas(&areas),
            LocationEvent::ChangeOfServingCellAndPresence => {
                self.serving_cell = true;
                self.combined = true;
                self.store_areas(&areas);
            }
            LocationEvent::StopChangeOfServingCell => {
                self.serving_cell = false;
                self.combined = false;
                return Ok(None);
            }
            LocationEvent::StopPresenceInArea => {
                // "shall be present" for this event type (§9.3.1.65, §10.3.6)
                let id = request
                    .cancelled_reference_id
                    .ok_or(NgSetupFailureCause::Protocol(
                        ProtocolCause::AbstractSyntaxErrorFalselyConstructedMessage,
                    ))?;
                self.areas.retain(|area| area.reference_id != id);
                self.combined &= !self.areas.is_empty();
                return Ok(None);
            }
            LocationEvent::Cancel => {
                *self = Self::default();
                return Ok(None);
            }
            LocationEvent::Other(_) => {
                return Err(NgSetupFailureCause::RadioNetwork(
                    RadioNetworkCause::Unspecified,
                ))
            }
        }
        Ok(Some(LocationReportDue {
            event: request.event,
            areas,
        }))
    }

    /// Takes the request of a HANDOVER REQUEST: it is reported when the UE arrives.
    pub fn apply_before_arrival(
        &mut self,
        request: &LocationReportingRequest,
    ) -> Result<(), NgSetupFailureCause> {
        let due = self.apply(request)?;
        self.direct = due.is_some_and(|due| due.event == LocationEvent::Direct);
        Ok(())
    }

    /// The reports due when the UE arrives here by handover. The serving cell has
    /// changed, and the presence is reported for all areas (§8.12.1.2 NOTE).
    pub fn on_arrival(&mut self) -> Vec<LocationReportDue> {
        let due = |event, areas| LocationReportDue { event, areas };
        let mut reports = Vec::new();
        if std::mem::take(&mut self.direct) {
            reports.push(due(LocationEvent::Direct, Vec::new()));
        }
        if self.combined {
            reports.push(due(
                LocationEvent::ChangeOfServingCellAndPresence,
                self.areas.clone(),
            ));
            return reports;
        }
        if self.serving_cell {
            reports.push(due(LocationEvent::ChangeOfServingCell, Vec::new()));
        }
        if !self.areas.is_empty() {
            reports.push(due(LocationEvent::PresenceInArea, self.areas.clone()));
        }
        reports
    }

    fn check_areas(&self, new: &[RequestedArea]) -> Result<(), NgSetupFailureCause> {
        if new.is_empty() {
            return Err(NgSetupFailureCause::Protocol(ProtocolCause::SemanticError));
        }
        let repeated = |(i, area): (usize, &RequestedArea)| {
            new[..i]
                .iter()
                .any(|earlier| earlier.reference_id == area.reference_id)
        };
        if new.iter().enumerate().any(repeated) {
            return Err(NgSetupFailureCause::RadioNetwork(RadioNetworkCause::Other(
                CauseRadioNetwork::MULTIPLE_LOCATION_REPORTING_REFERENCE_ID_INSTANCES,
            )));
        }
        if self.kept(new).count() + new.len() > MAX_AREAS {
            return Err(NgSetupFailureCause::RadioNetwork(
                RadioNetworkCause::Unspecified,
            ));
        }
        Ok(())
    }

    /// The stored areas that `new` does not replace.
    fn kept<'a>(&'a self, new: &'a [RequestedArea]) -> impl Iterator<Item = &'a RequestedArea> {
        self.areas
            .iter()
            .filter(|old| new.iter().all(|area| area.reference_id != old.reference_id))
    }

    fn store_areas(&mut self, new: &[RequestedArea]) {
        let areas = self.kept(new).chain(new).cloned().collect();
        self.areas = areas;
    }
}
