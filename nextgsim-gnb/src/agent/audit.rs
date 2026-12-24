//! The audit of the gNB's agent demos (nextgsim#483, shared since #484 A1):
//! every decision step an agent demo takes, logged with the demo's
//! `[demo:<key>]` prefix and kept for `nr-cli <gnb> agent-audit [--json]`.
//!
//! The kept audit is bounded: past [`MAX_AUDIT_RECORDS`] entries the oldest is
//! dropped. `seq` runs on from the last entry, so a dropped range shows as a gap
//! and no `seq` repeats. The log lines are not bounded and stay the full record.

use std::sync::{Arc, Mutex, OnceLock};

use serde::Serialize;

/// How many audit entries are kept for `agent-audit`.
pub const MAX_AUDIT_RECORDS: usize = 1024;

/// One audit entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AuditRecord {
    /// Position in the audit, from 1.
    pub seq: u64,
    /// `IntentSubmitted`, `InboundIntent`, `ConflictDetected`, `Resolved`,
    /// `Deferred`, `GuardrailHold`, `PolicyChanged`, `Executed`,
    /// `ActuationSucceeded` or `ActuationFailed`; D446B adds `Superseded`,
    /// `Blocked`, `Rejected`, `Failed`, `ActuationUnknown`, `ActuationLate` and
    /// `Cancelled`. D446C's are in its module.
    pub event: String,
    /// The agent (or `lb-1@gnb-2` for an inbound one) the entry is about.
    pub agent: String,
    /// What happened.
    pub detail: String,
}

/// A shared, append-only audit, bounded at [`MAX_AUDIT_RECORDS`].
pub type Audit = Arc<Mutex<Vec<AuditRecord>>>;

/// The audit `nr-cli agent-audit` reads: the production Agent task's, installed
/// once. Tests use their own [`Audit`] and never touch it.
static CLI_AUDIT: OnceLock<Audit> = OnceLock::new();

/// Appends an entry to `audit` and logs it with `demo_key`'s prefix.
pub fn record(audit: &Audit, demo_key: &str, event: &str, agent: &str, detail: String) {
    let mut audit = audit
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let seq = audit.last().map_or(1, |r| r.seq + 1);
    nextgsim_demo::demo_log!(info, demo_key, "audit #{seq}: {event} ({agent}) {detail}");
    if audit.len() >= MAX_AUDIT_RECORDS {
        let excess = audit.len() + 1 - MAX_AUDIT_RECORDS;
        audit.drain(..excess);
    }
    audit.push(AuditRecord {
        seq,
        event: event.to_string(),
        agent: agent.to_string(),
        detail,
    });
}

/// Makes `audit` the one `nr-cli agent-audit` shows. Production only.
pub fn install_cli(audit: &Audit) {
    let _ = CLI_AUDIT.set(audit.clone());
}

/// `nr-cli <gnb> agent-audit [--json]`: the agent demos' audit, or `None` when
/// the command is not one of these.
pub fn route_cli(command: &str) -> Option<Result<String, String>> {
    route_cli_with(command, CLI_AUDIT.get())
}

fn route_cli_with(command: &str, audit: Option<&Audit>) -> Option<Result<String, String>> {
    let mut words = command.split_whitespace();
    if words.next() != Some("agent-audit") {
        return None;
    }
    let json = match words.next() {
        None => false,
        Some("--json") => true,
        Some(other) => return Some(Err(format!("agent-audit: unknown argument {other:?}"))),
    };
    let Some(audit) = audit else {
        return Some(Err(
            "agent-audit: no agent demo is running on this gNB".to_string()
        ));
    };
    let audit = audit
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Some(Ok(render(&audit, json)))
}

/// The audit as JSON, or one line per entry.
pub fn render(audit: &[AuditRecord], json: bool) -> String {
    if json {
        return serde_json::to_string_pretty(audit).unwrap_or_else(|_| "[]".to_string());
    }
    audit
        .iter()
        .map(|r| format!("{:>3} {} ({}) {}", r.seq, r.event, r.agent, r.detail))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "d446a-agent-conflict";

    fn fill(audit: &Audit, n: usize) {
        for i in 0..n {
            record(audit, KEY, "IntentSubmitted", "lb-1", format!("n={i}"));
        }
    }

    /// Past the cap the oldest entries go; `seq` runs on from the last entry
    /// (not from the length, which would repeat once the audit is full).
    #[test]
    fn the_audit_keeps_the_newest_1024_entries_and_seq_runs_on() {
        assert_eq!(MAX_AUDIT_RECORDS, 1024);
        let audit = Audit::default();
        fill(&audit, MAX_AUDIT_RECORDS);
        {
            let a = audit.lock().unwrap();
            assert_eq!(a.len(), MAX_AUDIT_RECORDS);
            assert_eq!(a[0].seq, 1);
            assert_eq!(a[MAX_AUDIT_RECORDS - 1].seq, MAX_AUDIT_RECORDS as u64);
        }
        fill(&audit, 3);
        let a = audit.lock().unwrap();
        assert_eq!(a.len(), MAX_AUDIT_RECORDS);
        assert_eq!(a[0].seq, 4, "the three oldest dropped");
        assert_eq!(a[0].detail, "n=3");
        let seqs: Vec<u64> = a.iter().rev().take(3).map(|r| r.seq).collect();
        assert_eq!(seqs, [1027, 1026, 1025]);
        assert!(a.windows(2).all(|w| w[1].seq == w[0].seq + 1));
    }

    #[test]
    fn agent_audit_refuses_an_unknown_argument() {
        let audit = Audit::default();
        fill(&audit, 1);
        assert_eq!(
            route_cli_with("agent-audit --yaml", Some(&audit)),
            Some(Err("agent-audit: unknown argument \"--yaml\"".to_string()))
        );
        assert_eq!(
            route_cli_with("agent-audit", Some(&audit)),
            Some(Ok("  1 IntentSubmitted (lb-1) n=0".to_string()))
        );
        assert!(route_cli_with("ue-list", Some(&audit)).is_none());
    }

    #[test]
    fn agent_audit_without_an_installed_audit_says_no_agent_demo_runs() {
        assert_eq!(
            route_cli_with("agent-audit --json", None),
            Some(Err(
                "agent-audit: no agent demo is running on this gNB".to_string()
            ))
        );
    }
}
