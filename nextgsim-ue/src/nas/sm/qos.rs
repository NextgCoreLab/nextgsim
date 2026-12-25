//! The authorized QoS rules and QoS flow descriptions of a PDU session: the checks and
//! operations of TS 24.501 §6.4.1.3 (establishment) and §6.3.2.4 (modification).

use nextgsim_gtp::qos::{lookup_5qi, QosResourceType};
use nextgsim_nas::messages::sm::qos::{
    decode_qos_flow_descriptions, decode_qos_rules, encode_default_rule_filter_deletion,
    encode_qos_flow_deletions, encode_qos_rule_deletions, PacketFilter, QosCodingError,
    QosFlowOperation, QosFlowParameters, QosRule, QosRuleOperation,
};
use nextgsim_nas::messages::sm::{PduSessionTypeValue, SmCause};

/// A QoS rule that the UE holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizedQosRule {
    /// QoS rule identifier
    pub id: u8,
    /// Whether this is the default QoS rule
    pub is_default: bool,
    /// The packet filters, uplink and downlink
    pub filters: Vec<PacketFilter>,
    /// The lower the value, the earlier the rule is evaluated
    pub precedence: u8,
    /// The QoS flow of the packets that match
    pub qfi: u8,
}

/// The QoS rules and QoS flow descriptions of a PDU session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionQos {
    rules: Vec<AuthorizedQosRule>,
    flows: Vec<(u8, QosFlowParameters)>,
}

/// What the UE asks the network to delete, because it is wrong, in a PDU SESSION
/// MODIFICATION REQUEST after the running procedure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QosDeletions {
    /// The 5GSM cause of the first error
    pub cause: SmCause,
    /// QoS rules
    pub rules: Vec<u8>,
    /// QoS flow descriptions
    pub flows: Vec<u8>,
    /// All packet filters of the default QoS rule: its identifier and theirs
    pub default_rule_filters: Option<(u8, Vec<u8>)>,
}

impl QosDeletions {
    /// The Requested QoS rules IE, when a rule is concerned
    pub fn encode_rules(&self) -> Option<Vec<u8>> {
        let mut rules = encode_qos_rule_deletions(&self.rules);
        if let Some((id, filters)) = &self.default_rule_filters {
            rules.extend(encode_default_rule_filter_deletion(*id, filters));
        }
        (!rules.is_empty()).then_some(rules)
    }

    /// The Requested QoS flow descriptions IE, when a description is concerned
    pub fn encode_flows(&self) -> Option<Vec<u8>> {
        (!self.flows.is_empty()).then(|| encode_qos_flow_deletions(&self.flows))
    }
}

/// Why the UE does not take the QoS rules and descriptions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QosRefusal {
    /// The PDU SESSION MODIFICATION COMMAND is rejected and nothing of it is used
    Reject(SmCause),
    /// The UE releases the PDU session
    Release(SmCause),
    /// The UE completes the modification and then releases the PDU session
    CompleteThenRelease(SmCause),
}

/// What is wrong with the GBR flow of the default QoS rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DefaultFlowError {
    /// Its description lacks a bit rate
    NoRates,
    /// It has no description
    NoDescription,
}

/// Collects what is to be deleted.
#[derive(Debug, Default)]
struct Deletions(Option<QosDeletions>);

impl Deletions {
    fn of(&mut self, cause: SmCause) -> &mut QosDeletions {
        self.0.get_or_insert_with(|| QosDeletions {
            cause,
            rules: Vec::new(),
            flows: Vec::new(),
            default_rule_filters: None,
        })
    }

    fn rule(&mut self, cause: SmCause, id: u8) {
        let rules = &mut self.of(cause).rules;
        if id != 0 && !rules.contains(&id) {
            rules.push(id);
        }
    }

    /// For an error in a rule of an ESTABLISHMENT ACCEPT: in the default rule it is the
    /// end of the session.
    fn rule_or_release(&mut self, cause: SmCause, is_default: bool, id: u8) -> Result<(), SmCause> {
        if is_default {
            return Err(cause);
        }
        self.rule(cause, id);
        Ok(())
    }

    fn flow(&mut self, cause: SmCause, qfi: u8) {
        let flows = &mut self.of(cause).flows;
        if qfi != 0 && !flows.contains(&qfi) {
            flows.push(qfi);
        }
    }

    fn take(self) -> Option<QosDeletions> {
        self.0.filter(|d| {
            !d.rules.is_empty() || !d.flows.is_empty() || d.default_rule_filters.is_some()
        })
    }
}

const SEMANTIC: SmCause = SmCause::SemanticErrorInQosOperation;
const SYNTACTICAL: SmCause = SmCause::SyntacticalErrorInQosOperation;

fn cause_of(error: QosCodingError) -> SmCause {
    match error {
        QosCodingError::Operation(_) => SYNTACTICAL,
        QosCodingError::PacketFilter(_) => SmCause::SyntacticalErrorsInPacketFilters,
    }
}

/// The errors in the packet filters themselves: components that exclude each other
/// (item c), and an identifier that occurs twice in one rule (item d, case 1).
fn filter_error(filters: &[PacketFilter]) -> Option<SmCause> {
    if filters.iter().any(PacketFilter::is_ineffective) {
        return Some(SmCause::SemanticErrorsInPacketFilters);
    }
    let twice = |f: &PacketFilter| filters.iter().filter(|g| g.id == f.id).count() > 1;
    filters
        .iter()
        .any(twice)
        .then_some(SmCause::SyntacticalErrorsInPacketFilters)
}

/// Whether a QoS flow with this 5QI needs guaranteed bit rates (TS 23.501 Table
/// 5.7.4-1, delay-critical GBR included).
fn is_gbr(five_qi: u8) -> bool {
    lookup_5qi(u16::from(five_qi)).is_some_and(|c| c.resource_type != QosResourceType::NonGbr)
}

impl SessionQos {
    /// The QoS rules, the ones to evaluate first at the start.
    pub fn rules(&self) -> &[AuthorizedQosRule] {
        &self.rules
    }

    /// The QoS flows that a rule or a description names, with what is known of them.
    pub fn flows(&self) -> Vec<(u8, QosFlowParameters)> {
        let mut flows = self.flows.clone();
        for rule in &self.rules {
            if !flows.iter().any(|(qfi, _)| *qfi == rule.qfi) {
                flows.push((rule.qfi, QosFlowParameters::default()));
            }
        }
        flows.sort_by_key(|(qfi, _)| *qfi);
        flows
    }

    fn rule(&self, id: u8) -> Option<&AuthorizedQosRule> {
        self.rules.iter().find(|r| r.id == id)
    }

    fn default_rule(&self) -> Option<&AuthorizedQosRule> {
        self.rules.iter().find(|r| r.is_default)
    }

    /// Puts `rule` in place of the one with its identifier, in order of precedence.
    fn store(&mut self, rule: AuthorizedQosRule) {
        self.rules.retain(|r| r.id != rule.id);
        self.rules.push(rule);
        self.rules.sort_by_key(|r| r.precedence);
    }

    fn set_flow(&mut self, qfi: u8, parameters: QosFlowParameters) {
        self.flows.retain(|(q, _)| *q != qfi);
        self.flows.push((qfi, parameters));
    }

    fn flow(&self, qfi: u8) -> Option<QosFlowParameters> {
        self.flows.iter().find(|(q, _)| *q == qfi).map(|(_, p)| *p)
    }

    /// Whether the flow is a GBR flow whose description lacks a bit rate. Without a
    /// 5QI in the description the QFI is the 5QI.
    fn lacks_rates(&self, qfi: u8) -> bool {
        self.flow(qfi)
            .is_some_and(|p| is_gbr(p.five_qi.unwrap_or(qfi)) && !p.has_gbr_rates())
    }

    /// Whether a rule names a GBR flow that has no description.
    fn lacks_description(&self, rule: &AuthorizedQosRule) -> bool {
        self.flow(rule.qfi).is_none() && is_gbr(rule.qfi)
    }

    /// The rules and descriptions of a PDU SESSION ESTABLISHMENT ACCEPT, and what of
    /// them is to be deleted (TS 24.501 §6.4.1.3). The error is the 5GSM cause to
    /// release the session with.
    pub fn from_accept(
        session_type: PduSessionTypeValue,
        rules: &[u8],
        flows: Option<&[u8]>,
    ) -> Result<(Self, Option<QosDeletions>), SmCause> {
        let mut qos = Self::default();
        let mut deletions = Deletions::default();
        let unstructured = session_type == PduSessionTypeValue::Unstructured;

        for received in decode_qos_rules(rules) {
            let rule = match received.rule {
                Ok(rule) => rule,
                Err(error) => {
                    deletions.rule_or_release(cause_of(error), received.is_default, received.id)?;
                    continue;
                }
            };
            let QosRule {
                id,
                operation,
                is_default,
                mut filters,
                precedence,
                qfi,
                ..
            } = rule;
            // Case a 4
            let (QosRuleOperation::Create, Some(precedence), Some(qfi)) =
                (operation, precedence, qfi)
            else {
                deletions.rule_or_release(SEMANTIC, is_default, id)?;
                continue;
            };
            // Case a 1, and case a 6 with one of the rules a default one
            if is_default && qos.default_rule().is_some()
                || qos.rule(id).is_some_and(|r| is_default || r.is_default)
            {
                return Err(SEMANTIC);
            }
            // Case a 7
            if unstructured && !is_default {
                deletions.rule(SEMANTIC, id);
                continue;
            }
            // Case a 11
            if !is_default && filters.iter().any(PacketFilter::is_match_all) {
                return Err(SEMANTIC);
            }
            if unstructured && !filters.is_empty() {
                // Case b 2
                let ids = filters.iter().map(|f| f.id).collect();
                deletions.of(SYNTACTICAL).default_rule_filters = Some((id, ids));
                filters.clear();
            } else if !unstructured && filters.is_empty() {
                // Case b 1
                deletions.rule_or_release(SYNTACTICAL, is_default, id)?;
                continue;
            }
            if let Some(cause) = filter_error(&filters) {
                deletions.rule_or_release(cause, is_default, id)?;
                continue;
            }
            // Case a 3; the rule that this one replaces (case a 6) does not count
            if qos
                .rules
                .iter()
                .any(|r| r.id != id && r.precedence == precedence)
            {
                return Err(SEMANTIC);
            }
            qos.store(AuthorizedQosRule {
                id,
                is_default,
                filters,
                precedence,
                qfi,
            });
        }
        // Case a 2
        let default_qfi = qos.default_rule().ok_or(SEMANTIC)?.qfi;

        for received in decode_qos_flow_descriptions(flows.unwrap_or_default()) {
            let qfi = received.qfi;
            match received.description {
                Err(error) => deletions.flow(cause_of(error), qfi),
                // Cases a 8 and a 10
                Ok(d)
                    if d.operation != QosFlowOperation::Create
                        || (unstructured && qfi != default_qfi) =>
                {
                    deletions.flow(SEMANTIC, qfi);
                }
                Ok(d) => qos.set_flow(qfi, d.parameters),
            }
        }

        // Cases b 4 and b 5
        qos.drop_incomplete_gbr(&mut deletions)
            .map_err(|_| SYNTACTICAL)?;
        Ok((qos, deletions.take()))
    }

    /// Deletes the GBR flows without their bit rates, with their rules, and the rules
    /// of GBR flows without a description. An error when the default rule is one.
    fn drop_incomplete_gbr(&mut self, deletions: &mut Deletions) -> Result<(), DefaultFlowError> {
        let mut flows: Vec<u8> = self.flows.iter().map(|(qfi, _)| *qfi).collect();
        flows.retain(|qfi| self.lacks_rates(*qfi));
        for qfi in flows {
            if self.default_rule().is_some_and(|r| r.qfi == qfi) {
                return Err(DefaultFlowError::NoRates);
            }
            deletions.flow(SYNTACTICAL, qfi);
            for rule in self.rules.iter().filter(|r| r.qfi == qfi) {
                deletions.rule(SYNTACTICAL, rule.id);
            }
            self.flows.retain(|(q, _)| *q != qfi);
            self.rules.retain(|r| r.qfi != qfi);
        }
        let without: Vec<(u8, bool)> = self
            .rules
            .iter()
            .filter(|r| self.lacks_description(r))
            .map(|r| (r.id, r.is_default))
            .collect();
        for (id, is_default) in without {
            if is_default {
                return Err(DefaultFlowError::NoDescription);
            }
            deletions.rule(SYNTACTICAL, id);
            self.rules.retain(|r| r.id != id);
        }
        Ok(())
    }

    /// The rules and descriptions after a PDU SESSION MODIFICATION COMMAND, and what
    /// of them is to be deleted (TS 24.501 §6.3.2.4). `self` stays as it is, for a
    /// command that is rejected changes nothing.
    pub fn after_command(
        &self,
        session_type: PduSessionTypeValue,
        rules: Option<&[u8]>,
        flows: Option<&[u8]>,
    ) -> Result<(Self, Option<QosDeletions>), QosRefusal> {
        let mut next = self.clone();
        let mut deletions = Deletions::default();
        let rules = decode_qos_rules(rules.unwrap_or_default());
        let flows = decode_qos_flow_descriptions(flows.unwrap_or_default());
        let rule_ids: Vec<u8> = rules.iter().map(|r| r.id).collect();
        let flow_ids: Vec<u8> = flows.iter().map(|f| f.qfi).collect();

        for received in rules {
            let rule = received.rule.map_err(|e| QosRefusal::Reject(cause_of(e)))?;
            next.apply_rule(self, session_type, rule, &mut deletions)?;
        }
        let unstructured = session_type == PduSessionTypeValue::Unstructured;
        for received in flows {
            let d = received
                .description
                .map_err(|e| QosRefusal::Reject(cause_of(e)))?;
            // Case a 16
            let default_qfi = next.default_rule().map(|r| r.qfi);
            if unstructured && d.operation != QosFlowOperation::Delete && default_qfi != Some(d.qfi)
            {
                deletions.flow(SEMANTIC, d.qfi);
                continue;
            }
            match (d.operation, next.flow(d.qfi)) {
                // Case a 12: the old one is replaced
                (QosFlowOperation::Create, _) => next.set_flow(d.qfi, d.parameters),
                // Case a 14: no error when there is none
                (QosFlowOperation::Delete, _) => next.flows.retain(|(q, _)| *q != d.qfi),
                // Case a 13
                (_, None) => return Err(QosRefusal::Reject(SEMANTIC)),
                (QosFlowOperation::Replace, Some(_)) => next.set_flow(d.qfi, d.parameters),
                (QosFlowOperation::Extend, Some(old)) => {
                    next.set_flow(d.qfi, old.extended_with(d.parameters));
                }
            }
        }

        // Cases b 7 and b 8. The rest of the command is used when it has another valid
        // rule, or in case b 8 another valid description; else it is rejected.
        let mut incomplete = Deletions::default();
        match next.drop_incomplete_gbr(&mut incomplete) {
            Ok(()) => {}
            Err(DefaultFlowError::NoRates) => return Err(QosRefusal::Release(SYNTACTICAL)),
            Err(DefaultFlowError::NoDescription) => {
                let default = next.default_rule().map(|r| r.id);
                return Err(if rule_ids.iter().any(|id| Some(*id) != default) {
                    QosRefusal::CompleteThenRelease(SYNTACTICAL)
                } else {
                    QosRefusal::Reject(SYNTACTICAL)
                });
            }
        }
        if let Some(found) = incomplete.take() {
            let other_rule = rule_ids.iter().any(|id| !found.rules.contains(id));
            let other_flow =
                !found.flows.is_empty() && flow_ids.iter().any(|q| !found.flows.contains(q));
            if !other_rule && !other_flow {
                return Err(QosRefusal::Reject(SYNTACTICAL));
            }
            for id in found.rules {
                deletions.rule(SYNTACTICAL, id);
            }
            for qfi in found.flows {
                deletions.flow(SYNTACTICAL, qfi);
            }
        }
        Ok((next, deletions.take()))
    }

    /// Carries out one rule operation of a command. `before` is what the session had
    /// before the command.
    fn apply_rule(
        &mut self,
        before: &Self,
        session_type: PduSessionTypeValue,
        rule: QosRule,
        deletions: &mut Deletions,
    ) -> Result<(), QosRefusal> {
        use QosRefusal::{Reject, Release};
        use QosRuleOperation as Op;
        let unstructured = session_type == PduSessionTypeValue::Unstructured;
        let QosRule {
            id,
            operation,
            is_default,
            filters,
            deleted_filters,
            precedence,
            qfi,
        } = rule;
        let existing = self.rule(id).cloned();

        if operation == Op::Delete {
            // Case a 4; case a 11 is no error
            if existing.is_some_and(|r| r.is_default) {
                return Err(Release(SEMANTIC));
            }
            self.rules.retain(|r| r.id != id);
            return Ok(());
        }
        // Case b 1
        let no_filters = match operation {
            Op::Create | Op::AddFilters | Op::ReplaceFilters => filters.is_empty(),
            Op::DeleteFilters => deleted_filters.is_empty(),
            Op::KeepFilters | Op::Delete => false,
        };
        if no_filters && !unstructured {
            return Err(Reject(SYNTACTICAL));
        }
        if let Some(cause) = filter_error(&filters) {
            return Err(Reject(cause));
        }

        let brings_match_all = filters.iter().any(PacketFilter::is_match_all);
        let mut result = if operation == Op::Create {
            // Case a 3
            let other_default = self.default_rule().is_some_and(|r| r.id != id);
            // Case a 7: only a rule that is not the default one is replaced
            let replaces_default = existing.is_some_and(|r| r.is_default || is_default);
            if (is_default && other_default) || replaces_default {
                return Err(Reject(SEMANTIC));
            }
            // Case a 10
            if unstructured && !is_default {
                deletions.rule(SEMANTIC, id);
                return Ok(());
            }
            AuthorizedQosRule {
                id,
                is_default,
                filters: filters.clone(),
                precedence: precedence.unwrap_or(u8::MAX),
                qfi: qfi.unwrap_or_default(),
            }
        } else {
            // Case a 8, and cases a 1 and a 2
            let mut result = existing.ok_or(Reject(SEMANTIC))?;
            if result.is_default != is_default {
                return Err(Reject(SEMANTIC));
            }
            result.precedence = precedence.unwrap_or(result.precedence);
            result.qfi = qfi.unwrap_or(result.qfi);
            match operation {
                Op::ReplaceFilters => result.filters.clone_from(&filters),
                Op::AddFilters => {
                    // Case a 17
                    if is_default
                        && brings_match_all
                        && result.filters.iter().any(PacketFilter::is_match_all)
                    {
                        return Err(Reject(SEMANTIC));
                    }
                    // Case d 1: a filter with the identifier of an old one replaces it
                    result
                        .filters
                        .retain(|old| !filters.iter().any(|new| new.id == old.id));
                    result.filters.extend(filters.iter().cloned());
                }
                // Case b 3: a filter that does not exist is no error
                Op::DeleteFilters => {
                    result.filters.retain(|f| !deleted_filters.contains(&f.id));
                }
                Op::Create | Op::Delete | Op::KeepFilters => {}
            }
            result
        };
        // Case a 18
        if !is_default && brings_match_all {
            return Err(Reject(SEMANTIC));
        }
        // Case b 6
        if unstructured && !result.filters.is_empty() {
            let ids = result.filters.iter().map(|f| f.id).collect();
            deletions.of(SYNTACTICAL).default_rule_filters = Some((id, ids));
            result.filters.clear();
        }
        // Case a 6
        if operation == Op::DeleteFilters && !unstructured && result.filters.is_empty() {
            if is_default {
                return Err(Release(SEMANTIC));
            }
            deletions.rule(SEMANTIC, id);
            self.rules.retain(|r| r.id != id);
            return Ok(());
        }
        // Case a 5
        let same = |r: &&AuthorizedQosRule| r.id != id && r.precedence == result.precedence;
        if let Some(old) = self.rules.iter().find(same) {
            if before.rule(old.id) != Some(old) {
                // Both came with this command
                return Err(Reject(SEMANTIC));
            }
            if old.is_default {
                return Err(Release(SEMANTIC));
            }
            let old = old.id;
            deletions.rule(SEMANTIC, old);
            self.rules.retain(|r| r.id != old);
        }
        self.store(result);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
