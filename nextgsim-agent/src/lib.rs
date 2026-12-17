//! AI Agent Framework (AAF) for 6G Networks
//!
//! Research prototype for multi-agent coordination in 6G networks:
//! - OAuth 2.0 agent authentication (modeled; token issuance/validation are
//!   local stubs for simulation, NOT real IdP verification)
//! - Intent-based networking with real execution
//! - Conflict detection and resolution between competing intents
//! - Safety constraints and guardrails
//! - Multi-agent coordination protocol with role hierarchy
//! - Decision audit trail
//!
//! # TR 22.870 mapping
//!
//! Prototypes the AI-Agent use cases of TR 22.870 §6.41 (authentication and
//! authorisation for AI Agents), §6.45 (flexible UE-Network coordination through
//! AI Agent(s)) and §6.46 (AI Agent management). TR 22.870 is a Stage-1 study;
//! these are potential requirements with no Stage-3 wire spec — this crate is a
//! research prototype, not a conformant implementation. OAuth2/introspection are
//! NOT mandated by the TR.
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────────────┐
//! │                           Agent Framework                                │
//! │  ┌─────────────────────────────────────────────────────────────────┐   │
//! │  │ Agent Coordinator                                                │   │
//! │  │  • Agent registration & authentication                          │   │
//! │  │  • Intent routing & execution                                   │   │
//! │  │  • Conflict resolution                                          │   │
//! │  │  • Safety guardrails                                            │   │
//! │  │  • Decision audit trail                                         │   │
//! │  └─────────────────────────────────────────────────────────────────┘   │
//! │  ┌─────────────────────────────────────────────────────────────────┐   │
//! │  │ Agent Types                                                      │   │
//! │  │  • Mobility Agent                                                │   │
//! │  │  • Resource Agent                                                │   │
//! │  │  • QoS Agent                                                     │   │
//! │  │  • Security Agent                                                │   │
//! │  │  • Slicing Agent                                                 │   │
//! │  └─────────────────────────────────────────────────────────────────┘   │
//! │  ┌─────────────────────────────────────────────────────────────────┐   │
//! │  │ Multi-Agent Coordination                                        │   │
//! │  │  • Role hierarchy (Network > Region > Cell)                     │   │
//! │  │  • Agent-to-agent messaging (Request/Response/Notify)           │   │
//! │  │  • Composite intents (cooperative multi-agent goals)            │   │
//! │  └─────────────────────────────────────────────────────────────────┘   │
//! │  ┌─────────────────────────────────────────────────────────────────┐   │
//! │  │ Authentication                                                   │   │
//! │  │  • OAuth 2.0 tokens                                              │   │
//! │  │  • Capability-based access                                       │   │
//! │  └─────────────────────────────────────────────────────────────────┘   │
//! └─────────────────────────────────────────────────────────────────────────┘
//! ```

// ---------------------------------------------------------------------------
// Sub-modules
// ---------------------------------------------------------------------------

pub mod audit;
pub mod conflict;
pub mod coordination;
pub mod execution;
pub mod learning;
pub mod nkef_bridge;
pub mod nwdaf_bridge;
pub mod safety;

// ---------------------------------------------------------------------------
// Re-exports for convenience
// ---------------------------------------------------------------------------

pub use audit::{AuditEntry, AuditEvent, AuditTrail};
pub use conflict::{
    BlockedIntentNotification, Conflict, ConflictDetector, ConflictResolutionOutcome,
    ConflictResolver, ContestedResource, IntentQueue, PersistentIntentStore,
    PersistentIntentStoreBuilder, ResolutionStrategy,
};
pub use coordination::{
    AgentProfile, AgentRole, CompositeIntent, CompositeState, CoordinationMessage,
    CrossProcessMessage, DistributedCoordinator, MessagePayload, MessageRouter, SubIntentEntry,
};
pub use execution::{
    AdjustQosExecutor, AffectedResource, CreateSliceExecutor, ExecutorRegistry,
    InMemoryStateProvider, IntentExecutionResult, IntentExecutor, IntentStatus,
    ModifySliceExecutor, OptimizeResourcesExecutor, QueryExecutor, ResourceAccess, ResourceKind,
    StateProvider, TriggerHandoverExecutor,
};
pub use learning::{Action, Algorithm, Experience, LearningConfig, LearningError, RLAgent, State};
pub use safety::{
    ForbiddenAction, ForbiddenRule, SafetyChecker, SafetyPolicy, SafetyPolicyOverride,
    SafetyViolation, ViolationSeverity,
};

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Monotonic intent counter (avoids duplicate IDs within the same second)
// ---------------------------------------------------------------------------

static INTENT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns current timestamp in milliseconds since UNIX epoch.
fn timestamp_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Core types (unchanged public API)
// ---------------------------------------------------------------------------

/// Agent identifier
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AgentId(pub String);

impl AgentId {
    /// Creates a new agent ID
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

impl std::fmt::Display for AgentId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Agent type classification
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AgentType {
    /// Mobility management agent
    Mobility,
    /// Resource allocation agent
    Resource,
    /// `QoS` optimization agent
    Qos,
    /// Security monitoring agent
    Security,
    /// Network slicing agent
    Slicing,
    /// Custom agent
    Custom,
}

/// Agent capabilities
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentCapabilities {
    /// Can read network state
    pub read_state: bool,
    /// Can modify network configuration
    pub modify_config: bool,
    /// Can trigger actions (handover, etc.)
    pub trigger_actions: bool,
    /// Allowed intents
    pub allowed_intents: Vec<String>,
    /// Resource limits
    pub resource_limits: ResourceLimits,
}

impl Default for AgentCapabilities {
    fn default() -> Self {
        Self {
            read_state: true,
            modify_config: false,
            trigger_actions: false,
            allowed_intents: vec!["query".to_string()],
            resource_limits: ResourceLimits::default(),
        }
    }
}

/// Resource limits for an agent
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceLimits {
    /// Maximum requests per second
    pub max_requests_per_second: u32,
    /// Maximum concurrent operations
    pub max_concurrent_ops: u32,
    /// Maximum data access scope
    pub max_data_scope: DataScope,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_requests_per_second: 100,
            max_concurrent_ops: 10,
            max_data_scope: DataScope::Cell,
        }
    }
}

/// Data access scope
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DataScope {
    /// Single UE
    Ue,
    /// Single cell
    Cell,
    /// Regional (multiple cells)
    Regional,
    /// Global (entire network)
    Global,
}

/// OAuth 2.0 token for agent authentication
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentToken {
    /// Token string
    pub token: String,
    /// Agent ID
    pub agent_id: AgentId,
    /// Expiration time
    pub expires_at: u64,
    /// Granted scopes
    pub scopes: Vec<String>,
}

impl AgentToken {
    /// Checks if the token is valid
    pub fn is_valid(&self) -> bool {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        self.expires_at > now
    }

    /// Checks if token has a specific scope
    pub fn has_scope(&self, scope: &str) -> bool {
        self.scopes.iter().any(|s| s == scope || s == "*")
    }
}

// ---------------------------------------------------------------------------
// OAuth 2.0 Identity Provider (IdP) Integration
// ---------------------------------------------------------------------------

/// OAuth 2.0 grant types
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GrantType {
    /// Authorization Code flow (most secure)
    AuthorizationCode,
    /// Client Credentials flow (service-to-service)
    ClientCredentials,
    /// Refresh Token flow
    RefreshToken,
}

/// OAuth 2.0 token request
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenRequest {
    /// Grant type
    pub grant_type: GrantType,
    /// Client ID
    pub client_id: String,
    /// Client secret
    pub client_secret: String,
    /// Authorization code (for `AuthorizationCode` grant)
    pub code: Option<String>,
    /// Refresh token (for `RefreshToken` grant)
    pub refresh_token: Option<String>,
    /// Requested scopes
    pub scopes: Vec<String>,
}

/// OAuth 2.0 token response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenResponse {
    /// Access token
    pub access_token: String,
    /// Token type (usually "Bearer")
    pub token_type: String,
    /// Expiration time in seconds
    pub expires_in: u64,
    /// Refresh token (optional)
    pub refresh_token: Option<String>,
    /// Granted scopes
    pub scope: String,
}

/// Emits the simulated-validate warning at most once per process.
static SIMULATED_VALIDATE_WARN: std::sync::Once = std::sync::Once::new();

/// Authentication mode for [`OAuth2Client`].
///
/// SECURITY: this crate does not talk to a real IdP. `Strict` (the default)
/// therefore default-denies any token the client did not itself issue, so an
/// attacker cannot authenticate with an arbitrary `oauth2_`-prefixed string.
/// `Simulated` additionally accepts any well-formed `oauth2_`-prefixed token
/// (emitting a loud one-time runtime warning) and must only be used in clearly
/// simulated environments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AuthMode {
    /// Default-deny: only client-issued, unexpired tokens validate.
    #[default]
    Strict,
    /// Simulation: also accept any `oauth2_`-prefixed token (loud warning).
    Simulated,
}

/// OAuth 2.0 Identity Provider client
///
/// Models OAuth 2.0 flows for simulation. Token issuance and validation are
/// LOCAL STUBS — there is no real IdP, signature check or introspection. See
/// [`AuthMode`]; `validate_token` default-denies tokens the client did not issue.
pub struct OAuth2Client {
    /// `IdP` authorization endpoint
    _auth_endpoint: String,
    /// `IdP` token endpoint
    _token_endpoint: String,
    /// Client ID
    client_id: String,
    /// Client secret
    _client_secret: String,
    /// Cached tokens by agent ID
    token_cache: std::sync::Mutex<HashMap<AgentId, TokenResponse>>,
    /// Tokens this client has issued: access_token -> absolute expiry (epoch s).
    /// `validate_token` only trusts tokens recorded here (and unexpired).
    issued_tokens: std::sync::Mutex<HashMap<String, u64>>,
    /// Authentication mode (default [`AuthMode::Strict`]).
    auth_mode: AuthMode,
}

impl OAuth2Client {
    /// Creates a new OAuth 2.0 client in the default-deny [`AuthMode::Strict`].
    pub fn new(
        auth_endpoint: impl Into<String>,
        token_endpoint: impl Into<String>,
        client_id: impl Into<String>,
        client_secret: impl Into<String>,
    ) -> Self {
        Self {
            _auth_endpoint: auth_endpoint.into(),
            _token_endpoint: token_endpoint.into(),
            client_id: client_id.into(),
            _client_secret: client_secret.into(),
            token_cache: std::sync::Mutex::new(HashMap::new()),
            issued_tokens: std::sync::Mutex::new(HashMap::new()),
            auth_mode: AuthMode::Strict,
        }
    }

    /// Sets the [`AuthMode`] (builder-style). `Simulated` loosens validation to
    /// also accept any `oauth2_`-prefixed token; use only in simulated setups.
    pub fn with_auth_mode(mut self, mode: AuthMode) -> Self {
        self.auth_mode = mode;
        self
    }

    /// Records an issued access token and its absolute expiry so
    /// `validate_token` can later trust it.
    fn record_issued(&self, access_token: &str, expires_at: u64) {
        let mut issued = self.issued_tokens.lock().unwrap();
        issued.insert(access_token.to_string(), expires_at);
    }

    /// Requests an access token using client credentials flow
    ///
    /// This is suitable for service-to-service authentication where
    /// no user interaction is required.
    pub fn request_token_client_credentials(
        &self,
        agent_id: &AgentId,
        scopes: Vec<String>,
    ) -> Result<AgentToken, String> {
        // Placeholder implementation - in production this would:
        // 1. Make HTTP POST to token_endpoint with client credentials
        // 2. Parse the JSON response
        // 3. Validate the response
        // 4. Cache the token

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let token_response = TokenResponse {
            access_token: format!("oauth2_{}_{}", self.client_id, uuid_simple()),
            token_type: "Bearer".to_string(),
            expires_in: 3600,
            refresh_token: Some(format!("refresh_{}_{}", self.client_id, uuid_simple())),
            scope: scopes.join(" "),
        };

        let expires_at = now + token_response.expires_in;

        // Cache the response
        {
            let mut cache = self.token_cache.lock().unwrap();
            cache.insert(agent_id.clone(), token_response.clone());
        }
        // Record so validate_token can later trust this token.
        self.record_issued(&token_response.access_token, expires_at);

        Ok(AgentToken {
            token: token_response.access_token,
            agent_id: agent_id.clone(),
            expires_at,
            scopes,
        })
    }

    /// Validates a token.
    ///
    /// SECURITY: there is no real IdP introspection here. By default
    /// ([`AuthMode::Strict`]) this **default-denies**: only a token this client
    /// itself issued (recorded in `issued_tokens`) and still unexpired returns
    /// `Ok(true)`. A token never issued by this client — even a well-formed
    /// `oauth2_`-prefixed string — is rejected. Under [`AuthMode::Simulated`] an
    /// unrecognised `oauth2_`-prefixed token is additionally accepted, but only
    /// after emitting a loud one-time runtime warning so the stub path is
    /// obvious. Expired client-issued tokens are always rejected.
    pub fn validate_token(&self, token: &str) -> Result<bool, String> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        // Trust only tokens this client issued, and only while unexpired.
        if let Some(&expires_at) = self.issued_tokens.lock().unwrap().get(token) {
            return Ok(expires_at > now);
        }

        match self.auth_mode {
            // Default-deny anything we did not issue.
            AuthMode::Strict => Ok(false),
            // Simulation-only: accept a well-formed prefix, loudly.
            AuthMode::Simulated => {
                if token.starts_with("oauth2_") {
                    SIMULATED_VALIDATE_WARN.call_once(|| {
                        tracing::warn!(
                            "agent OAuth validate_token: SIMULATED accept — NOT real IdP introspection"
                        );
                    });
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
        }
    }

    /// Refreshes a token using a refresh token
    pub fn refresh_token(
        &self,
        agent_id: &AgentId,
        refresh_token: &str,
    ) -> Result<AgentToken, String> {
        // Placeholder implementation - in production this would:
        // 1. Make HTTP POST to token_endpoint with refresh token
        // 2. Parse the JSON response
        // 3. Update the cached token

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let token_response = TokenResponse {
            access_token: format!("oauth2_refreshed_{}_{}", self.client_id, uuid_simple()),
            token_type: "Bearer".to_string(),
            expires_in: 3600,
            refresh_token: Some(refresh_token.to_string()),
            scope: "read write".to_string(),
        };

        let expires_at = now + token_response.expires_in;

        // Update cache
        {
            let mut cache = self.token_cache.lock().unwrap();
            cache.insert(agent_id.clone(), token_response.clone());
        }
        // Record so validate_token can later trust the refreshed token.
        self.record_issued(&token_response.access_token, expires_at);

        Ok(AgentToken {
            token: token_response.access_token,
            agent_id: agent_id.clone(),
            expires_at,
            scopes: vec!["read".to_string(), "write".to_string()],
        })
    }

    /// Revokes a token
    pub fn revoke_token(&self, token: &str) -> Result<(), String> {
        // Placeholder implementation - in production this would:
        // 1. Make HTTP POST to revocation endpoint
        // 2. Handle the response

        if !token.starts_with("oauth2_") {
            return Err("Invalid token format".to_string());
        }

        Ok(())
    }

    /// Returns the cached token for an agent, if available
    pub fn get_cached_token(&self, agent_id: &AgentId) -> Option<TokenResponse> {
        let cache = self.token_cache.lock().unwrap();
        cache.get(agent_id).cloned()
    }

    /// Clears the token cache
    pub fn clear_cache(&self) {
        let mut cache = self.token_cache.lock().unwrap();
        cache.clear();
    }
}

/// Intent representing an agent's desired action
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Intent {
    /// Unique intent ID
    pub id: String,
    /// Source agent
    pub agent_id: AgentId,
    /// Intent type
    pub intent_type: IntentType,
    /// Target (UE ID, cell ID, etc.)
    pub target: Option<String>,
    /// Parameters
    pub parameters: HashMap<String, String>,
    /// Priority (1-10, higher = more important)
    pub priority: u8,
    /// Timestamp (milliseconds since epoch)
    pub timestamp_ms: u64,
}

impl Intent {
    /// Creates a new intent
    pub fn new(agent_id: AgentId, intent_type: IntentType) -> Self {
        Self {
            id: uuid_simple(),
            agent_id,
            intent_type,
            target: None,
            parameters: HashMap::new(),
            priority: 5,
            timestamp_ms: timestamp_now(),
        }
    }

    /// Sets the target
    pub fn with_target(mut self, target: impl Into<String>) -> Self {
        self.target = Some(target.into());
        self
    }

    /// Adds a parameter
    pub fn with_param(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.parameters.insert(key.into(), value.into());
        self
    }

    /// Sets the priority
    pub fn with_priority(mut self, priority: u8) -> Self {
        self.priority = priority.min(10);
        self
    }
}

/// Intent types
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IntentType {
    /// Query network state
    Query,
    /// Optimize resource allocation
    OptimizeResources,
    /// Trigger handover
    TriggerHandover,
    /// Adjust `QoS`
    AdjustQos,
    /// Create network slice
    CreateSlice,
    /// Modify network slice
    ModifySlice,
    /// Custom intent
    Custom(String),
}

/// Intent resolution result (backward-compatible simple form).
///
/// For richer results see [`IntentExecutionResult`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntentResult {
    /// Intent ID
    pub intent_id: String,
    /// Whether the intent was fulfilled
    pub success: bool,
    /// Result data
    pub data: HashMap<String, String>,
    /// Error message if failed
    pub error: Option<String>,
}

impl From<IntentExecutionResult> for IntentResult {
    fn from(r: IntentExecutionResult) -> Self {
        Self {
            intent_id: r.intent_id,
            success: r.status == IntentStatus::Success,
            data: r.output,
            error: r.message,
        }
    }
}

/// Agent registration
#[derive(Debug, Clone)]
pub struct AgentRegistration {
    /// Agent ID
    pub agent_id: AgentId,
    /// Agent type
    pub agent_type: AgentType,
    /// Capabilities
    pub capabilities: AgentCapabilities,
    /// Registration time
    pub registered_at: Instant,
    /// Last heartbeat
    pub last_heartbeat: Instant,
    /// Active token
    pub token: Option<AgentToken>,
}

// ---------------------------------------------------------------------------
// AgentCoordinator -- integrated with all new subsystems
// ---------------------------------------------------------------------------

/// Agent coordinator for multi-agent management.
///
/// The coordinator now integrates:
/// - **Execution**: real intent execution through [`ExecutorRegistry`]
/// - **Conflict resolution**: via [`IntentQueue`] with configurable strategy
/// - **Safety**: pre-execution validation through [`SafetyChecker`]
/// - **Coordination**: agent messaging and composite intents via [`MessageRouter`]
/// - **Audit**: decision trail via [`AuditTrail`]
///
/// The original public API (`register_agent`, `submit_intent`, `process_intents`,
/// etc.) is fully preserved.
#[derive(Debug)]
pub struct AgentCoordinator {
    /// Registered agents
    agents: HashMap<AgentId, AgentRegistration>,
    /// Token lifetime
    token_lifetime: Duration,
    /// Next token ID
    next_token_id: u64,

    // -- New subsystems --
    /// Intent executor registry.
    executor_registry: ExecutorRegistry,
    /// Network state provider.
    state_provider: std::sync::Arc<dyn StateProvider>,
    /// Intent queue with conflict checking.
    intent_queue: IntentQueue,
    /// Safety checker.
    safety_checker: SafetyChecker,
    /// Multi-agent message router.
    message_router: MessageRouter,
    /// Decision audit trail.
    audit_trail: AuditTrail,
}

impl AgentCoordinator {
    /// Creates a new coordinator with default subsystems.
    pub fn new() -> Self {
        Self {
            agents: HashMap::new(),
            token_lifetime: Duration::from_secs(3600), // 1 hour
            next_token_id: 1,
            executor_registry: ExecutorRegistry::new(),
            state_provider: std::sync::Arc::new(InMemoryStateProvider::new()),
            intent_queue: IntentQueue::default(),
            safety_checker: SafetyChecker::default(),
            message_router: MessageRouter::new(),
            audit_trail: AuditTrail::default(),
        }
    }

    /// Creates a coordinator with custom configuration.
    pub fn with_config(
        state_provider: std::sync::Arc<dyn StateProvider>,
        resolution_strategy: ResolutionStrategy,
        safety_policy: SafetyPolicy,
        audit_capacity: usize,
    ) -> Self {
        Self {
            agents: HashMap::new(),
            token_lifetime: Duration::from_secs(3600),
            next_token_id: 1,
            executor_registry: ExecutorRegistry::new(),
            state_provider,
            intent_queue: IntentQueue::new(resolution_strategy),
            safety_checker: SafetyChecker::new(safety_policy),
            message_router: MessageRouter::new(),
            audit_trail: AuditTrail::new(audit_capacity),
        }
    }

    // -----------------------------------------------------------------------
    // Original public API (backward compatible)
    // -----------------------------------------------------------------------

    /// Registers an agent
    pub fn register_agent(
        &mut self,
        agent_id: AgentId,
        agent_type: AgentType,
        capabilities: AgentCapabilities,
    ) -> AgentToken {
        let registration = AgentRegistration {
            agent_id: agent_id.clone(),
            agent_type,
            capabilities,
            registered_at: Instant::now(),
            last_heartbeat: Instant::now(),
            token: None,
        };

        // Generate token
        let token = self.generate_token(&agent_id);

        let mut reg = registration;
        reg.token = Some(token.clone());
        self.agents.insert(agent_id.clone(), reg);

        // Register in the message router with a default CellLevel role.
        self.message_router.register_agent(AgentProfile {
            agent_id: agent_id.clone(),
            agent_type,
            role: AgentRole::CellLevel,
            scope: None,
        });

        // Audit.
        self.audit_trail
            .record_agent_registered(&agent_id, &format!("{agent_type:?}"));

        token
    }

    /// Registers an agent with an explicit role for multi-agent coordination.
    pub fn register_agent_with_role(
        &mut self,
        agent_id: AgentId,
        agent_type: AgentType,
        capabilities: AgentCapabilities,
        role: AgentRole,
        scope: Option<String>,
    ) -> AgentToken {
        let token = self.register_agent(agent_id.clone(), agent_type, capabilities);

        // Override the default CellLevel profile with the requested role.
        self.message_router.register_agent(AgentProfile {
            agent_id,
            agent_type,
            role,
            scope,
        });

        token
    }

    /// Generates an authentication token
    fn generate_token(&mut self, agent_id: &AgentId) -> AgentToken {
        let token_id = self.next_token_id;
        self.next_token_id += 1;

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        AgentToken {
            token: format!("agent_token_{}_{}", agent_id.0, token_id),
            agent_id: agent_id.clone(),
            expires_at: now + self.token_lifetime.as_secs(),
            scopes: vec!["read".to_string(), "write".to_string()],
        }
    }

    /// Refreshes an agent's token
    pub fn refresh_token(&mut self, agent_id: &AgentId) -> Option<AgentToken> {
        // Check if agent exists first
        if !self.agents.contains_key(agent_id) {
            return None;
        }

        // Generate token (this borrows self immutably)
        let token = self.generate_token(agent_id);

        // Now mutate the registration
        if let Some(registration) = self.agents.get_mut(agent_id) {
            registration.token = Some(token.clone());
            registration.last_heartbeat = Instant::now();
            Some(token)
        } else {
            None
        }
    }

    /// Validates a token
    pub fn validate_token(&self, token: &str) -> Option<&AgentRegistration> {
        self.agents.values().find(|reg| {
            reg.token
                .as_ref()
                .map(|t| t.token == token && t.is_valid())
                .unwrap_or(false)
        })
    }

    /// Submits an intent.
    ///
    /// The intent goes through:
    /// 1. Agent capability check
    /// 2. Safety policy validation
    /// 3. Conflict detection against the intent queue
    ///
    /// If any check fails the intent is rejected and the error is returned.
    pub fn submit_intent(&mut self, intent: Intent) -> Result<(), String> {
        // Validate agent is registered and get capabilities
        let registration = self
            .agents
            .get(&intent.agent_id)
            .ok_or_else(|| "Agent not registered".to_string())?;
        let caps = &registration.capabilities;

        match intent.intent_type {
            IntentType::Query if !caps.read_state => {
                return Err("Agent lacks read_state capability".to_string());
            }
            IntentType::TriggerHandover | IntentType::AdjustQos if !caps.trigger_actions => {
                return Err("Agent lacks trigger_actions capability".to_string());
            }
            IntentType::OptimizeResources | IntentType::CreateSlice | IntentType::ModifySlice
                if !caps.modify_config =>
            {
                return Err("Agent lacks modify_config capability".to_string());
            }
            _ => {}
        }

        // Safety check -- project the resources that would be affected.
        let projected: Vec<AffectedResource> = ConflictDetector::projected_write_resources(&intent)
            .into_iter()
            .map(|cr| AffectedResource {
                kind: cr.kind,
                id: cr.id,
                access: ResourceAccess::Write,
            })
            .collect();

        if let Err(violations) = self.safety_checker.validate(&intent, &projected) {
            for v in &violations {
                self.audit_trail.record_safety_violation(
                    &intent.agent_id,
                    &intent.id,
                    &v.rule_description,
                    &format!("{:?}", v.severity),
                );
            }
            let msgs: Vec<String> = violations.into_iter().map(|v| v.rule_description).collect();
            return Err(format!("Safety violation: {}", msgs.join("; ")));
        }

        // Conflict check via the intent queue. Whatever it did (accepted,
        // blocked the intent, or superseded queued ones), the in-flight
        // handovers are the queued ones (#613).
        let enqueued = self.intent_queue.enqueue(intent.clone());
        self.sync_active_handovers();
        match enqueued {
            Ok(()) => Ok(()),
            Err(notification) => {
                self.audit_trail.record_blocked(
                    &notification.agent_id,
                    &notification.intent_id,
                    &notification.winner_intent_id,
                    &notification.reason,
                );
                Err(format!(
                    "Intent blocked by conflict: {}",
                    notification.reason
                ))
            }
        }
    }

    /// Processes pending intents with real execution.
    ///
    /// Returns the backward-compatible [`IntentResult`] vec.  For richer
    /// results use [`Self::process_intents_full`].
    pub fn process_intents(&mut self) -> Vec<IntentResult> {
        self.process_intents_full()
            .into_iter()
            .map(IntentResult::from)
            .collect()
    }

    /// Processes pending intents and returns rich [`IntentExecutionResult`]s.
    ///
    /// Intents are:
    /// 1. Sorted by priority (highest first)
    /// 2. Executed through the [`ExecutorRegistry`]
    /// 3. Recorded in the [`AuditTrail`]
    pub fn process_intents_full(&mut self) -> Vec<IntentExecutionResult> {
        // nextgsim#483: execute ONLY what the conflict-checked queue holds. A
        // second list beside it kept every submitted intent, so an intent the
        // queue superseded (or a later one blocked by it) still executed.
        let mut intents: Vec<Intent> = self.intent_queue.drain_ready();
        // Highest priority first; the stable sort keeps submission order on ties.
        intents.sort_by_key(|i| std::cmp::Reverse(i.priority));

        let mut results = Vec::with_capacity(intents.len());

        for intent in &intents {
            let result = self
                .executor_registry
                .execute(intent, self.state_provider.as_ref());

            // Record in audit trail.
            self.audit_trail
                .record_execution(&intent.agent_id, intent, &result);

            results.push(result);
        }
        // Execution is synchronous, so every drained handover has finished,
        // whatever its outcome; only the queue's still count (#613). Before,
        // only a Success was subtracted.
        self.sync_active_handovers();

        results
    }

    /// The safety checker's in-flight handovers are the handovers the queue
    /// holds (#613). [`SafetyChecker::validate`] counts each handover it passes
    /// before the queue decides, so without this a blocked or superseded one
    /// stayed counted, and with `MaxConcurrentHandovers` the leaked counts
    /// eventually blocked every later handover.
    fn sync_active_handovers(&mut self) {
        let queued = self
            .intent_queue
            .ready()
            .filter(|i| i.intent_type == IntentType::TriggerHandover)
            .count();
        self.safety_checker
            .set_active_handovers(u32::try_from(queued).unwrap_or(u32::MAX));
    }

    /// Gets registered agents
    pub fn get_agents(&self) -> impl Iterator<Item = &AgentRegistration> {
        self.agents.values()
    }

    /// Removes stale agents (no heartbeat for specified duration)
    pub fn cleanup_stale_agents(&mut self, max_age: Duration) {
        let removed: Vec<AgentId> = self
            .agents
            .iter()
            .filter(|(_, reg)| reg.last_heartbeat.elapsed() >= max_age)
            .map(|(id, _)| id.clone())
            .collect();

        for id in &removed {
            self.agents.remove(id);
            self.message_router.unregister_agent(id);
        }
    }

    /// Returns the number of registered agents
    pub fn agent_count(&self) -> usize {
        self.agents.len()
    }

    // -----------------------------------------------------------------------
    // New public API -- subsystem access
    // -----------------------------------------------------------------------

    /// Returns a reference to the executor registry for custom executor
    /// registration.
    pub fn executor_registry_mut(&mut self) -> &mut ExecutorRegistry {
        &mut self.executor_registry
    }

    /// Returns the current state provider.
    pub fn state_provider(&self) -> &dyn StateProvider {
        self.state_provider.as_ref()
    }

    /// Replaces the state provider.
    pub fn set_state_provider(&mut self, provider: std::sync::Arc<dyn StateProvider>) {
        self.state_provider = provider;
    }

    /// Returns a reference to the safety checker.
    pub fn safety_checker(&self) -> &SafetyChecker {
        &self.safety_checker
    }

    /// Returns a mutable reference to the safety checker for policy updates.
    pub fn safety_checker_mut(&mut self) -> &mut SafetyChecker {
        &mut self.safety_checker
    }

    /// Returns a reference to the message router for multi-agent coordination.
    pub fn message_router(&self) -> &MessageRouter {
        &self.message_router
    }

    /// Returns a mutable reference to the message router.
    pub fn message_router_mut(&mut self) -> &mut MessageRouter {
        &mut self.message_router
    }

    /// Returns a reference to the audit trail.
    pub fn audit_trail(&self) -> &AuditTrail {
        &self.audit_trail
    }

    /// Returns a mutable reference to the audit trail.
    pub fn audit_trail_mut(&mut self) -> &mut AuditTrail {
        &mut self.audit_trail
    }

    /// Returns a reference to the intent queue.
    pub fn intent_queue(&self) -> &IntentQueue {
        &self.intent_queue
    }

    /// Take all pending blocked-intent notifications.
    pub fn take_blocked_notifications(&mut self) -> Vec<BlockedIntentNotification> {
        self.intent_queue.take_notifications()
    }

    /// Returns the conflict log from the intent queue.
    pub fn conflict_log(&self) -> &[Conflict] {
        self.intent_queue.conflict_log()
    }
}

impl Default for AgentCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

/// Generates a simple UUID-like string
fn uuid_simple() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let counter = INTENT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("value expected");
    format!(
        "intent-{}-{}-{}",
        now.as_secs(),
        now.subsec_nanos(),
        counter
    )
}

// ---------------------------------------------------------------------------
// Async message types (unchanged public API)
// ---------------------------------------------------------------------------

/// Agent message types
#[derive(Debug)]
pub enum AgentMessage {
    /// Register agent with ID, type, and capabilities
    Register {
        /// Unique agent identifier
        agent_id: AgentId,
        /// Type of agent (Mobility, Resource, `QoS`, etc.)
        agent_type: AgentType,
        /// Agent capabilities and permissions
        capabilities: AgentCapabilities,
        /// Response channel for async result
        response_tx: Option<tokio::sync::oneshot::Sender<AgentResponse>>,
    },
    /// Submit intent for processing
    SubmitIntent {
        /// Intent to be processed
        intent: Intent,
        /// Response channel for async result
        response_tx: Option<tokio::sync::oneshot::Sender<AgentResponse>>,
    },
    /// Refresh authentication token
    RefreshToken {
        /// Agent requesting token refresh
        agent_id: AgentId,
        /// Response channel for async result
        response_tx: Option<tokio::sync::oneshot::Sender<AgentResponse>>,
    },
    /// Heartbeat to maintain registration
    Heartbeat {
        /// Agent sending heartbeat
        agent_id: AgentId,
    },
}

/// Agent response types
#[derive(Debug)]
pub enum AgentResponse {
    /// Registration result
    Registered(AgentToken),
    /// Intent submitted
    IntentSubmitted(String),
    /// Token refreshed
    TokenRefreshed(AgentToken),
    /// Intent results
    IntentResults(Vec<IntentResult>),
    /// Error
    Error(String),
}

// ---------------------------------------------------------------------------
// Tests -- original tests preserved + new integration tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // === Original tests (unchanged) ===

    #[test]
    fn test_agent_registration() {
        let mut coordinator = AgentCoordinator::new();

        let token = coordinator.register_agent(
            AgentId::new("mobility-1"),
            AgentType::Mobility,
            AgentCapabilities::default(),
        );

        assert!(token.is_valid());
        assert_eq!(coordinator.agent_count(), 1);
    }

    #[test]
    fn test_token_validation() {
        let mut coordinator = AgentCoordinator::new();

        let token = coordinator.register_agent(
            AgentId::new("test-agent"),
            AgentType::Custom,
            AgentCapabilities::default(),
        );

        let registration = coordinator.validate_token(&token.token);
        assert!(registration.is_some());

        let invalid = coordinator.validate_token("invalid_token");
        assert!(invalid.is_none());
    }

    #[test]
    fn test_intent_submission() {
        let mut coordinator = AgentCoordinator::new();

        coordinator.register_agent(
            AgentId::new("query-agent"),
            AgentType::Custom,
            AgentCapabilities {
                read_state: true,
                ..Default::default()
            },
        );

        let intent = Intent::new(AgentId::new("query-agent"), IntentType::Query)
            .with_target("cell-1")
            .with_priority(8);

        let result = coordinator.submit_intent(intent);
        assert!(result.is_ok());
    }

    #[test]
    fn test_intent_capability_check() {
        let mut coordinator = AgentCoordinator::new();

        // Register agent without trigger_actions capability
        coordinator.register_agent(
            AgentId::new("limited-agent"),
            AgentType::Custom,
            AgentCapabilities {
                trigger_actions: false,
                ..Default::default()
            },
        );

        // Try to submit handover intent
        let intent = Intent::new(AgentId::new("limited-agent"), IntentType::TriggerHandover);

        let result = coordinator.submit_intent(intent);
        assert!(result.is_err());
    }

    #[test]
    fn test_intent_processing() {
        let mut coordinator = AgentCoordinator::new();

        coordinator.register_agent(
            AgentId::new("test-agent"),
            AgentType::Custom,
            AgentCapabilities {
                read_state: true,
                ..Default::default()
            },
        );

        // Submit multiple intents with different priorities
        let intent1 = Intent::new(AgentId::new("test-agent"), IntentType::Query).with_priority(3);
        let intent2 = Intent::new(AgentId::new("test-agent"), IntentType::Query).with_priority(8);

        coordinator.submit_intent(intent1).unwrap();
        coordinator.submit_intent(intent2).unwrap();

        let results = coordinator.process_intents();
        assert_eq!(results.len(), 2);
    }

    // === New integration tests ===

    #[test]
    fn test_real_execution_query() {
        let state = std::sync::Arc::new(InMemoryStateProvider::new());
        state.insert("cell/cell-1/load", "0.75");

        let mut coordinator = AgentCoordinator::with_config(
            state,
            ResolutionStrategy::PriorityBased,
            SafetyPolicy::default(),
            1000,
        );

        coordinator.register_agent(
            AgentId::new("q-agent"),
            AgentType::Custom,
            AgentCapabilities {
                read_state: true,
                ..Default::default()
            },
        );

        let intent = Intent::new(AgentId::new("q-agent"), IntentType::Query)
            .with_target("cell/cell-1")
            .with_param("keys", "load");

        coordinator.submit_intent(intent).unwrap();
        let results = coordinator.process_intents_full();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].status, IntentStatus::Success);
        assert_eq!(
            results[0]
                .output
                .get("cell/cell-1/load")
                .map(String::as_str),
            Some("0.75")
        );
    }

    #[test]
    fn test_real_execution_handover() {
        let state = std::sync::Arc::new(InMemoryStateProvider::new());
        state.insert("ue/ue-1/serving_cell", "cell-A");
        state.insert("cell/cell-B", "active");
        state.insert("ue/ue-1/rsrp/cell/cell-B", "-80.0");

        let mut coordinator = AgentCoordinator::with_config(
            state,
            ResolutionStrategy::PriorityBased,
            SafetyPolicy::default(),
            1000,
        );

        coordinator.register_agent(
            AgentId::new("mob-agent"),
            AgentType::Mobility,
            AgentCapabilities {
                read_state: true,
                trigger_actions: true,
                ..Default::default()
            },
        );

        let intent =
            Intent::new(AgentId::new("mob-agent"), IntentType::TriggerHandover).with_target("ue-1");

        coordinator.submit_intent(intent).unwrap();
        let results = coordinator.process_intents_full();
        assert_eq!(results[0].status, IntentStatus::Success);
        assert_eq!(
            results[0].output.get("target_cell").map(String::as_str),
            Some("cell/cell-B")
        );
    }

    /// nextgsim#483: an intent the queue superseded is not executed. Two
    /// handovers of one UE contest `Ue:ue-1`; the higher-priority one, submitted
    /// second, supersedes the first, and only it runs.
    #[test]
    fn a_superseded_intent_never_executes() {
        let state = std::sync::Arc::new(InMemoryStateProvider::new());
        state.insert("ue/ue-1/serving_cell", "32");
        let mut coordinator = AgentCoordinator::with_config(
            state,
            ResolutionStrategy::PriorityBased,
            SafetyPolicy::default(),
            1000,
        );
        let caps = AgentCapabilities {
            trigger_actions: true,
            ..Default::default()
        };
        coordinator.register_agent(AgentId::new("low"), AgentType::Mobility, caps.clone());
        coordinator.register_agent(AgentId::new("high"), AgentType::Mobility, caps);
        let low = Intent::new(AgentId::new("low"), IntentType::TriggerHandover)
            .with_target("ue-1")
            .with_param("target_cell", "16")
            .with_priority(3);
        let high = Intent::new(AgentId::new("high"), IntentType::TriggerHandover)
            .with_target("ue-1")
            .with_param("target_cell", "48")
            .with_priority(8);
        let (low_id, high_id) = (low.id.clone(), high.id.clone());
        coordinator.submit_intent(low).unwrap();
        coordinator.submit_intent(high).unwrap();
        let results = coordinator.process_intents_full();
        let executed: Vec<&str> = results.iter().map(|r| r.intent_id.as_str()).collect();
        assert_eq!(
            executed,
            vec![high_id.as_str()],
            "only the winner runs, not {low_id}"
        );
        assert_eq!(
            results[0].output.get("target_cell").map(String::as_str),
            Some("48")
        );
        assert!(
            coordinator.process_intents_full().is_empty(),
            "nothing left over"
        );
    }

    /// nextgsim#483: a handover result carries what the gNB needs to act on it:
    /// the UE, the cause and the intent that asked for it.
    #[test]
    fn a_handover_result_names_the_ue_the_cause_and_the_intent() {
        let state = std::sync::Arc::new(InMemoryStateProvider::new());
        let mut coordinator = AgentCoordinator::with_config(
            state,
            ResolutionStrategy::PriorityBased,
            SafetyPolicy::default(),
            1000,
        );
        coordinator.register_agent(
            AgentId::new("lb-1"),
            AgentType::Resource,
            AgentCapabilities {
                trigger_actions: true,
                ..Default::default()
            },
        );
        let intent = Intent::new(AgentId::new("lb-1"), IntentType::TriggerHandover)
            .with_target("1")
            .with_param("target_cell", "16")
            .with_param("cause", "reduce-load-in-serving-cell");
        let id = intent.id.clone();
        coordinator.submit_intent(intent).unwrap();
        let r = &coordinator.process_intents_full()[0];
        assert_eq!(r.output.get("ue_id").map(String::as_str), Some("1"));
        assert_eq!(r.output.get("target_cell").map(String::as_str), Some("16"));
        assert_eq!(
            r.output.get("cause").map(String::as_str),
            Some("reduce-load-in-serving-cell")
        );
        assert_eq!(r.output.get("intent_id"), Some(&id));
    }

    #[test]
    fn test_conflict_resolution_blocks_lower_priority() {
        let mut coordinator = AgentCoordinator::new();

        // Register two agents that both want to handover the same UE.
        for name in &["agent-high", "agent-low"] {
            coordinator.register_agent(
                AgentId::new(*name),
                AgentType::Mobility,
                AgentCapabilities {
                    read_state: true,
                    trigger_actions: true,
                    ..Default::default()
                },
            );
        }

        let i1 = Intent::new(AgentId::new("agent-high"), IntentType::TriggerHandover)
            .with_target("ue-99")
            .with_priority(9);
        let i2 = Intent::new(AgentId::new("agent-low"), IntentType::TriggerHandover)
            .with_target("ue-99")
            .with_priority(2);

        coordinator.submit_intent(i1).unwrap();
        let result = coordinator.submit_intent(i2);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("blocked"));
    }

    #[test]
    fn test_safety_blocks_excessive_qos_change() {
        let mut coordinator = AgentCoordinator::new();

        coordinator.register_agent(
            AgentId::new("qos-agent"),
            AgentType::Qos,
            AgentCapabilities {
                read_state: true,
                trigger_actions: true,
                ..Default::default()
            },
        );

        let intent = Intent::new(AgentId::new("qos-agent"), IntentType::AdjustQos)
            .with_target("flow-1")
            .with_param("mbr_change_pct", "200"); // 200% exceeds default 50% limit

        let result = coordinator.submit_intent(intent);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Safety violation"));
    }

    #[test]
    fn test_audit_trail_records_executions() {
        let mut coordinator = AgentCoordinator::new();

        coordinator.register_agent(
            AgentId::new("a1"),
            AgentType::Custom,
            AgentCapabilities {
                read_state: true,
                ..Default::default()
            },
        );

        let intent = Intent::new(AgentId::new("a1"), IntentType::Query).with_target("anything");
        coordinator.submit_intent(intent).unwrap();
        coordinator.process_intents();

        // 1 registration + 1 execution = 2 entries.
        assert_eq!(coordinator.audit_trail().len(), 2);
    }

    #[test]
    fn test_multi_agent_messaging() {
        let mut coordinator = AgentCoordinator::new();

        coordinator.register_agent_with_role(
            AgentId::new("net-ctrl"),
            AgentType::Custom,
            AgentCapabilities::default(),
            AgentRole::NetworkLevel,
            Some("global".to_string()),
        );
        coordinator.register_agent_with_role(
            AgentId::new("cell-1"),
            AgentType::Custom,
            AgentCapabilities::default(),
            AgentRole::CellLevel,
            Some("cell-1".to_string()),
        );

        // Send a message from network controller to cell agent.
        let msg_id = coordinator
            .message_router_mut()
            .send(
                &AgentId::new("net-ctrl"),
                &AgentId::new("cell-1"),
                MessagePayload::Request {
                    action: "report_load".to_string(),
                    parameters: HashMap::new(),
                },
                None,
            )
            .unwrap();
        assert!(msg_id.starts_with("msg-"));

        let msgs = coordinator
            .message_router_mut()
            .receive(&AgentId::new("cell-1"));
        assert_eq!(msgs.len(), 1);
    }

    #[test]
    fn test_backward_compatible_intent_result() {
        // Ensure IntentResult still has the same shape as before.
        let result = IntentResult {
            intent_id: "test".to_string(),
            success: true,
            data: HashMap::new(),
            error: None,
        };
        assert!(result.success);
        assert!(result.error.is_none());
    }

    #[test]
    fn test_oauth2_client_creation() {
        let client = OAuth2Client::new(
            "https://idp.example.com/oauth2/authorize",
            "https://idp.example.com/oauth2/token",
            "client-id-123",
            "client-secret-456",
        );

        assert_eq!(
            client._auth_endpoint,
            "https://idp.example.com/oauth2/authorize"
        );
        assert_eq!(client.client_id, "client-id-123");
    }

    #[test]
    fn test_oauth2_client_credentials_flow() {
        let client = OAuth2Client::new(
            "https://idp.example.com/oauth2/authorize",
            "https://idp.example.com/oauth2/token",
            "client-id-123",
            "client-secret-456",
        );

        let agent_id = AgentId::new("test-agent");
        let scopes = vec!["read".to_string(), "write".to_string()];

        let result = client.request_token_client_credentials(&agent_id, scopes);
        assert!(result.is_ok());

        let token = result.unwrap();
        assert!(token.is_valid());
        assert!(token.has_scope("read"));
        assert!(token.has_scope("write"));
    }

    fn test_client() -> OAuth2Client {
        OAuth2Client::new(
            "https://idp.example.com/oauth2/authorize",
            "https://idp.example.com/oauth2/token",
            "client-id-123",
            "client-secret-456",
        )
    }

    fn now_secs() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }

    #[test]
    fn test_oauth2_validate_token_default_denies_unissued() {
        let client = test_client();

        // A random oauth2_-prefixed string the client never issued is REJECTED
        // in the default (Strict) mode — no prefix-accept trap.
        assert!(!client
            .validate_token("oauth2_client-id-123_some-token-id")
            .unwrap());
        assert!(!client.validate_token("invalid-token").unwrap());

        // A token actually issued by the client validates while unexpired.
        let agent_id = AgentId::new("test-agent");
        let issued = client
            .request_token_client_credentials(&agent_id, vec!["read".to_string()])
            .unwrap();
        assert!(client.validate_token(&issued.token).unwrap());
    }

    #[test]
    fn test_oauth2_validate_token_rejects_expired() {
        let client = test_client();
        // Inject an already-expired client-issued token.
        client.record_issued("oauth2_expired_token", now_secs().saturating_sub(10));
        assert!(!client.validate_token("oauth2_expired_token").unwrap());

        // And an unexpired one validates.
        client.record_issued("oauth2_live_token", now_secs() + 3600);
        assert!(client.validate_token("oauth2_live_token").unwrap());
    }

    #[test]
    fn test_oauth2_validate_token_simulated_mode_accepts_prefix() {
        let client = test_client().with_auth_mode(AuthMode::Simulated);
        // Simulated mode accepts a well-formed prefix (with a loud one-time
        // runtime warning) but still rejects malformed tokens.
        assert!(client.validate_token("oauth2_anything").unwrap());
        assert!(!client.validate_token("not-a-token").unwrap());
    }

    #[test]
    fn test_oauth2_refresh_token() {
        let client = OAuth2Client::new(
            "https://idp.example.com/oauth2/authorize",
            "https://idp.example.com/oauth2/token",
            "client-id-123",
            "client-secret-456",
        );

        let agent_id = AgentId::new("test-agent");
        let refresh_token = "refresh_token_xyz";

        let result = client.refresh_token(&agent_id, refresh_token);
        assert!(result.is_ok());

        let token = result.unwrap();
        assert!(token.is_valid());
        assert!(token.token.contains("refreshed"));
    }

    #[test]
    fn test_oauth2_token_cache() {
        let client = OAuth2Client::new(
            "https://idp.example.com/oauth2/authorize",
            "https://idp.example.com/oauth2/token",
            "client-id-123",
            "client-secret-456",
        );

        let agent_id = AgentId::new("test-agent");
        let scopes = vec!["read".to_string()];

        // Request token - should be cached
        client
            .request_token_client_credentials(&agent_id, scopes)
            .unwrap();

        // Retrieve from cache
        let cached = client.get_cached_token(&agent_id);
        assert!(cached.is_some());
        assert_eq!(cached.unwrap().token_type, "Bearer");

        // Clear cache
        client.clear_cache();
        let cached_after_clear = client.get_cached_token(&agent_id);
        assert!(cached_after_clear.is_none());
    }

    #[test]
    fn test_oauth2_revoke_token() {
        let client = OAuth2Client::new(
            "https://idp.example.com/oauth2/authorize",
            "https://idp.example.com/oauth2/token",
            "client-id-123",
            "client-secret-456",
        );

        let valid_token = "oauth2_client-id-123_token";
        assert!(client.revoke_token(valid_token).is_ok());

        let invalid_token = "invalid-token";
        assert!(client.revoke_token(invalid_token).is_err());
    }

    #[test]
    fn test_create_slice_via_coordinator() {
        let state = std::sync::Arc::new(InMemoryStateProvider::new());
        let mut coordinator = AgentCoordinator::with_config(
            state.clone(),
            ResolutionStrategy::PriorityBased,
            SafetyPolicy::default(),
            1000,
        );

        coordinator.register_agent(
            AgentId::new("slice-agent"),
            AgentType::Slicing,
            AgentCapabilities {
                read_state: true,
                modify_config: true,
                ..Default::default()
            },
        );

        let intent = Intent::new(AgentId::new("slice-agent"), IntentType::CreateSlice)
            .with_param("slice_id", "s1")
            .with_param("sst", "1")
            .with_param("max_ues", "500");

        coordinator.submit_intent(intent).unwrap();
        let results = coordinator.process_intents_full();
        assert_eq!(results[0].status, IntentStatus::Success);
        assert_eq!(state.get("slice/s1/sst"), Some("1".to_string()));
        assert_eq!(state.get("slice/s1/max_ues"), Some("500".to_string()));
    }

    #[test]
    fn test_composite_intent_through_coordinator() {
        let mut coordinator = AgentCoordinator::new();

        coordinator.register_agent_with_role(
            AgentId::new("region-ctrl"),
            AgentType::Resource,
            AgentCapabilities {
                read_state: true,
                modify_config: true,
                ..Default::default()
            },
            AgentRole::RegionLevel,
            Some("region-east".to_string()),
        );
        coordinator.register_agent_with_role(
            AgentId::new("cell-a"),
            AgentType::Resource,
            AgentCapabilities {
                read_state: true,
                modify_config: true,
                ..Default::default()
            },
            AgentRole::CellLevel,
            Some("cell-a".to_string()),
        );

        // Create composite through the message router.
        let cid = coordinator
            .message_router_mut()
            .create_composite(
                &AgentId::new("region-ctrl"),
                "Optimize region-east".to_string(),
            )
            .unwrap();

        let sub = Intent::new(AgentId::new("cell-a"), IntentType::OptimizeResources)
            .with_target("cell-a");

        coordinator
            .message_router_mut()
            .submit_sub_intent(&cid, &AgentId::new("cell-a"), sub)
            .unwrap();

        coordinator
            .message_router_mut()
            .decide_sub_intent(&cid, 0, true)
            .unwrap();

        let accepted = coordinator
            .message_router_mut()
            .finalize_composite(&cid)
            .unwrap();
        assert_eq!(accepted.len(), 1);
    }

    // -- #613: the in-flight handover count -----------------------------------

    /// A coordinator whose policy caps concurrent handovers at `limit`, with a
    /// mobility agent "mob". `ue-ok`'s handover succeeds (a neighbour cell is
    /// measured); any other UE's fails (no candidate cell).
    fn capped_coordinator(limit: u32) -> AgentCoordinator {
        let state = std::sync::Arc::new(InMemoryStateProvider::new());
        state.insert("ue/ue-ok/serving_cell", "cell-A");
        state.insert("cell/cell-B", "active");
        state.insert("ue/ue-ok/rsrp/cell/cell-B", "-80.0");
        let mut policy = SafetyPolicy::default();
        policy.forbidden_actions.push(ForbiddenAction {
            description: format!("at most {limit} concurrent handovers"),
            rule: ForbiddenRule::MaxConcurrentHandovers { limit },
        });
        let mut coordinator =
            AgentCoordinator::with_config(state, ResolutionStrategy::PriorityBased, policy, 100);
        coordinator.register_agent(
            AgentId::new("mob"),
            AgentType::Mobility,
            AgentCapabilities {
                read_state: true,
                trigger_actions: true,
                ..Default::default()
            },
        );
        coordinator
    }

    fn handover(ue: &str, priority: u8) -> Intent {
        Intent::new(AgentId::new("mob"), IntentType::TriggerHandover)
            .with_target(ue)
            .with_priority(priority)
    }

    fn in_flight(coordinator: &AgentCoordinator) -> u32 {
        coordinator.safety_checker().active_handovers()
    }

    /// #613: the cap still holds while handovers are queued.
    #[test]
    fn the_handover_cap_holds_while_handovers_are_queued_613() {
        let mut c = capped_coordinator(1);
        c.submit_intent(handover("ue-1", 5)).unwrap();
        assert_eq!(in_flight(&c), 1);
        let refused = c.submit_intent(handover("ue-2", 5)).unwrap_err();
        assert!(refused.contains("Safety violation"), "{refused}");
        assert_eq!(in_flight(&c), 1, "a refused handover is not counted");
    }

    /// #613: a handover the queue blocks (a higher-priority one holds its UE)
    /// is not in flight, so the cap leaves room for another.
    ///
    /// REVERT-VERIFIED (specs/evidence-613): without the queue-derived count,
    /// this fails at "after the blocked enqueue" (2).
    #[test]
    fn a_blocked_handover_frees_its_count_613() {
        let mut c = capped_coordinator(2);
        c.submit_intent(handover("ue-1", 9)).unwrap();
        let blocked = c.submit_intent(handover("ue-1", 2)).unwrap_err();
        assert!(blocked.contains("blocked by conflict"), "{blocked}");
        assert_eq!(in_flight(&c), 1, "after the blocked enqueue");
        c.submit_intent(handover("ue-3", 5))
            .expect("the cap of 2 has room for a second handover");
    }

    /// #613: a handover superseded in the queue is not in flight.
    ///
    /// REVERT-VERIFIED (specs/evidence-613): without the queue-derived count,
    /// this fails at "after the supersede" (2).
    #[test]
    fn a_superseded_handover_frees_its_count_613() {
        let mut c = capped_coordinator(2);
        c.submit_intent(handover("ue-1", 2)).unwrap();
        c.submit_intent(handover("ue-1", 9)).unwrap();
        assert_eq!(
            c.intent_queue().ready_count(),
            1,
            "the first was superseded"
        );
        assert_eq!(in_flight(&c), 1, "after the supersede");
        c.submit_intent(handover("ue-3", 5))
            .expect("the cap of 2 has room for a second handover");
    }

    /// #613: an executed handover is no longer in flight, whatever its outcome.
    /// Before, only a Success was subtracted, so a failed one blocked the cap
    /// for good.
    ///
    /// REVERT-VERIFIED (specs/evidence-613): with the subtraction on Success
    /// only, this fails at "after a failed execution" (1).
    #[test]
    fn an_executed_handover_frees_its_count_whatever_the_outcome_613() {
        let mut c = capped_coordinator(1);
        c.submit_intent(handover("ue-unknown", 5)).unwrap();
        let results = c.process_intents_full();
        assert_ne!(
            results[0].status,
            IntentStatus::Success,
            "no candidate cell"
        );
        assert_eq!(in_flight(&c), 0, "after a failed execution");

        c.submit_intent(handover("ue-ok", 5))
            .expect("the cap is free after the failed one");
        let results = c.process_intents_full();
        assert_eq!(results[0].status, IntentStatus::Success);
        assert_eq!(in_flight(&c), 0, "after a successful execution");
        c.submit_intent(handover("ue-ok", 5))
            .expect("and free again after the successful one");
    }
}
