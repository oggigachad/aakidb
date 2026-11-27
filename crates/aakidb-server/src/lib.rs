#![forbid(unsafe_code)]
//! Async Axum REST API for aakiDB with RBAC authentication, rate limiting,
//! body size caps, pure-Rust TLS (`rustls`), tamper-evident verification,
//! and Prometheus `/metrics`.

pub mod auth;
pub mod ratelimit;

use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use aakidb_core::{
    AakiDb, AakiError, IntegrityReport, MetricKind, MutationReceipt, VersionId, VersionLogEntry,
};
use aakidb_forensics::{
    Anomaly, AnomalyThresholds, ForensicsEngine, ForensicsError, RecallAuditReport, RecordOptions,
    RecordedQuery, ReplayOptions, ReplayResult, RetrievalDiffReport, RetrievalExplanation,
};
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::RwLock;

use crate::auth::{AuthConfig, AuthFailure, Role};
use crate::ratelimit::RateLimiter;

const OPENAPI_SPEC: &str = include_str!("openapi.json");
const STUDIO_UI_HTML: &str = include_str!("ui.html");
/// Default HTTP request body cap (4 MiB) to prevent memory exhaustion DoS.
pub const DEFAULT_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
/// Maximum items allowed in a single `/v1/vectors` batch ingest request.
pub const MAX_BATCH_INGEST_ITEMS: usize = 5_000;

/// Lightweight atomic Prometheus telemetry counters.
#[derive(Default)]
pub struct ServerMetrics {
    pub queries_total: AtomicU64,
    pub ingests_total: AtomicU64,
    pub deletes_total: AtomicU64,
    pub rate_limited_total: AtomicU64,
    pub auth_rejected_total: AtomicU64,
}

/// Configuration for building the HTTP router.
#[derive(Clone)]
pub struct RouterConfig {
    pub auth: AuthConfig,
    pub max_body_bytes: usize,
    pub rate_limiter: Option<RateLimiter>,
    pub redact_queries: bool,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            auth: AuthConfig {
                dev_no_auth: true,
                ..AuthConfig::default()
            },
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            rate_limiter: None,
            redact_queries: false,
        }
    }
}

/// Full configuration for launching `aakidb-server` or `aakidb serve`.
pub struct ServerConfig {
    pub db_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub auth: AuthConfig,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub max_body_bytes: usize,
    pub rate_limit_rps: Option<f64>,
    pub rate_limit_burst: u32,
    pub redact_queries: bool,
}

/// Shared server state protecting the embedded [`AakiDb`] instance.
#[derive(Clone)]
pub struct AppState {
    pub db: Arc<RwLock<AakiDb>>,
    pub auth: AuthConfig,
    pub rate_limiter: Option<RateLimiter>,
    pub redact_queries: bool,
    pub metrics: Arc<ServerMetrics>,
}

/// Structured JSON error response returned by all API endpoints.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    message: String,
    retry_after: Option<u64>,
}

impl ApiError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
            retry_after: None,
        }
    }

    fn from_auth(failure: AuthFailure) -> Self {
        match failure {
            AuthFailure::MissingCredentials => Self {
                status: StatusCode::UNAUTHORIZED,
                message: "missing Authorization: Bearer <api_key> header".to_string(),
                retry_after: None,
            },
            AuthFailure::InvalidCredentials => Self {
                status: StatusCode::UNAUTHORIZED,
                message: "invalid API key".to_string(),
                retry_after: None,
            },
            AuthFailure::InsufficientScope { granted, required } => Self {
                status: StatusCode::FORBIDDEN,
                message: format!(
                    "insufficient scope: key has role '{granted}', endpoint requires '{required}'"
                ),
                retry_after: None,
            },
        }
    }

    fn rate_limited(retry_after: u64) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: format!("rate limit exceeded; retry after {retry_after}s"),
            retry_after: Some(retry_after),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = Json(json!({
            "error": self.message,
            "status": self.status.as_u16(),
        }));
        let mut resp = (self.status, body).into_response();
        if let Some(secs) = self.retry_after {
            if let Ok(val) = secs.to_string().parse() {
                resp.headers_mut().insert(header::RETRY_AFTER, val);
            }
        }
        resp
    }
}

impl From<AakiError> for ApiError {
    fn from(err: AakiError) -> Self {
        let status = match &err {
            AakiError::DocumentNotFound(_) | AakiError::VersionNotFound { .. } => {
                StatusCode::NOT_FOUND
            }
            AakiError::DimensionMismatch { .. }
            | AakiError::EmptyVector
            | AakiError::InvalidVectorValue { .. }
            | AakiError::InvalidMetric(_)
            | AakiError::LimitExceeded(_) => StatusCode::BAD_REQUEST,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        Self {
            status,
            message: err.to_string(),
            retry_after: None,
        }
    }
}

impl From<ForensicsError> for ApiError {
    fn from(err: ForensicsError) -> Self {
        match err {
            ForensicsError::Core(core) => Self::from(core),
            ForensicsError::QueryNotFound(id) => Self {
                status: StatusCode::NOT_FOUND,
                message: format!("recorded query not found: '{id}'"),
                retry_after: None,
            },
            ForensicsError::InvalidArgument(msg) => Self::bad_request(msg),
            other => Self {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                message: other.to_string(),
                retry_after: None,
            },
        }
    }
}

/// Builds a default local-dev Axum [`Router`] (unauthenticated, 4 MiB body cap).
pub fn build_router(db: Arc<RwLock<AakiDb>>) -> Router {
    build_router_with_config(db, RouterConfig::default())
}

/// Builds a security-hardened Axum [`Router`] with RBAC, rate limiting, and body size caps.
pub fn build_router_with_config(db: Arc<RwLock<AakiDb>>, config: RouterConfig) -> Router {
    let state = AppState {
        db,
        auth: config.auth,
        rate_limiter: config.rate_limiter,
        redact_queries: config.redact_queries,
        metrics: Arc::new(ServerMetrics::default()),
    };

    Router::new()
        .route("/", get(studio_ui))
        .route("/health", get(health))
        .route("/openapi.json", get(openapi))
        .route("/metrics", get(prometheus_metrics))
        .route("/v1/vectors", post(ingest_vectors))
        .route("/v1/vectors/{doc_id}", delete(delete_vector))
        .route("/v1/query", post(run_query))
        .route("/v1/replay/{query_id}", post(replay_query))
        .route("/v1/diff/{query_id}", get(diff_query))
        .route("/v1/audit/{query_id}", get(audit_query))
        .route("/v1/explain/{query_id}", get(explain_query))
        .route("/v1/verify", get(verify_integrity))
        .route("/v1/history/versions", get(version_history))
        .route("/v1/history/queries", get(query_history))
        .layer(DefaultBodyLimit::max(config.max_body_bytes))
        .with_state(state)
}

/// Starts the hardened aakiDB HTTP/HTTPS server.
///
/// Security guardrails:
/// - Refuses to start in `--dev-no-auth` mode unless bound to a loopback address (`127.0.0.1` or `::1`).
/// - Refuses to start with authentication enabled if zero API keys were configured.
/// - Enables native pure-Rust TLS (`rustls`) when `tls_cert` and `tls_key` are provided.
pub async fn serve(
    config: ServerConfig,
) -> std::result::Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    let is_loopback = matches!(addr.ip(), IpAddr::V4(ip) if ip.is_loopback())
        || matches!(addr.ip(), IpAddr::V6(ip) if ip.is_loopback());

    if config.auth.dev_no_auth && !is_loopback {
        return Err(format!(
            "SECURITY REFUSAL: --dev-no-auth is strictly restricted to loopback (127.0.0.1 / ::1), refusing to bind '{}'",
            config.host
        )
        .into());
    }
    if !config.auth.dev_no_auth && config.auth.key_store.is_empty() {
        return Err(
            "SECURITY REFUSAL: no API keys configured. Pass --api-key <role:key> (or --dev-no-auth on 127.0.0.1)."
                .into(),
        );
    }

    let db = AakiDb::open(&config.db_path)?;
    let rate_limiter = config
        .rate_limit_rps
        .map(|rps| RateLimiter::new(rps, config.rate_limit_burst));

    let router = build_router_with_config(
        Arc::new(RwLock::new(db)),
        RouterConfig {
            auth: config.auth,
            max_body_bytes: config.max_body_bytes,
            rate_limiter,
            redact_queries: config.redact_queries,
        },
    );

    match (config.tls_cert, config.tls_key) {
        (Some(cert), Some(key)) => {
            let tls_cfg = axum_server::tls_rustls::RustlsConfig::from_pem_file(cert, key).await?;
            println!(
                "aakiDB REST API listening with TLS (rustls) on https://{} (db: {})",
                addr,
                config.db_path.display()
            );
            axum_server::bind_rustls(addr, tls_cfg)
                .serve(router.into_make_service())
                .await?;
        }
        (None, None) => {
            let listener = TcpListener::bind(addr).await?;
            println!(
                "aakiDB REST API listening on http://{} (db: {})",
                listener.local_addr()?,
                config.db_path.display()
            );
            println!(
                "Forensic Studio UI: http://{}/ | OpenAPI: http://{}/openapi.json | Metrics: http://{}/metrics",
                listener.local_addr()?,
                listener.local_addr()?,
                listener.local_addr()?
            );
            axum::serve(listener, router).await?;
        }
        _ => {
            return Err("both --tls-cert and --tls-key must be provided together".into());
        }
    }

    Ok(())
}

// --- Security Guard Helper ---

fn guard_request(state: &AppState, headers: &HeaderMap, required: Role) -> Result<(), ApiError> {
    let auth_header = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());

    if let Err(failure) = state.auth.authorize(auth_header, required) {
        state.metrics.auth_rejected_total.fetch_add(1, Ordering::Relaxed);
        return Err(ApiError::from_auth(failure));
    }

    if let Some(ref limiter) = state.rate_limiter {
        let caller = auth_header.unwrap_or("local-dev");
        if let Err(retry_after) = limiter.check(caller) {
            state.metrics.rate_limited_total.fetch_add(1, Ordering::Relaxed);
            return Err(ApiError::rate_limited(retry_after));
        }
    }

    Ok(())
}

// --- Request / Response DTOs ---

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    current_mvcc_version: VersionId,
    hnsw_node_count: usize,
    default_metric: MetricKind,
    encryption_enabled: bool,
    auth_enabled: bool,
}

#[derive(Debug, Deserialize)]
pub struct IngestItemDto {
    pub doc_id: String,
    pub vector: Vec<f32>,
    #[serde(default)]
    pub metadata: Value,
}

#[derive(Debug, Deserialize)]
pub struct IngestRequest {
    pub model_name: String,
    #[serde(default = "default_model_version")]
    pub model_version: String,
    pub items: Vec<IngestItemDto>,
}

fn default_model_version() -> String {
    "v1".to_string()
}

#[derive(Debug, Deserialize)]
pub struct QueryRequest {
    pub vector: Vec<f32>,
    #[serde(default = "default_k")]
    pub k: usize,
    pub ef_search: Option<usize>,
    pub metric: Option<String>,
    pub at_version: Option<VersionId>,
    pub label: Option<String>,
    #[serde(default)]
    pub redact_metadata: bool,
}

fn default_k() -> usize {
    5
}

#[derive(Debug, Deserialize, Default)]
pub struct ReplayRequest {
    pub at_version: Option<VersionId>,
    pub ef_search: Option<usize>,
    pub metric: Option<String>,
    pub k: Option<usize>,
    #[serde(default)]
    pub record_replay: bool,
}

#[derive(Debug, Deserialize)]
pub struct DiffParams {
    pub from_version: VersionId,
    pub to_version: VersionId,
    pub ef_search: Option<usize>,
    pub metric: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ExplainResponse {
    pub explanation: RetrievalExplanation,
    pub anomalies: Vec<Anomaly>,
}

// --- Handlers ---

async fn studio_ui() -> Html<&'static str> {
    Html(STUDIO_UI_HTML)
}

async fn health(State(state): State<AppState>) -> Result<Json<HealthResponse>, ApiError> {
    let db = state.db.read().await;
    let meta = db.meta()?;
    Ok(Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        current_mvcc_version: meta.current_version,
        hnsw_node_count: db.hnsw().node_count(),
        default_metric: meta.default_metric,
        encryption_enabled: meta.encryption_enabled,
        auth_enabled: !state.auth.dev_no_auth,
    }))
}

async fn openapi() -> Result<Json<Value>, ApiError> {
    let spec: Value = serde_json::from_str(OPENAPI_SPEC)
        .map_err(|e| ApiError::bad_request(format!("invalid openapi spec: {e}")))?;
    Ok(Json(spec))
}

async fn prometheus_metrics(State(state): State<AppState>) -> Result<String, ApiError> {
    let db = state.db.read().await;
    let meta = db.meta()?;
    let nodes = db.hnsw().node_count();
    let queries = state.metrics.queries_total.load(Ordering::Relaxed);
    let ingests = state.metrics.ingests_total.load(Ordering::Relaxed);
    let deletes = state.metrics.deletes_total.load(Ordering::Relaxed);
    let limited = state.metrics.rate_limited_total.load(Ordering::Relaxed);
    let rejected = state.metrics.auth_rejected_total.load(Ordering::Relaxed);

    Ok(format!(
        "# HELP aakidb_mvcc_version Current committed MVCC version\n\
         # TYPE aakidb_mvcc_version gauge\n\
         aakidb_mvcc_version {}\n\
         # HELP aakidb_hnsw_nodes Total versioned nodes in HNSW graph\n\
         # TYPE aakidb_hnsw_nodes gauge\n\
         aakidb_hnsw_nodes {}\n\
         # HELP aakidb_queries_total Total HNSW queries executed\n\
         # TYPE aakidb_queries_total counter\n\
         aakidb_queries_total {}\n\
         # HELP aakidb_ingests_total Total vector records upserted\n\
         # TYPE aakidb_ingests_total counter\n\
         aakidb_ingests_total {}\n\
         # HELP aakidb_deletes_total Total documents tombstoned\n\
         # TYPE aakidb_deletes_total counter\n\
         aakidb_deletes_total {}\n\
         # HELP aakidb_rate_limited_total Total requests rejected with HTTP 429\n\
         # TYPE aakidb_rate_limited_total counter\n\
         aakidb_rate_limited_total {}\n\
         # HELP aakidb_auth_rejected_total Total requests rejected with HTTP 401/403\n\
         # TYPE aakidb_auth_rejected_total counter\n\
         aakidb_auth_rejected_total {}\n",
        meta.current_version, nodes, queries, ingests, deletes, limited, rejected
    ))
}

async fn ingest_vectors(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<IngestRequest>,
) -> Result<Json<Vec<MutationReceipt>>, ApiError> {
    guard_request(&state, &headers, Role::Write)?;
    if req.items.is_empty() {
        return Err(ApiError::bad_request("items array must not be empty"));
    }
    if req.items.len() > MAX_BATCH_INGEST_ITEMS {
        return Err(ApiError::bad_request(format!(
            "batch size {} exceeds maximum {}",
            req.items.len(),
            MAX_BATCH_INGEST_ITEMS
        )));
    }

    let mut db = state.db.write().await;
    let mut receipts = Vec::with_capacity(req.items.len());
    for item in req.items {
        let receipt = db.upsert(
            item.doc_id,
            item.vector,
            req.model_name.clone(),
            req.model_version.clone(),
            item.metadata,
        )?;
        receipts.push(receipt);
    }
    state
        .metrics
        .ingests_total
        .fetch_add(receipts.len() as u64, Ordering::Relaxed);
    Ok(Json(receipts))
}

async fn delete_vector(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(doc_id): Path<String>,
) -> Result<Json<MutationReceipt>, ApiError> {
    guard_request(&state, &headers, Role::Write)?;
    let mut db = state.db.write().await;
    let receipt = db.delete(&doc_id)?;
    state.metrics.deletes_total.fetch_add(1, Ordering::Relaxed);
    Ok(Json(receipt))
}

async fn run_query(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<QueryRequest>,
) -> Result<Json<RecordedQuery>, ApiError> {
    guard_request(&state, &headers, Role::Read)?;
    let metric = parse_optional_metric(req.metric.as_deref())?;
    let db = state.db.read().await;
    let rec = ForensicsEngine::execute_and_record_with_options(
        &db,
        &req.vector,
        req.k,
        req.ef_search,
        metric,
        req.at_version,
        RecordOptions {
            label: req.label,
            redact_metadata: state.redact_queries || req.redact_metadata,
        },
    )?;
    state.metrics.queries_total.fetch_add(1, Ordering::Relaxed);
    Ok(Json(rec))
}

async fn replay_query(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(query_id): Path<String>,
    Json(req): Json<ReplayRequest>,
) -> Result<Json<ReplayResult>, ApiError> {
    guard_request(&state, &headers, Role::Forensics)?;
    let metric = parse_optional_metric(req.metric.as_deref())?;
    let db = state.db.read().await;
    let res = ForensicsEngine::replay(
        &db,
        &query_id,
        &ReplayOptions {
            at_version: req.at_version,
            ef_search: req.ef_search,
            metric,
            k: req.k,
            record_replay: req.record_replay,
        },
    )?;
    Ok(Json(res))
}

async fn diff_query(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(query_id): Path<String>,
    Query(params): Query<DiffParams>,
) -> Result<Json<RetrievalDiffReport>, ApiError> {
    guard_request(&state, &headers, Role::Forensics)?;
    let metric = parse_optional_metric(params.metric.as_deref())?;
    let db = state.db.read().await;
    let report = ForensicsEngine::diff_versions(
        &db,
        &query_id,
        params.from_version,
        params.to_version,
        params.ef_search,
        metric,
    )?;
    Ok(Json(report))
}

async fn audit_query(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(query_id): Path<String>,
) -> Result<Json<RecallAuditReport>, ApiError> {
    guard_request(&state, &headers, Role::Forensics)?;
    let db = state.db.read().await;
    let report = ForensicsEngine::audit(&db, &query_id)?;
    Ok(Json(report))
}

async fn explain_query(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(query_id): Path<String>,
) -> Result<Json<ExplainResponse>, ApiError> {
    guard_request(&state, &headers, Role::Forensics)?;
    let db = state.db.read().await;
    let explanation = ForensicsEngine::explain(&db, &query_id)?;
    let anomalies =
        ForensicsEngine::detect_anomalies(&db, &query_id, AnomalyThresholds::default())?;
    Ok(Json(ExplainResponse {
        explanation,
        anomalies,
    }))
}

async fn verify_integrity(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<IntegrityReport>, ApiError> {
    guard_request(&state, &headers, Role::Forensics)?;
    let db = state.db.read().await;
    Ok(Json(db.verify_integrity()?))
}

async fn version_history(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Vec<VersionLogEntry>>, ApiError> {
    guard_request(&state, &headers, Role::Read)?;
    let db = state.db.read().await;
    Ok(Json(db.version_history()?))
}

async fn query_history(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Vec<RecordedQuery>>, ApiError> {
    guard_request(&state, &headers, Role::Read)?;
    let db = state.db.read().await;
    Ok(Json(ForensicsEngine::list_queries(&db)?))
}

fn parse_optional_metric(metric: Option<&str>) -> Result<Option<MetricKind>, ApiError> {
    match metric {
        Some(m) => Ok(Some(MetricKind::from_str(m)?)),
        None => Ok(None),
    }
}
