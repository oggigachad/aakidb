#![forbid(unsafe_code)]
//! `aakidb-forensics`: Forensics engine for aakiDB.
//!
//! Provides:
//! - [`QueryRecorder`] — ACID `redb`-backed query history logging with PII redaction & AEAD encryption
//! - [`replay_query`] — Replay any historical `query_id` at any MVCC version with parameter overrides
//! - [`diff_versions`] / [`diff_queries`] — Retrieval Diff with automated root-cause attribution
//! - [`audit_query`] — Recall@K Auditor comparing HNSW vs. Exact brute-force at the same snapshot
//! - [`explain_query`] — Retrieval Explainer reporting distance margins, traversal stats & provenance
//! - [`detect_anomalies`] — Anomaly Detector for silent RAG degradation

pub mod anomaly;
pub mod audit;
pub mod diff;
pub mod error;
pub mod explain;
pub mod recorder;
pub mod replay;

pub use anomaly::{detect_anomalies, Anomaly, AnomalyKind, AnomalySeverity, AnomalyThresholds};
pub use audit::{audit_query, MissedHit, RecallAuditReport};
pub use diff::{diff_queries, diff_versions, DiffEntry, RankChange, RetrievalDiffReport, RootCauseHint};
pub use error::{ForensicsError, Result};
pub use explain::{explain_query, ExplainedHit, RankMargin, RetrievalExplanation};
pub use recorder::{QueryRecorder, RecordOptions, RecordedQuery};
pub use replay::{replay_query, ReplayOptions, ReplayResult};

use aakidb_core::{AakiDb, MetricKind, VersionId};

/// High-level facade bundling all forensics operations over an [`AakiDb`] instance.
pub struct ForensicsEngine;

impl ForensicsEngine {
    /// Executes an HNSW query and persists its forensic record in `redb`.
    pub fn execute_and_record(
        db: &AakiDb,
        query_vector: &[f32],
        k: usize,
        ef_search: Option<usize>,
        metric: Option<MetricKind>,
        at_version: Option<VersionId>,
        label: Option<String>,
    ) -> Result<RecordedQuery> {
        QueryRecorder::execute_and_record(db, query_vector, k, ef_search, metric, at_version, label)
    }

    /// Executes an HNSW query and persists it with privacy/redaction controls.
    pub fn execute_and_record_with_options(
        db: &AakiDb,
        query_vector: &[f32],
        k: usize,
        ef_search: Option<usize>,
        metric: Option<MetricKind>,
        at_version: Option<VersionId>,
        options: RecordOptions,
    ) -> Result<RecordedQuery> {
        QueryRecorder::execute_and_record_with_options(
            db,
            query_vector,
            k,
            ef_search,
            metric,
            at_version,
            options,
        )
    }

    /// Loads a recorded query by `query_id`.
    pub fn get_query(db: &AakiDb, query_id: &str) -> Result<RecordedQuery> {
        QueryRecorder::get(db, query_id)
    }

    /// Lists all recorded queries in chronological order.
    pub fn list_queries(db: &AakiDb) -> Result<Vec<RecordedQuery>> {
        QueryRecorder::list(db)
    }

    /// Replays a historical `query_id` with optional version, `ef_search`, `metric`, and `k` overrides.
    pub fn replay(db: &AakiDb, query_id: &str, options: &ReplayOptions) -> Result<ReplayResult> {
        replay_query(db, query_id, options)
    }

    /// Compares a recorded `query_id` between two MVCC versions with root-cause attribution.
    pub fn diff_versions(
        db: &AakiDb,
        query_id: &str,
        from_version: VersionId,
        to_version: VersionId,
        ef_override: Option<usize>,
        metric_override: Option<MetricKind>,
    ) -> Result<RetrievalDiffReport> {
        diff_versions(db, query_id, from_version, to_version, ef_override, metric_override)
    }

    /// Compares two recorded queries (`from_query_id` vs `to_query_id`).
    pub fn diff_queries(
        db: &AakiDb,
        from_query_id: &str,
        to_query_id: &str,
    ) -> Result<RetrievalDiffReport> {
        diff_queries(db, from_query_id, to_query_id)
    }

    /// Audits HNSW Recall@K against exact brute-force search at the same MVCC version.
    pub fn audit(db: &AakiDb, query_id: &str) -> Result<RecallAuditReport> {
        audit_query(db, query_id)
    }

    /// Explains distance margins, traversal telemetry, and per-hit provenance.
    pub fn explain(db: &AakiDb, query_id: &str) -> Result<RetrievalExplanation> {
        explain_query(db, query_id)
    }

    /// Detects silent RAG anomalies (recall drops, model drift, tombstone bloat, thin margins).
    pub fn detect_anomalies(
        db: &AakiDb,
        query_id: &str,
        thresholds: AnomalyThresholds,
    ) -> Result<Vec<Anomaly>> {
        detect_anomalies(db, query_id, thresholds)
    }
}
