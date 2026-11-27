//! Recall Auditor: compares a recorded HNSW search against an exact brute-force
//! ground-truth scan at the exact same MVCC `index_version` and `metric`.

use std::collections::HashSet;

use aakidb_core::{AakiDb, ExactSearchStats, MetricKind, SearchHit, TraversalStats, VersionId};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::recorder::QueryRecorder;

/// An exact top-K ground-truth document that HNSW failed to retrieve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MissedHit {
    /// Document identifier.
    pub doc_id: String,
    /// Exact 1-based rank in ground-truth brute-force search.
    pub exact_rank: usize,
    /// Exact distance to the query vector.
    pub exact_distance: f32,
}

/// Complete Recall@K audit report comparing HNSW vs. Exact search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallAuditReport {
    /// Audited query identifier.
    pub query_id: String,
    /// MVCC snapshot version audited.
    pub index_version: VersionId,
    /// Distance metric evaluated.
    pub metric: MetricKind,
    /// Requested top-K count.
    pub k: usize,
    /// `ef_search` beam width used by the HNSW execution.
    pub ef_search: usize,
    /// `Recall@K = |HNSW ∩ Exact| / Exact.len()` in `[0.0, 1.0]`.
    pub recall_at_k: f64,
    /// `Precision@K = |HNSW ∩ Exact| / HNSW.len()` in `[0.0, 1.0]`.
    pub precision_at_k: f64,
    /// Exact brute-force ground-truth hits.
    pub exact_hits: Vec<SearchHit>,
    /// Recorded HNSW hits.
    pub hnsw_hits: Vec<SearchHit>,
    /// Exact top-K documents missed by HNSW.
    pub missed_by_hnsw: Vec<MissedHit>,
    /// Documents returned by HNSW that were not in exact top-K.
    pub false_positives: Vec<SearchHit>,
    /// HNSW traversal telemetry.
    pub hnsw_stats: TraversalStats,
    /// Exact scan telemetry.
    pub exact_stats: ExactSearchStats,
    /// Distance computation reduction factor (`exact_vectors_scored / hnsw_distance_computations`).
    pub distance_reduction_ratio: f64,
}

/// Audits a recorded `query_id` by running exact brute-force search at its exact `index_version`.
pub fn audit_query(db: &AakiDb, query_id: &str) -> Result<RecallAuditReport> {
    let recorded = QueryRecorder::get(db, query_id)?;
    let exact_out = db.search_exact(
        &recorded.query_vector,
        recorded.k,
        Some(recorded.metric),
        Some(recorded.index_version),
    )?;

    let exact_set: HashSet<&str> = exact_out.hits.iter().map(|h| h.doc_id.as_str()).collect();
    let hnsw_set: HashSet<&str> = recorded.hits.iter().map(|h| h.doc_id.as_str()).collect();

    let matched = recorded
        .hits
        .iter()
        .filter(|h| exact_set.contains(h.doc_id.as_str()))
        .count();

    let recall_at_k = if exact_out.hits.is_empty() {
        1.0
    } else {
        matched as f64 / exact_out.hits.len() as f64
    };

    let precision_at_k = if recorded.hits.is_empty() {
        1.0
    } else {
        matched as f64 / recorded.hits.len() as f64
    };

    let missed_by_hnsw: Vec<MissedHit> = exact_out
        .hits
        .iter()
        .filter(|h| !hnsw_set.contains(h.doc_id.as_str()))
        .map(|h| MissedHit {
            doc_id: h.doc_id.clone(),
            exact_rank: h.rank,
            exact_distance: h.distance,
        })
        .collect();

    let false_positives: Vec<SearchHit> = recorded
        .hits
        .iter()
        .filter(|h| !exact_set.contains(h.doc_id.as_str()))
        .cloned()
        .collect();

    let distance_reduction_ratio = if recorded.stats.distance_computations == 0 {
        1.0
    } else {
        exact_out.stats.vectors_scored as f64 / recorded.stats.distance_computations as f64
    };

    Ok(RecallAuditReport {
        query_id: recorded.query_id,
        index_version: recorded.index_version,
        metric: recorded.metric,
        k: recorded.k,
        ef_search: recorded.ef_search,
        recall_at_k,
        precision_at_k,
        exact_hits: exact_out.hits,
        hnsw_hits: recorded.hits,
        missed_by_hnsw,
        false_positives,
        hnsw_stats: recorded.stats,
        exact_stats: exact_out.stats,
        distance_reduction_ratio,
    })
}
