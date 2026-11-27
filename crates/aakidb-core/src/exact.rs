//! Exact brute-force k-NN search over MVCC-filtered vector records.
//!
//! Serves both as the Phase 1 query engine and as the ground-truth oracle for
//! the Phase 3 Recall Auditor (`HNSW vs. Exact Recall@K`).

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::distance::{DistanceMetric, MetricKind};
use crate::error::Result;
use crate::types::{validate_vector, SearchHit, VectorRecord, VersionId};

/// Execution telemetry for an exact brute-force scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExactSearchStats {
    /// Total number of stored records inspected (including non-visible versions).
    pub records_inspected: usize,
    /// Number of MVCC-visible vectors scored against the query.
    pub vectors_scored: usize,
    /// Wall-clock duration of the scan in microseconds.
    pub elapsed_micros: u64,
}

/// Complete output of an exact brute-force search at a specific MVCC version.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExactSearchOutput {
    /// Snapshot version at which the search was executed.
    pub version_id: VersionId,
    /// Distance metric used.
    pub metric: MetricKind,
    /// Ranked top-K hits (1-based ranks, sorted by distance ascending).
    pub hits: Vec<SearchHit>,
    /// Execution statistics.
    pub stats: ExactSearchStats,
}

/// Executes an exact brute-force top-K search over `records` visible at `at_version`.
///
/// Ties in distance are broken deterministically by `(doc_id, internal_id)` ascending
/// so tests, replay, and recall audits are 100% reproducible across platforms.
pub fn exact_search<'a, I, M>(
    query: &[f32],
    records: I,
    k: usize,
    metric: &M,
    at_version: VersionId,
) -> Result<(Vec<SearchHit>, ExactSearchStats)>
where
    I: IntoIterator<Item = &'a VectorRecord>,
    M: DistanceMetric + ?Sized,
{
    validate_vector(query)?;
    let start = Instant::now();

    let mut records_inspected = 0usize;
    let mut vectors_scored = 0usize;
    let mut scored: Vec<SearchHit> = Vec::new();

    for record in records {
        records_inspected += 1;
        if !record.is_visible_at(at_version) {
            continue;
        }
        let distance = metric.distance(query, &record.vector)?;
        vectors_scored += 1;
        scored.push(SearchHit {
            doc_id: record.doc_id.clone(),
            internal_id: record.internal_id,
            distance,
            rank: 0,
        });
    }

    scored.sort_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
            .then_with(|| a.internal_id.cmp(&b.internal_id))
    });

    if k < scored.len() {
        scored.truncate(k);
    }
    for (idx, hit) in scored.iter_mut().enumerate() {
        hit.rank = idx + 1;
    }

    let stats = ExactSearchStats {
        records_inspected,
        vectors_scored,
        elapsed_micros: start.elapsed().as_micros() as u64,
    };

    Ok((scored, stats))
}
