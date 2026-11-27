//! Retrieval Diff engine with automated forensic root-cause attribution.
//!
//! Compares two index versions for a recorded query (or two recorded queries directly),
//! computing rank deltas (`+2`, `-5`, `NEW`, `DROPPED`), distance deltas, and attributing
//! why each document moved by inspecting MVCC version history, embedding fingerprints,
//! and exact ground-truth rankings.

use std::collections::{BTreeSet, HashMap};
use std::fmt;

use aakidb_core::{AakiDb, MetricKind, MutationOp, SearchHit, VersionId, VersionLogEntry};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::recorder::QueryRecorder;

/// Rank movement of a document between `from` and `to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RankChange {
    /// Document stayed at the exact same rank.
    Unchanged,
    /// Document moved up by `N` ranks (e.g., rank 4 -> rank 2 = `Promoted(2)`).
    Promoted(usize),
    /// Document moved down by `N` ranks (e.g., rank 1 -> rank 5 = `Demoted(4)`).
    Demoted(usize),
    /// Document entered top-K in the `to` snapshot.
    New,
    /// Document fell out of top-K in the `to` snapshot.
    Dropped,
}

impl fmt::Display for RankChange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unchanged => f.write_str("0"),
            Self::Promoted(n) => write!(f, "+{n}"),
            Self::Demoted(n) => write!(f, "-{n}"),
            Self::New => f.write_str("NEW"),
            Self::Dropped => f.write_str("DROPPED"),
        }
    }
}

/// Automated forensic root-cause hint explaining why a document's rank or distance changed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RootCauseHint {
    /// Document was newly inserted between `from_version` and `to_version`.
    DocumentInserted { at_version: VersionId },
    /// Document was logically deleted between `from_version` and `to_version`.
    DocumentDeleted { at_version: VersionId },
    /// Document's vector payload changed between versions.
    DocumentUpdated {
        at_version: VersionId,
        old_hash: String,
        new_hash: String,
    },
    /// Document's embedding model name or version changed between snapshots.
    EmbeddingModelChanged {
        from_model: String,
        to_model: String,
        at_version: VersionId,
    },
    /// Document is in the exact brute-force top-K at `to_version`, but HNSW missed it.
    HnswApproximationMiss { exact_rank: usize, ef_search: usize },
    /// Search distance metric differed between the two runs.
    MetricChanged { from: MetricKind, to: MetricKind },
    /// HNSW `ef_search` beam width differed between the two runs.
    EfSearchChanged { from: usize, to: usize },
    /// Document's own embedding did not change; other corpus mutations shifted its relative rank.
    NeighborDisplacement,
}

impl fmt::Display for RootCauseHint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DocumentInserted { at_version } => {
                write!(f, "document inserted at v{at_version}")
            }
            Self::DocumentDeleted { at_version } => {
                write!(f, "document deleted at v{at_version}")
            }
            Self::DocumentUpdated { at_version, .. } => {
                write!(f, "document vector updated at v{at_version}")
            }
            Self::EmbeddingModelChanged {
                from_model,
                to_model,
                at_version,
            } => write!(
                f,
                "embedding model changed ({from_model} -> {to_model}) at v{at_version}"
            ),
            Self::HnswApproximationMiss {
                exact_rank,
                ef_search,
            } => write!(
                f,
                "HNSW approximation miss (exact rank #{exact_rank} at ef_search={ef_search})"
            ),
            Self::MetricChanged { from, to } => write!(f, "metric changed ({from} -> {to})"),
            Self::EfSearchChanged { from, to } => {
                write!(f, "ef_search changed ({from} -> {to})")
            }
            Self::NeighborDisplacement => {
                f.write_str("displaced by neighboring corpus changes")
            }
        }
    }
}

/// Per-document comparison entry inside a [`RetrievalDiffReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffEntry {
    /// Logical document identifier.
    pub doc_id: String,
    /// 1-based rank in the `from` run (`None` if `New`).
    pub from_rank: Option<usize>,
    /// 1-based rank in the `to` run (`None` if `Dropped`).
    pub to_rank: Option<usize>,
    /// Computed rank movement.
    pub rank_change: RankChange,
    /// Distance in the `from` run.
    pub from_distance: Option<f32>,
    /// Distance in the `to` run.
    pub to_distance: Option<f32>,
    /// Signed distance delta (`to_distance - from_distance`).
    pub distance_delta: Option<f32>,
    /// Automated root-cause hints explaining this document's change.
    pub root_causes: Vec<RootCauseHint>,
}

/// Complete forensic diff report comparing two retrieval runs or index versions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalDiffReport {
    /// Source query identifier.
    pub query_id: String,
    /// Baseline MVCC version.
    pub from_version: VersionId,
    /// Target MVCC version.
    pub to_version: VersionId,
    /// Distance metric of the baseline run.
    pub from_metric: MetricKind,
    /// Distance metric of the target run.
    pub to_metric: MetricKind,
    /// `ef_search` of the baseline run.
    pub from_ef_search: usize,
    /// `ef_search` of the target run.
    pub to_ef_search: usize,
    /// Top-K overlap ratio (`|from ∩ to| / max(from.len(), to.len())`).
    pub overlap_ratio: f64,
    /// Ordered diff entries (active `to` ranks first, followed by `Dropped` documents).
    pub entries: Vec<DiffEntry>,
    /// High-level summary of detected root causes across all changed documents.
    pub summary_causes: Vec<String>,
}

/// Compares a recorded `query_id` across two MVCC versions (`from_version` vs `to_version`).
pub fn diff_versions(
    db: &AakiDb,
    query_id: &str,
    from_version: VersionId,
    to_version: VersionId,
    ef_override: Option<usize>,
    metric_override: Option<MetricKind>,
) -> Result<RetrievalDiffReport> {
    let recorded = QueryRecorder::get(db, query_id)?;
    let ef = ef_override.unwrap_or(recorded.ef_search);
    let metric = metric_override.unwrap_or(recorded.metric);

    let from_out =
        db.search_hnsw(&recorded.query_vector, recorded.k, Some(ef), Some(metric), Some(from_version))?;
    let to_out =
        db.search_hnsw(&recorded.query_vector, recorded.k, Some(ef), Some(metric), Some(to_version))?;

    build_diff_report(
        db,
        &recorded.query_id,
        &recorded.query_vector,
        recorded.k,
        from_version,
        to_version,
        from_out.metric,
        to_out.metric,
        from_out.ef_search,
        to_out.ef_search,
        &from_out.hits,
        &to_out.hits,
    )
}

/// Compares two previously recorded queries (`from_query_id` vs `to_query_id`).
pub fn diff_queries(
    db: &AakiDb,
    from_query_id: &str,
    to_query_id: &str,
) -> Result<RetrievalDiffReport> {
    let from_q = QueryRecorder::get(db, from_query_id)?;
    let to_q = QueryRecorder::get(db, to_query_id)?;

    build_diff_report(
        db,
        &format!("{} -> {}", from_q.query_id, to_q.query_id),
        &to_q.query_vector,
        to_q.k,
        from_q.index_version,
        to_q.index_version,
        from_q.metric,
        to_q.metric,
        from_q.ef_search,
        to_q.ef_search,
        &from_q.hits,
        &to_q.hits,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_diff_report(
    db: &AakiDb,
    query_id: &str,
    query_vector: &[f32],
    k: usize,
    from_version: VersionId,
    to_version: VersionId,
    from_metric: MetricKind,
    to_metric: MetricKind,
    from_ef: usize,
    to_ef: usize,
    from_hits: &[SearchHit],
    to_hits: &[SearchHit],
) -> Result<RetrievalDiffReport> {
    let from_map: HashMap<&str, &SearchHit> =
        from_hits.iter().map(|h| (h.doc_id.as_str(), h)).collect();
    let to_map: HashMap<&str, &SearchHit> =
        to_hits.iter().map(|h| (h.doc_id.as_str(), h)).collect();

    // Compute exact brute-force top-K at `to_version` to detect HNSW approximation misses!
    let exact_to = db.search_exact(query_vector, k, Some(to_metric), Some(to_version))?;
    let exact_to_rank: HashMap<String, usize> = exact_to
        .hits
        .iter()
        .map(|h| (h.doc_id.clone(), h.rank))
        .collect();

    // Load MVCC version log entries between min(from, to) and max(from, to).
    let (v_low, v_high) = if from_version <= to_version {
        (from_version, to_version)
    } else {
        (to_version, from_version)
    };
    let history = db.version_history()?;
    let relevant_logs: Vec<&VersionLogEntry> = history
        .iter()
        .filter(|e| e.version_id > v_low && e.version_id <= v_high)
        .collect();

    // Collect ordered union of doc_ids: all `to_hits` in rank order, then any `Dropped` docs from `from_hits`.
    let mut ordered_docs: Vec<String> = Vec::new();
    for hit in to_hits {
        ordered_docs.push(hit.doc_id.clone());
    }
    for hit in from_hits {
        if !to_map.contains_key(hit.doc_id.as_str()) {
            ordered_docs.push(hit.doc_id.clone());
        }
    }

    let mut entries = Vec::with_capacity(ordered_docs.len());
    let mut summary_set: BTreeSet<String> = BTreeSet::new();

    for doc_id in ordered_docs {
        let from_hit = from_map.get(doc_id.as_str()).copied();
        let to_hit = to_map.get(doc_id.as_str()).copied();

        let from_rank = from_hit.map(|h| h.rank);
        let to_rank = to_hit.map(|h| h.rank);
        let from_distance = from_hit.map(|h| h.distance);
        let to_distance = to_hit.map(|h| h.distance);
        let distance_delta = match (from_distance, to_distance) {
            (Some(f), Some(t)) => Some(t - f),
            _ => None,
        };

        let rank_change = match (from_rank, to_rank) {
            (Some(f), Some(t)) if f == t => RankChange::Unchanged,
            (Some(f), Some(t)) if t < f => RankChange::Promoted(f - t),
            (Some(f), Some(t)) => RankChange::Demoted(t - f),
            (None, Some(_)) => RankChange::New,
            (Some(_), None) => RankChange::Dropped,
            (None, None) => RankChange::Unchanged,
        };

        let mut root_causes = Vec::new();

        if from_metric != to_metric {
            root_causes.push(RootCauseHint::MetricChanged {
                from: from_metric,
                to: to_metric,
            });
        }
        if from_ef != to_ef {
            root_causes.push(RootCauseHint::EfSearchChanged {
                from: from_ef,
                to: to_ef,
            });
        }

        // Inspect MVCC mutations & provenance for this specific document.
        let doc_logs: Vec<&&VersionLogEntry> =
            relevant_logs.iter().filter(|e| e.doc_id == doc_id).collect();

        let from_rec = db.get_doc(&doc_id, Some(from_version))?;
        let to_rec = db.get_doc(&doc_id, Some(to_version))?;

        for log in &doc_logs {
            match log.op {
                MutationOp::Insert => {
                    root_causes.push(RootCauseHint::DocumentInserted {
                        at_version: log.version_id,
                    });
                }
                MutationOp::Delete => {
                    root_causes.push(RootCauseHint::DocumentDeleted {
                        at_version: log.version_id,
                    });
                }
                MutationOp::Update => {
                    if let (Some(ref f_rec), Some(ref t_rec)) = (&from_rec, &to_rec) {
                        if f_rec.fingerprint.vector_hash != t_rec.fingerprint.vector_hash {
                            root_causes.push(RootCauseHint::DocumentUpdated {
                                at_version: log.version_id,
                                old_hash: f_rec.fingerprint.vector_hash.clone(),
                                new_hash: t_rec.fingerprint.vector_hash.clone(),
                            });
                        }
                        let from_model = format!(
                            "{}:{}",
                            f_rec.fingerprint.model_name, f_rec.fingerprint.model_version
                        );
                        let to_model = format!(
                            "{}:{}",
                            t_rec.fingerprint.model_name, t_rec.fingerprint.model_version
                        );
                        if from_model != to_model {
                            root_causes.push(RootCauseHint::EmbeddingModelChanged {
                                from_model,
                                to_model,
                                at_version: log.version_id,
                            });
                        }
                    }
                }
            }
        }

        // Check for HNSW approximation miss: dropped from HNSW top-K, yet present in Exact top-K at `to_version`!
        if rank_change == RankChange::Dropped {
            if let Some(&exact_rank) = exact_to_rank.get(&doc_id) {
                root_causes.push(RootCauseHint::HnswApproximationMiss {
                    exact_rank,
                    ef_search: to_ef,
                });
            }
        }

        // If the rank changed and no direct mutation/config/miss cause was found, attribute to neighbor displacement.
        if rank_change != RankChange::Unchanged && root_causes.is_empty() {
            root_causes.push(RootCauseHint::NeighborDisplacement);
        }

        for cause in &root_causes {
            summary_set.insert(cause.to_string());
        }

        entries.push(DiffEntry {
            doc_id,
            from_rank,
            to_rank,
            rank_change,
            from_distance,
            to_distance,
            distance_delta,
            root_causes,
        });
    }

    let denom = from_hits.len().max(to_hits.len());
    let overlap_count = from_hits
        .iter()
        .filter(|h| to_map.contains_key(h.doc_id.as_str()))
        .count();
    let overlap_ratio = if denom == 0 {
        1.0
    } else {
        overlap_count as f64 / denom as f64
    };

    Ok(RetrievalDiffReport {
        query_id: query_id.to_string(),
        from_version,
        to_version,
        from_metric,
        to_metric,
        from_ef_search: from_ef,
        to_ef_search: to_ef,
        overlap_ratio,
        entries,
        summary_causes: summary_set.into_iter().collect(),
    })
}
