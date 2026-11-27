//! Forensic Anomaly Detector for spotting silent RAG retrieval degradation.
//!
//! Checks a recorded query and its MVCC snapshot for:
//! - Low HNSW Recall@K vs. exact brute-force search
//! - Mixed embedding model versions visible in the same index snapshot
//! - High MVCC tombstone traversal overhead
//! - Razor-thin rank margins where tiny embedding noise can flip top-K order
//! - High distance floor (out-of-distribution / irrelevant top-1 match)

use std::collections::BTreeSet;

use aakidb_core::{AakiDb, MetricKind};
use serde::{Deserialize, Serialize};

use crate::audit::audit_query;
use crate::error::Result;
use crate::explain::explain_query;

/// Severity level of a detected retrieval anomaly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AnomalySeverity {
    Info,
    Warning,
    Critical,
}

/// Specific anomaly category detected during forensic inspection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AnomalyKind {
    /// HNSW Recall@K fell below the configured threshold.
    LowRecall { recall_at_k: f64, threshold: f64 },
    /// Multiple distinct `model_name:model_version` fingerprints are active in the same snapshot.
    EmbeddingModelDrift { distinct_models: Vec<String> },
    /// High fraction of traversed HNSW nodes were non-visible MVCC tombstones/future nodes.
    HighTombstoneRatio {
        invisible_traversed: usize,
        candidates_evaluated: usize,
        ratio: f64,
    },
    /// Two consecutive ranks have a razor-thin distance margin (ranking instability).
    RazorThinRankMargin {
        upper_rank: usize,
        lower_rank: usize,
        upper_doc_id: String,
        lower_doc_id: String,
        margin: f32,
    },
    /// Even the closest top-1 hit has an unusually high cosine distance (possible OOD query).
    HighDistanceFloor { top1_distance: f32, threshold: f32 },
}

/// Structured anomaly alert emitted by the Anomaly Detector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Anomaly {
    pub severity: AnomalySeverity,
    pub kind: AnomalyKind,
    pub message: String,
}

/// Configurable thresholds for [`detect_anomalies`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnomalyThresholds {
    /// Minimum acceptable Recall@K before raising a warning/critical alert.
    pub min_recall: f64,
    /// Maximum acceptable invisible-to-evaluated node ratio.
    pub max_tombstone_ratio: f64,
    /// Consecutive rank margin below which ranking is flagged as fragile.
    pub min_rank_margin: f32,
    /// Cosine distance above which even the top-1 match is flagged as weak/OOD.
    pub max_cosine_top1_distance: f32,
}

impl Default for AnomalyThresholds {
    fn default() -> Self {
        Self {
            min_recall: 0.90,
            max_tombstone_ratio: 0.35,
            min_rank_margin: 1e-3,
            max_cosine_top1_distance: 0.75,
        }
    }
}

/// Runs all forensic anomaly checks against a recorded `query_id`.
pub fn detect_anomalies(
    db: &AakiDb,
    query_id: &str,
    thresholds: AnomalyThresholds,
) -> Result<Vec<Anomaly>> {
    let audit = audit_query(db, query_id)?;
    let explanation = explain_query(db, query_id)?;
    let mut anomalies = Vec::new();

    // 1. Recall@K check
    if audit.recall_at_k < thresholds.min_recall {
        let severity = if audit.recall_at_k < 0.70 {
            AnomalySeverity::Critical
        } else {
            AnomalySeverity::Warning
        };
        anomalies.push(Anomaly {
            severity,
            kind: AnomalyKind::LowRecall {
                recall_at_k: audit.recall_at_k,
                threshold: thresholds.min_recall,
            },
            message: format!(
                "HNSW Recall@{} dropped to {:.1}% (threshold {:.1}%); {} exact top-K hit(s) missed at ef_search={}",
                audit.k,
                audit.recall_at_k * 100.0,
                thresholds.min_recall * 100.0,
                audit.missed_by_hnsw.len(),
                audit.ef_search,
            ),
        });
    }

    // 2. Mixed embedding model drift check across visible records at this snapshot
    let visible = db.list_visible_records(audit.index_version)?;
    let models: BTreeSet<String> = visible
        .iter()
        .map(|r| format!("{}:{}", r.fingerprint.model_name, r.fingerprint.model_version))
        .collect();
    if models.len() > 1 {
        let distinct_models: Vec<String> = models.into_iter().collect();
        anomalies.push(Anomaly {
            severity: AnomalySeverity::Critical,
            kind: AnomalyKind::EmbeddingModelDrift {
                distinct_models: distinct_models.clone(),
            },
            message: format!(
                "Embedding model drift at v{}: {} distinct models co-exist ({})",
                audit.index_version,
                distinct_models.len(),
                distinct_models.join(", ")
            ),
        });
    }

    // 3. MVCC tombstone traversal overhead check
    if explanation.traversal.candidates_evaluated > 0 {
        let ratio = explanation.traversal.invisible_nodes_traversed as f64
            / explanation.traversal.candidates_evaluated as f64;
        if ratio > thresholds.max_tombstone_ratio {
            anomalies.push(Anomaly {
                severity: AnomalySeverity::Warning,
                kind: AnomalyKind::HighTombstoneRatio {
                    invisible_traversed: explanation.traversal.invisible_nodes_traversed,
                    candidates_evaluated: explanation.traversal.candidates_evaluated,
                    ratio,
                },
                message: format!(
                    "High MVCC tombstone ratio ({:.1}% of {} evaluated nodes were non-visible at v{})",
                    ratio * 100.0,
                    explanation.traversal.candidates_evaluated,
                    audit.index_version,
                ),
            });
        }
    }

    // 4. Razor-thin rank margins
    for m in &explanation.margins {
        if m.margin < thresholds.min_rank_margin {
            anomalies.push(Anomaly {
                severity: AnomalySeverity::Info,
                kind: AnomalyKind::RazorThinRankMargin {
                    upper_rank: m.upper_rank,
                    lower_rank: m.lower_rank,
                    upper_doc_id: m.upper_doc_id.clone(),
                    lower_doc_id: m.lower_doc_id.clone(),
                    margin: m.margin,
                },
                message: format!(
                    "Razor-thin distance margin ({:.6}) between #{} '{}' and #{} '{}'",
                    m.margin, m.upper_rank, m.upper_doc_id, m.lower_rank, m.lower_doc_id
                ),
            });
        }
    }

    // 5. High cosine distance floor (weak top-1 match)
    if explanation.metric == MetricKind::Cosine {
        if let Some(top1) = explanation.hits.first() {
            if top1.distance > thresholds.max_cosine_top1_distance {
                anomalies.push(Anomaly {
                    severity: AnomalySeverity::Warning,
                    kind: AnomalyKind::HighDistanceFloor {
                        top1_distance: top1.distance,
                        threshold: thresholds.max_cosine_top1_distance,
                    },
                    message: format!(
                        "Top-1 hit '{}' has high cosine distance {:.4} (threshold {:.4}); query may be out-of-distribution",
                        top1.doc_id, top1.distance, thresholds.max_cosine_top1_distance
                    ),
                });
            }
        }
    }

    Ok(anomalies)
}
