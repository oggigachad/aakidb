//! Retrieval Explainer: breaks down distance margins between consecutive ranks,
//! HNSW traversal effort, and per-hit embedding provenance.

use aakidb_core::{AakiDb, MetricKind, TraversalStats, VersionId};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::recorder::QueryRecorder;

/// Distance gap between two consecutive ranked hits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankMargin {
    /// Higher-ranked position (`rank`).
    pub upper_rank: usize,
    /// Document at `upper_rank`.
    pub upper_doc_id: String,
    /// Lower-ranked position (`rank + 1`).
    pub lower_rank: usize,
    /// Document at `lower_rank`.
    pub lower_doc_id: String,
    /// Non-negative distance gap (`d_lower - d_upper`).
    pub margin: f32,
}

/// Enriched provenance & scoring breakdown for a single returned hit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExplainedHit {
    /// 1-based rank.
    pub rank: usize,
    /// Document identifier.
    pub doc_id: String,
    /// Distance to query vector.
    pub distance: f32,
    /// Gap to the next rank (`None` for the last hit).
    pub margin_to_next: Option<f32>,
    /// Embedding model name & version (`name:version`), if record metadata exists.
    pub model: Option<String>,
    /// MVCC version at which this record was created.
    pub created_version: Option<VersionId>,
    /// Shortened BLAKE3 vector fingerprint prefix.
    pub vector_hash_prefix: Option<String>,
}

/// Complete forensic explanation of how a query's top-K ranking was produced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrievalExplanation {
    /// Explained query identifier.
    pub query_id: String,
    /// Snapshot MVCC version.
    pub index_version: VersionId,
    /// Distance metric used.
    pub metric: MetricKind,
    /// HNSW `ef_search` beam width.
    pub ef_search: usize,
    /// Spread between closest and farthest returned hit (`d_k - d_1`).
    pub distance_spread: f32,
    /// Tightest consecutive margin across the returned top-K (`None` if `< 2` hits).
    pub min_rank_margin: Option<f32>,
    /// Per-hit enriched provenance and margins.
    pub hits: Vec<ExplainedHit>,
    /// Consecutive rank margins.
    pub margins: Vec<RankMargin>,
    /// HNSW graph traversal telemetry.
    pub traversal: TraversalStats,
}

/// Produces a [`RetrievalExplanation`] for a recorded `query_id`.
pub fn explain_query(db: &AakiDb, query_id: &str) -> Result<RetrievalExplanation> {
    let recorded = QueryRecorder::get(db, query_id)?;

    let mut margins = Vec::new();
    for pair in recorded.hits.windows(2) {
        let upper = &pair[0];
        let lower = &pair[1];
        margins.push(RankMargin {
            upper_rank: upper.rank,
            upper_doc_id: upper.doc_id.clone(),
            lower_rank: lower.rank,
            lower_doc_id: lower.doc_id.clone(),
            margin: (lower.distance - upper.distance).max(0.0),
        });
    }

    let min_rank_margin = margins
        .iter()
        .map(|m| m.margin)
        .min_by(|a, b| a.total_cmp(b));

    let distance_spread = match (recorded.hits.first(), recorded.hits.last()) {
        (Some(first), Some(last)) => (last.distance - first.distance).max(0.0),
        _ => 0.0,
    };

    let mut explained_hits = Vec::with_capacity(recorded.hits.len());
    for (idx, hit) in recorded.hits.iter().enumerate() {
        let margin_to_next = recorded
            .hits
            .get(idx + 1)
            .map(|next| (next.distance - hit.distance).max(0.0));

        let rec = db.get_record(hit.internal_id)?;
        let (model, created_version, vector_hash_prefix) = match rec {
            Some(r) => {
                let model = format!(
                    "{}:{}",
                    r.fingerprint.model_name, r.fingerprint.model_version
                );
                let prefix: String = r.fingerprint.vector_hash.chars().take(12).collect();
                (Some(model), Some(r.created_version), Some(prefix))
            }
            None => (None, None, None),
        };

        explained_hits.push(ExplainedHit {
            rank: hit.rank,
            doc_id: hit.doc_id.clone(),
            distance: hit.distance,
            margin_to_next,
            model,
            created_version,
            vector_hash_prefix,
        });
    }

    Ok(RetrievalExplanation {
        query_id: recorded.query_id,
        index_version: recorded.index_version,
        metric: recorded.metric,
        ef_search: recorded.ef_search,
        distance_spread,
        min_rank_margin,
        hits: explained_hits,
        margins,
        traversal: recorded.stats,
    })
}
