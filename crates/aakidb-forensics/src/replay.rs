//! Query Replay engine: re-executes any historical `query_id` against the current
//! index or any historical MVCC `at_version`, with optional overrides for `ef_search`,
//! `metric`, and `k`.

use std::collections::BTreeSet;

use aakidb_core::{AakiDb, MetricKind, SearchHit, TraversalStats, VersionId};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::Result;
use crate::recorder::{QueryRecorder, RecordedQuery};

/// Configuration overrides for replaying a historical query.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReplayOptions {
    /// Target MVCC version to replay against (`None` = latest committed version).
    pub at_version: Option<VersionId>,
    /// Optional `ef_search` override (`None` = reuse original query's `ef_search`).
    pub ef_search: Option<usize>,
    /// Optional distance metric override (`None` = reuse original query's metric).
    pub metric: Option<MetricKind>,
    /// Optional top-K override (`None` = reuse original query's `k`).
    pub k: Option<usize>,
    /// If `true`, persists the replayed execution as a new [`RecordedQuery`].
    pub record_replay: bool,
}

/// Output of replaying a historical query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayResult {
    /// Original recorded `query_id` that was replayed.
    pub original_query_id: String,
    /// MVCC version at which the original query ran.
    pub original_version: VersionId,
    /// MVCC version against which this replay executed.
    pub replayed_version: VersionId,
    /// Effective `k` used for replay.
    pub k: usize,
    /// Effective `ef_search` used for replay.
    pub ef_search: usize,
    /// Effective distance metric used for replay.
    pub metric: MetricKind,
    /// Ranked top-K hits from the replayed execution.
    pub hits: Vec<SearchHit>,
    /// HNSW traversal telemetry for the replay.
    pub stats: TraversalStats,
    /// Human-readable provenance/model warnings detected during replay.
    pub warnings: Vec<String>,
    /// If `record_replay` was enabled, the newly assigned `query_id`.
    pub recorded_as: Option<String>,
}

/// Re-executes `query_id` against `db` using the specified [`ReplayOptions`].
pub fn replay_query(
    db: &AakiDb,
    query_id: &str,
    options: &ReplayOptions,
) -> Result<ReplayResult> {
    let original = QueryRecorder::get(db, query_id)?;

    let k = options.k.unwrap_or(original.k);
    let ef_search = options.ef_search.unwrap_or(original.ef_search);
    let metric = options.metric.unwrap_or(original.metric);

    let out = db.search_hnsw(
        &original.query_vector,
        k,
        Some(ef_search),
        Some(metric),
        options.at_version,
    )?;

    // Check for model drift across visible records at the target version.
    let mut warnings = Vec::new();
    let visible = db.list_visible_records(out.version_id)?;
    let distinct_models: BTreeSet<String> = visible
        .iter()
        .map(|r| format!("{}:{}", r.fingerprint.model_name, r.fingerprint.model_version))
        .collect();
    if distinct_models.len() > 1 {
        let list: Vec<String> = distinct_models.into_iter().collect();
        warnings.push(format!(
            "Mixed embedding models visible at v{}: {}",
            out.version_id,
            list.join(", ")
        ));
    }

    if let Some(orig_models) = collect_models_for_hits(db, &original.hits)? {
        if let Some(new_models) = collect_models_for_hits(db, &out.hits)? {
            if orig_models != new_models {
                warnings.push(format!(
                    "Top-K embedding model set changed from [{}] (v{}) to [{}] (v{})",
                    orig_models.join(", "),
                    original.index_version,
                    new_models.join(", "),
                    out.version_id,
                ));
            }
        }
    }

    let recorded_as = if options.record_replay {
        let new_id = Uuid::new_v4().to_string();
        let rec = RecordedQuery {
            query_id: new_id.clone(),
            timestamp: Utc::now(),
            label: original
                .label
                .as_ref()
                .map(|l| format!("{l} (replay@v{})", out.version_id)),
            redacted: original.redacted,
            query_vector: original.query_vector.clone(),
            query_hash: original.query_hash.clone(),
            k,
            ef_search: out.ef_search,
            metric: out.metric,
            index_version: out.version_id,
            hits: out.hits.clone(),
            stats: out.stats,
        };
        QueryRecorder::save(db, &rec)?;
        Some(new_id)
    } else {
        None
    };

    Ok(ReplayResult {
        original_query_id: original.query_id,
        original_version: original.index_version,
        replayed_version: out.version_id,
        k,
        ef_search: out.ef_search,
        metric: out.metric,
        hits: out.hits,
        stats: out.stats,
        warnings,
        recorded_as,
    })
}

fn collect_models_for_hits(db: &AakiDb, hits: &[SearchHit]) -> Result<Option<Vec<String>>> {
    if hits.is_empty() {
        return Ok(None);
    }
    let mut set = BTreeSet::new();
    for hit in hits {
        if let Some(rec) = db.get_record(hit.internal_id)? {
            set.insert(format!(
                "{}:{}",
                rec.fingerprint.model_name, rec.fingerprint.model_version
            ));
        }
    }
    if set.is_empty() {
        Ok(None)
    } else {
        Ok(Some(set.into_iter().collect()))
    }
}
