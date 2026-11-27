//! Crash-safe Query Recorder backed by `redb`, with optional PII redaction
//! and ChaCha20-Poly1305 AEAD encryption at rest when `AAKIDB_MASTER_KEY` is set.

use aakidb_core::{hash_vector, AakiDb, MetricKind, SearchHit, TraversalStats, VersionId};
use chrono::{DateTime, Utc};
use redb::{ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{ForensicsError, Result};

const QUERY_HISTORY_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("query_history");
const ENCRYPTED_PREFIX: &[u8] = b"AAKI_ENC:";

/// Options controlling how a query is persisted to forensic history.
#[derive(Debug, Clone, Default)]
pub struct RecordOptions {
    /// Optional human-readable label or raw query text.
    pub label: Option<String>,
    /// When `true`, strips raw text / PII (`label`) before writing to disk while
    /// preserving the query vector fingerprint, hits, and traversal telemetry.
    pub redact_metadata: bool,
}

/// Complete immutable forensic record of a single executed query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordedQuery {
    /// Globally unique query identifier (UUID v4).
    pub query_id: String,
    /// UTC timestamp when the query was executed.
    pub timestamp: DateTime<Utc>,
    /// Optional human-readable label or raw query text (stripped when `redacted == true`).
    pub label: Option<String>,
    /// Indicates whether PII/text metadata was redacted at recording time.
    #[serde(default)]
    pub redacted: bool,
    /// Raw query embedding vector.
    pub query_vector: Vec<f32>,
    /// Deterministic BLAKE3 hash of `query_vector`.
    pub query_hash: String,
    /// Requested top-K count.
    pub k: usize,
    /// Effective HNSW `ef_search` beam width used.
    pub ef_search: usize,
    /// Distance metric used.
    pub metric: MetricKind,
    /// MVCC index version queried.
    pub index_version: VersionId,
    /// Ranked top-K results returned at execution time.
    pub hits: Vec<SearchHit>,
    /// HNSW traversal instrumentation (hops, distance computations, etc.).
    pub stats: TraversalStats,
}

/// Manages persistent storage and retrieval of [`RecordedQuery`] entries in `redb`.
pub struct QueryRecorder;

impl QueryRecorder {
    /// Ensures the `query_history` table exists in the database.
    pub fn ensure_table(db: &AakiDb) -> Result<()> {
        let write_txn = db.storage().redb().begin_write()?;
        {
            let _ = write_txn.open_table(QUERY_HISTORY_TABLE)?;
        }
        write_txn.commit()?;
        Ok(())
    }

    /// Executes an HNSW search on `db` and atomically persists the resulting [`RecordedQuery`].
    pub fn execute_and_record(
        db: &AakiDb,
        query_vector: &[f32],
        k: usize,
        ef_search: Option<usize>,
        metric: Option<MetricKind>,
        at_version: Option<VersionId>,
        label: Option<String>,
    ) -> Result<RecordedQuery> {
        Self::execute_and_record_with_options(
            db,
            query_vector,
            k,
            ef_search,
            metric,
            at_version,
            RecordOptions {
                label,
                redact_metadata: false,
            },
        )
    }

    /// Executes an HNSW search and persists it with privacy/redaction controls.
    pub fn execute_and_record_with_options(
        db: &AakiDb,
        query_vector: &[f32],
        k: usize,
        ef_search: Option<usize>,
        metric: Option<MetricKind>,
        at_version: Option<VersionId>,
        options: RecordOptions,
    ) -> Result<RecordedQuery> {
        let out = db.search_hnsw(query_vector, k, ef_search, metric, at_version)?;
        let stored_label = if options.redact_metadata {
            None
        } else {
            options.label
        };

        let record = RecordedQuery {
            query_id: Uuid::new_v4().to_string(),
            timestamp: Utc::now(),
            label: stored_label,
            redacted: options.redact_metadata,
            query_vector: query_vector.to_vec(),
            query_hash: hash_vector(query_vector),
            k,
            ef_search: out.ef_search,
            metric: out.metric,
            index_version: out.version_id,
            hits: out.hits,
            stats: out.stats,
        };
        Self::save(db, &record)?;
        Ok(record)
    }

    /// Persists an already-constructed [`RecordedQuery`] into `redb`, encrypting it
    /// with ChaCha20-Poly1305 when `db` has a `MasterKey` configured.
    pub fn save(db: &AakiDb, record: &RecordedQuery) -> Result<()> {
        let json_bytes = serde_json::to_vec(record)?;
        let stored_bytes = match db.storage().master_key() {
            Some(key) => {
                let ct = key.encrypt(&json_bytes)?;
                let mut buf = Vec::with_capacity(ENCRYPTED_PREFIX.len() + ct.len());
                buf.extend_from_slice(ENCRYPTED_PREFIX);
                buf.extend_from_slice(&ct);
                buf
            }
            None => json_bytes,
        };

        let write_txn = db.storage().redb().begin_write()?;
        {
            let mut table = write_txn.open_table(QUERY_HISTORY_TABLE)?;
            table.insert(record.query_id.as_str(), stored_bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    /// Loads a recorded query by `query_id`, decrypting transparently if encrypted.
    pub fn get(db: &AakiDb, query_id: &str) -> Result<RecordedQuery> {
        Self::ensure_table(db)?;
        let read_txn = db.storage().redb().begin_read()?;
        let table = read_txn.open_table(QUERY_HISTORY_TABLE)?;
        let guard = table
            .get(query_id)?
            .ok_or_else(|| ForensicsError::QueryNotFound(query_id.to_string()))?;
        decode_record(db, guard.value())
    }

    /// Lists all recorded queries sorted chronologically by `timestamp` ascending.
    pub fn list(db: &AakiDb) -> Result<Vec<RecordedQuery>> {
        Self::ensure_table(db)?;
        let read_txn = db.storage().redb().begin_read()?;
        let table = read_txn.open_table(QUERY_HISTORY_TABLE)?;
        let mut records = Vec::new();
        for item in table.iter()? {
            let (_, val_guard) = item?;
            records.push(decode_record(db, val_guard.value())?);
        }
        records.sort_by(|a, b| a.timestamp.cmp(&b.timestamp).then_with(|| a.query_id.cmp(&b.query_id)));
        Ok(records)
    }
}

fn decode_record(db: &AakiDb, raw: &[u8]) -> Result<RecordedQuery> {
    if let Some(ciphertext) = raw.strip_prefix(ENCRYPTED_PREFIX) {
        let key = db.storage().master_key().ok_or_else(|| {
            ForensicsError::Core(aakidb_core::AakiError::Crypto(
                "query log is encrypted at rest; set AAKIDB_MASTER_KEY to decrypt".to_string(),
            ))
        })?;
        let plaintext = key.decrypt(ciphertext)?;
        Ok(serde_json::from_slice(&plaintext)?)
    } else {
        Ok(serde_json::from_slice(raw)?)
    }
}
