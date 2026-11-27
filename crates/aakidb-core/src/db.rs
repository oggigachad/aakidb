//! High-level [`AakiDb`] facade uniting MVCC versioning, embedding fingerprinting,
//! pure-Rust `redb` persistence, optional AEAD encryption, exact search, and MVCC HNSW.

use std::path::Path;

use chrono::Utc;
use serde_json::Value;

use crate::crypto::MasterKey;
use crate::distance::MetricKind;
use crate::error::{AakiError, Result};
use crate::exact::{exact_search, ExactSearchOutput};
use crate::hnsw::{HnswConfig, HnswIndex, HnswSearchOutput};
use crate::mvcc::{IntegrityReport, VersionLogEntry, GENESIS_HASH};
use crate::storage::{DbMetaState, StorageEngine};
use crate::types::{
    validate_vector, EmbeddingFingerprint, FingerprintMismatch, InternalId, MutationOp,
    MutationReceipt, VectorRecord, VersionId,
};

/// Upper bound on vector dimensions to guard against memory exhaustion DoS.
pub const MAX_VECTOR_DIMENSIONS: usize = 65_536;
/// Upper bound on requested top-K results.
pub const MAX_TOP_K: usize = 10_000;
/// Upper bound on HNSW `ef_search` beam width.
pub const MAX_EF_SEARCH: usize = 4_096;

/// Main entry point for opening, mutating, verifying, and querying an aakiDB instance.
pub struct AakiDb {
    storage: StorageEngine,
    hnsw: HnswIndex,
}

impl AakiDb {
    /// Opens an existing database directory or initializes a new one with [`MetricKind::Cosine`].
    ///
    /// Automatically loads an at-rest AEAD key from `AAKIDB_MASTER_KEY` if set.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_config(path, HnswConfig::default())
    }

    /// Opens or initializes a database directory with the specified default [`MetricKind`].
    pub fn open_with_metric(path: impl AsRef<Path>, default_metric: MetricKind) -> Result<Self> {
        let config = HnswConfig {
            metric: default_metric,
            ..HnswConfig::default()
        };
        Self::open_with_config(path, config)
    }

    /// Opens or initializes a database directory with custom [`HnswConfig`] parameters.
    pub fn open_with_config(path: impl AsRef<Path>, config: HnswConfig) -> Result<Self> {
        let master_key = MasterKey::from_env()?;
        Self::open_with_config_and_key(path, config, master_key)
    }

    /// Opens or initializes a database with an explicit at-rest [`MasterKey`].
    pub fn open_with_config_and_key(
        path: impl AsRef<Path>,
        mut config: HnswConfig,
        master_key: Option<MasterKey>,
    ) -> Result<Self> {
        let storage = StorageEngine::open(path, config.metric, master_key)?;
        let meta = storage.read_meta()?;
        config.metric = meta.default_metric;

        let all_records = storage.load_records(None)?;
        let hnsw = HnswIndex::rebuild_from_records(config, all_records)?;

        Ok(Self { storage, hnsw })
    }

    /// Returns the database root directory.
    pub fn path(&self) -> &Path {
        self.storage.dir()
    }

    /// Exposes the underlying [`StorageEngine`] for forensics and index persistence.
    pub fn storage(&self) -> &StorageEngine {
        &self.storage
    }

    /// Exposes the in-memory MVCC-versioned [`HnswIndex`].
    pub fn hnsw(&self) -> &HnswIndex {
        &self.hnsw
    }

    /// Returns the persistent database metadata snapshot.
    pub fn meta(&self) -> Result<DbMetaState> {
        self.storage.read_meta()
    }

    /// Returns the latest committed [`VersionId`].
    pub fn current_version(&self) -> Result<VersionId> {
        Ok(self.storage.read_meta()?.current_version)
    }

    /// Verifies the tamper-evident SHA-256 MVCC audit chain and all BLAKE3 vector payloads.
    pub fn verify_integrity(&self) -> Result<IntegrityReport> {
        self.storage.verify_integrity()
    }

    /// Inserts a new document or updates an existing `doc_id`, advancing the MVCC version by 1.
    pub fn upsert(
        &mut self,
        doc_id: impl Into<String>,
        vector: Vec<f32>,
        model_name: impl Into<String>,
        model_version: impl Into<String>,
        metadata: Value,
    ) -> Result<MutationReceipt> {
        if vector.len() > MAX_VECTOR_DIMENSIONS {
            return Err(AakiError::LimitExceeded(format!(
                "vector dimensions {} exceed maximum {}",
                vector.len(),
                MAX_VECTOR_DIMENSIONS
            )));
        }

        let doc_id = doc_id.into();
        let model_name = model_name.into();
        let model_version = model_version.into();

        let fingerprint = EmbeddingFingerprint::compute(model_name, model_version, &vector)?;
        let meta = self.storage.read_meta()?;

        let expected_model = meta
            .active_model_name
            .as_deref()
            .zip(meta.active_model_version.as_deref());
        let mismatches = fingerprint.check_compatibility(meta.expected_dimensions, expected_model);

        let mut warnings = Vec::new();
        for mismatch in mismatches {
            match mismatch {
                FingerprintMismatch::DimensionMismatch { expected, actual } => {
                    return Err(AakiError::DimensionMismatch { expected, actual });
                }
                other => warnings.push(other),
            }
        }

        let fp_for_log = fingerprint.clone();
        let doc_for_log = doc_id.clone();

        let (version_id, internal_id, previous_internal_id) = self.storage.commit_upsert(
            &doc_id,
            &vector,
            fingerprint.clone(),
            metadata,
            move |ver, new_id, prev_id| VersionLogEntry {
                version_id: ver,
                timestamp: Utc::now(),
                op: if prev_id.is_some() {
                    MutationOp::Update
                } else {
                    MutationOp::Insert
                },
                doc_id: doc_for_log,
                internal_id: new_id,
                previous_internal_id: prev_id,
                model_name: Some(fp_for_log.model_name),
                model_version: Some(fp_for_log.model_version),
                dimensions: Some(fp_for_log.dimensions),
                vector_hash: Some(fp_for_log.vector_hash),
                prev_hash: GENESIS_HASH.to_string(),
                entry_hash: String::new(),
            },
        )?;

        if let Some(prev_id) = previous_internal_id {
            self.hnsw.mark_deleted(prev_id, version_id);
        }
        self.hnsw
            .insert_node(internal_id, doc_id.clone(), vector, version_id, None)?;

        let op = if previous_internal_id.is_some() {
            MutationOp::Update
        } else {
            MutationOp::Insert
        };

        Ok(MutationReceipt {
            version_id,
            op,
            doc_id,
            internal_id,
            previous_internal_id,
            fingerprint: Some(fingerprint),
            warnings,
        })
    }

    /// Logically deletes (tombstones) `doc_id` at a new MVCC version.
    pub fn delete(&mut self, doc_id: &str) -> Result<MutationReceipt> {
        let doc_for_log = doc_id.to_string();
        let (version_id, tombstoned_id) =
            self.storage
                .commit_delete(doc_id, move |ver, internal_id| VersionLogEntry {
                    version_id: ver,
                    timestamp: Utc::now(),
                    op: MutationOp::Delete,
                    doc_id: doc_for_log,
                    internal_id,
                    previous_internal_id: None,
                    model_name: None,
                    model_version: None,
                    dimensions: None,
                    vector_hash: None,
                    prev_hash: GENESIS_HASH.to_string(),
                    entry_hash: String::new(),
                })?;

        self.hnsw.mark_deleted(tombstoned_id, version_id);

        Ok(MutationReceipt {
            version_id,
            op: MutationOp::Delete,
            doc_id: doc_id.to_string(),
            internal_id: tombstoned_id,
            previous_internal_id: None,
            fingerprint: None,
            warnings: Vec::new(),
        })
    }

    /// Retrieves a document as it existed at `at_version` (defaults to the latest version).
    pub fn get_doc(
        &self,
        doc_id: &str,
        at_version: Option<VersionId>,
    ) -> Result<Option<VectorRecord>> {
        let version = self.resolve_version(at_version)?;
        let visible = self.storage.load_records(Some(version))?;
        Ok(visible.into_iter().find(|r| r.doc_id == doc_id))
    }

    /// Retrieves a specific immutable record by `internal_id`.
    pub fn get_record(&self, internal_id: InternalId) -> Result<Option<VectorRecord>> {
        self.storage.get_record(internal_id)
    }

    /// Lists all records visible at `at_version`.
    pub fn list_visible_records(&self, at_version: VersionId) -> Result<Vec<VectorRecord>> {
        let version = self.resolve_version(Some(at_version))?;
        self.storage.load_records(Some(version))
    }

    /// Lists all historical and active records across all versions.
    pub fn list_all_records(&self) -> Result<Vec<VectorRecord>> {
        self.storage.load_records(None)
    }

    /// Returns the full MVCC version audit log.
    pub fn version_history(&self) -> Result<Vec<VersionLogEntry>> {
        self.storage.version_history()
    }

    /// Executes an exact brute-force top-K search at `at_version` (defaults to latest version).
    pub fn search_exact(
        &self,
        query: &[f32],
        k: usize,
        metric: Option<MetricKind>,
        at_version: Option<VersionId>,
    ) -> Result<ExactSearchOutput> {
        validate_search_bounds(query, k, None)?;
        let meta = self.storage.read_meta()?;
        self.validate_query_dimensions(query, meta.expected_dimensions)?;

        let version_id = self.resolve_version_against(at_version, meta.current_version)?;
        let metric_kind = metric.unwrap_or(meta.default_metric);
        let visible_records = self.storage.load_records(Some(version_id))?;
        let (hits, stats) = exact_search(query, &visible_records, k, &metric_kind, version_id)?;

        Ok(ExactSearchOutput {
            version_id,
            metric: metric_kind,
            hits,
            stats,
        })
    }

    /// Executes an MVCC-filtered HNSW approximate nearest-neighbor search at `at_version`.
    pub fn search_hnsw(
        &self,
        query: &[f32],
        k: usize,
        ef_search: Option<usize>,
        metric: Option<MetricKind>,
        at_version: Option<VersionId>,
    ) -> Result<HnswSearchOutput> {
        validate_search_bounds(query, k, ef_search)?;
        let meta = self.storage.read_meta()?;
        self.validate_query_dimensions(query, meta.expected_dimensions)?;

        let version_id = self.resolve_version_against(at_version, meta.current_version)?;
        let metric_kind = metric.unwrap_or(meta.default_metric);
        self.hnsw
            .search(query, k, ef_search, Some(metric_kind), version_id)
    }

    fn validate_query_dimensions(&self, query: &[f32], expected: Option<usize>) -> Result<()> {
        if let Some(expected) = expected {
            if query.len() != expected {
                return Err(AakiError::DimensionMismatch {
                    expected,
                    actual: query.len(),
                });
            }
        }
        Ok(())
    }

    fn resolve_version(&self, at_version: Option<VersionId>) -> Result<VersionId> {
        let latest = self.current_version()?;
        self.resolve_version_against(at_version, latest)
    }

    fn resolve_version_against(
        &self,
        at_version: Option<VersionId>,
        latest: VersionId,
    ) -> Result<VersionId> {
        match at_version {
            Some(v) if v > latest => Err(AakiError::VersionNotFound {
                requested: v,
                latest,
            }),
            Some(v) => Ok(v),
            None => Ok(latest),
        }
    }
}

fn validate_search_bounds(query: &[f32], k: usize, ef_search: Option<usize>) -> Result<()> {
    validate_vector(query)?;
    if query.len() > MAX_VECTOR_DIMENSIONS {
        return Err(AakiError::LimitExceeded(format!(
            "query dimensions {} exceed maximum {}",
            query.len(),
            MAX_VECTOR_DIMENSIONS
        )));
    }
    if k > MAX_TOP_K {
        return Err(AakiError::LimitExceeded(format!(
            "requested k={k} exceeds maximum {MAX_TOP_K}"
        )));
    }
    if let Some(ef) = ef_search {
        if ef > MAX_EF_SEARCH {
            return Err(AakiError::LimitExceeded(format!(
                "requested ef_search={ef} exceeds maximum {MAX_EF_SEARCH}"
            )));
        }
    }
    Ok(())
}
