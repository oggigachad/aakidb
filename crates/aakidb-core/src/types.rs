//! Core data types for aakiDB: version identifiers, embedding fingerprints,
//! versioned vector records, search hits, and mutation receipts.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{AakiError, Result};
use crate::mvcc::is_visible_at;

/// Monotonically increasing MVCC version identifier.
///
/// Version `0` represents an empty, freshly initialized database.
/// Each committed mutation (insert, update, delete) advances the version by `1`.
pub type VersionId = u64;

/// Unique, monotonically assigned internal identifier for a specific versioned
/// vector record (immutable once written).
pub type InternalId = u64;

/// Deterministic provenance and content fingerprint attached to every stored vector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingFingerprint {
    /// Name of the embedding model that produced this vector (e.g., `text-embedding-3-small`).
    pub model_name: String,
    /// Version tag of the embedding model (e.g., `v1`, `2024-01`).
    pub model_version: String,
    /// Vector dimensionality (`vector.len()`).
    pub dimensions: usize,
    /// Deterministic BLAKE3 hex digest of the canonical little-endian `f32` vector bytes.
    pub vector_hash: String,
}

impl EmbeddingFingerprint {
    /// Validates `vector` and computes its deterministic [`EmbeddingFingerprint`].
    pub fn compute(
        model_name: impl Into<String>,
        model_version: impl Into<String>,
        vector: &[f32],
    ) -> Result<Self> {
        validate_vector(vector)?;
        Ok(Self {
            model_name: model_name.into(),
            model_version: model_version.into(),
            dimensions: vector.len(),
            vector_hash: hash_vector(vector),
        })
    }

    /// Checks this fingerprint against expected database dimensions and active model metadata.
    ///
    /// Returns all detected mismatches (empty if fully compatible).
    pub fn check_compatibility(
        &self,
        expected_dimensions: Option<usize>,
        expected_model: Option<(&str, &str)>,
    ) -> Vec<FingerprintMismatch> {
        let mut mismatches = Vec::new();

        if let Some(expected) = expected_dimensions {
            if self.dimensions != expected {
                mismatches.push(FingerprintMismatch::DimensionMismatch {
                    expected,
                    actual: self.dimensions,
                });
            }
        }

        if let Some((exp_name, exp_ver)) = expected_model {
            if self.model_name != exp_name {
                mismatches.push(FingerprintMismatch::ModelNameMismatch {
                    expected: exp_name.to_string(),
                    actual: self.model_name.clone(),
                });
            } else if self.model_version != exp_ver {
                mismatches.push(FingerprintMismatch::ModelVersionMismatch {
                    model_name: self.model_name.clone(),
                    expected: exp_ver.to_string(),
                    actual: self.model_version.clone(),
                });
            }
        }

        mismatches
    }
}

/// Describes a detected embedding provenance or dimensionality mismatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FingerprintMismatch {
    /// Vector length does not match the database's established dimensionality.
    DimensionMismatch { expected: usize, actual: usize },
    /// Embedding model name differs from the database's active model.
    ModelNameMismatch { expected: String, actual: String },
    /// Embedding model version differs from the database's active model version.
    ModelVersionMismatch {
        model_name: String,
        expected: String,
        actual: String,
    },
}

/// Validates that a vector is non-empty and contains only finite `f32` values.
pub fn validate_vector(vector: &[f32]) -> Result<()> {
    if vector.is_empty() {
        return Err(AakiError::EmptyVector);
    }
    for (index, &value) in vector.iter().enumerate() {
        if !value.is_finite() {
            return Err(AakiError::InvalidVectorValue { index, value });
        }
    }
    Ok(())
}

/// Computes a deterministic, cross-platform BLAKE3 hex digest for a slice of `f32` values.
///
/// Canonicalizes `-0.0` to `+0.0` so signed zeros produce identical fingerprints.
pub fn hash_vector(vector: &[f32]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(vector.len() as u64).to_le_bytes());
    for &v in vector {
        let canonical = if v == 0.0 { 0.0f32 } else { v };
        hasher.update(&canonical.to_le_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

/// An MVCC-versioned vector record stored in aakiDB.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorRecord {
    /// Unique internal record ID (never reused across updates).
    pub internal_id: InternalId,
    /// User-supplied logical document identifier.
    pub doc_id: String,
    /// Raw embedding vector.
    pub vector: Vec<f32>,
    /// Deterministic embedding fingerprint and model provenance.
    pub fingerprint: EmbeddingFingerprint,
    /// Arbitrary JSON metadata associated with the document/chunk.
    pub metadata: Value,
    /// Version at which this record became visible.
    pub created_version: VersionId,
    /// Version at which this record was superseded or deleted (`None` if currently active).
    pub deleted_version: Option<VersionId>,
}

impl VectorRecord {
    /// Returns `true` if this record is visible at the given MVCC snapshot `version`.
    #[inline]
    pub fn is_visible_at(&self, version: VersionId) -> bool {
        is_visible_at(self.created_version, self.deleted_version, version)
    }
}

/// A single ranked search result returned by exact or approximate search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Logical document identifier.
    pub doc_id: String,
    /// Internal versioned record identifier that matched at the queried snapshot.
    pub internal_id: InternalId,
    /// Computed distance according to the query's [`crate::distance::DistanceMetric`] (lower is closer).
    pub distance: f32,
    /// 1-based rank position (`1` = closest match).
    pub rank: usize,
}

/// Kind of mutation committed at a [`VersionId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MutationOp {
    /// A brand-new `doc_id` was inserted.
    Insert,
    /// An existing `doc_id` was replaced with a new versioned record.
    Update,
    /// An existing `doc_id` was logically deleted (tombstoned).
    Delete,
}

/// Receipt returned to callers after committing a mutation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationReceipt {
    /// Newly allocated MVCC version for this mutation.
    pub version_id: VersionId,
    /// Operation performed.
    pub op: MutationOp,
    /// Logical document identifier affected.
    pub doc_id: String,
    /// Internal record ID created (or tombstoned, for `Delete`).
    pub internal_id: InternalId,
    /// Previous active internal record ID superseded by an `Update`.
    pub previous_internal_id: Option<InternalId>,
    /// Computed embedding fingerprint (present for `Insert` and `Update`).
    pub fingerprint: Option<EmbeddingFingerprint>,
    /// Non-fatal provenance warnings (e.g., model name or model version drift).
    pub warnings: Vec<FingerprintMismatch>,
}
