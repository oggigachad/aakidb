//! Multi-Version Concurrency Control (MVCC) visibility rules, tamper-evident
//! SHA-256 hash-chained version audit log, and integrity verification.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::types::{InternalId, MutationOp, VersionId};

/// Genesis `prev_hash` for version 1 of the tamper-evident audit chain.
pub const GENESIS_HASH: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

/// Evaluates MVCC snapshot visibility for a record with `[created_version, deleted_version)`.
#[inline]
pub fn is_visible_at(
    created_version: VersionId,
    deleted_version: Option<VersionId>,
    at_version: VersionId,
) -> bool {
    created_version <= at_version && deleted_version.map_or(true, |del| del > at_version)
}

/// Immutable, SHA-256 hash-chained audit log entry recorded for every committed MVCC version.
///
/// Each entry commits `entry_hash = SHA-256(prev_hash || canonical_payload)`. Any manual
/// alteration of a historical entry or vector payload on disk breaks the chain and is
/// immediately detected by `AakiDb::verify_integrity()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionLogEntry {
    /// Committed version number (`>= 1`).
    pub version_id: VersionId,
    /// UTC timestamp when the mutation was committed.
    pub timestamp: DateTime<Utc>,
    /// Mutation operation (`Insert`, `Update`, or `Delete`).
    pub op: MutationOp,
    /// Logical document identifier affected by this mutation.
    pub doc_id: String,
    /// Internal record ID created (or tombstoned, for `Delete`).
    pub internal_id: InternalId,
    /// Previous internal record ID superseded by an `Update`.
    pub previous_internal_id: Option<InternalId>,
    /// Embedding model name (present for `Insert` and `Update`).
    pub model_name: Option<String>,
    /// Embedding model version (present for `Insert` and `Update`).
    pub model_version: Option<String>,
    /// Vector dimensionality (present for `Insert` and `Update`).
    pub dimensions: Option<usize>,
    /// Vector BLAKE3 fingerprint hash (present for `Insert` and `Update`).
    pub vector_hash: Option<String>,
    /// SHA-256 hex digest of the preceding version log entry (`GENESIS_HASH` for v1).
    #[serde(default = "default_genesis")]
    pub prev_hash: String,
    /// SHA-256 hex digest committing `prev_hash` and all fields of this entry.
    #[serde(default)]
    pub entry_hash: String,
}

fn default_genesis() -> String {
    GENESIS_HASH.to_string()
}

impl VersionLogEntry {
    /// Computes the deterministic SHA-256 hash of `prev_hash` + all canonical fields.
    pub fn compute_hash(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.prev_hash.as_bytes());
        hasher.update(b"|");
        hasher.update(self.version_id.to_le_bytes());
        hasher.update(b"|");
        hasher.update(self.timestamp.to_rfc3339().as_bytes());
        hasher.update(b"|");
        hasher.update(format!("{:?}", self.op).as_bytes());
        hasher.update(b"|");
        hasher.update(self.doc_id.as_bytes());
        hasher.update(b"|");
        hasher.update(self.internal_id.to_le_bytes());
        hasher.update(b"|");
        if let Some(prev) = self.previous_internal_id {
            hasher.update(prev.to_le_bytes());
        }
        hasher.update(b"|");
        if let Some(ref m) = self.model_name {
            hasher.update(m.as_bytes());
        }
        hasher.update(b"|");
        if let Some(ref mv) = self.model_version {
            hasher.update(mv.as_bytes());
        }
        hasher.update(b"|");
        if let Some(d) = self.dimensions {
            hasher.update((d as u64).to_le_bytes());
        }
        hasher.update(b"|");
        if let Some(ref vh) = self.vector_hash {
            hasher.update(vh.as_bytes());
        }
        hex::encode(hasher.finalize())
    }

    /// Populates `prev_hash` and seals `entry_hash`.
    pub fn seal(mut self, prev_hash: String) -> Self {
        self.prev_hash = prev_hash;
        self.entry_hash = self.compute_hash();
        self
    }
}

/// Result of verifying the tamper-evident SHA-256 MVCC audit chain and vector payloads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegrityReport {
    /// `true` iff every MVCC log link and every stored vector BLAKE3 hash verified cleanly.
    pub valid: bool,
    /// Number of MVCC version log entries verified.
    pub versions_checked: usize,
    /// Number of stored vector records verified against their BLAKE3 fingerprints.
    pub records_checked: usize,
    /// Head SHA-256 hash of the audit chain (`GENESIS_HASH` if empty).
    pub chain_head_hash: String,
    /// List of tampering or corruption violations detected (empty when `valid == true`).
    pub violations: Vec<String>,
}
