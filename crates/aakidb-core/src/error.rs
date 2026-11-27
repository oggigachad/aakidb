//! Error types for `aakidb-core`.
//!
//! All library code avoids `.unwrap()` and returns [`Result<T>`] backed by [`AakiError`].

use thiserror::Error;

use crate::types::VersionId;

/// Result alias for `aakidb-core` operations.
pub type Result<T> = std::result::Result<T, AakiError>;

/// Structured error type for core database, math, MVCC, and persistence operations.
#[derive(Debug, Error)]
pub enum AakiError {
    /// Underlying filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Embedded `redb` storage engine error.
    #[error("storage error: {0}")]
    Storage(String),

    /// JSON serialization or deserialization error.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// Vector dimensions do not match the expected dimensionality.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    /// An empty vector (0 dimensions) was supplied.
    #[error("vector must have at least one dimension")]
    EmptyVector,

    /// A vector contained a non-finite floating-point value (`NaN` or `±Inf`).
    #[error("vector contains non-finite value {value} at index {index}")]
    InvalidVectorValue { index: usize, value: f32 },

    /// Unknown or unsupported distance metric identifier.
    #[error("invalid distance metric: '{0}' (expected 'cosine', 'l2', or 'dot')")]
    InvalidMetric(String),

    /// Requested document does not exist (or is not active at the target version).
    #[error("document not found: '{0}'")]
    DocumentNotFound(String),

    /// Requested historical version exceeds the latest committed version.
    #[error("version {requested} does not exist (latest committed version is {latest})")]
    VersionNotFound {
        requested: VersionId,
        latest: VersionId,
    },

    /// On-disk payload or metadata integrity check failed.
    #[error("corrupt storage data: {0}")]
    CorruptData(String),

    /// Encryption, decryption, or key-loading failure.
    #[error("crypto error: {0}")]
    Crypto(String),

    /// Input exceeded configured security or DoS guardrails.
    #[error("security limit exceeded: {0}")]
    LimitExceeded(String),
}

impl From<redb::DatabaseError> for AakiError {
    fn from(err: redb::DatabaseError) -> Self {
        Self::Storage(err.to_string())
    }
}

impl From<redb::TransactionError> for AakiError {
    fn from(err: redb::TransactionError) -> Self {
        Self::Storage(err.to_string())
    }
}

impl From<redb::TableError> for AakiError {
    fn from(err: redb::TableError) -> Self {
        Self::Storage(err.to_string())
    }
}

impl From<redb::StorageError> for AakiError {
    fn from(err: redb::StorageError) -> Self {
        Self::Storage(err.to_string())
    }
}

impl From<redb::CommitError> for AakiError {
    fn from(err: redb::CommitError) -> Self {
        Self::Storage(err.to_string())
    }
}
