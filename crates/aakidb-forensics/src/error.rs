//! Error types for `aakidb-forensics` (zero `.unwrap()` in library code).

use aakidb_core::AakiError;
use thiserror::Error;

/// Result alias for forensics operations.
pub type Result<T> = std::result::Result<T, ForensicsError>;

/// Structured errors for query recording, replay, diffing, auditing, and explanation.
#[derive(Debug, Error)]
pub enum ForensicsError {
    /// Error bubbled up from `aakidb-core`.
    #[error("core error: {0}")]
    Core(#[from] AakiError),

    /// Error from the underlying `redb` query history table.
    #[error("forensics storage error: {0}")]
    Storage(String),

    /// JSON serialization/deserialization error.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// Requested `query_id` does not exist in query history.
    #[error("recorded query not found: '{0}'")]
    QueryNotFound(String),

    /// Invalid input or configuration for a forensics operation.
    #[error("invalid forensics argument: {0}")]
    InvalidArgument(String),
}

impl From<redb::TransactionError> for ForensicsError {
    fn from(err: redb::TransactionError) -> Self {
        Self::Storage(err.to_string())
    }
}

impl From<redb::TableError> for ForensicsError {
    fn from(err: redb::TableError) -> Self {
        Self::Storage(err.to_string())
    }
}

impl From<redb::StorageError> for ForensicsError {
    fn from(err: redb::StorageError) -> Self {
        Self::Storage(err.to_string())
    }
}

impl From<redb::CommitError> for ForensicsError {
    fn from(err: redb::CommitError) -> Self {
        Self::Storage(err.to_string())
    }
}
