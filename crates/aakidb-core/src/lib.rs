#![forbid(unsafe_code)]
//! `aakidb-core`: Foundation engine for aakiDB — a forensic, time-traveling vector database.
//!
//! Provides:
//! - Portable, pure-Rust SIMD distance metrics ([`distance`])
//! - Deterministic embedding provenance & fingerprinting ([`types::EmbeddingFingerprint`])
//! - Pure-Rust ChaCha20-Poly1305 AEAD encryption at rest with zeroized keys ([`crypto`])
//! - MVCC snapshot versioning and SHA-256 tamper-evident audit logs ([`mvcc`])
//! - Exact brute-force k-NN search over historical snapshots ([`exact`])
//! - MVCC-versioned HNSW graph index with traversal instrumentation ([`hnsw`])
//! - Crash-safe `redb` + append-only binary vector persistence ([`storage`], [`db::AakiDb`])

pub mod crypto;
pub mod db;
pub mod distance;
pub mod error;
pub mod exact;
pub mod hnsw;
pub mod mvcc;
pub mod storage;
pub mod types;

pub use crypto::{MasterKey, MASTER_KEY_ENV};
pub use db::{AakiDb, MAX_EF_SEARCH, MAX_TOP_K, MAX_VECTOR_DIMENSIONS};
pub use distance::{DistanceMetric, MetricKind};
pub use error::{AakiError, Result};
pub use exact::{exact_search, ExactSearchOutput, ExactSearchStats};
pub use hnsw::{HnswConfig, HnswIndex, HnswSearchOutput, TraversalStats};
pub use mvcc::{is_visible_at, IntegrityReport, VersionLogEntry, GENESIS_HASH};
pub use storage::{DbMetaState, StorageEngine};
pub use types::{
    hash_vector, validate_vector, EmbeddingFingerprint, FingerprintMismatch, InternalId,
    MutationOp, MutationReceipt, SearchHit, VectorRecord, VersionId,
};
