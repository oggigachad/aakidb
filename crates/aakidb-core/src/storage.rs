//! Pure-Rust persistence layer backed by `redb` + append-only binary vector storage
//! with optional ChaCha20-Poly1305 AEAD encryption at rest and SHA-256 tamper-evident
//! MVCC version hash chaining.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use redb::{Database, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::crypto::MasterKey;
use crate::distance::MetricKind;
use crate::error::{AakiError, Result};
use crate::mvcc::{is_visible_at, IntegrityReport, VersionLogEntry, GENESIS_HASH};
use crate::types::{hash_vector, EmbeddingFingerprint, InternalId, VectorRecord, VersionId};

const REDB_FILE_NAME: &str = "aakidb.redb";
const VECTORS_FILE_NAME: &str = "vectors.bin";
const META_STATE_KEY: &str = "db_state";

const META_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("meta");
const RECORDS_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("records");
const DOC_ACTIVE_TABLE: TableDefinition<&str, u64> = TableDefinition::new("doc_active");
const VERSION_LOG_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("version_log");

/// Persistent database-level metadata stored in `META_TABLE`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbMetaState {
    /// Latest committed MVCC version (`0` when empty).
    pub current_version: VersionId,
    /// Next internal record ID to allocate (`1`-based).
    pub next_internal_id: InternalId,
    /// Expected vector dimensionality (established on first insert).
    pub expected_dimensions: Option<usize>,
    /// Active embedding model name (established on first insert).
    pub active_model_name: Option<String>,
    /// Active embedding model version (established on first insert).
    pub active_model_version: Option<String>,
    /// Default distance metric for searches.
    pub default_metric: MetricKind,
    /// Head SHA-256 hash of the tamper-evident MVCC audit chain.
    #[serde(default = "default_genesis")]
    pub chain_head_hash: String,
    /// Whether this database has at-rest AEAD encryption enabled.
    #[serde(default)]
    pub encryption_enabled: bool,
}

fn default_genesis() -> String {
    GENESIS_HASH.to_string()
}

impl Default for DbMetaState {
    fn default() -> Self {
        Self {
            current_version: 0,
            next_internal_id: 1,
            expected_dimensions: None,
            active_model_name: None,
            active_model_version: None,
            default_metric: MetricKind::Cosine,
            chain_head_hash: GENESIS_HASH.to_string(),
            encryption_enabled: false,
        }
    }
}

/// On-disk record header stored in `RECORDS_TABLE` pointing into `vectors.bin`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct StoredRecordMeta {
    pub internal_id: InternalId,
    pub doc_id: String,
    pub fingerprint: EmbeddingFingerprint,
    pub metadata: Value,
    pub created_version: VersionId,
    pub deleted_version: Option<VersionId>,
    /// Byte offset in `vectors.bin`.
    pub vector_offset: u64,
    /// Number of `f32` elements stored at `vector_offset`.
    pub vector_len: u32,
    /// Byte length stored on disk (equals `vector_len * 4` when unencrypted,
    /// or `12 + vector_len * 4 + 16` when AEAD-encrypted).
    #[serde(default)]
    pub payload_byte_len: u32,
    /// Whether this payload is encrypted with ChaCha20-Poly1305.
    #[serde(default)]
    pub encrypted: bool,
}

/// Pure-Rust storage engine managing `aakidb.redb` and `vectors.bin`.
pub struct StorageEngine {
    dir: PathBuf,
    db: Database,
    vectors_path: PathBuf,
    master_key: Option<MasterKey>,
}

impl StorageEngine {
    /// Opens or creates an aakiDB storage directory with optional at-rest [`MasterKey`].
    pub fn open(
        dir: impl AsRef<Path>,
        default_metric: MetricKind,
        master_key: Option<MasterKey>,
    ) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;

        let db_path = dir.join(REDB_FILE_NAME);
        let vectors_path = dir.join(VECTORS_FILE_NAME);

        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&vectors_path)?;

        let db = Database::create(&db_path)?;

        let write_txn = db.begin_write()?;
        {
            let mut meta_table = write_txn.open_table(META_TABLE)?;
            if meta_table.get(META_STATE_KEY)?.is_none() {
                let initial = DbMetaState {
                    default_metric,
                    encryption_enabled: master_key.is_some(),
                    ..DbMetaState::default()
                };
                let bytes = serde_json::to_vec(&initial)?;
                meta_table.insert(META_STATE_KEY, bytes.as_slice())?;
            }
            let _ = write_txn.open_table(RECORDS_TABLE)?;
            let _ = write_txn.open_table(DOC_ACTIVE_TABLE)?;
            let _ = write_txn.open_table(VERSION_LOG_TABLE)?;
        }
        write_txn.commit()?;

        Ok(Self {
            dir,
            db,
            vectors_path,
            master_key,
        })
    }

    /// Returns the root directory of this database.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Exposes the underlying `redb::Database` handle for sibling crates (e.g. `aakidb-forensics`).
    pub fn redb(&self) -> &Database {
        &self.db
    }

    /// Exposes the active at-rest [`MasterKey`], if configured.
    pub fn master_key(&self) -> Option<&MasterKey> {
        self.master_key.as_ref()
    }

    /// Reads the current [`DbMetaState`].
    pub fn read_meta(&self) -> Result<DbMetaState> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(META_TABLE)?;
        let guard = table
            .get(META_STATE_KEY)?
            .ok_or_else(|| AakiError::CorruptData("missing db_state metadata".to_string()))?;
        let state: DbMetaState = serde_json::from_slice(guard.value())?;
        Ok(state)
    }

    /// Appends a raw (or AEAD-encrypted) `f32` vector to `vectors.bin`.
    /// Returns `(byte_offset, vector_len, payload_byte_len, encrypted)`.
    pub(crate) fn append_vector(&self, vector: &[f32]) -> Result<(u64, u32, u32, bool)> {
        let mut raw_bytes = Vec::with_capacity(vector.len() * 4);
        for &v in vector {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let (payload, encrypted) = match &self.master_key {
            Some(key) => (key.encrypt(&raw_bytes)?, true),
            None => (raw_bytes, false),
        };

        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&self.vectors_path)?;

        let offset = file.seek(SeekFrom::End(0))?;
        file.write_all(&payload)?;
        file.sync_data()?;

        let len = u32::try_from(vector.len())
            .map_err(|_| AakiError::CorruptData("vector length exceeds u32::MAX".to_string()))?;
        let payload_byte_len = u32::try_from(payload.len())
            .map_err(|_| AakiError::CorruptData("payload length exceeds u32::MAX".to_string()))?;
        Ok((offset, len, payload_byte_len, encrypted))
    }

    /// Reads and optionally decrypts a single vector payload from `vectors.bin`.
    fn read_vector_from_file(
        &self,
        file: &mut File,
        meta: &StoredRecordMeta,
    ) -> Result<Vec<f32>> {
        let byte_len = if meta.payload_byte_len > 0 {
            meta.payload_byte_len as usize
        } else {
            (meta.vector_len as usize) * 4
        };

        file.seek(SeekFrom::Start(meta.vector_offset))?;
        let mut buf = vec![0u8; byte_len];
        file.read_exact(&mut buf)?;

        let plaintext = if meta.encrypted {
            let key = self.master_key.as_ref().ok_or_else(|| {
                AakiError::Crypto(
                    "record is encrypted at rest; set AAKIDB_MASTER_KEY to decrypt".to_string(),
                )
            })?;
            key.decrypt(&buf)?
        } else {
            buf
        };

        if plaintext.len() != (meta.vector_len as usize) * 4 {
            return Err(AakiError::CorruptData(format!(
                "decrypted vector byte length {} does not match expected {} floats",
                plaintext.len(),
                meta.vector_len
            )));
        }

        let mut vec = Vec::with_capacity(meta.vector_len as usize);
        for chunk in plaintext.chunks_exact(4) {
            let bytes: [u8; 4] = [chunk[0], chunk[1], chunk[2], chunk[3]];
            vec.push(f32::from_le_bytes(bytes));
        }
        Ok(vec)
    }

    /// Atomically commits an upsert and appends a SHA-256 hash-chained `VersionLogEntry`.
    pub(crate) fn commit_upsert(
        &self,
        doc_id: &str,
        vector: &[f32],
        fingerprint: EmbeddingFingerprint,
        metadata: Value,
        log_builder: impl FnOnce(VersionId, InternalId, Option<InternalId>) -> VersionLogEntry,
    ) -> Result<(VersionId, InternalId, Option<InternalId>)> {
        let (vector_offset, vector_len, payload_byte_len, encrypted) =
            self.append_vector(vector)?;

        let write_txn = self.db.begin_write()?;
        let (new_version, new_internal_id, prev_internal_id) = {
            let mut meta_table = write_txn.open_table(META_TABLE)?;
            let mut records_table = write_txn.open_table(RECORDS_TABLE)?;
            let mut active_table = write_txn.open_table(DOC_ACTIVE_TABLE)?;
            let mut log_table = write_txn.open_table(VERSION_LOG_TABLE)?;

            let mut state: DbMetaState = {
                let guard = meta_table
                    .get(META_STATE_KEY)?
                    .ok_or_else(|| AakiError::CorruptData("missing db_state".to_string()))?;
                serde_json::from_slice(guard.value())?
            };

            let new_version = state.current_version + 1;
            let new_internal_id = state.next_internal_id;
            state.current_version = new_version;
            state.next_internal_id += 1;

            if state.expected_dimensions.is_none() {
                state.expected_dimensions = Some(fingerprint.dimensions);
            }
            if state.active_model_name.is_none() {
                state.active_model_name = Some(fingerprint.model_name.clone());
                state.active_model_version = Some(fingerprint.model_version.clone());
            }

            let prev_internal_id = active_table.get(doc_id)?.map(|g| g.value());
            if let Some(prev_id) = prev_internal_id {
                let mut prev_meta: StoredRecordMeta = {
                    let guard = records_table.get(prev_id)?.ok_or_else(|| {
                        AakiError::CorruptData(format!(
                            "active doc '{doc_id}' points to missing internal_id {prev_id}"
                        ))
                    })?;
                    serde_json::from_slice(guard.value())?
                };
                prev_meta.deleted_version = Some(new_version);
                let prev_bytes = serde_json::to_vec(&prev_meta)?;
                records_table.insert(prev_id, prev_bytes.as_slice())?;
            }

            let record_meta = StoredRecordMeta {
                internal_id: new_internal_id,
                doc_id: doc_id.to_string(),
                fingerprint,
                metadata,
                created_version: new_version,
                deleted_version: None,
                vector_offset,
                vector_len,
                payload_byte_len,
                encrypted,
            };
            let record_bytes = serde_json::to_vec(&record_meta)?;
            records_table.insert(new_internal_id, record_bytes.as_slice())?;
            active_table.insert(doc_id, new_internal_id)?;

            // Seal SHA-256 tamper-evident hash chain link.
            let log_entry = log_builder(new_version, new_internal_id, prev_internal_id)
                .seal(state.chain_head_hash.clone());
            state.chain_head_hash = log_entry.entry_hash.clone();

            let log_bytes = serde_json::to_vec(&log_entry)?;
            log_table.insert(new_version, log_bytes.as_slice())?;

            let state_bytes = serde_json::to_vec(&state)?;
            meta_table.insert(META_STATE_KEY, state_bytes.as_slice())?;

            (new_version, new_internal_id, prev_internal_id)
        };
        write_txn.commit()?;

        Ok((new_version, new_internal_id, prev_internal_id))
    }

    /// Atomically tombstones an active document and seals its SHA-256 hash-chained log entry.
    pub(crate) fn commit_delete(
        &self,
        doc_id: &str,
        log_builder: impl FnOnce(VersionId, InternalId) -> VersionLogEntry,
    ) -> Result<(VersionId, InternalId)> {
        let write_txn = self.db.begin_write()?;
        let (new_version, tombstoned_id) = {
            let mut meta_table = write_txn.open_table(META_TABLE)?;
            let mut records_table = write_txn.open_table(RECORDS_TABLE)?;
            let mut active_table = write_txn.open_table(DOC_ACTIVE_TABLE)?;
            let mut log_table = write_txn.open_table(VERSION_LOG_TABLE)?;

            let active_id = active_table
                .remove(doc_id)?
                .map(|g| g.value())
                .ok_or_else(|| AakiError::DocumentNotFound(doc_id.to_string()))?;

            let mut state: DbMetaState = {
                let guard = meta_table
                    .get(META_STATE_KEY)?
                    .ok_or_else(|| AakiError::CorruptData("missing db_state".to_string()))?;
                serde_json::from_slice(guard.value())?
            };

            let new_version = state.current_version + 1;
            state.current_version = new_version;

            let mut prev_meta: StoredRecordMeta = {
                let guard = records_table.get(active_id)?.ok_or_else(|| {
                    AakiError::CorruptData(format!(
                        "active doc '{doc_id}' points to missing internal_id {active_id}"
                    ))
                })?;
                serde_json::from_slice(guard.value())?
            };
            prev_meta.deleted_version = Some(new_version);
            let prev_bytes = serde_json::to_vec(&prev_meta)?;
            records_table.insert(active_id, prev_bytes.as_slice())?;

            let log_entry = log_builder(new_version, active_id).seal(state.chain_head_hash.clone());
            state.chain_head_hash = log_entry.entry_hash.clone();

            let log_bytes = serde_json::to_vec(&log_entry)?;
            log_table.insert(new_version, log_bytes.as_slice())?;

            let state_bytes = serde_json::to_vec(&state)?;
            meta_table.insert(META_STATE_KEY, state_bytes.as_slice())?;

            (new_version, active_id)
        };
        write_txn.commit()?;

        Ok((new_version, tombstoned_id))
    }

    /// Loads a single record by `internal_id`.
    pub fn get_record(&self, internal_id: InternalId) -> Result<Option<VectorRecord>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(RECORDS_TABLE)?;
        let Some(guard) = table.get(internal_id)? else {
            return Ok(None);
        };
        let meta: StoredRecordMeta = serde_json::from_slice(guard.value())?;
        let mut file = File::open(&self.vectors_path)?;
        let vector = self.read_vector_from_file(&mut file, &meta)?;
        Ok(Some(hydrate_record(meta, vector)))
    }

    /// Loads all records (optionally filtered to those visible at `at_version`).
    pub fn load_records(&self, at_version: Option<VersionId>) -> Result<Vec<VectorRecord>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(RECORDS_TABLE)?;
        let mut metas = Vec::new();

        for entry in table.iter()? {
            let (_, val_guard) = entry?;
            let meta: StoredRecordMeta = serde_json::from_slice(val_guard.value())?;
            if let Some(v) = at_version {
                if !is_visible_at(meta.created_version, meta.deleted_version, v) {
                    continue;
                }
            }
            metas.push(meta);
        }

        if metas.is_empty() {
            return Ok(Vec::new());
        }

        let mut file = File::open(&self.vectors_path)?;
        let mut records = Vec::with_capacity(metas.len());
        for meta in metas {
            let vector = self.read_vector_from_file(&mut file, &meta)?;
            records.push(hydrate_record(meta, vector));
        }

        Ok(records)
    }

    /// Returns the complete MVCC mutation log ordered by `version_id` ascending.
    pub fn version_history(&self) -> Result<Vec<VersionLogEntry>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(VERSION_LOG_TABLE)?;
        let mut entries = Vec::new();
        for item in table.iter()? {
            let (_, val_guard) = item?;
            let entry: VersionLogEntry = serde_json::from_slice(val_guard.value())?;
            entries.push(entry);
        }
        Ok(entries)
    }

    /// Verifies the SHA-256 MVCC audit chain AND every stored vector's BLAKE3 fingerprint.
    pub fn verify_integrity(&self) -> Result<IntegrityReport> {
        let meta = self.read_meta()?;
        let history = self.version_history()?;
        let mut violations = Vec::new();

        let mut expected_prev = GENESIS_HASH.to_string();
        for (idx, entry) in history.iter().enumerate() {
            let expected_ver = (idx + 1) as VersionId;
            if entry.version_id != expected_ver {
                violations.push(format!(
                    "version sequence gap: expected v{expected_ver}, found v{}",
                    entry.version_id
                ));
            }
            if entry.prev_hash != expected_prev {
                violations.push(format!(
                    "broken SHA-256 audit chain at v{}: prev_hash '{}' != expected '{}'",
                    entry.version_id, entry.prev_hash, expected_prev
                ));
            }
            let recomputed = entry.compute_hash();
            if entry.entry_hash != recomputed {
                violations.push(format!(
                    "tampered version log entry at v{}: stored hash '{}' != recomputed '{}'",
                    entry.version_id, entry.entry_hash, recomputed
                ));
            }
            expected_prev = entry.entry_hash.clone();
        }

        if meta.chain_head_hash != expected_prev {
            violations.push(format!(
                "db_state chain_head_hash '{}' does not match latest log hash '{}'",
                meta.chain_head_hash, expected_prev
            ));
        }

        // Verify every stored vector payload in `vectors.bin` against its BLAKE3 fingerprint.
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(RECORDS_TABLE)?;
        let mut file = File::open(&self.vectors_path)?;
        let mut records_checked = 0usize;

        for item in table.iter()? {
            let (_, val_guard) = item?;
            let rec_meta: StoredRecordMeta = serde_json::from_slice(val_guard.value())?;
            records_checked += 1;
            match self.read_vector_from_file(&mut file, &rec_meta) {
                Ok(vec) => {
                    let actual_hash = hash_vector(&vec);
                    if actual_hash != rec_meta.fingerprint.vector_hash {
                        violations.push(format!(
                            "tampered vector payload for internal_id={} (doc '{}'): BLAKE3 '{}' != expected '{}'",
                            rec_meta.internal_id,
                            rec_meta.doc_id,
                            actual_hash,
                            rec_meta.fingerprint.vector_hash
                        ));
                    }
                }
                Err(err) => {
                    violations.push(format!(
                        "failed to read/decrypt vector payload for internal_id={} (doc '{}'): {err}",
                        rec_meta.internal_id, rec_meta.doc_id
                    ));
                }
            }
        }

        Ok(IntegrityReport {
            valid: violations.is_empty(),
            versions_checked: history.len(),
            records_checked,
            chain_head_hash: expected_prev,
            violations,
        })
    }
}

fn hydrate_record(meta: StoredRecordMeta, vector: Vec<f32>) -> VectorRecord {
    VectorRecord {
        internal_id: meta.internal_id,
        doc_id: meta.doc_id,
        vector,
        fingerprint: meta.fingerprint,
        metadata: meta.metadata,
        created_version: meta.created_version,
        deleted_version: meta.deleted_version,
    }
}
