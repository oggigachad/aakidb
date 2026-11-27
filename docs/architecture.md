# aakiDB Architecture Deep-Dive

This document explains the core systems engineering trade-offs behind **aakiDB**.

---

## 1. Unified MVCC HNSW Graph vs. Full Graph Snapshots

### The Problem
Traditional vector databases either mutate HNSW graphs in place (destroying historical state) or copy the entire index on every snapshot (incurring $O(V \cdot N)$ memory blowup for $V$ versions and $N$ vectors).

### The aakiDB Design
aakiDB maintains a **single unified HNSW graph** where every mutation allocates a monotonically increasing `VersionId` (`u64`) and an immutable `InternalId` (`u64`):
- **Insert at `v`:** Appends a new graph node tagged with `created_version = v, deleted_version = None`.
- **Update at `v`:** Marks the previous node's `deleted_version = Some(v)` and inserts a new node with `created_version = v, deleted_version = None`.
- **Delete at `v`:** Marks the active node's `deleted_version = Some(v)`.

A node is visible at snapshot `at_version` iff:

```text
created_version <= at_version && (deleted_version.is_none() || deleted_version > Some(at_version))
```

### Preserving Graph Connectivity (Routing Bridges)
During HNSW traversal at `at_version`, non-visible nodes are **not skipped during graph navigation** — they remain traversable as **routing bridges**, while only visible nodes are admitted into the `ef_search` result heap. This guarantees:
1. Deletes and updates never disconnect or partition historical snapshots.
2. Memory scales with total mutations rather than `versions × corpus_size`.
3. `TraversalStats::invisible_nodes_traversed` provides a direct forensic signal when tombstone bloat begins impacting search latency (surfaced automatically by `AnomalyKind::HighTombstoneRatio`).

---

## 2. Portable SIMD Distance Kernels (`wide::f32x8`)

Hardcoding x86 AVX2 intrinsics breaks Apple Silicon (ARM64) and complicates cross-platform builds. Instead, `aakidb-core::distance` uses pure-Rust `wide::f32x8` with zero `unsafe` blocks:
- Compiles to native SIMD instructions across x86_64 (SSE/AVX) and ARM64 (NEON) on Windows, Linux, and macOS.
- Computes Cosine distance (`dot`, `||a||²`, `||b||²`) in a **single pass** over 8-wide lanes plus a clean scalar remainder loop for arbitrary dimensions (e.g., 384, 768, 1536, or non-power-of-two sizes).
- Normalizes all metrics (`Cosine`, `L2`, `DotProduct`) to a **lower-is-closer** distance convention so HNSW heaps, exact scans, and rank margin explainers share one consistent ordering.

---

## 3. Crash-Safe Persistence: `redb` + Append-Only `vectors.bin`

To keep builds 100% pure Rust with zero C/C++ toolchains (avoiding RocksDB linker issues on Windows and ARM64), aakiDB splits persistence into two complementary files:
1. **`aakidb.redb` (ACID embedded B-tree KV store):**
   - `meta`: Database version counter, next `InternalId`, expected dimensionality, active embedding model, and default metric.
   - `records`: `InternalId -> StoredRecordMeta` (MVCC bounds, `EmbeddingFingerprint`, JSON metadata, and `(offset, len)` pointer into `vectors.bin`).
   - `doc_active`: `doc_id -> active InternalId` for $O(1)$ latest-version updates and tombstones.
   - `version_log`: `VersionId -> VersionLogEntry` immutable audit trail powering root-cause attribution.
   - `query_history`: `query_id -> RecordedQuery` persisted by `aakidb-forensics` in the same ACID file.
2. **`vectors.bin` (append-only raw little-endian `f32` payloads):**
   - Payloads are appended and `sync_data()`-flushed before the `redb` transaction commits.
   - Historical vector bytes are never overwritten in place, guaranteeing lossless time-travel reconstruction across restarts.

---

## 4. Forensic Root-Cause Attribution

When `aakidb diff <query_id> --from-version v1 --to-version v2` detects that a document changed rank or dropped out of top-K, `aakidb-forensics` cross-references three independent sources:
1. **MVCC Version Log (`v1..=v2`):** Detects `DocumentInserted`, `DocumentDeleted`, and `DocumentUpdated` (comparing canonical BLAKE3 vector hashes).
2. **Embedding Fingerprints:** Compares `model_name:model_version` at `v1` vs. `v2` to pinpoint `EmbeddingModelChanged` (silent model drift).
3. **Exact Brute-Force Oracle at `v2`:** If a document dropped out of HNSW top-K yet still ranks inside the exact brute-force top-K at `v2`, aakiDB flags `HnswApproximationMiss { exact_rank, ef_search }`.
