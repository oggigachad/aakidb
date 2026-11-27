# aakiDB — Forensic, Time-Traveling Vector Database

**Technical & jury preparation guide: tested, benchmarked, hardened, basic to advanced**

One pure-Rust, zero-dependency vector database engine for **MVCC time-travel HNSW search, query recording & replay, forensic retrieval diffing, exact Recall@K auditing, and tamper-evident RAG debugging**.

Stack: Rust (stable, `#![forbid(unsafe_code)]`), `redb` ACID embedded KV store, `wide::f32x8` portable SIMD, `blake3` vector fingerprinting, `sha2` tamper-evident audit chain, `chacha20poly1305` + `zeroize` at-rest AEAD encryption, `argon2` + `subtle` RBAC, `axum` + `tokio` + `rustls` native TLS, `clap` + `comfy-table` + `colored` interactive CLI, and embedded Web Forensic Studio UI.

## What is inside

- [What is aakiDB and why we created it](#what-is-aakidb-and-why-we-created-it)
- [Part 1. What we tested and what we hardened (12 security & systems findings)](#part-1-what-we-tested-and-what-we-hardened)
- [Part 2. The screens (Web Forensic Studio, CLI shell & architecture)](#part-2-the-screens)
- [Part 3. Eight design diagrams drawn from the Rust codebase](#part-3-design-diagrams)
- [Part 4. Technical & jury Q&A, from basic to advanced](#part-4-technical-and-jury-questions-and-answers)
- [Part 5. Before-the-demo checklist and numbers to remember](#part-5-before-the-demo-and-numbers-to-remember)
- [Appendix. Every CLI command, shell command, server flag, API route, and glossary](#appendix)
- [Running the project](#running-the-project) (quick start, adding data, Python RAG pipeline, benchmarks, cross-platform builds)

---

## What is aakiDB and why we created it

### What it is
**aakiDB** is a forensic, time-traveling vector database built in 100% pure Rust.

Think of it as combining a high-speed HNSW vector search engine with `git log` and `git diff` for your embeddings. While standard vector databases only answer *"What are the top-K nearest neighbors right now?"*, aakiDB answers:
- **What did this exact query return three versions ago?** (MVCC Index Time Travel)
- **Why did document X drop from rank #1 to rank #9?** (Forensic Retrieval Diff with automated root-cause attribution)
- **Did HNSW miss the true nearest neighbor because `ef_search` was too low?** (Exact Brute-Force Recall@K Auditing)
- **Has anyone silently altered the vector data or history on disk?** (SHA-256 hash chain + BLAKE3 payload verification)

It compiles into zero-dependency native executables for Windows, Linux, and macOS, bundling the core vector engine, an interactive CLI shell, a hardened REST API, and an embedded Web Forensic Studio in one package.

### Why we created it
Production RAG (Retrieval-Augmented Generation) pipelines fail silently. When an AI assistant suddenly starts hallucinating or giving outdated answers, teams usually blame the prompt or the LLM. In reality, the failure often happens inside the retrieval layer:
1. **Silent model drift:** Someone re-embeds a batch of documents using a newer embedding model version without re-indexing the rest of the corpus.
2. **Data mutations:** A critical FAQ gets edited, overwritten, or deleted during a background sync job.
3. **ANN approximation errors:** The HNSW graph grows or `ef_search` gets lowered for speed, causing the index to miss the true nearest neighbor.
4. **No reproducibility:** By the time an engineer investigates a bad answer from yesterday, the index has already changed.

Existing tools leave a massive blind spot between the database and the application:

| Capability | Standard Vector DBs (Pinecone, Qdrant, Milvus) | LLM Observability (LangSmith, Arize) | **aakiDB** |
| :--- | :--- | :--- | :--- |
| **Fast ANN Vector Search** | Yes | No | **Yes (MVCC HNSW + SIMD)** |
| **Tracks Past Index States** | No (overwrites in place) | No | **Yes (Zero-copy MVCC)** |
| **Replays Historical Queries** | No | Logs text only, cannot replay old index | **Yes (Exact version replay)** |
| **Pinpoints Index Root Cause** | No | Shows *what* failed, not *why* | **Yes (Model drift, edits, HNSW miss)** |
| **Audits HNSW Recall@K** | Manual external scripts | No | **Yes (Built-in exact oracle)** |

We built **aakiDB** to close that blind spot directly inside the database engine. Instead of guessing why a RAG system broke, engineers can replay the exact failure, inspect the diff, verify the math, and prove the root cause in seconds.

---

## Part 1. What we tested and what we hardened

Verified against Rust `1.100.0` stable with `cargo check --workspace --all-targets`, `cargo test --workspace`, and `cargo bench -p aakidb-core --bench hnsw_vs_exact -- --quick`.

| 20 / 20 | 4 / 4 Crates | 11.3x Speedup | 0 `unsafe` |
| :---: | :---: | :---: | :---: |
| Unit, integration, CLI, REST & security tests passing | `#![forbid(unsafe_code)]` enforced workspace-wide | HNSW `ef=20` vs. Exact on 5,000x128 vectors (`74.2 us` vs `840.2 us`) | Pure-Rust SIMD (`wide`), storage (`redb`), crypto & TLS |

### How it was tested

1. **Core Math & MVCC Suite (`phase1_core.rs`, 6 tests):** Verified portable `wide::f32x8` SIMD Cosine, L2, and Dot Product against scalar reference implementations across alignments `1, 3, 7, 8, 16, 19, 64, 1536`, zero-norm safety, BLAKE3 `-0.0` canonicalization, MVCC visibility boundaries, and `redb` + `vectors.bin` reopen persistence.
2. **Versioned HNSW & Benchmarks (`phase2_hnsw.rs`, 3 tests + `hnsw_vs_exact.rs`):** Verified deterministic seeded Recall@10 (`>= 90%`), MVCC time-travel without graph duplication across reopen, `ef_search` work scaling, runtime metric overrides, and 50%-tombstoned MVCC traversal overhead.
3. **Forensics RAG Regression Suite (`phase3_forensics.rs`, 3 tests):** Simulated model drift + document update + deletion, verifying `Replay`, `Diff` root-cause attribution, `Recall@K` auditing, `Explain` rank margins, and `AnomalyDetector`.
4. **End-to-End Binary & Server Suites (`phase4_cli.rs`, `phase5_server.rs`, `security_core.rs`, `security_server.rs`, 8 tests):** Spawned the compiled `aakidb.exe` binary across CLI commands and interactive shell stdin, tested every REST endpoint + Web UI HTML, verified ChaCha20-Poly1305 AEAD encryption, simulated on-disk `vectors.bin` bit-flip tampering, and enforced Argon2id RBAC (`401`/`403`), rate limiting (`429`), PII redaction, and non-loopback `--dev-no-auth` refusal.

### Security & Systems Hardening Findings

| ID | Severity | Risk / Bottleneck | Hardening Implemented |
| :--- | :--- | :--- | :--- |
| **F1** | [CRITICAL] | Unauthenticated server exposed on `0.0.0.0` | `serve()` strictly refuses `--dev-no-auth` unless bound to loopback (`127.0.0.1` / `::1`) and refuses to start with auth enabled and zero keys. |
| **F2** | [CRITICAL] | Plaintext API key storage & timing attacks | `ApiKeyStore` hashes keys with **Argon2id** (`argon2`), discards plaintext immediately, and scans SHA-256 digests in constant time (`subtle::ConstantTimeEq`). |
| **F3** | [CRITICAL] | Silent tampering of on-disk vector payloads or history | Every `VersionLogEntry` seals `SHA-256(prev_hash || payload)`; `aakidb verify` & `GET /v1/verify` validate the full chain plus every vector's BLAKE3 hash. |
| **F4** | [HIGH] | Sensitive embeddings & query logs stored unencrypted on disk | Optional **ChaCha20-Poly1305** AEAD encryption (`AAKIDB_MASTER_KEY`) with random 96-bit nonces and `ZeroizeOnDrop` key erasure in memory. |
| **F5** | [HIGH] | Missing transport encryption / OpenSSL build breakage on Windows | Native pure-Rust TLS via `axum-server` + `rustls` (`--tls-cert`, `--tls-key`) with zero OpenSSL system dependency. |
| **F6** | [HIGH] | `NaN` / `Infinity` floats corrupting HNSW graph distances | `validate_vector()` rejects empty vectors and any non-finite float before distance math or ingestion. |
| **F7** | [HIGH] | CPU / RAM exhaustion via malicious `k`, `ef_search`, or huge HTTP payloads | Enforced `MAX_VECTOR_DIMENSIONS` (65,536), `MAX_TOP_K` (10,000), `MAX_EF_SEARCH` (4,096), `MAX_BATCH_INGEST_ITEMS` (5,000), `DefaultBodyLimit` (4 MiB), and per-caller token-bucket rate limiting (`429 Too Many Requests`). |
| **F8** | [MEDIUM] | PII leakage in persisted query logs | Added `--redact-queries` / `RecordOptions::redact_metadata` stripping raw prompt text/labels while preserving vector hashes and traversal telemetry. |
| **F9** | [MEDIUM] | Directory traversal via `..` in CLI paths | `validate_safe_path()` rejects `Component::ParentDir` in `aakidb init` and `aakidb ingest`. |
| **F10** | [MEDIUM] | Graph partitioning when deleting/updating HNSW nodes | Unified MVCC HNSW traverses non-visible nodes as **routing bridges** while admitting only MVCC-visible nodes into the top-K heap. |
| **F11** | [LOW] | Architecture-specific AVX intrinsics breaking Apple Silicon / ARM64 | Replaced arch-specific intrinsics with pure-Rust `wide::f32x8` portable SIMD + scalar remainder loop. |
| **F12** | [LOW] | Supply-chain vulnerabilities in Rust dependencies | Added automated `cargo-audit` job to `.github/workflows/ci.yml` alongside 3-OS CI matrix (`ubuntu`, `windows`, `macos`). |

#### Hardening Highlight (Constant-Time RBAC & Argon2id Verification)

```rust
// crates/aakidb-server/src/auth.rs
pub fn verify_token(&self, token: &str) -> Option<Role> {
    let candidate_digest: [u8; 32] = Sha256::digest(token.as_bytes()).into();
    let mut matched_idx: Option<usize> = None;
    for (idx, stored) in self.keys.iter().enumerate() {
        if bool::from(stored.sha256_digest.ct_eq(&candidate_digest)) {
            matched_idx = Some(idx);
        }
    }
    let stored = &self.keys[matched_idx?];
    let parsed = PasswordHash::new(&stored.argon2_phc).ok()?;
    Argon2::default().verify_password(token.as_bytes(), &parsed).ok()?;
    Some(stored.role)
}
```

---

## Part 2. The screens

Visual showcase of the embedded **Web Forensic Studio**, the **`aakidb.exe` Interactive Forensic Shell**, and the **v0.2 Architecture**.

| | |
| :---: | :---: |
| ![Forensic Diff Studio](docs/screens/studio-diff.jpg) | ![Recall Audit and Explain Studio](docs/screens/studio-audit.jpg) |
| **Web Forensic Studio — Retrieval Diff:** Color-coded rank deltas (`NEW`, `DROPPED`, `+1`), distance deltas, and automated `[MODEL DRIFT]` / `[UPDATED]` / `[DELETED]` badges | **Web Forensic Studio — Recall Auditor & Explainer:** `Recall@K` vs. Exact brute-force, consecutive rank margins, BLAKE3 hashes, and SHA-256 chain status |
| ![Interactive CLI Shell](docs/screens/cli-terminal.jpg) | ![aakiDB Architecture](docs/screens/architecture.jpg) |
| **Interactive Shell (`aakidb.exe`):** Zero-dependency terminal REPL with live MVCC prompt `aakidb [v0]>`, Unicode tables, and built-in `demo` command | **System Architecture:** Four-layer pure-Rust design from CLI/Web/RAG clients down to MVCC HNSW, `wide::f32x8` SIMD, `redb`, and encrypted `vectors.bin` |

---

## Part 3. Design diagrams

Drawn directly from the Rust workspace implementation.

### 1. System architecture

```mermaid
flowchart LR
  subgraph CLIENTS["CLIENT INTERFACES"]
    CLI["aakidb.exe / aakidb<br/>CLI Commands + Interactive REPL Shell"]
    UI["Web Forensic Studio<br/>Embedded HTML/JS UI at GET /"]
    RAG["RAG Pipelines<br/>Python / Ollama / OpenAI / LangChain"]
  end

  subgraph SERVER["aakidb-server (Axum + Tokio)"]
    TLS["Optional Native TLS (rustls)"]
    SEC["Argon2id RBAC + Token-Bucket Rate Limiter<br/>4 MiB Body Cap + /metrics"]
    API["REST API (/v1/*, /health, /openapi.json)"]
    TLS --> SEC --> API
  end

  subgraph FORENSICS["aakidb-forensics"]
    REC["Query Recorder (PII Redaction + AEAD)"]
    REP["Time-Travel Replay"]
    DIF["Retrieval Diff + Root-Cause Attribution"]
    AUD["Recall@K Auditor & Explainer & Anomaly Detector"]
  end

  subgraph CORE["aakidb-core (#![forbid(unsafe_code)])"]
    HNSW["Unified MVCC HNSW Graph<br/>wide::f32x8 SIMD Distance Kernels"]
    EXACT["Exact Brute-Force Oracle"]
    REDB[("aakidb.redb (ACID KV)<br/>meta, records, doc_active,<br/>SHA-256 version_log, query_history")]
    VBIN[("vectors.bin (Append-Only)<br/>Raw or ChaCha20-Poly1305 f32 Payloads")]
  end

  CLI --> FORENSICS
  UI -- "HTTP/HTTPS" --> TLS
  RAG -- "HTTP/HTTPS" --> TLS
  API --> FORENSICS
  FORENSICS --> HNSW
  FORENSICS --> EXACT
  HNSW --> REDB
  EXACT --> VBIN
  REDB --> VBIN
```

### 2. HTTP request & security lifecycle

```mermaid
flowchart TB
  REQ["Incoming HTTP/HTTPS Request"]
  TLS["Optional rustls TLS Termination"]
  LIM["DefaultBodyLimit (4 MiB Max Payload)"]
  AUTH["RBAC Guard (auth.rs)<br/>Constant-Time Digest + Argon2id Verification<br/>Scopes: read | write | forensics | admin"]
  RATE["Token-Bucket Rate Limiter (ratelimit.rs)<br/>Per-Caller Hash Bucket -> 429 + Retry-After"]
  VAL["Vector & Bounds Validation<br/>Reject NaN/Inf, k <= 10k, ef <= 4096"]
  EXEC["RwLock<AakiDb> Read/Write Execution"]
  RESP["JSON Response + Prometheus Counter Update"]

  REQ --> TLS --> LIM --> AUTH --> RATE --> VAL --> EXEC --> RESP
```

### 3. Unified MVCC HNSW visibility & routing bridges

```mermaid
flowchart LR
  Q["Query at Snapshot v3"] --> EP["Entry Point (Layer L)"]
  EP --> N1["Node A<br/>created=v1, deleted=None<br/>VISIBLE -> Admit to Top-K"]
  N1 --> N2["Node B<br/>created=v1, deleted=v2<br/>INVISIBLE -> Routing Bridge Only"]
  N2 --> N3["Node C<br/>created=v2, deleted=None<br/>VISIBLE -> Admit to Top-K"]
  N1 --> N4["Node D<br/>created=v5, deleted=None<br/>INVISIBLE (Future) -> Routing Bridge Only"]
```

### 4. On-disk storage layout (`redb` + `vectors.bin`)

```mermaid
flowchart TB
  subgraph REDB_FILE["aakidb.redb (Pure-Rust ACID B-Tree)"]
    T1["meta: DbMetaState<br/>current_version, next_internal_id,<br/>expected_dims, active_model, chain_head_hash"]
    T2["records: internal_id -> StoredRecordMeta<br/>doc_id, fingerprint, created_v, deleted_v,<br/>vector_offset, vector_len, encrypted"]
    T3["doc_active: doc_id -> active internal_id"]
    T4["version_log: version_id -> VersionLogEntry<br/>op, doc_id, prev_hash, entry_hash (SHA-256)"]
    T5["query_history: query_id -> RecordedQuery<br/>(Optional AAKI_ENC: ChaCha20-Poly1305)"]
  end

  subgraph VEC_FILE["vectors.bin (Append-Only Binary File)"]
    P1["Offset 0: [nonce? || f32 bytes for internal_id=1]"]
    P2["Offset N: [nonce? || f32 bytes for internal_id=2]"]
    P3["Offset M: [nonce? || f32 bytes for internal_id=3]"]
  end

  T2 -- "vector_offset + payload_byte_len" --> VEC_FILE
```

### 5. Forensic Retrieval Diff root-cause attribution sequence

```mermaid
sequenceDiagram
  participant U as Engineer / CLI / UI
  participant F as ForensicsEngine::diff_versions
  participant H as MVCC HNSW Index
  participant E as Exact Brute-Force Oracle
  participant L as MVCC Version Log

  U->>F: diff(query_id, from_version=v4, to_version=v7)
  F->>H: search_hnsw(query_vec, at_version=v4)
  H-->>F: Baseline Top-K Hits (v4)
  F->>H: search_hnsw(query_vec, at_version=v7)
  H-->>F: Target Top-K Hits (v7)
  F->>E: search_exact(query_vec, at_version=v7)
  E-->>F: Ground-Truth Top-K (detects HNSW misses)
  F->>L: version_history(v4..=v7) + get_doc(v4 & v7)
  L-->>F: MutationOps + BLAKE3 hashes + Model Fingerprints
  F-->>U: RetrievalDiffReport (RankChange + RootCauseHints)
```

### 6. Recall@K Auditor & Anomaly Detector pipeline

```mermaid
flowchart LR
  QID["Recorded query_id"] --> LOAD["Load RecordedQuery<br/>(vector, k, ef, metric, index_version)"]
  LOAD --> EXACT["Run Exact Brute-Force Scan<br/>at identical index_version"]
  EXACT --> CALC["Compute Recall@K, Precision@K,<br/>Missed Exact Hits, Distance Reduction Ratio"]
  CALC --> ANOM["Anomaly Detector"]
  ANOM --> A1["LowRecall (< 90%)"]
  ANOM --> A2["EmbeddingModelDrift (Mixed models)"]
  ANOM --> A3["HighTombstoneRatio (> 35% bridges)"]
  ANOM --> A4["RazorThinRankMargin (< 0.001)"]
```

### 7. Tamper-evident SHA-256 MVCC audit chain

```mermaid
flowchart LR
  G["GENESIS_HASH<br/>0000...0000"] --> V1["v1: Insert refund_policy<br/>entry_hash = SHA256(G || v1_payload)"]
  V1 --> V2["v2: Insert billing_faq<br/>entry_hash = SHA256(v1_hash || v2_payload)"]
  V2 --> V3["v3: Update refund_policy (v2)<br/>entry_hash = SHA256(v2_hash || v3_payload)"]
  V3 --> V4["v4: Delete billing_faq<br/>entry_hash = SHA256(v3_hash || v4_payload)"]
  V4 --> HEAD["meta.chain_head_hash<br/>Verified by aakidb verify"]
```

### 8. Cross-platform CI & release topology

```mermaid
flowchart LR
  TAG["git push origin v0.2.0"] --> GHA["GitHub Actions release.yml"]
  GHA --> WIN["windows-latest<br/>x86_64-pc-windows-msvc<br/>aakidb.exe (.zip)"]
  GHA --> LIN["ubuntu-latest<br/>x86_64-unknown-linux-gnu<br/>aakidb (.tar.gz)"]
  GHA --> MACA["macos-latest<br/>aarch64-apple-darwin<br/>aakidb (.tar.gz)"]
  GHA --> MACI["macos-13<br/>x86_64-apple-darwin<br/>aakidb (.tar.gz)"]
  WIN --> REL["GitHub Release + SHA256SUMS.txt"]
  LIN --> REL
  MACA --> REL
  MACI --> REL
```

---

## Part 4. Technical and jury questions and answers

Categorized questions with concise answers covering every layer of aakiDB.

### 1. Problem, motivation & forensics

<details>
<summary>[BASIC] Q1. What is aakiDB in one sentence?</summary>

aakiDB is a pure-Rust, forensic, time-traveling vector database that records every query and versions its HNSW index with MVCC so engineers can replay historical searches, diff ranking regressions with automated root-cause attribution, and audit HNSW Recall@K against exact search.
</details>

<details>
<summary>[BASIC] Q2. Why can't standard vector databases debug silent RAG failures?</summary>

Standard vector databases overwrite or delete vectors in place and discard query execution logs. When a RAG pipeline degrades after a quiet embedding model upgrade, chunking edit, or `ef_search` tweak, engineers have no way to replay yesterday's query against yesterday's index state or prove why rank #1 dropped out.
</details>

<details>
<summary>[INTERMEDIATE] Q3. How does aakiDB attribute root causes in `aakidb diff`?</summary>

For each document whose rank changed between `v1` and `v2`, `aakidb-forensics` cross-references three sources: (1) MVCC `version_log` entries in `(v1..=v2]` for inserts/updates/deletes, (2) `EmbeddingFingerprint` comparisons (`model_name:model_version` and BLAKE3 vector hashes) for silent model drift, and (3) an exact brute-force scan at `v2` to detect `HnswApproximationMiss`.
</details>

<details>
<summary>[ADVANCED] Q4. What anomalies does the Anomaly Detector catch automatically?</summary>

Five classes: `LowRecall` (HNSW Recall@K below threshold), `EmbeddingModelDrift` (multiple `model:version` fingerprints co-existing in the same snapshot), `HighTombstoneRatio` (excessive invisible MVCC routing bridges traversed), `RazorThinRankMargin` (consecutive ranks separated by `< 0.001`), and `HighDistanceFloor` (out-of-distribution top-1 cosine distance).
</details>

### 2. MVCC & HNSW internals

<details>
<summary>[BASIC] Q5. How does MVCC time travel work without duplicating the HNSW graph?</summary>

Every mutation assigns a monotonic `VersionId` (`u64`) and immutable `InternalId` (`u64`). Nodes carry `[created_version, deleted_version)`. Updates tombstone the old node (`deleted_version = Some(v)`) and insert a new node (`created_version = v`) into the same unified graph.
</details>

<details>
<summary>[INTERMEDIATE] Q6. Why doesn't deleting nodes disconnect the HNSW graph during historical queries?</summary>

During traversal at `at_version`, non-visible nodes (deleted before or created after `at_version`) are still traversed as **routing bridges**, while only visible nodes are admitted into the `ef_search` result heap. Connectivity is preserved for every historical and current snapshot.
</details>

<details>
<summary>[INTERMEDIATE] Q7. How are HNSW tests made 100% deterministic across Windows, Linux, and macOS?</summary>

`HnswIndex` uses a seeded `StdRng` (`HnswConfig::seed`) for probabilistic layer sampling, canonical little-endian `f32` serialization, and deterministic tie-breaking `(distance.total_cmp, doc_id, internal_id)`.
</details>

<details>
<summary>[ADVANCED] Q8. What is the measured latency overhead of MVCC filtering in HNSW?</summary>

On 5,000x128 Cosine vectors (`ef=50`), clean v1 HNSW runs in `206.0 us` (4.1x faster than exact `840.2 us`). Even with **50% of the entire graph tombstoned** at v2, MVCC-filtered HNSW runs in `279.1 us`—still 3x faster than exact search with zero graph duplication.
</details>

### 3. SIMD math, storage & cross-platform engineering

<details>
<summary>[BASIC] Q9. Why use `redb` instead of RocksDB or SQLite?</summary>

`redb` is 100% pure Rust with zero C/C++ toolchains, avoiding RocksDB linker failures on Windows MSVC and ARM64 cross-compiles while still providing ACID copy-on-write B-tree transactions.
</details>

<details>
<summary>[INTERMEDIATE] Q10. Why store raw vectors in `vectors.bin` separately from `aakidb.redb`?</summary>

Separating fixed-width little-endian `f32` payloads into an append-only binary file avoids B-tree page fragmentation, keeps historical payloads immutable for time travel, and makes sequential bulk reads and AEAD encryption straightforward.
</details>

<details>
<summary>[INTERMEDIATE] Q11. How does portable SIMD work without `unsafe` or x86-only AVX intrinsics?</summary>

`aakidb-core::distance` uses `wide::f32x8` (pure Rust, zero `unsafe`), computing Cosine `dot`, `||a||^2`, and `||b||^2` in a single 8-lane SIMD pass plus a scalar remainder loop. It compiles natively to SSE/AVX on x86_64 and NEON on Apple Silicon / Linux ARM64.
</details>

<details>
<summary>[ADVANCED] Q12. Why does `hash_vector()` canonicalize `-0.0` to `+0.0`?</summary>

In IEEE-754 floating point, `-0.0` and `+0.0` are mathematically equal (`-0.0 == 0.0`) but have different bit patterns (`0x80000000` vs `0x00000000`). Canonicalizing `-0.0` before BLAKE3 hashing ensures identical embeddings always produce identical fingerprints across languages and hardware.
</details>

### 4. Security, encryption & privacy

<details>
<summary>[BASIC] Q13. How does API key authentication work in `aakidb-server`?</summary>

Callers send `Authorization: Bearer <key>`. Keys are scoped to `read`, `write`, `forensics`, or `admin`. Plaintext keys are hashed with Argon2id on startup and discarded; requests are checked via constant-time digest comparison (`subtle::ConstantTimeEq`) followed by Argon2id verification.
</details>

<details>
<summary>[INTERMEDIATE] Q14. How does at-rest encryption protect vectors and query logs?</summary>

When `AAKIDB_MASTER_KEY` is set, `MasterKey` (wrapped in `ZeroizeOnDrop` so key bytes are wiped from RAM on drop) encrypts every vector in `vectors.bin` and every `RecordedQuery` in `aakidb.redb` using **ChaCha20-Poly1305** AEAD with a fresh OS-random 96-bit nonce per payload.
</details>

<details>
<summary>[INTERMEDIATE] Q15. What happens if someone manually modifies a byte in `vectors.bin`?</summary>

`aakidb verify` (and `GET /v1/verify`) walks the SHA-256 hash chain in `version_log` and recomputes the BLAKE3 hash of every vector payload on disk. Any flipped byte immediately fails verification and reports the exact `internal_id` and `doc_id` tampered with.
</details>

<details>
<summary>[ADVANCED] Q16. How does PII Redaction Mode balance privacy with forensic replay?</summary>

Passing `--redact-queries` strips raw user prompt text (`label = None`, `redacted = true`) before persisting `RecordedQuery`, while keeping the vector hash, hits, and traversal telemetry intact so teams can still audit recall and diff rankings without storing raw PII.
</details>

---

## Part 5. Before the demo, and numbers to remember

### Fix-before-demo checklist

1. Verify binaries exist: `target\release\aakidb.exe` and `target\release\aakidb-server.exe` (rebuild with `cargo build --release -p aakidb-cli -p aakidb-server`).
2. Check port availability: if EDB Postgres (`PEMHTTPD-x64`) occupies port `8080`, either run on `--port 8081` or stop `PEMHTTPD-x64` in Administrator PowerShell (`Stop-Service PEMHTTPD-x64 -Force`).
3. Start the Web Forensic Studio: `.\target\release\aakidb-server.exe --db .\demo_db --port 8081 --dev-no-auth` and verify `http://127.0.0.1:8081/` loads.
4. Test the interactive shell: run `.\target\release\aakidb.exe --db .\shell_demo`, type `demo`, then `verify`.
5. Run the test suite: `cargo test --workspace` (expect `20 passed; 0 failed`).

### Numbers to remember

| Metric | Value |
| :--- | :--- |
| Workspace crates | 4 (`aakidb-core`, `aakidb-forensics`, `aakidb-cli`, `aakidb-server`) |
| `unsafe` blocks | 0 (`#![forbid(unsafe_code)]` across all 4 crates) |
| Automated tests | 20 / 20 passing (unit, HNSW, forensics, CLI, REST, security) |
| Exact search (1,000 x 128 Cosine) | `117.7 us` |
| HNSW `ef=20` (1,000 x 128 Cosine) | `63.6 us` (1.85x faster) |
| Exact search (5,000 x 128 Cosine) | `840.2 us` |
| HNSW `ef=20` (5,000 x 128 Cosine) | `74.2 us` (**11.3x faster**) |
| HNSW `ef=50` (5,000 x 128 Cosine) | `206.0 us` (**4.1x faster**) |
| HNSW MVCC 50% deleted `ef=50` (5,000 x 128) | `279.1 us` (3.0x faster than exact, 0 graph copies) |
| At-rest encryption | ChaCha20-Poly1305 AEAD + 96-bit OS nonce + `zeroize` |
| Tamper-evident chain | SHA-256 MVCC log chain + BLAKE3 vector fingerprints |
| API key hashing | Argon2id PHC + constant-time `subtle::ConstantTimeEq` |
| DoS guardrails | 4 MiB max HTTP body, `k <= 10,000`, `ef <= 4,096`, `dims <= 65,536` |

---

## Appendix

### A. Every CLI command (`aakidb.exe`)

Global option on all commands: `--db <PATH>` (default `.aakidb`, or env `AAKIDB_PATH`).

| Command | Purpose |
| :--- | :--- |
| `aakidb` (no arguments) | Launches the interactive forensic shell prompt (`aakidb [vN]>`) |
| `aakidb shell` | Explicitly launches the interactive forensic shell |
| `aakidb init <PATH> [--metric cosine\|l2\|dot]` | Initializes a new aakiDB directory |
| `aakidb ingest --file <JSON_OR_JSONL> --model <NAME:VER>` | Batch upserts vectors with model provenance & drift warnings |
| `aakidb delete <DOC_ID>` | Logically deletes (tombstones) a document at a new MVCC version |
| `aakidb query --vector "[...]" [--k 5] [--ef 50] [--metric M] [--at-version V] [--label TEXT] [--redact-queries]` | Executes HNSW search and persists a `RecordedQuery` |
| `aakidb replay <QUERY_ID> [--at-version V] [--ef EF] [--metric M] [--k K] [--record]` | Time-travel replays a historical query with optional overrides |
| `aakidb diff <QUERY_ID> --from-version <V1> --to-version <V2> [--ef EF] [--metric M]` | Diffs rankings across versions with automated root-cause attribution |
| `aakidb audit <QUERY_ID> [--verify-integrity]` | Audits HNSW Recall@K against exact brute-force search at the same version |
| `aakidb verify` | Verifies the SHA-256 MVCC audit chain and all BLAKE3 vector payloads |
| `aakidb explain <QUERY_ID>` | Prints consecutive rank margins, provenance, traversal stats & anomalies |
| `aakidb history [--queries]` | Lists MVCC mutation log (or recorded query log with `--queries`) |
| `aakidb serve [--host 127.0.0.1] [--port 8080] [--dev-no-auth] [--api-key ROLE:SECRET] [--tls-cert PEM] [--tls-key PEM] [--rate-limit RPS] [--redact-queries]` | Launches the hardened Axum REST API & Web Forensic Studio |

### B. Every interactive shell command (`aakidb [vN]>`)

| Shell Command | Purpose |
| :--- | :--- |
| `status` / `info` | Displays DB path, MVCC version, HNSW node count, metric, AEAD state |
| `init <path> [cosine\|l2\|dot]` | Creates or switches to another database directory |
| `upsert <doc_id> <[f32,...]> [model:ver]` | Inserts or updates a vector interactively |
| `delete <doc_id>` | Tombstones a document at a new MVCC version |
| `query <[f32,...]> [k] [ef] [label]` | Executes and records an HNSW search |
| `replay <query_id> [at_version] [ef]` | Replays a recorded query at any historical version |
| `diff <query_id> <from_v> <to_v>` | Renders color-coded forensic diff with root-cause tags |
| `audit <query_id>` | Runs Recall@K audit against exact brute-force search |
| `explain <query_id>` | Explains rank margins, provenance, and anomalies |
| `verify` | Verifies SHA-256 chain & BLAKE3 vector integrity |
| `history` / `queries` | Lists MVCC mutations or recorded queries |
| `demo` | Runs the built-in Silent RAG Failure walkthrough |
| `serve [port]` | Launches the Web Forensic Studio on `http://127.0.0.1:<port>/` |
| `help` / `exit` | Shows command list or quits the shell |

### C. Every server flag & environment variable (`aakidb-server.exe`)

| CLI Flag | Environment Variable | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `--db <PATH>` | `AAKIDB_PATH` | `.aakidb` | Database directory |
| `--host <IP>` | `AAKIDB_HOST` | `127.0.0.1` | Bind address |
| `--port <PORT>` | `AAKIDB_PORT` | `8080` | TCP port |
| `--api-key <ROLE:SECRET>` | `AAKIDB_API_KEYS` | *(none)* | Comma-separated or repeatable RBAC keys (`read`, `write`, `forensics`, `admin`) |
| `--dev-no-auth` | `AAKIDB_DEV_NO_AUTH` | `false` | Local-only unauthenticated mode (refused if host is not loopback) |
| `--tls-cert <PEM>` | `AAKIDB_TLS_CERT` | *(none)* | PEM certificate path for pure-Rust `rustls` HTTPS |
| `--tls-key <PEM>` | `AAKIDB_TLS_KEY` | *(none)* | PEM private key path for pure-Rust `rustls` HTTPS |
| `--rate-limit <RPS>` | `AAKIDB_RATE_LIMIT_RPS` | *(none)* | Per-caller token-bucket rate limit (requests/sec) |
| `--redact-queries` | `AAKIDB_REDACT_QUERIES` | `false` | Strip raw query text/labels before persisting |
| `--interactive` | — | auto on TTY | Launch interactive server setup wizard |
| *(env only)* | `AAKIDB_MASTER_KEY` | *(none)* | 64-char hex key or passphrase for ChaCha20-Poly1305 at-rest AEAD encryption |

### D. Every REST API route

| Method | Path | Required Role | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Public | Embedded Web Forensic Studio UI |
| `GET` | `/health` | Public | Database health, MVCC version, HNSW nodes, encryption & auth flags |
| `GET` | `/openapi.json` | Public | Embedded OpenAPI 3.1 JSON specification |
| `GET` | `/metrics` | Public | Prometheus exposition metrics (queries, ingests, deletes, 401/403, 429) |
| `POST` | `/v1/vectors` | `write` / `admin` | Batch upsert vectors with model provenance & drift warnings |
| `DELETE` | `/v1/vectors/{doc_id}` | `write` / `admin` | Tombstone document at a new MVCC version |
| `POST` | `/v1/query` | `read`+ | Execute & record MVCC-filtered HNSW search |
| `POST` | `/v1/replay/{query_id}` | `forensics` / `admin` | Time-travel replay with optional `at_version`, `ef_search`, `metric`, `k` |
| `GET` | `/v1/diff/{query_id}` | `forensics` / `admin` | Retrieval diff (`?from_version=..&to_version=..`) with root-cause hints |
| `GET` | `/v1/audit/{query_id}` | `forensics` / `admin` | Recall@K audit comparing HNSW vs. Exact search |
| `GET` | `/v1/explain/{query_id}` | `forensics` / `admin` | Rank distance margins, provenance, traversal stats & anomaly alerts |
| `GET` | `/v1/verify` | `forensics` / `admin` | Verify SHA-256 MVCC audit chain and BLAKE3 vector payloads |
| `GET` | `/v1/history/versions` | `read`+ | List MVCC mutation audit log |
| `GET` | `/v1/history/queries` | `read`+ | List recorded queries in chronological order |

### E. Glossary

| Term | Meaning |
| :--- | :--- |
| **MVCC** | Multi-Version Concurrency Control — tagging every record with `[created_version, deleted_version)` for lossless time-travel snapshots |
| **HNSW** | Hierarchical Navigable Small World — layered proximity graph for sub-millisecond approximate nearest-neighbor search |
| **Routing Bridge** | Non-visible MVCC node traversed during HNSW navigation to preserve graph connectivity without entering the result set |
| **Embedding Fingerprint** | Deterministic metadata tuple `(model_name, model_version, dimensions, BLAKE3 vector_hash)` attached to every stored vector |
| **Recall@K** | Fraction of true exact brute-force top-K neighbors successfully retrieved by HNSW |
| **AEAD** | Authenticated Encryption with Associated Data (`ChaCha20-Poly1305`), guaranteeing both confidentiality and tamper detection |
| **`ef_search`** | Dynamic HNSW candidate beam width controlling the latency-vs-recall trade-off at query time |

---

## Running the project

### Quick start (Windows, Linux, macOS)

```bash
# 1. Build native release executables (zero C/C++ or OpenSSL required)
cargo build --release -p aakidb-cli -p aakidb-server

# 2. Run all 20 unit, integration, CLI, REST, and security tests
cargo test --workspace

# 3. Run Criterion benchmarks (HNSW vs. Exact + MVCC overhead)
cargo bench -p aakidb-core --bench hnsw_vs_exact -- --quick
```

### Launching the executables

```powershell
# Option A: Interactive Forensic Shell (Windows)
.\target\release\aakidb.exe --db .\my_rag_db

# Option B: Web Forensic Studio + REST API (Local Dev on port 8081)
.\target\release\aakidb-server.exe --db .\my_rag_db --port 8081 --dev-no-auth
# -> Open http://127.0.0.1:8081/ in your browser

# Option C: Production Hardened Server (RBAC + Rate Limit + At-Rest AEAD Encryption)
$env:AAKIDB_MASTER_KEY = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
.\target\release\aakidb-server.exe --db .\prod_db --host 0.0.0.0 --port 8443 `
  --api-key admin:super-secret-admin --api-key read:reader-token `
  --rate-limit 50 --redact-queries
```

### Building a Python RAG pipeline with aakiDB

```python
import requests

AAKIDB_URL = "http://127.0.0.1:8081"
OLLAMA_URL = "http://127.0.0.1:11434"
EMBED_MODEL = "nomic-embed-text"

def embed(text: str) -> list[float]:
    r = requests.post(f"{OLLAMA_URL}/api/embeddings", json={"model": EMBED_MODEL, "prompt": text})
    r.raise_for_status()
    return r.json()["embedding"]

# 1. Ingest chunks with model provenance
chunks = [
    {"id": "policy_1", "text": "Customers can request a full refund within 30 days of purchase."},
    {"id": "policy_2", "text": "Enterprise support is available 24/7 via Slack and email."},
]
requests.post(
    f"{AAKIDB_URL}/v1/vectors",
    json={
        "model_name": EMBED_MODEL,
        "model_version": "v1",
        "items": [{"doc_id": c["id"], "vector": embed(c["text"]), "metadata": {"text": c["text"]}} for c in chunks],
    },
).raise_for_status()

# 2. Retrieve top-K & record query_id for forensic debugging
q = requests.post(
    f"{AAKIDB_URL}/v1/query",
    json={"vector": embed("How many days do I have for a refund?"), "k": 2, "ef_search": 50},
).json()

# 3. Audit HNSW Recall@K against exact brute-force ground truth
audit = requests.get(f"{AAKIDB_URL}/v1/audit/{q['query_id']}").json()
print(f"Query {q['query_id']} | Recall@{audit['k']}: {audit['recall_at_k'] * 100:.1f}%")
```

### Architecture deep-dive & demo scripts

- Architecture deep-dive: [docs/architecture.md](docs/architecture.md)
- Windows Silent RAG Failure demo: [examples/silent_rag_failure_demo.ps1](examples/silent_rag_failure_demo.ps1)
- Linux / macOS Silent RAG Failure demo: [examples/silent_rag_failure_demo.sh](examples/silent_rag_failure_demo.sh)
- Cross-platform release packaging: [dist-workspace.toml](dist-workspace.toml), [.github/workflows/ci.yml](.github/workflows/ci.yml), [.github/workflows/release.yml](.github/workflows/release.yml)
