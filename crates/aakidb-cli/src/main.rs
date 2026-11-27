#![forbid(unsafe_code)]
//! `aakidb` — Cross-platform developer CLI for aakiDB, a forensic, time-traveling vector database.

mod render;
mod shell;

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::str::FromStr;

use aakidb_core::{AakiDb, MetricKind, MutationOp, VersionId};
use aakidb_forensics::{AnomalyThresholds, ForensicsEngine, RecordOptions, ReplayOptions};
use aakidb_server::auth::{ApiKeyStore, AuthConfig};
use aakidb_server::{ServerConfig, DEFAULT_MAX_BODY_BYTES};
use clap::{Parser, Subcommand};
use colored::Colorize;
use serde::Deserialize;
use serde_json::Value;

#[derive(Parser)]
#[command(
    name = "aakidb",
    version,
    about = "Forensic, time-traveling vector database for debugging RAG retrieval",
    propagate_version = true
)]
struct Cli {
    /// Path to the aakiDB database directory (or set AAKIDB_PATH).
    #[arg(long, global = true, env = "AAKIDB_PATH", default_value = ".aakidb")]
    db: PathBuf,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch the interactive forensic shell prompt (also the default when run with no arguments).
    Shell,

    /// Initialize a new aakiDB database directory.
    Init {
        /// Directory path where the database will be created.
        path: PathBuf,
        /// Default distance metric: cosine, l2, or dot.
        #[arg(long, default_value = "cosine")]
        metric: String,
    },

    /// Ingest vectors from a JSON array or JSONL file.
    Ingest {
        /// Path to a `.json` (array) or `.jsonl` (newline-delimited JSON) file.
        #[arg(long)]
        file: PathBuf,
        /// Embedding model provenance in `name:version` format (e.g. text-embedding-3-small:v1).
        #[arg(long)]
        model: String,
    },

    /// Logically delete (tombstone) a document by doc_id at a new MVCC version.
    Delete {
        /// Document identifier to delete.
        doc_id: String,
    },

    /// Execute an HNSW search and record it for forensic replay, diffing, and auditing.
    Query {
        /// JSON float array representing the query vector, e.g. "[0.1, 0.2, 0.3]".
        #[arg(long)]
        vector: String,
        /// Number of top-K results to return.
        #[arg(long, default_value_t = 5)]
        k: usize,
        /// HNSW ef_search beam width.
        #[arg(long, default_value_t = 50)]
        ef: usize,
        /// Optional distance metric override (cosine, l2, dot).
        #[arg(long)]
        metric: Option<String>,
        /// Optional historical MVCC snapshot version to query.
        #[arg(long)]
        at_version: Option<VersionId>,
        /// Optional human-readable label or query text.
        #[arg(long)]
        label: Option<String>,
        /// Privacy mode: strip raw query text/labels from persisted query logs.
        #[arg(long, default_value_t = false)]
        redact_queries: bool,
    },

    /// Replay a recorded query at the current or any historical MVCC version.
    Replay {
        /// Recorded query_id (UUID).
        query_id: String,
        /// Historical MVCC version to replay against (defaults to latest).
        #[arg(long)]
        at_version: Option<VersionId>,
        /// Optional ef_search override.
        #[arg(long)]
        ef: Option<usize>,
        /// Optional distance metric override.
        #[arg(long)]
        metric: Option<String>,
        /// Optional top-K override.
        #[arg(long)]
        k: Option<usize>,
        /// Persist the replayed run as a new recorded query.
        #[arg(long, default_value_t = false)]
        record: bool,
    },

    /// Diff ranking changes for a query between two MVCC versions with root-cause attribution.
    Diff {
        /// Recorded query_id (UUID).
        query_id: String,
        /// Baseline MVCC version.
        #[arg(long)]
        from_version: VersionId,
        /// Target MVCC version.
        #[arg(long)]
        to_version: VersionId,
        /// Optional ef_search override applied to both versions.
        #[arg(long)]
        ef: Option<usize>,
        /// Optional distance metric override applied to both versions.
        #[arg(long)]
        metric: Option<String>,
    },

    /// Audit HNSW Recall@K against exact brute-force search at the query's MVCC version.
    Audit {
        /// Recorded query_id (UUID).
        query_id: String,
        /// Also verify the SHA-256 MVCC audit chain and BLAKE3 vector payloads.
        #[arg(long, default_value_t = false)]
        verify_integrity: bool,
    },

    /// Verify the tamper-evident SHA-256 MVCC audit chain and BLAKE3 vector payloads.
    Verify,

    /// Explain rank margins, traversal telemetry, provenance, and anomalies for a query.
    Explain {
        /// Recorded query_id (UUID).
        query_id: String,
    },

    /// Inspect MVCC version history or recorded query history.
    History {
        /// Show recorded queries instead of MVCC mutations.
        #[arg(long, default_value_t = false)]
        queries: bool,
    },

    /// Start the hardened async Axum REST API server (RBAC, rate limiting, optional TLS).
    Serve {
        /// Host address to bind to.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// TCP port to listen on.
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Register scoped API key(s) in `role:secret` format (read, write, forensics, admin).
        #[arg(long = "api-key")]
        api_keys: Vec<String>,
        /// Allow unauthenticated access ONLY when bound to 127.0.0.1 / ::1.
        #[arg(long, default_value_t = false)]
        dev_no_auth: bool,
        /// Path to PEM TLS certificate for native rustls HTTPS.
        #[arg(long)]
        tls_cert: Option<PathBuf>,
        /// Path to PEM TLS private key for native rustls HTTPS.
        #[arg(long)]
        tls_key: Option<PathBuf>,
        /// Optional per-key rate limit in requests per second.
        #[arg(long)]
        rate_limit: Option<f64>,
        /// Privacy mode: strip raw query text/labels from all persisted query logs.
        #[arg(long, default_value_t = false)]
        redact_queries: bool,
    },
}

#[derive(Debug, Deserialize)]
struct IngestItem {
    doc_id: String,
    vector: Vec<f32>,
    #[serde(default)]
    metadata: Value,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{} {err}", "error:".bright_red().bold());
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    let Some(command) = cli.command else {
        return shell::run_shell(cli.db);
    };

    match command {
        Commands::Shell => shell::run_shell(cli.db),

        Commands::Init { path, metric } => {
            validate_safe_path(&path)?;
            let metric_kind = MetricKind::from_str(&metric).map_err(|e| e.to_string())?;
            let db = AakiDb::open_with_metric(&path, metric_kind).map_err(|e| e.to_string())?;
            let meta = db.meta().map_err(|e| e.to_string())?;
            println!(
                "{} Initialized aakiDB at '{}' (metric={}, version=v{}, encrypted={})",
                "✓".green().bold(),
                db.path().display(),
                meta.default_metric,
                meta.current_version,
                meta.encryption_enabled
            );
            Ok(())
        }

        Commands::Ingest { file, model } => {
            validate_safe_path(&file)?;
            let (model_name, model_version) = parse_model_spec(&model);
            let items = load_ingest_file(&file)?;
            if items.is_empty() {
                return Err(format!("no records found in '{}'", file.display()));
            }

            let mut db = AakiDb::open(&cli.db).map_err(|e| e.to_string())?;
            let mut inserted = 0usize;
            let mut updated = 0usize;
            let mut warnings_count = 0usize;
            let mut first_ver: Option<VersionId> = None;
            let mut last_ver: VersionId = 0;

            for item in items {
                let receipt = db
                    .upsert(
                        item.doc_id,
                        item.vector,
                        model_name.clone(),
                        model_version.clone(),
                        item.metadata,
                    )
                    .map_err(|e| e.to_string())?;

                if first_ver.is_none() {
                    first_ver = Some(receipt.version_id);
                }
                last_ver = receipt.version_id;

                match receipt.op {
                    MutationOp::Insert => inserted += 1,
                    MutationOp::Update => updated += 1,
                    MutationOp::Delete => {}
                }

                for warn in &receipt.warnings {
                    warnings_count += 1;
                    println!(
                        "  {} [v{}] doc '{}': {:?}",
                        "FINGERPRINT WARNING:".yellow().bold(),
                        receipt.version_id,
                        receipt.doc_id,
                        warn
                    );
                }
            }

            let start_v = first_ver.unwrap_or(last_ver);
            println!(
                "{} Ingested {} inserted, {} updated (model={}:{}, versions=v{}..=v{}, warnings={})",
                "✓".green().bold(),
                inserted,
                updated,
                model_name,
                model_version,
                start_v,
                last_ver,
                warnings_count
            );
            Ok(())
        }

        Commands::Delete { doc_id } => {
            let mut db = AakiDb::open(&cli.db).map_err(|e| e.to_string())?;
            let receipt = db.delete(&doc_id).map_err(|e| e.to_string())?;
            println!(
                "{} Tombstoned '{}' at v{} (internal_id={})",
                "✓".green().bold(),
                receipt.doc_id,
                receipt.version_id,
                receipt.internal_id
            );
            Ok(())
        }

        Commands::Query {
            vector,
            k,
            ef,
            metric,
            at_version,
            label,
            redact_queries,
        } => {
            let query_vec: Vec<f32> = serde_json::from_str(&vector)
                .map_err(|e| format!("failed to parse --vector JSON array: {e}"))?;
            let metric_opt = match metric {
                Some(m) => Some(MetricKind::from_str(&m).map_err(|e| e.to_string())?),
                None => None,
            };

            let db = AakiDb::open(&cli.db).map_err(|e| e.to_string())?;
            let rec = ForensicsEngine::execute_and_record_with_options(
                &db,
                &query_vec,
                k,
                Some(ef),
                metric_opt,
                at_version,
                RecordOptions {
                    label,
                    redact_metadata: redact_queries,
                },
            )
            .map_err(|e| e.to_string())?;

            println!(
                "  {} {}",
                "Recorded Query ID:".dimmed(),
                rec.query_id.bright_green().bold()
            );
            render::render_hits(
                "HNSW SEARCH RESULTS",
                rec.index_version,
                &rec.metric.to_string(),
                rec.ef_search,
                &rec.hits,
                &rec.stats,
            );
            Ok(())
        }

        Commands::Replay {
            query_id,
            at_version,
            ef,
            metric,
            k,
            record,
        } => {
            let metric_opt = match metric {
                Some(m) => Some(MetricKind::from_str(&m).map_err(|e| e.to_string())?),
                None => None,
            };
            let db = AakiDb::open(&cli.db).map_err(|e| e.to_string())?;
            let res = ForensicsEngine::replay(
                &db,
                &query_id,
                &ReplayOptions {
                    at_version,
                    ef_search: ef,
                    metric: metric_opt,
                    k,
                    record_replay: record,
                },
            )
            .map_err(|e| e.to_string())?;
            render::render_replay(&res);
            Ok(())
        }

        Commands::Diff {
            query_id,
            from_version,
            to_version,
            ef,
            metric,
        } => {
            let metric_opt = match metric {
                Some(m) => Some(MetricKind::from_str(&m).map_err(|e| e.to_string())?),
                None => None,
            };
            let db = AakiDb::open(&cli.db).map_err(|e| e.to_string())?;
            let report = ForensicsEngine::diff_versions(
                &db,
                &query_id,
                from_version,
                to_version,
                ef,
                metric_opt,
            )
            .map_err(|e| e.to_string())?;
            render::render_diff(&report);
            Ok(())
        }

        Commands::Audit {
            query_id,
            verify_integrity,
        } => {
            let db = AakiDb::open(&cli.db).map_err(|e| e.to_string())?;
            let report = ForensicsEngine::audit(&db, &query_id).map_err(|e| e.to_string())?;
            render::render_audit(&report);
            if verify_integrity {
                let integrity = db.verify_integrity().map_err(|e| e.to_string())?;
                render::render_integrity(&integrity);
                if !integrity.valid {
                    return Err("integrity verification failed".to_string());
                }
            }
            Ok(())
        }

        Commands::Verify => {
            let db = AakiDb::open(&cli.db).map_err(|e| e.to_string())?;
            let integrity = db.verify_integrity().map_err(|e| e.to_string())?;
            render::render_integrity(&integrity);
            if !integrity.valid {
                return Err("integrity verification failed".to_string());
            }
            Ok(())
        }

        Commands::Explain { query_id } => {
            let db = AakiDb::open(&cli.db).map_err(|e| e.to_string())?;
            let explanation =
                ForensicsEngine::explain(&db, &query_id).map_err(|e| e.to_string())?;
            let anomalies = ForensicsEngine::detect_anomalies(
                &db,
                &query_id,
                AnomalyThresholds::default(),
            )
            .map_err(|e| e.to_string())?;
            render::render_explain(&explanation, &anomalies);
            Ok(())
        }

        Commands::History { queries } => {
            let db = AakiDb::open(&cli.db).map_err(|e| e.to_string())?;
            if queries {
                let list = ForensicsEngine::list_queries(&db).map_err(|e| e.to_string())?;
                render::render_query_history(&list);
            } else {
                let history = db.version_history().map_err(|e| e.to_string())?;
                render::render_version_history(&history);
            }
            Ok(())
        }

        Commands::Serve {
            host,
            port,
            api_keys,
            dev_no_auth,
            tls_cert,
            tls_key,
            rate_limit,
            redact_queries,
        } => {
            let mut key_store = ApiKeyStore::new();
            for spec in &api_keys {
                key_store.add_key_spec(spec)?;
            }
            let config = ServerConfig {
                db_path: cli.db,
                host,
                port,
                auth: AuthConfig {
                    dev_no_auth,
                    key_store,
                },
                tls_cert,
                tls_key,
                max_body_bytes: DEFAULT_MAX_BODY_BYTES,
                rate_limit_rps: rate_limit,
                rate_limit_burst: 60,
                redact_queries,
            };
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("failed to start tokio runtime: {e}"))?;
            rt.block_on(aakidb_server::serve(config))
                .map_err(|e| e.to_string())?;
            Ok(())
        }
    }
}

/// Rejects path traversal (`..`) segments in user-provided filesystem paths.
fn validate_safe_path(path: &Path) -> Result<(), String> {
    for component in path.components() {
        if matches!(component, Component::ParentDir) {
            return Err(format!(
                "unsafe path '{}': parent directory traversal ('..') is disallowed",
                path.display()
            ));
        }
    }
    Ok(())
}

pub(crate) fn parse_model_spec(spec: &str) -> (String, String) {
    match spec.split_once(':') {
        Some((name, ver)) if !name.is_empty() && !ver.is_empty() => {
            (name.to_string(), ver.to_string())
        }
        _ => (spec.to_string(), "v1".to_string()),
    }
}

fn load_ingest_file(path: &Path) -> Result<Vec<IngestItem>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    if trimmed.starts_with('[') {
        serde_json::from_str::<Vec<IngestItem>>(trimmed)
            .map_err(|e| format!("failed to parse JSON array in '{}': {e}", path.display()))
    } else {
        let mut items = Vec::new();
        for (idx, line) in raw.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let item: IngestItem = serde_json::from_str(line).map_err(|e| {
                format!(
                    "failed to parse JSONL line {} in '{}': {e}",
                    idx + 1,
                    path.display()
                )
            })?;
            items.push(item);
        }
        Ok(items)
    }
}
