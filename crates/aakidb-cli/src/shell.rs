//! Interactive forensic REPL shell for `aakidb.exe` / `aakidb shell`.

use std::io::{self, Write};
use std::path::PathBuf;
use std::str::FromStr;

use aakidb_core::{AakiDb, MetricKind, VersionId};
use aakidb_forensics::{AnomalyThresholds, ForensicsEngine, RecordOptions, ReplayOptions};
use aakidb_server::auth::{ApiKeyStore, AuthConfig};
use aakidb_server::{ServerConfig, DEFAULT_MAX_BODY_BYTES};
use colored::Colorize;
use serde_json::json;

use crate::render;

/// Runs the interactive forensic shell against `db_path`.
pub fn run_shell(mut db_path: PathBuf) -> Result<(), String> {
    let mut db = AakiDb::open(&db_path).map_err(|e| e.to_string())?;
    let meta = db.meta().map_err(|e| e.to_string())?;

    println!(
        "\n{}",
        "╔══════════════════════════════════════════════════════════════╗".bright_cyan()
    );
    println!(
        "{}",
        format!(
            "║  aakiDB v{} — Interactive Forensic Vector Database Shell   ║",
            env!("CARGO_PKG_VERSION")
        )
        .bright_cyan()
        .bold()
    );
    println!(
        "{}",
        "╚══════════════════════════════════════════════════════════════╝".bright_cyan()
    );
    println!(
        "  {} {}  |  {} v{}  |  {} {}  |  {} {}",
        "DB:".dimmed(),
        db.path().display().to_string().bold(),
        "MVCC:".dimmed(),
        meta.current_version,
        "Metric:".dimmed(),
        meta.default_metric,
        "AEAD:".dimmed(),
        if meta.encryption_enabled { "ON" } else { "OFF" }
    );
    println!(
        "  Type {} for commands, {} for a 1-click Silent RAG Failure walkthrough, {} to launch the Web Studio, or {} to quit.\n",
        "'help'".green().bold(),
        "'demo'".yellow().bold(),
        "'serve 8080'".cyan().bold(),
        "'exit'".dimmed()
    );

    let stdin = io::stdin();
    let mut line = String::new();

    loop {
        let ver = db.current_version().unwrap_or(0);
        print!("{} ", format!("aakidb [v{ver}]>").bright_cyan().bold());
        io::stdout().flush().map_err(|e| e.to_string())?;

        line.clear();
        let n = stdin.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            println!();
            break;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let tokens = split_tokens(trimmed);
        if tokens.is_empty() {
            continue;
        }

        match tokens[0].to_ascii_lowercase().as_str() {
            "exit" | "quit" | "q" => {
                println!("Goodbye!");
                break;
            }
            "help" | "?" => print_help(),
            "status" | "info" => {
                if let Ok(m) = db.meta() {
                    println!(
                        "  DB: {} | MVCC: v{} | HNSW Nodes: {} | Metric: {} | AEAD: {}",
                        db.path().display(),
                        m.current_version,
                        db.hnsw().node_count(),
                        m.default_metric,
                        m.encryption_enabled
                    );
                }
            }
            "init" => {
                if tokens.len() < 2 {
                    println!("Usage: init <path> [cosine|l2|dot]");
                    continue;
                }
                let new_path = PathBuf::from(&tokens[1]);
                let metric = if tokens.len() >= 3 {
                    match MetricKind::from_str(&tokens[2]) {
                        Ok(m) => m,
                        Err(e) => {
                            println!("{} {e}", "error:".red().bold());
                            continue;
                        }
                    }
                } else {
                    MetricKind::Cosine
                };
                match AakiDb::open_with_metric(&new_path, metric) {
                    Ok(new_db) => {
                        db_path = new_path;
                        db = new_db;
                        println!("{} Switched to DB '{}'", "✓".green().bold(), db.path().display());
                    }
                    Err(e) => println!("{} {e}", "error:".red().bold()),
                }
            }
            "upsert" => {
                if tokens.len() < 3 {
                    println!("Usage: upsert <doc_id> <[f32,...]> [model:version]");
                    continue;
                }
                let doc_id = tokens[1].clone();
                let vec: Vec<f32> = match serde_json::from_str(&tokens[2]) {
                    Ok(v) => v,
                    Err(e) => {
                        println!("{} invalid vector JSON: {e}", "error:".red().bold());
                        continue;
                    }
                };
                let (model_name, model_ver) = tokens
                    .get(3)
                    .map(|s| crate::parse_model_spec(s))
                    .unwrap_or_else(|| ("default-model".to_string(), "v1".to_string()));
                match db.upsert(doc_id, vec, model_name, model_ver, json!({})) {
                    Ok(r) => {
                        println!(
                            "{} {:?} '{}' at v{} (internal_id={}, warnings={})",
                            "✓".green().bold(),
                            r.op,
                            r.doc_id,
                            r.version_id,
                            r.internal_id,
                            r.warnings.len()
                        );
                        for w in &r.warnings {
                            println!("  {} {:?}", "DRIFT WARNING:".yellow().bold(), w);
                        }
                    }
                    Err(e) => println!("{} {e}", "error:".red().bold()),
                }
            }
            "delete" => {
                if tokens.len() < 2 {
                    println!("Usage: delete <doc_id>");
                    continue;
                }
                match db.delete(&tokens[1]) {
                    Ok(r) => println!(
                        "{} Tombstoned '{}' at v{}",
                        "✓".green().bold(),
                        r.doc_id,
                        r.version_id
                    ),
                    Err(e) => println!("{} {e}", "error:".red().bold()),
                }
            }
            "query" => {
                if tokens.len() < 2 {
                    println!("Usage: query <[f32,...]> [k=5] [ef=50] [label]");
                    continue;
                }
                let vec: Vec<f32> = match serde_json::from_str(&tokens[1]) {
                    Ok(v) => v,
                    Err(e) => {
                        println!("{} invalid vector JSON: {e}", "error:".red().bold());
                        continue;
                    }
                };
                let k = tokens.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
                let ef = tokens.get(3).and_then(|s| s.parse().ok()).unwrap_or(50);
                let label = tokens.get(4).cloned();
                match ForensicsEngine::execute_and_record_with_options(
                    &db,
                    &vec,
                    k,
                    Some(ef),
                    None,
                    None,
                    RecordOptions {
                        label,
                        redact_metadata: false,
                    },
                ) {
                    Ok(rec) => {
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
                    }
                    Err(e) => println!("{} {e}", "error:".red().bold()),
                }
            }
            "replay" => {
                if tokens.len() < 2 {
                    println!("Usage: replay <query_id> [at_version] [ef]");
                    continue;
                }
                let at_version = tokens.get(2).and_then(|s| s.parse::<VersionId>().ok());
                let ef = tokens.get(3).and_then(|s| s.parse::<usize>().ok());
                match ForensicsEngine::replay(
                    &db,
                    &tokens[1],
                    &ReplayOptions {
                        at_version,
                        ef_search: ef,
                        ..ReplayOptions::default()
                    },
                ) {
                    Ok(res) => render::render_replay(&res),
                    Err(e) => println!("{} {e}", "error:".red().bold()),
                }
            }
            "diff" => {
                if tokens.len() < 4 {
                    println!("Usage: diff <query_id> <from_version> <to_version>");
                    continue;
                }
                let (Ok(from_v), Ok(to_v)) = (
                    tokens[2].parse::<VersionId>(),
                    tokens[3].parse::<VersionId>(),
                ) else {
                    println!("{} from_version and to_version must be integers", "error:".red().bold());
                    continue;
                };
                match ForensicsEngine::diff_versions(&db, &tokens[1], from_v, to_v, None, None) {
                    Ok(rep) => render::render_diff(&rep),
                    Err(e) => println!("{} {e}", "error:".red().bold()),
                }
            }
            "audit" => {
                if tokens.len() < 2 {
                    println!("Usage: audit <query_id>");
                    continue;
                }
                match ForensicsEngine::audit(&db, &tokens[1]) {
                    Ok(rep) => render::render_audit(&rep),
                    Err(e) => println!("{} {e}", "error:".red().bold()),
                }
            }
            "explain" => {
                if tokens.len() < 2 {
                    println!("Usage: explain <query_id>");
                    continue;
                }
                match (
                    ForensicsEngine::explain(&db, &tokens[1]),
                    ForensicsEngine::detect_anomalies(&db, &tokens[1], AnomalyThresholds::default()),
                ) {
                    (Ok(exp), Ok(anom)) => render::render_explain(&exp, &anom),
                    (Err(e), _) | (_, Err(e)) => println!("{} {e}", "error:".red().bold()),
                }
            }
            "verify" => match db.verify_integrity() {
                Ok(rep) => render::render_integrity(&rep),
                Err(e) => println!("{} {e}", "error:".red().bold()),
            },
            "history" => match db.version_history() {
                Ok(h) => render::render_version_history(&h),
                Err(e) => println!("{} {e}", "error:".red().bold()),
            },
            "queries" => match ForensicsEngine::list_queries(&db) {
                Ok(q) => render::render_query_history(&q),
                Err(e) => println!("{} {e}", "error:".red().bold()),
            },
            "demo" => {
                if let Err(e) = run_builtin_demo(&mut db) {
                    println!("{} {e}", "demo error:".red().bold());
                }
            }
            "serve" => {
                let port: u16 = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(8080);
                println!(
                    "{} Starting Forensic Web Studio on http://127.0.0.1:{port} (Ctrl+C to stop)...",
                    "→".cyan().bold()
                );
                // Drop handle before server opens the same redb lock.
                drop(db);
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| e.to_string())?;
                let res = rt.block_on(aakidb_server::serve(ServerConfig {
                    db_path: db_path.clone(),
                    host: "127.0.0.1".to_string(),
                    port,
                    auth: AuthConfig {
                        dev_no_auth: true,
                        key_store: ApiKeyStore::new(),
                    },
                    tls_cert: None,
                    tls_key: None,
                    max_body_bytes: DEFAULT_MAX_BODY_BYTES,
                    rate_limit_rps: None,
                    rate_limit_burst: 60,
                    redact_queries: false,
                }));
                if let Err(e) = res {
                    println!("{} {e}", "server error:".red().bold());
                }
                db = AakiDb::open(&db_path).map_err(|e| e.to_string())?;
            }
            other => {
                println!(
                    "Unknown command '{}'. Type {} to see available commands.",
                    other.yellow(),
                    "'help'".green()
                );
            }
        }
    }

    Ok(())
}

fn run_builtin_demo(db: &mut AakiDb) -> Result<(), String> {
    println!("\n{}", "=== Running Built-in Silent RAG Failure Demo ===".yellow().bold());
    db.upsert("refund_policy", vec![0.99, 0.10, 0.0, 0.0], "text-embedding-3-small", "v1", json!({}))
        .map_err(|e| e.to_string())?;
    db.upsert("billing_faq", vec![0.85, 0.52, 0.0, 0.0], "text-embedding-3-small", "v1", json!({}))
        .map_err(|e| e.to_string())?;
    db.upsert("support_hours", vec![0.60, 0.80, 0.0, 0.0], "text-embedding-3-small", "v1", json!({}))
        .map_err(|e| e.to_string())?;
    let v_base = db.current_version().map_err(|e| e.to_string())?;

    let q = ForensicsEngine::execute_and_record(
        db,
        &[1.0, 0.0, 0.0, 0.0],
        3,
        Some(32),
        None,
        None,
        Some("How do I get a refund?".to_string()),
    )
    .map_err(|e| e.to_string())?;

    // Inject model drift + delete + noisy insert
    db.upsert("refund_policy", vec![-0.80, 0.20, 0.55, 0.0], "text-embedding-3-small", "v2", json!({}))
        .map_err(|e| e.to_string())?;
    db.upsert("promo_banner", vec![0.96, 0.28, 0.0, 0.0], "text-embedding-3-small", "v2", json!({}))
        .map_err(|e| e.to_string())?;
    db.delete("billing_faq").map_err(|e| e.to_string())?;
    let v_after = db.current_version().map_err(|e| e.to_string())?;

    let diff = ForensicsEngine::diff_versions(db, &q.query_id, v_base, v_after, None, None)
        .map_err(|e| e.to_string())?;
    render::render_diff(&diff);

    let audit = ForensicsEngine::audit(db, &q.query_id).map_err(|e| e.to_string())?;
    render::render_audit(&audit);

    let integrity = db.verify_integrity().map_err(|e| e.to_string())?;
    render::render_integrity(&integrity);
    Ok(())
}

fn print_help() {
    println!("\n{}", "Available Interactive Commands:".bold().cyan());
    println!("  {:<42} {}", "status", "Show DB path, MVCC version, nodes, metric");
    println!("  {:<42} {}", "init <path> [cosine|l2|dot]", "Create or switch to a database directory");
    println!("  {:<42} {}", "upsert <id> <[v1,v2,...]> [model:ver]", "Insert or update a vector");
    println!("  {:<42} {}", "delete <doc_id>", "Tombstone a document at a new MVCC version");
    println!("  {:<42} {}", "query <[v1,v2,...]> [k] [ef] [label]", "Run & record HNSW search");
    println!("  {:<42} {}", "replay <query_id> [at_ver] [ef]", "Time-travel replay a recorded query");
    println!("  {:<42} {}", "diff <query_id> <from_v> <to_v>", "Forensic diff with root-cause attribution");
    println!("  {:<42} {}", "audit <query_id>", "Audit HNSW Recall@K vs. exact search");
    println!("  {:<42} {}", "explain <query_id>", "Rank margins, provenance & anomaly alerts");
    println!("  {:<42} {}", "verify", "Verify SHA-256 chain & BLAKE3 payloads");
    println!("  {:<42} {}", "history / queries", "List MVCC mutations or recorded queries");
    println!("  {:<42} {}", "demo", "Run built-in Silent RAG Failure walkthrough");
    println!("  {:<42} {}", "serve [port]", "Launch Web Forensic Studio & REST API");
    println!("  {:<42} {}", "exit", "Quit the interactive shell\n");
}

/// Splits a shell line into tokens, preserving `[...]` JSON arrays and `"..."` quoted strings.
fn split_tokens(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut bracket_depth = 0usize;

    for ch in input.chars() {
        match ch {
            '"' if bracket_depth == 0 => {
                in_quotes = !in_quotes;
            }
            '[' if !in_quotes => {
                bracket_depth += 1;
                cur.push(ch);
            }
            ']' if !in_quotes => {
                bracket_depth = bracket_depth.saturating_sub(1);
                cur.push(ch);
            }
            c if c.is_whitespace() && !in_quotes && bracket_depth == 0 => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}
