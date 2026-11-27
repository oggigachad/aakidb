#![forbid(unsafe_code)]
//! Standalone binary entrypoint for `aakidb-server` with both CLI flags and
//! an interactive startup prompt when launched directly without auth flags.

use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use aakidb_server::auth::{ApiKeyStore, AuthConfig, Role};
use aakidb_server::{ServerConfig, DEFAULT_MAX_BODY_BYTES};
use clap::Parser;
use colored::Colorize;

#[derive(Parser)]
#[command(
    name = "aakidb-server",
    version,
    about = "Async Axum REST API & Web Forensic Studio server for aakiDB"
)]
struct ServerArgs {
    /// Path to the aakiDB database directory.
    #[arg(long, env = "AAKIDB_PATH", default_value = ".aakidb")]
    db: PathBuf,

    /// Host interface to bind to.
    #[arg(long, env = "AAKIDB_HOST", default_value = "127.0.0.1")]
    host: String,

    /// TCP port to listen on.
    #[arg(long, env = "AAKIDB_PORT", default_value_t = 8080)]
    port: u16,

    /// Scoped API key(s) in `role:secret` format (repeatable).
    #[arg(long = "api-key", env = "AAKIDB_API_KEYS", value_delimiter = ',')]
    api_keys: Vec<String>,

    /// Allow unauthenticated access ONLY when bound to 127.0.0.1 / ::1.
    #[arg(long, env = "AAKIDB_DEV_NO_AUTH", default_value_t = false)]
    dev_no_auth: bool,

    /// Optional PEM TLS certificate path for pure-Rust rustls HTTPS.
    #[arg(long, env = "AAKIDB_TLS_CERT")]
    tls_cert: Option<PathBuf>,

    /// Optional PEM TLS private key path for pure-Rust rustls HTTPS.
    #[arg(long, env = "AAKIDB_TLS_KEY")]
    tls_key: Option<PathBuf>,

    /// Optional per-key rate limit in requests per second.
    #[arg(long, env = "AAKIDB_RATE_LIMIT_RPS")]
    rate_limit: Option<f64>,

    /// Privacy mode: strip raw query text/labels from all persisted query logs.
    #[arg(long, env = "AAKIDB_REDACT_QUERIES", default_value_t = false)]
    redact_queries: bool,

    /// Force the interactive startup wizard prompt.
    #[arg(long, default_value_t = false)]
    interactive: bool,
}

fn prompt_line(label: &str, default: &str) -> io::Result<String> {
    print!("  {} [{}]: ", label.cyan(), default.dimmed());
    io::stdout().flush()?;
    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let trimmed = input.trim();
    if trimmed.is_empty() {
        Ok(default.to_string())
    } else {
        Ok(trimmed.to_string())
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let mut args = ServerArgs::parse();

    let needs_wizard = args.interactive
        || (!args.dev_no_auth && args.api_keys.is_empty() && io::stdin().is_terminal());

    let mut key_store = ApiKeyStore::new();

    if needs_wizard {
        println!(
            "\n{}",
            "╔══════════════════════════════════════════════════════════╗"
                .bright_cyan()
        );
        println!(
            "{}",
            "║     aakiDB Server — Interactive Launch Configuration     ║"
                .bright_cyan()
                .bold()
        );
        println!(
            "{}\n",
            "╚══════════════════════════════════════════════════════════╝"
                .bright_cyan()
        );

        match run_wizard(&mut args, &mut key_store) {
            Ok(()) => {}
            Err(err) => {
                eprintln!("{} {err}", "setup error:".bright_red().bold());
                return ExitCode::FAILURE;
            }
        }
    } else {
        for spec in &args.api_keys {
            let spec = spec.trim();
            if spec.is_empty() {
                continue;
            }
            if let Err(err) = key_store.add_key_spec(spec) {
                eprintln!("{} {err}", "config error:".bright_red().bold());
                return ExitCode::FAILURE;
            }
        }
    }

    let config = ServerConfig {
        db_path: args.db,
        host: args.host,
        port: args.port,
        auth: AuthConfig {
            dev_no_auth: args.dev_no_auth,
            key_store,
        },
        tls_cert: args.tls_cert,
        tls_key: args.tls_key,
        max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        rate_limit_rps: args.rate_limit,
        rate_limit_burst: 60,
        redact_queries: args.redact_queries,
    };

    match aakidb_server::serve(config).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{} {err}", "aakidb-server error:".bright_red().bold());
            ExitCode::FAILURE
        }
    }
}

fn run_wizard(args: &mut ServerArgs, key_store: &mut ApiKeyStore) -> Result<(), String> {
    let db_str = prompt_line("Database path", &args.db.display().to_string())
        .map_err(|e| e.to_string())?;
    args.db = PathBuf::from(db_str);

    args.host = prompt_line("Bind host", &args.host).map_err(|e| e.to_string())?;
    let port_str = prompt_line("Port", &args.port.to_string()).map_err(|e| e.to_string())?;
    args.port = port_str
        .parse::<u16>()
        .map_err(|_| format!("invalid port '{port_str}'"))?;

    println!("\n  {}", "Authentication Mode:".bold());
    println!("    {} Local Dev (no auth, 127.0.0.1 only)", "[1]".green().bold());
    println!("    {} Production (require Bearer Admin API key)", "[2]".yellow().bold());
    let mode = prompt_line("Select mode (1 or 2)", "1").map_err(|e| e.to_string())?;

    if mode == "2" {
        args.dev_no_auth = false;
        let secret = prompt_line("Enter Admin API key secret", "aakidb-admin-secret")
            .map_err(|e| e.to_string())?;
        key_store.add_key(Role::Admin, &secret)?;
        println!(
            "  {} Admin API key hashed with Argon2id (plaintext discarded).",
            "✓".green().bold()
        );
    } else {
        args.dev_no_auth = true;
    }

    let redact = prompt_line("Redact query labels/PII? (y/N)", "N").map_err(|e| e.to_string())?;
    args.redact_queries = redact.eq_ignore_ascii_case("y") || redact.eq_ignore_ascii_case("yes");

    println!();
    Ok(())
}
