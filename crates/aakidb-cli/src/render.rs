//! Cross-platform Unicode table and ANSI color renderers for `aakidb-cli`.

use aakidb_core::{IntegrityReport, SearchHit, TraversalStats, VersionId, VersionLogEntry};
use aakidb_forensics::{
    Anomaly, AnomalySeverity, RankChange, RecallAuditReport, RecordedQuery, ReplayResult,
    RetrievalDiffReport, RetrievalExplanation, RootCauseHint,
};
use colored::Colorize;
use comfy_table::presets::UTF8_FULL;
use comfy_table::{Cell, ContentArrangement, Table};

fn new_table(headers: &[&str]) -> Table {
    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(headers.iter().map(|h| Cell::new(*h)));
    table
}

/// Renders a top-K hits table along with traversal stats.
pub fn render_hits(
    title: &str,
    version: VersionId,
    metric: &str,
    ef_search: usize,
    hits: &[SearchHit],
    stats: &TraversalStats,
) {
    println!("\n{}", title.bold().cyan());
    println!(
        "  {} v{}  |  {} {}  |  {} {}  |  {} {} µs",
        "Version:".dimmed(),
        version.to_string().bold(),
        "Metric:".dimmed(),
        metric.bold(),
        "ef_search:".dimmed(),
        ef_search.to_string().bold(),
        "Latency:".dimmed(),
        stats.elapsed_micros
    );

    if hits.is_empty() {
        println!("  {}", "(no visible hits at this snapshot)".yellow());
    } else {
        let mut table = new_table(&["Rank", "Doc ID", "Distance", "Internal ID"]);
        for hit in hits {
            table.add_row(vec![
                format!("#{}", hit.rank),
                hit.doc_id.clone(),
                format!("{:.6}", hit.distance),
                hit.internal_id.to_string(),
            ]);
        }
        println!("{table}");
    }

    println!(
        "  {} hops={}  dist_calcs={}  evaluated={}  mvcc_bridges={}  entry_layer={}",
        "Traversal:".dimmed(),
        stats.hops,
        stats.distance_computations,
        stats.candidates_evaluated,
        stats.invisible_nodes_traversed,
        stats.entry_layer
    );
}

/// Renders a color-coded [`RetrievalDiffReport`] with root-cause attribution tags.
pub fn render_diff(report: &RetrievalDiffReport) {
    println!(
        "\n{}  {}",
        "RETRIEVAL DIFF".bold().cyan(),
        report.query_id.dimmed()
    );
    println!(
        "  {} v{} -> v{}  |  {} {} -> {}  |  {} {} -> {}  |  {} {:.1}%",
        "Versions:".dimmed(),
        report.from_version.to_string().bold(),
        report.to_version.to_string().bold(),
        "Metric:".dimmed(),
        report.from_metric,
        report.to_metric,
        "ef:".dimmed(),
        report.from_ef_search,
        report.to_ef_search,
        "Top-K Overlap:".dimmed(),
        report.overlap_ratio * 100.0
    );

    let mut table = new_table(&[
        "Delta",
        "Doc ID",
        "Rank (From -> To)",
        "Dist Delta",
        "Root Cause Attribution",
    ]);

    for entry in &report.entries {
        let delta_str = match entry.rank_change {
            RankChange::Promoted(n) => format!("+{n}").green().bold().to_string(),
            RankChange::Demoted(n) => format!("-{n}").red().bold().to_string(),
            RankChange::New => "NEW".bright_cyan().bold().to_string(),
            RankChange::Dropped => "DROPPED".bright_red().bold().to_string(),
            RankChange::Unchanged => "=".dimmed().to_string(),
        };

        let from_r = entry
            .from_rank
            .map_or_else(|| "—".to_string(), |r| format!("#{r}"));
        let to_r = entry
            .to_rank
            .map_or_else(|| "—".to_string(), |r| format!("#{r}"));
        let rank_transition = format!("{from_r} -> {to_r}");

        let dist_delta_str = match entry.distance_delta {
            Some(d) if d.abs() < 1e-6 => "0.0000".dimmed().to_string(),
            Some(d) if d < 0.0 => format!("{d:+.4}").green().to_string(),
            Some(d) => format!("{d:+.4}").red().to_string(),
            None => "—".dimmed().to_string(),
        };

        let causes_str = if entry.root_causes.is_empty() {
            "unchanged".dimmed().to_string()
        } else {
            entry
                .root_causes
                .iter()
                .map(format_cause_tag)
                .collect::<Vec<_>>()
                .join("; ")
        };

        table.add_row(vec![
            delta_str,
            entry.doc_id.clone(),
            rank_transition,
            dist_delta_str,
            causes_str,
        ]);
    }
    println!("{table}");

    if !report.summary_causes.is_empty() {
        println!("{}", "Detected Root Causes:".bold().yellow());
        for cause in &report.summary_causes {
            println!("  {} {cause}", "•".yellow());
        }
    }
}

fn format_cause_tag(hint: &RootCauseHint) -> String {
    match hint {
        RootCauseHint::EmbeddingModelChanged {
            from_model,
            to_model,
            at_version,
        } => format!(
            "{} {from_model} -> {to_model} (v{at_version})",
            "[MODEL DRIFT]".bright_magenta().bold()
        ),
        RootCauseHint::DocumentUpdated { at_version, .. } => {
            format!("{} vector updated (v{at_version})", "[UPDATED]".yellow().bold())
        }
        RootCauseHint::DocumentDeleted { at_version } => {
            format!("{} deleted (v{at_version})", "[DELETED]".red().bold())
        }
        RootCauseHint::DocumentInserted { at_version } => {
            format!("{} inserted (v{at_version})", "[INSERTED]".green().bold())
        }
        RootCauseHint::HnswApproximationMiss {
            exact_rank,
            ef_search,
        } => format!(
            "{} exact #{exact_rank} (ef={ef_search})",
            "[HNSW MISS]".bright_red().bold()
        ),
        RootCauseHint::MetricChanged { from, to } => {
            format!("{} {from} -> {to}", "[METRIC]".cyan().bold())
        }
        RootCauseHint::EfSearchChanged { from, to } => {
            format!("{} {from} -> {to}", "[EF_SEARCH]".cyan().bold())
        }
        RootCauseHint::NeighborDisplacement => {
            format!("{} shifted by neighbors", "[DISPLACED]".dimmed())
        }
    }
}

/// Renders a [`RecallAuditReport`] comparing HNSW vs. Exact brute-force search.
pub fn render_audit(report: &RecallAuditReport) {
    println!(
        "\n{}  {}",
        "RECALL AUDIT (HNSW vs. EXACT)".bold().cyan(),
        report.query_id.dimmed()
    );

    let recall_pct = report.recall_at_k * 100.0;
    let recall_colored = if report.recall_at_k >= 0.90 {
        format!("{recall_pct:.1}%").green().bold()
    } else if report.recall_at_k >= 0.70 {
        format!("{recall_pct:.1}%").yellow().bold()
    } else {
        format!("{recall_pct:.1}%").red().bold()
    };

    println!(
        "  {} {}  |  {} {:.1}%  |  {} v{}  |  {} {}  |  {} {:.2}x fewer dist calcs",
        format!("Recall@{}:", report.k).dimmed(),
        recall_colored,
        format!("Precision@{}:", report.k).dimmed(),
        report.precision_at_k * 100.0,
        "Version:".dimmed(),
        report.index_version,
        "ef_search:".dimmed(),
        report.ef_search,
        "Efficiency:".dimmed(),
        report.distance_reduction_ratio
    );

    let mut table = new_table(&[
        "Rank",
        "HNSW Doc ID",
        "HNSW Dist",
        "Exact Doc ID",
        "Exact Dist",
    ]);
    let rows = report.hnsw_hits.len().max(report.exact_hits.len());
    for i in 0..rows {
        let h = report.hnsw_hits.get(i);
        let e = report.exact_hits.get(i);
        table.add_row(vec![
            format!("#{}", i + 1),
            h.map_or_else(|| "—".to_string(), |x| x.doc_id.clone()),
            h.map_or_else(|| "—".to_string(), |x| format!("{:.6}", x.distance)),
            e.map_or_else(|| "—".to_string(), |x| x.doc_id.clone()),
            e.map_or_else(|| "—".to_string(), |x| format!("{:.6}", x.distance)),
        ]);
    }
    println!("{table}");

    if report.missed_by_hnsw.is_empty() {
        println!("  {}", "✓ HNSW matched 100% of exact top-K hits.".green().bold());
    } else {
        println!("{}", "Exact Top-K Hits Missed by HNSW:".red().bold());
        for missed in &report.missed_by_hnsw {
            println!(
                "  {} exact #{} '{}' (distance {:.6})",
                "✗".red().bold(),
                missed.exact_rank,
                missed.doc_id.bold(),
                missed.exact_distance
            );
        }
    }
}

/// Renders a [`ReplayResult`] with any detected drift warnings.
pub fn render_replay(res: &ReplayResult) {
    render_hits(
        &format!(
            "QUERY REPLAY ({} -> v{})",
            res.original_query_id, res.replayed_version
        ),
        res.replayed_version,
        res.metric.to_string().as_str(),
        res.ef_search,
        &res.hits,
        &res.stats,
    );
    if let Some(ref new_id) = res.recorded_as {
        println!("  {} {}", "Recorded Replay ID:".dimmed(), new_id.bold());
    }
    for warn in &res.warnings {
        println!("  {} {}", "WARNING:".yellow().bold(), warn.yellow());
    }
}

/// Renders a [`RetrievalExplanation`] and any detected [`Anomaly`] alerts.
pub fn render_explain(exp: &RetrievalExplanation, anomalies: &[Anomaly]) {
    println!(
        "\n{}  {}",
        "RETRIEVAL EXPLANATION".bold().cyan(),
        exp.query_id.dimmed()
    );
    println!(
        "  {} v{}  |  {} {}  |  {} {:.6}  |  {} {}",
        "Version:".dimmed(),
        exp.index_version,
        "Metric:".dimmed(),
        exp.metric,
        "Spread:".dimmed(),
        exp.distance_spread,
        "Min Margin:".dimmed(),
        exp.min_rank_margin
            .map_or_else(|| "—".to_string(), |m| format!("{m:.6}"))
    );

    let mut table = new_table(&[
        "Rank",
        "Doc ID",
        "Distance",
        "Margin -> Next",
        "Model",
        "Created",
        "Vector Hash",
    ]);
    for hit in &exp.hits {
        table.add_row(vec![
            format!("#{}", hit.rank),
            hit.doc_id.clone(),
            format!("{:.6}", hit.distance),
            hit.margin_to_next
                .map_or_else(|| "—".to_string(), |m| format!("+{m:.6}")),
            hit.model.clone().unwrap_or_else(|| "—".to_string()),
            hit.created_version
                .map_or_else(|| "—".to_string(), |v| format!("v{v}")),
            hit.vector_hash_prefix
                .clone()
                .unwrap_or_else(|| "—".to_string()),
        ]);
    }
    println!("{table}");

    if anomalies.is_empty() {
        println!("  {}", "✓ No retrieval anomalies detected.".green());
    } else {
        println!("{}", "Detected Anomalies:".bold().yellow());
        for a in anomalies {
            let badge = match a.severity {
                AnomalySeverity::Critical => "[CRITICAL]".bright_red().bold(),
                AnomalySeverity::Warning => "[WARNING]".yellow().bold(),
                AnomalySeverity::Info => "[INFO]".cyan().bold(),
            };
            println!("  {badge} {}", a.message);
        }
    }
}

/// Renders MVCC version audit history.
pub fn render_version_history(entries: &[VersionLogEntry]) {
    println!("\n{}", "MVCC VERSION HISTORY".bold().cyan());
    if entries.is_empty() {
        println!("  {}", "(no committed mutations yet)".dimmed());
        return;
    }
    let mut table = new_table(&["Version", "Op", "Doc ID", "Internal ID", "Model", "Timestamp"]);
    for e in entries {
        let model = match (&e.model_name, &e.model_version) {
            (Some(n), Some(v)) => format!("{n}:{v}"),
            _ => "—".to_string(),
        };
        table.add_row(vec![
            format!("v{}", e.version_id),
            format!("{:?}", e.op),
            e.doc_id.clone(),
            e.internal_id.to_string(),
            model,
            e.timestamp.format("%Y-%m-%d %H:%M:%S UTC").to_string(),
        ]);
    }
    println!("{table}");
}

/// Renders recorded query history.
pub fn render_query_history(queries: &[RecordedQuery]) {
    println!("\n{}", "RECORDED QUERY HISTORY".bold().cyan());
    if queries.is_empty() {
        println!("  {}", "(no recorded queries yet)".dimmed());
        return;
    }
    let mut table = new_table(&["Query ID", "Version", "K", "ef", "Metric", "Label", "Timestamp"]);
    for q in queries {
        let label = if q.redacted {
            "[REDACTED]".dimmed().to_string()
        } else {
            q.label.clone().unwrap_or_else(|| "—".to_string())
        };
        table.add_row(vec![
            q.query_id.clone(),
            format!("v{}", q.index_version),
            q.k.to_string(),
            q.ef_search.to_string(),
            q.metric.to_string(),
            label,
            q.timestamp.format("%Y-%m-%d %H:%M:%S UTC").to_string(),
        ]);
    }
    println!("{table}");
}

/// Renders a tamper-evident [`IntegrityReport`] (SHA-256 MVCC chain + BLAKE3 vector payloads).
pub fn render_integrity(report: &IntegrityReport) {
    println!("\n{}", "TAMPER-EVIDENT INTEGRITY VERIFICATION".bold().cyan());
    let head_short: String = report.chain_head_hash.chars().take(16).collect();
    println!(
        "  {} {}  |  {} {}  |  {} {}...",
        "Versions Checked:".dimmed(),
        report.versions_checked,
        "Records Verified:".dimmed(),
        report.records_checked,
        "SHA-256 Chain Head:".dimmed(),
        head_short.bold()
    );
    if report.valid {
        println!(
            "  {}",
            "✓ INTEGRITY VERIFIED: SHA-256 audit chain and all BLAKE3 vector payloads are intact."
                .green()
                .bold()
        );
    } else {
        println!(
            "  {}",
            "✗ TAMPERING OR CORRUPTION DETECTED:".bright_red().bold()
        );
        for v in &report.violations {
            println!("    {} {v}", "•".bright_red());
        }
    }
}
