//! MVCC-versioned Hierarchical Navigable Small World (HNSW) approximate nearest-neighbor index.
//!
//! # MVCC Time-Travel Without Graph Duplication
//! Each immutable vector version is stored once as a node in the unified HNSW graph with
//! `[created_version, deleted_version)`. During search at a historical snapshot `at_version`:
//! - Non-visible nodes (tombstoned before or created after `at_version`) are **still traversed
//!   as routing bridges** so updates and deletes never partition the graph.
//! - Only nodes satisfying `is_visible_at(created_version, deleted_version, at_version)` are
//!   admitted into the returned top-K result set.
//! - Every traversal records [`TraversalStats`] (hops, distance computations, candidates
//!   evaluated, and invisible routing bridges traversed) for forensic auditing.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::time::Instant;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::distance::{DistanceMetric, MetricKind};
use crate::error::Result;
use crate::mvcc::is_visible_at;
use crate::types::{validate_vector, InternalId, SearchHit, VectorRecord, VersionId};

/// Tuning parameters for [`HnswIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HnswConfig {
    /// Max bidirectional links per node on layers `>= 1`.
    pub m: usize,
    /// Max bidirectional links per node on layer `0` (typically `2 * m`).
    pub m_max0: usize,
    /// Dynamic candidate list size during graph construction.
    pub ef_construction: usize,
    /// Default dynamic candidate list size during search.
    pub default_ef_search: usize,
    /// Primary distance metric used when constructing graph edges.
    pub metric: MetricKind,
    /// Deterministic RNG seed for reproducible layer assignment.
    pub seed: u64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            m_max0: 32,
            ef_construction: 200,
            default_ef_search: 50,
            metric: MetricKind::Cosine,
            seed: 42,
        }
    }
}

/// Fine-grained HNSW graph traversal telemetry recorded on every search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TraversalStats {
    /// Number of node expansions (graph hops) performed across all layers.
    pub hops: usize,
    /// Total vector distance computations executed.
    pub distance_computations: usize,
    /// Number of distinct graph nodes evaluated.
    pub candidates_evaluated: usize,
    /// Number of non-visible MVCC nodes traversed as routing bridges.
    pub invisible_nodes_traversed: usize,
    /// Highest HNSW layer where greedy descent began.
    pub entry_layer: usize,
    /// Wall-clock search latency in microseconds.
    pub elapsed_micros: u64,
}

/// Complete output of an MVCC-filtered HNSW search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HnswSearchOutput {
    /// MVCC snapshot version queried.
    pub version_id: VersionId,
    /// Distance metric evaluated.
    pub metric: MetricKind,
    /// Effective `ef_search` beam width used.
    pub ef_search: usize,
    /// Ranked top-K visible hits (1-based ranks, sorted by distance ascending).
    pub hits: Vec<SearchHit>,
    /// Traversal instrumentation for forensics and explanation.
    pub stats: TraversalStats,
}

/// Internal graph node corresponding to a single immutable [`VectorRecord`] version.
#[derive(Debug, Clone)]
struct HnswNode {
    internal_id: InternalId,
    doc_id: String,
    vector: Vec<f32>,
    created_version: VersionId,
    deleted_version: Option<VersionId>,
    /// `neighbors[layer]` holds dense indices into `HnswIndex::nodes`.
    neighbors: Vec<Vec<usize>>,
}

impl HnswNode {
    #[inline]
    fn is_visible_at(&self, version: VersionId) -> bool {
        is_visible_at(self.created_version, self.deleted_version, version)
    }
}

/// Ordered candidate entry for min-heap (smallest distance popped first).
#[derive(Debug, Clone, Copy)]
struct MinCandidate {
    distance: f32,
    node_idx: usize,
}

impl PartialEq for MinCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance.to_bits() == other.distance.to_bits() && self.node_idx == other.node_idx
    }
}
impl Eq for MinCandidate {}

impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering so BinaryHeap behaves as a min-heap.
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| other.node_idx.cmp(&self.node_idx))
    }
}

/// Ordered candidate entry for max-heap (largest distance popped first).
#[derive(Debug, Clone, Copy)]
struct MaxCandidate {
    distance: f32,
    node_idx: usize,
}

impl PartialEq for MaxCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance.to_bits() == other.distance.to_bits() && self.node_idx == other.node_idx
    }
}
impl Eq for MaxCandidate {}

impl PartialOrd for MaxCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MaxCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.node_idx.cmp(&other.node_idx))
    }
}

/// In-memory MVCC-versioned HNSW index.
pub struct HnswIndex {
    config: HnswConfig,
    nodes: Vec<HnswNode>,
    id_to_idx: HashMap<InternalId, usize>,
    entry_point: Option<usize>,
    max_layer: usize,
    level_mult: f64,
    rng: StdRng,
}

impl HnswIndex {
    /// Creates an empty MVCC HNSW index with the given configuration.
    pub fn new(config: HnswConfig) -> Self {
        let m = config.m.max(2);
        let level_mult = 1.0 / (m as f64).ln();
        Self {
            config: HnswConfig {
                m,
                m_max0: config.m_max0.max(m),
                ef_construction: config.ef_construction.max(m),
                default_ef_search: config.default_ef_search.max(1),
                ..config
            },
            nodes: Vec::new(),
            id_to_idx: HashMap::new(),
            entry_point: None,
            max_layer: 0,
            level_mult,
            rng: StdRng::seed_from_u64(config.seed),
        }
    }

    /// Returns the active [`HnswConfig`].
    pub fn config(&self) -> HnswConfig {
        self.config
    }

    /// Total number of versioned nodes in the graph (active + historical).
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of nodes visible at `at_version`.
    pub fn visible_count_at(&self, at_version: VersionId) -> usize {
        self.nodes
            .iter()
            .filter(|n| n.is_visible_at(at_version))
            .count()
    }

    /// Rebuilds the HNSW graph deterministically from a slice of persisted [`VectorRecord`]s.
    ///
    /// Records are inserted in ascending `internal_id` order so the reconstructed graph is
    /// deterministic across restarts.
    pub fn rebuild_from_records(config: HnswConfig, mut records: Vec<VectorRecord>) -> Result<Self> {
        records.sort_by_key(|r| r.internal_id);
        let mut index = Self::new(config);
        for rec in records {
            index.insert_node(
                rec.internal_id,
                rec.doc_id,
                rec.vector,
                rec.created_version,
                rec.deleted_version,
            )?;
        }
        Ok(index)
    }

    /// Marks an existing node as deleted (tombstoned) at `deleted_version`.
    ///
    /// Does not remove the node from the graph so historical snapshots (`< deleted_version`)
    /// continue to see it and newer snapshots can still route through its edges.
    pub fn mark_deleted(&mut self, internal_id: InternalId, deleted_version: VersionId) {
        if let Some(&idx) = self.id_to_idx.get(&internal_id) {
            if let Some(node) = self.nodes.get_mut(idx) {
                node.deleted_version = Some(deleted_version);
            }
        }
    }

    /// Inserts a new versioned vector node into the HNSW graph.
    pub fn insert_node(
        &mut self,
        internal_id: InternalId,
        doc_id: String,
        vector: Vec<f32>,
        created_version: VersionId,
        deleted_version: Option<VersionId>,
    ) -> Result<()> {
        validate_vector(&vector)?;

        let node_level = self.sample_level();
        let new_idx = self.nodes.len();
        let node = HnswNode {
            internal_id,
            doc_id,
            vector,
            created_version,
            deleted_version,
            neighbors: vec![Vec::new(); node_level + 1],
        };
        self.nodes.push(node);
        self.id_to_idx.insert(internal_id, new_idx);

        let Some(mut curr_ep) = self.entry_point else {
            self.entry_point = Some(new_idx);
            self.max_layer = node_level;
            return Ok(());
        };

        let metric = self.config.metric;
        let query_vec = self.nodes[new_idx].vector.clone();
        let mut curr_dist = metric.distance(&query_vec, &self.nodes[curr_ep].vector)?;

        // Phase 1: Greedy descent from top layer down to `node_level + 1`.
        if self.max_layer > node_level {
            for layer in ((node_level + 1)..=self.max_layer).rev() {
                let (ep, dist) =
                    self.greedy_search_layer(&query_vec, curr_ep, curr_dist, layer, &metric)?;
                curr_ep = ep;
                curr_dist = dist;
            }
        }

        // Phase 2: Bidirectional connection from `min(node_level, max_layer)` down to layer 0.
        let top_connect_layer = node_level.min(self.max_layer);
        for layer in (0..=top_connect_layer).rev() {
            let candidates = self.search_layer_for_insert(
                &query_vec,
                curr_ep,
                curr_dist,
                self.config.ef_construction,
                layer,
                &metric,
            )?;

            if let Some(best) = candidates.first() {
                curr_ep = best.node_idx;
                curr_dist = best.distance;
            }

            let max_conn = if layer == 0 {
                self.config.m_max0
            } else {
                self.config.m
            };

            let selected = self.select_neighbors_heuristic(&candidates, max_conn, &metric)?;
            self.nodes[new_idx].neighbors[layer] = selected.clone();

            // Add reverse edges and prune neighbor lists that exceed `max_conn`.
            for &neighbor_idx in &selected {
                if neighbor_idx == new_idx {
                    continue;
                }
                if layer < self.nodes[neighbor_idx].neighbors.len() {
                    let list = &mut self.nodes[neighbor_idx].neighbors[layer];
                    if !list.contains(&new_idx) {
                        list.push(new_idx);
                    }
                    if list.len() > max_conn {
                        let neighbor_vec = self.nodes[neighbor_idx].vector.clone();
                        let current_neighbors = self.nodes[neighbor_idx].neighbors[layer].clone();
                        let mut scored = Vec::with_capacity(current_neighbors.len());
                        for &cand_idx in &current_neighbors {
                            let d = metric.distance(&neighbor_vec, &self.nodes[cand_idx].vector)?;
                            scored.push(MinCandidate {
                                distance: d,
                                node_idx: cand_idx,
                            });
                        }
                        scored.sort_by(|a, b| {
                            a.distance
                                .total_cmp(&b.distance)
                                .then_with(|| a.node_idx.cmp(&b.node_idx))
                        });
                        let pruned =
                            self.select_neighbors_heuristic(&scored, max_conn, &metric)?;
                        self.nodes[neighbor_idx].neighbors[layer] = pruned;
                    }
                }
            }
        }

        if node_level > self.max_layer {
            self.entry_point = Some(new_idx);
            self.max_layer = node_level;
        }

        Ok(())
    }

    /// Executes an MVCC-filtered HNSW search at `at_version`.
    ///
    /// Supports overriding `ef_search` and `metric` (used by Forensics Replay).
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        ef_search: Option<usize>,
        metric: Option<MetricKind>,
        at_version: VersionId,
    ) -> Result<HnswSearchOutput> {
        validate_vector(query)?;
        let start = Instant::now();
        let metric_kind = metric.unwrap_or(self.config.metric);
        let ef = ef_search.unwrap_or(self.config.default_ef_search).max(k).max(1);

        let mut stats = TraversalStats {
            entry_layer: self.max_layer,
            ..TraversalStats::default()
        };

        let Some(mut curr_ep) = self.entry_point else {
            stats.elapsed_micros = start.elapsed().as_micros() as u64;
            return Ok(HnswSearchOutput {
                version_id: at_version,
                metric: metric_kind,
                ef_search: ef,
                hits: Vec::new(),
                stats,
            });
        };

        if k == 0 {
            stats.elapsed_micros = start.elapsed().as_micros() as u64;
            return Ok(HnswSearchOutput {
                version_id: at_version,
                metric: metric_kind,
                ef_search: ef,
                hits: Vec::new(),
                stats,
            });
        }

        // Greedy descent on upper layers (layers > 0).
        let mut curr_dist = metric_kind.distance(query, &self.nodes[curr_ep].vector)?;
        stats.distance_computations += 1;

        for layer in (1..=self.max_layer).rev() {
            loop {
                let mut improved = false;
                stats.hops += 1;
                if !self.nodes[curr_ep].is_visible_at(at_version) {
                    stats.invisible_nodes_traversed += 1;
                }
                if let Some(neighbors) = self.nodes[curr_ep].neighbors.get(layer) {
                    for &next_idx in neighbors {
                        let d = metric_kind.distance(query, &self.nodes[next_idx].vector)?;
                        stats.distance_computations += 1;
                        if d < curr_dist {
                            curr_dist = d;
                            curr_ep = next_idx;
                            improved = true;
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
        }

        // Layer-0 beam search with MVCC visibility filtering.
        let mut visited: HashSet<usize> = HashSet::with_capacity(ef * 2);
        let mut candidates: BinaryHeap<MinCandidate> = BinaryHeap::new();
        let mut visible_results: BinaryHeap<MaxCandidate> = BinaryHeap::new();

        visited.insert(curr_ep);
        stats.candidates_evaluated += 1;
        candidates.push(MinCandidate {
            distance: curr_dist,
            node_idx: curr_ep,
        });

        if self.nodes[curr_ep].is_visible_at(at_version) {
            visible_results.push(MaxCandidate {
                distance: curr_dist,
                node_idx: curr_ep,
            });
        } else {
            stats.invisible_nodes_traversed += 1;
        }

        while let Some(curr) = candidates.pop() {
            // Stop once the best remaining candidate is strictly worse than our `ef`-th visible result.
            if visible_results.len() >= ef {
                if let Some(worst_visible) = visible_results.peek() {
                    if curr.distance > worst_visible.distance {
                        break;
                    }
                }
            }

            stats.hops += 1;
            let neighbors = match self.nodes[curr.node_idx].neighbors.first() {
                Some(list) => list,
                None => continue,
            };

            for &next_idx in neighbors {
                if !visited.insert(next_idx) {
                    continue;
                }

                let d = metric_kind.distance(query, &self.nodes[next_idx].vector)?;
                stats.distance_computations += 1;
                stats.candidates_evaluated += 1;

                let is_vis = self.nodes[next_idx].is_visible_at(at_version);
                if !is_vis {
                    stats.invisible_nodes_traversed += 1;
                }

                let worst_visible_dist = visible_results
                    .peek()
                    .map_or(f32::INFINITY, |w| w.distance);

                if visible_results.len() < ef || d < worst_visible_dist {
                    candidates.push(MinCandidate {
                        distance: d,
                        node_idx: next_idx,
                    });
                    if is_vis {
                        visible_results.push(MaxCandidate {
                            distance: d,
                            node_idx: next_idx,
                        });
                        if visible_results.len() > ef {
                            visible_results.pop();
                        }
                    }
                }
            }
        }

        let mut hits: Vec<SearchHit> = visible_results
            .into_iter()
            .map(|c| {
                let node = &self.nodes[c.node_idx];
                SearchHit {
                    doc_id: node.doc_id.clone(),
                    internal_id: node.internal_id,
                    distance: c.distance,
                    rank: 0,
                }
            })
            .collect();

        hits.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
                .then_with(|| a.internal_id.cmp(&b.internal_id))
        });

        if k < hits.len() {
            hits.truncate(k);
        }
        for (idx, hit) in hits.iter_mut().enumerate() {
            hit.rank = idx + 1;
        }

        stats.elapsed_micros = start.elapsed().as_micros() as u64;

        Ok(HnswSearchOutput {
            version_id: at_version,
            metric: metric_kind,
            ef_search: ef,
            hits,
            stats,
        })
    }

    /// Samples a random layer `l = floor(-ln(U) * level_mult)` using the deterministic RNG.
    fn sample_level(&mut self) -> usize {
        let u: f64 = self.rng.gen_range(f64::EPSILON..1.0);
        (-u.ln() * self.level_mult).floor().max(0.0) as usize
    }

    /// Greedy descent on a single upper layer during insertion.
    fn greedy_search_layer(
        &self,
        query: &[f32],
        mut curr_ep: usize,
        mut curr_dist: f32,
        layer: usize,
        metric: &MetricKind,
    ) -> Result<(usize, f32)> {
        loop {
            let mut improved = false;
            if let Some(neighbors) = self.nodes[curr_ep].neighbors.get(layer) {
                for &next_idx in neighbors {
                    let d = metric.distance(query, &self.nodes[next_idx].vector)?;
                    if d < curr_dist {
                        curr_dist = d;
                        curr_ep = next_idx;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        Ok((curr_ep, curr_dist))
    }

    /// Beam search on `layer` during node insertion, returning candidates sorted by distance ascending.
    fn search_layer_for_insert(
        &self,
        query: &[f32],
        entry_idx: usize,
        entry_dist: f32,
        ef: usize,
        layer: usize,
        metric: &MetricKind,
    ) -> Result<Vec<MinCandidate>> {
        let mut visited: HashSet<usize> = HashSet::with_capacity(ef * 2);
        let mut candidates: BinaryHeap<MinCandidate> = BinaryHeap::new();
        let mut results: BinaryHeap<MaxCandidate> = BinaryHeap::new();

        visited.insert(entry_idx);
        candidates.push(MinCandidate {
            distance: entry_dist,
            node_idx: entry_idx,
        });
        results.push(MaxCandidate {
            distance: entry_dist,
            node_idx: entry_idx,
        });

        while let Some(curr) = candidates.pop() {
            if let Some(worst) = results.peek() {
                if curr.distance > worst.distance && results.len() >= ef {
                    break;
                }
            }

            if let Some(neighbors) = self.nodes[curr.node_idx].neighbors.get(layer) {
                for &next_idx in neighbors {
                    if !visited.insert(next_idx) {
                        continue;
                    }
                    let d = metric.distance(query, &self.nodes[next_idx].vector)?;
                    let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.distance);
                    if results.len() < ef || d < worst_dist {
                        candidates.push(MinCandidate {
                            distance: d,
                            node_idx: next_idx,
                        });
                        results.push(MaxCandidate {
                            distance: d,
                            node_idx: next_idx,
                        });
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }

        let mut sorted: Vec<MinCandidate> = results
            .into_iter()
            .map(|c| MinCandidate {
                distance: c.distance,
                node_idx: c.node_idx,
            })
            .collect();
        sorted.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.node_idx.cmp(&b.node_idx))
        });
        Ok(sorted)
    }

    /// Standard HNSW Algorithm 4 diversity heuristic neighbor selection with fallback backfill.
    fn select_neighbors_heuristic(
        &self,
        candidates: &[MinCandidate],
        max_conn: usize,
        metric: &MetricKind,
    ) -> Result<Vec<usize>> {
        if candidates.len() <= max_conn {
            return Ok(candidates.iter().map(|c| c.node_idx).collect());
        }

        let mut selected: Vec<usize> = Vec::with_capacity(max_conn);
        let mut discarded: Vec<usize> = Vec::new();

        for cand in candidates {
            if selected.len() >= max_conn {
                break;
            }
            let cand_vec = &self.nodes[cand.node_idx].vector;
            let mut closer_to_selected = false;
            for &sel_idx in &selected {
                let inter_dist = metric.distance(cand_vec, &self.nodes[sel_idx].vector)?;
                if inter_dist < cand.distance {
                    closer_to_selected = true;
                    break;
                }
            }
            if !closer_to_selected {
                selected.push(cand.node_idx);
            } else {
                discarded.push(cand.node_idx);
            }
        }

        // Keep pruned connections if we didn't reach `max_conn` (preserves connectivity).
        for idx in discarded {
            if selected.len() >= max_conn {
                break;
            }
            selected.push(idx);
        }

        Ok(selected)
    }
}
