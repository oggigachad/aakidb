use aakidb_core::{
    exact_search, EmbeddingFingerprint, HnswConfig, HnswIndex, MetricKind, VectorRecord,
};
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::json;

fn generate_dataset(n: usize, dims: usize, seed: u64) -> (Vec<VectorRecord>, HnswIndex, Vec<f32>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let config = HnswConfig {
        m: 16,
        m_max0: 32,
        ef_construction: 128,
        default_ef_search: 50,
        metric: MetricKind::Cosine,
        seed,
    };

    let mut index = HnswIndex::new(config);
    let mut records = Vec::with_capacity(n);

    for i in 0..n {
        let vec: Vec<f32> = (0..dims).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();
        let internal_id = (i + 1) as u64;
        let doc_id = format!("doc_{i:06}");
        let fp = EmbeddingFingerprint::compute("bench-model", "v1", &vec)
            .expect("valid benchmark vector");
        // Half the nodes are tombstoned at version 2 to measure MVCC filtering overhead.
        let deleted_version = if i % 2 == 0 { Some(2) } else { None };

        records.push(VectorRecord {
            internal_id,
            doc_id: doc_id.clone(),
            vector: vec.clone(),
            fingerprint: fp,
            metadata: json!({}),
            created_version: 1,
            deleted_version,
        });
        index
            .insert_node(internal_id, doc_id, vec, 1, deleted_version)
            .expect("insert node");
    }

    let query: Vec<f32> = (0..dims).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect();
    (records, index, query)
}

fn bench_hnsw_vs_exact(c: &mut Criterion) {
    let dims = 128;
    let k = 10;

    for &n in &[1_000usize, 5_000usize] {
        let (records, index, query) = generate_dataset(n, dims, 42);
        let mut group = c.benchmark_group(format!("search_{n}x{dims}"));

        group.bench_with_input(BenchmarkId::new("exact_v1", n), &n, |b, _| {
            b.iter(|| {
                let res = exact_search(
                    black_box(&query),
                    black_box(&records),
                    k,
                    &MetricKind::Cosine,
                    1,
                )
                .expect("exact search");
                black_box(res)
            });
        });

        for &ef in &[20usize, 50usize, 100usize] {
            group.bench_with_input(BenchmarkId::new(format!("hnsw_v1_ef{ef}"), n), &ef, |b, &ef| {
                b.iter(|| {
                    let res = index
                        .search(black_box(&query), k, Some(ef), Some(MetricKind::Cosine), 1)
                        .expect("hnsw search");
                    black_box(res)
                });
            });
        }

        // Measure MVCC versioned filtering overhead at version 2 (50% nodes tombstoned).
        group.bench_with_input(BenchmarkId::new("hnsw_v2_mvcc_50pct_deleted_ef50", n), &n, |b, _| {
            b.iter(|| {
                let res = index
                    .search(black_box(&query), k, Some(50), Some(MetricKind::Cosine), 2)
                    .expect("hnsw mvcc search");
                black_box(res)
            });
        });

        group.finish();
    }
}

criterion_group!(benches, bench_hnsw_vs_exact);
criterion_main!(benches);
