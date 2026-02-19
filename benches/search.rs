use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use vorq::distance::Metric;
use vorq::{BinaryQuantizer, PqConfig, ProductQuantizer, ScalarQuantizer};

fn random_data(rng: &mut impl Rng, n: usize, dim: usize) -> Vec<f32> {
    (0..n * dim).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect()
}

fn bench_search(c: &mut Criterion) {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let dim = 128;
    let n = 100_000;
    let k = 10;
    let data = random_data(&mut rng, n, dim);
    let query: Vec<f32> = (0..dim).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect();

    c.bench_function("bq_search_100k_128d_k10", |b| {
        let bq = BinaryQuantizer::new(dim).unwrap();
        let codes = bq.encode(&data, n).unwrap();
        b.iter(|| black_box(bq.search(&codes, black_box(&query), k).unwrap()));
    });

    c.bench_function("sq_search_100k_128d_k10", |b| {
        let sq = ScalarQuantizer::train(dim, &data, n, Metric::L2).unwrap();
        let codes = sq.encode(&data, n).unwrap();
        b.iter(|| black_box(sq.search(&codes, black_box(&query), k).unwrap()));
    });

    c.bench_function("pq_search_100k_128d_m8_k10", |b| {
        let config = PqConfig {
            m: 8,
            k: 256,
            kmeans_max_iter: 25,
        };
        let pq =
            ProductQuantizer::train(dim, &data[..10000 * dim], 10000, Metric::L2, &config).unwrap();
        let codes = pq.encode(&data, n).unwrap();
        b.iter(|| black_box(pq.search(&codes, black_box(&query), k).unwrap()));
    });
}

criterion_group!(benches, bench_search);
criterion_main!(benches);
