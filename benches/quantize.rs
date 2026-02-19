use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use vorq::distance::Metric;
use vorq::{BinaryQuantizer, PqConfig, ProductQuantizer, ScalarQuantizer};

fn random_data(rng: &mut impl Rng, n: usize, dim: usize) -> Vec<f32> {
    (0..n * dim).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect()
}

fn bench_encode(c: &mut Criterion) {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let dim = 128;
    let n = 10_000;
    let data = random_data(&mut rng, n, dim);

    c.bench_function("bq_encode_10k_128d", |b| {
        let bq = BinaryQuantizer::new(dim).unwrap();
        b.iter(|| black_box(bq.encode(black_box(&data), n).unwrap()));
    });

    c.bench_function("sq_encode_10k_128d", |b| {
        let sq = ScalarQuantizer::train(dim, &data, n, Metric::L2).unwrap();
        b.iter(|| black_box(sq.encode(black_box(&data), n).unwrap()));
    });

    c.bench_function("pq_encode_10k_128d_m8", |b| {
        let config = PqConfig {
            m: 8,
            k: 256,
            kmeans_max_iter: 25,
        };
        let pq = ProductQuantizer::train(dim, &data, n, Metric::L2, &config).unwrap();
        b.iter(|| black_box(pq.encode(black_box(&data), n).unwrap()));
    });
}

criterion_group!(benches, bench_encode);
criterion_main!(benches);
