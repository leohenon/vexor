use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use vorq::distance::Metric;
use vorq::simd;
use vorq::{
    BinaryQuantizer, OpqConfig, OpqQuantizer, ProductQuantizer, Quantizer, ScalarQuantizer,
};

fn random_data(rng: &mut impl Rng, n: usize, dim: usize) -> Vec<f32> {
    (0..n * dim).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect()
}

fn clustered_data(rng: &mut impl Rng, n: usize, dim: usize, num_clusters: usize) -> Vec<f32> {
    let centers: Vec<f32> = (0..num_clusters * dim)
        .map(|_| rng.gen::<f32>() * 20.0 - 10.0)
        .collect();
    let mut data = Vec::with_capacity(n * dim);
    for i in 0..n {
        let c = i % num_clusters;
        for d in 0..dim {
            data.push(centers[c * dim + d] + rng.gen::<f32>() * 0.5 - 0.25);
        }
    }
    data
}

fn brute_force_knn(data: &[f32], n: usize, dim: usize, query: &[f32], k: usize) -> Vec<u32> {
    let mut dists: Vec<(u32, f32)> = (0..n)
        .map(|i| (i as u32, simd::f32_l2(query, &data[i * dim..(i + 1) * dim])))
        .collect();
    dists.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    dists.iter().take(k).map(|(id, _)| *id).collect()
}

fn recall(retrieved: &[u32], ground_truth: &[u32]) -> f32 {
    let hits = retrieved
        .iter()
        .filter(|id| ground_truth.contains(id))
        .count();
    hits as f32 / ground_truth.len() as f32
}

#[test]
fn sq_recall_at_10() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let dim = 128;
    let n = 5000;
    let num_queries = 50;
    let k = 10;

    let data = random_data(&mut rng, n, dim);
    let queries = random_data(&mut rng, num_queries, dim);

    let sq = ScalarQuantizer::train(dim, &data, n, Metric::L2).unwrap();
    let codes = sq.encode(&data, n).unwrap();

    let avg_recall: f32 = queries
        .chunks_exact(dim)
        .map(|q| {
            let gt = brute_force_knn(&data, n, dim, q, k);
            let results: Vec<u32> = sq
                .search(&codes, q, k)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            recall(&results, &gt)
        })
        .sum::<f32>()
        / num_queries as f32;

    assert!(
        avg_recall > 0.90,
        "SQ recall@10 = {avg_recall:.3}, expected > 0.90"
    );
}

#[test]
fn pq_recall_at_10() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let dim = 128;
    let n = 5000;
    let num_queries = 50;
    let k = 10;

    let data = clustered_data(&mut rng, n, dim, 50);
    let queries: Vec<f32> = (0..num_queries)
        .flat_map(|i| data[i * 100 * dim..(i * 100 + 1) * dim].to_vec())
        .collect();

    let config = vorq::PqConfig {
        m: 8,
        k: 256,
        kmeans_max_iter: 25,
    };
    let pq = ProductQuantizer::train(dim, &data, n, Metric::L2, &config).unwrap();
    let codes = pq.encode(&data, n).unwrap();

    let avg_recall: f32 = queries
        .chunks_exact(dim)
        .map(|q| {
            let gt = brute_force_knn(&data, n, dim, q, k);
            let results: Vec<u32> = pq
                .search(&codes, q, k)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            recall(&results, &gt)
        })
        .sum::<f32>()
        / num_queries as f32;

    assert!(
        avg_recall > 0.20,
        "PQ recall@10 = {avg_recall:.3}, expected > 0.20"
    );
}

#[test]
fn bq_recall_at_10() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let dim = 768;
    let n = 5000;
    let num_queries = 50;
    let k = 10;

    let mut data = random_data(&mut rng, n, dim);
    for v in data.chunks_exact_mut(dim) {
        vorq::distance::normalize(v);
    }
    let mut queries = random_data(&mut rng, num_queries, dim);
    for v in queries.chunks_exact_mut(dim) {
        vorq::distance::normalize(v);
    }

    let bq = BinaryQuantizer::with_mean_threshold(dim, &data, n).unwrap();
    let codes = bq.encode(&data, n).unwrap();

    let avg_recall: f32 = queries
        .chunks_exact(dim)
        .map(|q| {
            let gt = brute_force_knn(&data, n, dim, q, k);
            let results: Vec<u32> = bq
                .search(&codes, q, k)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            recall(&results, &gt)
        })
        .sum::<f32>()
        / num_queries as f32;

    assert!(
        avg_recall > 0.25,
        "BQ recall@10 = {avg_recall:.3}, expected > 0.25"
    );
}

fn correlated_data(rng: &mut impl Rng, n: usize, dim: usize) -> Vec<f32> {
    let mut data = Vec::with_capacity(n * dim);
    for _ in 0..n {
        let base: f32 = rng.gen::<f32>() * 10.0;
        for d in 0..dim {
            data.push(base + d as f32 * 0.1 + rng.gen::<f32>() * 0.5);
        }
    }
    data
}

#[test]
fn opq_recall_at_10() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let dim = 32;
    let n = 2000;
    let num_queries = 50;
    let k = 10;

    let data = correlated_data(&mut rng, n, dim);
    let queries = random_data(&mut rng, num_queries, dim);

    let config = OpqConfig {
        pq: vorq::PqConfig {
            m: 4,
            k: 64,
            kmeans_max_iter: 20,
        },
        max_iter: 5,
        tolerance: 1e-4,
    };
    let opq = OpqQuantizer::train(dim, &data, n, Metric::L2, &config).unwrap();

    let cs = opq.code_size();
    let mut codes = vec![0u8; n * cs];
    for i in 0..n {
        opq.encode_one_into(
            &data[i * dim..(i + 1) * dim],
            &mut codes[i * cs..(i + 1) * cs],
        )
        .unwrap();
    }

    let avg_recall: f32 = queries
        .chunks_exact(dim)
        .map(|q| {
            let gt = brute_force_knn(&data, n, dim, q, k);
            let results: Vec<u32> = vorq::Quantizer::search(&opq, &codes, n, q, k)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            recall(&results, &gt)
        })
        .sum::<f32>()
        / num_queries as f32;

    assert!(
        avg_recall > 0.15,
        "OPQ recall@10 = {avg_recall:.3}, expected > 0.15"
    );
}
