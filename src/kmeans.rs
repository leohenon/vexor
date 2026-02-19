use crate::error::{self, Result, VorqError};
use crate::simd;
use rand::Rng;

#[derive(Debug, Clone)]
pub struct KMeansConfig {
    pub k: usize,
    pub max_iterations: usize,
    pub tolerance: f32,
}

impl Default for KMeansConfig {
    fn default() -> Self {
        Self {
            k: 256,
            max_iterations: 25,
            tolerance: 1e-4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct KMeansResult {
    pub centroids: Vec<f32>,
    pub assignments: Vec<u32>,
    pub k: usize,
    pub dim: usize,
    pub iterations: usize,
}

#[inline]
fn assign_one(vec: &[f32], centroids: &[f32], k: usize, dim: usize) -> u32 {
    let mut best_dist = f32::INFINITY;
    let mut best_c = 0u32;
    for c in 0..k {
        let offset = c * dim;
        let centroid = &centroids[offset..offset + dim];
        let dist = simd::f32_l2(vec, centroid);
        if dist < best_dist {
            best_dist = dist;
            best_c = c as u32;
        }
    }
    best_c
}

pub fn kmeans(data: &[f32], n: usize, dim: usize, config: &KMeansConfig) -> Result<KMeansResult> {
    error::check_data_len(data.len(), n, dim)?;
    if config.k == 0 {
        return Err(VorqError::InvalidConfig {
            reason: "k must be > 0",
        });
    }
    if n < config.k {
        return Err(VorqError::InsufficientData {
            need: config.k,
            got: n,
        });
    }

    let k = config.k;
    let mut centroids = init_centroids(data, n, dim, k);
    let mut assignments = vec![0u32; n];
    let mut counts = vec![0u32; k];

    let mut iterations = 0;
    loop {
        assign_all(data, &centroids, &mut assignments, n, dim, k);

        let mut new_centroids = vec![0.0f32; k * dim];
        counts.fill(0);

        for i in 0..n {
            let c = assignments[i] as usize;
            counts[c] += 1;
            let src = &data[i * dim..(i + 1) * dim];
            let dst = &mut new_centroids[c * dim..(c + 1) * dim];
            for (d, s) in dst.iter_mut().zip(src) {
                *d += s;
            }
        }

        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                new_centroids[c * dim..(c + 1) * dim]
                    .iter_mut()
                    .for_each(|v| *v *= inv);
            }
        }

        for c in 0..k {
            if counts[c] == 0 {
                let largest = (0..k)
                    .filter(|&j| counts[j] > 1)
                    .max_by_key(|&j| counts[j])
                    .unwrap_or(0);
                let lc = &new_centroids[largest * dim..(largest + 1) * dim].to_vec();
                let mut farthest_i = 0;
                let mut farthest_dist = 0.0f32;
                for i in 0..n {
                    if assignments[i] as usize == largest {
                        let v = &data[i * dim..(i + 1) * dim];
                        let d = simd::f32_l2(v, lc);
                        if d > farthest_dist {
                            farthest_dist = d;
                            farthest_i = i;
                        }
                    }
                }
                new_centroids[c * dim..(c + 1) * dim]
                    .copy_from_slice(&data[farthest_i * dim..(farthest_i + 1) * dim]);
                assignments[farthest_i] = c as u32;
                counts[largest] -= 1;
                counts[c] = 1;
            }
        }

        iterations += 1;
        let shift: f32 = (0..k)
            .map(|c| {
                simd::f32_l2(
                    &centroids[c * dim..(c + 1) * dim],
                    &new_centroids[c * dim..(c + 1) * dim],
                )
            })
            .sum();

        centroids = new_centroids;

        if shift < config.tolerance || iterations >= config.max_iterations {
            break;
        }
    }

    Ok(KMeansResult {
        centroids,
        assignments,
        k,
        dim,
        iterations,
    })
}

fn assign_all(
    data: &[f32],
    centroids: &[f32],
    assignments: &mut [u32],
    n: usize,
    dim: usize,
    k: usize,
) {
    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::*;
        let _ = n;
        assignments.par_iter_mut().enumerate().for_each(|(i, a)| {
            *a = assign_one(&data[i * dim..(i + 1) * dim], centroids, k, dim);
        });
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        assignments[i] = assign_one(&data[i * dim..(i + 1) * dim], centroids, k, dim);
    }
}

fn init_centroids(data: &[f32], n: usize, dim: usize, k: usize) -> Vec<f32> {
    let mut rng = rand::thread_rng();
    let mut indices: Vec<usize> = (0..n).collect();
    for i in 0..k {
        let j = rng.gen_range(i..n);
        indices.swap(i, j);
    }

    let mut centroids = Vec::with_capacity(k * dim);
    for &idx in &indices[..k] {
        centroids.extend_from_slice(&data[idx * dim..(idx + 1) * dim]);
    }
    centroids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_clusters_1d() {
        let mut data = Vec::new();
        for _ in 0..50 {
            data.push(0.0);
        }
        for _ in 0..50 {
            data.push(10.0);
        }

        let config = KMeansConfig {
            k: 2,
            max_iterations: 50,
            tolerance: 1e-6,
        };
        let result = kmeans(&data, 100, 1, &config).unwrap();

        let mut c = [result.centroids[0], result.centroids[1]];
        c.sort_by(|a, b| a.total_cmp(b));
        assert!((c[0] - 0.0).abs() < 0.5);
        assert!((c[1] - 10.0).abs() < 0.5);
    }

    #[test]
    fn k1_is_mean() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let config = KMeansConfig {
            k: 1,
            max_iterations: 10,
            tolerance: 1e-6,
        };
        let result = kmeans(&data, 3, 2, &config).unwrap();
        assert!((result.centroids[0] - 3.0).abs() < 0.01);
        assert!((result.centroids[1] - 4.0).abs() < 0.01);
    }

    #[test]
    fn insufficient_data() {
        let data = vec![1.0, 2.0];
        let config = KMeansConfig {
            k: 3,
            max_iterations: 10,
            tolerance: 1e-6,
        };
        assert!(kmeans(&data, 1, 2, &config).is_err());
    }
}
