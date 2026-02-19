use crate::distance::Metric;
use crate::error::{self, Result};
use crate::linalg;
use crate::pq::{PqConfig, ProductQuantizer};
use crate::quantizer::Quantizer;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OpqConfig {
    pub pq: PqConfig,
    pub max_iter: usize,
    pub tolerance: f32,
}

impl Default for OpqConfig {
    fn default() -> Self {
        Self {
            pq: PqConfig::default(),
            max_iter: 10,
            tolerance: 1e-4,
        }
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct OpqQuantizer {
    dim: usize,
    rotation: Vec<f32>,
    pq: ProductQuantizer,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for OpqQuantizer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            dim: usize,
            rotation: Vec<f32>,
            pq: ProductQuantizer,
        }
        let r = Raw::deserialize(d)?;
        if r.dim == 0 || r.rotation.len() != r.dim * r.dim || r.pq.dim() != r.dim {
            return Err(serde::de::Error::custom("invalid OpqQuantizer state"));
        }
        Ok(Self {
            dim: r.dim,
            rotation: r.rotation,
            pq: r.pq,
        })
    }
}

impl OpqQuantizer {
    pub fn train(
        dim: usize,
        data: &[f32],
        n: usize,
        metric: Metric,
        config: &OpqConfig,
    ) -> Result<Self> {
        error::check_data_len(data.len(), n, dim)?;

        let cov = linalg::covariance(data, n, dim);
        let (_, eigenvectors) = linalg::symmetric_eigen(&cov, dim);
        let mut rotation = linalg::transpose(&eigenvectors, dim, dim);

        let mut rotated = linalg::rotate_batch(&rotation, data, n, dim);

        for _ in 0..config.max_iter {
            let pq = ProductQuantizer::train(dim, &rotated, n, metric, &config.pq)?;

            let codes = pq.encode(&rotated, n)?;
            let mut reconstructed = Vec::with_capacity(n * dim);
            for i in 0..n {
                reconstructed.extend_from_slice(&pq.decode(codes.code(i)).unwrap());
            }

            let m = linalg::atb(&reconstructed, data, n, dim);
            let new_rotation = linalg::procrustes(&m, dim);

            let diff: f32 = rotation
                .iter()
                .zip(new_rotation.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();

            rotation = new_rotation;
            rotated = linalg::rotate_batch(&rotation, data, n, dim);

            if diff < config.tolerance {
                break;
            }
        }

        let pq = ProductQuantizer::train(dim, &rotated, n, metric, &config.pq)?;
        Ok(Self { dim, rotation, pq })
    }

    pub fn pq(&self) -> &ProductQuantizer {
        &self.pq
    }

    pub fn rotation(&self) -> &[f32] {
        &self.rotation
    }

    fn rotate(&self, vector: &[f32]) -> Vec<f32> {
        linalg::mat_vec_mul(&self.rotation, self.dim, vector)
    }
}

impl Quantizer for OpqQuantizer {
    fn dim(&self) -> usize {
        self.dim
    }

    fn code_size(&self) -> usize {
        self.pq.code_size()
    }

    fn encode_one_into(&self, vector: &[f32], out: &mut [u8]) -> Result<()> {
        error::check_dim(self.dim, vector.len())?;
        let rotated = self.rotate(vector);
        self.pq.encode_one_into(&rotated, out)
    }

    fn distance_one(&self, query: &[f32], code: &[u8]) -> f32 {
        let rotated = self.rotate(query);
        self.pq.distance_one(&rotated, code)
    }

    fn search(&self, codes: &[u8], n: usize, query: &[f32], k: usize) -> Result<Vec<(u32, f32)>> {
        error::check_dim(self.dim, query.len())?;
        let rotated = self.rotate(query);
        Quantizer::search(&self.pq, codes, n, &rotated, k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;

    fn make_correlated_data(rng: &mut impl Rng, n: usize, dim: usize) -> Vec<f32> {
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
    fn train_and_encode_roundtrip() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let dim = 16;
        let n = 300;
        let data = make_correlated_data(&mut rng, n, dim);

        let config = OpqConfig {
            pq: PqConfig {
                m: 4,
                k: 16,
                kmeans_max_iter: 15,
            },
            max_iter: 3,
            tolerance: 1e-4,
        };
        let opq = OpqQuantizer::train(dim, &data, n, Metric::L2, &config).unwrap();

        let vec = &data[0..dim];
        let mut code = vec![0u8; opq.code_size()];
        opq.encode_one_into(vec, &mut code).unwrap();
        let dist = opq.distance_one(vec, &code);
        assert!(dist < 50.0, "self-distance too large: {dist}");
    }

    #[test]
    fn search_finds_self() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(99);
        let dim = 16;
        let n = 200;
        let data = make_correlated_data(&mut rng, n, dim);

        let config = OpqConfig {
            pq: PqConfig {
                m: 4,
                k: 16,
                kmeans_max_iter: 15,
            },
            max_iter: 2,
            tolerance: 1e-4,
        };
        let opq = OpqQuantizer::train(dim, &data, n, Metric::L2, &config).unwrap();

        let cs = opq.code_size();
        let mut all_codes = vec![0u8; n * cs];
        for i in 0..n {
            let vec = &data[i * dim..(i + 1) * dim];
            opq.encode_one_into(vec, &mut all_codes[i * cs..(i + 1) * cs])
                .unwrap();
        }

        let query = &data[0..dim];
        let results = opq.search(&all_codes, n, query, 5).unwrap();
        assert!(results.iter().any(|(id, _)| *id == 0));
    }

    #[test]
    fn rotation_is_near_orthogonal() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let dim = 8;
        let n = 100;
        let data = make_correlated_data(&mut rng, n, dim);

        let config = OpqConfig {
            pq: PqConfig {
                m: 2,
                k: 16,
                kmeans_max_iter: 10,
            },
            max_iter: 3,
            tolerance: 1e-4,
        };
        let opq = OpqQuantizer::train(dim, &data, n, Metric::L2, &config).unwrap();

        let r = opq.rotation();
        let rt = crate::linalg::transpose(r, dim, dim);
        let rrt = crate::linalg::mat_mul(r, &rt, dim, dim, dim);

        for i in 0..dim {
            for j in 0..dim {
                let expected = if i == j { 1.0 } else { 0.0 };
                let got = rrt[i * dim + j];
                assert!(
                    (got - expected).abs() < 0.1,
                    "R R^T [{i},{j}] = {got}, expected {expected}"
                );
            }
        }
    }
}
