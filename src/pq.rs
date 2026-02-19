use crate::distance::Metric;
use crate::error::{self, Result, VorqError};
use crate::kmeans::{self, KMeansConfig};
use crate::ord::FloatOrd;
use crate::quantizer::Quantizer;
use crate::simd;
use crate::topk::TopK;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PqConfig {
    pub m: usize,
    pub k: usize,
    pub kmeans_max_iter: usize,
}

impl Default for PqConfig {
    fn default() -> Self {
        Self {
            m: 8,
            k: 256,
            kmeans_max_iter: 25,
        }
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ProductQuantizer {
    dim: usize,
    m: usize,
    k: usize,
    dsub: usize,
    codebooks: Vec<f32>,
    metric: Metric,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ProductQuantizer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            dim: usize,
            m: usize,
            k: usize,
            dsub: usize,
            codebooks: Vec<f32>,
            metric: Metric,
        }
        let r = Raw::deserialize(d)?;
        if r.m == 0
            || r.k == 0
            || r.dim == 0
            || r.dim % r.m != 0
            || r.dsub != r.dim / r.m
            || r.codebooks.len() != r.m * r.k * r.dsub
        {
            return Err(serde::de::Error::custom("invalid ProductQuantizer state"));
        }
        Ok(Self {
            dim: r.dim,
            m: r.m,
            k: r.k,
            dsub: r.dsub,
            codebooks: r.codebooks,
            metric: r.metric,
        })
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PqCodes {
    m: usize,
    data: Vec<u8>,
    num_vectors: usize,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for PqCodes {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            m: usize,
            data: Vec<u8>,
            num_vectors: usize,
        }
        let r = Raw::deserialize(d)?;
        if r.m == 0 || r.data.len() != r.num_vectors * r.m {
            return Err(serde::de::Error::custom("invalid PqCodes state"));
        }
        Ok(Self {
            m: r.m,
            data: r.data,
            num_vectors: r.num_vectors,
        })
    }
}

impl PqCodes {
    pub fn num_vectors(&self) -> usize {
        self.num_vectors
    }

    pub fn m(&self) -> usize {
        self.m
    }

    pub fn code(&self, idx: usize) -> &[u8] {
        assert!(
            idx < self.num_vectors,
            "code index {idx} out of bounds (num_vectors: {})",
            self.num_vectors
        );
        let start = idx * self.m;
        &self.data[start..start + self.m]
    }

    fn codes_iter(&self) -> std::slice::ChunksExact<'_, u8> {
        self.data.chunks_exact(self.m.max(1))
    }

    pub fn into_raw(self) -> Vec<u8> {
        self.data
    }
}

impl ProductQuantizer {
    pub fn train(
        dim: usize,
        data: &[f32],
        n: usize,
        metric: Metric,
        config: &PqConfig,
    ) -> Result<Self> {
        error::check_data_len(data.len(), n, dim)?;
        if config.m == 0 {
            return Err(VorqError::InvalidConfig {
                reason: "m must be > 0",
            });
        }
        if config.k == 0 {
            return Err(VorqError::InvalidConfig {
                reason: "k must be > 0",
            });
        }
        if dim % config.m != 0 {
            return Err(VorqError::IndivisibleDimension {
                dim,
                num_subspaces: config.m,
            });
        }
        if metric == Metric::Cosine {
            return Err(VorqError::InvalidConfig {
                reason: "ProductQuantizer does not support Cosine; normalize data and use L2",
            });
        }
        if config.k > 256 {
            return Err(VorqError::InvalidConfig {
                reason: "k must be <= 256",
            });
        }
        if n < config.k {
            return Err(VorqError::InsufficientData {
                need: config.k,
                got: n,
            });
        }

        let m = config.m;
        let k = config.k;
        let dsub = dim / m;
        let mut codebooks = Vec::with_capacity(m * k * dsub);

        for s in 0..m {
            let mut sub_data = Vec::with_capacity(n * dsub);
            for i in 0..n {
                let offset = i * dim + s * dsub;
                sub_data.extend_from_slice(&data[offset..offset + dsub]);
            }

            let km_config = KMeansConfig {
                k,
                max_iterations: config.kmeans_max_iter,
                tolerance: 1e-4,
            };
            let result = kmeans::kmeans(&sub_data, n, dsub, &km_config)?;
            codebooks.extend_from_slice(&result.centroids);
        }

        Ok(Self {
            dim,
            m,
            k,
            dsub,
            codebooks,
            metric,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn m(&self) -> usize {
        self.m
    }
    pub fn k(&self) -> usize {
        self.k
    }
    pub fn dsub(&self) -> usize {
        self.dsub
    }

    pub fn compression_ratio(&self) -> f32 {
        (self.dim as f32 * 4.0) / self.m as f32
    }

    #[inline]
    fn centroid(&self, subspace: usize, cluster: usize) -> &[f32] {
        let offset = (subspace * self.k + cluster) * self.dsub;
        &self.codebooks[offset..offset + self.dsub]
    }

    #[inline]
    fn assign_subvector(&self, subvec: &[f32], subspace: usize) -> u8 {
        let mut best_dist = f32::INFINITY;
        let mut best_c = 0u8;
        for c in 0..self.k {
            let centroid = self.centroid(subspace, c);
            let dist = simd::f32_l2(subvec, centroid);
            if dist < best_dist {
                best_dist = dist;
                best_c = c as u8;
            }
        }
        best_c
    }

    pub fn encode_one(&self, vector: &[f32]) -> Result<Vec<u8>> {
        error::check_dim(self.dim, vector.len())?;
        let mut code = Vec::with_capacity(self.m);
        for s in 0..self.m {
            let subvec = &vector[s * self.dsub..(s + 1) * self.dsub];
            code.push(self.assign_subvector(subvec, s));
        }
        Ok(code)
    }

    pub fn encode(&self, vectors: &[f32], n: usize) -> Result<PqCodes> {
        error::check_data_len(vectors.len(), n, self.dim)?;
        let mut data = vec![0u8; n * self.m];
        for (i, vec) in vectors.chunks_exact(self.dim).enumerate() {
            let base = i * self.m;
            for s in 0..self.m {
                let subvec = &vec[s * self.dsub..(s + 1) * self.dsub];
                data[base + s] = self.assign_subvector(subvec, s);
            }
        }
        Ok(PqCodes {
            m: self.m,
            data,
            num_vectors: n,
        })
    }

    pub fn decode(&self, code: &[u8]) -> Result<Vec<f32>> {
        if code.len() != self.m {
            return Err(VorqError::DimensionMismatch {
                expected: self.m,
                got: code.len(),
            });
        }
        let mut out = Vec::with_capacity(self.dim);
        for (s, &c) in code.iter().enumerate() {
            if c as usize >= self.k {
                return Err(VorqError::InvalidConfig {
                    reason: "code value exceeds codebook size",
                });
            }
            out.extend_from_slice(self.centroid(s, c as usize));
        }
        Ok(out)
    }

    pub fn build_distance_table(&self, query: &[f32]) -> Result<Vec<f32>> {
        error::check_dim(self.dim, query.len())?;
        let mut table = Vec::with_capacity(self.m * 256);

        for s in 0..self.m {
            let qsub = &query[s * self.dsub..(s + 1) * self.dsub];
            for c in 0..256 {
                if c < self.k {
                    let centroid = self.centroid(s, c);
                    let dist = match self.metric {
                        Metric::L2 => simd::f32_l2(qsub, centroid),
                        Metric::DotProduct => -simd::f32_dot(qsub, centroid),
                        Metric::Cosine => unreachable!("Cosine rejected at train time"),
                    };
                    table.push(dist);
                } else {
                    table.push(f32::INFINITY);
                }
            }
        }

        Ok(table)
    }

    pub fn search_with_table(
        &self,
        codes: &PqCodes,
        table: &[f32],
        k: usize,
    ) -> Result<Vec<(u32, f32)>> {
        if codes.m() != self.m {
            return Err(VorqError::DimensionMismatch {
                expected: self.m,
                got: codes.m(),
            });
        }
        if table.len() != self.m * 256 {
            return Err(VorqError::DimensionMismatch {
                expected: self.m * 256,
                got: table.len(),
            });
        }
        let k = k.min(codes.num_vectors);
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut topk = TopK::new(k);
        for (i, code) in codes.codes_iter().enumerate() {
            topk.push(FloatOrd(simd::adc_lookup(code, table, self.m)), i as u32);
        }
        Ok(topk.into_sorted(|d| d.0))
    }

    pub fn search(&self, codes: &PqCodes, query: &[f32], k: usize) -> Result<Vec<(u32, f32)>> {
        let table = self.build_distance_table(query)?;
        self.search_with_table(codes, &table, k)
    }
}

impl Quantizer for ProductQuantizer {
    fn dim(&self) -> usize {
        self.dim
    }

    fn code_size(&self) -> usize {
        self.m
    }

    fn encode_one_into(&self, vector: &[f32], out: &mut [u8]) -> Result<()> {
        error::check_dim(self.dim, vector.len())?;
        for s in 0..self.m {
            let subvec = &vector[s * self.dsub..(s + 1) * self.dsub];
            out[s] = self.assign_subvector(subvec, s);
        }
        Ok(())
    }

    fn distance_one(&self, query: &[f32], code: &[u8]) -> f32 {
        let mut dist = 0.0f32;
        for s in 0..self.m {
            let qsub = &query[s * self.dsub..(s + 1) * self.dsub];
            let centroid = self.centroid(s, code[s] as usize);
            dist += match self.metric {
                Metric::L2 => simd::f32_l2(qsub, centroid),
                Metric::DotProduct => -simd::f32_dot(qsub, centroid),
                Metric::Cosine => unreachable!(),
            };
        }
        dist
    }

    fn search(&self, codes: &[u8], n: usize, query: &[f32], k: usize) -> Result<Vec<(u32, f32)>> {
        error::check_dim(self.dim, query.len())?;
        let cs = self.code_size();
        if codes.len() != n * cs {
            return Err(VorqError::DimensionMismatch {
                expected: n * cs,
                got: codes.len(),
            });
        }
        let k = k.min(n);
        if k == 0 {
            return Ok(Vec::new());
        }
        let table = self.build_distance_table(query)?;
        let mut topk = TopK::new(k);
        for (i, code) in codes.chunks_exact(cs).enumerate() {
            topk.push(FloatOrd(simd::adc_lookup(code, &table, self.m)), i as u32);
        }
        Ok(topk.into_sorted(|d| d.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;

    fn make_clustered_data(rng: &mut impl Rng, n: usize, dim: usize) -> Vec<f32> {
        let mut data = Vec::with_capacity(n * dim);
        for i in 0..n {
            let center = (i % 4) as f32 * 10.0;
            for _ in 0..dim {
                data.push(center + rng.gen::<f32>() * 2.0 - 1.0);
            }
        }
        data
    }

    #[test]
    fn train_encode_decode_closer_than_random() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let dim = 16;
        let n = 200;
        let data = make_clustered_data(&mut rng, n, dim);

        let config = PqConfig {
            m: 4,
            k: 16,
            kmeans_max_iter: 20,
        };
        let pq = ProductQuantizer::train(dim, &data, n, Metric::L2, &config).unwrap();

        let mut total_pq_err = 0.0f32;
        let mut total_rand_err = 0.0f32;

        for i in 0..n {
            let vec = &data[i * dim..(i + 1) * dim];
            let code = pq.encode_one(vec).unwrap();
            let decoded = pq.decode(&code).unwrap();
            total_pq_err += simd::f32_l2(vec, &decoded);

            let rand_vec: Vec<f32> = (0..dim).map(|_| rng.gen::<f32>() * 40.0 - 5.0).collect();
            total_rand_err += simd::f32_l2(vec, &rand_vec);
        }

        assert!(
            total_pq_err < total_rand_err,
            "PQ error {total_pq_err} should be less than random {total_rand_err}"
        );
    }

    #[test]
    fn adc_search_finds_self() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(99);
        let dim = 8;
        let n = 100;
        let data = make_clustered_data(&mut rng, n, dim);

        let config = PqConfig {
            m: 2,
            k: 16,
            kmeans_max_iter: 20,
        };
        let pq = ProductQuantizer::train(dim, &data, n, Metric::L2, &config).unwrap();
        let codes = pq.encode(&data, n).unwrap();

        let query = &data[0..dim];
        let results = pq.search(&codes, query, 5).unwrap();
        assert!(results.iter().any(|(id, _)| *id == 0));
    }

    #[test]
    fn indivisible_dimension() {
        let config = PqConfig {
            m: 3,
            k: 4,
            kmeans_max_iter: 10,
        };
        let result = ProductQuantizer::train(10, &[0.0; 100], 10, Metric::L2, &config);
        assert!(matches!(
            result,
            Err(VorqError::IndivisibleDimension { .. })
        ));
    }

    #[test]
    fn compression_ratio_correct() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let dim = 128;
        let n = 300;
        let data: Vec<f32> = (0..n * dim).map(|_| rng.gen()).collect();
        let config = PqConfig {
            m: 16,
            k: 256,
            kmeans_max_iter: 5,
        };
        let pq = ProductQuantizer::train(dim, &data, n, Metric::L2, &config).unwrap();
        assert!((pq.compression_ratio() - 32.0).abs() < 0.01); // 512 bytes / 16 codes = 32x
    }
}
