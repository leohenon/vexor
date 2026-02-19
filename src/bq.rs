use crate::error::{self, Result, VorqError};
use crate::quantizer::Quantizer;
use crate::simd;
use crate::topk::TopK;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BinaryQuantizer {
    dim: usize,
    thresholds: Vec<f32>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for BinaryQuantizer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            dim: usize,
            thresholds: Vec<f32>,
        }
        let r = Raw::deserialize(d)?;
        if r.dim == 0 || r.thresholds.len() != r.dim {
            return Err(serde::de::Error::custom("invalid BinaryQuantizer state"));
        }
        Ok(Self {
            dim: r.dim,
            thresholds: r.thresholds,
        })
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BinaryCodes {
    dim: usize,
    words_per_vec: usize,
    data: Vec<u64>,
    num_vectors: usize,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for BinaryCodes {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            dim: usize,
            words_per_vec: usize,
            data: Vec<u64>,
            num_vectors: usize,
        }
        let r = Raw::deserialize(d)?;
        if r.dim == 0
            || r.words_per_vec == 0
            || r.words_per_vec != r.dim.div_ceil(64)
            || r.data.len() != r.num_vectors * r.words_per_vec
        {
            return Err(serde::de::Error::custom("invalid BinaryCodes state"));
        }
        Ok(Self {
            dim: r.dim,
            words_per_vec: r.words_per_vec,
            data: r.data,
            num_vectors: r.num_vectors,
        })
    }
}

impl BinaryCodes {
    pub fn num_vectors(&self) -> usize {
        self.num_vectors
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn code(&self, idx: usize) -> &[u64] {
        assert!(
            idx < self.num_vectors,
            "code index {idx} out of bounds (num_vectors: {})",
            self.num_vectors
        );
        let start = idx * self.words_per_vec;
        &self.data[start..start + self.words_per_vec]
    }

    fn codes_iter(&self) -> std::slice::ChunksExact<'_, u64> {
        self.data.chunks_exact(self.words_per_vec.max(1))
    }
}

fn words_for_dim(dim: usize) -> usize {
    dim.div_ceil(64)
}

#[cfg(target_arch = "aarch64")]
fn encode_into(dst: &mut [u64], vector: &[f32], thresholds: &[f32]) {
    use std::arch::aarch64::*;
    let dim = vector.len();
    let shifts = unsafe { vld1_u8([1u8, 2, 4, 8, 16, 32, 64, 128].as_ptr()) };

    for (w, word) in dst.iter_mut().enumerate() {
        let base = w * 64;
        let end = (base + 64).min(dim);
        let full_groups = (end - base) / 8;
        let mut bits = 0u64;

        for j in 0..full_groups {
            let off = base + j * 8;
            unsafe {
                let va_lo = vld1q_f32(vector.as_ptr().add(off));
                let va_hi = vld1q_f32(vector.as_ptr().add(off + 4));
                let vt_lo = vld1q_f32(thresholds.as_ptr().add(off));
                let vt_hi = vld1q_f32(thresholds.as_ptr().add(off + 4));
                let cmp_lo = vcgtq_f32(va_lo, vt_lo);
                let cmp_hi = vcgtq_f32(va_hi, vt_hi);
                let ones_lo = vshrq_n_u32(cmp_lo, 31);
                let ones_hi = vshrq_n_u32(cmp_hi, 31);
                let n16_lo = vmovn_u32(ones_lo);
                let n16_hi = vmovn_u32(ones_hi);
                let n16 = vcombine_u16(n16_lo, n16_hi);
                let n8 = vmovn_u16(n16);
                let packed = vmul_u8(n8, shifts);
                bits |= (vaddv_u8(packed) as u64) << (j * 8);
            }
        }

        for i in (base + full_groups * 8)..end {
            bits |= ((vector[i] > thresholds[i]) as u64) << (i - base);
        }

        *word = bits;
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn encode_into(dst: &mut [u64], vector: &[f32], thresholds: &[f32]) {
    let dim = vector.len();
    for (w, word) in dst.iter_mut().enumerate() {
        let base = w * 64;
        let end = (base + 64).min(dim);
        let mut bits = 0u64;
        for i in base..end {
            bits |= ((vector[i] > thresholds[i]) as u64) << (i - base);
        }
        *word = bits;
    }
}

impl BinaryQuantizer {
    pub fn new(dim: usize) -> Result<Self> {
        if dim == 0 {
            return Err(VorqError::InvalidConfig {
                reason: "dim must be > 0",
            });
        }
        Ok(Self {
            dim,
            thresholds: vec![0.0; dim],
        })
    }

    pub fn with_mean_threshold(dim: usize, data: &[f32], n: usize) -> Result<Self> {
        if dim == 0 {
            return Err(VorqError::InvalidConfig {
                reason: "dim must be > 0",
            });
        }
        error::check_data_len(data.len(), n, dim)?;
        if n == 0 {
            return Err(VorqError::InsufficientData { need: 1, got: 0 });
        }
        let mut thresholds = vec![0.0f32; dim];
        for vec in data.chunks_exact(dim) {
            for (t, &v) in thresholds.iter_mut().zip(vec) {
                *t += v;
            }
        }
        let inv_n = 1.0 / n as f32;
        thresholds.iter_mut().for_each(|t| *t *= inv_n);
        Ok(Self { dim, thresholds })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn encode_one(&self, vector: &[f32]) -> Result<Vec<u64>> {
        error::check_dim(self.dim, vector.len())?;
        let wpv = words_for_dim(self.dim);
        let mut code = vec![0u64; wpv];
        encode_into(&mut code, vector, &self.thresholds);
        Ok(code)
    }

    pub fn encode(&self, vectors: &[f32], n: usize) -> Result<BinaryCodes> {
        error::check_data_len(vectors.len(), n, self.dim)?;
        let wpv = words_for_dim(self.dim);
        let mut data = vec![0u64; n * wpv];
        for (i, vec) in vectors.chunks_exact(self.dim).enumerate() {
            encode_into(&mut data[i * wpv..(i + 1) * wpv], vec, &self.thresholds);
        }
        Ok(BinaryCodes {
            dim: self.dim,
            words_per_vec: wpv,
            data,
            num_vectors: n,
        })
    }

    pub fn search(&self, codes: &BinaryCodes, query: &[f32], k: usize) -> Result<Vec<(u32, f32)>> {
        error::check_dim(self.dim, query.len())?;
        error::check_dim(self.dim, codes.dim)?;
        let wpv = words_for_dim(self.dim);
        let mut q_code = vec![0u64; wpv];
        encode_into(&mut q_code, query, &self.thresholds);
        let k = k.min(codes.num_vectors);
        if k == 0 {
            return Ok(Vec::new());
        }

        let mut topk = TopK::new(k);
        for (i, code) in codes.codes_iter().enumerate() {
            topk.push(simd::hamming(&q_code, code), i as u32);
        }
        Ok(topk.into_sorted(|d| d as f32))
    }
}

impl Quantizer for BinaryQuantizer {
    fn dim(&self) -> usize {
        self.dim
    }

    fn code_size(&self) -> usize {
        words_for_dim(self.dim) * 8
    }

    fn encode_one_into(&self, vector: &[f32], out: &mut [u8]) -> Result<()> {
        error::check_dim(self.dim, vector.len())?;
        let wpv = words_for_dim(self.dim);
        let mut words = vec![0u64; wpv];
        encode_into(&mut words, vector, &self.thresholds);
        for (i, &w) in words.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        Ok(())
    }

    fn distance_one(&self, query: &[f32], code: &[u8]) -> f32 {
        let wpv = words_for_dim(self.dim);
        let mut q_words = vec![0u64; wpv];
        encode_into(&mut q_words, query, &self.thresholds);
        let c_words: Vec<u64> = code
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        simd::hamming(&q_words, &c_words) as f32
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
        let wpv = words_for_dim(self.dim);
        let mut q_words = vec![0u64; wpv];
        encode_into(&mut q_words, query, &self.thresholds);
        let mut topk = TopK::new(k);
        for i in 0..n {
            let c_bytes = &codes[i * cs..(i + 1) * cs];
            let c_words: Vec<u64> = c_bytes
                .chunks_exact(8)
                .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
                .collect();
            topk.push(simd::hamming(&q_words, &c_words), i as u32);
        }
        Ok(topk.into_sorted(|d| d as f32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_threshold_basic() {
        let bq = BinaryQuantizer::new(4).unwrap();
        let code = bq.encode_one(&[1.0, -1.0, 0.5, -0.5]).unwrap();
        assert_eq!(code.len(), 1);
        assert_eq!(code[0] & 0b1111, 0b0101); // bits 0,2 set
    }

    #[test]
    fn mean_threshold() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 vectors of dim 3
        let bq = BinaryQuantizer::with_mean_threshold(3, &data, 2).unwrap();
        let code = bq.encode_one(&[4.0, 5.0, 4.0]).unwrap();
        assert_eq!(code[0] & 0b111, 0b011); // bits 0,1 set (>3, >4), bit 2 not (4 < 4.5)
    }

    #[test]
    fn self_hamming_zero() {
        let bq = BinaryQuantizer::new(128).unwrap();
        let v: Vec<f32> = (0..128).map(|i| i as f32 - 64.0).collect();
        let codes = bq.encode(&v, 1).unwrap();
        let results = bq.search(&codes, &v, 1).unwrap();
        assert_eq!(results[0].0, 0);
        assert_eq!(results[0].1, 0.0);
    }

    #[test]
    fn search_ordering() {
        let bq = BinaryQuantizer::new(64).unwrap();
        let mut vectors = vec![0.0f32; 64 * 3];
        for i in 0..64 {
            vectors[i] = 1.0;
        }
        for i in 64..96 {
            vectors[i] = 1.0;
        }
        for i in 96..128 {
            vectors[i] = -1.0;
        }
        for i in 128..192 {
            vectors[i] = -1.0;
        }

        let codes = bq.encode(&vectors, 3).unwrap();
        let query: Vec<f32> = vec![1.0; 64];
        let results = bq.search(&codes, &query, 3).unwrap();
        assert_eq!(results[0].0, 0); // closest
        assert_eq!(results[1].0, 1);
        assert_eq!(results[2].0, 2); // farthest
    }

    #[test]
    fn dimension_mismatch() {
        let bq = BinaryQuantizer::new(8).unwrap();
        assert!(bq.encode_one(&[1.0; 4]).is_err());
    }
}
