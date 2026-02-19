use crate::distance::Metric;
use crate::error::{self, Result, VorqError};
use crate::quantizer::Quantizer;
use crate::simd;
use crate::topk::TopK;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ScalarQuantizer {
    dim: usize,
    mins: Vec<f32>,
    scales: Vec<f32>,
    inv_scales: Vec<f32>,
    metric: Metric,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ScalarQuantizer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            dim: usize,
            mins: Vec<f32>,
            scales: Vec<f32>,
            inv_scales: Vec<f32>,
            metric: Metric,
        }
        let r = Raw::deserialize(d)?;
        if r.dim == 0
            || r.mins.len() != r.dim
            || r.scales.len() != r.dim
            || r.inv_scales.len() != r.dim
        {
            return Err(serde::de::Error::custom("invalid ScalarQuantizer state"));
        }
        Ok(Self {
            dim: r.dim,
            mins: r.mins,
            scales: r.scales,
            inv_scales: r.inv_scales,
            metric: r.metric,
        })
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ScalarCodes {
    dim: usize,
    data: Vec<u8>,
    num_vectors: usize,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ScalarCodes {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            dim: usize,
            data: Vec<u8>,
            num_vectors: usize,
        }
        let r = Raw::deserialize(d)?;
        if r.dim == 0 || r.data.len() != r.num_vectors * r.dim {
            return Err(serde::de::Error::custom("invalid ScalarCodes state"));
        }
        Ok(Self {
            dim: r.dim,
            data: r.data,
            num_vectors: r.num_vectors,
        })
    }
}

impl ScalarCodes {
    pub fn num_vectors(&self) -> usize {
        self.num_vectors
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn code(&self, idx: usize) -> &[u8] {
        assert!(
            idx < self.num_vectors,
            "code index {idx} out of bounds (num_vectors: {})",
            self.num_vectors
        );
        let start = idx * self.dim;
        &self.data[start..start + self.dim]
    }

    fn codes_iter(&self) -> std::slice::ChunksExact<'_, u8> {
        self.data.chunks_exact(self.dim.max(1))
    }

    pub fn into_raw(self) -> Vec<u8> {
        self.data
    }
}

const EPS: f32 = 1e-10;

impl ScalarQuantizer {
    pub fn train(dim: usize, data: &[f32], n: usize, metric: Metric) -> Result<Self> {
        if dim == 0 {
            return Err(VorqError::InvalidConfig {
                reason: "dim must be > 0",
            });
        }
        if metric == Metric::Cosine {
            return Err(VorqError::InvalidConfig {
                reason: "ScalarQuantizer does not support Cosine; normalize data and use L2",
            });
        }
        if metric == Metric::DotProduct {
            return Err(VorqError::InvalidConfig {
                reason: "ScalarQuantizer does not support DotProduct; u8 dot on shifted codes does not preserve ranking",
            });
        }
        error::check_data_len(data.len(), n, dim)?;
        if n == 0 {
            return Err(VorqError::InsufficientData { need: 1, got: 0 });
        }

        let mut mins = vec![f32::INFINITY; dim];
        let mut maxs = vec![f32::NEG_INFINITY; dim];

        for vec in data.chunks_exact(dim) {
            for (d, &v) in vec.iter().enumerate() {
                if v < mins[d] {
                    mins[d] = v;
                }
                if v > maxs[d] {
                    maxs[d] = v;
                }
            }
        }

        let mut scales = Vec::with_capacity(dim);
        let mut inv_scales = Vec::with_capacity(dim);
        for d in 0..dim {
            let range = (maxs[d] - mins[d]).max(EPS);
            scales.push(255.0 / range);
            inv_scales.push(range / 255.0);
        }

        Ok(Self {
            dim,
            mins,
            scales,
            inv_scales,
            metric,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    fn quantize_single(&self, vector: &[f32]) -> Vec<u8> {
        let mut dst = vec![0u8; vector.len()];
        self.quantize_into(vector, &mut dst);
        dst
    }

    pub(crate) fn quantize_into(&self, vector: &[f32], dst: &mut [u8]) {
        debug_assert_eq!(vector.len(), dst.len());
        #[cfg(target_arch = "aarch64")]
        {
            self.quantize_into_neon(vector, dst);
            return;
        }
        #[allow(unreachable_code)]
        for (d, (&v, out)) in vector.iter().zip(dst.iter_mut()).enumerate() {
            *out = ((v - self.mins[d]) * self.scales[d])
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn quantize_into_neon(&self, vector: &[f32], dst: &mut [u8]) {
        use std::arch::aarch64::*;
        let n = vector.len();
        let chunks = n / 8;

        unsafe {
            let vzero = vdupq_n_f32(0.0);
            let v255 = vdupq_n_f32(255.0);

            for i in 0..chunks {
                let off = i * 8;
                let va0 = vld1q_f32(vector.as_ptr().add(off));
                let va1 = vld1q_f32(vector.as_ptr().add(off + 4));
                let vm0 = vld1q_f32(self.mins.as_ptr().add(off));
                let vm1 = vld1q_f32(self.mins.as_ptr().add(off + 4));
                let vs0 = vld1q_f32(self.scales.as_ptr().add(off));
                let vs1 = vld1q_f32(self.scales.as_ptr().add(off + 4));

                let shifted0 = vsubq_f32(va0, vm0);
                let shifted1 = vsubq_f32(va1, vm1);
                let scaled0 = vmulq_f32(shifted0, vs0);
                let scaled1 = vmulq_f32(shifted1, vs1);
                let rounded0 = vrndnq_f32(scaled0);
                let rounded1 = vrndnq_f32(scaled1);
                let clamped0 = vminq_f32(vmaxq_f32(rounded0, vzero), v255);
                let clamped1 = vminq_f32(vmaxq_f32(rounded1, vzero), v255);
                let u32_0 = vcvtq_u32_f32(clamped0);
                let u32_1 = vcvtq_u32_f32(clamped1);
                let u16_0 = vmovn_u32(u32_0);
                let u16_1 = vmovn_u32(u32_1);
                let u16_combined = vcombine_u16(u16_0, u16_1);
                let u8_vals = vmovn_u16(u16_combined);
                vst1_u8(dst.as_mut_ptr().add(off), u8_vals);
            }

            for i in (chunks * 8)..n {
                *dst.get_unchecked_mut(i) = ((*vector.get_unchecked(i)
                    - *self.mins.get_unchecked(i))
                    * *self.scales.get_unchecked(i))
                .round()
                .clamp(0.0, 255.0) as u8;
            }
        }
    }

    pub fn encode_one(&self, vector: &[f32]) -> Result<Vec<u8>> {
        error::check_dim(self.dim, vector.len())?;
        Ok(self.quantize_single(vector))
    }

    pub fn encode(&self, vectors: &[f32], n: usize) -> Result<ScalarCodes> {
        error::check_data_len(vectors.len(), n, self.dim)?;
        let mut data = vec![0u8; n * self.dim];
        for (i, vec) in vectors.chunks_exact(self.dim).enumerate() {
            let start = i * self.dim;
            self.quantize_into(vec, &mut data[start..start + self.dim]);
        }
        Ok(ScalarCodes {
            dim: self.dim,
            data,
            num_vectors: n,
        })
    }

    pub fn decode(&self, code: &[u8]) -> Result<Vec<f32>> {
        error::check_dim(self.dim, code.len())?;
        Ok(code
            .iter()
            .enumerate()
            .map(|(d, &c)| self.mins[d] + c as f32 * self.inv_scales[d])
            .collect())
    }

    pub fn search(&self, codes: &ScalarCodes, query: &[f32], k: usize) -> Result<Vec<(u32, f32)>> {
        error::check_dim(self.dim, query.len())?;
        error::check_dim(self.dim, codes.dim)?;
        let q_code = self.quantize_single(query);
        let k = k.min(codes.num_vectors);
        if k == 0 {
            return Ok(Vec::new());
        }

        let mut topk = TopK::new(k);
        for (i, code) in codes.codes_iter().enumerate() {
            topk.push(simd::u8_l2(&q_code, code), i as u32);
        }
        Ok(topk.into_sorted(|d| d as f32))
    }

    pub fn search_rescore(
        &self,
        codes: &ScalarCodes,
        query: &[f32],
        k: usize,
        rescore_factor: usize,
    ) -> Result<Vec<(u32, f32)>> {
        error::check_dim(self.dim, query.len())?;
        error::check_dim(self.dim, codes.dim)?;
        let candidates = self.search(codes, query, k.saturating_mul(rescore_factor))?;
        let mut rescored = Vec::with_capacity(candidates.len());
        for (id, _) in candidates {
            let decoded = self.decode(codes.code(id as usize))?;
            let dist = crate::distance::distance(self.metric, query, &decoded);
            rescored.push((id, dist));
        }
        rescored.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        rescored.truncate(k);
        Ok(rescored)
    }
}

impl Quantizer for ScalarQuantizer {
    fn dim(&self) -> usize {
        self.dim
    }

    fn code_size(&self) -> usize {
        self.dim
    }

    fn encode_one_into(&self, vector: &[f32], out: &mut [u8]) -> Result<()> {
        error::check_dim(self.dim, vector.len())?;
        self.quantize_into(vector, out);
        Ok(())
    }

    fn distance_one(&self, query: &[f32], code: &[u8]) -> f32 {
        let q_code = self.quantize_single(query);
        simd::u8_l2(&q_code, code) as f32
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
        let q_code = self.quantize_single(query);
        let mut topk = TopK::new(k);
        for (i, code) in codes.chunks_exact(cs).enumerate() {
            topk.push(simd::u8_l2(&q_code, code), i as u32);
        }
        Ok(topk.into_sorted(|d| d as f32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_data() -> (Vec<f32>, usize, usize) {
        let dim = 4;
        let data = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5];
        (data, 3, dim)
    }

    #[test]
    fn train_and_encode_roundtrip() {
        let (data, n, dim) = sample_data();
        let sq = ScalarQuantizer::train(dim, &data, n, Metric::L2).unwrap();
        let code = sq.encode_one(&[0.5, 0.5, 0.5, 0.5]).unwrap();
        let decoded = sq.decode(&code).unwrap();
        for (d, &v) in decoded.iter().enumerate() {
            assert!((v - 0.5).abs() < 0.01, "d={d}: {v} != 0.5");
        }
    }

    #[test]
    fn calibration_minmax() {
        let dim = 2;
        let data = vec![1.0, 10.0, 5.0, 20.0];
        let sq = ScalarQuantizer::train(dim, &data, 2, Metric::L2).unwrap();
        let code_min = sq.encode_one(&[1.0, 10.0]).unwrap();
        let code_max = sq.encode_one(&[5.0, 20.0]).unwrap();
        assert_eq!(code_min, vec![0, 0]);
        assert_eq!(code_max, vec![255, 255]);
    }

    #[test]
    fn search_nearest() {
        let (data, n, dim) = sample_data();
        let sq = ScalarQuantizer::train(dim, &data, n, Metric::L2).unwrap();
        let codes = sq.encode(&data, n).unwrap();
        let results = sq.search(&codes, &[0.1, 0.1, 0.1, 0.1], 1).unwrap();
        assert_eq!(results[0].0, 0); // nearest to origin
    }

    #[test]
    fn dimension_mismatch() {
        let sq = ScalarQuantizer::train(4, &[0.0; 8], 2, Metric::L2).unwrap();
        assert!(sq.encode_one(&[0.0; 3]).is_err());
    }
}
