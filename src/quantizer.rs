use crate::error::{self, Result};
use crate::ord::FloatOrd;
use crate::topk::TopK;

pub trait Quantizer {
    fn dim(&self) -> usize;
    fn code_size(&self) -> usize;
    fn encode_one_into(&self, vector: &[f32], out: &mut [u8]) -> Result<()>;
    fn distance_one(&self, query: &[f32], code: &[u8]) -> f32;

    fn search(&self, codes: &[u8], n: usize, query: &[f32], k: usize) -> Result<Vec<(u32, f32)>> {
        error::check_dim(self.dim(), query.len())?;
        let cs = self.code_size();
        if codes.len() != n * cs {
            return Err(crate::error::VorqError::DimensionMismatch {
                expected: n * cs,
                got: codes.len(),
            });
        }
        let k = k.min(n);
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut topk = TopK::new(k);
        for i in 0..n {
            let code = &codes[i * cs..(i + 1) * cs];
            topk.push(FloatOrd(self.distance_one(query, code)), i as u32);
        }
        Ok(topk.into_sorted(|d| d.0))
    }
}
