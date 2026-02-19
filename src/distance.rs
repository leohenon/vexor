use crate::simd;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Metric {
    /// Squared Euclidean distance.
    L2,
    /// Negative dot product (higher dot = more similar).
    DotProduct,
    /// `1 - cos(a, b)`.
    Cosine,
}

pub fn distance(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        Metric::L2 => simd::f32_l2(a, b),
        Metric::DotProduct => -simd::f32_dot(a, b),
        Metric::Cosine => {
            let dot = simd::f32_dot(a, b);
            let na = simd::f32_dot(a, a).sqrt();
            let nb = simd::f32_dot(b, b).sqrt();
            let denom = na * nb;
            if denom < f32::EPSILON {
                1.0
            } else {
                1.0 - dot / denom
            }
        }
    }
}

pub fn normalize(v: &mut [f32]) {
    let norm = simd::f32_dot(v, v).sqrt();
    if norm > f32::EPSILON {
        let inv = 1.0 / norm;
        v.iter_mut().for_each(|x| *x *= inv);
    }
}
