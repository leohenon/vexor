mod scalar {
    pub fn f32_l2(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                let d = x - y;
                d * d
            })
            .sum()
    }

    pub fn f32_dot(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    pub fn u8_l2(a: &[u8], b: &[u8]) -> u32 {
        debug_assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0u32, |acc, (&x, &y)| {
            let d = x as i32 - y as i32;
            acc.wrapping_add((d * d) as u32)
        })
    }

    pub fn u8_dot(a: &[u8], b: &[u8]) -> u32 {
        debug_assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .fold(0u32, |acc, (&x, &y)| acc.wrapping_add(x as u32 * y as u32))
    }

    pub fn hamming(a: &[u64], b: &[u64]) -> u32 {
        debug_assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
    }

    pub fn adc_lookup(codes: &[u8], tables: &[f32], m: usize) -> f32 {
        debug_assert_eq!(codes.len(), m);
        debug_assert!(tables.len() >= m * 256);
        let mut sum = 0.0f32;
        for s in 0..m {
            sum += tables[s * 256 + codes[s] as usize];
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[inline(always)]
    pub unsafe fn f32_l2(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);
        let chunks = n / 16;

        for i in 0..chunks {
            let off = i * 16;
            let d0 = vsubq_f32(
                vld1q_f32(a.as_ptr().add(off)),
                vld1q_f32(b.as_ptr().add(off)),
            );
            let d1 = vsubq_f32(
                vld1q_f32(a.as_ptr().add(off + 4)),
                vld1q_f32(b.as_ptr().add(off + 4)),
            );
            let d2 = vsubq_f32(
                vld1q_f32(a.as_ptr().add(off + 8)),
                vld1q_f32(b.as_ptr().add(off + 8)),
            );
            let d3 = vsubq_f32(
                vld1q_f32(a.as_ptr().add(off + 12)),
                vld1q_f32(b.as_ptr().add(off + 12)),
            );
            s0 = vfmaq_f32(s0, d0, d0);
            s1 = vfmaq_f32(s1, d1, d1);
            s2 = vfmaq_f32(s2, d2, d2);
            s3 = vfmaq_f32(s3, d3, d3);
        }

        s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        let mut result = vaddvq_f32(s0);
        for i in (chunks * 16)..n {
            let d = *a.get_unchecked(i) - *b.get_unchecked(i);
            result += d * d;
        }
        result
    }

    #[inline]
    pub unsafe fn f32_dot(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);
        let chunks = n / 16;

        for i in 0..chunks {
            let off = i * 16;
            s0 = vfmaq_f32(
                s0,
                vld1q_f32(a.as_ptr().add(off)),
                vld1q_f32(b.as_ptr().add(off)),
            );
            s1 = vfmaq_f32(
                s1,
                vld1q_f32(a.as_ptr().add(off + 4)),
                vld1q_f32(b.as_ptr().add(off + 4)),
            );
            s2 = vfmaq_f32(
                s2,
                vld1q_f32(a.as_ptr().add(off + 8)),
                vld1q_f32(b.as_ptr().add(off + 8)),
            );
            s3 = vfmaq_f32(
                s3,
                vld1q_f32(a.as_ptr().add(off + 12)),
                vld1q_f32(b.as_ptr().add(off + 12)),
            );
        }

        s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        let mut result = vaddvq_f32(s0);
        for i in (chunks * 16)..n {
            result += *a.get_unchecked(i) * *b.get_unchecked(i);
        }
        result
    }

    #[inline]
    pub unsafe fn u8_l2(a: &[u8], b: &[u8]) -> u32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let mut acc0 = vdupq_n_u32(0);
        let mut acc1 = vdupq_n_u32(0);
        let chunks = n / 32;

        for i in 0..chunks {
            let off = i * 32;
            let va0 = vld1q_u8(a.as_ptr().add(off));
            let vb0 = vld1q_u8(b.as_ptr().add(off));
            let va1 = vld1q_u8(a.as_ptr().add(off + 16));
            let vb1 = vld1q_u8(b.as_ptr().add(off + 16));
            let abd0 = vabdq_u8(va0, vb0);
            let abd1 = vabdq_u8(va1, vb1);
            acc0 = vpadalq_u16(acc0, vmull_u8(vget_low_u8(abd0), vget_low_u8(abd0)));
            acc0 = vpadalq_u16(acc0, vmull_u8(vget_high_u8(abd0), vget_high_u8(abd0)));
            acc1 = vpadalq_u16(acc1, vmull_u8(vget_low_u8(abd1), vget_low_u8(abd1)));
            acc1 = vpadalq_u16(acc1, vmull_u8(vget_high_u8(abd1), vget_high_u8(abd1)));
        }

        acc0 = vaddq_u32(acc0, acc1);
        let rem = chunks * 32;
        if rem + 16 <= n {
            let va = vld1q_u8(a.as_ptr().add(rem));
            let vb = vld1q_u8(b.as_ptr().add(rem));
            let abd = vabdq_u8(va, vb);
            acc0 = vpadalq_u16(acc0, vmull_u8(vget_low_u8(abd), vget_low_u8(abd)));
            acc0 = vpadalq_u16(acc0, vmull_u8(vget_high_u8(abd), vget_high_u8(abd)));
            let mut result = vaddvq_u32(acc0);
            for i in (rem + 16)..n {
                let d = *a.get_unchecked(i) as i32 - *b.get_unchecked(i) as i32;
                result = result.wrapping_add((d * d) as u32);
            }
            return result;
        }

        let mut result = vaddvq_u32(acc0);
        for i in rem..n {
            let d = *a.get_unchecked(i) as i32 - *b.get_unchecked(i) as i32;
            result = result.wrapping_add((d * d) as u32);
        }
        result
    }

    #[inline]
    pub unsafe fn u8_dot(a: &[u8], b: &[u8]) -> u32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let mut acc0 = vdupq_n_u32(0);
        let mut acc1 = vdupq_n_u32(0);
        let chunks = n / 32;

        for i in 0..chunks {
            let off = i * 32;
            let va0 = vld1q_u8(a.as_ptr().add(off));
            let vb0 = vld1q_u8(b.as_ptr().add(off));
            let va1 = vld1q_u8(a.as_ptr().add(off + 16));
            let vb1 = vld1q_u8(b.as_ptr().add(off + 16));
            acc0 = vpadalq_u16(acc0, vmull_u8(vget_low_u8(va0), vget_low_u8(vb0)));
            acc0 = vpadalq_u16(acc0, vmull_u8(vget_high_u8(va0), vget_high_u8(vb0)));
            acc1 = vpadalq_u16(acc1, vmull_u8(vget_low_u8(va1), vget_low_u8(vb1)));
            acc1 = vpadalq_u16(acc1, vmull_u8(vget_high_u8(va1), vget_high_u8(vb1)));
        }

        acc0 = vaddq_u32(acc0, acc1);
        let rem = chunks * 32;
        if rem + 16 <= n {
            let va = vld1q_u8(a.as_ptr().add(rem));
            let vb = vld1q_u8(b.as_ptr().add(rem));
            acc0 = vpadalq_u16(acc0, vmull_u8(vget_low_u8(va), vget_low_u8(vb)));
            acc0 = vpadalq_u16(acc0, vmull_u8(vget_high_u8(va), vget_high_u8(vb)));
            let mut result = vaddvq_u32(acc0);
            for i in (rem + 16)..n {
                result =
                    result.wrapping_add(*a.get_unchecked(i) as u32 * *b.get_unchecked(i) as u32);
            }
            return result;
        }

        let mut result = vaddvq_u32(acc0);
        for i in rem..n {
            result = result.wrapping_add(*a.get_unchecked(i) as u32 * *b.get_unchecked(i) as u32);
        }
        result
    }

    #[inline]
    pub unsafe fn hamming(a: &[u64], b: &[u64]) -> u32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let chunks = n / 2;
        let mut total = 0u32;
        let mut acc = vdupq_n_u8(0);

        for i in 0..chunks {
            let va = vld1q_u8(a.as_ptr().add(i * 2) as *const u8);
            let vb = vld1q_u8(b.as_ptr().add(i * 2) as *const u8);
            let xor = veorq_u8(va, vb);
            acc = vaddq_u8(acc, vcntq_u8(xor));
            if (i + 1) % 31 == 0 {
                total += vaddlvq_u8(acc) as u32;
                acc = vdupq_n_u8(0);
            }
        }

        total += vaddlvq_u8(acc) as u32;
        for i in (chunks * 2)..n {
            total += (*a.get_unchecked(i) ^ *b.get_unchecked(i)).count_ones();
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub unsafe fn f32_l2(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let mut sum = _mm256_setzero_ps();
        let chunks = n / 8;

        for i in 0..chunks {
            let va = _mm256_loadu_ps(a.as_ptr().add(i * 8));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i * 8));
            let diff = _mm256_sub_ps(va, vb);
            sum = _mm256_add_ps(sum, _mm256_mul_ps(diff, diff));
        }

        let mut result = hsum_ps(sum);
        for i in (chunks * 8)..n {
            let d = *a.get_unchecked(i) - *b.get_unchecked(i);
            result += d * d;
        }
        result
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn f32_dot(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let mut sum = _mm256_setzero_ps();
        let chunks = n / 8;

        for i in 0..chunks {
            let va = _mm256_loadu_ps(a.as_ptr().add(i * 8));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i * 8));
            sum = _mm256_add_ps(sum, _mm256_mul_ps(va, vb));
        }

        let mut result = hsum_ps(sum);
        for i in (chunks * 8)..n {
            result += *a.get_unchecked(i) * *b.get_unchecked(i);
        }
        result
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn u8_l2(a: &[u8], b: &[u8]) -> u32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let mut acc = _mm256_setzero_si256();
        let chunks = n / 16;

        for i in 0..chunks {
            let va = _mm_loadu_si128(a.as_ptr().add(i * 16) as *const __m128i);
            let vb = _mm_loadu_si128(b.as_ptr().add(i * 16) as *const __m128i);

            let va16_lo = _mm256_cvtepu8_epi16(va);
            let vb16_lo = _mm256_cvtepu8_epi16(vb);

            let diff = _mm256_sub_epi16(va16_lo, vb16_lo);
            let sq = _mm256_madd_epi16(diff, diff);
            acc = _mm256_add_epi32(acc, sq);
        }

        let mut result = hsum_epi32(acc);
        for i in (chunks * 16)..n {
            let d = *a.get_unchecked(i) as i32 - *b.get_unchecked(i) as i32;
            result = result.wrapping_add((d * d) as u32);
        }
        result
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn u8_dot(a: &[u8], b: &[u8]) -> u32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();
        let mut acc = _mm256_setzero_si256();
        let chunks = n / 16;

        for i in 0..chunks {
            let va = _mm_loadu_si128(a.as_ptr().add(i * 16) as *const __m128i);
            let vb = _mm_loadu_si128(b.as_ptr().add(i * 16) as *const __m128i);

            let va_lo = _mm256_cvtepu8_epi32(va);
            let va_hi = _mm256_cvtepu8_epi32(_mm_srli_si128(va, 8));
            let vb_lo = _mm256_cvtepu8_epi32(vb);
            let vb_hi = _mm256_cvtepu8_epi32(_mm_srli_si128(vb, 8));

            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(va_lo, vb_lo));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(va_hi, vb_hi));
        }

        let mut result = hsum_epi32(acc);
        for i in (chunks * 16)..n {
            result = result.wrapping_add(*a.get_unchecked(i) as u32 * *b.get_unchecked(i) as u32);
        }
        result
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn hamming(a: &[u64], b: &[u64]) -> u32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len();

        let low_mask = _mm256_set1_epi8(0x0f);
        let lookup = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2,
            3, 3, 4,
        );

        let mut total: u32 = 0;
        let chunks = n / 4;

        for i in 0..chunks {
            let va = _mm256_loadu_si256(a.as_ptr().add(i * 4) as *const __m256i);
            let vb = _mm256_loadu_si256(b.as_ptr().add(i * 4) as *const __m256i);
            let xor = _mm256_xor_si256(va, vb);

            let lo = _mm256_and_si256(xor, low_mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(xor, 4), low_mask);
            let popcnt_lo = _mm256_shuffle_epi8(lookup, lo);
            let popcnt_hi = _mm256_shuffle_epi8(lookup, hi);
            let popcnt8 = _mm256_add_epi8(popcnt_lo, popcnt_hi);

            let sad = _mm256_sad_epu8(popcnt8, _mm256_setzero_si256());
            total += hsum_epi64_as_u32(sad);
        }

        for i in (chunks * 4)..n {
            total += (*a.get_unchecked(i) ^ *b.get_unchecked(i)).count_ones();
        }
        total
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        let hi128 = _mm256_extractf128_ps(v, 1);
        let lo128 = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo128, hi128);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let sums2 = _mm_add_ss(sums, shuf2);
        _mm_cvtss_f32(sums2)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_epi32(v: __m256i) -> u32 {
        let hi128 = _mm256_extracti128_si256(v, 1);
        let lo128 = _mm256_castsi256_si128(v);
        let sum128 = _mm_add_epi32(lo128, hi128);
        let shuf = _mm_shuffle_epi32(sum128, 0b_01_00_11_10);
        let sums = _mm_add_epi32(sum128, shuf);
        let shuf2 = _mm_shuffle_epi32(sums, 0b_00_00_00_01);
        let sums2 = _mm_add_epi32(sums, shuf2);
        _mm_cvtsi128_si32(sums2) as u32
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_epi64_as_u32(v: __m256i) -> u32 {
        let hi128 = _mm256_extracti128_si256(v, 1);
        let lo128 = _mm256_castsi256_si128(v);
        let sum128 = _mm_add_epi64(lo128, hi128);
        let hi64 = _mm_unpackhi_epi64(sum128, sum128);
        let sum64 = _mm_add_epi64(sum128, hi64);
        _mm_cvtsi128_si64(sum64) as u32
    }
}

#[inline]
pub fn f32_l2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::f32_l2(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { avx2::f32_l2(a, b) };
    }
    #[allow(unreachable_code)]
    scalar::f32_l2(a, b)
}

#[inline]
pub fn f32_dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::f32_dot(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { avx2::f32_dot(a, b) };
    }
    #[allow(unreachable_code)]
    scalar::f32_dot(a, b)
}

#[inline]
pub fn u8_l2(a: &[u8], b: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::u8_l2(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { avx2::u8_l2(a, b) };
    }
    #[allow(unreachable_code)]
    scalar::u8_l2(a, b)
}

#[inline]
pub fn u8_dot(a: &[u8], b: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::u8_dot(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { avx2::u8_dot(a, b) };
    }
    #[allow(unreachable_code)]
    scalar::u8_dot(a, b)
}

#[inline]
pub fn hamming(a: &[u64], b: &[u64]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { neon::hamming(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { avx2::hamming(a, b) };
    }
    #[allow(unreachable_code)]
    scalar::hamming(a, b)
}

#[inline]
pub fn adc_lookup(codes: &[u8], tables: &[f32], m: usize) -> f32 {
    scalar::adc_lookup(codes, tables, m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_f32_vecs(dim: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut a = Vec::with_capacity(dim);
        let mut b = Vec::with_capacity(dim);
        let mut s = seed;
        for _ in 0..dim {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            a.push((s >> 33) as f32 / 1000.0);
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            b.push((s >> 33) as f32 / 1000.0);
        }
        (a, b)
    }

    fn make_u8_vecs(dim: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
        let mut a = Vec::with_capacity(dim);
        let mut b = Vec::with_capacity(dim);
        let mut s = seed;
        for _ in 0..dim {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            a.push((s >> 56) as u8);
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            b.push((s >> 56) as u8);
        }
        (a, b)
    }

    fn make_u64_vecs(len: usize, seed: u64) -> (Vec<u64>, Vec<u64>) {
        let mut a = Vec::with_capacity(len);
        let mut b = Vec::with_capacity(len);
        let mut s = seed;
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            a.push(s);
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            b.push(s);
        }
        (a, b)
    }

    fn f32_close(a: f32, b: f32) -> bool {
        let diff = (a - b).abs();
        let mag = a.abs().max(b.abs()).max(1.0);
        diff / mag < 1e-6
    }

    #[test]
    fn simd_parity_f32_l2() {
        for &dim in &[1, 7, 8, 15, 16, 31, 32, 127, 128, 129, 256, 1000] {
            let (a, b) = make_f32_vecs(dim, 42);
            let got = f32_l2(&a, &b);
            let want = scalar::f32_l2(&a, &b);
            assert!(f32_close(got, want), "f32_l2 dim={dim}: {got} != {want}");
        }
    }

    #[test]
    fn simd_parity_f32_dot() {
        for &dim in &[1, 7, 8, 15, 16, 31, 32, 127, 128, 129, 256, 1000] {
            let (a, b) = make_f32_vecs(dim, 99);
            let got = f32_dot(&a, &b);
            let want = scalar::f32_dot(&a, &b);
            assert!(f32_close(got, want), "f32_dot dim={dim}: {got} != {want}");
        }
    }

    #[test]
    fn simd_parity_u8_l2() {
        for &dim in &[1, 7, 8, 15, 16, 31, 32, 127, 128, 129, 256, 1000] {
            let (a, b) = make_u8_vecs(dim, 77);
            let got = u8_l2(&a, &b);
            let want = scalar::u8_l2(&a, &b);
            assert_eq!(got, want, "u8_l2 dim={dim}");
        }
    }

    #[test]
    fn simd_parity_u8_dot() {
        for &dim in &[1, 7, 8, 15, 16, 31, 32, 127, 128, 129, 256, 1000] {
            let (a, b) = make_u8_vecs(dim, 55);
            let got = u8_dot(&a, &b);
            let want = scalar::u8_dot(&a, &b);
            assert_eq!(got, want, "u8_dot dim={dim}");
        }
    }

    #[test]
    fn simd_parity_hamming() {
        for &len in &[1, 2, 3, 4, 7, 8, 12, 16, 32] {
            let (a, b) = make_u64_vecs(len, 33);
            let got = hamming(&a, &b);
            let want = scalar::hamming(&a, &b);
            assert_eq!(got, want, "hamming len={len}");
        }
    }

    #[test]
    fn hamming_identity() {
        let a = vec![0xDEADBEEFu64; 4];
        assert_eq!(hamming(&a, &a), 0);
    }

    #[test]
    fn hamming_complement() {
        let a = vec![0u64; 4];
        let b = vec![u64::MAX; 4];
        assert_eq!(hamming(&a, &b), 256);
    }
}
