#![allow(clippy::needless_range_loop)]

pub(crate) fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j];
        }
    }
    out
}

pub(crate) fn mat_mul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            for j in 0..n {
                c[i * n + j] += aip * b[p * n + j];
            }
        }
    }
    c
}

pub(crate) fn mat_vec_mul(r: &[f32], dim: usize, v: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; dim];
    for i in 0..dim {
        let off = i * dim;
        let mut sum = 0.0;
        for j in 0..dim {
            sum += r[off + j] * v[j];
        }
        out[i] = sum;
    }
    out
}

pub(crate) fn rotate_batch(r: &[f32], data: &[f32], n: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0; n * dim];
    for i in 0..n {
        let src = &data[i * dim..(i + 1) * dim];
        let dst = &mut out[i * dim..(i + 1) * dim];
        for row in 0..dim {
            let off = row * dim;
            let mut sum = 0.0;
            for col in 0..dim {
                sum += r[off + col] * src[col];
            }
            dst[row] = sum;
        }
    }
    out
}

pub(crate) fn atb(a: &[f32], b: &[f32], n: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0; dim * dim];
    for v in 0..n {
        let ar = &a[v * dim..(v + 1) * dim];
        let br = &b[v * dim..(v + 1) * dim];
        for i in 0..dim {
            let ai = ar[i];
            let row = i * dim;
            for j in 0..dim {
                out[row + j] += ai * br[j];
            }
        }
    }
    out
}

pub(crate) fn covariance(data: &[f32], n: usize, dim: usize) -> Vec<f32> {
    let mut mean = vec![0.0f32; dim];
    for vec in data.chunks_exact(dim) {
        for (m, &v) in mean.iter_mut().zip(vec) {
            *m += v;
        }
    }
    let inv_n = 1.0 / n as f32;
    mean.iter_mut().for_each(|m| *m *= inv_n);

    let mut cov = vec![0.0f32; dim * dim];
    for vec in data.chunks_exact(dim) {
        for i in 0..dim {
            let di = vec[i] - mean[i];
            let row = i * dim;
            for j in i..dim {
                cov[row + j] += di * (vec[j] - mean[j]);
            }
        }
    }
    for i in 0..dim {
        for j in i..dim {
            cov[i * dim + j] *= inv_n;
            cov[j * dim + i] = cov[i * dim + j];
        }
    }
    cov
}

pub(crate) fn symmetric_eigen(matrix: &[f32], dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut a = matrix.to_vec();
    let mut v = vec![0.0f32; dim * dim];
    for i in 0..dim {
        v[i * dim + i] = 1.0;
    }

    let max_sweeps = 100;
    let tol = 1e-10f32;

    for _ in 0..max_sweeps {
        let mut off_diag = 0.0f32;
        for i in 0..dim {
            for j in (i + 1)..dim {
                off_diag += a[i * dim + j] * a[i * dim + j];
            }
        }
        if off_diag.sqrt() < tol {
            break;
        }

        for p in 0..dim {
            for q in (p + 1)..dim {
                let apq = a[p * dim + q];
                if apq.abs() < tol * 0.01 {
                    continue;
                }

                let app = a[p * dim + p];
                let aqq = a[q * dim + q];
                let theta = 0.5 * (aqq - app) / apq;
                let t = if theta.abs() > 1e15 {
                    0.5 / theta
                } else {
                    let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
                    sign / (theta.abs() + (1.0 + theta * theta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let tau = s / (1.0 + c);

                a[p * dim + p] -= t * apq;
                a[q * dim + q] += t * apq;
                a[p * dim + q] = 0.0;
                a[q * dim + p] = 0.0;

                for r in 0..dim {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * dim + p];
                    let arq = a[r * dim + q];
                    a[r * dim + p] = arp - s * (arq + tau * arp);
                    a[p * dim + r] = a[r * dim + p];
                    a[r * dim + q] = arq + s * (arp - tau * arq);
                    a[q * dim + r] = a[r * dim + q];
                }

                for r in 0..dim {
                    let vrp = v[r * dim + p];
                    let vrq = v[r * dim + q];
                    v[r * dim + p] = vrp - s * (vrq + tau * vrp);
                    v[r * dim + q] = vrq + s * (vrp - tau * vrq);
                }
            }
        }
    }

    let mut indices: Vec<usize> = (0..dim).collect();
    indices.sort_unstable_by(|&i, &j| a[j * dim + j].total_cmp(&a[i * dim + i]));

    let eigenvalues: Vec<f32> = indices.iter().map(|&i| a[i * dim + i]).collect();
    let mut eigenvectors = vec![0.0f32; dim * dim];
    for (new_col, &old_col) in indices.iter().enumerate() {
        for row in 0..dim {
            eigenvectors[row * dim + new_col] = v[row * dim + old_col];
        }
    }

    (eigenvalues, eigenvectors)
}

pub(crate) fn procrustes(matrix: &[f32], dim: usize) -> Vec<f32> {
    let mt = transpose(matrix, dim, dim);
    let mtm = mat_mul(&mt, matrix, dim, dim, dim);
    let (_, v) = symmetric_eigen(&mtm, dim);

    let mmt = mat_mul(matrix, &mt, dim, dim, dim);
    let (_, mut u) = symmetric_eigen(&mmt, dim);

    let mv = mat_mul(matrix, &v, dim, dim, dim);
    for j in 0..dim {
        let mut dot = 0.0f32;
        for i in 0..dim {
            dot += mv[i * dim + j] * u[i * dim + j];
        }
        if dot < 0.0 {
            for i in 0..dim {
                u[i * dim + j] = -u[i * dim + j];
            }
        }
    }

    let vt = transpose(&v, dim, dim);
    mat_mul(&u, &vt, dim, dim, dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_roundtrip() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let at = transpose(&a, 2, 3);
        assert_eq!(at, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        let att = transpose(&at, 3, 2);
        assert_eq!(att, a);
    }

    #[test]
    fn mat_mul_identity() {
        let id = vec![1.0, 0.0, 0.0, 1.0];
        let a = vec![3.0, 4.0, 5.0, 6.0];
        let c = mat_mul(&id, &a, 2, 2, 2);
        assert_eq!(c, a);
    }

    #[test]
    fn symmetric_eigen_diagonal() {
        let m = vec![3.0, 0.0, 0.0, 1.0];
        let (vals, vecs) = symmetric_eigen(&m, 2);
        assert!((vals[0] - 3.0).abs() < 1e-6);
        assert!((vals[1] - 1.0).abs() < 1e-6);
        let reconstructed = mat_mul(
            &mat_mul(&vecs, &[vals[0], 0.0, 0.0, vals[1]], 2, 2, 2),
            &transpose(&vecs, 2, 2),
            2,
            2,
            2,
        );
        for (a, b) in reconstructed.iter().zip(m.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn procrustes_orthogonal() {
        let m = vec![1.0, 2.0, 3.0, 4.0];
        let r = procrustes(&m, 2);
        let rt = transpose(&r, 2, 2);
        let rrt = mat_mul(&r, &rt, 2, 2, 2);
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (rrt[i * 2 + j] - expected).abs() < 1e-5,
                    "R R^T [{i},{j}] = {}, expected {expected}",
                    rrt[i * 2 + j]
                );
            }
        }
    }

    #[test]
    fn covariance_uniform() {
        let data = vec![0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 2.0, 2.0];
        let cov = covariance(&data, 4, 2);
        assert!((cov[0] - 1.0).abs() < 1e-6);
        assert!(cov[1].abs() < 1e-6);
        assert!(cov[2].abs() < 1e-6);
        assert!((cov[3] - 1.0).abs() < 1e-6);
    }
}
