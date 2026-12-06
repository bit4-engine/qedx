use alloc::vec;
use alloc::vec::Vec;

use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::float_math::{atan2_f64, cos_f64, sin_f64, sqrt_f64};
use crate::linalg::ExactMatrix;
use crate::num::ExactRat;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactEigenpair {
    pub eigenvalue: ExactRat,
    pub basis: Vec<Vec<ExactRat>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LuResult {
    pub p: Vec<usize>,
    pub l: Vec<Vec<f64>>,
    pub u: Vec<Vec<f64>>,
    pub det_approx: f64,
    pub sign: i8,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QrResult {
    pub q: Vec<Vec<f64>>,
    pub r: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NumericEigenResult {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FftBin {
    pub index: usize,
    pub re: f64,
    pub im: f64,
    pub magnitude: f64,
    pub phase_rad: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SvdResult {
    pub u: Vec<Vec<f64>>,
    pub s: Vec<f64>,
    pub vt: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LeastSquaresResult {
    pub x: Vec<f64>,
    pub residual_norm: f64,
    pub rank: usize,
}

/// Exact rational eigenvalues and nullspace eigenbases for `1x1`, `2x2`, or `3x3` matrices.
pub fn exact_eigenpairs(mat: &ExactMatrix, budget: &mut Budget) -> QedxResult<Vec<ExactEigenpair>> {
    if mat.rows != mat.cols {
        return Err(QedxError::InvalidExpression(
            "exact_eigenpairs requires square matrix",
        ));
    }
    let n = mat.rows;
    let char_p = mat.characteristic_poly(budget)?;
    let fact = char_p.factor_over_q(budget)?;

    let mut out: Vec<ExactEigenpair> = Vec::new();
    for (factor, _) in fact.factors {
        if factor.degree() == 1 && !factor.coeffs[1].is_zero() {
            let lambda = factor.coeffs[0].neg(budget)?.div(&factor.coeffs[1], budget)?;
            if out.iter().any(|e| e.eigenvalue == lambda) {
                continue;
            }
            let mut shifted = mat.clone();
            for i in 0..n {
                let diag = shifted.get(i, i).sub(&lambda, budget)?;
                shifted.set(i, i, diag);
            }
            let basis = shifted.nullspace(budget)?;
            if !basis.is_empty() {
                out.push(ExactEigenpair {
                    eigenvalue: lambda,
                    basis,
                });
            }
        }
    }
    Ok(out)
}

fn validate_square_f64(mat: &[Vec<f64>], max_n: usize, op: &'static str) -> QedxResult<usize> {
    let n = mat.len();
    if n == 0 || n > max_n {
        return Err(QedxError::DomainError(op));
    }
    for row in mat {
        if row.len() != n || row.iter().any(|v| !v.is_finite()) {
            return Err(QedxError::InvalidExpression(
                "matrix must be square with finite entries",
            ));
        }
    }
    Ok(n)
}

/// Partial-pivoted LU decomposition `P * A = L * U` for square matrices (`1..=32`).
pub fn lu_decompose(mat: &[Vec<f64>], budget: &mut Budget) -> QedxResult<LuResult> {
    let n = validate_square_f64(mat, 32, "lu_decompose supports 1x1..32x32 matrices")?;
    let mut p: Vec<usize> = (0..n).collect();
    let mut u: Vec<Vec<f64>> = mat.to_vec();
    let mut l: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
    for (i, row) in l.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let mut sign: i8 = 1;

    for k in 0..n {
        budget.consume(1)?;
        let mut piv = k;
        let mut max_abs = u[k][k].abs();
        for (r, row) in u.iter().enumerate().skip(k + 1) {
            let v = row[k].abs();
            if v > max_abs {
                max_abs = v;
                piv = r;
            }
        }
        if piv != k {
            u.swap(k, piv);
            p.swap(k, piv);
            let (top, bot) = l.split_at_mut(piv);
            top[k][..k].swap_with_slice(&mut bot[0][..k]);
            sign = -sign;
        }

        let piv_val = u[k][k];
        if piv_val.abs() <= 1e-14 {
            for row in u.iter_mut().skip(k + 1) {
                row[k] = 0.0;
            }
            continue;
        }

        for r in (k + 1)..n {
            budget.consume(1)?;
            let factor = u[r][k] / piv_val;
            l[r][k] = factor;
            u[r][k] = 0.0;
            let piv_tail: Vec<f64> = u[k][(k + 1)..n].to_vec();
            for (offset, pv) in piv_tail.iter().enumerate() {
                u[r][k + 1 + offset] -= factor * pv;
            }
        }
    }

    let mut det_approx = f64::from(sign);
    for (i, row) in u.iter().enumerate() {
        det_approx *= row[i];
    }

    Ok(LuResult {
        p,
        l,
        u,
        det_approx,
        sign,
    })
}

/// Householder QR decomposition `A = Q * R` (`m >= n`, `m, n <= 32`).
#[allow(clippy::needless_range_loop)]
pub fn qr_decompose(mat: &[Vec<f64>], budget: &mut Budget) -> QedxResult<QrResult> {
    let m = mat.len();
    if m == 0 || m > 32 {
        return Err(QedxError::DomainError("qr_decompose supports up to 32 rows"));
    }
    let n = mat[0].len();
    if n == 0 || n > m {
        return Err(QedxError::InvalidExpression(
            "qr_decompose requires 1 <= cols <= rows",
        ));
    }
    for row in mat {
        if row.len() != n || row.iter().any(|v| !v.is_finite()) {
            return Err(QedxError::InvalidExpression(
                "qr_decompose requires rectangular matrix with finite entries",
            ));
        }
    }

    let mut r: Vec<Vec<f64>> = mat.to_vec();
    let mut q: Vec<Vec<f64>> = vec![vec![0.0; m]; m];
    for (i, row) in q.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    let steps = if m == n { n.saturating_sub(1) } else { n };
    for k in 0..steps {
        budget.consume(1)?;
        let mut norm_sq = 0.0;
        for row in r.iter().skip(k) {
            norm_sq += row[k] * row[k];
        }
        let norm = sqrt_f64(norm_sq);
        if !norm.is_finite() || norm <= 1e-15 {
            continue;
        }
        let alpha = if r[k][k] >= 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = Vec::with_capacity(m - k);
        v.push(r[k][k] - alpha);
        for row in r.iter().skip(k + 1) {
            v.push(row[k]);
        }

        let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
        if v_norm_sq <= 1e-30 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply H to R[k..m][k..n] on the left
        for col in k..n {
            let mut dot = 0.0;
            for (idx, &vi) in v.iter().enumerate() {
                dot += vi * r[k + idx][col];
            }
            let scale = beta * dot;
            for (idx, &vi) in v.iter().enumerate() {
                r[k + idx][col] -= scale * vi;
            }
        }
        r[k][k] = alpha;
        for row in r.iter_mut().skip(k + 1) {
            row[k] = 0.0;
        }

        // Apply H to Q[0..m][k..m] on the right
        for row in q.iter_mut() {
            budget.consume(1)?;
            let mut dot = 0.0;
            for (idx, &vi) in v.iter().enumerate() {
                dot += row[k + idx] * vi;
            }
            let scale = beta * dot;
            for (idx, &vi) in v.iter().enumerate() {
                row[k + idx] -= scale * vi;
            }
        }
    }

    Ok(QrResult { q, r })
}

/// Cyclic Jacobi eigenvalue/eigenvector solver for symmetric square matrices (`n <= 16`).
#[allow(clippy::needless_range_loop)]
pub fn symmetric_jacobi_eigen(
    mat: &[Vec<f64>],
    budget: &mut Budget,
) -> QedxResult<NumericEigenResult> {
    let n = validate_square_f64(mat, 16, "symmetric_jacobi_eigen supports up to 16x16")?;
    for (i, row) in mat.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if (v - mat[j][i]).abs() > 1e-8 {
                return Err(QedxError::InvalidExpression(
                    "symmetric_jacobi_eigen requires a symmetric matrix",
                ));
            }
        }
    }

    let mut a: Vec<Vec<f64>> = mat.to_vec();
    let mut vecs: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
    for (i, row) in vecs.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _sweep in 0..64 {
        let mut max_off = 0.0_f64;
        for (p, row) in a.iter().enumerate() {
            for &val in row.iter().skip(p + 1) {
                let av = val.abs();
                if av > max_off {
                    max_off = av;
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                budget.consume(1)?;
                let apq = a[p][q];
                if apq.abs() <= 1e-14 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + sqrt_f64(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
                };
                let c = 1.0 / sqrt_f64(1.0 + t * t);
                let s = t * c;

                let app = a[p][p] - t * apq;
                let aqq = a[q][q] + t * apq;
                a[p][p] = app;
                a[q][q] = aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k][p];
                    let akq = a[k][q];
                    let new_kp = c * akp - s * akq;
                    let new_kq = s * akp + c * akq;
                    a[k][p] = new_kp;
                    a[p][k] = new_kp;
                    a[k][q] = new_kq;
                    a[q][k] = new_kq;
                }

                for vrow in vecs.iter_mut() {
                    let vp = vrow[p];
                    let vq = vrow[q];
                    vrow[p] = c * vp - s * vq;
                    vrow[q] = s * vp + c * vq;
                }
            }
        }
    }

    let mut pairs: Vec<(f64, Vec<f64>)> = (0..n)
        .map(|j| {
            let col: Vec<f64> = vecs.iter().map(|row| row[j]).collect();
            (a[j][j], col)
        })
        .collect();
    pairs.sort_by(|lhs, rhs| rhs.0.total_cmp(&lhs.0));

    let eigenvalues = pairs.iter().map(|(e, _)| *e).collect();
    let eigenvectors = pairs.into_iter().map(|(_, v)| v).collect();

    Ok(NumericEigenResult {
        eigenvalues,
        eigenvectors,
    })
}

fn matmul_f64(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m = a.len();
    let k_len = a[0].len();
    let n = b[0].len();
    let mut out = vec![vec![0.0; n]; m];
    for (i, a_row) in a.iter().enumerate() {
        for (k, &av) in a_row.iter().enumerate().take(k_len) {
            for (j, out_ij) in out[i].iter_mut().enumerate().take(n) {
                *out_ij += av * b[k][j];
            }
        }
    }
    out
}

/// Real Schur / QR iteration eigenvalue estimator returning `(re, im)` pairs (`n <= 16`).
pub fn qr_eigenvalues_real(mat: &[Vec<f64>], budget: &mut Budget) -> QedxResult<Vec<(f64, f64)>> {
    let n = validate_square_f64(mat, 16, "qr_eigenvalues_real supports up to 16x16")?;
    let mut a: Vec<Vec<f64>> = mat.to_vec();

    for iter in 0..140 {
        budget.consume(1)?;
        // Small periodic tie-breaking shift so equal-magnitude real eigenvalues (+-lambda) split.
        let shift = if n >= 3 && (iter == 35 || iter == 75) {
            0.071_319
        } else {
            0.0
        };
        if shift != 0.0 {
            for (i, row) in a.iter_mut().enumerate() {
                row[i] -= shift;
            }
        }
        let qr = qr_decompose(&a, budget)?;
        a = matmul_f64(&qr.r, &qr.q);
        if shift != 0.0 {
            for (i, row) in a.iter_mut().enumerate() {
                row[i] += shift;
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        if i + 1 < n && a[i + 1][i].abs() > 1e-6 {
            let a00 = a[i][i];
            let a01 = a[i][i + 1];
            let a10 = a[i + 1][i];
            let a11 = a[i + 1][i + 1];
            let tr = a00 + a11;
            let det = a00 * a11 - a01 * a10;
            let disc = tr * tr - 4.0 * det;
            if disc >= 0.0 {
                let s = sqrt_f64(disc);
                out.push((0.5 * (tr + s), 0.0));
                out.push((0.5 * (tr - s), 0.0));
            } else {
                let im = 0.5 * sqrt_f64(-disc);
                out.push((0.5 * tr, im));
                out.push((0.5 * tr, -im));
            }
            i += 2;
        } else {
            out.push((a[i][i], 0.0));
            i += 1;
        }
    }
    Ok(out)
}

/// 1D Fast Fourier Transform (iterative radix-2 Cooley-Tukey for powers of two `<= 4096`, direct DFT for arbitrary lengths `<= 256`).
pub fn fft_1d(samples: &[f64], budget: &mut Budget) -> QedxResult<Vec<FftBin>> {
    let n = samples.len();
    if n == 0 {
        return Err(QedxError::InvalidExpression("fft_1d requires non-empty signal"));
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Err(QedxError::InvalidExpression("fft_1d samples must be finite"));
    }

    let (re, im) = if n.is_power_of_two() {
        if n > 4096 {
            return Err(QedxError::DomainError("fft_1d supports power-of-2 up to 4096"));
        }
        radix2_complex_fft(samples, false, budget)?
    } else {
        if n > 256 {
            return Err(QedxError::DomainError(
                "fft_1d direct DFT supports non-power-of-2 up to 256",
            ));
        }
        direct_dft(samples, budget)?
    };

    let mut bins = Vec::with_capacity(n);
    for k in 0..n {
        let r = re[k];
        let im_k = im[k];
        let magnitude = sqrt_f64(r * r + im_k * im_k);
        let phase_rad = if magnitude <= 1e-15 {
            0.0
        } else {
            atan2_f64(im_k, r).unwrap_or(0.0)
        };
        bins.push(FftBin {
            index: k,
            re: r,
            im: im_k,
            magnitude,
            phase_rad,
        });
    }
    Ok(bins)
}

/// Inverse 1D Discrete Fourier Transform recovering real-valued time-domain samples.
pub fn ifft_1d(bins: &[(f64, f64)], budget: &mut Budget) -> QedxResult<Vec<f64>> {
    let n = bins.len();
    if n == 0 {
        return Err(QedxError::InvalidExpression("ifft_1d requires non-empty bins"));
    }
    if bins.iter().any(|&(r, im)| !r.is_finite() || !im.is_finite()) {
        return Err(QedxError::InvalidExpression("ifft_1d bins must be finite"));
    }

    let nf = n as f64;
    let two_pi = 2.0 * core::f64::consts::PI;
    if n.is_power_of_two() && n <= 4096 {
        let mut re: Vec<f64> = bins.iter().map(|b| b.0).collect();
        let mut im: Vec<f64> = bins.iter().map(|b| b.1).collect();
        radix2_complex_inplace(&mut re, &mut im, true, budget)?;
        return Ok(re.into_iter().map(|v| v / nf).collect());
    }
    if n > 256 {
        return Err(QedxError::DomainError(
            "ifft_1d direct IDFT supports non-power-of-2 up to 256",
        ));
    }
    let mut out = Vec::with_capacity(n);
    for t in 0..n {
        budget.consume(1)?;
        let mut sum_re = 0.0;
        for (k, &(rk, ik)) in bins.iter().enumerate() {
            let angle = two_pi * ((k * t) as f64) / nf;
            let c = cos_f64(angle);
            let s = sin_f64(angle);
            sum_re += rk * c - ik * s;
        }
        out.push(sum_re / nf);
    }
    Ok(out)
}

fn direct_dft(samples: &[f64], budget: &mut Budget) -> QedxResult<(Vec<f64>, Vec<f64>)> {
    let n = samples.len();
    let nf = n as f64;
    let two_pi = 2.0 * core::f64::consts::PI;
    let mut re = Vec::with_capacity(n);
    let mut im = Vec::with_capacity(n);
    for k in 0..n {
        budget.consume(1)?;
        let mut sr = 0.0;
        let mut si = 0.0;
        for (t, &x) in samples.iter().enumerate() {
            let angle = -two_pi * ((k * t) as f64) / nf;
            sr += x * cos_f64(angle);
            si += x * sin_f64(angle);
        }
        re.push(sr);
        im.push(si);
    }
    Ok((re, im))
}

fn radix2_complex_fft(
    samples: &[f64],
    inverse: bool,
    budget: &mut Budget,
) -> QedxResult<(Vec<f64>, Vec<f64>)> {
    let mut re = samples.to_vec();
    let mut im = vec![0.0; samples.len()];
    radix2_complex_inplace(&mut re, &mut im, inverse, budget)?;
    Ok((re, im))
}

fn radix2_complex_inplace(
    re: &mut [f64],
    im: &mut [f64],
    inverse: bool,
    budget: &mut Budget,
) -> QedxResult<()> {
    let n = re.len();
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        budget.consume(1)?;
        let ang = sign * 2.0 * core::f64::consts::PI / (len as f64);
        let wlen_re = cos_f64(ang);
        let wlen_im = sin_f64(ang);
        let half = len / 2;
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0_f64;
            let mut w_im = 0.0_f64;
            for k in 0..half {
                let idx0 = start + k;
                let idx1 = idx0 + half;
                let t_re = re[idx1] * w_re - im[idx1] * w_im;
                let t_im = re[idx1] * w_im + im[idx1] * w_re;
                let u_re = re[idx0];
                let u_im = im[idx0];
                re[idx0] = u_re + t_re;
                im[idx0] = u_im + t_im;
                re[idx1] = u_re - t_re;
                im[idx1] = u_im - t_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
        }
        len <<= 1;
    }
    Ok(())
}

fn transpose_f64(mat: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m = mat.len();
    let n = mat.first().map_or(0, Vec::len);
    let mut out = vec![vec![0.0; m]; n];
    for (i, row) in mat.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            out[j][i] = v;
        }
    }
    out
}

/// Thin SVD decomposition `A = U * diag(S) * V^T` (`1 <= m, n <= 16`) via Jacobi eigendecomposition of `A^T A`.
#[allow(clippy::needless_range_loop)]
pub fn svd_decompose(mat: &[Vec<f64>], budget: &mut Budget) -> QedxResult<SvdResult> {
    let m = mat.len();
    if m == 0 || m > 16 {
        return Err(QedxError::DomainError("svd_decompose supports 1..=16 rows"));
    }
    let n = mat[0].len();
    if n == 0 || n > 16 {
        return Err(QedxError::DomainError("svd_decompose supports 1..=16 cols"));
    }
    for row in mat {
        if row.len() != n || row.iter().any(|v| !v.is_finite()) {
            return Err(QedxError::InvalidExpression(
                "svd_decompose requires rectangular matrix with finite entries",
            ));
        }
    }

    if m < n {
        let at = transpose_f64(mat);
        let sub = svd_decompose(&at, budget)?;
        return Ok(SvdResult {
            u: transpose_f64(&sub.vt),
            s: sub.s,
            vt: transpose_f64(&sub.u),
        });
    }

    let at = transpose_f64(mat);
    let ata = matmul_f64(&at, mat);
    let eig = symmetric_jacobi_eigen(&ata, budget)?;
    let s: Vec<f64> = eig
        .eigenvalues
        .iter()
        .map(|&ev| sqrt_f64(ev.max(0.0)))
        .collect();
    let vt = eig.eigenvectors;

    let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(n);
    for j in 0..n {
        budget.consume(1)?;
        let mut col = vec![0.0; m];
        if s[j] > 1e-11 {
            let inv_s = 1.0 / s[j];
            for i in 0..m {
                let mut dot = 0.0;
                for c in 0..n {
                    dot += mat[i][c] * vt[j][c];
                }
                col[i] = dot * inv_s;
            }
            for prev in &u_cols {
                let proj: f64 = col.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                for i in 0..m {
                    col[i] -= proj * prev[i];
                }
            }
            let nrm = sqrt_f64(col.iter().map(|v| v * v).sum());
            if nrm > 1e-12 {
                for v in &mut col {
                    *v /= nrm;
                }
                u_cols.push(col);
                continue;
            }
        }

        // Complete orthonormal column in orthogonal complement of existing U columns
        let mut best_col = vec![0.0; m];
        let mut best_nrm = -1.0_f64;
        for basis_idx in 0..m {
            let mut cand = vec![0.0; m];
            cand[basis_idx] = 1.0;
            for prev in &u_cols {
                let proj: f64 = cand.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                for i in 0..m {
                    cand[i] -= proj * prev[i];
                }
            }
            let nrm = sqrt_f64(cand.iter().map(|v| v * v).sum());
            if nrm > best_nrm {
                best_nrm = nrm;
                best_col = cand;
            }
        }
        if best_nrm > 1e-12 {
            for v in &mut best_col {
                *v /= best_nrm;
            }
        }
        u_cols.push(best_col);
    }

    let mut u = vec![vec![0.0; n]; m];
    for col in 0..n {
        for row in 0..m {
            u[row][col] = u_cols[col][row];
        }
    }

    Ok(SvdResult { u, s, vt })
}

/// Linear least-squares solver `min ||A*x - b||_2` via Householder QR (with SVD minimum-norm fallback).
#[allow(clippy::needless_range_loop)]
pub fn least_squares_qr(
    a: &[Vec<f64>],
    b: &[f64],
    budget: &mut Budget,
) -> QedxResult<LeastSquaresResult> {
    let m = a.len();
    if m == 0 || m > 32 {
        return Err(QedxError::DomainError(
            "least_squares_qr supports 1..=32 rows",
        ));
    }
    let n = a[0].len();
    if n == 0 || n > m {
        return Err(QedxError::InvalidExpression(
            "least_squares_qr requires 1 <= cols <= rows",
        ));
    }
    if b.len() != m || b.iter().any(|v| !v.is_finite()) {
        return Err(QedxError::InvalidExpression(
            "RHS vector length must match row count and be finite",
        ));
    }
    let qr = qr_decompose(a, budget)?;
    let mut qt_b = vec![0.0; m];
    for i in 0..m {
        let mut dot = 0.0;
        for r in 0..m {
            dot += qr.q[r][i] * b[r];
        }
        qt_b[i] = dot;
    }

    let full_rank_count = (0..n).filter(|&i| qr.r[i][i].abs() > 1e-11).count();
    let (x, rank) = if full_rank_count == n {
        let mut sol = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = qt_b[i];
            for j in (i + 1)..n {
                sum -= qr.r[i][j] * sol[j];
            }
            sol[i] = sum / qr.r[i][i];
        }
        (sol, n)
    } else if m <= 16 && n <= 16 {
        let svd = svd_decompose(a, budget)?;
        let k = svd.s.len();
        let mut sol = vec![0.0; n];
        let mut rk = 0usize;
        for j in 0..k {
            if svd.s[j] > 1e-11 {
                rk += 1;
                let mut ut_b = 0.0;
                for i in 0..m {
                    ut_b += svd.u[i][j] * b[i];
                }
                let scale = ut_b / svd.s[j];
                for c in 0..n {
                    sol[c] += scale * svd.vt[j][c];
                }
            }
        }
        (sol, rk)
    } else {
        return Err(QedxError::DomainError(
            "rank-deficient system exceeds 16x16 SVD fallback limit",
        ));
    };

    let mut r_sq = 0.0;
    for i in 0..m {
        let mut ax_i = 0.0;
        for j in 0..n {
            ax_i += a[i][j] * x[j];
        }
        let d = ax_i - b[i];
        r_sq += d * d;
    }
    let residual_norm = sqrt_f64(r_sq);
    Ok(LeastSquaresResult {
        x,
        residual_norm,
        rank,
    })
}
