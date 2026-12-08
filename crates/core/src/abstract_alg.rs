use alloc::vec;
use alloc::vec::Vec;

use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::linalg::ExactMatrix;
use crate::num::{ExactInt, ExactRat};
use crate::num_theory::{is_prime, mod_inv, prime_factorize};

/// Polynomial over finite prime field `F_p` (`p` prime, coefficients ascending `c_0 + c_1*x + ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FpPoly {
    pub p: u64,
    pub coeffs: Vec<u64>,
}

impl FpPoly {
    pub fn new(p: u64, mut coeffs: Vec<u64>) -> QedxResult<Self> {
        let mut budget = Budget::default_native();
        let p_int = ExactInt::from_u64(p);
        if !is_prime(&p_int, &mut budget)? {
            return Err(QedxError::DomainError("FpPoly modulus must be prime"));
        }
        for c in &mut coeffs {
            *c %= p;
        }
        while matches!(coeffs.last(), Some(&0)) {
            coeffs.pop();
        }
        Ok(Self { p, coeffs })
    }

    pub fn zero(p: u64) -> QedxResult<Self> {
        Self::new(p, Vec::new())
    }

    pub fn one(p: u64) -> QedxResult<Self> {
        Self::new(p, vec![1])
    }

    pub fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    pub fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    pub fn lc(&self) -> u64 {
        *self.coeffs.last().unwrap_or(&0)
    }

    pub fn add(&self, rhs: &Self) -> QedxResult<Self> {
        if self.p != rhs.p {
            return Err(QedxError::DomainError("mismatched field characteristic"));
        }
        let n = self.coeffs.len().max(rhs.coeffs.len());
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let a = *self.coeffs.get(i).unwrap_or(&0);
            let b = *rhs.coeffs.get(i).unwrap_or(&0);
            out.push((a + b) % self.p);
        }
        Self::new(self.p, out)
    }

    pub fn sub(&self, rhs: &Self) -> QedxResult<Self> {
        if self.p != rhs.p {
            return Err(QedxError::DomainError("mismatched field characteristic"));
        }
        let n = self.coeffs.len().max(rhs.coeffs.len());
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let a = *self.coeffs.get(i).unwrap_or(&0);
            let b = *rhs.coeffs.get(i).unwrap_or(&0);
            out.push((a + self.p - (b % self.p)) % self.p);
        }
        Self::new(self.p, out)
    }

    pub fn mul(&self, rhs: &Self) -> QedxResult<Self> {
        if self.p != rhs.p {
            return Err(QedxError::DomainError("mismatched field characteristic"));
        }
        if self.is_zero() || rhs.is_zero() {
            return Self::zero(self.p);
        }
        let mut out = vec![0u64; self.coeffs.len() + rhs.coeffs.len() - 1];
        for (i, &a) in self.coeffs.iter().enumerate() {
            for (j, &b) in rhs.coeffs.iter().enumerate() {
                let prod = (u128::from(a) * u128::from(b)) % u128::from(self.p);
                out[i + j] = (out[i + j] + prod as u64) % self.p;
            }
        }
        Self::new(self.p, out)
    }

    pub fn div_rem(&self, rhs: &Self) -> QedxResult<(Self, Self)> {
        if rhs.is_zero() {
            return Err(QedxError::DivisionByZero);
        }
        if self.p != rhs.p {
            return Err(QedxError::DomainError("mismatched field characteristic"));
        }
        if self.is_zero() || self.degree() < rhs.degree() {
            return Ok((Self::zero(self.p)?, self.clone()));
        }
        let mut budget = Budget::default_native();
        let inv_opt = mod_inv(&ExactInt::from_u64(rhs.lc()), &ExactInt::from_u64(self.p), &mut budget)?;
        let inv_lc = inv_opt
            .and_then(|v| v.to_i64())
            .and_then(|v| u64::try_from(v).ok())
            .ok_or(QedxError::DivisionByZero)?;
        let mut rem = self.coeffs.clone();
        let d_rhs = rhs.degree();
        let mut quot = vec![0u64; self.degree() - d_rhs + 1];

        while rem.len() >= rhs.coeffs.len() && !rem.is_empty() {
            let shift = rem.len() - rhs.coeffs.len();
            let factor = ((u128::from(*rem.last().unwrap()) * u128::from(inv_lc))
                % u128::from(self.p)) as u64;
            quot[shift] = (quot[shift] + factor) % self.p;
            for (i, &rc) in rhs.coeffs.iter().enumerate() {
                let sub = (u128::from(factor) * u128::from(rc) % u128::from(self.p)) as u64;
                rem[i + shift] = (rem[i + shift] + self.p - sub) % self.p;
            }
            while matches!(rem.last(), Some(&0)) {
                rem.pop();
            }
        }
        Ok((Self::new(self.p, quot)?, Self::new(self.p, rem)?))
    }

    pub fn monic(&self) -> QedxResult<Self> {
        if self.is_zero() {
            return Ok(self.clone());
        }
        let mut budget = Budget::default_native();
        let inv_opt = mod_inv(&ExactInt::from_u64(self.lc()), &ExactInt::from_u64(self.p), &mut budget)?;
        let inv = inv_opt
            .and_then(|v| v.to_i64())
            .and_then(|v| u64::try_from(v).ok())
            .ok_or(QedxError::DivisionByZero)?;
        let coeffs = self
            .coeffs
            .iter()
            .map(|&c| ((u128::from(c) * u128::from(inv)) % u128::from(self.p)) as u64)
            .collect();
        Self::new(self.p, coeffs)
    }

    pub fn gcd(&self, rhs: &Self) -> QedxResult<Self> {
        let mut a = self.clone();
        let mut b = rhs.clone();
        while !b.is_zero() {
            let (_, r) = a.div_rem(&b)?;
            a = b;
            b = r;
        }
        a.monic()
    }

    pub fn pow_mod(&self, mut exp: u64, modulus: &Self) -> QedxResult<Self> {
        let mut base = self.div_rem(modulus)?.1;
        let mut acc = Self::one(self.p)?;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(&base)?.div_rem(modulus)?.1;
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base)?.div_rem(modulus)?.1;
            }
        }
        Ok(acc)
    }

    /// Rabin irreducibility test over `F_p`.
    pub fn is_irreducible(&self) -> QedxResult<bool> {
        let n = self.degree();
        if n == 0 {
            return Ok(false);
        }
        if n == 1 {
            return Ok(true);
        }
        let x = Self::new(self.p, vec![0, 1])?;
        // Compute x^{p^n} mod self; iterate n times x -> x^p mod self
        let mut x_pow = x.clone();
        for step in 1..=(n / 2) {
            x_pow = x_pow.pow_mod(self.p, self)?;
            let diff = x_pow.sub(&x)?;
            let g = self.gcd(&diff)?;
            if g.degree() > 0 && step <= n / 2 {
                return Ok(false);
            }
        }
        for _ in (n / 2 + 1)..=n {
            x_pow = x_pow.pow_mod(self.p, self)?;
        }
        Ok(x_pow == x)
    }

    pub fn roots_fp(&self) -> Vec<u64> {
        if self.p > 2000 || self.is_zero() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for r in 0..self.p {
            let mut val = 0u128;
            for &c in self.coeffs.iter().rev() {
                val = (val * u128::from(r) + u128::from(c)) % u128::from(self.p);
            }
            if val == 0 {
                out.push(r);
            }
        }
        out
    }

    pub fn field_size(&self) -> Option<u64> {
        if self.degree() == 0 {
            return None;
        }
        self.p.checked_pow(self.degree() as u32)
    }
}

/// Element of the symmetric group `S_n` acting on `0..n`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Permutation {
    pub images: Vec<usize>,
}

impl Permutation {
    pub fn new(images: Vec<usize>) -> QedxResult<Self> {
        let n = images.len();
        let mut seen = vec![false; n];
        for &img in &images {
            if img >= n || seen[img] {
                return Err(QedxError::InvalidExpression("invalid permutation bijection"));
            }
            seen[img] = true;
        }
        Ok(Self { images })
    }

    pub fn compose(&self, rhs: &Self) -> QedxResult<Self> {
        if self.images.len() != rhs.images.len() {
            return Err(QedxError::InvalidExpression("permutation degree mismatch"));
        }
        Ok(Self {
            images: rhs.images.iter().map(|&i| self.images[i]).collect(),
        })
    }

    pub fn cycles(&self) -> Vec<Vec<usize>> {
        let n = self.images.len();
        let mut visited = vec![false; n];
        let mut out = Vec::new();
        for start in 0..n {
            if visited[start] {
                continue;
            }
            let mut cyc = Vec::new();
            let mut cur = start;
            while !visited[cur] {
                visited[cur] = true;
                cyc.push(cur);
                cur = self.images[cur];
            }
            out.push(cyc);
        }
        out
    }

    pub fn order(&self) -> u64 {
        fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
            while b != 0 {
                let r = a % b;
                a = b;
                b = r;
            }
            a
        }
        self.cycles()
            .into_iter()
            .map(|c| c.len() as u64)
            .fold(1u64, |acc, v| (acc / gcd_u64(acc, v)) * v)
    }

    pub fn sign(&self) -> i8 {
        let parity: usize = self.cycles().iter().map(|c| c.len().saturating_sub(1)).sum();
        if parity.is_multiple_of(2) { 1 } else { -1 }
    }
}

/// Exact Sylow theorem constraints for a finite group of order `|G|`.
/// Returns `(p, k, possible_n_p_values)` for every prime power `p^k || |G|`.
pub fn sylow_counts(order: u64) -> QedxResult<Vec<(u64, u32, Vec<u64>)>> {
    if order < 2 {
        return Err(QedxError::DomainError("group order must be >= 2 for Sylow factorization"));
    }
    let factors = prime_factorize(&ExactInt::from_u64(order), &mut Budget::default_native())?;
    let mut out = Vec::with_capacity(factors.len());
    for (p_int, k) in factors {
        let p = p_int
            .to_i64()
            .and_then(|v| u64::try_from(v).ok())
            .ok_or(QedxError::DomainError("prime factor overflows u64"))?;
        let pk = p.pow(k);
        let m = order / pk;
        let mut valid_np = Vec::new();
        // Enumerate positive divisors d of m with d % p == 1
        let mut d = 1u64;
        while d * d <= m {
            if m.is_multiple_of(d) {
                if d % p == 1 {
                    valid_np.push(d);
                }
                let q = m / d;
                if q != d && q % p == 1 {
                    valid_np.push(q);
                }
            }
            d += 1;
        }
        valid_np.sort_unstable();
        out.push((p, k, valid_np));
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JordanBlock {
    pub eigenvalue: ExactRat,
    pub size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JordanResult {
    pub blocks: Vec<JordanBlock>,
    pub jordan_matrix: ExactMatrix,
}

/// Exact rational Jordan Normal Form for `1x1`, `2x2`, or `3x3` matrices whose eigenvalues split over `ℚ`.
pub fn jordan_normal_form(mat: &ExactMatrix, budget: &mut Budget) -> QedxResult<JordanResult> {
    if mat.rows != mat.cols || !(1..=3).contains(&mat.rows) {
        return Err(QedxError::DomainError(
            "exact jordan_normal_form supports 1x1, 2x2, and 3x3 square matrices",
        ));
    }
    let n = mat.rows;
    let char_p = mat.characteristic_poly(budget)?;
    let fact = char_p.factor_over_q(budget)?;

    let mut blocks = Vec::new();
    let mut total_alg = 0usize;
    for (factor, mult) in &fact.factors {
        if factor.degree() != 1 || factor.coeffs[1].is_zero() {
            return Err(QedxError::DomainError(
                "matrix has non-rational eigenvalues; Jordan form requires algebraic extension",
            ));
        }
        let lambda = factor.coeffs[0].neg(budget)?.div(&factor.coeffs[1], budget)?;
        let alg = *mult as usize;
        total_alg += alg;

        let mut shifted = mat.clone();
        for i in 0..n {
            let d = shifted.get(i, i).sub(&lambda, budget)?;
            shifted.set(i, i, d);
        }
        let geom = shifted.nullspace(budget)?.len().max(1);
        match (alg, geom) {
            (1, 1) => blocks.push(JordanBlock { eigenvalue: lambda, size: 1 }),
            (2, 2) => {
                blocks.push(JordanBlock { eigenvalue: lambda.clone(), size: 1 });
                blocks.push(JordanBlock { eigenvalue: lambda, size: 1 });
            }
            (2, 1) => blocks.push(JordanBlock { eigenvalue: lambda, size: 2 }),
            (3, 3) => {
                for _ in 0..3 {
                    blocks.push(JordanBlock { eigenvalue: lambda.clone(), size: 1 });
                }
            }
            (3, 2) => {
                blocks.push(JordanBlock { eigenvalue: lambda.clone(), size: 2 });
                blocks.push(JordanBlock { eigenvalue: lambda, size: 1 });
            }
            (3, 1) => blocks.push(JordanBlock { eigenvalue: lambda, size: 3 }),
            _ => {
                return Err(QedxError::DomainError("unexpected multiplicity in Jordan decomposition"));
            }
        }
    }
    if total_alg != n {
        return Err(QedxError::DomainError("characteristic polynomial degree mismatch"));
    }

    let mut j_mat = ExactMatrix::zeros(n, n);
    let mut off = 0usize;
    for blk in &blocks {
        for i in 0..blk.size {
            j_mat.set(off + i, off + i, blk.eigenvalue.clone());
            if i + 1 < blk.size {
                j_mat.set(off + i, off + i + 1, ExactRat::one());
            }
        }
        off += blk.size;
    }

    Ok(JordanResult {
        blocks,
        jordan_matrix: j_mat,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp_poly_irreducibility_sylow_and_jordan_form() {
        // x^2 + 1 over F_3 is irreducible (field F_9); over F_5 it splits ((x-2)(x-3))
        let f3 = FpPoly::new(3, vec![1, 0, 1]).unwrap();
        assert!(f3.is_irreducible().unwrap());
        assert_eq!(f3.field_size(), Some(9));

        let f5 = FpPoly::new(5, vec![1, 0, 1]).unwrap();
        assert!(!f5.is_irreducible().unwrap());
        assert_eq!(f5.roots_fp(), vec![2, 3]);

        // Permutation S_4: 3-cycle has order 3 and sign +1
        let p = Permutation::new(vec![1, 2, 0, 3]).unwrap();
        assert_eq!(p.order(), 3);
        assert_eq!(p.sign(), 1);

        // Sylow counts for |G| = 12: n_2 ∈ {1, 3}, n_3 ∈ {1, 4}
        let sy = sylow_counts(12).unwrap();
        assert_eq!(sy[0], (2, 2, vec![1, 3]));
        assert_eq!(sy[1], (3, 1, vec![1, 4]));

        // Nilpotent/Jordan 3x3 with λ=2, alg=3, geom=1 -> single Jordan block size 3
        let mut budget = Budget::default_native();
        let mat = ExactMatrix::new(
            3,
            3,
            vec![
                ExactRat::from_i64(2), ExactRat::one(), ExactRat::zero(),
                ExactRat::zero(), ExactRat::from_i64(2), ExactRat::one(),
                ExactRat::zero(), ExactRat::zero(), ExactRat::from_i64(2),
            ],
        )
        .unwrap();
        let j = jordan_normal_form(&mat, &mut budget).unwrap();
        assert_eq!(j.blocks.len(), 1);
        assert_eq!(j.blocks[0].size, 3);
        assert_eq!(j.blocks[0].eigenvalue, ExactRat::from_i64(2));
    }
}
