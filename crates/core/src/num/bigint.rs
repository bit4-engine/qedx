use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};

/// Arbitrary-precision signed integer in base-2^32 sign-magnitude form.
///
/// Invariants:
/// - `limbs` is little-endian (least-significant limb first).
/// - No trailing zero limbs.
/// - Zero is always represented as `neg = false, limbs = []`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BigInt {
    pub(crate) neg: bool,
    pub(crate) limbs: Vec<u32>,
}

impl BigInt {
    #[inline]
    pub const fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
        }
    }

    #[inline]
    pub fn one() -> Self {
        Self {
            neg: false,
            limbs: vec![1],
        }
    }

    pub fn from_u64(v: u64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let lo = v as u32;
        let hi = (v >> 32) as u32;
        if hi == 0 {
            Self {
                neg: false,
                limbs: vec![lo],
            }
        } else {
            Self {
                neg: false,
                limbs: vec![lo, hi],
            }
        }
    }

    pub fn from_i64(v: i64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let neg = v < 0;
        let mag = v.unsigned_abs();
        let mut out = Self::from_u64(mag);
        out.neg = neg;
        out
    }

    pub fn from_str_radix10(s: &str, budget: &mut Budget) -> QedxResult<Self> {
        let s = s.trim();
        if s.is_empty() {
            return Err(QedxError::InvalidExpression("empty integer literal"));
        }
        let (neg, digits) = if let Some(rest) = s.strip_prefix('-') {
            (true, rest)
        } else if let Some(rest) = s.strip_prefix('+') {
            (false, rest)
        } else {
            (false, s)
        };

        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(QedxError::InvalidExpression("invalid base-10 integer"));
        }

        let trimmed = digits.trim_start_matches('0');
        if trimmed.is_empty() {
            return Ok(Self::zero());
        }

        // Conservative bit estimate: ~3.322 bits per decimal digit.
        let est_bits = ((trimmed.len() as u64) * 34).div_ceil(10);
        if est_bits > (budget.max_bits as u64) + 32 {
            // Check exact limit during accumulation, but fail fast on huge inputs.
            if est_bits > (budget.max_bits as u64) * 2 {
                return Err(QedxError::BitLimitExceeded);
            }
        }

        let mut acc = Self::zero();
        let bytes = trimmed.as_bytes();
        let mut idx = 0;
        while idx < bytes.len() {
            let end = (idx + 9).min(bytes.len());
            let chunk_len = end - idx;
            let mut chunk_val: u32 = 0;
            let mut pow10: u32 = 1;
            for &b in &bytes[idx..end] {
                chunk_val = chunk_val * 10 + u32::from(b - b'0');
                pow10 *= 10;
            }
            if !acc.is_zero() {
                acc = acc.mul_u32(pow10, budget)?;
            }
            if chunk_val != 0 {
                acc = acc.add_u32(chunk_val, budget)?;
            }
            let _ = chunk_len;
            idx = end;
        }
        acc.neg = neg;
        acc.normalize();
        budget.check_bits(acc.bit_len())?;
        Ok(acc)
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        !self.neg && self.limbs.len() == 1 && self.limbs[0] == 1
    }

    #[inline]
    pub fn is_neg(&self) -> bool {
        self.neg && !self.limbs.is_empty()
    }

    #[inline]
    pub fn bit_len(&self) -> u32 {
        match self.limbs.last() {
            None => 0,
            Some(&top) => {
                ((self.limbs.len() - 1) as u32) * 32 + (32 - top.leading_zeros())
            }
        }
    }

    pub fn to_i64(&self) -> Option<i64> {
        if self.limbs.is_empty() {
            return Some(0);
        }
        if self.limbs.len() > 2 {
            return None;
        }
        let lo = u64::from(self.limbs[0]);
        let hi = self.limbs.get(1).copied().map_or(0, u64::from);
        let mag = lo | (hi << 32);
        if !self.neg {
            i64::try_from(mag).ok()
        } else if mag == (i64::MAX as u64) + 1 {
            Some(i64::MIN)
        } else if mag <= i64::MAX as u64 {
            Some(-(mag as i64))
        } else {
            None
        }
    }

    pub fn to_f64_approx(&self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let mut acc = 0.0_f64;
        for &limb in self.limbs.iter().rev() {
            acc = acc * 4_294_967_296.0 + f64::from(limb);
        }
        if self.neg { -acc } else { acc }
    }

    pub fn negated(&self) -> Self {
        if self.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: !self.neg,
                limbs: self.limbs.clone(),
            }
        }
    }

    pub fn abs(&self) -> Self {
        Self {
            neg: false,
            limbs: self.limbs.clone(),
        }
    }

    pub fn add(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_zero() {
            budget.consume(1)?;
            return Ok(rhs.clone());
        }
        if rhs.is_zero() {
            budget.consume(1)?;
            return Ok(self.clone());
        }

        let max_bits = self.bit_len().max(rhs.bit_len());
        budget.consume(1 + (self.limbs.len().max(rhs.limbs.len()) as u32))?;

        let mut out = if self.neg == rhs.neg {
            budget.check_bits(max_bits + 1)?;
            Self {
                neg: self.neg,
                limbs: add_abs_limbs(&self.limbs, &rhs.limbs),
            }
        } else {
            match cmp_abs_limbs(&self.limbs, &rhs.limbs) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self {
                    neg: self.neg,
                    limbs: sub_abs_limbs(&self.limbs, &rhs.limbs),
                },
                Ordering::Less => Self {
                    neg: rhs.neg,
                    limbs: sub_abs_limbs(&rhs.limbs, &self.limbs),
                },
            }
        };
        out.normalize();
        budget.check_bits(out.bit_len())?;
        Ok(out)
    }

    pub fn sub(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        let neg_rhs = rhs.negated();
        self.add(&neg_rhs, budget)
    }

    pub fn mul(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_zero() || rhs.is_zero() {
            budget.consume(1)?;
            return Ok(Self::zero());
        }
        let est_bits = self.bit_len().saturating_add(rhs.bit_len());
        if est_bits > budget.max_bits.saturating_add(32) {
            return Err(QedxError::BitLimitExceeded);
        }
        let cost = 1 + (self.limbs.len() as u32).saturating_mul(rhs.limbs.len() as u32);
        budget.consume(cost)?;

        let mut out = Self {
            neg: self.neg ^ rhs.neg,
            limbs: mul_abs_limbs(&self.limbs, &rhs.limbs),
        };
        out.normalize();
        budget.check_bits(out.bit_len())?;
        Ok(out)
    }

    pub fn div_rem(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<(Self, Self)> {
        if rhs.is_zero() {
            return Err(QedxError::DivisionByZero);
        }
        if self.is_zero() {
            budget.consume(1)?;
            return Ok((Self::zero(), Self::zero()));
        }
        match cmp_abs_limbs(&self.limbs, &rhs.limbs) {
            Ordering::Less => {
                budget.consume(1)?;
                return Ok((Self::zero(), self.clone()));
            }
            Ordering::Equal => {
                budget.consume(1)?;
                let mut q = Self::one();
                q.neg = self.neg ^ rhs.neg;
                return Ok((q, Self::zero()));
            }
            Ordering::Greater => {}
        }

        if rhs.limbs.len() == 1 {
            budget.consume(1 + self.limbs.len() as u32)?;
            let d = rhs.limbs[0];
            let (q_limbs, r_limb) = div_rem_u32_limbs(&self.limbs, d);
            let mut q = Self {
                neg: self.neg ^ rhs.neg,
                limbs: q_limbs,
            };
            q.normalize();
            let r = if r_limb == 0 {
                Self::zero()
            } else {
                Self {
                    neg: self.neg,
                    limbs: vec![r_limb],
                }
            };
            return Ok((q, r));
        }

        let n_bits = self.bit_len();
        budget.consume(1 + (n_bits / 16))?;

        let mut q_limbs = vec![0u32; self.limbs.len()];
        let mut rem_limbs: Vec<u32> = Vec::new();
        for bit in (0..n_bits).rev() {
            let b = get_bit(&self.limbs, bit);
            shl1_add_bit(&mut rem_limbs, b);
            if cmp_abs_limbs(&rem_limbs, &rhs.limbs) != Ordering::Less {
                rem_limbs = sub_abs_limbs(&rem_limbs, &rhs.limbs);
                q_limbs[(bit / 32) as usize] |= 1u32 << (bit % 32);
            }
        }

        let mut q = Self {
            neg: self.neg ^ rhs.neg,
            limbs: q_limbs,
        };
        q.normalize();
        let mut r = Self {
            neg: self.neg,
            limbs: rem_limbs,
        };
        r.normalize();
        Ok((q, r))
    }

    pub fn gcd(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        let mut a = self.abs();
        let mut b = rhs.abs();
        while !b.is_zero() {
            let (_, r) = a.div_rem(&b, budget)?;
            a = b;
            b = r;
        }
        Ok(a)
    }

    pub fn pow_u32(&self, exp: u32, budget: &mut Budget) -> QedxResult<Self> {
        if exp == 0 {
            budget.consume(1)?;
            return Ok(Self::one());
        }
        if self.is_zero() {
            budget.consume(1)?;
            return Ok(Self::zero());
        }
        if self.is_one() {
            budget.consume(1)?;
            return Ok(Self::one());
        }
        if self.neg && self.limbs.len() == 1 && self.limbs[0] == 1 {
            budget.consume(1)?;
            return Ok(if exp.is_multiple_of(2) {
                Self::one()
            } else {
                self.clone()
            });
        }

        let bits = u64::from(self.bit_len());
        let est_bits = bits.saturating_sub(1).saturating_mul(u64::from(exp));
        if est_bits > u64::from(budget.max_bits) {
            return Err(QedxError::BitLimitExceeded);
        }

        let mut base = self.clone();
        let mut res = Self::one();
        let mut e = exp;
        while e > 0 {
            if e & 1 == 1 {
                res = res.mul(&base, budget)?;
            }
            e >>= 1;
            if e > 0 {
                base = base.mul(&base, budget)?;
            }
        }
        Ok(res)
    }

    pub fn isqrt(&self, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_neg() {
            return Err(QedxError::DomainError("square root of negative integer"));
        }
        if self.is_zero() {
            budget.consume(1)?;
            return Ok(Self::zero());
        }
        if let Some(v) = self.to_i64() {
            budget.consume(1)?;
            let r = isqrt_u64(v as u64);
            return Ok(Self::from_u64(r));
        }

        let n = self.bit_len();
        let top_bit = (n - 1) / 2;
        let mut res = Self::zero();
        for bit in (0..=top_bit).rev() {
            budget.consume(1)?;
            let mut candidate = res.clone();
            set_bit(&mut candidate.limbs, bit);
            candidate.normalize();
            let sq = candidate.mul(&candidate, budget)?;
            if cmp_abs_limbs(&sq.limbs, &self.limbs) != Ordering::Greater {
                res = candidate;
            }
        }
        Ok(res)
    }

    /// Compare `|self * a_rhs|` with `|b_lhs * b_rhs|` without consuming budget,
    /// used only inside `Ord` for already-budgeted `ExactRat` values.
    pub(crate) fn cmp_cross_products(a: &Self, b: &Self, c: &Self, d: &Self) -> Ordering {
        let lhs_neg = a.is_neg() ^ b.is_neg();
        let rhs_neg = c.is_neg() ^ d.is_neg();
        let lhs_zero = a.is_zero() || b.is_zero();
        let rhs_zero = c.is_zero() || d.is_zero();

        match (lhs_zero, rhs_zero) {
            (true, true) => return Ordering::Equal,
            (true, false) => {
                return if rhs_neg {
                    Ordering::Greater
                } else {
                    Ordering::Less
                };
            }
            (false, true) => {
                return if lhs_neg {
                    Ordering::Less
                } else {
                    Ordering::Greater
                };
            }
            (false, false) => {}
        }

        if lhs_neg != rhs_neg {
            return if lhs_neg {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }

        let lhs_limbs = mul_abs_limbs(&a.limbs, &b.limbs);
        let rhs_limbs = mul_abs_limbs(&c.limbs, &d.limbs);
        let mag_ord = cmp_abs_limbs(&lhs_limbs, &rhs_limbs);
        if lhs_neg { mag_ord.reverse() } else { mag_ord }
    }

    fn mul_u32(&self, rhs: u32, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_zero() || rhs == 0 {
            budget.consume(1)?;
            return Ok(Self::zero());
        }
        budget.consume(1 + self.limbs.len() as u32)?;
        let mut out = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry: u64 = 0;
        for &l in &self.limbs {
            let prod = u64::from(l) * u64::from(rhs) + carry;
            out.push(prod as u32);
            carry = prod >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        let mut res = Self {
            neg: self.neg,
            limbs: out,
        };
        res.normalize();
        budget.check_bits(res.bit_len())?;
        Ok(res)
    }

    fn add_u32(&self, rhs: u32, budget: &mut Budget) -> QedxResult<Self> {
        if rhs == 0 {
            return Ok(self.clone());
        }
        if self.is_zero() {
            return Ok(Self::from_u64(u64::from(rhs)));
        }
        budget.consume(1 + self.limbs.len() as u32)?;
        let mut out = self.limbs.clone();
        let mut carry = u64::from(rhs);
        for limb in &mut out {
            let sum = u64::from(*limb) + carry;
            *limb = sum as u32;
            carry = sum >> 32;
            if carry == 0 {
                break;
            }
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        let mut res = Self {
            neg: self.neg,
            limbs: out,
        };
        res.normalize();
        budget.check_bits(res.bit_len())?;
        Ok(res)
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }
}

impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.is_zero() && other.is_zero() {
            return Ordering::Equal;
        }
        if self.neg != other.neg {
            return if self.neg {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        let mag = cmp_abs_limbs(&self.limbs, &other.limbs);
        if self.neg { mag.reverse() } else { mag }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return write!(f, "0");
        }
        if self.neg {
            write!(f, "-")?;
        }
        let mut mag = self.limbs.clone();
        let mut chunks: Vec<u32> = Vec::new();
        while !mag.is_empty() {
            let (q, r) = div_rem_u32_limbs(&mag, 1_000_000_000);
            chunks.push(r);
            mag = q;
            while mag.last() == Some(&0) {
                mag.pop();
            }
        }
        if let Some(&top) = chunks.last() {
            write!(f, "{top}")?;
            for &c in chunks[..chunks.len() - 1].iter().rev() {
                write!(f, "{c:09}")?;
            }
        }
        Ok(())
    }
}

pub(crate) fn cmp_abs_limbs(a: &[u32], b: &[u32]) -> Ordering {
    let a_len = trimmed_len(a);
    let b_len = trimmed_len(b);
    if a_len != b_len {
        return a_len.cmp(&b_len);
    }
    for i in (0..a_len).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    Ordering::Equal
}

fn trimmed_len(a: &[u32]) -> usize {
    let mut len = a.len();
    while len > 0 && a[len - 1] == 0 {
        len -= 1;
    }
    len
}

fn add_abs_limbs(a: &[u32], b: &[u32]) -> Vec<u32> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut carry: u64 = 0;
    for i in 0..n {
        let av = u64::from(a.get(i).copied().unwrap_or(0));
        let bv = u64::from(b.get(i).copied().unwrap_or(0));
        let sum = av + bv + carry;
        out.push(sum as u32);
        carry = sum >> 32;
    }
    if carry != 0 {
        out.push(carry as u32);
    }
    out
}

/// Precondition: `|a| >= |b|`.
fn sub_abs_limbs(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow: i64 = 0;
    for (i, &limb) in a.iter().enumerate() {
        let av = i64::from(limb);
        let bv = i64::from(b.get(i).copied().unwrap_or(0));
        let mut diff = av - bv - borrow;
        if diff < 0 {
            diff += 1_i64 << 32;
            borrow = 1;
        } else {
            borrow = 0;
        }
        out.push(diff as u32);
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    out
}

fn mul_abs_limbs(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u32; a.len() + b.len()];
    for (i, &ai) in a.iter().enumerate() {
        let mut carry: u64 = 0;
        let ai = u64::from(ai);
        for (j, &bj) in b.iter().enumerate() {
            let idx = i + j;
            let cur = u64::from(out[idx]) + ai * u64::from(bj) + carry;
            out[idx] = cur as u32;
            carry = cur >> 32;
        }
        out[i + b.len()] = carry as u32;
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    out
}

fn div_rem_u32_limbs(a: &[u32], d: u32) -> (Vec<u32>, u32) {
    let mut q = vec![0u32; a.len()];
    let mut rem: u64 = 0;
    let d64 = u64::from(d);
    for i in (0..a.len()).rev() {
        let cur = (rem << 32) | u64::from(a[i]);
        q[i] = (cur / d64) as u32;
        rem = cur % d64;
    }
    while q.last() == Some(&0) {
        q.pop();
    }
    (q, rem as u32)
}

#[inline]
fn get_bit(limbs: &[u32], bit: u32) -> u32 {
    let idx = (bit / 32) as usize;
    let off = bit % 32;
    (limbs.get(idx).copied().unwrap_or(0) >> off) & 1
}

fn set_bit(limbs: &mut Vec<u32>, bit: u32) {
    let idx = (bit / 32) as usize;
    let off = bit % 32;
    if limbs.len() <= idx {
        limbs.resize(idx + 1, 0);
    }
    limbs[idx] |= 1u32 << off;
}

fn shl1_add_bit(limbs: &mut Vec<u32>, bit: u32) {
    if limbs.is_empty() {
        if bit != 0 {
            limbs.push(1);
        }
        return;
    }
    let mut carry = bit;
    for l in limbs.iter_mut() {
        let next_carry = *l >> 31;
        *l = (*l << 1) | carry;
        carry = next_carry;
    }
    if carry != 0 {
        limbs.push(carry);
    }
}

pub(crate) fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = n;
    let mut y = x.div_ceil(2);
    while y < x {
        x = y;
        y = (x + n / x) / 2;
    }
    // Newton's method on floor/ceil may finish at floor or floor+1; normalize cleanly.
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    while (x + 1).checked_mul(x + 1).is_some_and(|sq| sq <= n) {
        x += 1;
    }
    x
}
