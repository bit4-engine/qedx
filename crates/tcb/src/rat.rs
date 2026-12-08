use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

const BASE: u64 = 1_000_000_000;

/// Self-contained arbitrary-precision signed integer for the LCF TCB.
/// Base-10^9 little-endian limbs (`sign`: -1, 0, or 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TcbInt {
    sign: i8,
    limbs: Vec<u32>,
}

impl TcbInt {
    pub fn zero() -> Self {
        Self {
            sign: 0,
            limbs: Vec::new(),
        }
    }

    pub fn one() -> Self {
        Self {
            sign: 1,
            limbs: vec![1],
        }
    }

    pub fn from_i64(n: i64) -> Self {
        if n == 0 {
            return Self::zero();
        }
        let sign = if n < 0 { -1 } else { 1 };
        let mag = n.unsigned_abs();
        Self::from_u64_with_sign(sign, mag)
    }

    fn from_u64_with_sign(sign: i8, mut mag: u64) -> Self {
        if mag == 0 || sign == 0 {
            return Self::zero();
        }
        let mut limbs = Vec::new();
        while mag > 0 {
            limbs.push((mag % BASE) as u32);
            mag /= BASE;
        }
        Self { sign, limbs }
    }

    fn normalize(mut self) -> Self {
        while matches!(self.limbs.last(), Some(&0)) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.sign = 0;
        }
        self
    }

    pub fn is_zero(&self) -> bool {
        self.sign == 0
    }

    pub fn is_one(&self) -> bool {
        self.sign == 1 && self.limbs.len() == 1 && self.limbs[0] == 1
    }

    pub fn is_negative(&self) -> bool {
        self.sign < 0
    }

    pub fn is_positive(&self) -> bool {
        self.sign > 0
    }

    pub fn abs(&self) -> Self {
        if self.sign == 0 {
            Self::zero()
        } else {
            Self {
                sign: 1,
                limbs: self.limbs.clone(),
            }
        }
    }

    pub fn neg(&self) -> Self {
        if self.sign == 0 {
            Self::zero()
        } else {
            Self {
                sign: -self.sign,
                limbs: self.limbs.clone(),
            }
        }
    }

    fn cmp_abs(a: &[u32], b: &[u32]) -> Ordering {
        if a.len() != b.len() {
            return a.len().cmp(&b.len());
        }
        for i in (0..a.len()).rev() {
            match a[i].cmp(&b[i]) {
                Ordering::Equal => continue,
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    fn add_abs(a: &[u32], b: &[u32]) -> Vec<u32> {
        let n = a.len().max(b.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let av = *a.get(i).unwrap_or(&0) as u64;
            let bv = *b.get(i).unwrap_or(&0) as u64;
            let sum = av + bv + carry;
            out.push((sum % BASE) as u32);
            carry = sum / BASE;
        }
        if carry > 0 {
            out.push(carry as u32);
        }
        out
    }

    // Requires a >= b in magnitude.
    fn sub_abs(a: &[u32], b: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(a.len());
        let mut borrow = 0i64;
        for (i, &av) in a.iter().enumerate() {
            let bv = *b.get(i).unwrap_or(&0) as i64;
            let mut diff = av as i64 - bv - borrow;
            if diff < 0 {
                diff += BASE as i64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(diff as u32);
        }
        while matches!(out.last(), Some(&0)) {
            out.pop();
        }
        out
    }

    pub fn add(&self, rhs: &Self) -> Self {
        if self.is_zero() {
            return rhs.clone();
        }
        if rhs.is_zero() {
            return self.clone();
        }
        if self.sign == rhs.sign {
            Self {
                sign: self.sign,
                limbs: Self::add_abs(&self.limbs, &rhs.limbs),
            }
            .normalize()
        } else {
            match Self::cmp_abs(&self.limbs, &rhs.limbs) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => Self {
                    sign: self.sign,
                    limbs: Self::sub_abs(&self.limbs, &rhs.limbs),
                }
                .normalize(),
                Ordering::Less => Self {
                    sign: rhs.sign,
                    limbs: Self::sub_abs(&rhs.limbs, &self.limbs),
                }
                .normalize(),
            }
        }
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg())
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        let mut acc = vec![0u64; self.limbs.len() + rhs.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in rhs.limbs.iter().enumerate() {
                let prod = (a as u64) * (b as u64) + acc[i + j] + carry;
                acc[i + j] = prod % BASE;
                carry = prod / BASE;
            }
            if carry > 0 {
                acc[i + rhs.limbs.len()] += carry;
            }
        }
        let mut carry = 0u64;
        let mut limbs = Vec::with_capacity(acc.len());
        for v in acc {
            let s = v + carry;
            limbs.push((s % BASE) as u32);
            carry = s / BASE;
        }
        while carry > 0 {
            limbs.push((carry % BASE) as u32);
            carry /= BASE;
        }
        Self {
            sign: self.sign * rhs.sign,
            limbs,
        }
        .normalize()
    }

    fn mul_u32_abs(a: &[u32], m: u32) -> Vec<u32> {
        if m == 0 || a.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(a.len() + 1);
        let mut carry = 0u64;
        for &d in a {
            let prod = (d as u64) * (m as u64) + carry;
            out.push((prod % BASE) as u32);
            carry = prod / BASE;
        }
        if carry > 0 {
            out.push(carry as u32);
        }
        out
    }

    /// Unsigned magnitude division `(q, r)` with `a = q * b + r` (`0 <= r < b`).
    fn div_rem_abs(a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
        if b.is_empty() {
            return (Vec::new(), Vec::new());
        }
        match Self::cmp_abs(a, b) {
            Ordering::Less => return (Vec::new(), a.to_vec()),
            Ordering::Equal => return (vec![1], Vec::new()),
            Ordering::Greater => {}
        }
        let mut q = vec![0u32; a.len()];
        let mut rem: Vec<u32> = Vec::new();
        for i in (0..a.len()).rev() {
            // rem = rem * BASE + a[i]
            if !rem.is_empty() {
                rem.insert(0, a[i]);
            } else if a[i] != 0 {
                rem.push(a[i]);
            }
            // Binary search quotient digit in 0..BASE
            let mut lo = 0u32;
            let mut hi = (BASE - 1) as u32;
            let mut best = 0u32;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let prod = Self::mul_u32_abs(b, mid);
                if Self::cmp_abs(&prod, &rem) != Ordering::Greater {
                    best = mid;
                    lo = mid + 1;
                } else if mid == 0 {
                    break;
                } else {
                    hi = mid - 1;
                }
            }
            q[i] = best;
            if best > 0 {
                let prod = Self::mul_u32_abs(b, best);
                rem = Self::sub_abs(&rem, &prod);
            }
        }
        while matches!(q.last(), Some(&0)) {
            q.pop();
        }
        while matches!(rem.last(), Some(&0)) {
            rem.pop();
        }
        (q, rem)
    }

    pub fn div_rem(&self, rhs: &Self) -> Option<(Self, Self)> {
        if rhs.is_zero() {
            return None;
        }
        if self.is_zero() {
            return Some((Self::zero(), Self::zero()));
        }
        let (q_limbs, r_limbs) = Self::div_rem_abs(&self.limbs, &rhs.limbs);
        let q = Self {
            sign: if q_limbs.is_empty() {
                0
            } else {
                self.sign * rhs.sign
            },
            limbs: q_limbs,
        }
        .normalize();
        let r = Self {
            sign: if r_limbs.is_empty() { 0 } else { self.sign },
            limbs: r_limbs,
        }
        .normalize();
        Some((q, r))
    }

    pub fn gcd(&self, rhs: &Self) -> Self {
        let mut a = self.abs();
        let mut b = rhs.abs();
        while !b.is_zero() {
            let Some((_, r)) = a.div_rem(&b) else {
                break;
            };
            a = b;
            b = r;
        }
        a
    }

    pub fn pow_u32(&self, mut exp: u32) -> Self {
        let mut base = self.clone();
        let mut acc = Self::one();
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base);
            }
        }
        acc
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        let s = s.trim();
        if s.is_empty() {
            return None;
        }
        let (sign, rest) = if let Some(r) = s.strip_prefix('-') {
            (-1i8, r)
        } else if let Some(r) = s.strip_prefix('+') {
            (1i8, r)
        } else {
            (1i8, s)
        };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let rest = rest.trim_start_matches('0');
        if rest.is_empty() {
            return Some(Self::zero());
        }
        let mut limbs = Vec::new();
        let mut end = rest.len();
        while end > 0 {
            let start = end.saturating_sub(9);
            let chunk: u32 = rest[start..end].parse().ok()?;
            limbs.push(chunk);
            end = start;
        }
        Some(Self { sign, limbs }.normalize())
    }
}

impl Ord for TcbInt {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.sign != other.sign {
            return self.sign.cmp(&other.sign);
        }
        match self.sign {
            0 => Ordering::Equal,
            1 => Self::cmp_abs(&self.limbs, &other.limbs),
            -1 => Self::cmp_abs(&other.limbs, &self.limbs),
            _ => Ordering::Equal,
        }
    }
}

impl PartialOrd for TcbInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for TcbInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return f.write_str("0");
        }
        if self.sign < 0 {
            f.write_str("-")?;
        }
        let top = *self.limbs.last().unwrap_or(&0);
        write!(f, "{top}")?;
        for &limb in self.limbs.iter().rev().skip(1) {
            write!(f, "{limb:09}")?;
        }
        Ok(())
    }
}

/// Self-contained normalized rational `num / den` (`den > 0`, `gcd(|num|, den) == 1`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct TcbRat {
    pub num: TcbInt,
    pub den: TcbInt,
}

impl TcbRat {
    pub fn zero() -> Self {
        Self {
            num: TcbInt::zero(),
            den: TcbInt::one(),
        }
    }

    pub fn one() -> Self {
        Self {
            num: TcbInt::one(),
            den: TcbInt::one(),
        }
    }

    pub fn from_i64(n: i64) -> Self {
        Self {
            num: TcbInt::from_i64(n),
            den: TcbInt::one(),
        }
    }

    pub fn new(mut num: TcbInt, mut den: TcbInt) -> Option<Self> {
        if den.is_zero() {
            return None;
        }
        if num.is_zero() {
            return Some(Self::zero());
        }
        if den.is_negative() {
            num = num.neg();
            den = den.neg();
        }
        let g = num.gcd(&den);
        if !g.is_one() {
            num = num.div_rem(&g)?.0;
            den = den.div_rem(&g)?.0;
        }
        Some(Self { num, den })
    }

    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    pub fn is_one(&self) -> bool {
        self.num.is_one() && self.den.is_one()
    }

    pub fn is_nonneg(&self) -> bool {
        !self.num.is_negative()
    }

    pub fn neg(&self) -> Self {
        Self {
            num: self.num.neg(),
            den: self.den.clone(),
        }
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let num = self.num.mul(&rhs.den).add(&rhs.num.mul(&self.den));
        let den = self.den.mul(&rhs.den);
        Self::new(num, den).unwrap_or_else(Self::zero)
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg())
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        let num = self.num.mul(&rhs.num);
        let den = self.den.mul(&rhs.den);
        Self::new(num, den).unwrap_or_else(Self::zero)
    }

    pub fn div(&self, rhs: &Self) -> Option<Self> {
        if rhs.is_zero() {
            return None;
        }
        let num = self.num.mul(&rhs.den);
        let den = self.den.mul(&rhs.num);
        Self::new(num, den)
    }

    pub fn pow_u32(&self, exp: u32) -> Self {
        Self {
            num: self.num.pow_u32(exp),
            den: self.den.pow_u32(exp),
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        let s = s.trim();
        if let Some((a, b)) = s.split_once('/') {
            let num = TcbInt::parse_str(a)?;
            let den = TcbInt::parse_str(b)?;
            Self::new(num, den)
        } else {
            let num = TcbInt::parse_str(s)?;
            Some(Self {
                num,
                den: TcbInt::one(),
            })
        }
    }
}

impl fmt::Display for TcbRat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den.is_one() {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

/// Format an optional decimal or integer token into a `TcbRat`.
pub fn parse_decimal_or_int(s: &str) -> Option<TcbRat> {
    let s = s.trim();
    if let Some((whole, frac)) = s.split_once('.') {
        if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let combined = format!("{whole}{frac}");
        let num = TcbInt::parse_str(&combined)?;
        let den = TcbInt::from_i64(10).pow_u32(frac.len() as u32);
        TcbRat::new(num, den)
    } else {
        TcbRat::parse_str(s)
    }
}
