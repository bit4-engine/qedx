use core::cmp::Ordering;
use core::fmt;

use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::num::bigint::BigInt;
use crate::num::exact_int::ExactInt;

/// Small-value optimized reduced rational number `num / den`.
///
/// Invariants:
/// - `den > 0`
/// - `gcd(|num|, den) == 1`
/// - Zero is always `Small(0, 1)`
/// - Any fraction fitting in `(i32, u32)` is demoted to `Small`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExactRat {
    Small(i32, u32),
    Big(ExactInt, ExactInt),
}

impl ExactRat {
    #[inline]
    pub const fn zero() -> Self {
        Self::Small(0, 1)
    }

    #[inline]
    pub const fn one() -> Self {
        Self::Small(1, 1)
    }

    #[inline]
    pub const fn from_i32(n: i32) -> Self {
        Self::Small(n, 1)
    }

    pub fn from_i64(n: i64) -> Self {
        match i32::try_from(n) {
            Ok(v) => Self::Small(v, 1),
            Err(_) => Self::Big(ExactInt::from_i64(n), ExactInt::one()),
        }
    }

    pub fn from_int(n: ExactInt) -> Self {
        if let Some(v) = n.to_i32() {
            Self::Small(v, 1)
        } else {
            Self::Big(n, ExactInt::one())
        }
    }

    pub fn new(mut num: ExactInt, mut den: ExactInt, budget: &mut Budget) -> QedxResult<Self> {
        if den.is_zero() {
            return Err(QedxError::DivisionByZero);
        }
        if num.is_zero() {
            budget.consume(1)?;
            return Ok(Self::zero());
        }
        if den.is_neg() {
            num = num.neg(budget)?;
            den = den.neg(budget)?;
        }
        let g = num.gcd(&den, budget)?;
        let (n, _) = num.div_rem(&g, budget)?;
        let (d, _) = den.div_rem(&g, budget)?;
        Ok(Self::from_reduced(n, d))
    }

    /// Parse an exact base-10 decimal or scientific literal (`"0.1"`, `"-12.34"`, `"1.5e-3"`)
    /// directly into an exact reduced fraction without touching floating-point.
    pub fn from_decimal_str(s: &str, budget: &mut Budget) -> QedxResult<Self> {
        let s = s.trim();
        if s.is_empty() {
            return Err(QedxError::InvalidExpression("empty decimal literal"));
        }

        let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
            (true, r)
        } else if let Some(r) = s.strip_prefix('+') {
            (false, r)
        } else {
            (false, s)
        };

        let (mantissa, exp10): (&str, i64) = match rest.find(['e', 'E']) {
            Some(idx) => {
                let (m, e_part) = rest.split_at(idx);
                let e_str = &e_part[1..];
                if e_str.is_empty() {
                    return Err(QedxError::InvalidExpression("missing exponent digits"));
                }
                let e_val = e_str
                    .parse::<i64>()
                    .map_err(|_| QedxError::InvalidExpression("invalid decimal exponent"))?;
                (m, e_val)
            }
            None => (rest, 0),
        };

        let (int_part, frac_part) = match mantissa.find('.') {
            Some(dot) => {
                let (a, b) = mantissa.split_at(dot);
                let frac = &b[1..];
                if frac.contains('.') {
                    return Err(QedxError::InvalidExpression("multiple decimal points"));
                }
                (a, frac)
            }
            None => (mantissa, ""),
        };

        if (int_part.is_empty() && frac_part.is_empty())
            || !int_part.bytes().all(|b| b.is_ascii_digit())
            || !frac_part.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(QedxError::InvalidExpression("invalid decimal literal"));
        }

        let mut digits = alloc::string::String::with_capacity(int_part.len() + frac_part.len());
        digits.push_str(int_part);
        digits.push_str(frac_part);

        let mut num = ExactInt::from_str_radix10(&digits, budget)?;
        if num.is_zero() {
            return Ok(Self::zero());
        }
        if neg {
            num = num.neg(budget)?;
        }

        let net_exp = exp10
            .checked_sub(frac_part.len() as i64)
            .ok_or(QedxError::BitLimitExceeded)?;

        if net_exp == 0 {
            return Ok(Self::from_int(num));
        }

        if net_exp > 0 {
            let e_u32 = u32::try_from(net_exp).map_err(|_| QedxError::BitLimitExceeded)?;
            let scale = ExactInt::from_i64(10).pow_u32(e_u32, budget)?;
            let scaled = num.mul(&scale, budget)?;
            Ok(Self::from_int(scaled))
        } else {
            let e_u32 = u32::try_from(-net_exp).map_err(|_| QedxError::BitLimitExceeded)?;
            let den = ExactInt::from_i64(10).pow_u32(e_u32, budget)?;
            Self::new(num, den, budget)
        }
    }

    fn from_reduced(num: ExactInt, den: ExactInt) -> Self {
        if let (Some(n), Some(d)) = (num.to_i32(), den.to_u32()) {
            Self::Small(n, d)
        } else {
            Self::Big(num, den)
        }
    }

    pub fn num(&self) -> ExactInt {
        match self {
            Self::Small(n, _) => ExactInt::from_i64(i64::from(*n)),
            Self::Big(n, _) => n.clone(),
        }
    }

    pub fn den(&self) -> ExactInt {
        match self {
            Self::Small(_, d) => ExactInt::from_i64(i64::from(*d)),
            Self::Big(_, d) => d.clone(),
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        matches!(self, Self::Small(0, _))
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        matches!(self, Self::Small(1, 1))
    }

    #[inline]
    pub fn is_neg(&self) -> bool {
        match self {
            Self::Small(n, _) => *n < 0,
            Self::Big(n, _) => n.is_neg(),
        }
    }

    #[inline]
    pub fn is_int(&self) -> bool {
        match self {
            Self::Small(_, d) => *d == 1,
            Self::Big(_, d) => d.is_one(),
        }
    }

    pub fn neg(&self, budget: &mut Budget) -> QedxResult<Self> {
        budget.consume(1)?;
        match self {
            Self::Small(n, d) => {
                if let Some(nn) = n.checked_neg() {
                    Ok(Self::Small(nn, *d))
                } else {
                    Ok(Self::from_reduced(
                        ExactInt::from_i64(-i64::from(*n)),
                        ExactInt::from_i64(i64::from(*d)),
                    ))
                }
            }
            Self::Big(n, d) => Ok(Self::from_reduced(n.neg(budget)?, d.clone())),
        }
    }

    pub fn abs(&self, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_neg() {
            self.neg(budget)
        } else {
            budget.consume(1)?;
            Ok(self.clone())
        }
    }

    pub fn inv(&self, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_zero() {
            return Err(QedxError::DivisionByZero);
        }
        Self::new(self.den(), self.num(), budget)
    }

    pub fn add(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if let (Self::Small(an, ad), Self::Small(bn, bd)) = (self, rhs) {
            let num = i64::from(*an) * i64::from(*bd) + i64::from(*bn) * i64::from(*ad);
            let den = u64::from(*ad) * u64::from(*bd);
            if let Ok(den_i64) = i64::try_from(den) {
                return Self::new(ExactInt::from_i64(num), ExactInt::from_i64(den_i64), budget);
            }
        }
        let ad = self.den();
        let bd = rhs.den();
        let t1 = self.num().mul(&bd, budget)?;
        let t2 = rhs.num().mul(&ad, budget)?;
        let num = t1.add(&t2, budget)?;
        let den = ad.mul(&bd, budget)?;
        Self::new(num, den, budget)
    }

    pub fn sub(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        let neg_rhs = rhs.neg(budget)?;
        self.add(&neg_rhs, budget)
    }

    pub fn mul(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_zero() || rhs.is_zero() {
            budget.consume(1)?;
            return Ok(Self::zero());
        }
        if let (Self::Small(an, ad), Self::Small(bn, bd)) = (self, rhs) {
            let num = i64::from(*an) * i64::from(*bn);
            let den = u64::from(*ad) * u64::from(*bd);
            if let Ok(den_i64) = i64::try_from(den) {
                return Self::new(ExactInt::from_i64(num), ExactInt::from_i64(den_i64), budget);
            }
        }
        let num = self.num().mul(&rhs.num(), budget)?;
        let den = self.den().mul(&rhs.den(), budget)?;
        Self::new(num, den, budget)
    }

    pub fn div(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if rhs.is_zero() {
            return Err(QedxError::DivisionByZero);
        }
        let inv = rhs.inv(budget)?;
        self.mul(&inv, budget)
    }

    pub fn pow_i32(&self, exp: i32, budget: &mut Budget) -> QedxResult<Self> {
        if exp == 0 {
            if self.is_zero() {
                return Err(QedxError::DomainError("0^0 is undefined"));
            }
            budget.consume(1)?;
            return Ok(Self::one());
        }
        if exp < 0 {
            if self.is_zero() {
                return Err(QedxError::DivisionByZero);
            }
            let abs_e = exp.unsigned_abs();
            let base = self.inv(budget)?;
            let num = base.num().pow_u32(abs_e, budget)?;
            let den = base.den().pow_u32(abs_e, budget)?;
            return Self::new(num, den, budget);
        }
        let e = exp as u32;
        if self.is_zero() {
            budget.consume(1)?;
            return Ok(Self::zero());
        }
        let num = self.num().pow_u32(e, budget)?;
        let den = self.den().pow_u32(e, budget)?;
        Self::new(num, den, budget)
    }

    pub fn to_f64_approx(&self) -> f64 {
        match self {
            Self::Small(n, d) => f64::from(*n) / f64::from(*d),
            Self::Big(n, d) => {
                let nf = n.to_f64_approx();
                let df = d.to_f64_approx();
                if nf.is_finite() && df.is_finite() && df != 0.0 {
                    nf / df
                } else {
                    // Scale down by common limb shift when both exceed f64::MAX (~1024 bits).
                    let nb = n.to_bigint();
                    let db = d.to_bigint();
                    let max_limbs = nb.limbs.len().max(db.limbs.len());
                    let shift_limbs = max_limbs.saturating_sub(30);
                    let n_top = top_limbs_f64(&nb, shift_limbs);
                    let d_top = top_limbs_f64(&db, shift_limbs);
                    n_top / d_top
                }
            }
        }
    }
}

fn top_limbs_f64(b: &BigInt, drop_limbs: usize) -> f64 {
    if drop_limbs >= b.limbs.len() {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    for &l in b.limbs[drop_limbs..].iter().rev() {
        acc = acc * 4_294_967_296.0 + f64::from(l);
    }
    if b.neg { -acc } else { acc }
}

impl Ord for ExactRat {
    fn cmp(&self, other: &Self) -> Ordering {
        if let (Self::Small(an, ad), Self::Small(bn, bd)) = (self, other) {
            let lhs = i128::from(*an) * i128::from(*bd);
            let rhs = i128::from(*bn) * i128::from(*ad);
            return lhs.cmp(&rhs);
        }
        BigInt::cmp_cross_products(
            &self.num().to_bigint(),
            &other.den().to_bigint(),
            &other.num().to_bigint(),
            &self.den().to_bigint(),
        )
    }
}

impl PartialOrd for ExactRat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for ExactRat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Small(n, 1) => write!(f, "{n}"),
            Self::Small(n, d) => write!(f, "{n}/{d}"),
            Self::Big(n, d) if d.is_one() => write!(f, "{n}"),
            Self::Big(n, d) => write!(f, "{n}/{d}"),
        }
    }
}
