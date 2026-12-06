use core::cmp::Ordering;
use core::fmt;

use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::num::bigint::{BigInt, isqrt_u64};

/// Small-value optimized exact signed integer.
///
/// Values in `i64::MIN..=i64::MAX` live inline in `Small(i64)` with zero heap
/// allocations and automatically promote/demote at overflow boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExactInt {
    Small(i64),
    Big(BigInt),
}

impl ExactInt {
    #[inline]
    pub const fn zero() -> Self {
        Self::Small(0)
    }

    #[inline]
    pub const fn one() -> Self {
        Self::Small(1)
    }

    #[inline]
    pub const fn from_i64(v: i64) -> Self {
        Self::Small(v)
    }

    #[inline]
    pub fn from_u64(v: u64) -> Self {
        match i64::try_from(v) {
            Ok(s) => Self::Small(s),
            Err(_) => Self::Big(BigInt::from_u64(v)),
        }
    }

    pub fn from_bigint(b: BigInt) -> Self {
        match b.to_i64() {
            Some(s) => Self::Small(s),
            None => Self::Big(b),
        }
    }

    pub fn from_str_radix10(s: &str, budget: &mut Budget) -> QedxResult<Self> {
        let trimmed = s.trim();
        if let Ok(v) = trimmed.parse::<i64>() {
            budget.consume(1)?;
            return Ok(Self::Small(v));
        }
        let b = BigInt::from_str_radix10(trimmed, budget)?;
        Ok(Self::from_bigint(b))
    }

    pub fn to_bigint(&self) -> BigInt {
        match self {
            Self::Small(v) => BigInt::from_i64(*v),
            Self::Big(b) => b.clone(),
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        match self {
            Self::Small(v) => *v == 0,
            Self::Big(b) => b.is_zero(),
        }
    }

    #[inline]
    pub fn is_one(&self) -> bool {
        match self {
            Self::Small(v) => *v == 1,
            Self::Big(b) => b.is_one(),
        }
    }

    #[inline]
    pub fn is_neg(&self) -> bool {
        match self {
            Self::Small(v) => *v < 0,
            Self::Big(b) => b.is_neg(),
        }
    }

    #[inline]
    pub fn to_i64(&self) -> Option<i64> {
        match self {
            Self::Small(v) => Some(*v),
            Self::Big(b) => b.to_i64(),
        }
    }

    #[inline]
    pub fn to_i32(&self) -> Option<i32> {
        self.to_i64().and_then(|v| i32::try_from(v).ok())
    }

    #[inline]
    pub fn to_u32(&self) -> Option<u32> {
        self.to_i64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn bit_len(&self) -> u32 {
        match self {
            Self::Small(v) => {
                let mag = v.unsigned_abs();
                64 - mag.leading_zeros()
            }
            Self::Big(b) => b.bit_len(),
        }
    }

    pub fn to_f64_approx(&self) -> f64 {
        match self {
            Self::Small(v) => *v as f64,
            Self::Big(b) => b.to_f64_approx(),
        }
    }

    pub fn neg(&self, budget: &mut Budget) -> QedxResult<Self> {
        budget.consume(1)?;
        match self {
            Self::Small(v) => match v.checked_neg() {
                Some(n) => Ok(Self::Small(n)),
                None => Ok(Self::Big(BigInt::from_i64(*v).negated())),
            },
            Self::Big(b) => Ok(Self::from_bigint(b.negated())),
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

    pub fn add(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if let (Self::Small(a), Self::Small(b)) = (self, rhs)
            && let Some(sum) = a.checked_add(*b) {
                budget.consume(1)?;
                return Ok(Self::Small(sum));
            }
        let res = self.to_bigint().add(&rhs.to_bigint(), budget)?;
        Ok(Self::from_bigint(res))
    }

    pub fn sub(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if let (Self::Small(a), Self::Small(b)) = (self, rhs)
            && let Some(diff) = a.checked_sub(*b) {
                budget.consume(1)?;
                return Ok(Self::Small(diff));
            }
        let res = self.to_bigint().sub(&rhs.to_bigint(), budget)?;
        Ok(Self::from_bigint(res))
    }

    pub fn mul(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if let (Self::Small(a), Self::Small(b)) = (self, rhs)
            && let Some(prod) = a.checked_mul(*b) {
                budget.consume(1)?;
                return Ok(Self::Small(prod));
            }
        let res = self.to_bigint().mul(&rhs.to_bigint(), budget)?;
        Ok(Self::from_bigint(res))
    }

    pub fn div_rem(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<(Self, Self)> {
        if rhs.is_zero() {
            return Err(QedxError::DivisionByZero);
        }
        if let (Self::Small(a), Self::Small(b)) = (self, rhs)
            && !(*a == i64::MIN && *b == -1) {
                budget.consume(1)?;
                return Ok((Self::Small(*a / *b), Self::Small(*a % *b)));
            }
        let (q, r) = self.to_bigint().div_rem(&rhs.to_bigint(), budget)?;
        Ok((Self::from_bigint(q), Self::from_bigint(r)))
    }

    pub fn gcd(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if let (Self::Small(a), Self::Small(b)) = (self, rhs) {
            budget.consume(1)?;
            let mut x = a.unsigned_abs();
            let mut y = b.unsigned_abs();
            while y != 0 {
                let r = x % y;
                x = y;
                y = r;
            }
            return Ok(Self::from_u64(x));
        }
        let g = self.to_bigint().gcd(&rhs.to_bigint(), budget)?;
        Ok(Self::from_bigint(g))
    }

    pub fn pow_u32(&self, exp: u32, budget: &mut Budget) -> QedxResult<Self> {
        if exp == 0 {
            budget.consume(1)?;
            return Ok(Self::one());
        }
        if let Self::Small(a) = self
            && let Some(p) = a.checked_pow(exp) {
                budget.consume(1)?;
                return Ok(Self::Small(p));
            }
        let p = self.to_bigint().pow_u32(exp, budget)?;
        Ok(Self::from_bigint(p))
    }

    pub fn isqrt(&self, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_neg() {
            return Err(QedxError::DomainError("square root of negative integer"));
        }
        if let Self::Small(v) = self {
            budget.consume(1)?;
            return Ok(Self::from_u64(isqrt_u64(*v as u64)));
        }
        let r = self.to_bigint().isqrt(budget)?;
        Ok(Self::from_bigint(r))
    }
}

impl Ord for ExactInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Small(a), Self::Small(b)) => a.cmp(b),
            _ => self.to_bigint().cmp(&other.to_bigint()),
        }
    }
}

impl PartialOrd for ExactInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for ExactInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Small(v) => write!(f, "{v}"),
            Self::Big(b) => write!(f, "{b}"),
        }
    }
}
