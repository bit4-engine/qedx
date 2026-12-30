//! Arb-inspired `#![no_std]` 24-byte wide-exponent interval ball `mid * 2^exp2 ± rad * 2^exp2`.
//!
//! Prevents intermediate underflow/overflow loss in chained expressions like
//! `sqrt(exp(-800)) = exp(-400)`, `exp(-5000) * exp(5000) = 1`, and `ln(exp(-10000)) = -10000`.

use crate::error::{QedxError, QedxResult};
use crate::float_math::{ldexp_f64, round_f64};
use crate::num::{Ball64, ExactRat};

const MAX_ABS_EXP2: i64 = 1_000_000_000_000;
const LN2_HI: f64 = 6.931_471_803_691_238e-1;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
const REL_GUARD: f64 = 1.8e-15;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WideBall {
    pub mid: f64,
    pub rad: f64,
    pub exp2: i64,
}

#[inline]
fn next_up_f64(x: f64) -> f64 {
    if x.is_nan() || (x.is_infinite() && x > 0.0) {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let bits = x.to_bits();
    let next = if x > 0.0 { bits + 1 } else { bits - 1 };
    f64::from_bits(next)
}

#[inline]
fn next_down_f64(x: f64) -> f64 {
    -next_up_f64(-x)
}

#[inline]
fn frexp_shift(v: f64) -> (f64, i32) {
    let mut a = v.abs();
    if a == 0.0 || !a.is_finite() {
        return (a, 0);
    }
    let bits_exp = ((a.to_bits() >> 52) & 0x7ff) as i32;
    if bits_exp > 0 {
        let shift = bits_exp - 1022;
        return (ldexp_f64(a, -shift), shift);
    }
    let mut shift = 0i32;
    while a < 0.5 {
        a *= 2.0;
        shift -= 1;
    }
    (a, shift)
}

impl WideBall {
    pub fn zero() -> Self {
        Self {
            mid: 0.0,
            rad: 0.0,
            exp2: 0,
        }
    }

    pub fn normalize(mid: f64, rad: f64, exp2: i64) -> QedxResult<Self> {
        if !mid.is_finite() || !rad.is_finite() || rad < 0.0 {
            return Err(QedxError::DomainError("non-finite or negative radius for WideBall"));
        }
        if mid == 0.0 && rad == 0.0 {
            return Ok(Self::zero());
        }
        let scale = mid.abs().max(rad);
        let (_, shift) = frexp_shift(scale);
        let n_mid = ldexp_f64(mid, -shift);
        let n_rad = next_up_f64(ldexp_f64(rad, -shift));
        let n_exp = exp2
            .checked_add(i64::from(shift))
            .ok_or(QedxError::DomainError("WideBall exponent overflow"))?;
        if n_exp.abs() > MAX_ABS_EXP2 || !n_mid.is_finite() || !n_rad.is_finite() {
            return Err(QedxError::DomainError("WideBall exponent out of range"));
        }
        Ok(Self {
            mid: n_mid,
            rad: n_rad,
            exp2: n_exp,
        })
    }

    pub fn from_f64(v: f64) -> QedxResult<Self> {
        Self::normalize(v, 0.0, 0)
    }

    pub fn from_ball64(b: Ball64) -> QedxResult<Self> {
        Self::normalize(b.mid, b.rad, 0)
    }

    pub fn from_exact_rat(r: &ExactRat) -> QedxResult<Self> {
        Self::from_ball64(Ball64::from_exact_rat(r)?)
    }

    pub fn to_ball64(self) -> QedxResult<Ball64> {
        if self.mid == 0.0 && self.rad == 0.0 {
            return Ball64::from_f64(0.0);
        }
        if self.exp2 > 1025 {
            return Err(QedxError::DomainError("WideBall overflows finite Ball64"));
        }
        if self.exp2 < -1076 {
            let min_sub = f64::from_bits(1);
            if self.mid >= self.rad {
                return Ok(Ball64 {
                    mid: min_sub,
                    rad: min_sub,
                });
            }
            if self.mid <= -self.rad {
                return Ok(Ball64 {
                    mid: -min_sub,
                    rad: min_sub,
                });
            }
            return Ball64::new(0.0, min_sub);
        }
        let e32 = self.exp2 as i32;
        let lo_m = if self.rad == 0.0 {
            self.mid
        } else if self.mid == self.rad {
            0.0
        } else {
            next_down_f64(self.mid - self.rad)
        };
        let hi_m = if self.rad == 0.0 {
            self.mid
        } else {
            next_up_f64(self.mid + self.rad)
        };
        let lo = ldexp_f64(lo_m, e32);
        let hi = ldexp_f64(hi_m, e32);
        if !lo.is_finite() || !hi.is_finite() {
            return Err(QedxError::DomainError("WideBall overflows finite Ball64"));
        }
        if lo == 0.0 && hi > 0.0 {
            let half = next_up_f64(0.5 * hi);
            return Ok(Ball64 {
                mid: half,
                rad: half,
            });
        }
        if self.rad == 0.0 {
            return Ball64::from_f64(lo);
        }
        Ball64::from_interval(lo, hi)
    }

    pub fn contains_zero(self) -> bool {
        self.mid.abs() <= self.rad
    }

    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Self {
        Self {
            mid: -self.mid,
            rad: self.rad,
            exp2: self.exp2,
        }
    }

    pub fn abs(self) -> QedxResult<Self> {
        let lo_m = self.mid - self.rad;
        let hi_m = self.mid + self.rad;
        if lo_m >= 0.0 {
            Ok(self)
        } else if hi_m <= 0.0 {
            Ok(self.neg())
        } else {
            let mx = (-lo_m).max(hi_m);
            Self::normalize(0.5 * mx, next_up_f64(0.5 * mx), self.exp2)
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> QedxResult<Self> {
        if self.mid == 0.0 && self.rad == 0.0 {
            return Ok(rhs);
        }
        if rhs.mid == 0.0 && rhs.rad == 0.0 {
            return Ok(self);
        }
        let (big, small) = if self.exp2 >= rhs.exp2 {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let diff = big.exp2 - small.exp2;
        if diff > 60 {
            let small_bound = (small.mid.abs() + small.rad).min(2.0);
            let add_rad = next_up_f64(big.rad + ldexp_f64(small_bound, -(diff.min(1000) as i32)) + REL_GUARD);
            return Self::normalize(big.mid, add_rad, big.exp2);
        }
        let shift = diff as i32;
        let s_mid = ldexp_f64(small.mid, -shift);
        let s_rad = ldexp_f64(small.rad, -shift);
        let mid = big.mid + s_mid;
        let rad = next_up_f64(big.rad + s_rad + mid.abs() * REL_GUARD + REL_GUARD * 1e-15);
        Self::normalize(mid, rad, big.exp2)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> QedxResult<Self> {
        self.add(rhs.neg())
    }

    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> QedxResult<Self> {
        if (self.mid == 0.0 && self.rad == 0.0) || (rhs.mid == 0.0 && rhs.rad == 0.0) {
            return Ok(Self::zero());
        }
        let mid = self.mid * rhs.mid;
        let rad = next_up_f64(
            self.mid.abs() * rhs.rad
                + rhs.mid.abs() * self.rad
                + self.rad * rhs.rad
                + mid.abs() * REL_GUARD
                + 1e-30,
        );
        let exp2 = self
            .exp2
            .checked_add(rhs.exp2)
            .ok_or(QedxError::DomainError("WideBall mul exponent overflow"))?;
        Self::normalize(mid, rad, exp2)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn div(self, rhs: Self) -> QedxResult<Self> {
        if rhs.contains_zero() {
            return Err(QedxError::DivisionByZero);
        }
        if self.mid == 0.0 && self.rad == 0.0 {
            return Ok(Self::zero());
        }
        let r_lo = rhs.mid - rhs.rad;
        let r_hi = rhs.mid + rhs.rad;
        let inv_lo = next_down_f64(1.0 / r_hi);
        let inv_hi = next_up_f64(1.0 / r_lo);
        let inv_b = Ball64::from_interval(inv_lo, inv_hi)?;
        let inv_wb = Self::normalize(inv_b.mid, inv_b.rad, -rhs.exp2)?;
        self.mul(inv_wb)
    }

    pub fn pow_i32(self, exp: i32) -> QedxResult<Self> {
        if exp == 0 {
            return Self::from_f64(1.0);
        }
        if exp < 0 {
            let pos = self.pow_i32(exp.saturating_neg())?;
            return Self::from_f64(1.0)?.div(pos);
        }
        let mut e = exp as u32;
        let mut base = self;
        let mut acc = Self::from_f64(1.0)?;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(base)?;
            }
            e >>= 1;
            if e > 0 {
                base = base.mul(base)?;
            }
        }
        Ok(acc)
    }

    pub fn sqrt(self) -> QedxResult<Self> {
        if self.mid == 0.0 && self.rad == 0.0 {
            return Ok(Self::zero());
        }
        let lo_raw = self.mid - self.rad;
        if lo_raw < 0.0 {
            return Err(QedxError::DomainError("WideBall::sqrt on negative interval"));
        }
        let (lo_m, hi_m, half_e) = if self.exp2.rem_euclid(2) == 0 {
            (lo_raw.max(0.0), self.mid + self.rad, self.exp2 / 2)
        } else {
            (
                (2.0 * lo_raw).max(0.0),
                2.0 * (self.mid + self.rad),
                (self.exp2 - 1) / 2,
            )
        };
        let sb = Ball64::from_interval(lo_m, hi_m)?.sqrt()?;
        Self::normalize(sb.mid, sb.rad, half_e)
    }

    /// Arbitrary-range exponential using Cody–Waite reduction `x = k * ln(2) + r`.
    pub fn exp(self) -> QedxResult<Self> {
        let xb = self.to_ball64()?;
        let x = xb.mid;
        if !x.is_finite() || x.abs() > 1e12 {
            return Err(QedxError::DomainError("WideBall::exp argument out of range"));
        }
        let k_f = round_f64(x / core::f64::consts::LN_2);
        let k = k_f as i64;
        let r_mid = (x - k_f * LN2_HI) - k_f * LN2_LO;
        let r_rad = next_up_f64(xb.rad + k_f.abs() * 1e-19 + x.abs() * 1.8e-15);
        let r_ball = Ball64::new(r_mid, r_rad)?;
        let eb = r_ball.exp()?;
        Self::normalize(eb.mid, eb.rad, k)
    }

    /// Arbitrary-range natural log `ln(m * 2^exp2) = ln(m) + exp2 * ln(2)`.
    pub fn ln(self) -> QedxResult<Self> {
        let lo_m = self.mid - self.rad;
        let hi_m = self.mid + self.rad;
        if lo_m <= 0.0 {
            return Err(QedxError::DomainError("WideBall::ln requires strictly positive interval"));
        }
        let lm = Ball64::from_interval(lo_m, hi_m)?.ln()?;
        let ln2_b = Ball64::new(core::f64::consts::LN_2, 1e-15)?;
        let term = Ball64::from_f64(self.exp2 as f64)?.mul(ln2_b)?;
        Self::from_ball64(lm.add(term)?)
    }

    pub fn log10(self) -> QedxResult<Self> {
        let ln10 = Self::from_ball64(Ball64::new(core::f64::consts::LN_10, 1e-15)?)?;
        self.ln()?.div(ln10)
    }

    pub fn sin(self) -> QedxResult<Self> {
        Self::from_ball64(self.to_ball64()?.sin()?)
    }

    pub fn cos(self) -> QedxResult<Self> {
        Self::from_ball64(self.to_ball64()?.cos()?)
    }

    pub fn atan(self) -> QedxResult<Self> {
        Self::from_ball64(self.to_ball64()?.atan()?)
    }

    pub fn tan(self) -> QedxResult<Self> {
        Self::from_ball64(self.to_ball64()?.tan()?)
    }
}
