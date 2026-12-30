//! Pure `#![no_std]` IEEE-754 elementary real and complex functions for independent verification.

/// `no_std` IEEE-754 square root using Newton-Raphson refinement.
pub fn sqrt_f64(x: f64) -> f64 {
    if x < 0.0 || !x.is_finite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    // Scale x = m * 4^exp2 with m in [0.5, 2.0) (exact powers of two, full subnormal support).
    let mut m = x;
    let mut exp2: i32 = 0;
    while m >= 2.0 {
        m *= 0.25;
        exp2 += 1;
    }
    while m < 0.5 {
        m *= 4.0;
        exp2 -= 1;
    }
    // Quadratic Newton convergence on [0.5, 2.0): full 53-bit precision in <= 8 iterations.
    let mut g = 0.5 * (m + 1.0);
    for _ in 0..8 {
        g = 0.5 * (g + m / g);
    }
    ldexp_f64(g, exp2)
}

#[inline]
pub fn round_f64(v: f64) -> f64 {
    if !v.is_finite() {
        return v;
    }
    if v.abs() >= 4_503_599_627_370_496.0 {
        return v;
    }
    if v >= 0.0 {
        ((v + 0.5) as i64) as f64
    } else {
        ((v - 0.5) as i64) as f64
    }
}

#[inline]
pub fn floor_f64(v: f64) -> f64 {
    if !v.is_finite() || v.abs() >= 4_503_599_627_370_496.0 {
        return v;
    }
    let t = (v as i64) as f64;
    if v < t { t - 1.0 } else { t }
}

#[inline]
pub fn ceil_f64(v: f64) -> f64 {
    if !v.is_finite() || v.abs() >= 4_503_599_627_370_496.0 {
        return v;
    }
    let t = (v as i64) as f64;
    if v > t { t + 1.0 } else { t }
}

#[inline]
pub fn sign_f64(v: f64) -> f64 {
    if !v.is_finite() {
        f64::NAN
    } else if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

pub fn log10_f64(x: f64) -> Option<f64> {
    let out = ln_f64(x)? / core::f64::consts::LN_10;
    out.is_finite().then_some(out)
}

pub fn log2_f64(x: f64) -> Option<f64> {
    let out = ln_f64(x)? / core::f64::consts::LN_2;
    out.is_finite().then_some(out)
}

pub fn factorial_f64(x: f64) -> Option<f64> {
    if !x.is_finite() || !(0.0..=170.0).contains(&x) {
        return None;
    }
    let r = round_f64(x);
    if (x - r).abs() > 1e-12 {
        return None;
    }
    let n = r as u32;
    let mut acc = 1.0_f64;
    for k in 2..=n {
        acc *= f64::from(k);
    }
    acc.is_finite().then_some(acc)
}

/// Exact IEEE-754 binary64 scaling `x * 2^k` in chunks of at most `±512` so neither
/// `k = 1024` overflows nor `-1075 <= k <= -1022` prematurely underflows the scale factor.
#[inline]
pub(crate) fn ldexp_f64(mut x: f64, mut k: i32) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    while k > 512 {
        x *= f64::from_bits(((1023 + 512) as u64) << 52);
        if !x.is_finite() {
            return x;
        }
        k -= 512;
    }
    while k < -512 {
        x *= f64::from_bits(((1023 - 512) as u64) << 52);
        if x == 0.0 {
            return 0.0;
        }
        k += 512;
    }
    if k != 0 {
        x *= f64::from_bits(((1023 + k) as u64) << 52);
    }
    x
}

/// True IEEE-754 binary64 overflow/underflow thresholds for `exp(x)`.
pub const EXP_MAX_F64: f64 = 709.782_712_893_384;
pub const EXP_MIN_UNDERFLOW_F64: f64 = -745.133_219_101_941_2;

pub fn exp_f64(x: f64) -> Option<f64> {
    if !x.is_finite() || x > EXP_MAX_F64 {
        return None;
    }
    if x < EXP_MIN_UNDERFLOW_F64 {
        return Some(0.0);
    }
    let ln2 = core::f64::consts::LN_2;
    let k_f = round_f64(x / ln2);
    let k = k_f as i32;
    let r = x - k_f * ln2;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for n in 1..=20 {
        term *= r / f64::from(n);
        sum += term;
    }
    let res = ldexp_f64(sum, k);
    res.is_finite().then_some(res)
}

pub fn ln_f64(mut x: f64) -> Option<f64> {
    if !x.is_finite() || x <= 0.0 {
        return None;
    }
    let mut k = 0_i32;
    while x > 1.5 {
        x *= 0.5;
        k += 1;
    }
    while x < 0.5 {
        x *= 2.0;
        k -= 1;
    }
    let u = (x - 1.0) / (x + 1.0);
    let u2 = u * u;
    let mut term = u;
    let mut sum = u;
    for n in 1..=18 {
        term *= u2;
        sum += term / f64::from(2 * n + 1);
    }
    Some(2.0 * sum + f64::from(k) * core::f64::consts::LN_2)
}

pub fn sin_f64(mut x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    let two_pi = 2.0 * core::f64::consts::PI;
    x %= two_pi;
    if x > core::f64::consts::PI {
        x -= two_pi;
    } else if x < -core::f64::consts::PI {
        x += two_pi;
    }
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for n in 1..=14 {
        let denom = f64::from((2 * n) * (2 * n + 1));
        term *= -x2 / denom;
        sum += term;
    }
    sum
}

pub fn cos_f64(mut x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    let two_pi = 2.0 * core::f64::consts::PI;
    x %= two_pi;
    if x > core::f64::consts::PI {
        x -= two_pi;
    } else if x < -core::f64::consts::PI {
        x += two_pi;
    }
    let x2 = x * x;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for n in 1..=14 {
        let denom = f64::from((2 * n - 1) * (2 * n));
        term *= -x2 / denom;
        sum += term;
    }
    sum
}

pub fn tan_f64(x: f64) -> Option<f64> {
    let c = cos_f64(x);
    if !c.is_finite() || c.abs() < 1e-12 {
        return None;
    }
    let out = sin_f64(x) / c;
    out.is_finite().then_some(out)
}

pub fn asin_f64(x: f64) -> Option<f64> {
    if !x.is_finite() || !(-1.0..=1.0).contains(&x) {
        return None;
    }
    if x == 1.0 {
        return Some(core::f64::consts::FRAC_PI_2);
    }
    if x == -1.0 {
        return Some(-core::f64::consts::FRAC_PI_2);
    }
    let denom = sqrt_f64(1.0 - x * x);
    if denom <= 0.0 || !denom.is_finite() {
        return None;
    }
    Some(atan_f64(x / denom))
}

pub fn acos_f64(x: f64) -> Option<f64> {
    Some(core::f64::consts::FRAC_PI_2 - asin_f64(x)?)
}

pub fn sinh_f64(x: f64) -> Option<f64> {
    let ep = exp_f64(x)?;
    let em = exp_f64(-x)?;
    let out = 0.5 * (ep - em);
    out.is_finite().then_some(out)
}

pub fn cosh_f64(x: f64) -> Option<f64> {
    let ep = exp_f64(x)?;
    let em = exp_f64(-x)?;
    let out = 0.5 * (ep + em);
    out.is_finite().then_some(out)
}

pub fn tanh_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    if x > 20.0 {
        return 1.0;
    }
    if x < -20.0 {
        return -1.0;
    }
    let ep = exp_f64(x).unwrap_or(1.0);
    let em = exp_f64(-x).unwrap_or(0.0);
    (ep - em) / (ep + em)
}

pub fn sec_f64(x: f64) -> Option<f64> {
    let c = cos_f64(x);
    if !c.is_finite() || c.abs() < 1e-12 {
        return None;
    }
    let out = 1.0 / c;
    out.is_finite().then_some(out)
}

pub fn csc_f64(x: f64) -> Option<f64> {
    let s = sin_f64(x);
    if !s.is_finite() || s.abs() < 1e-12 {
        return None;
    }
    let out = 1.0 / s;
    out.is_finite().then_some(out)
}

pub fn cot_f64(x: f64) -> Option<f64> {
    let s = sin_f64(x);
    if !s.is_finite() || s.abs() < 1e-12 {
        return None;
    }
    let out = cos_f64(x) / s;
    out.is_finite().then_some(out)
}

pub fn asinh_f64(x: f64) -> Option<f64> {
    if !x.is_finite() {
        return None;
    }
    let ax = x.abs();
    let mag = if ax > 1e8 {
        ln_f64(ax)? + core::f64::consts::LN_2
    } else {
        ln_f64(ax + sqrt_f64(ax * ax + 1.0))?
    };
    let out = if x < 0.0 { -mag } else { mag };
    out.is_finite().then_some(out)
}

pub fn acosh_f64(x: f64) -> Option<f64> {
    if !x.is_finite() || x < 1.0 {
        return None;
    }
    if x == 1.0 {
        return Some(0.0);
    }
    let out = if x > 1e8 {
        ln_f64(x)? + core::f64::consts::LN_2
    } else {
        ln_f64(x + sqrt_f64((x - 1.0) * (x + 1.0)))?
    };
    out.is_finite().then_some(out)
}

pub fn atanh_f64(x: f64) -> Option<f64> {
    if !x.is_finite() || !(-1.0 < x && x < 1.0) {
        return None;
    }
    let out = 0.5 * ln_f64((1.0 + x) / (1.0 - x))?;
    out.is_finite().then_some(out)
}

pub fn pow_f64_strict(base: f64, exp: f64) -> Option<f64> {
    if !base.is_finite() || !exp.is_finite() {
        return None;
    }
    let rounded = round_f64(exp);
    if (exp - rounded).abs() < 1e-12 && rounded.abs() <= 1_000_000.0 {
        let ei = rounded as i64;
        if base == 0.0 && ei <= 0 {
            return None;
        }
        let mut res = 1.0_f64;
        let mut b = base;
        let mut e = ei.unsigned_abs();
        while e > 0 {
            if e & 1 == 1 {
                res *= b;
            }
            e >>= 1;
            if e > 0 {
                b *= b;
            }
        }
        let out = if ei < 0 { 1.0 / res } else { res };
        return out.is_finite().then_some(out);
    }
    if base < 0.0 {
        return None;
    }
    if base == 0.0 {
        return (exp > 0.0).then_some(0.0);
    }
    exp_f64(exp * ln_f64(base)?)
}

/// Pure `no_std` principal `atan(u)` via argument reduction to `|u| <= tan(pi/12)`.
pub fn atan_f64(mut x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_positive() {
            core::f64::consts::FRAC_PI_2
        } else {
            -core::f64::consts::FRAC_PI_2
        };
    }
    let sign = if x < 0.0 {
        x = -x;
        -1.0
    } else {
        1.0
    };
    let invert = x > 1.0;
    if invert {
        x = 1.0 / x;
    }
    // Reduce to |x| <= 2 - sqrt(3) ~ 0.26795 using pi/6 identity
    let sqrt3 = 1.732_050_807_568_877_2_f64;
    let thresh = 2.0 - sqrt3;
    let shifted = x > thresh;
    if shifted {
        x = (x * sqrt3 - 1.0) / (sqrt3 + x);
    }
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for k in 1..=16 {
        term *= -x2;
        sum += term / f64::from(2 * k + 1);
    }
    let mut angle = if shifted {
        core::f64::consts::FRAC_PI_6 + sum
    } else {
        sum
    };
    if invert {
        angle = core::f64::consts::FRAC_PI_2 - angle;
    }
    sign * angle
}

pub fn atan2_f64(y: f64, x: f64) -> Option<f64> {
    if !y.is_finite() || !x.is_finite() {
        return None;
    }
    if x > 0.0 {
        Some(atan_f64(y / x))
    } else if x < 0.0 {
        if y >= 0.0 {
            Some(atan_f64(y / x) + core::f64::consts::PI)
        } else {
            Some(atan_f64(y / x) - core::f64::consts::PI)
        }
    } else if y > 0.0 {
        Some(core::f64::consts::FRAC_PI_2)
    } else if y < 0.0 {
        Some(-core::f64::consts::FRAC_PI_2)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    #[inline]
    pub const fn imag_i() -> Self {
        Self { re: 0.0, im: 1.0 }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    pub fn abs(self) -> f64 {
        let a = self.re.abs();
        let b = self.im.abs();
        let hi = a.max(b);
        let lo = a.min(b);
        if hi == 0.0 {
            0.0
        } else {
            let r = lo / hi;
            hi * sqrt_f64(1.0 + r * r)
        }
    }

    pub fn checked_div(self, rhs: Self) -> Option<Self> {
        let denom = rhs.re * rhs.re + rhs.im * rhs.im;
        if !denom.is_finite() || denom <= 1e-24 {
            return None;
        }
        let re = (self.re * rhs.re + self.im * rhs.im) / denom;
        let im = (self.im * rhs.re - self.re * rhs.im) / denom;
        let out = Self::new(re, im);
        out.is_finite().then_some(out)
    }

    pub fn pow_i32(self, exp: i32) -> Option<Self> {
        if self.re == 0.0 && self.im == 0.0 && exp <= 0 {
            return None;
        }
        let mut res = Self::from_real(1.0);
        let mut base = self;
        let mut e = exp.unsigned_abs();
        while e > 0 {
            if e & 1 == 1 {
                res = res * base;
            }
            e >>= 1;
            if e > 0 {
                base = base * base;
            }
        }
        let out = if exp < 0 {
            Self::from_real(1.0).checked_div(res)?
        } else {
            res
        };
        out.is_finite().then_some(out)
    }

    pub fn sqrt(self) -> Self {
        let r = self.abs();
        if r == 0.0 {
            return Self::from_real(0.0);
        }
        if self.im == 0.0 && self.re >= 0.0 {
            return Self::from_real(sqrt_f64(self.re));
        }
        if self.im == 0.0 && self.re < 0.0 {
            return Self::new(0.0, sqrt_f64(-self.re));
        }
        let u = sqrt_f64(0.5 * (r + self.re));
        let v_mag = sqrt_f64(0.5 * (r - self.re));
        let v = if self.im >= 0.0 { v_mag } else { -v_mag };
        Self::new(u, v)
    }

    pub fn exp(self) -> Option<Self> {
        let ea = exp_f64(self.re)?;
        let out = Self::new(ea * cos_f64(self.im), ea * sin_f64(self.im));
        out.is_finite().then_some(out)
    }

    pub fn ln(self) -> Option<Self> {
        let r = self.abs();
        let ln_r = ln_f64(r)?;
        let theta = atan2_f64(self.im, self.re)?;
        let out = Self::new(ln_r, theta);
        out.is_finite().then_some(out)
    }

    pub fn sin(self) -> Option<Self> {
        let e_pos = exp_f64(self.im)?;
        let e_neg = exp_f64(-self.im)?;
        let cosh_y = 0.5 * (e_pos + e_neg);
        let sinh_y = 0.5 * (e_pos - e_neg);
        let out = Self::new(sin_f64(self.re) * cosh_y, cos_f64(self.re) * sinh_y);
        out.is_finite().then_some(out)
    }

    pub fn cos(self) -> Option<Self> {
        let e_pos = exp_f64(self.im)?;
        let e_neg = exp_f64(-self.im)?;
        let cosh_y = 0.5 * (e_pos + e_neg);
        let sinh_y = 0.5 * (e_pos - e_neg);
        let out = Self::new(cos_f64(self.re) * cosh_y, -sin_f64(self.re) * sinh_y);
        out.is_finite().then_some(out)
    }

    pub fn tan(self) -> Option<Self> {
        self.sin()?.checked_div(self.cos()?)
    }

    pub fn sinh(self) -> Option<Self> {
        let ep = self.exp()?;
        let em = (-self).exp()?;
        let out = (ep - em) * Self::from_real(0.5);
        out.is_finite().then_some(out)
    }

    pub fn cosh(self) -> Option<Self> {
        let ep = self.exp()?;
        let em = (-self).exp()?;
        let out = (ep + em) * Self::from_real(0.5);
        out.is_finite().then_some(out)
    }

    pub fn tanh(self) -> Option<Self> {
        self.sinh()?.checked_div(self.cosh()?)
    }

    pub fn asin(self) -> Option<Self> {
        let i = Self::imag_i();
        let one = Self::from_real(1.0);
        let sq = (one - self * self).sqrt();
        let inner = i * self + sq;
        let out = (-i) * inner.ln()?;
        out.is_finite().then_some(out)
    }

    pub fn acos(self) -> Option<Self> {
        let out = Self::from_real(core::f64::consts::FRAC_PI_2) - self.asin()?;
        out.is_finite().then_some(out)
    }

    pub fn atan(self) -> Option<Self> {
        let i = Self::imag_i();
        let one = Self::from_real(1.0);
        let ratio = (one - i * self).checked_div(one + i * self)?;
        let out = Self::new(0.0, 0.5) * ratio.ln()?;
        out.is_finite().then_some(out)
    }

    pub fn sec(self) -> Option<Self> {
        Self::from_real(1.0).checked_div(self.cos()?)
    }

    pub fn csc(self) -> Option<Self> {
        Self::from_real(1.0).checked_div(self.sin()?)
    }

    pub fn cot(self) -> Option<Self> {
        self.cos()?.checked_div(self.sin()?)
    }

    pub fn log10(self) -> Option<Self> {
        let l = self.ln()?;
        let out = l * Self::from_real(1.0 / core::f64::consts::LN_10);
        out.is_finite().then_some(out)
    }

    pub fn log2(self) -> Option<Self> {
        let l = self.ln()?;
        let out = l * Self::from_real(1.0 / core::f64::consts::LN_2);
        out.is_finite().then_some(out)
    }

    pub fn asinh(self) -> Option<Self> {
        let one = Self::from_real(1.0);
        let out = (self + (self * self + one).sqrt()).ln()?;
        out.is_finite().then_some(out)
    }

    pub fn acosh(self) -> Option<Self> {
        let one = Self::from_real(1.0);
        let sq = (self + one).sqrt() * (self - one).sqrt();
        let out = (self + sq).ln()?;
        out.is_finite().then_some(out)
    }

    pub fn atanh(self) -> Option<Self> {
        let one = Self::from_real(1.0);
        let ratio = (one + self).checked_div(one - self)?;
        let out = Self::from_real(0.5) * ratio.ln()?;
        out.is_finite().then_some(out)
    }

    pub fn pow(self, exp: Self) -> Option<Self> {
        if exp.im.abs() < 1e-12 {
            let rounded = round_f64(exp.re);
            if (exp.re - rounded).abs() < 1e-12 && rounded.abs() <= 1_000_000.0 {
                return self.pow_i32(rounded as i32);
            }
        }
        if self.re == 0.0 && self.im == 0.0 {
            return (exp.re > 0.0).then_some(Self::from_real(0.0));
        }
        (exp * self.ln()?).exp()
    }
}

impl core::ops::Neg for Complex64 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl core::ops::Add for Complex64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl core::ops::Sub for Complex64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl core::ops::Mul for Complex64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}
