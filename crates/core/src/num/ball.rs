use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use core::fmt;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, UnaryOp};
use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::float_math::{
    EXP_MAX_F64, EXP_MIN_UNDERFLOW_F64, atan_f64, cos_f64, exp_f64, ln_f64, log10_f64, sin_f64,
    sqrt_f64, tan_f64,
};
use crate::num::ExactRat;

/// Rigorous `#![no_std]` IEEE-754 interval ball `mid ± rad` (`rad >= 0`) with
/// outward ULP rounding and conservative transcendental error enclosures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ball64 {
    pub mid: f64,
    pub rad: f64,
}

#[inline]
fn next_up(x: f64) -> f64 {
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
fn next_down(x: f64) -> f64 {
    -next_up(-x)
}

/// True IEEE-754 binary64 subnormal floor (~3.95e-323 = 8 * 2^-1074).
const SUBNORMAL_FLOOR: f64 = 8.0 * f64::from_bits(1);

#[inline]
fn round_err_bound(val: f64) -> f64 {
    let mag = val.abs();
    // 8 ULPs safety margin around IEEE-754 arithmetic + true binary64 subnormal floor
    mag * 1.8e-15 + SUBNORMAL_FLOOR
}

#[inline]
fn trans_err_bound(val: f64) -> f64 {
    let mag = val.abs();
    // Conservative truncation + range-reduction guard for functions with near-zero cancellation
    mag * 1e-12 + 1e-15
}

#[inline]
fn trans_rel_err_bound(val: f64) -> f64 {
    let mag = val.abs();
    // Strictly relative bound + true binary64 subnormal floor for non-cancelling exp/sqrt
    mag * 1e-12 + SUBNORMAL_FLOOR
}

impl Ball64 {
    pub fn new(mid: f64, rad: f64) -> QedxResult<Self> {
        if !mid.is_finite() || !rad.is_finite() || rad < 0.0 {
            return Err(QedxError::DomainError("non-finite or negative radius for Ball64"));
        }
        Ok(Self { mid, rad })
    }

    pub fn from_f64(v: f64) -> QedxResult<Self> {
        Self::new(v, 0.0)
    }

    pub fn from_exact_rat(r: &ExactRat) -> QedxResult<Self> {
        let v = r.to_f64_approx();
        if !v.is_finite() {
            return Err(QedxError::DomainError("rational overflows finite Ball64"));
        }
        let rad = if r.is_int() && v.abs() <= 4_503_599_627_370_496.0 {
            0.0
        } else {
            next_up(round_err_bound(v))
        };
        Ok(Self { mid: v, rad })
    }

    pub fn from_interval(lo: f64, hi: f64) -> QedxResult<Self> {
        if !lo.is_finite() || !hi.is_finite() {
            return Err(QedxError::DomainError("non-finite interval endpoint"));
        }
        let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        let half_span = next_up(0.5 * (b - a));
        let mid = a + half_span;
        let d1 = next_up((mid - a).abs());
        let d2 = next_up((b - mid).abs());
        let rad = next_up(d1.max(d2));
        if !mid.is_finite() || !rad.is_finite() {
            return Err(QedxError::DomainError("interval overflows finite Ball64"));
        }
        Ok(Self { mid, rad })
    }

    #[inline]
    pub fn lo(self) -> f64 {
        if self.rad == 0.0 {
            self.mid
        } else if self.mid == self.rad {
            0.0 // Sterbenz exact zero: x - x == 0.0 with zero rounding error
        } else {
            next_down(self.mid - self.rad)
        }
    }

    #[inline]
    pub fn hi(self) -> f64 {
        if self.rad == 0.0 {
            self.mid
        } else {
            next_up(self.mid + self.rad)
        }
    }

    pub fn contains(self, x: f64) -> bool {
        x >= self.lo() && x <= self.hi()
    }

    pub fn contains_zero(self) -> bool {
        self.lo() <= 0.0 && self.hi() >= 0.0
    }

    pub fn overlaps(self, other: Self) -> bool {
        self.lo() <= other.hi() && other.lo() <= self.hi()
    }

    pub fn disjoint(self, other: Self) -> bool {
        !self.overlaps(other)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Self {
        Self {
            mid: -self.mid,
            rad: self.rad,
        }
    }

    pub fn abs(self) -> QedxResult<Self> {
        let lo = self.lo();
        let hi = self.hi();
        if lo >= 0.0 {
            Ok(self)
        } else if hi <= 0.0 {
            Ok(self.neg())
        } else {
            Self::from_interval(0.0, (-lo).max(hi))
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> QedxResult<Self> {
        let mid = self.mid + rhs.mid;
        if !mid.is_finite() {
            return Err(QedxError::DomainError("Ball64 addition overflow"));
        }
        let rad = next_up(self.rad + rhs.rad + round_err_bound(mid));
        Self::new(mid, rad)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> QedxResult<Self> {
        self.add(rhs.neg())
    }

    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> QedxResult<Self> {
        let mid = self.mid * rhs.mid;
        if !mid.is_finite() {
            return Err(QedxError::DomainError("Ball64 multiplication overflow"));
        }
        let rad = next_up(
            self.mid.abs() * rhs.rad
                + rhs.mid.abs() * self.rad
                + self.rad * rhs.rad
                + round_err_bound(mid),
        );
        Self::new(mid, rad)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn div(self, rhs: Self) -> QedxResult<Self> {
        if rhs.contains_zero() {
            return Err(QedxError::DivisionByZero);
        }
        let r_lo = rhs.lo();
        let r_hi = rhs.hi();
        let inv_lo = next_down(1.0 / r_hi);
        let inv_hi = next_up(1.0 / r_lo);
        let inv_ball = Self::from_interval(inv_lo, inv_hi)?;
        self.mul(inv_ball)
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
        let lo = self.lo();
        let hi = self.hi();
        if lo < 0.0 {
            return Err(QedxError::DomainError("Ball64::sqrt on negative interval"));
        }
        let slo = sqrt_f64(lo);
        let shi = sqrt_f64(hi);
        if !slo.is_finite() || !shi.is_finite() {
            return Err(QedxError::DomainError("Ball64::sqrt failed"));
        }
        let pad_lo = (slo - trans_rel_err_bound(slo)).max(0.0);
        let pad_hi = shi + trans_rel_err_bound(shi);
        Self::from_interval(next_down(pad_lo), next_up(pad_hi))
    }

    pub fn exp(self) -> QedxResult<Self> {
        let lo = self.lo();
        let hi = self.hi();
        if hi > EXP_MAX_F64 {
            return Err(QedxError::DomainError("Ball64::exp overflow"));
        }
        if hi < EXP_MIN_UNDERFLOW_F64 {
            // Strictly positive true value lies inside [0, 2^-1073]; lo() == 0.0 via Sterbenz zero.
            let min_sub = f64::from_bits(1);
            return Ok(Self {
                mid: min_sub,
                rad: min_sub,
            });
        }
        let pad_lo = if lo < EXP_MIN_UNDERFLOW_F64 {
            0.0
        } else {
            let elo = exp_f64(lo).ok_or(QedxError::DomainError("Ball64::exp overflow"))?;
            next_down((elo - trans_rel_err_bound(elo)).max(0.0))
        };
        let ehi = exp_f64(hi).ok_or(QedxError::DomainError("Ball64::exp overflow"))?;
        let pad_hi = next_up(ehi + trans_rel_err_bound(ehi));
        if !pad_hi.is_finite() {
            return Err(QedxError::DomainError("Ball64::exp overflow"));
        }
        Self::from_interval(pad_lo, pad_hi)
    }

    pub fn ln(self) -> QedxResult<Self> {
        let lo = self.lo();
        let hi = self.hi();
        if lo <= 0.0 {
            return Err(QedxError::DomainError("Ball64::ln requires strictly positive interval"));
        }
        let llo = ln_f64(lo).ok_or(QedxError::DomainError("Ball64::ln domain error"))?;
        let lhi = ln_f64(hi).ok_or(QedxError::DomainError("Ball64::ln domain error"))?;
        Self::from_interval(
            next_down(llo - trans_err_bound(llo)),
            next_up(lhi + trans_err_bound(lhi)),
        )
    }

    pub fn log10(self) -> QedxResult<Self> {
        let lo = self.lo();
        let hi = self.hi();
        if lo <= 0.0 {
            return Err(QedxError::DomainError("Ball64::log10 requires strictly positive interval"));
        }
        let llo = log10_f64(lo).ok_or(QedxError::DomainError("Ball64::log10 domain error"))?;
        let lhi = log10_f64(hi).ok_or(QedxError::DomainError("Ball64::log10 domain error"))?;
        Self::from_interval(
            next_down(llo - trans_err_bound(llo)),
            next_up(lhi + trans_err_bound(lhi)),
        )
    }

    pub fn sin(self) -> QedxResult<Self> {
        if self.rad >= core::f64::consts::PI {
            return Self::from_interval(-1.0, 1.0);
        }
        let mid_v = sin_f64(self.mid);
        let err = next_up(self.rad + trans_err_bound(mid_v) + round_err_bound(self.mid));
        let lo = next_down(mid_v - err).max(-1.0);
        let hi = next_up(mid_v + err).min(1.0);
        Self::from_interval(lo, hi)
    }

    pub fn cos(self) -> QedxResult<Self> {
        if self.rad >= core::f64::consts::PI {
            return Self::from_interval(-1.0, 1.0);
        }
        let mid_v = cos_f64(self.mid);
        let err = next_up(self.rad + trans_err_bound(mid_v) + round_err_bound(self.mid));
        let lo = next_down(mid_v - err).max(-1.0);
        let hi = next_up(mid_v + err).min(1.0);
        Self::from_interval(lo, hi)
    }

    pub fn atan(self) -> QedxResult<Self> {
        let alo = atan_f64(self.lo());
        let ahi = atan_f64(self.hi());
        Self::from_interval(
            next_down(alo - trans_err_bound(alo)),
            next_up(ahi + trans_err_bound(ahi)),
        )
    }

    pub fn tan(self) -> QedxResult<Self> {
        let c = self.cos()?;
        if c.contains_zero() {
            return Err(QedxError::DomainError("Ball64::tan interval crosses cos=0 pole"));
        }
        self.sin()?.div(c)
    }

    pub fn pi() -> Self {
        Self {
            mid: core::f64::consts::PI,
            rad: 1e-15,
        }
    }

    pub fn e() -> Self {
        Self {
            mid: core::f64::consts::E,
            rad: 1e-15,
        }
    }

    pub fn format_pm(self) -> String {
        if self.mid != 0.0 && (self.mid.abs() < 1e-4 || self.mid.abs() >= 1e9) {
            format!("{:.12e} +/- {:.3e}", self.mid, self.rad)
        } else {
            format!("{:.12} +/- {:.3e}", self.mid, self.rad)
        }
    }
}

impl fmt::Display for Ball64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.mid != 0.0 && (self.mid.abs() < 1e-4 || self.mid.abs() >= 1e9) {
            write!(f, "{:.12e} +/- {:.3e}", self.mid, self.rad)
        } else {
            write!(f, "{:.12} +/- {:.3e}", self.mid, self.rad)
        }
    }
}

/// Evaluate an `ExprArena` expression using verified `WideBall` interval arithmetic
/// with a Herbie-style symbolic pre-pass, then enclose into `Ball64`.
pub fn eval_expr_ball(
    arena: &ExprArena,
    id: ExprId,
    env: &[(&str, Ball64)],
    budget: &mut Budget,
) -> QedxResult<Ball64> {
    let mut map = BTreeMap::new();
    for &(k, v) in env {
        map.insert(k, crate::num::WideBall::from_ball64(v)?);
    }
    eval_wide_ball_rec(arena, id, &map, budget)?.to_ball64()
}

fn eval_wide_ball_rec(
    arena: &ExprArena,
    id: ExprId,
    env: &BTreeMap<&str, crate::num::WideBall>,
    budget: &mut Budget,
) -> QedxResult<crate::num::WideBall> {
    use crate::num::WideBall;
    budget.consume(1)?;
    match arena.node(id) {
        ExprNode::Rat(r) => WideBall::from_exact_rat(r),
        ExprNode::Const(ConstKind::Pi) => WideBall::from_ball64(Ball64::pi()),
        ExprNode::Const(ConstKind::E) => WideBall::from_ball64(Ball64::e()),
        ExprNode::Const(ConstKind::ImagI) => {
            Err(QedxError::DomainError("Ball64 only encloses real values (found i)"))
        }
        ExprNode::Var(sym) => {
            let name = arena.sym_name(*sym);
            env.get(name)
                .copied()
                .ok_or(QedxError::DomainError("unbound variable in eval_expr_ball"))
        }
        ExprNode::Add(items) => {
            let mut acc = WideBall::zero();
            for &it in items {
                let v = eval_wide_ball_rec(arena, it, env, budget)?;
                acc = acc.add(v)?;
            }
            Ok(acc)
        }
        ExprNode::Mul(items) => {
            let mut acc = WideBall::from_f64(1.0)?;
            for &it in items {
                let v = eval_wide_ball_rec(arena, it, env, budget)?;
                acc = acc.mul(v)?;
            }
            Ok(acc)
        }
        ExprNode::Pow(base, exp) => {
            // Symbolic pre-pass: exp(u)^k -> exp(k * u)
            if let ExprNode::Unary(UnaryOp::Exp, u) = arena.node(*base) {
                let uv = eval_wide_ball_rec(arena, *u, env, budget)?;
                let ev = eval_wide_ball_rec(arena, *exp, env, budget)?;
                return uv.mul(ev)?.exp();
            }
            if let ExprNode::Rat(r) = arena.node(*exp)
                && r.is_int()
                && let Some(ei) = r.num().to_i32()
            {
                let b = eval_wide_ball_rec(arena, *base, env, budget)?;
                return b.pow_i32(ei);
            }
            let b = eval_wide_ball_rec(arena, *base, env, budget)?;
            let e = eval_wide_ball_rec(arena, *exp, env, budget)?;
            if b.mid - b.rad <= 0.0 {
                return Err(QedxError::DomainError(
                    "Ball64 fractional power requires positive base interval",
                ));
            }
            (e.mul(b.ln()?))?.exp()
        }
        ExprNode::Unary(op, inner) => {
            // Herbie-style symbolic pre-pass for zero-loss compositions (preserving real domain checks!)
            match (op, arena.node(*inner)) {
                (UnaryOp::Sqrt, ExprNode::Unary(UnaryOp::Exp, u)) => {
                    let uv = eval_wide_ball_rec(arena, *u, env, budget)?;
                    let ub = uv.to_ball64()?;
                    if !ub.mid.is_finite() || ub.mid.abs() > 1e12 {
                        return Err(QedxError::DomainError("WideBall::exp argument out of range"));
                    }
                    return uv.div(WideBall::from_f64(2.0)?)?.exp();
                }
                (UnaryOp::Ln, ExprNode::Unary(UnaryOp::Exp, u)) => {
                    let uv = eval_wide_ball_rec(arena, *u, env, budget)?;
                    let ub = uv.to_ball64()?;
                    if !ub.mid.is_finite() || ub.mid.abs() > 1e12 {
                        return Err(QedxError::DomainError("WideBall::exp argument out of range"));
                    }
                    return Ok(uv);
                }
                _ => {}
            }
            let v = eval_wide_ball_rec(arena, *inner, env, budget)?;
            match op {
                UnaryOp::Neg => Ok(v.neg()),
                UnaryOp::Abs => v.abs(),
                UnaryOp::Sqrt => v.sqrt(),
                UnaryOp::Sin => v.sin(),
                UnaryOp::Cos => v.cos(),
                UnaryOp::Tan => v.tan(),
                UnaryOp::Atan => v.atan(),
                UnaryOp::Exp => v.exp(),
                UnaryOp::Ln => v.ln(),
                UnaryOp::Log10 => v.log10(),
                UnaryOp::Log2 => {
                    let ln2 = WideBall::from_ball64(Ball64::new(core::f64::consts::LN_2, 1e-15)?)?;
                    v.ln()?.div(ln2)
                }
                _ => {
                    let _ = tan_f64(0.0);
                    Err(QedxError::DomainError("unsupported UnaryOp for Ball64"))
                }
            }
        }
        ExprNode::Rel(_, _, _) => Err(QedxError::DomainError("cannot evaluate relation as Ball64")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::ExprArena;

    #[test]
    fn ball_encloses_rational_and_trig_identities() {
        let third = Ball64::from_exact_rat(&ExactRat::Small(1, 3)).unwrap();
        let three = Ball64::from_f64(3.0).unwrap();
        let prod = three.mul(third).unwrap();
        assert!(prod.contains(1.0));
        assert!(prod.rad > 0.0 && prod.rad < 1e-13);

        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();
        let vx = arena.var("x", &mut budget).unwrap();
        let s = arena.unary(UnaryOp::Sin, vx, &mut budget).unwrap();
        let c = arena.unary(UnaryOp::Cos, vx, &mut budget).unwrap();
        let two = arena.int(2, &mut budget).unwrap();
        let s2 = arena.pow(s, two, &mut budget).unwrap();
        let c2 = arena.pow(c, two, &mut budget).unwrap();
        let one = arena.int(1, &mut budget).unwrap();
        let m1 = arena.unary(UnaryOp::Neg, one, &mut budget).unwrap();
        let pyth = arena.add(alloc::vec![s2, c2, m1], &mut budget).unwrap();

        let xb = Ball64::from_f64(1.2345).unwrap();
        let res = eval_expr_ball(&arena, pyth, &[("x", xb)], &mut budget).unwrap();
        assert!(res.contains_zero());
        assert!(res.rad < 1e-10);
    }

    #[test]
    fn ball_distinguishes_pi_from_22_over_7_and_rejects_zero_div() {
        let pi = Ball64::pi();
        let approx = Ball64::from_exact_rat(&ExactRat::Small(22, 7)).unwrap();
        assert!(pi.disjoint(approx));

        let x = Ball64::from_interval(-0.1, 0.1).unwrap();
        assert!(x.contains_zero());
        let one = Ball64::from_f64(1.0).unwrap();
        assert!(one.div(x).is_err());
    }

    #[test]
    fn ball_exp_ln_enclosure() {
        let x = Ball64::from_f64(2.5).unwrap();
        let res = x.ln().unwrap().exp().unwrap().sub(x).unwrap();
        assert!(res.contains_zero());
        assert!(res.rad < 1e-9);
    }

    #[test]
    fn ball_sqrt_zero_and_tiny_normal() {
        let z = Ball64::from_f64(0.0).unwrap().sqrt().unwrap();
        assert!(z.contains(0.0));
        assert!(z.rad <= 1e-320);

        let t = Ball64::from_f64(1e-300).unwrap().sqrt().unwrap();
        assert!(t.contains(1e-150));
        assert!(t.rad / t.mid < 1e-10);
    }

    #[test]
    fn ball_exp_full_binary64_range() {
        let em700 = Ball64::from_f64(-700.0).unwrap().exp().unwrap();
        assert!(em700.mid > 9.8e-305 && em700.mid < 9.9e-305);
        assert!(em700.rad / em700.mid < 1e-10, "ratio={}", em700.rad / em700.mid);

        let em740 = Ball64::from_f64(-740.0).unwrap().exp().unwrap();
        assert!(em740.hi() > 0.0 && em740.lo() >= 0.0);

        let em800 = Ball64::from_f64(-800.0).unwrap().exp().unwrap();
        assert_eq!(em800.lo(), 0.0, "lo={}", em800.lo());
        assert!(em800.hi() >= f64::from_bits(1) && em800.hi() <= 1e-322, "hi={}", em800.hi());

        let e709 = Ball64::from_f64(709.0).unwrap().exp().unwrap();
        assert!(e709.mid > 8.21e307 && e709.mid < 8.23e307);
        assert!(Ball64::from_f64(710.0).unwrap().exp().is_err());
    }

    #[test]
    fn wide_ball_chained_underflow_and_overflow() {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();
        let neg800 = arena.int(-800, &mut budget).unwrap();
        let e800 = arena.unary(UnaryOp::Exp, neg800, &mut budget).unwrap();
        let sq = arena.unary(UnaryOp::Sqrt, e800, &mut budget).unwrap();
        let res = eval_expr_ball(&arena, sq, &[], &mut budget).unwrap();
        // true = exp(-400) = 1.9151695967140057e-174
        assert!(res.contains(1.915_169_596_714_005_7e-174), "res={res}");
        assert!(res.rad / res.mid < 1e-9, "ratio={}", res.rad / res.mid);

        // Native WideBall sqrt(exp(-800)) without symbolic rewrite
        let wb_sq = crate::num::WideBall::from_f64(-800.0)
            .unwrap()
            .exp()
            .unwrap()
            .sqrt()
            .unwrap()
            .to_ball64()
            .unwrap();
        assert!(wb_sq.contains(1.915_169_596_714_005_7e-174), "wb_sq={wb_sq}");

        // exp(-5000) * exp(5000) == 1
        let n5k = arena.int(-5000, &mut budget).unwrap();
        let p5k = arena.int(5000, &mut budget).unwrap();
        let en = arena.unary(UnaryOp::Exp, n5k, &mut budget).unwrap();
        let ep = arena.unary(UnaryOp::Exp, p5k, &mut budget).unwrap();
        let prod = arena.mul(alloc::vec![en, ep], &mut budget).unwrap();
        let prod_b = eval_expr_ball(&arena, prod, &[], &mut budget).unwrap();
        assert!(prod_b.contains(1.0), "prod_b={prod_b}");
        assert!(prod_b.rad < 1e-9, "rad={}", prod_b.rad);

        // ln(exp(-10000)) == -10000
        let n10k = arena.int(-10000, &mut budget).unwrap();
        let e10k = arena.unary(UnaryOp::Exp, n10k, &mut budget).unwrap();
        let ln_e = arena.unary(UnaryOp::Ln, e10k, &mut budget).unwrap();
        let ln_b = eval_expr_ball(&arena, ln_e, &[], &mut budget).unwrap();
        assert!(ln_b.contains(-10000.0), "ln_b={ln_b}");
    }

    #[test]
    fn symbolic_rewrite_preserves_domain_and_principal_branch() {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();

        // sqrt((-3)^2) == +3 (NOT -3)
        let neg3 = arena.int(-3, &mut budget).unwrap();
        let two = arena.int(2, &mut budget).unwrap();
        let sq = arena.pow(neg3, two, &mut budget).unwrap();
        let rt = arena.unary(UnaryOp::Sqrt, sq, &mut budget).unwrap();
        let rb = eval_expr_ball(&arena, rt, &[], &mut budget).unwrap();
        assert!(rb.contains(3.0) && !rb.contains(-3.0), "rb={rb}");

        // ln((-3)^2) == ln(9), whereas 2*ln(-3) must error
        let ln_sq = arena.unary(UnaryOp::Ln, sq, &mut budget).unwrap();
        let lnb = eval_expr_ball(&arena, ln_sq, &[], &mut budget).unwrap();
        assert!(lnb.contains(2.197_224_577_336_219_6), "lnb={lnb}");
        let ln_neg = arena.unary(UnaryOp::Ln, neg3, &mut budget).unwrap();
        assert!(eval_expr_ball(&arena, ln_neg, &[], &mut budget).is_err());

        // (-8)^(1/3) must error in real Ball64 (principal branch is complex!)
        let neg8 = arena.int(-8, &mut budget).unwrap();
        let third = arena.rat(ExactRat::Small(1, 3), &mut budget).unwrap();
        let cbrt_neg = arena.pow(neg8, third, &mut budget).unwrap();
        assert!(eval_expr_ball(&arena, cbrt_neg, &[], &mut budget).is_err());

        // ln(exp(sqrt(-1))) must NOT bypass inner domain check
        let neg1 = arena.int(-1, &mut budget).unwrap();
        let sqrt_n1 = arena.unary(UnaryOp::Sqrt, neg1, &mut budget).unwrap();
        let exp_s = arena.unary(UnaryOp::Exp, sqrt_n1, &mut budget).unwrap();
        let ln_exp_s = arena.unary(UnaryOp::Ln, exp_s, &mut budget).unwrap();
        assert!(eval_expr_ball(&arena, ln_exp_s, &[], &mut budget).is_err());

        // sqrt(exp(1/0)) must NOT bypass division-by-zero check
        let one = arena.int(1, &mut budget).unwrap();
        let zero = arena.int(0, &mut budget).unwrap();
        let m1 = arena.int(-1, &mut budget).unwrap();
        let inv0 = arena.pow(zero, m1, &mut budget).unwrap();
        let div0 = arena.mul(alloc::vec![one, inv0], &mut budget).unwrap();
        let exp_d = arena.unary(UnaryOp::Exp, div0, &mut budget).unwrap();
        let sq_exp_d = arena.unary(UnaryOp::Sqrt, exp_d, &mut budget).unwrap();
        assert!(eval_expr_ball(&arena, sq_exp_d, &[], &mut budget).is_err());

        // ln(exp(3*i)) must NOT bypass complex-constant rejection
        let three = arena.int(3, &mut budget).unwrap();
        let imag_i = arena.sym_const(ConstKind::ImagI, &mut budget).unwrap();
        let three_i = arena.mul(alloc::vec![three, imag_i], &mut budget).unwrap();
        let exp_i = arena.unary(UnaryOp::Exp, three_i, &mut budget).unwrap();
        let ln_exp_i = arena.unary(UnaryOp::Ln, exp_i, &mut budget).unwrap();
        assert!(eval_expr_ball(&arena, ln_exp_i, &[], &mut budget).is_err());
    }
}
