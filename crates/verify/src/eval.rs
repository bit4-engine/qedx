use alloc::vec;
use alloc::vec::Vec;

use qedx_core::{
    Budget, ConstKind, ExactRat, ExprArena, ExprId, ExprNode, QedxError, QedxResult, SymId,
    UnaryOp, simplify,
};

/// Sign-diverse rational probe points (avoiding 0, 1, -1 degeneracies and spanning negative/fractional/positive values).
pub const PROBE_VALUES: [(i32, u32); 8] = [
    (-13, 5),
    (-7, 3),
    (-2, 1),
    (-1, 3),
    (1, 4),
    (3, 2),
    (5, 2),
    (11, 3),
];

pub enum ExactEvalVal {
    Rat(ExactRat),
    Irrational,
}

/// Independent exact rational evaluator over `ExprArena`.
pub fn eval_exact_rat(
    arena: &ExprArena,
    id: ExprId,
    env: &[(SymId, ExactRat)],
    budget: &mut Budget,
) -> QedxResult<ExactEvalVal> {
    budget.consume(1)?;
    match arena.node(id) {
        ExprNode::Rat(r) => Ok(ExactEvalVal::Rat(r.clone())),
        ExprNode::Const(_) => Ok(ExactEvalVal::Irrational),
        ExprNode::Var(sym) => match env.iter().find(|(s, _)| s == sym) {
            Some((_, v)) => Ok(ExactEvalVal::Rat(v.clone())),
            None => Ok(ExactEvalVal::Irrational),
        },
        ExprNode::Add(terms) => {
            let mut acc = ExactRat::zero();
            for &t in terms {
                match eval_exact_rat(arena, t, env, budget)? {
                    ExactEvalVal::Rat(r) => acc = acc.add(&r, budget)?,
                    ExactEvalVal::Irrational => return Ok(ExactEvalVal::Irrational),
                }
            }
            Ok(ExactEvalVal::Rat(acc))
        }
        ExprNode::Mul(factors) => {
            let mut acc = ExactRat::one();
            for &f in factors {
                match eval_exact_rat(arena, f, env, budget)? {
                    ExactEvalVal::Rat(r) => acc = acc.mul(&r, budget)?,
                    ExactEvalVal::Irrational => {
                        if acc.is_zero() {
                            return Ok(ExactEvalVal::Rat(ExactRat::zero()));
                        }
                        return Ok(ExactEvalVal::Irrational);
                    }
                }
            }
            Ok(ExactEvalVal::Rat(acc))
        }
        ExprNode::Pow(b, e) => {
            let bv = eval_exact_rat(arena, *b, env, budget)?;
            let ev = eval_exact_rat(arena, *e, env, budget)?;
            match (bv, ev) {
                (ExactEvalVal::Rat(br), ExactEvalVal::Rat(er)) => {
                    if er.is_int()
                        && let Some(ei) = er.num().to_i32()
                    {
                        return Ok(ExactEvalVal::Rat(br.pow_i32(ei, budget)?));
                    }
                    if br.is_neg() && !er.is_int() {
                        return Err(QedxError::DomainError("fractional power of negative base"));
                    }
                    Ok(ExactEvalVal::Irrational)
                }
                _ => Ok(ExactEvalVal::Irrational),
            }
        }
        ExprNode::Unary(op, x) => match eval_exact_rat(arena, *x, env, budget)? {
            ExactEvalVal::Rat(r) => match op {
                UnaryOp::Neg => Ok(ExactEvalVal::Rat(r.neg(budget)?)),
                UnaryOp::Abs => Ok(ExactEvalVal::Rat(r.abs(budget)?)),
                UnaryOp::Sqrt => {
                    if r.is_neg() {
                        return Err(QedxError::DomainError("negative sqrt"));
                    }
                    let p = r.num();
                    let q = r.den();
                    let sp = p.isqrt(budget)?;
                    let sq = q.isqrt(budget)?;
                    if sp.mul(&sp, budget)? == p && sq.mul(&sq, budget)? == q {
                        Ok(ExactEvalVal::Rat(ExactRat::new(sp, sq, budget)?))
                    } else {
                        Ok(ExactEvalVal::Irrational)
                    }
                }
                UnaryOp::Ln if !r.is_neg() && !r.is_zero() => Ok(ExactEvalVal::Irrational),
                UnaryOp::Ln => Err(QedxError::DomainError("ln of non-positive value")),
                _ => Ok(ExactEvalVal::Irrational),
            },
            ExactEvalVal::Irrational => Ok(ExactEvalVal::Irrational),
        },
        ExprNode::Rel(_, _, _) => Err(QedxError::InvalidExpression("relation inside expression")),
    }
}

/// Pure `no_std` domain-strict IEEE-754 evaluator returning `None` whenever a branch cut
/// or domain boundary is violated (`sqrt(x)` for `x < 0`, `ln(x)` for `x <= 0`, division by 0).
pub fn eval_f64_strict(arena: &ExprArena, id: ExprId, env: &[(SymId, ExactRat)]) -> Option<f64> {
    let out = match arena.node(id) {
        ExprNode::Rat(r) => r.to_f64_approx(),
        ExprNode::Const(ConstKind::Pi) => core::f64::consts::PI,
        ExprNode::Const(ConstKind::E) => core::f64::consts::E,
        ExprNode::Const(ConstKind::ImagI) => return None,
        ExprNode::Var(sym) => env
            .iter()
            .find(|(s, _)| s == sym)
            .map(|(_, r)| r.to_f64_approx())?,
        ExprNode::Add(xs) => {
            let mut sum = 0.0_f64;
            for &x in xs {
                sum += eval_f64_strict(arena, x, env)?;
            }
            sum
        }
        ExprNode::Mul(xs) => {
            let mut prod = 1.0_f64;
            for &x in xs {
                prod *= eval_f64_strict(arena, x, env)?;
            }
            prod
        }
        ExprNode::Pow(b, e) => {
            let bv = eval_f64_strict(arena, *b, env)?;
            let ev = eval_f64_strict(arena, *e, env)?;
            pow_f64_strict(bv, ev)?
        }
        ExprNode::Unary(op, x) => {
            let v = eval_f64_strict(arena, *x, env)?;
            match op {
                UnaryOp::Neg => -v,
                UnaryOp::Abs => v.abs(),
                UnaryOp::Sqrt => {
                    if v < 0.0 {
                        return None;
                    }
                    sqrt_f64(v)
                }
                UnaryOp::Sin => sin_f64(v),
                UnaryOp::Cos => cos_f64(v),
                UnaryOp::Tan => {
                    let c = cos_f64(v);
                    if c.abs() < 1e-12 {
                        return None;
                    }
                    sin_f64(v) / c
                }
                UnaryOp::Ln => ln_f64(v)?,
                UnaryOp::Exp => exp_f64(v)?,
            }
        }
        ExprNode::Rel(_, _, _) => return None,
    };
    out.is_finite().then_some(out)
}

/// Bounded distributive expansion followed by simplification.
pub fn expand_bounded(
    arena: &mut ExprArena,
    id: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let expanded = expand_rec(arena, id, budget, 0)?;
    let g = simplify(arena, expanded, budget)?;
    Ok(g.final_expr)
}

fn expand_rec(
    arena: &mut ExprArena,
    id: ExprId,
    budget: &mut Budget,
    depth: u8,
) -> QedxResult<ExprId> {
    budget.consume(1)?;
    if depth > 12 {
        return Ok(id);
    }
    match arena.node(id).clone() {
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => Ok(id),
        ExprNode::Unary(op, x) => {
            let sx = expand_rec(arena, x, budget, depth + 1)?;
            arena.unary(op, sx, budget)
        }
        ExprNode::Add(terms) => {
            let mut out = Vec::with_capacity(terms.len());
            for t in terms {
                out.push(expand_rec(arena, t, budget, depth + 1)?);
            }
            arena.add(out, budget)
        }
        ExprNode::Mul(factors) => {
            let mut cur = expand_rec(arena, factors[0], budget, depth + 1)?;
            for &f in &factors[1..] {
                let sf = expand_rec(arena, f, budget, depth + 1)?;
                cur = distribute_mul_pair(arena, cur, sf, budget)?;
            }
            Ok(cur)
        }
        ExprNode::Pow(b, e) => {
            let sb = expand_rec(arena, b, budget, depth + 1)?;
            if let ExprNode::Rat(er) = arena.node(e).clone()
                && er.is_int()
                && let Some(k) = er.num().to_i32()
                && (0..=6).contains(&k)
                && matches!(arena.node(sb), ExprNode::Add(_))
            {
                if k == 0 {
                    return arena.int(1, budget);
                }
                let mut acc = sb;
                for _ in 1..k {
                    acc = distribute_mul_pair(arena, acc, sb, budget)?;
                }
                return Ok(acc);
            }
            arena.pow(sb, e, budget)
        }
        ExprNode::Rel(op, l, r) => {
            let sl = expand_rec(arena, l, budget, depth + 1)?;
            let sr = expand_rec(arena, r, budget, depth + 1)?;
            arena.rel(op, sl, sr, budget)
        }
    }
}

fn distribute_mul_pair(
    arena: &mut ExprArena,
    a: ExprId,
    b: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let a_terms: Vec<ExprId> = match arena.node(a) {
        ExprNode::Add(ts) => ts.clone(),
        _ => vec![a],
    };
    let b_terms: Vec<ExprId> = match arena.node(b) {
        ExprNode::Add(ts) => ts.clone(),
        _ => vec![b],
    };
    if a_terms.len().saturating_mul(b_terms.len()) > 64 {
        return arena.mul(vec![a, b], budget);
    }
    let mut prod_terms = Vec::with_capacity(a_terms.len() * b_terms.len());
    for &at in &a_terms {
        for &bt in &b_terms {
            prod_terms.push(arena.mul(vec![at, bt], budget)?);
        }
    }
    arena.add(prod_terms, budget)
}

pub fn sqrt_f64(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let mut g = if x >= 1.0 { x * 0.5 } else { 1.0 };
    for _ in 0..64 {
        let next = 0.5 * (g + x / g);
        if (next - g).abs() <= 1e-15 * next.abs().max(1.0) {
            return next;
        }
        g = next;
    }
    g
}

fn exp_f64(x: f64) -> Option<f64> {
    if !x.is_finite() || x.abs() > 700.0 {
        return None;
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
    let mut scale = 1.0_f64;
    if k >= 0 {
        for _ in 0..k {
            scale *= 2.0;
        }
    } else {
        for _ in 0..(-k) {
            scale *= 0.5;
        }
    }
    let res = sum * scale;
    res.is_finite().then_some(res)
}

fn ln_f64(mut x: f64) -> Option<f64> {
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

fn sin_f64(mut x: f64) -> f64 {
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

fn cos_f64(mut x: f64) -> f64 {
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

fn pow_f64_strict(base: f64, exp: f64) -> Option<f64> {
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

#[inline]
fn round_f64(v: f64) -> f64 {
    if v >= 0.0 {
        ((v + 0.5) as i64) as f64
    } else {
        ((v - 0.5) as i64) as f64
    }
}
