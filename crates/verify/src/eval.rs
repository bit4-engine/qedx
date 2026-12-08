use alloc::vec;
use alloc::vec::Vec;

pub use qedx_core::float_math::sqrt_f64;
use qedx_core::float_math::{
    Complex64, acos_f64, acosh_f64, asin_f64, asinh_f64, atan_f64, atanh_f64, ceil_f64, cos_f64,
    cosh_f64, cot_f64, csc_f64, exp_f64, factorial_f64, floor_f64, ln_f64, log2_f64, log10_f64,
    pow_f64_strict, round_f64, sec_f64, sign_f64, sin_f64, sinh_f64, tanh_f64,
};
use qedx_core::{
    Budget, ConstKind, ExactInt, ExactRat, ExprArena, ExprId, ExprNode, QedxError, QedxResult,
    SymId, UnaryOp, simplify,
};

/// Twelve sign-diverse non-integer rational probe points (6 negative, 6 positive;
/// avoids integer `sin(pi*x) == 0`, `0`, `1`, and `-1` blind spots).
pub const PROBE_VALUES: [(i32, u32); 12] = [
    (-17, 5),
    (-13, 5),
    (-7, 3),
    (-9, 4),
    (-3, 4),
    (-1, 3),
    (1, 4),
    (1, 3),
    (3, 2),
    (9, 4),
    (5, 2),
    (11, 3),
];

/// Generate `count` deterministic, sign-diverse, multi-scale non-integer rational probes from `seed`.
/// Uses prime denominators (`3, 5, 7, 11, 13`) and spans small (`2..=30`), medium (`31..=300`),
/// and wide (`301..=3000`) scales so shifted piecewise/periodic policies cannot exploit fixed points.
pub fn generate_seeded_probes(seed: u64, count: usize) -> Vec<ExactRat> {
    const DENS: [i64; 5] = [3, 5, 7, 11, 13];
    let mut state = if seed == 0 {
        0x9e37_79b9_7f4a_7c15_u64
    } else {
        seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)
    };
    let mut out = Vec::with_capacity(count);
    let mut i = 0usize;
    while out.len() < count {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;

        let idx = out.len();
        let (lo, span) = if idx * 10 < count * 6 {
            (2i64, 29i64) // 60% small scale: 2..=30
        } else if idx * 10 < count * 85 / 10 {
            (31i64, 270i64) // 25% medium scale: 31..=300
        } else {
            (301i64, 2700i64) // 15% wide scale: 301..=3000
        };

        let den = DENS[((z >> 8) as usize) % DENS.len()];
        let mut num_mag = lo + ((z as i64).abs() % span);
        if num_mag % den == 0 {
            num_mag += 1;
        }
        let sign = if i.is_multiple_of(2) { -1 } else { 1 };
        let candidate = ExactRat::new(
            ExactInt::from_i64(sign * num_mag),
            ExactInt::from_i64(den),
            &mut Budget::default_native(),
        );
        if let Ok(r) = candidate
            && !r.is_zero()
            && !r.is_int()
            && !out.contains(&r)
        {
            out.push(r);
        }
        i += 1;
        if i > count * 12 {
            break;
        }
    }
    out
}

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
                UnaryOp::Sec => sec_f64(v)?,
                UnaryOp::Csc => csc_f64(v)?,
                UnaryOp::Cot => cot_f64(v)?,
                UnaryOp::Asin => asin_f64(v)?,
                UnaryOp::Acos => acos_f64(v)?,
                UnaryOp::Atan => atan_f64(v),
                UnaryOp::Sinh => sinh_f64(v)?,
                UnaryOp::Cosh => cosh_f64(v)?,
                UnaryOp::Tanh => tanh_f64(v),
                UnaryOp::Asinh => asinh_f64(v)?,
                UnaryOp::Acosh => acosh_f64(v)?,
                UnaryOp::Atanh => atanh_f64(v)?,
                UnaryOp::Ln => ln_f64(v)?,
                UnaryOp::Log10 => log10_f64(v)?,
                UnaryOp::Log2 => log2_f64(v)?,
                UnaryOp::Exp => exp_f64(v)?,
                UnaryOp::Factorial => factorial_f64(v)?,
                UnaryOp::Floor => floor_f64(v),
                UnaryOp::Ceil => ceil_f64(v),
                UnaryOp::Round => round_f64(v),
                UnaryOp::Sign => sign_f64(v),
            }
        }
        ExprNode::Rel(_, _, _) => return None,
    };
    let _ = round_f64(0.0);
    out.is_finite().then_some(out)
}

/// Pure `no_std` IEEE-754 complex evaluator supporting `ConstKind::ImagI`.
pub fn eval_complex_strict(
    arena: &ExprArena,
    id: ExprId,
    env: &[(SymId, ExactRat)],
) -> Option<Complex64> {
    let out = match arena.node(id) {
        ExprNode::Rat(r) => Complex64::from_real(r.to_f64_approx()),
        ExprNode::Const(ConstKind::Pi) => Complex64::from_real(core::f64::consts::PI),
        ExprNode::Const(ConstKind::E) => Complex64::from_real(core::f64::consts::E),
        ExprNode::Const(ConstKind::ImagI) => Complex64::imag_i(),
        ExprNode::Var(sym) => env
            .iter()
            .find(|(s, _)| s == sym)
            .map(|(_, r)| Complex64::from_real(r.to_f64_approx()))?,
        ExprNode::Add(xs) => {
            let mut sum = Complex64::from_real(0.0);
            for &x in xs {
                sum = sum + eval_complex_strict(arena, x, env)?;
            }
            sum
        }
        ExprNode::Mul(xs) => {
            let mut prod = Complex64::from_real(1.0);
            for &x in xs {
                prod = prod * eval_complex_strict(arena, x, env)?;
            }
            prod
        }
        ExprNode::Pow(b, e) => {
            let bv = eval_complex_strict(arena, *b, env)?;
            let ev = eval_complex_strict(arena, *e, env)?;
            bv.pow(ev)?
        }
        ExprNode::Unary(op, x) => {
            let v = eval_complex_strict(arena, *x, env)?;
            match op {
                UnaryOp::Neg => -v,
                UnaryOp::Abs => Complex64::from_real(v.abs()),
                UnaryOp::Sqrt => v.sqrt(),
                UnaryOp::Sin => v.sin()?,
                UnaryOp::Cos => v.cos()?,
                UnaryOp::Tan => v.tan()?,
                UnaryOp::Sec => v.sec()?,
                UnaryOp::Csc => v.csc()?,
                UnaryOp::Cot => v.cot()?,
                UnaryOp::Asin => v.asin()?,
                UnaryOp::Acos => v.acos()?,
                UnaryOp::Atan => v.atan()?,
                UnaryOp::Sinh => v.sinh()?,
                UnaryOp::Cosh => v.cosh()?,
                UnaryOp::Tanh => v.tanh()?,
                UnaryOp::Asinh => v.asinh()?,
                UnaryOp::Acosh => v.acosh()?,
                UnaryOp::Atanh => v.atanh()?,
                UnaryOp::Ln => v.ln()?,
                UnaryOp::Log10 => v.log10()?,
                UnaryOp::Log2 => v.log2()?,
                UnaryOp::Exp => v.exp()?,
                UnaryOp::Factorial => {
                    if v.im.abs() > 1e-12 {
                        return None;
                    }
                    Complex64::from_real(factorial_f64(v.re)?)
                }
                UnaryOp::Floor => {
                    if v.im.abs() > 1e-12 {
                        return None;
                    }
                    Complex64::from_real(floor_f64(v.re))
                }
                UnaryOp::Ceil => {
                    if v.im.abs() > 1e-12 {
                        return None;
                    }
                    Complex64::from_real(ceil_f64(v.re))
                }
                UnaryOp::Round => {
                    if v.im.abs() > 1e-12 {
                        return None;
                    }
                    Complex64::from_real(round_f64(v.re))
                }
                UnaryOp::Sign => {
                    if v.im.abs() > 1e-12 {
                        return None;
                    }
                    Complex64::from_real(sign_f64(v.re))
                }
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
