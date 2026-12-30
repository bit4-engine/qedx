use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, SymId, UnaryOp};
use crate::budget::Budget;
use crate::combinatorics::factorial;
use crate::error::{QedxError, QedxResult};
use crate::identities::simplify_identities;
use crate::num::{ExactInt, ExactRat};
use crate::poly::{UniPoly, partial_fractions};
use crate::simplify::simplify;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegralResult {
    pub antiderivative: ExprId,
    pub method: &'static str,
    pub steps: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitPoint {
    Finite(ExactRat),
    FromLeft(ExactRat),
    FromRight(ExactRat),
    PosInf,
    NegInf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitValue {
    Finite(ExprId),
    PosInf,
    NegInf,
    DoesNotExist,
    Indeterminate,
}

/// Replace every occurrence of `var` in `expr` with `replacement`.
pub fn substitute(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    replacement: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    budget.consume(1)?;
    match arena.node(expr).clone() {
        ExprNode::Rat(_) | ExprNode::Const(_) => Ok(expr),
        ExprNode::Var(s) => Ok(if s == var { replacement } else { expr }),
        ExprNode::Add(terms) => {
            let mut out = Vec::with_capacity(terms.len());
            for t in terms {
                out.push(substitute(arena, t, var, replacement, budget)?);
            }
            arena.add(out, budget)
        }
        ExprNode::Mul(factors) => {
            let mut out = Vec::with_capacity(factors.len());
            for f in factors {
                out.push(substitute(arena, f, var, replacement, budget)?);
            }
            arena.mul(out, budget)
        }
        ExprNode::Pow(b, e) => {
            let sb = substitute(arena, b, var, replacement, budget)?;
            let se = substitute(arena, e, var, replacement, budget)?;
            arena.pow(sb, se, budget)
        }
        ExprNode::Unary(op, x) => {
            let sx = substitute(arena, x, var, replacement, budget)?;
            arena.unary(op, sx, budget)
        }
        ExprNode::Rel(op, l, r) => {
            let sl = substitute(arena, l, var, replacement, budget)?;
            let sr = substitute(arena, r, var, replacement, budget)?;
            arena.rel(op, sl, sr, budget)
        }
    }
}

pub fn is_free_of(arena: &ExprArena, id: ExprId, var: SymId) -> bool {
    !arena.free_vars(id).contains(&var)
}

/// Exact symbolic derivative `d/d(var) expr`, simplified via algebraic & transcendental identities.
pub fn diff(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let raw = diff_raw(arena, expr, var, budget)?;
    Ok(simplify_identities(arena, raw, budget)?.final_expr)
}

pub fn diff_n(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    order: u32,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let mut cur = expr;
    for _ in 0..order {
        cur = diff(arena, cur, var, budget)?;
    }
    Ok(cur)
}

/// Symbolic gradient `[∂f/∂v_1, ..., ∂f/∂v_n]`.
pub fn gradient(
    arena: &mut ExprArena,
    expr: ExprId,
    vars: &[SymId],
    budget: &mut Budget,
) -> QedxResult<Vec<ExprId>> {
    let mut out = Vec::with_capacity(vars.len());
    for &v in vars {
        out.push(diff(arena, expr, v, budget)?);
    }
    Ok(out)
}

/// Symbolic Jacobian matrix `J[i][j] = ∂exprs[i] / ∂vars[j]`.
pub fn jacobian(
    arena: &mut ExprArena,
    exprs: &[ExprId],
    vars: &[SymId],
    budget: &mut Budget,
) -> QedxResult<Vec<Vec<ExprId>>> {
    let mut rows = Vec::with_capacity(exprs.len());
    for &e in exprs {
        rows.push(gradient(arena, e, vars, budget)?);
    }
    Ok(rows)
}

/// Symbolic divergence `∑ ∂field[i] / ∂vars[i]`.
pub fn divergence(
    arena: &mut ExprArena,
    field: &[ExprId],
    vars: &[SymId],
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    if field.len() != vars.len() {
        return Err(QedxError::DomainError(
            "divergence requires vector field dimension to match variable count",
        ));
    }
    let mut terms = Vec::with_capacity(vars.len());
    for (&f, &v) in field.iter().zip(vars.iter()) {
        terms.push(diff(arena, f, v, budget)?);
    }
    let sum = arena.add(terms, budget)?;
    Ok(simplify_identities(arena, sum, budget)?.final_expr)
}

/// Symbolic Hessian matrix `H[i][j] = ∂²f / (∂vars[i] ∂vars[j])`.
pub fn hessian(
    arena: &mut ExprArena,
    expr: ExprId,
    vars: &[SymId],
    budget: &mut Budget,
) -> QedxResult<Vec<Vec<ExprId>>> {
    let g = gradient(arena, expr, vars, budget)?;
    jacobian(arena, &g, vars, budget)
}

fn diff_raw(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    budget.consume(1)?;
    match arena.node(expr).clone() {
        ExprNode::Rat(_) | ExprNode::Const(_) => arena.int(0, budget),
        ExprNode::Var(s) => arena.int(if s == var { 1 } else { 0 }, budget),
        ExprNode::Add(terms) => {
            let mut out = Vec::with_capacity(terms.len());
            for t in terms {
                out.push(diff_raw(arena, t, var, budget)?);
            }
            arena.add(out, budget)
        }
        ExprNode::Mul(factors) => {
            let mut sum_terms = Vec::with_capacity(factors.len());
            for i in 0..factors.len() {
                let df = diff_raw(arena, factors[i], var, budget)?;
                let mut prod = Vec::with_capacity(factors.len());
                for (j, &fj) in factors.iter().enumerate() {
                    prod.push(if i == j { df } else { fj });
                }
                sum_terms.push(arena.mul(prod, budget)?);
            }
            arena.add(sum_terms, budget)
        }
        ExprNode::Pow(b, e) => {
            let b_free = is_free_of(arena, b, var);
            let e_free = is_free_of(arena, e, var);
            if b_free && e_free {
                arena.int(0, budget)
            } else if e_free {
                let db = diff_raw(arena, b, var, budget)?;
                let one = arena.int(1, budget)?;
                let e_minus_1 = arena.sub(e, one, budget)?;
                let b_pow = arena.pow(b, e_minus_1, budget)?;
                arena.mul(vec![e, b_pow, db], budget)
            } else if b_free {
                let de = diff_raw(arena, e, var, budget)?;
                if matches!(arena.node(b), ExprNode::Const(ConstKind::E)) {
                    arena.mul(vec![expr, de], budget)
                } else {
                    let ln_b = arena.unary(UnaryOp::Ln, b, budget)?;
                    arena.mul(vec![expr, ln_b, de], budget)
                }
            } else {
                // d/dx(u^v) = u^v * (v'*ln(u) + v*u'/u)
                let db = diff_raw(arena, b, var, budget)?;
                let de = diff_raw(arena, e, var, budget)?;
                let ln_b = arena.unary(UnaryOp::Ln, b, budget)?;
                let t1 = arena.mul(vec![de, ln_b], budget)?;
                let ratio = arena.div(db, b, budget)?;
                let t2 = arena.mul(vec![e, ratio], budget)?;
                let sum = arena.add(vec![t1, t2], budget)?;
                arena.mul(vec![expr, sum], budget)
            }
        }
        ExprNode::Unary(op, u) => {
            let du = diff_raw(arena, u, var, budget)?;
            match op {
                UnaryOp::Neg => arena.neg(du, budget),
                UnaryOp::Sqrt => {
                    let two = arena.int(2, budget)?;
                    let den = arena.mul(vec![two, expr], budget)?;
                    arena.div(du, den, budget)
                }
                UnaryOp::Sin => {
                    let c = arena.unary(UnaryOp::Cos, u, budget)?;
                    arena.mul(vec![c, du], budget)
                }
                UnaryOp::Cos => {
                    let s = arena.unary(UnaryOp::Sin, u, budget)?;
                    let ns = arena.neg(s, budget)?;
                    arena.mul(vec![ns, du], budget)
                }
                UnaryOp::Tan => {
                    let c = arena.unary(UnaryOp::Cos, u, budget)?;
                    let two = arena.int(2, budget)?;
                    let c2 = arena.pow(c, two, budget)?;
                    arena.div(du, c2, budget)
                }
                UnaryOp::Asin => {
                    let one = arena.int(1, budget)?;
                    let two = arena.int(2, budget)?;
                    let u2 = arena.pow(u, two, budget)?;
                    let inner = arena.sub(one, u2, budget)?;
                    let sq = arena.unary(UnaryOp::Sqrt, inner, budget)?;
                    arena.div(du, sq, budget)
                }
                UnaryOp::Acos => {
                    let one = arena.int(1, budget)?;
                    let two = arena.int(2, budget)?;
                    let u2 = arena.pow(u, two, budget)?;
                    let inner = arena.sub(one, u2, budget)?;
                    let sq = arena.unary(UnaryOp::Sqrt, inner, budget)?;
                    let ndu = arena.neg(du, budget)?;
                    arena.div(ndu, sq, budget)
                }
                UnaryOp::Atan => {
                    let one = arena.int(1, budget)?;
                    let two = arena.int(2, budget)?;
                    let u2 = arena.pow(u, two, budget)?;
                    let den = arena.add(vec![one, u2], budget)?;
                    arena.div(du, den, budget)
                }
                UnaryOp::Sinh => {
                    let ch = arena.unary(UnaryOp::Cosh, u, budget)?;
                    arena.mul(vec![ch, du], budget)
                }
                UnaryOp::Cosh => {
                    let sh = arena.unary(UnaryOp::Sinh, u, budget)?;
                    arena.mul(vec![sh, du], budget)
                }
                UnaryOp::Tanh => {
                    let ch = arena.unary(UnaryOp::Cosh, u, budget)?;
                    let two = arena.int(2, budget)?;
                    let ch2 = arena.pow(ch, two, budget)?;
                    arena.div(du, ch2, budget)
                }
                UnaryOp::Ln => arena.div(du, u, budget),
                UnaryOp::Log10 => {
                    let ten = arena.int(10, budget)?;
                    let ln10 = arena.unary(UnaryOp::Ln, ten, budget)?;
                    let den = arena.mul(vec![u, ln10], budget)?;
                    arena.div(du, den, budget)
                }
                UnaryOp::Log2 => {
                    let two = arena.int(2, budget)?;
                    let ln2 = arena.unary(UnaryOp::Ln, two, budget)?;
                    let den = arena.mul(vec![u, ln2], budget)?;
                    arena.div(du, den, budget)
                }
                UnaryOp::Exp => arena.mul(vec![expr, du], budget),
                UnaryOp::Sec => {
                    let sec_u = arena.unary(UnaryOp::Sec, u, budget)?;
                    let tan_u = arena.unary(UnaryOp::Tan, u, budget)?;
                    arena.mul(vec![sec_u, tan_u, du], budget)
                }
                UnaryOp::Csc => {
                    let csc_u = arena.unary(UnaryOp::Csc, u, budget)?;
                    let cot_u = arena.unary(UnaryOp::Cot, u, budget)?;
                    let ncsc = arena.neg(csc_u, budget)?;
                    arena.mul(vec![ncsc, cot_u, du], budget)
                }
                UnaryOp::Cot => {
                    let csc_u = arena.unary(UnaryOp::Csc, u, budget)?;
                    let two = arena.int(2, budget)?;
                    let csc2 = arena.pow(csc_u, two, budget)?;
                    let ncsc2 = arena.neg(csc2, budget)?;
                    arena.mul(vec![ncsc2, du], budget)
                }
                UnaryOp::Asinh => {
                    let one = arena.int(1, budget)?;
                    let two = arena.int(2, budget)?;
                    let u2 = arena.pow(u, two, budget)?;
                    let inner = arena.add(vec![u2, one], budget)?;
                    let sq = arena.unary(UnaryOp::Sqrt, inner, budget)?;
                    arena.div(du, sq, budget)
                }
                UnaryOp::Acosh => {
                    let one = arena.int(1, budget)?;
                    let two = arena.int(2, budget)?;
                    let u2 = arena.pow(u, two, budget)?;
                    let inner = arena.sub(u2, one, budget)?;
                    let sq = arena.unary(UnaryOp::Sqrt, inner, budget)?;
                    arena.div(du, sq, budget)
                }
                UnaryOp::Atanh => {
                    let one = arena.int(1, budget)?;
                    let two = arena.int(2, budget)?;
                    let u2 = arena.pow(u, two, budget)?;
                    let den = arena.sub(one, u2, budget)?;
                    arena.div(du, den, budget)
                }
                UnaryOp::Factorial
                | UnaryOp::Floor
                | UnaryOp::Ceil
                | UnaryOp::Round
                | UnaryOp::Sign => {
                    if is_free_of(arena, u, var) {
                        arena.int(0, budget)
                    } else {
                        Err(QedxError::InvalidExpression(
                            "cannot differentiate discrete function with respect to variable",
                        ))
                    }
                }
                UnaryOp::Abs => {
                    let prod = arena.mul(vec![u, du], budget)?;
                    arena.div(prod, expr, budget)
                }
            }
        }
        ExprNode::Rel(_, _, _) => Err(QedxError::InvalidExpression("cannot differentiate relation")),
    }
}

/// Symbolic indefinite integration supporting elementary antiderivatives,
/// linear inner substitution, u-substitution, and integration by parts (LIATE).
pub fn integrate(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<IntegralResult> {
    let simp = simplify_identities(arena, expr, budget)?.final_expr;
    let mut steps = Vec::new();

    if let ExprNode::Add(terms) = arena.node(simp).clone() {
        let mut antiderivs = Vec::with_capacity(terms.len());
        for t in terms {
            let sub = integrate_single(arena, t, var, budget)?;
            steps.extend(sub.steps);
            antiderivs.push(sub.antiderivative);
        }
        let sum = arena.add(antiderivs, budget)?;
        let final_anti = simplify_identities(arena, sum, budget)?.final_expr;
        return Ok(IntegralResult {
            antiderivative: final_anti,
            method: "linearity",
            steps,
        });
    }

    integrate_single(arena, simp, var, budget)
}

fn has_only_var_or_const(arena: &ExprArena, id: ExprId, var: SymId) -> bool {
    match arena.node(id) {
        ExprNode::Rat(_) => true,
        ExprNode::Const(crate::ast::ConstKind::Pi | crate::ast::ConstKind::E) => true,
        ExprNode::Const(crate::ast::ConstKind::ImagI) => false,
        ExprNode::Var(s) => *s == var,
        ExprNode::Add(xs) | ExprNode::Mul(xs) => {
            xs.iter().all(|&x| has_only_var_or_const(arena, x, var))
        }
        ExprNode::Pow(b, e) => {
            has_only_var_or_const(arena, *b, var) && has_only_var_or_const(arena, *e, var)
        }
        ExprNode::Unary(_, x) => has_only_var_or_const(arena, *x, var),
        ExprNode::Rel(_, _, _) => false,
    }
}

fn collect_singular_denominators(arena: &ExprArena, id: ExprId, out: &mut Vec<ExprId>) {
    match arena.node(id) {
        ExprNode::Pow(base, exp) => {
            if let ExprNode::Rat(r) = arena.node(*exp)
                && r.is_neg()
                && !out.contains(base)
            {
                out.push(*base);
            }
            collect_singular_denominators(arena, *base, out);
            collect_singular_denominators(arena, *exp, out);
        }
        ExprNode::Add(xs) | ExprNode::Mul(xs) => {
            for &x in xs {
                collect_singular_denominators(arena, x, out);
            }
        }
        ExprNode::Unary(_, x) => collect_singular_denominators(arena, *x, out),
        ExprNode::Rel(_, l, r) => {
            collect_singular_denominators(arena, *l, out);
            collect_singular_denominators(arena, *r, out);
        }
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => {}
    }
}

/// Checks whether a univariate integrand has algebraic denominator poles, sign-changing
/// irrational/non-dyadic denominator zeros, or non-finite values inside `[lower, upper]`.
pub fn check_integrand_poles_on_interval(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    lower: ExprId,
    upper: ExprId,
    budget: &mut Budget,
) -> QedxResult<()> {
    if !has_only_var_or_const(arena, expr, var) {
        return Ok(());
    }
    let (Some(av), Some(bv)) = (
        crate::numeric::eval_expr_f64(arena, lower, &[]),
        crate::numeric::eval_expr_f64(arena, upper, &[]),
    ) else {
        return Ok(());
    };
    if !av.is_finite() || !bv.is_finite() {
        return Ok(());
    }
    let lo = av.min(bv);
    let hi = av.max(bv);
    let span = hi - lo;

    // Check A: algebraic roots + 32-interval sweep of all denominator subexpressions
    let mut denoms = Vec::new();
    collect_singular_denominators(arena, expr, &mut denoms);
    for d in denoms {
        if let Ok(Some(poly)) = crate::poly::UniPoly::from_expr(arena, d, var, budget)
            && poly.degree() >= 1
            && let Ok(fact) = poly.factor_over_q(budget)
        {
            for (factor, _) in fact.factors {
                if factor.degree() == 1 {
                    let c0 = factor.coeffs[0].to_f64_approx();
                    let c1 = factor.coeffs[1].to_f64_approx();
                    if c1.abs() > 1e-30 {
                        let root = -c0 / c1;
                        if root >= lo - 1e-12 && root <= hi + 1e-12 {
                            return Err(QedxError::DomainError(
                                "integrand has a pole inside [a, b]",
                            ));
                        }
                    }
                } else if factor.degree() == 2 {
                    let c0 = factor.coeffs[0].to_f64_approx();
                    let c1 = factor.coeffs[1].to_f64_approx();
                    let c2 = factor.coeffs[2].to_f64_approx();
                    if c2.abs() > 1e-30 {
                        let disc = c1 * c1 - 4.0 * c2 * c0;
                        if disc >= 0.0 {
                            let sq = crate::float_math::sqrt_f64(disc);
                            for root in [(-c1 - sq) / (2.0 * c2), (-c1 + sq) / (2.0 * c2)] {
                                if root >= lo - 1e-12 && root <= hi + 1e-12 {
                                    return Err(QedxError::DomainError(
                                        "integrand has a pole inside [a, b]",
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        if lo <= 0.0 && 0.0 <= hi
            && let Some(v0) = crate::numeric::eval_expr_f64(arena, d, &[(var, 0.0)])
            && v0.abs() < 1e-12
        {
            return Err(QedxError::DomainError(
                "integrand denominator vanishes inside [a, b]",
            ));
        }
        let mut prev: Option<f64> = None;
        for k in 0..=32 {
            let px = lo + (k as f64 / 32.0) * span;
            if let Some(v) = crate::numeric::eval_expr_f64(arena, d, &[(var, px)]) {
                if v.abs() < 1e-12 {
                    return Err(QedxError::DomainError(
                        "integrand denominator vanishes inside [a, b]",
                    ));
                }
                if let Some(vp) = prev
                    && vp * v < 0.0
                {
                    return Err(QedxError::DomainError(
                        "integrand denominator vanishes inside [a, b]",
                    ));
                }
                prev = Some(v);
            } else {
                prev = None;
            }
        }
    }

    // Check B: direct integrand finiteness check on endpoints, midpoint, 0, and 16 subdivisions
    let mut check_pts = Vec::with_capacity(19);
    check_pts.push(lo);
    check_pts.push(hi);
    check_pts.push(lo + 0.5 * span);
    if lo <= 0.0 && 0.0 <= hi {
        check_pts.push(0.0);
    }
    for k in 1..16 {
        check_pts.push(lo + (k as f64 / 16.0) * span);
    }
    for px in check_pts {
        match crate::numeric::eval_expr_f64(arena, expr, &[(var, px)]) {
            Some(v) if v.is_finite() => {}
            _ => {
                return Err(QedxError::DomainError(
                    "integrand has a singularity or undefined point on [a, b]",
                ));
            }
        }
    }
    Ok(())
}

pub fn definite_integral(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    lower: ExprId,
    upper: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    check_integrand_poles_on_interval(arena, expr, var, lower, upper, budget)?;
    let anti = integrate(arena, expr, var, budget)?.antiderivative;
    let f_hi = substitute(arena, anti, var, upper, budget)?;
    let f_lo = substitute(arena, anti, var, lower, budget)?;
    let diff_e = arena.sub(f_hi, f_lo, budget)?;
    Ok(simplify_identities(arena, diff_e, budget)?.final_expr)
}

fn integrate_single(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<IntegralResult> {
    budget.consume(1)?;
    let (const_factor, var_part) = split_const_var(arena, expr, var, budget)?;

    // Free of `var`: int c dx = c * x
    if is_free_of(arena, expr, var) {
        let x = arena.sym_var(var, budget)?;
        let res = arena.mul(vec![expr, x], budget)?;
        let final_e = simplify(arena, res, budget)?.final_expr;
        return Ok(IntegralResult {
            antiderivative: final_e,
            method: "elementary",
            steps: vec![String::from("integrate constant factor")],
        });
    }

    if let Some(mut res) = integrate_elementary(arena, var_part, var, budget)? {
        let scaled = arena.mul(vec![const_factor, res.antiderivative], budget)?;
        res.antiderivative = simplify_identities(arena, scaled, budget)?.final_expr;
        return Ok(res);
    }

    if let Some(mut res) = try_integrate_trig_power(arena, var_part, var, budget)? {
        let scaled = arena.mul(vec![const_factor, res.antiderivative], budget)?;
        res.antiderivative = simplify_identities(arena, scaled, budget)?.final_expr;
        return Ok(res);
    }

    if let Some(mut res) = try_u_substitution(arena, var_part, var, budget)? {
        let scaled = arena.mul(vec![const_factor, res.antiderivative], budget)?;
        res.antiderivative = simplify_identities(arena, scaled, budget)?.final_expr;
        return Ok(res);
    }

    if let Some(mut res) = try_integrate_rational(arena, var_part, var, budget)? {
        let scaled = arena.mul(vec![const_factor, res.antiderivative], budget)?;
        res.antiderivative = simplify_identities(arena, scaled, budget)?.final_expr;
        return Ok(res);
    }

    if let Some(mut res) = try_by_parts(arena, var_part, var, budget)? {
        let scaled = arena.mul(vec![const_factor, res.antiderivative], budget)?;
        res.antiderivative = simplify_identities(arena, scaled, budget)?.final_expr;
        return Ok(res);
    }

    Err(QedxError::DomainError(
        "no elementary antiderivative found",
    ))
}

fn split_const_var(
    arena: &mut ExprArena,
    id: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<(ExprId, ExprId)> {
    match arena.node(id).clone() {
        ExprNode::Mul(factors) => {
            let mut cs = Vec::new();
            let mut vs = Vec::new();
            for f in factors {
                if is_free_of(arena, f, var) {
                    cs.push(f);
                } else {
                    vs.push(f);
                }
            }
            let c_expr = arena.mul(cs, budget)?;
            let v_expr = arena.mul(vs, budget)?;
            Ok((c_expr, v_expr))
        }
        _ => Ok((arena.int(1, budget)?, id)),
    }
}

fn integrate_elementary(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<IntegralResult>> {
    let x = arena.sym_var(var, budget)?;
    match arena.node(expr).clone() {
        ExprNode::Var(s) if s == var => {
            let two = arena.int(2, budget)?;
            let x2 = arena.pow(x, two, budget)?;
            let res = arena.div(x2, two, budget)?;
            Ok(Some(IntegralResult {
                antiderivative: res,
                method: "elementary",
                steps: vec![String::from("power rule on x")],
            }))
        }
        ExprNode::Pow(b, e) if is_free_of(arena, e, var) => {
            if let Some((a, _b0)) = extract_linear_in(arena, b, var, budget)? {
                let is_minus_one = matches!(arena.node(e), ExprNode::Rat(r) if *r == ExactRat::from_i32(-1));
                if is_minus_one {
                    let abs_b = arena.unary(UnaryOp::Abs, b, budget)?;
                    let ln_b = arena.unary(UnaryOp::Ln, abs_b, budget)?;
                    let res = arena.div(ln_b, a, budget)?;
                    return Ok(Some(IntegralResult {
                        antiderivative: res,
                        method: "elementary",
                        steps: vec![String::from("int (a*x+b)^(-1) dx = ln|a*x+b|/a")],
                    }));
                }
                let one = arena.int(1, budget)?;
                let np1 = arena.add(vec![e, one], budget)?;
                let num = arena.pow(b, np1, budget)?;
                let den = arena.mul(vec![a, np1], budget)?;
                let res = arena.div(num, den, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("power rule on linear base")],
                }));
            }
            // Match `1 / cos(a*x+b)^2` -> `tan(a*x+b)/a`, `1 / sin(a*x+b)^2` -> `-cot(a*x+b)/a`,
            // `sec(a*x+b)^2` -> `tan(a*x+b)/a`, `csc(a*x+b)^2` -> `-cot(a*x+b)/a`
            if matches!(arena.node(e), ExprNode::Rat(r) if *r == ExactRat::from_i32(-2)) {
                match arena.node(b).clone() {
                    ExprNode::Unary(UnaryOp::Cos, u) => {
                        if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                            let t_u = arena.unary(UnaryOp::Tan, u, budget)?;
                            let res = arena.div(t_u, a, budget)?;
                            return Ok(Some(IntegralResult {
                                antiderivative: res,
                                method: "elementary",
                                steps: vec![String::from("int sec^2(a*x+b) dx = tan(a*x+b)/a")],
                            }));
                        }
                    }
                    ExprNode::Unary(UnaryOp::Sin, u) => {
                        if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                            let t_u = arena.unary(UnaryOp::Tan, u, budget)?;
                            let a_tan = arena.mul(vec![a, t_u], budget)?;
                            let minus_one = arena.int(-1, budget)?;
                            let res = arena.div(minus_one, a_tan, budget)?;
                            return Ok(Some(IntegralResult {
                                antiderivative: res,
                                method: "elementary",
                                steps: vec![String::from("int csc^2(a*x+b) dx = -cot(a*x+b)/a")],
                            }));
                        }
                    }
                    _ => {}
                }
            }
            if matches!(arena.node(e), ExprNode::Rat(r) if *r == ExactRat::from_i32(2)) {
                match arena.node(b).clone() {
                    ExprNode::Unary(UnaryOp::Sec, u) => {
                        if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                            let t_u = arena.unary(UnaryOp::Tan, u, budget)?;
                            let res = arena.div(t_u, a, budget)?;
                            return Ok(Some(IntegralResult {
                                antiderivative: res,
                                method: "elementary",
                                steps: vec![String::from("int sec^2(a*x+b) dx = tan(a*x+b)/a")],
                            }));
                        }
                    }
                    ExprNode::Unary(UnaryOp::Csc, u) => {
                        if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                            let c_u = arena.unary(UnaryOp::Cot, u, budget)?;
                            let neg_c = arena.neg(c_u, budget)?;
                            let res = arena.div(neg_c, a, budget)?;
                            return Ok(Some(IntegralResult {
                                antiderivative: res,
                                method: "elementary",
                                steps: vec![String::from("int csc^2(a*x+b) dx = -cot(a*x+b)/a")],
                            }));
                        }
                    }
                    _ => {}
                }
            }
            if matches!(arena.node(e), ExprNode::Rat(r) if *r == ExactRat::from_i32(-1))
                && let Some(p) = UniPoly::from_expr(arena, b, var, budget)?
                && p.degree() == 2
                && p.coeffs[1].is_zero()
                && !p.coeffs[0].is_neg()
                && !p.coeffs[0].is_zero()
                && !p.coeffs[2].is_neg()
            {
                let c0 = &p.coeffs[0];
                let c2 = &p.coeffs[2];
                let c0_c2 = c0.mul(c2, budget)?;
                let ratio = c2.div(c0, budget)?;
                let s_prod = exact_sqrt_expr(arena, &c0_c2, budget)?;
                let s_ratio = exact_sqrt_expr(arena, &ratio, budget)?;
                let arg = arena.mul(vec![s_ratio, x], budget)?;
                let at = arena.unary(UnaryOp::Atan, arg, budget)?;
                let res = arena.div(at, s_prod, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "inverse_trig",
                    steps: vec![String::from("int 1/(a^2 + c^2*x^2) dx = atan(c*x/a)/(a*c)")],
                }));
            }
            if matches!(arena.node(e), ExprNode::Rat(r) if *r == ExactRat::from_i32(-1))
                && let ExprNode::Unary(UnaryOp::Sqrt, inner) = arena.node(b).clone()
                && let Some(p) = UniPoly::from_expr(arena, inner, var, budget)?
                && p.degree() == 2
                && p.coeffs[1].is_zero()
            {
                let c0 = &p.coeffs[0];
                let c2 = &p.coeffs[2];
                if !c0.is_neg() && !c0.is_zero() && c2.is_neg() {
                    let c2_pos = c2.neg(budget)?;
                    let ratio = c2_pos.div(c0, budget)?;
                    let s_c2 = exact_sqrt_expr(arena, &c2_pos, budget)?;
                    let s_ratio = exact_sqrt_expr(arena, &ratio, budget)?;
                    let arg = arena.mul(vec![s_ratio, x], budget)?;
                    let asin_e = arena.unary(UnaryOp::Asin, arg, budget)?;
                    let res = arena.div(asin_e, s_c2, budget)?;
                    return Ok(Some(IntegralResult {
                        antiderivative: res,
                        method: "inverse_trig",
                        steps: vec![String::from("int 1/sqrt(a^2 - c^2*x^2) dx = asin(c*x/a)/c")],
                    }));
                }
                if !c0.is_neg() && !c0.is_zero() && !c2.is_neg() && !c2.is_zero() {
                    let ratio = c2.div(c0, budget)?;
                    let s_c2 = exact_sqrt_expr(arena, c2, budget)?;
                    let s_ratio = exact_sqrt_expr(arena, &ratio, budget)?;
                    let arg = arena.mul(vec![s_ratio, x], budget)?;
                    let asinh_e = arena.unary(UnaryOp::Asinh, arg, budget)?;
                    let res = arena.div(asinh_e, s_c2, budget)?;
                    return Ok(Some(IntegralResult {
                        antiderivative: res,
                        method: "inverse_hyperbolic",
                        steps: vec![String::from("int 1/sqrt(c^2*x^2 + a^2) dx = asinh(c*x/a)/c")],
                    }));
                }
                if c0.is_neg() && !c2.is_neg() && !c2.is_zero() {
                    let abs_c0 = c0.neg(budget)?;
                    let ratio = c2.div(&abs_c0, budget)?;
                    let s_c2 = exact_sqrt_expr(arena, c2, budget)?;
                    let s_ratio = exact_sqrt_expr(arena, &ratio, budget)?;
                    let arg = arena.mul(vec![s_ratio, x], budget)?;
                    let acosh_e = arena.unary(UnaryOp::Acosh, arg, budget)?;
                    let res = arena.div(acosh_e, s_c2, budget)?;
                    return Ok(Some(IntegralResult {
                        antiderivative: res,
                        method: "inverse_hyperbolic",
                        steps: vec![String::from("int 1/sqrt(c^2*x^2 - a^2) dx = acosh(c*x/a)/c")],
                    }));
                }
            }
            Ok(None)
        }
        ExprNode::Mul(fs) if fs.len() == 2 => {
            match (arena.node(fs[0]).clone(), arena.node(fs[1]).clone()) {
                (ExprNode::Unary(UnaryOp::Sec, u1), ExprNode::Unary(UnaryOp::Tan, u2))
                | (ExprNode::Unary(UnaryOp::Tan, u1), ExprNode::Unary(UnaryOp::Sec, u2))
                    if u1 == u2 =>
                {
                    if let Some((a, _)) = extract_linear_in(arena, u1, var, budget)? {
                        let s_u = arena.unary(UnaryOp::Sec, u1, budget)?;
                        let res = arena.div(s_u, a, budget)?;
                        return Ok(Some(IntegralResult {
                            antiderivative: res,
                            method: "elementary",
                            steps: vec![String::from("int sec(a*x+b)*tan(a*x+b) dx = sec(a*x+b)/a")],
                        }));
                    }
                }
                (ExprNode::Unary(UnaryOp::Csc, u1), ExprNode::Unary(UnaryOp::Cot, u2))
                | (ExprNode::Unary(UnaryOp::Cot, u1), ExprNode::Unary(UnaryOp::Csc, u2))
                    if u1 == u2 =>
                {
                    if let Some((a, _)) = extract_linear_in(arena, u1, var, budget)? {
                        let c_u = arena.unary(UnaryOp::Csc, u1, budget)?;
                        let neg_c = arena.neg(c_u, budget)?;
                        let res = arena.div(neg_c, a, budget)?;
                        return Ok(Some(IntegralResult {
                            antiderivative: res,
                            method: "elementary",
                            steps: vec![String::from("int csc(a*x+b)*cot(a*x+b) dx = -csc(a*x+b)/a")],
                        }));
                    }
                }
                _ => {}
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Sqrt, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let half = arena.rat(ExactRat::Small(3, 2), budget)?;
                let num = arena.pow(u, half, budget)?;
                let factor = arena.rat(ExactRat::Small(2, 3), budget)?;
                let scaled = arena.mul(vec![factor, num], budget)?;
                let res = arena.div(scaled, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("power rule on sqrt(a*x+b)")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Sin, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let c = arena.unary(UnaryOp::Cos, u, budget)?;
                let neg_c = arena.neg(c, budget)?;
                let res = arena.div(neg_c, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("int sin(a*x+b) dx = -cos(a*x+b)/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Cos, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let s = arena.unary(UnaryOp::Sin, u, budget)?;
                let res = arena.div(s, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("int cos(a*x+b) dx = sin(a*x+b)/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Exp, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let res = arena.div(expr, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("int exp(a*x+b) dx = exp(a*x+b)/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Sinh, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let ch = arena.unary(UnaryOp::Cosh, u, budget)?;
                let res = arena.div(ch, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("int sinh(a*x+b) dx = cosh(a*x+b)/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Cosh, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let sh = arena.unary(UnaryOp::Sinh, u, budget)?;
                let res = arena.div(sh, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("int cosh(a*x+b) dx = sinh(a*x+b)/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Tan, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let c_u = arena.unary(UnaryOp::Cos, u, budget)?;
                let abs_c = arena.unary(UnaryOp::Abs, c_u, budget)?;
                let ln_c = arena.unary(UnaryOp::Ln, abs_c, budget)?;
                let neg_ln = arena.neg(ln_c, budget)?;
                let res = arena.div(neg_ln, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("int tan(a*x+b) dx = -ln|cos(a*x+b)|/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Sec, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let sec_u = arena.unary(UnaryOp::Sec, u, budget)?;
                let tan_u = arena.unary(UnaryOp::Tan, u, budget)?;
                let sum = arena.add(vec![sec_u, tan_u], budget)?;
                let abs_s = arena.unary(UnaryOp::Abs, sum, budget)?;
                let ln_s = arena.unary(UnaryOp::Ln, abs_s, budget)?;
                let res = arena.div(ln_s, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("int sec(a*x+b) dx = ln|sec(a*x+b) + tan(a*x+b)|/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Csc, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let csc_u = arena.unary(UnaryOp::Csc, u, budget)?;
                let cot_u = arena.unary(UnaryOp::Cot, u, budget)?;
                let sum = arena.add(vec![csc_u, cot_u], budget)?;
                let abs_s = arena.unary(UnaryOp::Abs, sum, budget)?;
                let ln_s = arena.unary(UnaryOp::Ln, abs_s, budget)?;
                let neg_ln = arena.neg(ln_s, budget)?;
                let res = arena.div(neg_ln, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("int csc(a*x+b) dx = -ln|csc(a*x+b) + cot(a*x+b)|/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Cot, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let s_u = arena.unary(UnaryOp::Sin, u, budget)?;
                let abs_s = arena.unary(UnaryOp::Abs, s_u, budget)?;
                let ln_s = arena.unary(UnaryOp::Ln, abs_s, budget)?;
                let res = arena.div(ln_s, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("int cot(a*x+b) dx = ln|sin(a*x+b)|/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Tanh, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let ch = arena.unary(UnaryOp::Cosh, u, budget)?;
                let ln_ch = arena.unary(UnaryOp::Ln, ch, budget)?;
                let res = arena.div(ln_ch, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "elementary",
                    steps: vec![String::from("int tanh(a*x+b) dx = ln(cosh(a*x+b))/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Asin, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let one = arena.int(1, budget)?;
                let two = arena.int(2, budget)?;
                let u2 = arena.pow(u, two, budget)?;
                let inner_sq = arena.sub(one, u2, budget)?;
                let sq = arena.unary(UnaryOp::Sqrt, inner_sq, budget)?;
                let prod = arena.mul(vec![u, expr], budget)?;
                let num = arena.add(vec![prod, sq], budget)?;
                let res = arena.div(num, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "inverse_trig",
                    steps: vec![String::from("int asin(u) dx = (u*asin(u) + sqrt(1 - u^2))/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Acos, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let one = arena.int(1, budget)?;
                let two = arena.int(2, budget)?;
                let u2 = arena.pow(u, two, budget)?;
                let inner_sq = arena.sub(one, u2, budget)?;
                let sq = arena.unary(UnaryOp::Sqrt, inner_sq, budget)?;
                let prod = arena.mul(vec![u, expr], budget)?;
                let num = arena.sub(prod, sq, budget)?;
                let res = arena.div(num, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "inverse_trig",
                    steps: vec![String::from("int acos(u) dx = (u*acos(u) - sqrt(1 - u^2))/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Atan, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let one = arena.int(1, budget)?;
                let two = arena.int(2, budget)?;
                let half = arena.rat(ExactRat::Small(1, 2), budget)?;
                let u2 = arena.pow(u, two, budget)?;
                let inner_ln = arena.add(vec![one, u2], budget)?;
                let ln_t = arena.unary(UnaryOp::Ln, inner_ln, budget)?;
                let scaled_ln = arena.mul(vec![half, ln_t], budget)?;
                let prod = arena.mul(vec![u, expr], budget)?;
                let num = arena.sub(prod, scaled_ln, budget)?;
                let res = arena.div(num, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "inverse_trig",
                    steps: vec![String::from("int atan(u) dx = (u*atan(u) - ln(1 + u^2)/2)/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Asinh, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let one = arena.int(1, budget)?;
                let two = arena.int(2, budget)?;
                let u2 = arena.pow(u, two, budget)?;
                let inner_sq = arena.add(vec![u2, one], budget)?;
                let sq = arena.unary(UnaryOp::Sqrt, inner_sq, budget)?;
                let prod = arena.mul(vec![u, expr], budget)?;
                let num = arena.sub(prod, sq, budget)?;
                let res = arena.div(num, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "inverse_hyperbolic",
                    steps: vec![String::from("int asinh(u) dx = (u*asinh(u) - sqrt(u^2 + 1))/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Acosh, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let one = arena.int(1, budget)?;
                let two = arena.int(2, budget)?;
                let u2 = arena.pow(u, two, budget)?;
                let inner_sq = arena.sub(u2, one, budget)?;
                let sq = arena.unary(UnaryOp::Sqrt, inner_sq, budget)?;
                let prod = arena.mul(vec![u, expr], budget)?;
                let num = arena.sub(prod, sq, budget)?;
                let res = arena.div(num, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "inverse_hyperbolic",
                    steps: vec![String::from("int acosh(u) dx = (u*acosh(u) - sqrt(u^2 - 1))/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Atanh, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let one = arena.int(1, budget)?;
                let two = arena.int(2, budget)?;
                let half = arena.rat(ExactRat::Small(1, 2), budget)?;
                let u2 = arena.pow(u, two, budget)?;
                let inner_ln = arena.sub(one, u2, budget)?;
                let ln_t = arena.unary(UnaryOp::Ln, inner_ln, budget)?;
                let scaled_ln = arena.mul(vec![half, ln_t], budget)?;
                let prod = arena.mul(vec![u, expr], budget)?;
                let num = arena.add(vec![prod, scaled_ln], budget)?;
                let res = arena.div(num, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "inverse_hyperbolic",
                    steps: vec![String::from("int atanh(u) dx = (u*atanh(u) + ln(1 - u^2)/2)/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Ln, u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let prod = arena.mul(vec![u, expr], budget)?;
                let num = arena.sub(prod, u, budget)?;
                let res = arena.div(num, a, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "by_parts",
                    steps: vec![String::from("by parts -> (u*ln(u) - u)/a")],
                }));
            }
            Ok(None)
        }
        ExprNode::Unary(op @ (UnaryOp::Log10 | UnaryOp::Log2), u) => {
            if let Some((a, _)) = extract_linear_in(arena, u, var, budget)? {
                let base_i = if op == UnaryOp::Log10 { 10 } else { 2 };
                let ln_u = arena.unary(UnaryOp::Ln, u, budget)?;
                let prod = arena.mul(vec![u, ln_u], budget)?;
                let num = arena.sub(prod, u, budget)?;
                let base_e = arena.int(base_i, budget)?;
                let ln_b = arena.unary(UnaryOp::Ln, base_e, budget)?;
                let den = arena.mul(vec![a, ln_b], budget)?;
                let res = arena.div(num, den, budget)?;
                return Ok(Some(IntegralResult {
                    antiderivative: res,
                    method: "by_parts",
                    steps: vec![String::from("int log_b(a*x+c) dx = (u*ln(u) - u)/(a*ln(b))")],
                }));
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

fn try_u_substitution(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<IntegralResult>> {
    let factors = match arena.node(expr).clone() {
        ExprNode::Mul(fs) => fs,
        _ => return Ok(None),
    };

    for (i, &f) in factors.iter().enumerate() {
        let candidate: Option<(ExprId, ExprId)> = match arena.node(f).clone() {
            ExprNode::Unary(UnaryOp::Exp, u) => Some((u, f)),
            ExprNode::Unary(UnaryOp::Sin, u) => {
                let c = arena.unary(UnaryOp::Cos, u, budget)?;
                Some((u, arena.neg(c, budget)?))
            }
            ExprNode::Unary(UnaryOp::Cos, u) => {
                let s = arena.unary(UnaryOp::Sin, u, budget)?;
                Some((u, s))
            }
            ExprNode::Unary(UnaryOp::Sqrt, u) => {
                let e = arena.rat(ExactRat::Small(3, 2), budget)?;
                let p = arena.pow(u, e, budget)?;
                let sc = arena.rat(ExactRat::Small(2, 3), budget)?;
                Some((u, arena.mul(vec![sc, p], budget)?))
            }
            ExprNode::Pow(u, e) if is_free_of(arena, e, var) => {
                let is_minus_one = matches!(arena.node(e), ExprNode::Rat(r) if *r == ExactRat::from_i32(-1));
                let anti_u = if is_minus_one {
                    let absu = arena.unary(UnaryOp::Abs, u, budget)?;
                    arena.unary(UnaryOp::Ln, absu, budget)?
                } else {
                    let one = arena.int(1, budget)?;
                    let np1 = arena.add(vec![e, one], budget)?;
                    let p = arena.pow(u, np1, budget)?;
                    arena.div(p, np1, budget)?
                };
                Some((u, anti_u))
            }
            _ => None,
        };

        let Some((u, anti_u)) = candidate else {
            continue;
        };
        if is_free_of(arena, u, var) {
            continue;
        }
        let du = diff(arena, u, var, budget)?;
        if matches!(arena.node(du), ExprNode::Rat(r) if r.is_zero()) {
            continue;
        }
        let rest_factors: Vec<ExprId> = factors
            .iter()
            .enumerate()
            .filter_map(|(j, &fj)| (j != i).then_some(fj))
            .collect();
        let rest = arena.mul(rest_factors, budget)?;
        let ratio_raw = arena.div(rest, du, budget)?;
        let ratio = simplify_identities(arena, ratio_raw, budget)?.final_expr;
        if is_free_of(arena, ratio, var) {
            let res = arena.mul(vec![ratio, anti_u], budget)?;
            return Ok(Some(IntegralResult {
                antiderivative: res,
                method: "u_substitution",
                steps: vec![String::from("substitute u(x) with du = u'(x) dx")],
            }));
        }
    }
    Ok(None)
}

fn exact_sqrt_expr(
    arena: &mut ExprArena,
    r: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let p = r.num();
    let q = r.den();
    let sp = p.isqrt(budget)?;
    let sq = q.isqrt(budget)?;
    if sp.mul(&sp, budget)? == p && sq.mul(&sq, budget)? == q {
        arena.rat(ExactRat::new(sp, sq, budget)?, budget)
    } else {
        let re = arena.rat(r.clone(), budget)?;
        arena.unary(UnaryOp::Sqrt, re, budget)
    }
}

fn try_integrate_trig_power(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<IntegralResult>> {
    let ExprNode::Pow(base, exp) = arena.node(expr).clone() else {
        return Ok(None);
    };
    if !matches!(arena.node(exp), ExprNode::Rat(r) if *r == ExactRat::from_i32(2)) {
        return Ok(None);
    }
    let (is_sin, u) = match arena.node(base).clone() {
        ExprNode::Unary(UnaryOp::Sin, u) => (true, u),
        ExprNode::Unary(UnaryOp::Cos, u) => (false, u),
        _ => return Ok(None),
    };
    let Some((a, _)) = extract_linear_in(arena, u, var, budget)? else {
        return Ok(None);
    };
    let x = arena.sym_var(var, budget)?;
    let two = arena.int(2, budget)?;
    let half_x = arena.div(x, two, budget)?;
    let two_u = arena.mul(vec![two, u], budget)?;
    let sin_2u = arena.unary(UnaryOp::Sin, two_u, budget)?;
    let four = arena.int(4, budget)?;
    let four_a = arena.mul(vec![four, a], budget)?;
    let osc = arena.div(sin_2u, four_a, budget)?;
    let antiderivative = if is_sin {
        arena.sub(half_x, osc, budget)?
    } else {
        arena.add(vec![half_x, osc], budget)?
    };
    Ok(Some(IntegralResult {
        antiderivative,
        method: "trig_power_reduction",
        steps: vec![String::from("apply half-angle identity for squared trig integral")],
    }))
}

fn try_integrate_rational(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<IntegralResult>> {
    let factors = match arena.node(expr).clone() {
        ExprNode::Mul(fs) => fs,
        _ => vec![expr],
    };

    let mut numer = UniPoly::constant(ExactRat::one());
    let mut denom = UniPoly::constant(ExactRat::one());
    for f in factors {
        if let ExprNode::Pow(b, e) = arena.node(f).clone()
            && let ExprNode::Rat(er) = arena.node(e).clone()
            && er.is_int()
            && er.is_neg()
            && let Some(k) = er.num().to_i64().map(i64::unsigned_abs)
            && k <= 8
            && let Some(p) = UniPoly::from_expr(arena, b, var, budget)?
        {
            denom = denom.mul(&p.pow_u32(k as u32, budget)?, budget)?;
            continue;
        }
        let Some(p) = UniPoly::from_expr(arena, f, var, budget)? else {
            return Ok(None);
        };
        numer = numer.mul(&p, budget)?;
    }

    if denom.degree() == 0 {
        return Ok(None);
    }

    let (quot, terms) = partial_fractions(&numer, &denom, budget)?;
    let mut parts = Vec::new();
    let x = arena.sym_var(var, budget)?;

    // Integrate polynomial quotient `quot`
    for (deg, c) in quot.coeffs.iter().enumerate() {
        if c.is_zero() {
            continue;
        }
        let new_exp = ExactInt::from_u64((deg + 1) as u64);
        let new_coeff = c.div(&ExactRat::from_int(new_exp), budget)?;
        let c_e = arena.rat(new_coeff, budget)?;
        let x_pow = if deg + 1 == 1 {
            x
        } else {
            let de = arena.int((deg + 1) as i64, budget)?;
            arena.pow(x, de, budget)?
        };
        parts.push(arena.mul(vec![c_e, x_pow], budget)?);
    }

    for term in terms {
        let d_deg = term.denom.degree();
        let d_expr = term.denom.to_expr(arena, var, budget)?;
        if d_deg == 1 {
            // `denom` is monic linear: `x + c0`
            let a_c = term.numer.coeffs.first().cloned().unwrap_or_else(ExactRat::zero);
            if term.power == 1 {
                let abs_d = arena.unary(UnaryOp::Abs, d_expr, budget)?;
                let ln_d = arena.unary(UnaryOp::Ln, abs_d, budget)?;
                let coeff_e = arena.rat(a_c, budget)?;
                parts.push(arena.mul(vec![coeff_e, ln_d], budget)?);
            } else {
                let rem_pow = 1_i64 - i64::from(term.power);
                let coeff = a_c.div(&ExactRat::from_i64(rem_pow), budget)?;
                let coeff_e = arena.rat(coeff, budget)?;
                let rem_pow_e = arena.int(rem_pow, budget)?;
                let pow_e = arena.pow(d_expr, rem_pow_e, budget)?;
                parts.push(arena.mul(vec![coeff_e, pow_e], budget)?);
            }
        } else if d_deg == 2 && term.power >= 1 && term.power <= 8 {
            // Irreducible monic quadratic: (x^2 + p*x + q)^k, numer = B*x + C
            let k = term.power;
            let q_rat = &term.denom.coeffs[0];
            let p_rat = &term.denom.coeffs[1];
            let c_rat = term.numer.coeffs.first().cloned().unwrap_or_else(ExactRat::zero);
            let b_rat = term.numer.coeffs.get(1).cloned().unwrap_or_else(ExactRat::zero);
            let two = ExactRat::from_i32(2);
            let four = ExactRat::from_i32(4);

            if !b_rat.is_zero() {
                if k == 1 {
                    let half_b = b_rat.div(&two, budget)?;
                    let half_b_e = arena.rat(half_b, budget)?;
                    let abs_q = arena.unary(UnaryOp::Abs, d_expr, budget)?;
                    let ln_q = arena.unary(UnaryOp::Ln, abs_q, budget)?;
                    parts.push(arena.mul(vec![half_b_e, ln_q], budget)?);
                } else {
                    let km1 = i64::from(k - 1);
                    let denom_c = ExactRat::from_i64(-2 * km1);
                    let coeff = b_rat.div(&denom_c, budget)?;
                    let coeff_e = arena.rat(coeff, budget)?;
                    let neg_pow = arena.int(-km1, budget)?;
                    let p_term = arena.pow(d_expr, neg_pow, budget)?;
                    parts.push(arena.mul(vec![coeff_e, p_term], budget)?);
                }
            }

            // D = C - B*p/2
            let d_rem = c_rat.sub(&b_rat.mul(p_rat, budget)?.div(&two, budget)?, budget)?;
            if !d_rem.is_zero() {
                // w^2 = q - p^2/4 > 0
                let w_sq = q_rat.sub(&p_rat.mul(p_rat, budget)?.div(&four, budget)?, budget)?;
                if w_sq.is_neg() || w_sq.is_zero() {
                    return Ok(None);
                }
                let w_expr = exact_sqrt_expr(arena, &w_sq, budget)?;
                let half_p = p_rat.div(&two, budget)?;
                let x_plus = if half_p.is_zero() {
                    x
                } else {
                    let hp_e = arena.rat(half_p, budget)?;
                    arena.add(vec![x, hp_e], budget)?
                };
                let arg = arena.div(x_plus, w_expr, budget)?;
                let at = arena.unary(UnaryOp::Atan, arg, budget)?;
                let mut cur_i = arena.div(at, w_expr, budget)?;
                let w_sq_e = arena.rat(w_sq, budget)?;
                for m in 2..=k {
                    let m_minus_1 = arena.int(i64::from(m - 1), budget)?;
                    let two_m_m1 = arena.int(2 * i64::from(m - 1), budget)?;
                    let two_m_m3 = arena.int(2 * i64::from(m) - 3, budget)?;
                    let d_pow = arena.pow(d_expr, m_minus_1, budget)?;
                    let t1_den = arena.mul(vec![two_m_m1, w_sq_e, d_pow], budget)?;
                    let t1 = arena.div(x_plus, t1_den, budget)?;
                    let rec_den = arena.mul(vec![two_m_m1, w_sq_e], budget)?;
                    let rec_scale = arena.div(two_m_m3, rec_den, budget)?;
                    let t2 = arena.mul(vec![rec_scale, cur_i], budget)?;
                    cur_i = arena.add(vec![t1, t2], budget)?;
                }
                let d_e = arena.rat(d_rem, budget)?;
                parts.push(arena.mul(vec![d_e, cur_i], budget)?);
            }
        } else {
            return Ok(None);
        }
    }

    if parts.is_empty() {
        parts.push(arena.int(0, budget)?);
    }
    let anti = arena.add(parts, budget)?;
    Ok(Some(IntegralResult {
        antiderivative: anti,
        method: "partial_fractions",
        steps: vec![String::from("decompose rational integrand via partial fractions over Q")],
    }))
}

fn try_by_parts(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<IntegralResult>> {
    let factors = match arena.node(expr).clone() {
        ExprNode::Mul(fs) => fs,
        _ => return Ok(None),
    };
    let x = arena.sym_var(var, budget)?;

    // 1. x^k * ln(x)
    if factors.len() == 2 {
        for (idx_ln, idx_pow) in [(0, 1), (1, 0)] {
            if matches!(arena.node(factors[idx_ln]), ExprNode::Unary(UnaryOp::Ln, arg) if *arg == x)
            {
                let k_rat = match arena.node(factors[idx_pow]).clone() {
                    ExprNode::Var(s) if s == var => Some(ExactRat::one()),
                    ExprNode::Pow(b, e) if b == x => match arena.node(e) {
                        ExprNode::Rat(r) if *r != ExactRat::from_i32(-1) => Some(r.clone()),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(k) = k_rat {
                    let kp1 = k.add(&ExactRat::one(), budget)?;
                    let kp1_e = arena.rat(kp1.clone(), budget)?;
                    let x_kp1 = arena.pow(x, kp1_e, budget)?;
                    let inv_kp1 = arena.rat(kp1.inv(budget)?, budget)?;
                    let ln_x = factors[idx_ln];
                    let bracket = arena.sub(ln_x, inv_kp1, budget)?;
                    let res = arena.mul(vec![inv_kp1, x_kp1, bracket], budget)?;
                    return Ok(Some(IntegralResult {
                        antiderivative: res,
                        method: "by_parts",
                        steps: vec![String::from("integrate x^k * ln(x) by parts")],
                    }));
                }
            }
        }
    }

    // 2. Tabular integration by parts: poly(x) * exp/sin/cos(a*x+b)
    let mut trig_exp_idx: Option<usize> = None;
    for (i, &f) in factors.iter().enumerate() {
        if let ExprNode::Unary(UnaryOp::Exp | UnaryOp::Sin | UnaryOp::Cos, u) = arena.node(f)
            && extract_linear_in(arena, *u, var, budget)?.is_some()
        {
            trig_exp_idx = Some(i);
            break;
        }
    }
    let Some(dv_idx) = trig_exp_idx else {
        return Ok(None);
    };
    let rest_vec: Vec<ExprId> = factors
        .iter()
        .enumerate()
        .filter_map(|(j, &fj)| (j != dv_idx).then_some(fj))
        .collect();
    let u_expr = arena.mul(rest_vec, budget)?;
    let Some(poly) = UniPoly::from_expr(arena, u_expr, var, budget)? else {
        return Ok(None);
    };
    if poly.degree() > 4 {
        return Ok(None);
    }

    let mut cur_u = u_expr;
    let mut cur_dv = factors[dv_idx];
    let mut terms = Vec::new();
    for m in 0..=poly.degree() {
        let (c_dv, core_dv) = split_const_var(arena, cur_dv, var, budget)?;
        let Some(v_int) = integrate_elementary(arena, core_dv, var, budget)? else {
            return Ok(None);
        };
        let scaled_v = arena.mul(vec![c_dv, v_int.antiderivative], budget)?;
        cur_dv = simplify_identities(arena, scaled_v, budget)?.final_expr;
        let term = arena.mul(vec![cur_u, cur_dv], budget)?;
        let signed = if m % 2 == 1 {
            arena.neg(term, budget)?
        } else {
            term
        };
        terms.push(signed);
        if m < poly.degree() {
            cur_u = diff(arena, cur_u, var, budget)?;
        }
    }
    let sum = arena.add(terms, budget)?;
    Ok(Some(IntegralResult {
        antiderivative: sum,
        method: "by_parts",
        steps: vec![format!("tabular integration by parts (degree {})", poly.degree())],
    }))
}

fn extract_linear_in(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<(ExprId, ExprId)>> {
    let Some(poly) = UniPoly::from_expr(arena, expr, var, budget)? else {
        return Ok(None);
    };
    if poly.degree() != 1 {
        return Ok(None);
    }
    let a = arena.rat(poly.coeffs[1].clone(), budget)?;
    let b = arena.rat(poly.coeffs[0].clone(), budget)?;
    Ok(Some((a, b)))
}

/// Compute symbolic limit of `expr` as `var -> point`, supporting one-sided limits,
/// rational polynomial cancellation, transcendental infinity forms, and L'Hôpital's rule.
pub fn limit(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    point: LimitPoint,
    budget: &mut Budget,
) -> QedxResult<LimitValue> {
    let simp = simplify_identities(arena, expr, budget)?.final_expr;

    match point {
        LimitPoint::PosInf | LimitPoint::NegInf => {
            limit_at_inf(arena, simp, var, matches!(point, LimitPoint::PosInf), budget)
        }
        LimitPoint::FromLeft(a) => limit_one_sided(arena, simp, var, &a, false, budget),
        LimitPoint::FromRight(a) => limit_one_sided(arena, simp, var, &a, true, budget),
        LimitPoint::Finite(a) => {
            if has_discontinuous_op(arena, simp) {
                let left = limit_one_sided(arena, simp, var, &a, false, budget)?;
                let right = limit_one_sided(arena, simp, var, &a, true, budget)?;
                return Ok(if left == right {
                    left
                } else {
                    LimitValue::DoesNotExist
                });
            }

            let a_expr = arena.rat(a.clone(), budget)?;
            if let Ok(sub) = substitute(arena, simp, var, a_expr, budget)
                && let Ok(g) = simplify_identities(arena, sub, budget)
            {
                return Ok(LimitValue::Finite(g.final_expr));
            }

            let (mut num, mut den) = split_num_den(arena, simp, budget)?;

            // Stage 1: Exact rational polynomial factor cancellation for (x - a) and pole parity check
            if let (Some(mut pn), Some(mut pd)) = (
                UniPoly::from_expr(arena, num, var, budget)?,
                UniPoly::from_expr(arena, den, var, budget)?,
            ) && !pd.is_zero()
            {
                let lin = UniPoly::from_coeffs(vec![a.neg(budget)?, ExactRat::one()]);
                while pn.eval(&a, budget)?.is_zero() && pd.eval(&a, budget)?.is_zero() {
                    let (qn, _) = pn.div_rem(&lin, budget)?;
                    let (qd, _) = pd.div_rem(&lin, budget)?;
                    pn = qn;
                    pd = qd;
                }
                let den_a = pd.eval(&a, budget)?;
                if !den_a.is_zero() {
                    let val = pn.eval(&a, budget)?.div(&den_a, budget)?;
                    return Ok(LimitValue::Finite(arena.rat(val, budget)?));
                }
                let num_a = pn.eval(&a, budget)?;
                if !num_a.is_zero() {
                    let mut mult = 0u32;
                    while pd.eval(&a, budget)?.is_zero() {
                        let (qd, _) = pd.div_rem(&lin, budget)?;
                        pd = qd;
                        mult += 1;
                    }
                    if mult % 2 == 1 {
                        return Ok(LimitValue::DoesNotExist);
                    }
                    let rem_a = pd.eval(&a, budget)?;
                    let sign_pos = !num_a.div(&rem_a, budget)?.is_neg();
                    return Ok(if sign_pos {
                        LimitValue::PosInf
                    } else {
                        LimitValue::NegInf
                    });
                }
            }

            // Stage 2: L'Hôpital's rule up to 4 times for 0/0
            lhopital_zero_over_zero(arena, &mut num, &mut den, var, a_expr, budget)
        }
    }
}

fn has_discontinuous_op(arena: &ExprArena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Unary(
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Sign | UnaryOp::Abs,
            _,
        ) => true,
        ExprNode::Unary(_, inner) => has_discontinuous_op(arena, *inner),
        ExprNode::Add(xs) | ExprNode::Mul(xs) => xs.iter().any(|&x| has_discontinuous_op(arena, x)),
        ExprNode::Pow(b, e) => has_discontinuous_op(arena, *b) || has_discontinuous_op(arena, *e),
        ExprNode::Rel(_, l, r) => {
            has_discontinuous_op(arena, *l) || has_discontinuous_op(arena, *r)
        }
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => false,
    }
}

fn lhopital_zero_over_zero(
    arena: &mut ExprArena,
    num: &mut ExprId,
    den: &mut ExprId,
    var: SymId,
    a_expr: ExprId,
    budget: &mut Budget,
) -> QedxResult<LimitValue> {
    for _ in 0..4 {
        let n_sub = substitute(arena, *num, var, a_expr, budget)
            .and_then(|e| simplify_identities(arena, e, budget).map(|g| g.final_expr));
        let d_sub = substitute(arena, *den, var, a_expr, budget)
            .and_then(|e| simplify_identities(arena, e, budget).map(|g| g.final_expr));

        if let (Ok(nv), Ok(dv)) = (n_sub, d_sub) {
            let d_is_zero = matches!(arena.node(dv), ExprNode::Rat(r) if r.is_zero());
            let n_is_zero = matches!(arena.node(nv), ExprNode::Rat(r) if r.is_zero());
            if !d_is_zero {
                let ratio = arena.div(nv, dv, budget)?;
                let res = simplify_identities(arena, ratio, budget)?.final_expr;
                return Ok(LimitValue::Finite(res));
            }
            if !n_is_zero {
                return Ok(LimitValue::Indeterminate);
            }
        }

        *num = diff(arena, *num, var, budget)?;
        *den = diff(arena, *den, var, budget)?;
    }
    Ok(LimitValue::Indeterminate)
}

fn limit_one_sided(
    arena: &mut ExprArena,
    simp: ExprId,
    var: SymId,
    a: &ExactRat,
    is_right: bool,
    budget: &mut Budget,
) -> QedxResult<LimitValue> {
    // 1. ln(c*(x - a)) or x^p * ln(c*x)
    if let ExprNode::Unary(UnaryOp::Ln, inner) = arena.node(simp).clone()
        && let Some((c, _)) = extract_linear_rat_simple(arena, inner, var, budget)?
        && !c.is_zero()
    {
        let a_e = arena.rat(a.clone(), budget)?;
        let u_at_a = substitute(arena, inner, var, a_e, budget)?;
        let u_s = simplify_identities(arena, u_at_a, budget)?.final_expr;
        if matches!(arena.node(u_s), ExprNode::Rat(r) if r.is_zero()) {
            let approaches_pos = is_right == (!c.is_neg());
            return Ok(if approaches_pos {
                LimitValue::NegInf
            } else {
                LimitValue::DoesNotExist
            });
        }
    }

    if let ExprNode::Mul(fs) = arena.node(simp).clone()
        && fs.len() == 2
    {
        for (li, pi) in [(0, 1), (1, 0)] {
            if let ExprNode::Unary(UnaryOp::Ln, inner) = arena.node(fs[li]).clone()
                && let Some((c, d)) = extract_linear_rat_simple(arena, inner, var, budget)?
                && !c.is_zero()
                && c.mul(a, budget)?.add(&d, budget)?.is_zero()
            {
                let x = arena.sym_var(var, budget)?;
                let is_pos_pow = match arena.node(fs[pi]).clone() {
                    ExprNode::Var(s) if s == var && a.is_zero() => true,
                    ExprNode::Pow(b, e) if b == x && a.is_zero() => {
                        matches!(arena.node(e), ExprNode::Rat(r) if !r.is_neg() && !r.is_zero())
                    }
                    _ => {
                        let a_e = arena.rat(a.clone(), budget)?;
                        let at_a = substitute(arena, fs[pi], var, a_e, budget)?;
                        let at_a_s = simplify_identities(arena, at_a, budget)?.final_expr;
                        matches!(arena.node(at_a_s), ExprNode::Rat(r) if r.is_zero())
                    }
                };
                if is_pos_pow {
                    let approaches_pos = is_right == (!c.is_neg());
                    return Ok(if approaches_pos {
                        LimitValue::Finite(arena.int(0, budget)?)
                    } else {
                        LimitValue::DoesNotExist
                    });
                }
            }
        }
    }

    // 2. Piecewise constant probe and additive/multiplicative splitting for discontinuous ops
    if has_discontinuous_op(arena, simp) {
        let d1 = ExactRat::Small(1, 10_000);
        let d2 = ExactRat::Small(1, 10_000_000);
        let p1 = if is_right { a.add(&d1, budget)? } else { a.sub(&d1, budget)? };
        let p2 = if is_right { a.add(&d2, budget)? } else { a.sub(&d2, budget)? };
        let p1_e = arena.rat(p1, budget)?;
        let p2_e = arena.rat(p2, budget)?;
        let v1 = substitute(arena, simp, var, p1_e, budget)
            .and_then(|e| simplify_identities(arena, e, budget).map(|g| g.final_expr));
        let v2 = substitute(arena, simp, var, p2_e, budget)
            .and_then(|e| simplify_identities(arena, e, budget).map(|g| g.final_expr));
        if let (Ok(e1), Ok(e2)) = (v1, v2)
            && e1 == e2
            && arena.free_vars(e1).is_empty()
        {
            return Ok(LimitValue::Finite(e1));
        }
        match arena.node(simp).clone() {
            ExprNode::Add(terms) if terms.len() >= 2 => {
                let mut acc = Vec::with_capacity(terms.len());
                let mut all_ok = true;
                for t in terms {
                    if let Ok(LimitValue::Finite(fv)) = limit_one_sided(arena, t, var, a, is_right, budget) {
                        acc.push(fv);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    let sum_e = arena.add(acc, budget)?;
                    return Ok(LimitValue::Finite(simplify_identities(arena, sum_e, budget)?.final_expr));
                }
            }
            ExprNode::Mul(factors) if factors.len() >= 2 => {
                let mut acc = Vec::with_capacity(factors.len());
                let mut all_ok = true;
                for f in factors {
                    if let Ok(LimitValue::Finite(fv)) = limit_one_sided(arena, f, var, a, is_right, budget) {
                        acc.push(fv);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    let prod_e = arena.mul(acc, budget)?;
                    return Ok(LimitValue::Finite(simplify_identities(arena, prod_e, budget)?.final_expr));
                }
            }
            ExprNode::Unary(UnaryOp::Neg, inner) => {
                if let Ok(LimitValue::Finite(fv)) = limit_one_sided(arena, inner, var, a, is_right, budget) {
                    let neg_e = arena.neg(fv, budget)?;
                    return Ok(LimitValue::Finite(simplify_identities(arena, neg_e, budget)?.final_expr));
                }
            }
            _ => {}
        }
        return Ok(LimitValue::DoesNotExist);
    }

    let a_expr = arena.rat(a.clone(), budget)?;
    if !has_discontinuous_op(arena, simp)
        && let Ok(sub) = substitute(arena, simp, var, a_expr, budget)
        && let Ok(g) = simplify_identities(arena, sub, budget)
    {
        return Ok(LimitValue::Finite(g.final_expr));
    }

    // 3. Rational polynomial pole sign
    let (mut num, mut den) = split_num_den(arena, simp, budget)?;
    if let (Some(mut pn), Some(mut pd)) = (
        UniPoly::from_expr(arena, num, var, budget)?,
        UniPoly::from_expr(arena, den, var, budget)?,
    ) && !pd.is_zero()
    {
        let lin = UniPoly::from_coeffs(vec![a.neg(budget)?, ExactRat::one()]);
        while pn.eval(a, budget)?.is_zero() && pd.eval(a, budget)?.is_zero() {
            let (qn, _) = pn.div_rem(&lin, budget)?;
            let (qd, _) = pd.div_rem(&lin, budget)?;
            pn = qn;
            pd = qd;
        }
        let den_a = pd.eval(a, budget)?;
        if !den_a.is_zero() {
            let val = pn.eval(a, budget)?.div(&den_a, budget)?;
            return Ok(LimitValue::Finite(arena.rat(val, budget)?));
        }
        let num_a = pn.eval(a, budget)?;
        if !num_a.is_zero() {
            let mut mult = 0u32;
            while pd.eval(a, budget)?.is_zero() {
                let (qd, _) = pd.div_rem(&lin, budget)?;
                pd = qd;
                mult += 1;
            }
            let rem_a = pd.eval(a, budget)?;
            let mut sign_pos = !num_a.div(&rem_a, budget)?.is_neg();
            if !is_right && mult % 2 == 1 {
                sign_pos = !sign_pos;
            }
            return Ok(if sign_pos {
                LimitValue::PosInf
            } else {
                LimitValue::NegInf
            });
        }
    }

    lhopital_zero_over_zero(arena, &mut num, &mut den, var, a_expr, budget)
}

fn limit_at_inf(
    arena: &mut ExprArena,
    simp: ExprId,
    var: SymId,
    is_pos_inf: bool,
    budget: &mut Budget,
) -> QedxResult<LimitValue> {
    let x_var = arena.sym_var(var, budget)?;

    // 1. Euler compound limit: (1 + k/x)^(b*x + d) -> e^(k*b)
    if let ExprNode::Pow(base, exp) = arena.node(simp).clone()
        && let Some((b_e, _)) = extract_linear_in(arena, exp, var, budget)?
    {
        let one = arena.int(1, budget)?;
        let sub1 = arena.sub(base, one, budget)?;
        let diff_1 = simplify_identities(arena, sub1, budget)?.final_expr;
        let scaled = arena.mul(vec![x_var, diff_1], budget)?;
        let prod_x = simplify_identities(arena, scaled, budget)?.final_expr;
        let k_opt = if is_free_of(arena, prod_x, var) {
            Some(prod_x)
        } else {
            let (dn, dd) = split_num_den(arena, diff_1, budget)?;
            if let (Some(pn), Some(pd)) = (
                UniPoly::from_expr(arena, dn, var, budget)?,
                UniPoly::from_expr(arena, dd, var, budget)?,
            ) && pd.degree() == pn.degree() + 1
            {
                let ratio = pn.leading_coeff().div(&pd.leading_coeff(), budget)?;
                Some(arena.rat(ratio, budget)?)
            } else {
                None
            }
        };
        if let Some(k_e) = k_opt {
            let arg_raw = arena.mul(vec![k_e, b_e], budget)?;
            let arg = simplify_identities(arena, arg_raw, budget)?.final_expr;
            let res = if matches!(arena.node(arg), ExprNode::Rat(r) if r.is_zero()) {
                arena.int(1, budget)?
            } else if matches!(arena.node(arg), ExprNode::Rat(r) if r.is_one()) {
                arena.sym_const(ConstKind::E, budget)?
            } else {
                let e_c = arena.sym_const(ConstKind::E, budget)?;
                let p = arena.pow(e_c, arg, budget)?;
                simplify_identities(arena, p, budget)?.final_expr
            };
            return Ok(LimitValue::Finite(res));
        }
    }

    // 2. Direct single-node transcendental limits at infinity
    if let Some((c, _)) = extract_exp_linear_arg(arena, simp, var, budget)?
        && !c.is_zero()
    {
        let grows = (!c.is_neg()) == is_pos_inf;
        return Ok(if grows {
            LimitValue::PosInf
        } else {
            LimitValue::Finite(arena.int(0, budget)?)
        });
    }
    if let ExprNode::Unary(UnaryOp::Ln, inner) = arena.node(simp).clone()
        && let Some((c, _)) = extract_linear_rat_simple(arena, inner, var, budget)?
        && !c.is_zero()
    {
        let in_dom = (!c.is_neg()) == is_pos_inf;
        return Ok(if in_dom {
            LimitValue::PosInf
        } else {
            LimitValue::DoesNotExist
        });
    }
    if let ExprNode::Unary(UnaryOp::Atan, inner) = arena.node(simp).clone()
        && let Some((c, _)) = extract_linear_rat_simple(arena, inner, var, budget)?
        && !c.is_zero()
    {
        let pos_sign = (!c.is_neg()) == is_pos_inf;
        let pi = arena.sym_const(ConstKind::Pi, budget)?;
        let half = arena.rat(ExactRat::Small(if pos_sign { 1 } else { -1 }, 2), budget)?;
        let scaled = arena.mul(vec![half, pi], budget)?;
        let res = simplify_identities(arena, scaled, budget)?.final_expr;
        return Ok(LimitValue::Finite(res));
    }

    // 3. Rational polynomials & exponential/log/trig dominance over polynomials
    let (num, den) = split_num_den(arena, simp, budget)?;
    if let (Some(pn), Some(pd)) = (
        UniPoly::from_expr(arena, num, var, budget)?,
        UniPoly::from_expr(arena, den, var, budget)?,
    ) {
        if pd.is_zero() {
            return Ok(LimitValue::Indeterminate);
        }
        if pn.degree() < pd.degree() {
            return Ok(LimitValue::Finite(arena.int(0, budget)?));
        }
        if pn.degree() == pd.degree() {
            let ratio = pn.leading_coeff().div(&pd.leading_coeff(), budget)?;
            return Ok(LimitValue::Finite(arena.rat(ratio, budget)?));
        }
        let sign_ratio = pn.leading_coeff().div(&pd.leading_coeff(), budget)?;
        let mut positive = !sign_ratio.is_neg();
        if !is_pos_inf && !(pn.degree() - pd.degree()).is_multiple_of(2) {
            positive = !positive;
        }
        return Ok(if positive {
            LimitValue::PosInf
        } else {
            LimitValue::NegInf
        });
    }

    // Check P(x) * exp(c*x + d) / Q(x) (including negative-power exp moved to den)
    let mut num_non_exp = Vec::new();
    let mut den_non_exp = Vec::new();
    let mut exp_c_sum = ExactRat::zero();
    let mut found_exp = false;
    let num_fs = match arena.node(num).clone() {
        ExprNode::Mul(fs) => fs,
        _ => vec![num],
    };
    let den_fs = match arena.node(den).clone() {
        ExprNode::Mul(fs) => fs,
        _ => vec![den],
    };
    for f in num_fs {
        if let Some((c, _)) = extract_exp_linear_arg(arena, f, var, budget)? {
            exp_c_sum = exp_c_sum.add(&c, budget)?;
            found_exp = true;
        } else {
            num_non_exp.push(f);
        }
    }
    for f in den_fs {
        if let Some((c, _)) = extract_exp_linear_arg(arena, f, var, budget)? {
            exp_c_sum = exp_c_sum.sub(&c, budget)?;
            found_exp = true;
        } else {
            den_non_exp.push(f);
        }
    }
    if found_exp && !exp_c_sum.is_zero() {
        let p_n_e = if num_non_exp.is_empty() {
            arena.int(1, budget)?
        } else {
            arena.mul(num_non_exp, budget)?
        };
        let p_d_e = if den_non_exp.is_empty() {
            arena.int(1, budget)?
        } else {
            arena.mul(den_non_exp, budget)?
        };
        if let (Some(pn), Some(pd)) = (
            UniPoly::from_expr(arena, p_n_e, var, budget)?,
            UniPoly::from_expr(arena, p_d_e, var, budget)?,
        ) && !pd.is_zero()
        {
            let grows = (!exp_c_sum.is_neg()) == is_pos_inf;
            if !grows {
                return Ok(LimitValue::Finite(arena.int(0, budget)?));
            }
            if !pn.is_zero() {
                let sign_ratio = pn.leading_coeff().div(&pd.leading_coeff(), budget)?;
                let mut positive = !sign_ratio.is_neg();
                if !is_pos_inf && !(pn.degree().abs_diff(pd.degree())).is_multiple_of(2) {
                    positive = !positive;
                }
                return Ok(if positive {
                    LimitValue::PosInf
                } else {
                    LimitValue::NegInf
                });
            }
        }
    }

    // ln(c*x + d) / Q(x) or bounded sin/cos / Q(x) with deg(Q) >= 1
    if let Some(pd) = UniPoly::from_expr(arena, den, var, budget)?
        && pd.degree() >= 1
    {
        match arena.node(num).clone() {
            ExprNode::Unary(UnaryOp::Ln, inner) => {
                if let Some((c, _)) = extract_linear_rat_simple(arena, inner, var, budget)?
                    && !c.is_zero()
                {
                    let in_dom = (!c.is_neg()) == is_pos_inf;
                    if in_dom {
                        return Ok(LimitValue::Finite(arena.int(0, budget)?));
                    }
                }
            }
            ExprNode::Unary(UnaryOp::Sin | UnaryOp::Cos, _) => {
                return Ok(LimitValue::Finite(arena.int(0, budget)?));
            }
            _ => {}
        }
    }

    Ok(LimitValue::Indeterminate)
}

fn extract_linear_rat_simple(
    arena: &ExprArena,
    id: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<(ExactRat, ExactRat)>> {
    let Some(p) = UniPoly::from_expr(arena, id, var, budget)? else {
        return Ok(None);
    };
    if p.degree() != 1 {
        return Ok(None);
    }
    Ok(Some((p.coeffs[1].clone(), p.coeffs[0].clone())))
}

fn extract_exp_linear_arg(
    arena: &ExprArena,
    id: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<(ExactRat, ExactRat)>> {
    match arena.node(id) {
        ExprNode::Unary(UnaryOp::Exp, arg) => extract_linear_rat_simple(arena, *arg, var, budget),
        ExprNode::Pow(b, e) if matches!(arena.node(*b), ExprNode::Const(ConstKind::E)) => {
            extract_linear_rat_simple(arena, *e, var, budget)
        }
        _ => Ok(None),
    }
}

fn split_num_den(
    arena: &mut ExprArena,
    id: ExprId,
    budget: &mut Budget,
) -> QedxResult<(ExprId, ExprId)> {
    match arena.node(id).clone() {
        ExprNode::Pow(b, e) => {
            if let ExprNode::Rat(er) = arena.node(e).clone()
                && er.is_neg()
            {
                let pos_e = arena.rat(er.neg(budget)?, budget)?;
                return Ok((arena.int(1, budget)?, arena.pow(b, pos_e, budget)?));
            }
            Ok((id, arena.int(1, budget)?))
        }
        ExprNode::Mul(factors) => {
            let mut nums = Vec::new();
            let mut dens = Vec::new();
            for f in factors {
                if let ExprNode::Pow(b, e) = arena.node(f).clone()
                    && let ExprNode::Rat(er) = arena.node(e).clone()
                    && er.is_neg()
                {
                    let pos_e = arena.rat(er.neg(budget)?, budget)?;
                    dens.push(arena.pow(b, pos_e, budget)?);
                } else {
                    nums.push(f);
                }
            }
            Ok((arena.mul(nums, budget)?, arena.mul(dens, budget)?))
        }
        _ => Ok((id, arena.int(1, budget)?)),
    }
}

/// Exact Taylor polynomial `sum_{k=0}^order f^(k)(center) / k! * (x - center)^k`.
pub fn taylor_series(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    center: &ExactRat,
    order: u32,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let a_expr = arena.rat(center.clone(), budget)?;
    let x = arena.sym_var(var, budget)?;
    let dx = if center.is_zero() {
        x
    } else {
        arena.sub(x, a_expr, budget)?
    };

    let mut cur_deriv = expr;
    let mut terms = Vec::new();

    for k in 0..=order {
        let val_at_a = substitute(arena, cur_deriv, var, a_expr, budget)?;
        let val_simp = simplify_identities(arena, val_at_a, budget)?.final_expr;
        let is_zero = matches!(arena.node(val_simp), ExprNode::Rat(r) if r.is_zero());
        if !is_zero {
            let k_fact = factorial(k, budget)?;
            let inv_fact = ExactRat::new(crate::num::ExactInt::one(), k_fact, budget)?;
            let inv_fact_e = arena.rat(inv_fact, budget)?;
            let term = if k == 0 {
                val_simp
            } else {
                let k_e = arena.int(i64::from(k), budget)?;
                let dx_pow = arena.pow(dx, k_e, budget)?;
                arena.mul(vec![val_simp, inv_fact_e, dx_pow], budget)?
            };
            terms.push(term);
        }
        if k < order {
            cur_deriv = diff(arena, cur_deriv, var, budget)?;
        }
    }

    let sum = arena.add(terms, budget)?;
    Ok(simplify_identities(arena, sum, budget)?.final_expr)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CriticalPointKind {
    LocalMin,
    LocalMax,
    Saddle,
    Degenerate,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CriticalPoint2D {
    pub x: ExprId,
    pub y: ExprId,
    pub f_val: ExprId,
    pub hessian_det: ExprId,
    pub f_xx: ExprId,
    pub kind: CriticalPointKind,
}

/// Find and classify real critical points of `f(x, y)` via the 2D gradient and Hessian determinant test.
pub fn classify_critical_2d(
    arena: &mut ExprArena,
    expr: ExprId,
    x: SymId,
    y: SymId,
    budget: &mut Budget,
) -> QedxResult<Vec<CriticalPoint2D>> {
    let grad = gradient(arena, expr, &[x, y], budget)?;
    let hess = hessian(arena, expr, &[x, y], budget)?;
    let pairs = crate::solve::solve_system_2x2(arena, grad[0], grad[1], x, y, budget)?;

    let mut out = Vec::with_capacity(pairs.len());
    let two = arena.int(2, budget)?;
    let fxx_fyy = arena.mul(vec![hess[0][0], hess[1][1]], budget)?;
    let fxy_sq = arena.pow(hess[0][1], two, budget)?;
    let det_expr_raw = arena.sub(fxx_fyy, fxy_sq, budget)?;

    for (cx, cy) in pairs {
        let sub_val = {
            let s1 = substitute(arena, expr, x, cx, budget)?;
            let s2 = substitute(arena, s1, y, cy, budget)?;
            simplify_identities(arena, s2, budget)?.final_expr
        };
        let sub_fxx = {
            let s1 = substitute(arena, hess[0][0], x, cx, budget)?;
            let s2 = substitute(arena, s1, y, cy, budget)?;
            simplify_identities(arena, s2, budget)?.final_expr
        };
        let sub_det = {
            let s1 = substitute(arena, det_expr_raw, x, cx, budget)?;
            let s2 = substitute(arena, s1, y, cy, budget)?;
            simplify_identities(arena, s2, budget)?.final_expr
        };

        let kind = match (arena.node(sub_det), arena.node(sub_fxx)) {
            (ExprNode::Rat(ed), ExprNode::Rat(efxx)) => {
                if ed.is_neg() {
                    CriticalPointKind::Saddle
                } else if ed.is_zero() || efxx.is_zero() {
                    CriticalPointKind::Degenerate
                } else if !efxx.is_neg() {
                    CriticalPointKind::LocalMin
                } else {
                    CriticalPointKind::LocalMax
                }
            }
            _ => {
                let det_num = scalar_approx_at(arena, sub_det);
                let fxx_num = scalar_approx_at(arena, sub_fxx);
                match (det_num, fxx_num) {
                    (Some(d), Some(fxx)) if d > 1e-12 && fxx > 1e-12 => CriticalPointKind::LocalMin,
                    (Some(d), Some(fxx)) if d > 1e-12 && fxx < -1e-12 => CriticalPointKind::LocalMax,
                    (Some(d), _) if d < -1e-12 => CriticalPointKind::Saddle,
                    _ => CriticalPointKind::Degenerate,
                }
            }
        };

        out.push(CriticalPoint2D {
            x: cx,
            y: cy,
            f_val: sub_val,
            hessian_det: sub_det,
            f_xx: sub_fxx,
            kind,
        });
    }

    Ok(out)
}

fn scalar_approx_at(arena: &ExprArena, id: ExprId) -> Option<f64> {
    match arena.node(id) {
        ExprNode::Rat(r) => Some(r.to_f64_approx()),
        _ => crate::numeric::eval_expr_f64(arena, id, &[]),
    }
}
