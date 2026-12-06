use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, SymId, UnaryOp};
use crate::budget::Budget;
use crate::combinatorics::factorial;
use crate::error::{QedxError, QedxResult};
use crate::identities::simplify_identities;
use crate::num::ExactRat;
use crate::poly::UniPoly;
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
    PosInf,
    NegInf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LimitValue {
    Finite(ExprId),
    PosInf,
    NegInf,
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
                UnaryOp::Ln => arena.div(du, u, budget),
                UnaryOp::Exp => arena.mul(vec![expr, du], budget),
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

pub fn definite_integral(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    lower: ExprId,
    upper: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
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

    if let Some(mut res) = try_u_substitution(arena, var_part, var, budget)? {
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
        "no elementary antiderivative found in v0.3",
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
        ExprNode::Unary(UnaryOp::Ln, u) if u == x => {
            // int ln(x) dx = x*ln(x) - x
            let prod = arena.mul(vec![x, expr], budget)?;
            let res = arena.sub(prod, x, budget)?;
            Ok(Some(IntegralResult {
                antiderivative: res,
                method: "by_parts",
                steps: vec![String::from("by parts (u=ln(x), dv=dx) -> x*ln(x) - x")],
            }))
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

/// Compute symbolic limit of `expr` as `var -> point`, supporting polynomial cancellation
/// and L'Hôpital's rule for `0/0` indeterminate forms.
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
                if matches!(point, LimitPoint::NegInf) && !(pn.degree() - pd.degree()).is_multiple_of(2)
                {
                    positive = !positive;
                }
                return Ok(if positive {
                    LimitValue::PosInf
                } else {
                    LimitValue::NegInf
                });
            }
            Ok(LimitValue::Indeterminate)
        }
        LimitPoint::Finite(a) => {
            let a_expr = arena.rat(a.clone(), budget)?;
            if let Ok(sub) = substitute(arena, simp, var, a_expr, budget)
                && let Ok(g) = simplify_identities(arena, sub, budget)
            {
                return Ok(LimitValue::Finite(g.final_expr));
            }

            let (mut num, mut den) = split_num_den(arena, simp, budget)?;

            // Stage 1: Exact rational polynomial factor cancellation for (x - a)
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
            }

            // Stage 2: L'Hôpital's rule up to 4 times for 0/0
            for _ in 0..4 {
                let n_sub = substitute(arena, num, var, a_expr, budget)
                    .and_then(|e| simplify_identities(arena, e, budget).map(|g| g.final_expr));
                let d_sub = substitute(arena, den, var, a_expr, budget)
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

                num = diff(arena, num, var, budget)?;
                den = diff(arena, den, var, budget)?;
            }

            Ok(LimitValue::Indeterminate)
        }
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
