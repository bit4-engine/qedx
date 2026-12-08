use alloc::vec;
use alloc::vec::Vec;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, SymId, UnaryOp};
use crate::budget::Budget;
use crate::combinatorics::factorial;
use crate::error::{QedxError, QedxResult};
use crate::identities::simplify_identities;
use crate::linalg::ExactMatrix;
use crate::num::ExactRat;
use crate::poly::{UniPoly, partial_fractions};
use crate::simplify::{expand_expr, simplify};

fn is_free(arena: &ExprArena, id: ExprId, var: SymId) -> bool {
    !arena.free_vars(id).contains(&var)
}

/// Extract linear coefficient `(a, b)` if `expr = a*t + b` (free of `t` inside `a, b`).
fn extract_affine_in(
    arena: &mut ExprArena,
    expr: ExprId,
    t: SymId,
    budget: &mut Budget,
) -> Option<(ExactRat, ExactRat)> {
    let e = simplify_identities(arena, expr, budget).ok()?.final_expr;
    match arena.node(e) {
        ExprNode::Rat(r) => Some((ExactRat::zero(), r.clone())),
        ExprNode::Var(v) if *v == t => Some((ExactRat::one(), ExactRat::zero())),
        ExprNode::Unary(UnaryOp::Neg, inner) => {
            let (a, b) = extract_affine_in(arena, *inner, t, budget)?;
            Some((a.neg(budget).ok()?, b.neg(budget).ok()?))
        }
        ExprNode::Add(terms) => {
            let mut a_tot = ExactRat::zero();
            let mut b_tot = ExactRat::zero();
            for term in terms.clone() {
                let (a, b) = extract_affine_in(arena, term, t, budget)?;
                a_tot = a_tot.add(&a, budget).ok()?;
                b_tot = b_tot.add(&b, budget).ok()?;
            }
            Some((a_tot, b_tot))
        }
        ExprNode::Mul(factors) => {
            let mut scalar = ExactRat::one();
            let mut saw_t = false;
            for f in factors.clone() {
                if let ExprNode::Rat(r) = arena.node(f) {
                    scalar = scalar.mul(r, budget).ok()?;
                } else if let ExprNode::Var(v) = arena.node(f)
                    && *v == t
                    && !saw_t
                {
                    saw_t = true;
                } else {
                    return None;
                }
            }
            if saw_t {
                Some((scalar, ExactRat::zero()))
            } else {
                Some((ExactRat::zero(), scalar))
            }
        }
        _ => None,
    }
}

/// Extract `(a, pow_n)` from `(exp(a*t)) * t^n`, `t^n`, `exp(a*t)`, or trig/hyperbolic damped forms.
fn laplace_base_term(
    arena: &mut ExprArena,
    expr: ExprId,
    t: SymId,
    s: SymId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    if is_free(arena, expr, t) {
        let vs = arena.sym_var(s, budget)?;
        return arena.div(expr, vs, budget);
    }

    match arena.node(expr).clone() {
        ExprNode::Var(v) if v == t => {
            // L{t} = 1 / s^2
            let vs = arena.sym_var(s, budget)?;
            let two = arena.int(2, budget)?;
            let s2 = arena.pow(vs, two, budget)?;
            let one = arena.int(1, budget)?;
            arena.div(one, s2, budget)
        }
        ExprNode::Pow(base, exp) => {
            if arena.node(base) == &ExprNode::Var(t)
                && let ExprNode::Rat(r) = arena.node(exp)
                && r.is_int()
                && !r.is_neg()
                && let Some(n) = r.num().to_u32()
                && n <= 12
            {
                let fact = ExactRat::from_int(factorial(n, budget)?);
                let num = arena.rat(fact, budget)?;
                let vs = arena.sym_var(s, budget)?;
                let p = arena.int(i64::from(n) + 1, budget)?;
                let den = arena.pow(vs, p, budget)?;
                return arena.div(num, den, budget);
            }
            if arena.node(base) == &ExprNode::Const(ConstKind::E) {
                return laplace_exp_factor(arena, exp, 0, t, s, budget);
            }
            Err(QedxError::DomainError("unsupported power in Laplace transform"))
        }
        ExprNode::Unary(UnaryOp::Exp, arg) => laplace_exp_factor(arena, arg, 0, t, s, budget),
        ExprNode::Unary(op @ (UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Sinh | UnaryOp::Cosh), arg) => {
            laplace_trig_shifted(arena, op, arg, ExactRat::zero(), t, s, budget)
        }
        ExprNode::Mul(factors) => {
            let mut const_factors = Vec::new();
            let mut t_pow = 0u32;
            let mut exp_shift = ExactRat::zero();
            let mut trig: Option<(UnaryOp, ExprId)> = None;

            for f in factors {
                if is_free(arena, f, t) {
                    const_factors.push(f);
                } else if arena.node(f) == &ExprNode::Var(t) {
                    t_pow += 1;
                } else if let ExprNode::Pow(b, e) = arena.node(f).clone()
                    && arena.node(b) == &ExprNode::Var(t)
                    && let ExprNode::Rat(r) = arena.node(e)
                    && r.is_int()
                    && !r.is_neg()
                    && let Some(n) = r.num().to_u32()
                {
                    t_pow += n;
                } else if let ExprNode::Pow(b, e) = arena.node(f).clone()
                    && arena.node(b) == &ExprNode::Const(ConstKind::E)
                    && let Some((a, _)) = extract_affine_in(arena, e, t, budget)
                {
                    exp_shift = exp_shift.add(&a, budget)?;
                } else if let ExprNode::Unary(UnaryOp::Exp, arg) = arena.node(f).clone()
                    && let Some((a, _)) = extract_affine_in(arena, arg, t, budget)
                {
                    exp_shift = exp_shift.add(&a, budget)?;
                } else if let ExprNode::Unary(
                    op @ (UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Sinh | UnaryOp::Cosh),
                    arg,
                ) = arena.node(f).clone()
                    && trig.is_none()
                {
                    trig = Some((op, arg));
                } else {
                    return Err(QedxError::DomainError(
                        "unsupported product factor in Laplace transform",
                    ));
                }
            }

            let base_transform = if let Some((op, arg)) = trig {
                if t_pow > 0 {
                    return Err(QedxError::DomainError(
                        "t^n * trig Laplace requires specialized differentiation rule",
                    ));
                }
                laplace_trig_shifted(arena, op, arg, exp_shift, t, s, budget)?
            } else {
                let fact = ExactRat::from_int(factorial(t_pow.min(12), budget)?);
                let num = arena.rat(fact, budget)?;
                let vs = arena.sym_var(s, budget)?;
                let a_id = arena.rat(exp_shift, budget)?;
                let s_minus_a = arena.sub(vs, a_id, budget)?;
                let p = arena.int(i64::from(t_pow) + 1, budget)?;
                let den = arena.pow(s_minus_a, p, budget)?;
                arena.div(num, den, budget)?
            };

            if const_factors.is_empty() {
                Ok(base_transform)
            } else {
                let mut all = const_factors;
                all.push(base_transform);
                arena.mul(all, budget)
            }
        }
        _ => Err(QedxError::DomainError("unsupported expression in Laplace transform")),
    }
}

fn laplace_exp_factor(
    arena: &mut ExprArena,
    arg: ExprId,
    t_pow: u32,
    t: SymId,
    s: SymId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let Some((a, b)) = extract_affine_in(arena, arg, t, budget) else {
        return Err(QedxError::DomainError("exponential argument must be affine in t"));
    };
    let fact = ExactRat::from_int(factorial(t_pow.min(12), budget)?);
    let num = if b.is_zero() {
        arena.rat(fact, budget)?
    } else {
        let f_id = arena.rat(fact, budget)?;
        let b_id = arena.rat(b, budget)?;
        let eb = arena.unary(UnaryOp::Exp, b_id, budget)?;
        arena.mul(vec![f_id, eb], budget)?
    };
    let vs = arena.sym_var(s, budget)?;
    let a_id = arena.rat(a, budget)?;
    let s_minus_a = arena.sub(vs, a_id, budget)?;
    let p = arena.int(i64::from(t_pow) + 1, budget)?;
    let den = arena.pow(s_minus_a, p, budget)?;
    arena.div(num, den, budget)
}

fn laplace_trig_shifted(
    arena: &mut ExprArena,
    op: UnaryOp,
    arg: ExprId,
    shift_a: ExactRat,
    t: SymId,
    s: SymId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let Some((w, b)) = extract_affine_in(arena, arg, t, budget) else {
        return Err(QedxError::DomainError("trig argument must be linear w*t"));
    };
    if !b.is_zero() {
        return Err(QedxError::DomainError("phase-shifted trig not supported in direct Laplace"));
    }
    let vs = arena.sym_var(s, budget)?;
    let a_id = arena.rat(shift_a, budget)?;
    let shifted_s = arena.sub(vs, a_id, budget)?;
    let two = arena.int(2, budget)?;
    let s2 = arena.pow(shifted_s, two, budget)?;
    let w_sq = w.mul(&w, budget)?;
    let w2_id = arena.rat(w_sq, budget)?;
    let w_id = arena.rat(w, budget)?;

    let (num, den) = match op {
        UnaryOp::Sin => (w_id, arena.add(vec![s2, w2_id], budget)?),
        UnaryOp::Cos => (shifted_s, arena.add(vec![s2, w2_id], budget)?),
        UnaryOp::Sinh => (w_id, arena.sub(s2, w2_id, budget)?),
        UnaryOp::Cosh => (shifted_s, arena.sub(s2, w2_id, budget)?),
        _ => return Err(QedxError::DomainError("unsupported trig/hyperbolic op")),
    };
    arena.div(num, den, budget)
}

/// Exact symbolic unidirectional Laplace transform `L{f(t)}(s)` for piecewise-smooth exponential-order terms.
pub fn laplace_transform(
    arena: &mut ExprArena,
    expr: ExprId,
    t: SymId,
    s: SymId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let e_simp = simplify_identities(arena, expr, budget)?.final_expr;
    let e = expand_expr(arena, e_simp, budget)?;
    let out = match arena.node(e).clone() {
        ExprNode::Add(terms) => {
            let mut sum = Vec::with_capacity(terms.len());
            for term in terms {
                sum.push(laplace_transform(arena, term, t, s, budget)?);
            }
            arena.add(sum, budget)?
        }
        ExprNode::Unary(UnaryOp::Neg, inner) => {
            let li = laplace_transform(arena, inner, t, s, budget)?;
            arena.neg(li, budget)?
        }
        _ => laplace_base_term(arena, e, t, s, budget)?,
    };
    Ok(simplify_identities(arena, out, budget)?.final_expr)
}

/// Extract numerator and denominator univariate polynomials `P(s) / Q(s)` from a rational `ExprId`.
pub(crate) fn extract_rat_polys(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<(UniPoly, UniPoly)> {
    let e = simplify_identities(arena, expr, budget)?.final_expr;
    if let Some(p) = UniPoly::from_expr(arena, e, var, budget)? {
        return Ok((p, UniPoly::constant(ExactRat::one())));
    }
    match arena.node(e).clone() {
        ExprNode::Unary(UnaryOp::Neg, inner) => {
            let (n, d) = extract_rat_polys(arena, inner, var, budget)?;
            let neg_n = n.scale(&ExactRat::from_i32(-1), budget)?;
            Ok((neg_n, d))
        }
        ExprNode::Add(terms) => {
            let mut acc_n = UniPoly::zero();
            let mut acc_d = UniPoly::constant(ExactRat::one());
            for term in terms {
                let (tn, td) = extract_rat_polys(arena, term, var, budget)?;
                let left = acc_n.mul(&td, budget)?;
                let right = tn.mul(&acc_d, budget)?;
                acc_n = left.add(&right, budget)?;
                acc_d = acc_d.mul(&td, budget)?;
            }
            Ok((acc_n, acc_d))
        }
        ExprNode::Mul(factors) => {
            let mut acc_n = UniPoly::constant(ExactRat::one());
            let mut acc_d = UniPoly::constant(ExactRat::one());
            for f in factors {
                let (fn_, fd) = extract_rat_polys(arena, f, var, budget)?;
                acc_n = acc_n.mul(&fn_, budget)?;
                acc_d = acc_d.mul(&fd, budget)?;
            }
            Ok((acc_n, acc_d))
        }
        ExprNode::Pow(base, exp) => {
            if let ExprNode::Rat(r) = arena.node(exp)
                && r.is_int()
                && let Some(ei) = r.num().to_i32()
            {
                let (bn, bd) = extract_rat_polys(arena, base, var, budget)?;
                if ei == 0 {
                    return Ok((UniPoly::constant(ExactRat::one()), UniPoly::constant(ExactRat::one())));
                }
                if ei > 0 {
                    let e_u32 = ei as u32;
                    return Ok((bn.pow_u32(e_u32, budget)?, bd.pow_u32(e_u32, budget)?));
                }
                let e_u32 = ei.unsigned_abs();
                if bn.is_zero() {
                    return Err(QedxError::DivisionByZero);
                }
                return Ok((bd.pow_u32(e_u32, budget)?, bn.pow_u32(e_u32, budget)?));
            }
            Err(QedxError::DomainError("expected integer power in rational function"))
        }
        _ => Err(QedxError::DomainError("expected rational expression")),
    }
}

/// Exact inverse Laplace transform `L^{-1}{F(s)}(t)` for strictly proper rational `F(s)`
/// with real poles and irreducible quadratic denominator factors (`(s - a)^2 + w^2`).
pub fn inv_laplace_transform(
    arena: &mut ExprArena,
    expr: ExprId,
    s: SymId,
    t: SymId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let (numer, denom) = extract_rat_polys(arena, expr, s, budget)?;
    let (quot, terms) = partial_fractions(&numer, &denom, budget)?;
    if !quot.is_zero() {
        return Err(QedxError::DomainError(
            "inverse Laplace requires strictly proper rational function (deg numer < deg denom)",
        ));
    }
    if terms.is_empty() {
        return arena.int(0, budget);
    }

    let vt = arena.sym_var(t, budget)?;
    let mut sum_terms = Vec::with_capacity(terms.len());
    for term in terms {
        let d_deg = term.denom.degree();
        if d_deg == 1 {
            // denom is monic `(s - a)` -> coeffs `[ -a, 1 ]`
            let a = term.denom.coeffs[0].neg(budget)?;
            let coeff = term
                .numer
                .coeffs
                .first()
                .cloned()
                .unwrap_or_else(ExactRat::zero);
            if coeff.is_zero() {
                continue;
            }
            let k_minus_1 = term.power.saturating_sub(1);
            let fact = ExactRat::from_int(factorial(k_minus_1, budget)?);
            let scale = coeff.div(&fact, budget)?;
            let mut prod = vec![arena.rat(scale, budget)?];
            if k_minus_1 == 1 {
                prod.push(vt);
            } else if k_minus_1 > 1 {
                let p_id = arena.int(i64::from(k_minus_1), budget)?;
                prod.push(arena.pow(vt, p_id, budget)?);
            }
            if !a.is_zero() {
                let a_id = arena.rat(a, budget)?;
                let at = arena.mul(vec![a_id, vt], budget)?;
                prod.push(arena.unary(UnaryOp::Exp, at, budget)?);
            }
            sum_terms.push(arena.mul(prod, budget)?);
        } else if d_deg == 2 && term.power == 1 {
            // denom = s^2 + p*s + q = (s + p/2)^2 + w^2, numer = b1*s + b0
            let q = term.denom.coeffs[0].clone();
            let p = term.denom.coeffs[1].clone();
            let b0 = term
                .numer
                .coeffs
                .first()
                .cloned()
                .unwrap_or_else(ExactRat::zero);
            let b1 = term
                .numer
                .coeffs
                .get(1)
                .cloned()
                .unwrap_or_else(ExactRat::zero);
            let half = ExactRat::Small(1, 2);
            let alpha = p.neg(budget)?.mul(&half, budget)?; // -p/2
            let w_sq = q.sub(&alpha.mul(&alpha, budget)?, budget)?;
            if w_sq.is_neg() || w_sq.is_zero() {
                return Err(QedxError::DomainError(
                    "quadratic factor discriminant not strictly negative in inv_laplace",
                ));
            }
            let w_expr = exact_sqrt_expr(arena, &w_sq, budget)?;
            let wt = arena.mul(vec![w_expr, vt], budget)?;
            let mut trig_parts = Vec::new();
            if !b1.is_zero() {
                let b1_id = arena.rat(b1.clone(), budget)?;
                let c = arena.unary(UnaryOp::Cos, wt, budget)?;
                trig_parts.push(arena.mul(vec![b1_id, c], budget)?);
            }
            let rem_const = b0.add(&b1.mul(&alpha, budget)?, budget)?;
            if !rem_const.is_zero() {
                let rc_id = arena.rat(rem_const, budget)?;
                let sin_c = arena.div(rc_id, w_expr, budget)?;
                let s_wt = arena.unary(UnaryOp::Sin, wt, budget)?;
                trig_parts.push(arena.mul(vec![sin_c, s_wt], budget)?);
            }
            let inner = arena.add(trig_parts, budget)?;
            if alpha.is_zero() {
                sum_terms.push(inner);
            } else {
                let a_id = arena.rat(alpha, budget)?;
                let at = arena.mul(vec![a_id, vt], budget)?;
                let exp_term = arena.unary(UnaryOp::Exp, at, budget)?;
                sum_terms.push(arena.mul(vec![exp_term, inner], budget)?);
            }
        } else {
            return Err(QedxError::DomainError(
                "repeated higher-degree irreducible poles unsupported in inv_laplace",
            ));
        }
    }

    let raw = arena.add(sum_terms, budget)?;
    Ok(simplify_identities(arena, raw, budget)?.final_expr)
}

fn exact_sqrt_expr(
    arena: &mut ExprArena,
    val: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let val_id = arena.rat(val.clone(), budget)?;
    let sq = arena.unary(UnaryOp::Sqrt, val_id, budget)?;
    Ok(simplify(arena, sq, budget)?.final_expr)
}

/// Exact symbolic 2×2 matrix exponential `exp(A*t)` via characteristic polynomial & Putzer/Sylvester formula.
/// Works uniformly for distinct real, repeated Jordan-block, and complex conjugate eigenvalues.
pub fn matrix_exp_2x2(
    arena: &mut ExprArena,
    a: &ExactMatrix,
    t: SymId,
    budget: &mut Budget,
) -> QedxResult<[[ExprId; 2]; 2]> {
    if a.rows != 2 || a.cols != 2 {
        return Err(QedxError::InvalidExpression("matrix_exp_2x2 requires a 2x2 matrix"));
    }
    let a00 = a.get(0, 0).clone();
    let a01 = a.get(0, 1).clone();
    let a10 = a.get(1, 0).clone();
    let a11 = a.get(1, 1).clone();

    let tr = a00.add(&a11, budget)?;
    let det = a00.mul(&a11, budget)?.sub(&a01.mul(&a10, budget)?, budget)?;
    let four = ExactRat::from_i64(4);
    let disc = tr.mul(&tr, budget)?.sub(&four.mul(&det, budget)?, budget)?;
    let half = ExactRat::Small(1, 2);
    let vt = arena.sym_var(t, budget)?;

    let mut out = [[arena.int(0, budget)?; 2]; 2];
    if disc.is_zero() {
        // Repeated eigenvalue λ = tr / 2: exp(At) = e^{λt} * (I + (A - λI) t)
        let lam = tr.mul(&half, budget)?;
        let lam_id = arena.rat(lam.clone(), budget)?;
        let lt = arena.mul(vec![lam_id, vt], budget)?;
        let exp_lt = arena.unary(UnaryOp::Exp, lt, budget)?;
        let entries = [
            [a00.sub(&lam, budget)?, a01],
            [a10, a11.sub(&lam, budget)?],
        ];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let c_id = arena.rat(entries[i][j].clone(), budget)?;
                let ct = arena.mul(vec![c_id, vt], budget)?;
                let factor = if i == j {
                    let one = arena.int(1, budget)?;
                    arena.add(vec![one, ct], budget)?
                } else {
                    ct
                };
                let full = arena.mul(vec![exp_lt, factor], budget)?;
                *cell = simplify_identities(arena, full, budget)?.final_expr;
            }
        }
        return Ok(out);
    }

    if !disc.is_neg() {
        // Distinct real eigenvalues λ1, λ2 = (tr ± √disc) / 2
        let tr_id = arena.rat(tr.clone(), budget)?;
        let half_id = arena.rat(half, budget)?;
        let sqrt_d = exact_sqrt_expr(arena, &disc, budget)?;
        let l1_num = arena.add(vec![tr_id, sqrt_d], budget)?;
        let l2_num = arena.sub(tr_id, sqrt_d, budget)?;
        let l1 = arena.mul(vec![half_id, l1_num], budget)?;
        let l2 = arena.mul(vec![half_id, l2_num], budget)?;
        let l1_t = arena.mul(vec![l1, vt], budget)?;
        let l2_t = arena.mul(vec![l2, vt], budget)?;
        let e1 = arena.unary(UnaryOp::Exp, l1_t, budget)?;
        let e2 = arena.unary(UnaryOp::Exp, l2_t, budget)?;
        let diff_e = arena.sub(e1, e2, budget)?;
        let q = arena.div(diff_e, sqrt_d, budget)?; // (e^{λ1 t} - e^{λ2 t}) / (λ1 - λ2)

        for (i, row) in out.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let aij = arena.rat(a.get(i, j).clone(), budget)?;
                let entry = if i == j {
                    // q * (a_ii - l2) + e2
                    let diff_diag = arena.sub(aij, l2, budget)?;
                    let prod = arena.mul(vec![q, diff_diag], budget)?;
                    arena.add(vec![prod, e2], budget)?
                } else {
                    arena.mul(vec![q, aij], budget)?
                };
                *cell = simplify_identities(arena, entry, budget)?.final_expr;
            }
        }
        return Ok(out);
    }

    // Complex conjugate eigenvalues α ± iβ, α = tr/2, β = sqrt(-disc)/2
    let alpha = tr.mul(&half, budget)?;
    let neg_disc = disc.neg(budget)?;
    let sqrt_nd = exact_sqrt_expr(arena, &neg_disc, budget)?;
    let half_id = arena.rat(half, budget)?;
    let beta = arena.mul(vec![half_id, sqrt_nd], budget)?;
    let bt = arena.mul(vec![beta, vt], budget)?;
    let cos_bt = arena.unary(UnaryOp::Cos, bt, budget)?;
    let sin_bt = arena.unary(UnaryOp::Sin, bt, budget)?;
    let sin_over_b = arena.div(sin_bt, beta, budget)?;
    let exp_at = if alpha.is_zero() {
        None
    } else {
        let a_id = arena.rat(alpha.clone(), budget)?;
        let at = arena.mul(vec![a_id, vt], budget)?;
        Some(arena.unary(UnaryOp::Exp, at, budget)?)
    };

    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let entry = if i == j {
                let shift = a.get(i, j).sub(&alpha, budget)?;
                let s_id = arena.rat(shift, budget)?;
                let second = arena.mul(vec![s_id, sin_over_b], budget)?;
                arena.add(vec![cos_bt, second], budget)?
            } else {
                let aij = arena.rat(a.get(i, j).clone(), budget)?;
                arena.mul(vec![aij, sin_over_b], budget)?
            };
            let full = match exp_at {
                Some(ea) => arena.mul(vec![ea, entry], budget)?,
                None => entry,
            };
            *cell = simplify_identities(arena, full, budget)?.final_expr;
        }
    }
    Ok(out)
}

/// Solve `x'(t) = A x(t)`, `x(0) = x0` for a 2×2 rational system via exact `exp(At) * x0`.
pub fn solve_ode_system_2x2(
    arena: &mut ExprArena,
    a: &ExactMatrix,
    x0: &[ExactRat; 2],
    t: SymId,
    budget: &mut Budget,
) -> QedxResult<[ExprId; 2]> {
    let e = matrix_exp_2x2(arena, a, t, budget)?;
    let c0 = arena.rat(x0[0].clone(), budget)?;
    let c1 = arena.rat(x0[1].clone(), budget)?;
    let mut res = [c0; 2];
    for (i, row) in e.iter().enumerate() {
        let t0 = arena.mul(vec![row[0], c0], budget)?;
        let t1 = arena.mul(vec![row[1], c1], budget)?;
        let sum = arena.add(vec![t0, t1], budget)?;
        res[i] = simplify_identities(arena, sum, budget)?.final_expr;
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedx_core_equiv_check::*;

    mod qedx_core_equiv_check {
        use crate::ast::{ExprArena, ExprId, SymId};
        use crate::budget::Budget;
        use crate::calculus::{diff, substitute};
        use crate::identities::simplify_identities;

        pub fn expr_zero_diff(
            arena: &mut ExprArena,
            a: ExprId,
            b: ExprId,
            budget: &mut Budget,
        ) -> bool {
            let sub = arena.sub(a, b, budget).unwrap();
            let simp = simplify_identities(arena, sub, budget).unwrap().final_expr;
            matches!(arena.node(simp), crate::ast::ExprNode::Rat(r) if r.is_zero())
        }

        pub fn eval_rat_at(
            arena: &mut ExprArena,
            expr: ExprId,
            var: SymId,
            v: i64,
            budget: &mut Budget,
        ) -> i64 {
            let vid = arena.int(v, budget).unwrap();
            let s = substitute(arena, expr, var, vid, budget).unwrap();
            let _ = diff(arena, expr, var, budget);
            let simp = simplify_identities(arena, s, budget).unwrap().final_expr;
            match arena.node(simp) {
                crate::ast::ExprNode::Rat(r) => r.num().to_i64().unwrap_or(999),
                _ => 999,
            }
        }
    }

    #[test]
    fn laplace_and_inverse_laplace_roundtrip() {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();
        let t = arena.intern_sym("t");
        let s = arena.intern_sym("s");
        let vt = arena.sym_var(t, &mut budget).unwrap();
        let three = arena.int(3, &mut budget).unwrap();
        let t3 = arena.mul(vec![three, vt], &mut budget).unwrap();
        let sin_3t = arena.unary(UnaryOp::Sin, t3, &mut budget).unwrap();

        let lap = laplace_transform(&mut arena, sin_3t, t, s, &mut budget).unwrap();
        // Expect 3 / (s^2 + 9)
        let vs = arena.sym_var(s, &mut budget).unwrap();
        let two = arena.int(2, &mut budget).unwrap();
        let s2 = arena.pow(vs, two, &mut budget).unwrap();
        let nine = arena.int(9, &mut budget).unwrap();
        let denom = arena.add(vec![s2, nine], &mut budget).unwrap();
        let expected = arena.div(three, denom, &mut budget).unwrap();
        assert!(expr_zero_diff(&mut arena, lap, expected, &mut budget));

        let inv = inv_laplace_transform(&mut arena, expected, s, t, &mut budget).unwrap();
        assert!(expr_zero_diff(&mut arena, inv, sin_3t, &mut budget));

        // Damped quadratic: L^{-1}{(2s + 5)/(s^2 + 4s + 13)} = exp(-2t)*(2*cos(3t) + (1/3)*sin(3t))
        let s_id = arena.sym_var(s, &mut budget).unwrap();
        let t_id = arena.sym_var(t, &mut budget).unwrap();
        let c2 = arena.int(2, &mut budget).unwrap();
        let c5 = arena.int(5, &mut budget).unwrap();
        let c4 = arena.int(4, &mut budget).unwrap();
        let c13 = arena.int(13, &mut budget).unwrap();
        let two_s = arena.mul(vec![c2, s_id], &mut budget).unwrap();
        let num_d = arena.add(vec![two_s, c5], &mut budget).unwrap();
        let s2_d = arena.pow(s_id, c2, &mut budget).unwrap();
        let four_s = arena.mul(vec![c4, s_id], &mut budget).unwrap();
        let den_d = arena.add(vec![s2_d, four_s, c13], &mut budget).unwrap();
        let frac_d = arena.div(num_d, den_d, &mut budget).unwrap();
        let inv_d = inv_laplace_transform(&mut arena, frac_d, s, t, &mut budget).unwrap();
        let round_lap = laplace_transform(&mut arena, inv_d, t, s, &mut budget).unwrap();
        let diff_rat = arena.sub(round_lap, frac_d, &mut budget).unwrap();
        let (dn, _) = extract_rat_polys(&mut arena, diff_rat, s, &mut budget).unwrap();
        assert!(dn.is_zero(), "expected Laplace roundtrip zero diff, got {dn:?}");
        let _ = t_id;
    }

    #[test]
    fn matrix_exp_harmonic_rotation_and_repeated_jordan() {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();
        let t = arena.intern_sym("t");
        // A = [[0, 1], [-1, 0]] -> exp(At) = [[cos t, sin t], [-sin t, cos t]]
        let rot = ExactMatrix::new(
            2,
            2,
            vec![
                ExactRat::zero(),
                ExactRat::one(),
                ExactRat::from_i64(-1),
                ExactRat::zero(),
            ],
        )
        .unwrap();
        let sol = solve_ode_system_2x2(
            &mut arena,
            &rot,
            &[ExactRat::one(), ExactRat::zero()],
            t,
            &mut budget,
        )
        .unwrap();
        let vt = arena.sym_var(t, &mut budget).unwrap();
        let cos_t = arena.unary(UnaryOp::Cos, vt, &mut budget).unwrap();
        assert!(expr_zero_diff(&mut arena, sol[0], cos_t, &mut budget));

        // Jordan block [[2, 1], [0, 2]] -> at t=0 gives x(0) = x0
        let jord = ExactMatrix::new(
            2,
            2,
            vec![
                ExactRat::from_i64(2),
                ExactRat::one(),
                ExactRat::zero(),
                ExactRat::from_i64(2),
            ],
        )
        .unwrap();
        let j_sol = solve_ode_system_2x2(
            &mut arena,
            &jord,
            &[ExactRat::from_i64(3), ExactRat::from_i64(5)],
            t,
            &mut budget,
        )
        .unwrap();
        assert_eq!(eval_rat_at(&mut arena, j_sol[0], t, 0, &mut budget), 3);
        assert_eq!(eval_rat_at(&mut arena, j_sol[1], t, 0, &mut budget), 5);
    }
}
