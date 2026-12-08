use alloc::vec;
use alloc::vec::Vec;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, SymId, UnaryOp};
use crate::budget::Budget;
use crate::calculus::{LimitPoint, LimitValue, diff_n, limit, substitute, taylor_series};
use crate::combinatorics::factorial;
use crate::error::{QedxError, QedxResult};
use crate::identities::simplify_identities;
use crate::num::ExactRat;
use crate::poly::{UniPoly, partial_fractions};
use crate::simplify::simplify;
use crate::transforms::extract_rat_polys;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoleInfo {
    pub z0: ExprId,
    pub order: u32,
    pub residue: ExprId,
}

/// Exact Cauchy residue `Res_{z = z0} f(z)` for meromorphic functions with finite poles
/// (rational functions via partial fractions / pole order, or Taylor/Laurent series around `z0`).
pub fn residue_at_pole(
    arena: &mut ExprArena,
    expr: ExprId,
    z: SymId,
    z0: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let z0_s = simplify_identities(arena, z0, budget)?.final_expr;

    // Path 1: Try exact rational poles P(z)/Q(z) when z0 is rational
    if let ExprNode::Rat(z0_rat) = arena.node(z0_s).clone()
        && let Ok((numer, denom)) = extract_rat_polys(arena, expr, z, budget)
    {
        return residue_rational_at(arena, &numer, &denom, &z0_rat, z, budget);
    }

    // Path 1b: Try exact Gaussian rational complex poles z0 = a + b*i for P(z)/Q(z)
    if let Some((re0, im0)) = extract_gaussian_rat(arena, z0_s, budget)
        && let Ok((numer, denom)) = extract_rat_polys(arena, expr, z, budget)
    {
        return residue_gaussian_at(arena, &numer, &denom, (re0, im0), budget);
    }

    // Path 2: For z0 == 0, check Laurent expansion via shifted Maclaurin series `taylor_series(z^m * f(z), 0)`
    if matches!(arena.node(z0_s), ExprNode::Rat(r) if r.is_zero()) {
        let vz = arena.sym_var(z, budget)?;
        for m in 1u32..=6 {
            let m_id = arena.int(i64::from(m), budget)?;
            let zm = arena.pow(vz, m_id, budget)?;
            let g = arena.mul(vec![zm, expr], budget)?;
            let g_simp = simplify_identities(arena, g, budget)?.final_expr;
            if let Ok(series) = taylor_series(arena, g_simp, z, &ExactRat::zero(), m - 1, budget) {
                let d = diff_n(arena, series, z, m - 1, budget)?;
                let zero_id = arena.int(0, budget)?;
                let val_at_0 = substitute(arena, d, z, zero_id, budget)?;
                let val_s = simplify_identities(arena, val_at_0, budget)?.final_expr;
                if !contains_undefined(arena, val_s) {
                    let fact = ExactRat::from_int(factorial(m - 1, budget)?);
                    let f_id = arena.rat(fact, budget)?;
                    let res = arena.div(val_s, f_id, budget)?;
                    return Ok(simplify_identities(arena, res, budget)?.final_expr);
                }
            }
        }
    }

    // Path 3: General symbolic `(1/(m-1)!) lim_{z -> z0} d^(m-1)/dz^(m-1) [(z - z0)^m * f(z)]`
    let ExprNode::Rat(z0_rat) = arena.node(z0_s).clone() else {
        return Err(QedxError::DomainError(
            "general non-rational symbolic pole requires explicit partial fractions",
        ));
    };
    let vz = arena.sym_var(z, budget)?;
    let z_minus_z0 = arena.sub(vz, z0_s, budget)?;
    for m in 1u32..=4 {
        let m_id = arena.int(i64::from(m), budget)?;
        let factor = arena.pow(z_minus_z0, m_id, budget)?;
        let g = arena.mul(vec![factor, expr], budget)?;
        let d = diff_n(arena, g, z, m - 1, budget)?;
        if let Ok(LimitValue::Finite(lim_val)) = limit(arena, d, z, LimitPoint::Finite(z0_rat.clone()), budget) {
            let fact = ExactRat::from_int(factorial(m - 1, budget)?);
            let f_id = arena.rat(fact, budget)?;
            let res = arena.div(lim_val, f_id, budget)?;
            return Ok(simplify_identities(arena, res, budget)?.final_expr);
        }
    }

    Err(QedxError::DomainError("could not resolve pole order / residue at z0"))
}

fn contains_undefined(arena: &ExprArena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => false,
        ExprNode::Unary(UnaryOp::Ln, arg) => {
            matches!(arena.node(*arg), ExprNode::Rat(r) if r.is_zero() || r.is_neg())
                || contains_undefined(arena, *arg)
        }
        ExprNode::Unary(_, inner) => contains_undefined(arena, *inner),
        ExprNode::Pow(b, e) => {
            (matches!(arena.node(*b), ExprNode::Rat(r) if r.is_zero())
                && matches!(arena.node(*e), ExprNode::Rat(re) if re.is_neg()))
                || contains_undefined(arena, *b)
                || contains_undefined(arena, *e)
        }
        ExprNode::Add(v) | ExprNode::Mul(v) => v.iter().any(|&c| contains_undefined(arena, c)),
        ExprNode::Rel(_, l, r) => contains_undefined(arena, *l) || contains_undefined(arena, *r),
    }
}

fn residue_rational_at(
    arena: &mut ExprArena,
    numer: &UniPoly,
    denom: &UniPoly,
    z0: &ExactRat,
    z: SymId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let (_, terms) = partial_fractions(numer, denom, budget)?;
    for term in &terms {
        if term.denom.degree() == 1 && term.power == 1 {
            let pole = term.denom.coeffs[0]
                .neg(budget)?
                .div(&term.denom.coeffs[1], budget)?;
            if pole == *z0 {
                let c = term
                    .numer
                    .coeffs
                    .first()
                    .cloned()
                    .unwrap_or_else(ExactRat::zero);
                return arena.rat(c, budget);
            }
        }
    }
    // Check if `(z - z0)` divides denom cleanly (general multi-order case via Laurent coefficient)
    let lin = UniPoly::from_coeffs(vec![z0.neg(budget)?, ExactRat::one()]);
    let mut rem_d = denom.clone();
    let mut mult = 0u32;
    loop {
        let (q, r) = rem_d.div_rem(&lin, budget)?;
        if r.is_zero() {
            mult += 1;
            rem_d = q;
        } else {
            break;
        }
    }
    if mult == 0 {
        return arena.int(0, budget);
    }
    // f(z) * (z - z0)^mult = numer(z) / rem_d(z); differentiate (mult - 1) times at z0
    let num_e = numer.to_expr(arena, z, budget)?;
    let den_e = rem_d.to_expr(arena, z, budget)?;
    let q_expr = arena.div(num_e, den_e, budget)?;
    let deriv = diff_n(arena, q_expr, z, mult - 1, budget)?;
    let z0_id = arena.rat(z0.clone(), budget)?;
    let val = substitute(arena, deriv, z, z0_id, budget)?;
    let fact = ExactRat::from_int(factorial(mult - 1, budget)?);
    let f_id = arena.rat(fact, budget)?;
    let res = arena.div(val, f_id, budget)?;
    Ok(simplify_identities(arena, res, budget)?.final_expr)
}

type Qi = (ExactRat, ExactRat);

fn qi_zero() -> Qi {
    (ExactRat::zero(), ExactRat::zero())
}

fn qi_is_zero(a: &Qi) -> bool {
    a.0.is_zero() && a.1.is_zero()
}

fn qi_add(a: &Qi, b: &Qi, budget: &mut Budget) -> QedxResult<Qi> {
    Ok((a.0.add(&b.0, budget)?, a.1.add(&b.1, budget)?))
}

fn qi_sub(a: &Qi, b: &Qi, budget: &mut Budget) -> QedxResult<Qi> {
    Ok((a.0.sub(&b.0, budget)?, a.1.sub(&b.1, budget)?))
}

fn qi_mul(a: &Qi, b: &Qi, budget: &mut Budget) -> QedxResult<Qi> {
    let re = a.0.mul(&b.0, budget)?.sub(&a.1.mul(&b.1, budget)?, budget)?;
    let im = a.0.mul(&b.1, budget)?.add(&a.1.mul(&b.0, budget)?, budget)?;
    Ok((re, im))
}

fn qi_div(a: &Qi, b: &Qi, budget: &mut Budget) -> QedxResult<Qi> {
    let norm = b.0.mul(&b.0, budget)?.add(&b.1.mul(&b.1, budget)?, budget)?;
    if norm.is_zero() {
        return Err(QedxError::DivisionByZero);
    }
    let re_num = a.0.mul(&b.0, budget)?.add(&a.1.mul(&b.1, budget)?, budget)?;
    let im_num = a.1.mul(&b.0, budget)?.sub(&a.0.mul(&b.1, budget)?, budget)?;
    Ok((re_num.div(&norm, budget)?, im_num.div(&norm, budget)?))
}

fn extract_gaussian_rat(arena: &ExprArena, id: ExprId, budget: &mut Budget) -> Option<Qi> {
    match arena.node(id) {
        ExprNode::Rat(r) => Some((r.clone(), ExactRat::zero())),
        ExprNode::Const(ConstKind::ImagI) => Some((ExactRat::zero(), ExactRat::one())),
        ExprNode::Unary(UnaryOp::Neg, inner) => {
            let (re, im) = extract_gaussian_rat(arena, *inner, budget)?;
            Some((re.neg(budget).ok()?, im.neg(budget).ok()?))
        }
        ExprNode::Add(terms) => {
            let mut acc = qi_zero();
            for &t in terms {
                let v = extract_gaussian_rat(arena, t, budget)?;
                acc = qi_add(&acc, &v, budget).ok()?;
            }
            Some(acc)
        }
        ExprNode::Mul(factors) => {
            let mut acc = (ExactRat::one(), ExactRat::zero());
            for &f in factors {
                let v = extract_gaussian_rat(arena, f, budget)?;
                acc = qi_mul(&acc, &v, budget).ok()?;
            }
            Some(acc)
        }
        _ => None,
    }
}

fn qi_poly_eval(poly: &[Qi], z: &Qi, budget: &mut Budget) -> QedxResult<Qi> {
    let mut acc = qi_zero();
    for c in poly.iter().rev() {
        acc = qi_add(&qi_mul(&acc, z, budget)?, c, budget)?;
    }
    Ok(acc)
}

fn qi_poly_deriv(poly: &[Qi], budget: &mut Budget) -> QedxResult<Vec<Qi>> {
    if poly.len() <= 1 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(poly.len() - 1);
    for (k, c) in poly.iter().enumerate().skip(1) {
        let kf = (ExactRat::from_i64(k as i64), ExactRat::zero());
        out.push(qi_mul(&kf, c, budget)?);
    }
    Ok(out)
}

fn qi_poly_mul(a: &[Qi], b: &[Qi], budget: &mut Budget) -> QedxResult<Vec<Qi>> {
    if a.is_empty() || b.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = vec![qi_zero(); a.len() + b.len() - 1];
    for (i, ca) in a.iter().enumerate() {
        for (j, cb) in b.iter().enumerate() {
            let p = qi_mul(ca, cb, budget)?;
            out[i + j] = qi_add(&out[i + j], &p, budget)?;
        }
    }
    while matches!(out.last(), Some(c) if qi_is_zero(c)) {
        out.pop();
    }
    Ok(out)
}

fn qi_poly_sub(a: &[Qi], b: &[Qi], budget: &mut Budget) -> QedxResult<Vec<Qi>> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let va = a.get(i).cloned().unwrap_or_else(qi_zero);
        let vb = b.get(i).cloned().unwrap_or_else(qi_zero);
        out.push(qi_sub(&va, &vb, budget)?);
    }
    while matches!(out.last(), Some(c) if qi_is_zero(c)) {
        out.pop();
    }
    Ok(out)
}

/// Synthetic division of `poly` (ascending coeffs in `Q[i]`) by `(z - z0)`.
fn qi_poly_deflate(poly: &[Qi], z0: &Qi, budget: &mut Budget) -> QedxResult<(Vec<Qi>, Qi)> {
    if poly.is_empty() {
        return Ok((Vec::new(), qi_zero()));
    }
    let n = poly.len() - 1;
    if n == 0 {
        return Ok((Vec::new(), poly[0].clone()));
    }
    let mut quot = vec![qi_zero(); n];
    let mut carry = poly[n].clone();
    for k in (0..n).rev() {
        quot[k] = carry.clone();
        carry = qi_add(&poly[k], &qi_mul(&carry, z0, budget)?, budget)?;
    }
    while matches!(quot.last(), Some(c) if qi_is_zero(c)) {
        quot.pop();
    }
    Ok((quot, carry))
}

fn residue_gaussian_at(
    arena: &mut ExprArena,
    numer: &UniPoly,
    denom: &UniPoly,
    z0: Qi,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let p_qi: Vec<Qi> = numer
        .coeffs
        .iter()
        .map(|c| (c.clone(), ExactRat::zero()))
        .collect();
    let mut q_qi: Vec<Qi> = denom
        .coeffs
        .iter()
        .map(|c| (c.clone(), ExactRat::zero()))
        .collect();

    let mut mult = 0u32;
    loop {
        let (quot, rem) = qi_poly_deflate(&q_qi, &z0, budget)?;
        if qi_is_zero(&rem) && !quot.is_empty() {
            mult += 1;
            q_qi = quot;
        } else {
            break;
        }
    }
    if mult == 0 {
        return arena.int(0, budget);
    }
    if mult > 4 {
        return Err(QedxError::DomainError("complex pole order > 4 unsupported"));
    }

    // Differentiate (P / q_qi) `(mult - 1)` times via quotient rule over Q[i]
    let mut cur_n = p_qi;
    let mut cur_d = q_qi;
    for _ in 0..(mult - 1) {
        let dn = qi_poly_deriv(&cur_n, budget)?;
        let dd = qi_poly_deriv(&cur_d, budget)?;
        let t1 = qi_poly_mul(&dn, &cur_d, budget)?;
        let t2 = qi_poly_mul(&cur_n, &dd, budget)?;
        cur_n = qi_poly_sub(&t1, &t2, budget)?;
        cur_d = qi_poly_mul(&cur_d, &cur_d, budget)?;
    }

    let n_val = qi_poly_eval(&cur_n, &z0, budget)?;
    let d_val = qi_poly_eval(&cur_d, &z0, budget)?;
    let fact = (ExactRat::from_int(factorial(mult - 1, budget)?), ExactRat::zero());
    let denom_val = qi_mul(&d_val, &fact, budget)?;
    let res_qi = qi_div(&n_val, &denom_val, budget)?;

    let re_id = arena.rat(res_qi.0, budget)?;
    let im_id = if res_qi.1.is_zero() {
        return Ok(re_id);
    } else {
        let ic = arena.rat(res_qi.1, budget)?;
        let sym_i = arena.sym_const(ConstKind::ImagI, budget)?;
        arena.mul(vec![ic, sym_i], budget)?
    };
    let raw = arena.add(vec![re_id, im_id], budget)?;
    Ok(simplify_identities(arena, raw, budget)?.final_expr)
}

/// Exact contour integral `∫_{-∞}^{∞} P(x)/Q(x) dx` via Cauchy residue theorem on upper half-plane.
/// Requires `deg(Q) >= deg(P) + 2` and `Q(x) > 0` on `ℝ` factoring into irreducible quadratics over `ℚ`.
pub fn contour_integral_real_axis(
    arena: &mut ExprArena,
    numer: &UniPoly,
    denom: &UniPoly,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    if denom.is_zero() {
        return Err(QedxError::DivisionByZero);
    }
    if numer.is_zero() {
        return arena.int(0, budget);
    }
    if denom.degree() < numer.degree() + 2 {
        return Err(QedxError::DomainError(
            "improper integral requires deg(Q) >= deg(P) + 2 for semicircle convergence",
        ));
    }

    let (_, terms) = partial_fractions(numer, denom, budget)?;
    let pi = arena.sym_const(ConstKind::Pi, budget)?;
    let mut sum = Vec::new();
    let mut odd_coeff_sum = ExactRat::zero();

    for term in terms {
        // Real linear pole violates R convergence
        if term.denom.degree() == 1 {
            return Err(QedxError::DomainError("pole lies on real axis; integral diverges"));
        }
        if term.denom.degree() != 2 {
            return Err(QedxError::DomainError(
                "contour_integral currently requires irreducible quadratic factors over Q",
            ));
        }
        // Monic quadratic: x^2 + p*x + q = (x + p/2)^2 + w_sq
        let q = term.denom.coeffs[0].clone();
        let p = term.denom.coeffs[1].clone();
        let half = ExactRat::Small(1, 2);
        let m = p.neg(budget)?.mul(&half, budget)?; // x_0 = -p/2
        let w_sq = q.sub(&m.mul(&m, budget)?, budget)?;
        if w_sq.is_zero() || w_sq.is_neg() {
            return Err(QedxError::DomainError("real root in denominator"));
        }

        // Express numer(x) = A*(x - m) + B
        let b0 = term.numer.coeffs.first().cloned().unwrap_or_else(ExactRat::zero);
        let a_lin = term.numer.coeffs.get(1).cloned().unwrap_or_else(ExactRat::zero);
        let b_const = b0.add(&a_lin.mul(&m, budget)?, budget)?;
        // Shift u = x - m -> ∫ (A*u + B) / (u^2 + w_sq)^k du:
        // For k >= 2, A*u / (u^2 + w_sq)^k is strictly L^1 odd and integrates to 0.
        // For k = 1, individual A_k * u / (u^2 + w_k^2) tails behave like A_k / x at inf;
        // since deg(Q) >= deg(P) + 2, ∑ A_k == 0 identically (checked after the loop),
        // and symmetric principal value of the combined logarithmic tail is 0!
        if term.power == 1 {
            odd_coeff_sum = odd_coeff_sum.add(&a_lin, budget)?;
        }
        if !b_const.is_zero() {
            // ∫_{-∞}^{∞} B / (u^2 + w^2)^k du = B * pi * C_k / w^{2k - 1}
            // where C_1 = 1, C_2 = 1/2, C_k = ((2k - 3)/(2k - 2)) * C_{k-1}.
            let mut c_k = ExactRat::one();
            for j in 2..=term.power {
                let num_j = ExactRat::from_i64(2 * i64::from(j) - 3);
                let den_j = ExactRat::from_i64(2 * i64::from(j) - 2);
                c_k = c_k.mul(&num_j.div(&den_j, budget)?, budget)?;
            }
            let coeff = b_const.mul(&c_k, budget)?;
            let w_sq_id = arena.rat(w_sq, budget)?;
            let w_expr = arena.unary(UnaryOp::Sqrt, w_sq_id, budget)?;
            let exp_pow = arena.int(2 * i64::from(term.power) - 1, budget)?;
            let denom_w = arena.pow(w_expr, exp_pow, budget)?;
            let coeff_id = arena.rat(coeff, budget)?;
            let piece = arena.mul(vec![coeff_id, pi], budget)?;
            sum.push(arena.div(piece, denom_w, budget)?);
        }
    }

    if !odd_coeff_sum.is_zero() {
        return Err(QedxError::DomainError(
            "improper integral has uncancelled 1/x asymptotic tail",
        ));
    }
    if sum.is_empty() {
        return arena.int(0, budget);
    }
    let raw = arena.add(sum, budget)?;
    Ok(simplify(arena, raw, budget)?.final_expr)
}

/// Laurent series expansion around `z = 0` for meromorphic `expr` with pole of order `pole_order`.
pub fn laurent_series(
    arena: &mut ExprArena,
    expr: ExprId,
    z: SymId,
    pole_order: u32,
    max_nonneg_order: usize,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    if pole_order > 6 || max_nonneg_order > 8 {
        return Err(QedxError::DomainError("Laurent series order exceeds bound"));
    }
    let vz = arena.sym_var(z, budget)?;
    let shift_pow = arena.int(i64::from(pole_order), budget)?;
    let zp = arena.pow(vz, shift_pow, budget)?;
    let regular = arena.mul(vec![zp, expr], budget)?;
    let reg_s = simplify_identities(arena, regular, budget)?.final_expr;
    let total_order = pole_order as usize + max_nonneg_order;
    let mac = taylor_series(arena, reg_s, z, &ExactRat::zero(), total_order as u32, budget)?;
    let divided = arena.div(mac, zp, budget)?;
    Ok(simplify_identities(arena, divided, budget)?.final_expr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residue_and_contour_integral_exact() {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();
        let z = arena.intern_sym("z");
        let vz = arena.sym_var(z, &mut budget).unwrap();

        // Res_{z=0} sin(z)/z^4 = -1/6
        let sin_z = arena.unary(UnaryOp::Sin, vz, &mut budget).unwrap();
        let four = arena.int(4, &mut budget).unwrap();
        let z4 = arena.pow(vz, four, &mut budget).unwrap();
        let f = arena.div(sin_z, z4, &mut budget).unwrap();
        let z0 = arena.int(0, &mut budget).unwrap();
        let res = residue_at_pole(&mut arena, f, z, z0, &mut budget).unwrap();
        assert_eq!(arena.node(res), &ExprNode::Rat(ExactRat::Small(-1, 6)));

        // ∫_{-∞}^{∞} 1 / (x^2 + 9)^2 dx = pi / (2 * 27) = pi / 54
        let numer = UniPoly::constant(ExactRat::one());
        let x2p9 = UniPoly::from_coeffs(vec![
            ExactRat::from_i64(9),
            ExactRat::zero(),
            ExactRat::one(),
        ]);
        let denom = x2p9.pow_u32(2, &mut budget).unwrap();
        let cint = contour_integral_real_axis(&mut arena, &numer, &denom, &mut budget).unwrap();
        let pi = arena.sym_const(ConstKind::Pi, &mut budget).unwrap();
        let r54 = arena.rat(ExactRat::Small(1, 54), &mut budget).unwrap();
        let expected = arena.mul(vec![r54, pi], &mut budget).unwrap();
        let diff = arena.sub(cint, expected, &mut budget).unwrap();
        let ds = simplify_identities(&mut arena, diff, &mut budget).unwrap().final_expr;
        assert_eq!(arena.node(ds), &ExprNode::Rat(ExactRat::zero()));

        // Complex Gaussian pole: Res_{z=i} 1/(z^2 + 1) = -i/2
        let one = arena.int(1, &mut budget).unwrap();
        let two = arena.int(2, &mut budget).unwrap();
        let z2 = arena.pow(vz, two, &mut budget).unwrap();
        let z2p1 = arena.add(vec![z2, one], &mut budget).unwrap();
        let rat_c = arena.div(one, z2p1, &mut budget).unwrap();
        let sym_i = arena.sym_const(ConstKind::ImagI, &mut budget).unwrap();
        let res_i = residue_at_pole(&mut arena, rat_c, z, sym_i, &mut budget).unwrap();
        let half_neg = arena.rat(ExactRat::Small(-1, 2), &mut budget).unwrap();
        let expected_neg_i_2 = arena.mul(vec![half_neg, sym_i], &mut budget).unwrap();
        let d_ci = arena.sub(res_i, expected_neg_i_2, &mut budget).unwrap();
        let d_cis = simplify_identities(&mut arena, d_ci, &mut budget).unwrap().final_expr;
        assert_eq!(arena.node(d_cis), &ExprNode::Rat(ExactRat::zero()));

        // Coupled odd+even contour integral: ∫ (x+1)/((x^2+1)(x^2+4)) dx = pi/6
        let xp1 = UniPoly::from_coeffs(vec![ExactRat::one(), ExactRat::one()]);
        let q14 = UniPoly::from_coeffs(vec![ExactRat::from_i64(4), ExactRat::zero(), ExactRat::from_i64(5), ExactRat::zero(), ExactRat::one()]);
        let cpl = contour_integral_real_axis(&mut arena, &xp1, &q14, &mut budget).unwrap();
        let sixth = arena.rat(ExactRat::Small(1, 6), &mut budget).unwrap();
        let expected_cpl = arena.mul(vec![sixth, pi], &mut budget).unwrap();
        let dcpl_sub = arena.sub(cpl, expected_cpl, &mut budget).unwrap();
        let dcpl = simplify_identities(&mut arena, dcpl_sub, &mut budget).unwrap().final_expr;
        assert_eq!(arena.node(dcpl), &ExprNode::Rat(ExactRat::zero()));
    }
}
