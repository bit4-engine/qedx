use alloc::vec;

use crate::ast::{ExprId, ExprNode, SymId};
use crate::budget::Budget;
use crate::calculus::{definite_integral, diff};
use crate::error::{QedxError, QedxResult};
use crate::linalg::ExactMatrix;
use crate::num::{ExactInt, ExactRat};
use crate::simplify::{expand_expr, simplify};
use crate::ExprArena;

fn is_zero_node(arena: &ExprArena, id: ExprId) -> bool {
    matches!(arena.node(id), ExprNode::Rat(r) if r.is_zero())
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

/// Exact Hilbert `L^2[a, b]` inner product `<f, g> = integral_a^b f(x)*g(x) dx`.
pub fn l2_inner_product_poly(
    arena: &mut ExprArena,
    f: ExprId,
    g: ExprId,
    var: SymId,
    a: ExprId,
    b: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let prod = arena.mul(vec![f, g], budget)?;
    let prod_e = expand_expr(arena, prod, budget)?;
    let prod_s = simplify(arena, prod_e, budget)?.final_expr;

    // Guard against non-integrable poles inside [a, b] (e.g., 1/x on [-1, 1])
    if has_only_var_or_const(arena, prod_s, var)
        && let (Some(av), Some(bv)) = (
            crate::numeric::eval_expr_f64(arena, a, &[]),
            crate::numeric::eval_expr_f64(arena, b, &[]),
        )
        && av.is_finite()
        && bv.is_finite()
    {
        let lo = av.min(bv);
        let hi = av.max(bv);
        let span = hi - lo;
        let probes = [lo, lo + 0.25 * span, lo + 0.5 * span, lo + 0.75 * span, hi, 0.0];
        for px in probes {
            if px >= lo && px <= hi {
                match crate::numeric::eval_expr_f64(arena, prod_s, &[(var, px)]) {
                    Some(v) if v.is_finite() => {}
                    _ => {
                        return Err(QedxError::DomainError(
                            "L2 integrand has a singularity or undefined point on [a, b]",
                        ));
                    }
                }
            }
        }
    }

    let raw = definite_integral(arena, prod_s, var, a, b, budget)?;
    Ok(simplify(arena, raw, budget)?.final_expr)
}

/// Orthogonal projection coefficient `<f, basis> / <basis, basis>` in `L^2[a, b]`.
pub fn l2_proj_coeff(
    arena: &mut ExprArena,
    f: ExprId,
    basis: ExprId,
    var: SymId,
    a: ExprId,
    b: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let num = l2_inner_product_poly(arena, f, basis, var, a, b, budget)?;
    let den = l2_inner_product_poly(arena, basis, basis, var, a, b, budget)?;
    if is_zero_node(arena, den) {
        return Err(QedxError::DomainError("L2 basis norm squared cannot be zero"));
    }
    let ratio = arena.div(num, den, budget)?;
    Ok(simplify(arena, ratio, budget)?.final_expr)
}

/// Symbolic 1D Ito lemma for `dX_t = mu dt + sigma dW_t`:
/// returns `(drift, diffusion) = (f_t + mu*f_x + (1/2)*sigma^2*f_xx, sigma*f_x)`.
pub fn ito_lemma_1d(
    arena: &mut ExprArena,
    f_tx: ExprId,
    mu: ExprId,
    sigma: ExprId,
    t: SymId,
    x: SymId,
    budget: &mut Budget,
) -> QedxResult<(ExprId, ExprId)> {
    let f_t = diff(arena, f_tx, t, budget)?;
    let f_x = diff(arena, f_tx, x, budget)?;
    let f_xx = diff(arena, f_x, x, budget)?;
    let half = arena.rat(
        ExactRat::new(ExactInt::from_i64(1), ExactInt::from_i64(2), budget)?,
        budget,
    )?;
    let mu_fx = arena.mul(vec![mu, f_x], budget)?;
    let ito_corr = arena.mul(vec![half, sigma, sigma, f_xx], budget)?;
    let drift_raw = arena.add(vec![f_t, mu_fx, ito_corr], budget)?;
    let diff_raw = arena.mul(vec![sigma, f_x], budget)?;
    let drift = simplify(arena, drift_raw, budget)?.final_expr;
    let diffusion = simplify(arena, diff_raw, budget)?.final_expr;
    Ok((drift, diffusion))
}

/// Exact simplicial homology Betti number `beta_k = dim(ker d_k) - rank(d_{k+1})`
/// after strictly verifying the chain-complex condition `d_k * d_{k+1} == 0`.
pub fn betti_number_from_boundaries(
    d_k: &ExactMatrix,
    d_k_plus_1: &ExactMatrix,
    budget: &mut Budget,
) -> QedxResult<usize> {
    if d_k.cols != d_k_plus_1.rows {
        return Err(QedxError::InvalidExpression(
            "boundary matrix dimensions incompatible (d_k.cols != d_{k+1}.rows)",
        ));
    }
    let comp = d_k.matmul(d_k_plus_1, budget)?;
    for r in 0..comp.rows {
        for c in 0..comp.cols {
            if !comp.get(r, c).is_zero() {
                return Err(QedxError::DomainError(
                    "boundary composition d_k * d_{k+1} != 0 (not a valid chain complex)",
                ));
            }
        }
    }
    let rank_k = d_k.rref(budget)?.pivots.len();
    let rank_kp1 = d_k_plus_1.rref(budget)?.pivots.len();
    let ker_dim = d_k
        .cols
        .checked_sub(rank_k)
        .ok_or(QedxError::DomainError("rank overflow"))?;
    ker_dim
        .checked_sub(rank_kp1)
        .ok_or(QedxError::DomainError("image dimension exceeds kernel dimension"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::UnaryOp;

    #[test]
    fn l2_legendre_ito_and_betti_exact() {
        let mut arena = ExprArena::new();
        let mut b = Budget::default_native();
        let x = arena.intern_sym("x");
        let t = arena.intern_sym("t");
        let one = arena.int(1, &mut b).unwrap();
        let neg_one = arena.int(-1, &mut b).unwrap();
        let xe = arena.sym_var(x, &mut b).unwrap();
        let two = arena.int(2, &mut b).unwrap();
        let x2 = arena.pow(xe, two, &mut b).unwrap();
        let three = arena.int(3, &mut b).unwrap();
        let t3x2 = arena.mul(vec![three, x2], &mut b).unwrap();
        let p2 = arena.sub(t3x2, one, &mut b).unwrap();

        // <1, x> = 0, <x, 3x^2 - 1> = 0 on [-1, 1]
        let z1 = l2_inner_product_poly(&mut arena, one, xe, x, neg_one, one, &mut b).unwrap();
        assert!(is_zero_node(&arena, z1));
        let z2 = l2_inner_product_poly(&mut arena, xe, p2, x, neg_one, one, &mut b).unwrap();
        assert!(is_zero_node(&arena, z2));
        // <x, x> = 2/3
        let xx = l2_inner_product_poly(&mut arena, xe, xe, x, neg_one, one, &mut b).unwrap();
        let xx_v = crate::numeric::eval_expr_f64(&arena, xx, &[]).unwrap();
        assert!((xx_v - 2.0 / 3.0).abs() < 1e-9);

        // Ito lemma for f(x) = ln(x) with GBM mu*x, sigma*x -> drift = mu - 0.5*sigma^2, diff = sigma
        let mu = arena.intern_sym("mu");
        let sg = arena.intern_sym("sigma");
        let mu_e = arena.sym_var(mu, &mut b).unwrap();
        let sg_e = arena.sym_var(sg, &mut b).unwrap();
        let drift_gbm = arena.mul(vec![mu_e, xe], &mut b).unwrap();
        let diff_gbm = arena.mul(vec![sg_e, xe], &mut b).unwrap();
        let ln_x = arena.unary(UnaryOp::Ln, xe, &mut b).unwrap();
        let (dr, df) = ito_lemma_1d(&mut arena, ln_x, drift_gbm, diff_gbm, t, x, &mut b).unwrap();
        let dr_v = crate::numeric::eval_expr_f64(&arena, dr, &[(mu, 0.1), (sg, 0.2), (x, 3.0)]).unwrap();
        let df_v = crate::numeric::eval_expr_f64(&arena, df, &[(mu, 0.1), (sg, 0.2), (x, 3.0)]).unwrap();
        assert!((dr_v - 0.08).abs() < 1e-9, "got drift {dr_v}");
        assert!((df_v - 0.2).abs() < 1e-9, "got diff {df_v}");

        // Triangle boundary S^1: d_1 (3x3), empty d_2 (3x1 zero) -> beta_1 = 1
        let d1 = ExactMatrix::new(
            3,
            3,
            vec![
                ExactRat::from_i64(-1), ExactRat::zero(), ExactRat::from_i64(1),
                ExactRat::from_i64(1), ExactRat::from_i64(-1), ExactRat::zero(),
                ExactRat::zero(), ExactRat::from_i64(1), ExactRat::from_i64(-1),
            ],
        )
        .unwrap();
        let d2_empty = ExactMatrix::new(3, 1, vec![ExactRat::zero(); 3]).unwrap();
        assert_eq!(betti_number_from_boundaries(&d1, &d2_empty, &mut b).unwrap(), 1);

        // Filled triangle D^2: d_2 = [[1],[1],[1]] -> d_1 * d_2 = 0, beta_1 = 0
        let d2_filled = ExactMatrix::new(3, 1, vec![ExactRat::one(); 3]).unwrap();
        assert_eq!(betti_number_from_boundaries(&d1, &d2_filled, &mut b).unwrap(), 0);
        // Invalid boundary composition rejected
        let d2_bad = ExactMatrix::new(3, 1, vec![ExactRat::one(), ExactRat::zero(), ExactRat::zero()]).unwrap();
        assert!(betti_number_from_boundaries(&d1, &d2_bad, &mut b).is_err());

        // Singular pole inside [a, b] rejected (no Cauchy principal-value trap)
        let inv_x = arena.div(one, xe, &mut b).unwrap();
        assert!(l2_inner_product_poly(&mut arena, inv_x, one, x, neg_one, one, &mut b).is_err());
    }
}
