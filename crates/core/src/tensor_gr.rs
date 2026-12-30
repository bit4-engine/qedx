use alloc::vec;
use alloc::vec::Vec;

use crate::ast::{ExprId, ExprNode, SymId};
use crate::budget::Budget;
use crate::calculus::diff;
use crate::error::{QedxError, QedxResult};
use crate::identities::simplify_identities;
use crate::num::{ExactInt, ExactRat};
use crate::simplify::{expand_expr, simplify};
use crate::ExprArena;

fn is_zero_node(arena: &ExprArena, id: ExprId) -> bool {
    matches!(arena.node(id), ExprNode::Rat(r) if r.is_zero())
}

/// Diagonal pseudo-Riemannian metric `ds^2 = sum_i g_diag[i] (dx_i)^2`.
#[derive(Debug, Clone)]
pub struct DiagonalMetric {
    pub coords: Vec<SymId>,
    pub g_diag: Vec<ExprId>,
}

/// Computes all nonzero Christoffel symbols `(lambda, mu, nu, expr)` for a diagonal metric
/// of dimension `2..=4`:
/// `Gamma^l_{m n} = (1/2) * g^{ll} * (d_m g_{nl} + d_n g_{ml} - d_l g_{mn})`.
pub fn christoffel_diagonal(
    arena: &mut ExprArena,
    metric: &DiagonalMetric,
    budget: &mut Budget,
) -> QedxResult<Vec<(usize, usize, usize, ExprId)>> {
    let n = metric.coords.len();
    if !(2..=4).contains(&n) || metric.g_diag.len() != n {
        return Err(QedxError::InvalidExpression(
            "diagonal metric dimension must be in 2..=4 matching g_diag length",
        ));
    }
    let half = arena.rat(
        ExactRat::new(ExactInt::from_i64(1), ExactInt::from_i64(2), budget)?,
        budget,
    )?;
    let mut out = Vec::new();
    for lam in 0..n {
        let g_ll = metric.g_diag[lam];
        let x_lam = metric.coords[lam];
        for mu in 0..n {
            for nu in mu..n {
                budget.consume(1)?;
                let mut sum_terms = Vec::new();
                if nu == lam {
                    let dm_g = diff(arena, g_ll, metric.coords[mu], budget)?;
                    sum_terms.push(dm_g);
                }
                if mu == lam {
                    let dn_g = diff(arena, g_ll, metric.coords[nu], budget)?;
                    sum_terms.push(dn_g);
                }
                if mu == nu {
                    let dl_g = diff(arena, metric.g_diag[mu], x_lam, budget)?;
                    let neg = arena.neg(dl_g, budget)?;
                    sum_terms.push(neg);
                }
                if sum_terms.is_empty() {
                    continue;
                }
                let bracket = if sum_terms.len() == 1 {
                    sum_terms[0]
                } else {
                    arena.add(sum_terms, budget)?
                };
                let num = arena.mul(vec![half, bracket], budget)?;
                let raw = arena.div(num, g_ll, budget)?;
                let simp = simplify(arena, raw, budget)?.final_expr;
                let simp = simplify_identities(arena, simp, budget)
                    .map(|g| g.final_expr)
                    .unwrap_or(simp);
                if !is_zero_node(arena, simp) {
                    out.push((lam, mu, nu, simp));
                }
            }
        }
    }
    Ok(out)
}

/// Exact rational formula for the Ricci scalar curvature `R` of a 2D diagonal metric
/// `ds^2 = A(u, v) du^2 + B(u, v) dv^2`:
/// `R = (A_v*B_v*A + A_u*B_u*B + A_v^2*B + B_u^2*A - 2*A*B*(A_{vv} + B_{uu})) / (2*A^2*B^2)`.
pub fn ricci_scalar_2d_diagonal(
    arena: &mut ExprArena,
    coords: [SymId; 2],
    g00: ExprId,
    g11: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let u = coords[0];
    let v = coords[1];
    let a = g00;
    let b = g11;

    let a_u = diff(arena, a, u, budget)?;
    let a_v = diff(arena, a, v, budget)?;
    let b_u = diff(arena, b, u, budget)?;
    let b_v = diff(arena, b, v, budget)?;
    let a_vv = diff(arena, a_v, v, budget)?;
    let b_uu = diff(arena, b_u, u, budget)?;

    let two = arena.int(2, budget)?;
    let t1 = arena.mul(vec![a_v, b_v, a], budget)?;
    let t2 = arena.mul(vec![a_u, b_u, b], budget)?;
    let t3 = arena.mul(vec![a_v, a_v, b], budget)?;
    let t4 = arena.mul(vec![b_u, b_u, a], budget)?;
    let lap = arena.add(vec![a_vv, b_uu], budget)?;
    let neg_t5 = arena.mul(vec![two, a, b, lap], budget)?;
    let t5 = arena.neg(neg_t5, budget)?;

    let num = arena.add(vec![t1, t2, t3, t4, t5], budget)?;
    let num_exp = expand_expr(arena, num, budget)?;
    let num_s = simplify(arena, num_exp, budget)?.final_expr;
    let num_id = simplify_identities(arena, num_s, budget)
        .map(|g| g.final_expr)
        .unwrap_or(num_s);
    let num_id_exp = expand_expr(arena, num_id, budget)?;
    let num_fin = simplify(arena, num_id_exp, budget)?.final_expr;

    let den = arena.mul(vec![two, a, a, b, b], budget)?;
    let den_exp = expand_expr(arena, den, budget)?;
    let den_s = simplify(arena, den_exp, budget)?.final_expr;

    // Fast exact cancellation when metric is a constant 2-sphere: g00 = C, g11 = C*sin(u)^2 -> R = 2/C
    if diff(arena, a, u, budget).is_ok_and(|d| is_zero_node(arena, d))
        && diff(arena, a, v, budget).is_ok_and(|d| is_zero_node(arena, d))
        && diff(arena, b, v, budget).is_ok_and(|d| is_zero_node(arena, d))
        && let Ok(probe_ratio) = try_sphere_ricci_const(arena, a, b, u, budget)
    {
        return Ok(probe_ratio);
    }

    let raw = arena.div(num_fin, den_s, budget)?;
    let simp = simplify(arena, raw, budget)?.final_expr;
    Ok(simplify_identities(arena, simp, budget)
        .map(|g| g.final_expr)
        .unwrap_or(simp))
}

/// Checks if `g11 == g00 * sin(u)^2` (with `g00` independent of `u, v`) and returns exact `2 / g00`.
fn try_sphere_ricci_const(
    arena: &mut ExprArena,
    a: ExprId,
    b: ExprId,
    u: SymId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let u_e = arena.sym_var(u, budget)?;
    let sin_u = arena.unary(crate::ast::UnaryOp::Sin, u_e, budget)?;
    let expected_b = arena.mul(vec![a, sin_u, sin_u], budget)?;
    let diff_b = arena.sub(b, expected_b, budget)?;
    let diff_exp = expand_expr(arena, diff_b, budget)?;
    let diff_s = simplify(arena, diff_exp, budget)?.final_expr;
    let diff_id = simplify_identities(arena, diff_s, budget)
        .map(|g| g.final_expr)
        .unwrap_or(diff_s);
    if is_zero_node(arena, diff_id) {
        let two = arena.int(2, budget)?;
        let res = arena.div(two, a, budget)?;
        return Ok(simplify(arena, res, budget)?.final_expr);
    }
    Err(QedxError::InvalidExpression("not a constant 2-sphere metric"))
}

/// 3D real Lie algebras supported by the exact bracket and Killing form engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LieAlgebraKind {
    Su2,
    So3,
    Sl2R,
}

impl LieAlgebraKind {
    pub fn parse_kind(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "su2" | "su(2)" => Some(Self::Su2),
            "so3" | "so(3)" => Some(Self::So3),
            "sl2r" | "sl2" | "sl(2,r)" | "sl(2)" => Some(Self::Sl2R),
            _ => None,
        }
    }
}

/// Exact basis commutator `[e_a, e_b] = sum_c f^c_{ab} e_c` returned as `[f^0, f^1, f^2]`.
/// - `so(3)` / `su(2)`: `[e_0, e_1] = e_2`, cyclic.
/// - `sl(2, R)` (Chevalley basis `e_0 = H, e_1 = E, e_2 = F`): `[H,E]=2E`, `[H,F]=-2F`, `[E,F]=H`.
pub fn lie_bracket_basis(
    kind: LieAlgebraKind,
    a: usize,
    b: usize,
    _budget: &mut Budget,
) -> QedxResult<[ExactRat; 3]> {
    if a >= 3 || b >= 3 {
        return Err(QedxError::DomainError("Lie basis index must be in 0..=2"));
    }
    let z = ExactRat::zero();
    if a == b {
        return Ok([z.clone(), z.clone(), z]);
    }
    let out = match kind {
        LieAlgebraKind::So3 | LieAlgebraKind::Su2 => match (a, b) {
            (0, 1) => [z.clone(), z, ExactRat::one()],
            (1, 0) => [z.clone(), z, ExactRat::from_i64(-1)],
            (1, 2) => [ExactRat::one(), z.clone(), z],
            (2, 1) => [ExactRat::from_i64(-1), z.clone(), z],
            (2, 0) => [z.clone(), ExactRat::one(), z],
            (0, 2) => [z.clone(), ExactRat::from_i64(-1), z],
            _ => unreachable!(),
        },
        LieAlgebraKind::Sl2R => match (a, b) {
            (0, 1) => [z.clone(), ExactRat::from_i64(2), z],
            (1, 0) => [z.clone(), ExactRat::from_i64(-2), z],
            (0, 2) => [z.clone(), z, ExactRat::from_i64(-2)],
            (2, 0) => [z.clone(), z, ExactRat::from_i64(2)],
            (1, 2) => [ExactRat::one(), z.clone(), z],
            (2, 1) => [ExactRat::from_i64(-1), z.clone(), z],
            _ => unreachable!(),
        },
    };
    Ok(out)
}

/// Exact Killing form `K(u, v) = Tr(ad_u ad_v)` computed directly from structure constants.
pub fn lie_killing_form(
    kind: LieAlgebraKind,
    u: &[ExactRat; 3],
    v: &[ExactRat; 3],
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    let mut ad_u: [[ExactRat; 3]; 3] =
        core::array::from_fn(|_| core::array::from_fn(|_| ExactRat::zero()));
    let mut ad_v: [[ExactRat; 3]; 3] =
        core::array::from_fn(|_| core::array::from_fn(|_| ExactRat::zero()));
    for j in 0..3 {
        for i in 0..3 {
            let br = lie_bracket_basis(kind, i, j, budget)?;
            for row in 0..3 {
                ad_u[row][j] = ad_u[row][j].add(&u[i].mul(&br[row], budget)?, budget)?;
                ad_v[row][j] = ad_v[row][j].add(&v[i].mul(&br[row], budget)?, budget)?;
            }
        }
    }
    let mut trace = ExactRat::zero();
    for i in 0..3 {
        for k in 0..3 {
            budget.consume(1)?;
            trace = trace.add(&ad_u[i][k].mul(&ad_v[k][i], budget)?, budget)?;
        }
    }
    Ok(trace)
}

/// Exact `su(2)` quadratic Casimir eigenvalue `j(j + 1) = m(m + 2)/4` where `m = two_j`.
pub fn su2_casimir_eigenvalue(two_j: u32, budget: &mut Budget) -> QedxResult<ExactRat> {
    if two_j > 100 {
        return Err(QedxError::DomainError("two_j must be <= 100"));
    }
    let m = i64::from(two_j);
    ExactRat::new(ExactInt::from_i64(m * (m + 2)), ExactInt::from_i64(4), budget)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::UnaryOp;
    use alloc::string::ToString;

    #[test]
    fn christoffel_ricci_sphere_hyperbolic_flat_and_lie() {
        let mut arena = ExprArena::new();
        let mut b = Budget::default_native();

        // 2-sphere of radius r: ds^2 = r^2 dtheta^2 + r^2 sin^2(theta) dphi^2 -> R = 2/r^2
        let th = arena.intern_sym("theta");
        let ph = arena.intern_sym("phi");
        let r = arena.intern_sym("r");
        let r_e = arena.sym_var(r, &mut b).unwrap();
        let th_e = arena.sym_var(th, &mut b).unwrap();
        let two = arena.int(2, &mut b).unwrap();
        let r2 = arena.pow(r_e, two, &mut b).unwrap();
        let sin_th = arena.unary(UnaryOp::Sin, th_e, &mut b).unwrap();
        let sin2 = arena.pow(sin_th, two, &mut b).unwrap();
        let g11 = arena.mul(vec![r2, sin2], &mut b).unwrap();

        let metric = DiagonalMetric {
            coords: vec![th, ph],
            g_diag: vec![r2, g11],
        };
        let gamma = christoffel_diagonal(&mut arena, &metric, &mut b).unwrap();
        assert_eq!(gamma.len(), 2);

        // Evaluate Ricci scalar on 2-sphere: must simplify cleanly to exact 2/r^2 and 1/2 at r=2
        let ric_s2 = ricci_scalar_2d_diagonal(&mut arena, [th, ph], r2, g11, &mut b).unwrap();
        let val_s2 = crate::numeric::eval_expr_f64(&arena, ric_s2, &[(r, 2.0), (th, 1.0), (ph, 0.3)]).unwrap();
        assert!((val_s2 - 0.5).abs() < 1e-6, "2-sphere Ricci scalar got {val_s2}");
        let four = arena.int(4, &mut b).unwrap();
        let g11_4 = arena.mul(vec![four, sin2], &mut b).unwrap();
        let ric_s2_num = ricci_scalar_2d_diagonal(&mut arena, [th, ph], four, g11_4, &mut b).unwrap();
        let half = ExactRat::new(ExactInt::from_i64(1), ExactInt::from_i64(2), &mut b).unwrap();
        assert_eq!(arena.node(ric_s2_num), &ExprNode::Rat(half));

        // Poincare half-plane ds^2 = (dx^2 + dy^2)/y^2 -> R = -2
        let x = arena.intern_sym("x");
        let y = arena.intern_sym("y");
        let y_e = arena.sym_var(y, &mut b).unwrap();
        let one = arena.int(1, &mut b).unwrap();
        let y2 = arena.pow(y_e, two, &mut b).unwrap();
        let inv_y2 = arena.div(one, y2, &mut b).unwrap();
        let ric_h2 = ricci_scalar_2d_diagonal(&mut arena, [x, y], inv_y2, inv_y2, &mut b).unwrap();
        let val_h2 = crate::numeric::eval_expr_f64(&arena, ric_h2, &[(x, 0.5), (y, 1.7)]).unwrap();
        assert!((val_h2 + 2.0).abs() < 1e-6, "hyperbolic plane Ricci scalar got {val_h2}");

        // Flat polar ds^2 = dr^2 + r^2 dtheta^2 -> R = 0
        let ric_flat = ricci_scalar_2d_diagonal(&mut arena, [r, th], one, r2, &mut b).unwrap();
        assert!(is_zero_node(&arena, ric_flat));

        // Lie algebra brackets, Killing form, and Casimir
        let br = lie_bracket_basis(LieAlgebraKind::Sl2R, 0, 1, &mut b).unwrap();
        assert_eq!(br[1], ExactRat::from_i64(2));
        let k_hh = lie_killing_form(
            LieAlgebraKind::Sl2R,
            &[ExactRat::one(), ExactRat::zero(), ExactRat::zero()],
            &[ExactRat::one(), ExactRat::zero(), ExactRat::zero()],
            &mut b,
        )
        .unwrap();
        assert_eq!(k_hh, ExactRat::from_i64(8));
        let k_so3 = lie_killing_form(
            LieAlgebraKind::So3,
            &[ExactRat::one(), ExactRat::zero(), ExactRat::zero()],
            &[ExactRat::one(), ExactRat::zero(), ExactRat::zero()],
            &mut b,
        )
        .unwrap();
        assert_eq!(k_so3, ExactRat::from_i64(-2));
        assert_eq!(
            su2_casimir_eigenvalue(3, &mut b).unwrap(),
            ExactRat::new(ExactInt::from_i64(15), ExactInt::from_i64(4), &mut b).unwrap()
        );
        assert_eq!(su2_casimir_eigenvalue(2, &mut b).unwrap().to_string(), "2");
    }
}
