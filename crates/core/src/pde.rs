use alloc::vec;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, UnaryOp};
use crate::budget::Budget;
use crate::calculus::diff;
use crate::error::{QedxError, QedxResult};
use crate::identities::simplify_identities;
use crate::num::ExactRat;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdeKind {
    /// 1D Heat equation `u_t = alpha * u_xx` on `(0, L)`
    Heat1D,
    /// 1D Wave equation `u_tt = c^2 * u_xx` on `(0, L)`
    Wave1D,
    /// 2D Laplace equation `u_xx + u_yy = 0` on `(0, L) x (0, inf)` decaying in `y`
    LaplaceRect2D,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryCond {
    DirichletZero,
    NeumannZero,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdeModeSolution {
    pub eigenvalue: ExprId,
    pub spatial: ExprId,
    pub temporal: ExprId,
    pub full_expr: ExprId,
    pub pde_residual_zero: bool,
}

/// Exact separation-of-variables mode solution for canonical 1D Heat, 1D Wave, or 2D Laplace PDEs,
/// verified symbolically by substituting back into the differential operator.
#[allow(clippy::too_many_arguments)]
pub fn solve_pde_mode(
    arena: &mut ExprArena,
    kind: PdeKind,
    param: &ExactRat,
    length: &ExactRat,
    bc: BoundaryCond,
    mode_n: u32,
    amp: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<PdeModeSolution> {
    if (mode_n == 0 && bc == BoundaryCond::DirichletZero)
        || length.is_zero()
        || length.is_neg()
        || param.is_zero()
        || param.is_neg()
    {
        return Err(QedxError::DomainError(
            "PDE solver requires mode_n >= 1 for Dirichlet (or >= 0 for Neumann), L > 0, and positive physical parameter",
        ));
    }
    let x = arena.intern_sym("x");
    let t = arena.intern_sym("t");
    let y = arena.intern_sym("y");
    let vx = arena.sym_var(x, budget)?;
    let vt = arena.sym_var(t, budget)?;
    let vy = arena.sym_var(y, budget)?;

    let pi = arena.sym_const(ConstKind::Pi, budget)?;
    let two = arena.int(2, budget)?;
    let n_rat = ExactRat::from_i64(i64::from(mode_n));
    let k_coeff = n_rat.div(length, budget)?;
    let k_id = arena.rat(k_coeff, budget)?;
    let k_pi = arena.mul(vec![k_id, pi], budget)?; // k = n*pi/L
    let kx = arena.mul(vec![k_pi, vx], budget)?;

    let spatial = match bc {
        BoundaryCond::DirichletZero => arena.unary(UnaryOp::Sin, kx, budget)?,
        BoundaryCond::NeumannZero => arena.unary(UnaryOp::Cos, kx, budget)?,
    };

    let k_sq = arena.pow(k_pi, two, budget)?;
    let eigenvalue = simplify_identities(arena, k_sq, budget)?.final_expr;

    let param_id = arena.rat(param.clone(), budget)?;
    let amp_id = arena.rat(amp.clone(), budget)?;

    let (temporal, raw_full, residual_raw) = match kind {
        PdeKind::Heat1D => {
            // u_t = alpha * u_xx -> exp(-alpha * k^2 * t) * spatial
            let rate = arena.mul(vec![param_id, k_sq, vt], budget)?;
            let neg_rate = arena.neg(rate, budget)?;
            let temporal = arena.unary(UnaryOp::Exp, neg_rate, budget)?;
            let full = arena.mul(vec![amp_id, spatial, temporal], budget)?;
            let u_t = diff(arena, full, t, budget)?;
            let u_x = diff(arena, full, x, budget)?;
            let u_xx = diff(arena, u_x, x, budget)?;
            let rhs = arena.mul(vec![param_id, u_xx], budget)?;
            let res = arena.sub(u_t, rhs, budget)?;
            (temporal, full, res)
        }
        PdeKind::Wave1D => {
            // u_tt = c^2 * u_xx -> cos(c * k * t) * spatial
            let omega = arena.mul(vec![param_id, k_pi, vt], budget)?;
            let temporal = arena.unary(UnaryOp::Cos, omega, budget)?;
            let full = arena.mul(vec![amp_id, spatial, temporal], budget)?;
            let u_t = diff(arena, full, t, budget)?;
            let u_tt = diff(arena, u_t, t, budget)?;
            let u_x = diff(arena, full, x, budget)?;
            let u_xx = diff(arena, u_x, x, budget)?;
            let c2 = arena.pow(param_id, two, budget)?;
            let rhs = arena.mul(vec![c2, u_xx], budget)?;
            let res = arena.sub(u_tt, rhs, budget)?;
            (temporal, full, res)
        }
        PdeKind::LaplaceRect2D => {
            // u_xx + u_yy = 0 -> exp(-k * y) * spatial(x)
            let ky = arena.mul(vec![k_pi, vy], budget)?;
            let neg_ky = arena.neg(ky, budget)?;
            let temporal = arena.unary(UnaryOp::Exp, neg_ky, budget)?;
            let full = arena.mul(vec![amp_id, spatial, temporal], budget)?;
            let u_x = diff(arena, full, x, budget)?;
            let u_xx = diff(arena, u_x, x, budget)?;
            let u_y = diff(arena, full, y, budget)?;
            let u_yy = diff(arena, u_y, y, budget)?;
            let res = arena.add(vec![u_xx, u_yy], budget)?;
            (temporal, full, res)
        }
    };

    let full_expr = simplify_identities(arena, raw_full, budget)?.final_expr;
    let res_simp = simplify_identities(arena, residual_raw, budget)?.final_expr;
    let pde_residual_zero = matches!(arena.node(res_simp), ExprNode::Rat(r) if r.is_zero());

    Ok(PdeModeSolution {
        eigenvalue,
        spatial,
        temporal,
        full_expr,
        pde_residual_zero,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heat_wave_and_laplace_modes_verify_zero_residual() {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();

        let heat = solve_pde_mode(
            &mut arena,
            PdeKind::Heat1D,
            &ExactRat::from_i64(2),
            &ExactRat::one(),
            BoundaryCond::DirichletZero,
            3,
            &ExactRat::from_i64(5),
            &mut budget,
        )
        .unwrap();
        assert!(heat.pde_residual_zero);

        let wave = solve_pde_mode(
            &mut arena,
            PdeKind::Wave1D,
            &ExactRat::from_i64(3),
            &ExactRat::from_i64(2),
            BoundaryCond::DirichletZero,
            2,
            &ExactRat::one(),
            &mut budget,
        )
        .unwrap();
        assert!(wave.pde_residual_zero);

        let lap = solve_pde_mode(
            &mut arena,
            PdeKind::LaplaceRect2D,
            &ExactRat::one(),
            &ExactRat::one(),
            BoundaryCond::NeumannZero,
            2,
            &ExactRat::from_i64(4),
            &mut budget,
        )
        .unwrap();
        assert!(lap.pde_residual_zero);

        // Neumann n = 0 fundamental constant mode is valid (eigenvalue 0, residual 0)
        let n0 = solve_pde_mode(
            &mut arena,
            PdeKind::Heat1D,
            &ExactRat::from_i64(2),
            &ExactRat::one(),
            BoundaryCond::NeumannZero,
            0,
            &ExactRat::from_i64(7),
            &mut budget,
        )
        .unwrap();
        assert!(n0.pde_residual_zero);
        assert_eq!(n0.eigenvalue, arena.int(0, &mut budget).unwrap());
        assert_eq!(n0.full_expr, arena.int(7, &mut budget).unwrap());

        // Dirichlet n = 0 remains invalid
        assert!(solve_pde_mode(
            &mut arena,
            PdeKind::Heat1D,
            &ExactRat::from_i64(2),
            &ExactRat::one(),
            BoundaryCond::DirichletZero,
            0,
            &ExactRat::from_i64(7),
            &mut budget,
        ).is_err());
    }
}
