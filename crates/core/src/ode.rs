use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ast::{ExprArena, ExprId, SymId, UnaryOp};
use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::identities::simplify_identities;
use crate::linalg::{ExactMatrix, LinearSolution, solve_linear_system};
use crate::num::ExactRat;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OdeForcing {
    Zero,
    Constant(ExactRat),
    Exp { coeff: ExactRat, rate: ExactRat },
    Cos { coeff: ExactRat, omega: ExactRat },
    Sin { coeff: ExactRat, omega: ExactRat },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ode2Solution {
    pub regime: &'static str,
    pub general_expr: ExprId,
    pub particular_expr: ExprId,
    pub y_expr: ExprId,
    pub steps: Vec<String>,
}

/// Exact symbolic solver for 2nd-order constant-coefficient linear ODE IVPs:
/// `a*y''(t) + b*y'(t) + c*y(t) = forcing(t)`, `y(0) = y0`, `y'(0) = dy0`.
#[allow(clippy::too_many_arguments)]
pub fn solve_ode2_const_coeff(
    arena: &mut ExprArena,
    a: &ExactRat,
    b: &ExactRat,
    c: &ExactRat,
    y0: &ExactRat,
    dy0: &ExactRat,
    t_sym: SymId,
    forcing: &OdeForcing,
    budget: &mut Budget,
) -> QedxResult<Ode2Solution> {
    if a.is_zero() {
        return Err(QedxError::DomainError("leading ODE coefficient 'a' must be non-zero"));
    }

    let t = arena.sym_var(t_sym, budget)?;
    let two = ExactRat::from_i32(2);
    let four = ExactRat::from_i32(4);
    let disc = b
        .mul(b, budget)?
        .sub(&four.mul(a, budget)?.mul(c, budget)?, budget)?;
    let two_a = two.mul(a, budget)?;

    // Build basis (y1, y2) and initial values at t = 0: (y1(0), y1'(0)), (y2(0), y2'(0))
    let (regime, y1, y2, y1_0, dy1_0, y2_0, dy2_0, char_note) = if disc.is_zero() {
        let r = b.neg(budget)?.div(&two_a, budget)?;
        let exp_rt = build_exp_rt(arena, &r, t, budget)?;
        let y2_e = arena.mul(vec![t, exp_rt], budget)?;
        (
            "repeated_real",
            exp_rt,
            y2_e,
            ExactRat::one(),
            r.clone(),
            ExactRat::zero(),
            ExactRat::one(),
            format!("Characteristic Δ = 0 => repeated root r = {r}"),
        )
    } else if !disc.is_neg() {
        let Some(s) = rat_exact_sqrt(&disc, budget)? else {
            return Err(QedxError::DomainError(
                "irrational real characteristic roots not yet supported for exact IVP linear solve",
            ));
        };
        let r1 = b.neg(budget)?.sub(&s, budget)?.div(&two_a, budget)?;
        let r2 = b.neg(budget)?.add(&s, budget)?.div(&two_a, budget)?;
        let y1_e = build_exp_rt(arena, &r1, t, budget)?;
        let y2_e = build_exp_rt(arena, &r2, t, budget)?;
        (
            "distinct_real",
            y1_e,
            y2_e,
            ExactRat::one(),
            r1.clone(),
            ExactRat::one(),
            r2.clone(),
            format!("Characteristic Δ = {disc} > 0 => distinct real roots r1 = {r1}, r2 = {r2}"),
        )
    } else {
        let neg_disc = disc.neg(budget)?;
        let four_a2 = two_a.mul(&two_a, budget)?;
        let beta_sq = neg_disc.div(&four_a2, budget)?;
        let Some(beta) = rat_exact_sqrt(&beta_sq, budget)? else {
            return Err(QedxError::DomainError(
                "irrational imaginary frequency sqrt(-Δ)/(2a) not yet rationalized",
            ));
        };
        let alpha = b.neg(budget)?.div(&two_a, budget)?;
        let bw_t = scale_t(arena, &beta, t, budget)?;
        let cos_bt = arena.unary(UnaryOp::Cos, bw_t, budget)?;
        let sin_bt = arena.unary(UnaryOp::Sin, bw_t, budget)?;
        let (y1_e, y2_e) = if alpha.is_zero() {
            (cos_bt, sin_bt)
        } else {
            let env = build_exp_rt(arena, &alpha, t, budget)?;
            (
                arena.mul(vec![env, cos_bt], budget)?,
                arena.mul(vec![env, sin_bt], budget)?,
            )
        };
        (
            "complex_conjugate",
            y1_e,
            y2_e,
            ExactRat::one(),
            alpha.clone(),
            ExactRat::zero(),
            beta.clone(),
            format!("Characteristic Δ = {disc} < 0 => roots {alpha} ± {beta}*i"),
        )
    };

    // Compute exact particular solution yp(t) and its initial values (yp(0), yp'(0))
    let (yp_expr, yp_0, dyp_0, part_note) =
        compute_particular(arena, a, b, c, t, forcing, budget)?;

    let target_0 = y0.sub(&yp_0, budget)?;
    let target_d0 = dy0.sub(&dyp_0, budget)?;
    let mut mat = ExactMatrix::zeros(2, 2);
    mat.set(0, 0, y1_0);
    mat.set(0, 1, y2_0);
    mat.set(1, 0, dy1_0);
    mat.set(1, 1, dy2_0);
    let LinearSolution::Unique(coeffs) =
        solve_linear_system(&mat, &[target_0, target_d0], budget)?
    else {
        return Err(QedxError::DomainError("singular homogeneous Wronskian at t=0"));
    };

    let c1 = coeffs[0].clone();
    let c2 = coeffs[1].clone();
    let c1_e = arena.rat(c1.clone(), budget)?;
    let c2_e = arena.rat(c2.clone(), budget)?;
    let t1 = arena.mul(vec![c1_e, y1], budget)?;
    let t2 = arena.mul(vec![c2_e, y2], budget)?;
    let yh_raw = arena.add(vec![t1, t2], budget)?;
    let general_expr = simplify_identities(arena, yh_raw, budget)?.final_expr;
    let particular_expr = simplify_identities(arena, yp_expr, budget)?.final_expr;
    let y_raw = arena.add(vec![general_expr, particular_expr], budget)?;
    let y_expr = simplify_identities(arena, y_raw, budget)?.final_expr;

    let steps = vec![
        char_note,
        part_note,
        format!("Apply IVP y(0) = {y0}, y'(0) = {dy0} => C1 = {c1}, C2 = {c2}"),
    ];

    Ok(Ode2Solution {
        regime,
        general_expr,
        particular_expr,
        y_expr,
        steps,
    })
}

fn compute_particular(
    arena: &mut ExprArena,
    a: &ExactRat,
    b: &ExactRat,
    c: &ExactRat,
    t: ExprId,
    forcing: &OdeForcing,
    budget: &mut Budget,
) -> QedxResult<(ExprId, ExactRat, ExactRat, String)> {
    match forcing {
        OdeForcing::Zero => Ok((
            arena.int(0, budget)?,
            ExactRat::zero(),
            ExactRat::zero(),
            String::from("Homogeneous equation => y_p(t) = 0"),
        )),
        OdeForcing::Constant(k) => {
            if k.is_zero() {
                return Ok((
                    arena.int(0, budget)?,
                    ExactRat::zero(),
                    ExactRat::zero(),
                    String::from("y_p(t) = 0"),
                ));
            }
            if !c.is_zero() {
                let yp_val = k.div(c, budget)?;
                let e = arena.rat(yp_val.clone(), budget)?;
                return Ok((
                    e,
                    yp_val.clone(),
                    ExactRat::zero(),
                    format!("Undetermined constant: y_p = {k}/{c} = {yp_val}"),
                ));
            }
            if !b.is_zero() {
                let slope = k.div(b, budget)?;
                let e = scale_t(arena, &slope, t, budget)?;
                return Ok((
                    e,
                    ExactRat::zero(),
                    slope.clone(),
                    format!("Resonant constant forcing (c=0): y_p(t) = {slope}*t"),
                ));
            }
            let two = ExactRat::from_i32(2);
            let coeff = k.div(&two.mul(a, budget)?, budget)?;
            let c_e = arena.rat(coeff.clone(), budget)?;
            let two_i = arena.int(2, budget)?;
            let t2 = arena.pow(t, two_i, budget)?;
            let e = arena.mul(vec![c_e, t2], budget)?;
            Ok((
                e,
                ExactRat::zero(),
                ExactRat::zero(),
                format!("Double-resonant constant forcing (b=c=0): y_p(t) = {coeff}*t^2"),
            ))
        }
        OdeForcing::Exp { coeff, rate } => {
            if coeff.is_zero() {
                return Ok((
                    arena.int(0, budget)?,
                    ExactRat::zero(),
                    ExactRat::zero(),
                    String::from("y_p(t) = 0"),
                ));
            }
            // P(r) = a*r^2 + b*r + c
            let r2 = rate.mul(rate, budget)?;
            let p_val = a
                .mul(&r2, budget)?
                .add(&b.mul(rate, budget)?, budget)?
                .add(c, budget)?;
            let exp_rt = build_exp_rt(arena, rate, t, budget)?;
            if !p_val.is_zero() {
                let amp = coeff.div(&p_val, budget)?;
                let amp_e = arena.rat(amp.clone(), budget)?;
                let e = arena.mul(vec![amp_e, exp_rt], budget)?;
                return Ok((
                    e,
                    amp.clone(),
                    amp.mul(rate, budget)?,
                    format!("Undetermined exp: A = {coeff}/P({rate}) = {amp}"),
                ));
            }
            // P'(r) = 2*a*r + b
            let dp_val = ExactRat::from_i32(2).mul(a, budget)?.mul(rate, budget)?.add(b, budget)?;
            if !dp_val.is_zero() {
                let amp = coeff.div(&dp_val, budget)?;
                let amp_e = arena.rat(amp.clone(), budget)?;
                let e = arena.mul(vec![amp_e, t, exp_rt], budget)?;
                return Ok((
                    e,
                    ExactRat::zero(),
                    amp.clone(),
                    format!("Resonant exp (order 1): y_p(t) = {amp}*t*exp({rate}*t)"),
                ));
            }
            let two = ExactRat::from_i32(2);
            let amp = coeff.div(&two.mul(a, budget)?, budget)?;
            let amp_e = arena.rat(amp.clone(), budget)?;
            let two_i = arena.int(2, budget)?;
            let t2 = arena.pow(t, two_i, budget)?;
            let e = arena.mul(vec![amp_e, t2, exp_rt], budget)?;
            Ok((
                e,
                ExactRat::zero(),
                ExactRat::zero(),
                format!("Double-resonant exp: y_p(t) = {amp}*t^2*exp({rate}*t)"),
            ))
        }
        OdeForcing::Cos { coeff, omega } | OdeForcing::Sin { coeff, omega } => {
            if coeff.is_zero() {
                return Ok((
                    arena.int(0, budget)?,
                    ExactRat::zero(),
                    ExactRat::zero(),
                    String::from("y_p(t) = 0"),
                ));
            }
            let w2 = omega.mul(omega, budget)?;
            let diag = c.sub(&a.mul(&w2, budget)?, budget)?;
            let off = b.mul(omega, budget)?;
            let mut m = ExactMatrix::zeros(2, 2);
            m.set(0, 0, diag.clone());
            m.set(0, 1, off.clone());
            m.set(1, 0, off.neg(budget)?);
            m.set(1, 1, diag);
            let rhs = if matches!(forcing, OdeForcing::Cos { .. }) {
                [coeff.clone(), ExactRat::zero()]
            } else {
                [ExactRat::zero(), coeff.clone()]
            };
            let LinearSolution::Unique(ab) = solve_linear_system(&m, &rhs, budget)? else {
                return Err(QedxError::DomainError(
                    "resonant sinusoidal forcing requires t*cos/sin ansatz",
                ));
            };
            let a_c = ab[0].clone();
            let b_c = ab[1].clone();
            let wt = scale_t(arena, omega, t, budget)?;
            let cos_wt = arena.unary(UnaryOp::Cos, wt, budget)?;
            let sin_wt = arena.unary(UnaryOp::Sin, wt, budget)?;
            let ac_e = arena.rat(a_c.clone(), budget)?;
            let bc_e = arena.rat(b_c.clone(), budget)?;
            let term1 = arena.mul(vec![ac_e, cos_wt], budget)?;
            let term2 = arena.mul(vec![bc_e, sin_wt], budget)?;
            let yp = arena.add(vec![term1, term2], budget)?;
            let dyp_0 = b_c.mul(omega, budget)?;
            Ok((
                yp,
                a_c.clone(),
                dyp_0,
                format!("Harmonic forcing: y_p(t) = {a_c}*cos({omega}*t) + {b_c}*sin({omega}*t)"),
            ))
        }
    }
}

fn scale_t(arena: &mut ExprArena, coeff: &ExactRat, t: ExprId, budget: &mut Budget) -> QedxResult<ExprId> {
    if coeff.is_one() {
        Ok(t)
    } else if coeff.is_zero() {
        arena.int(0, budget)
    } else {
        let ce = arena.rat(coeff.clone(), budget)?;
        arena.mul(vec![ce, t], budget)
    }
}

fn build_exp_rt(
    arena: &mut ExprArena,
    r: &ExactRat,
    t: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    if r.is_zero() {
        arena.int(1, budget)
    } else {
        let rt = scale_t(arena, r, t, budget)?;
        arena.unary(UnaryOp::Exp, rt, budget)
    }
}

fn rat_exact_sqrt(q: &ExactRat, budget: &mut Budget) -> QedxResult<Option<ExactRat>> {
    if q.is_neg() {
        return Ok(None);
    }
    if q.is_zero() {
        return Ok(Some(ExactRat::zero()));
    }
    let n = q.num();
    let d = q.den();
    let sn = n.isqrt(budget)?;
    let sd = d.isqrt(budget)?;
    if sn.mul(&sn, budget)? == n && sd.mul(&sd, budget)? == d {
        Ok(Some(ExactRat::new(sn, sd, budget)?))
    } else {
        Ok(None)
    }
}
