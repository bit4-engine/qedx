use alloc::string::String;
use alloc::vec;

use qedx_core::{Budget, ExactRat, ExprArena, ExprId, SymId, UnaryOp, simplify};

use crate::formula_graph::PhysError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RcCircuitSolution {
    pub tau_s: ExactRat,
    pub voltage_expr: ExprId,
    pub current_expr: ExprId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShoSolution {
    pub omega_sq: ExactRat,
    pub omega_expr: ExprId,
    pub period_expr: ExprId,
    pub position_expr: ExprId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RlcDamping {
    Underdamped,
    CriticallyDamped,
    Overdamped,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RlcAnalysis {
    pub damping: RlcDamping,
    pub alpha: ExactRat,
    pub omega0_sq: ExactRat,
    pub discriminant: ExactRat,
}

/// Exact symbolic RC charging ODE solution (`R * C * dV/dt + V = V0`, `V(0) = 0`):
/// `V(t) = V0 * (1 - exp(-t / (R*C)))`, `I(t) = (V0 / R) * exp(-t / (R*C))`.
pub fn solve_rc_charging(
    arena: &mut ExprArena,
    r_ohm: &ExactRat,
    c_farad: &ExactRat,
    v0_volt: &ExactRat,
    t_sym: SymId,
    budget: &mut Budget,
) -> Result<RcCircuitSolution, PhysError> {
    if r_ohm.is_neg() || r_ohm.is_zero() || c_farad.is_neg() || c_farad.is_zero() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "R and C must be strictly positive",
        )));
    }
    let tau = r_ohm.mul(c_farad, budget)?;
    let t = arena.sym_var(t_sym, budget)?;
    let neg_inv_tau = arena.rat(tau.inv(budget)?.neg(budget)?, budget)?;
    let arg = arena.mul(vec![neg_inv_tau, t], budget)?;
    let exp_term = arena.unary(UnaryOp::Exp, arg, budget)?;

    let one = arena.int(1, budget)?;
    let bracket = arena.sub(one, exp_term, budget)?;
    let v0_e = arena.rat(v0_volt.clone(), budget)?;
    let v_raw = arena.mul(vec![v0_e, bracket], budget)?;
    let voltage_expr = simplify(arena, v_raw, budget)?.final_expr;

    let i0 = arena.rat(v0_volt.div(r_ohm, budget)?, budget)?;
    let i_raw = arena.mul(vec![i0, exp_term], budget)?;
    let current_expr = simplify(arena, i_raw, budget)?.final_expr;

    Ok(RcCircuitSolution {
        tau_s: tau,
        voltage_expr,
        current_expr,
    })
}

/// Exact symbolic RC discharging ODE solution (`R * C * dV/dt + V = 0`, `V(0) = V0`):
/// `V(t) = V0 * exp(-t / (R*C))`.
pub fn solve_rc_discharging(
    arena: &mut ExprArena,
    r_ohm: &ExactRat,
    c_farad: &ExactRat,
    v0_volt: &ExactRat,
    t_sym: SymId,
    budget: &mut Budget,
) -> Result<RcCircuitSolution, PhysError> {
    if r_ohm.is_neg() || r_ohm.is_zero() || c_farad.is_neg() || c_farad.is_zero() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "R and C must be strictly positive",
        )));
    }
    let tau = r_ohm.mul(c_farad, budget)?;
    let t = arena.sym_var(t_sym, budget)?;
    let neg_inv_tau = arena.rat(tau.inv(budget)?.neg(budget)?, budget)?;
    let arg = arena.mul(vec![neg_inv_tau, t], budget)?;
    let exp_term = arena.unary(UnaryOp::Exp, arg, budget)?;

    let v0_e = arena.rat(v0_volt.clone(), budget)?;
    let v_raw = arena.mul(vec![v0_e, exp_term], budget)?;
    let voltage_expr = simplify(arena, v_raw, budget)?.final_expr;

    let i0 = arena.rat(v0_volt.div(r_ohm, budget)?.neg(budget)?, budget)?;
    let i_raw = arena.mul(vec![i0, exp_term], budget)?;
    let current_expr = simplify(arena, i_raw, budget)?.final_expr;

    Ok(RcCircuitSolution {
        tau_s: tau,
        voltage_expr,
        current_expr,
    })
}

/// Exact symbolic Simple Harmonic Oscillator (`m * x''(t) + k * x(t) = 0`,
/// `x(0) = x0`, `x'(0) = v0`):
/// `x(t) = x0 * cos(omega*t) + (v0 / omega) * sin(omega*t)`.
pub fn solve_harmonic_oscillator(
    arena: &mut ExprArena,
    mass_kg: &ExactRat,
    spring_k: &ExactRat,
    x0: &ExactRat,
    v0: &ExactRat,
    t_sym: SymId,
    budget: &mut Budget,
) -> Result<ShoSolution, PhysError> {
    if mass_kg.is_neg() || mass_kg.is_zero() || spring_k.is_neg() || spring_k.is_zero() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "mass m and spring constant k must be strictly positive",
        )));
    }
    let omega_sq = spring_k.div(mass_kg, budget)?;
    let omega_sq_e = arena.rat(omega_sq.clone(), budget)?;
    let omega_raw = arena.unary(UnaryOp::Sqrt, omega_sq_e, budget)?;
    let omega_expr = simplify(arena, omega_raw, budget)?.final_expr;

    let two = arena.int(2, budget)?;
    let pi = arena.sym_const(qedx_core::ConstKind::Pi, budget)?;
    let inv_omega_sq_e = arena.rat(mass_kg.div(spring_k, budget)?, budget)?;
    let sqrt_mk = arena.unary(UnaryOp::Sqrt, inv_omega_sq_e, budget)?;
    let period_raw = arena.mul(vec![two, pi, sqrt_mk], budget)?;
    let period_expr = simplify(arena, period_raw, budget)?.final_expr;

    let t = arena.sym_var(t_sym, budget)?;
    let wt = arena.mul(vec![omega_expr, t], budget)?;
    let cos_wt = arena.unary(UnaryOp::Cos, wt, budget)?;
    let sin_wt = arena.unary(UnaryOp::Sin, wt, budget)?;

    let x0_e = arena.rat(x0.clone(), budget)?;
    let t1 = arena.mul(vec![x0_e, cos_wt], budget)?;
    let v0_e = arena.rat(v0.clone(), budget)?;
    let amp2 = arena.div(v0_e, omega_expr, budget)?;
    let t2 = arena.mul(vec![amp2, sin_wt], budget)?;
    let pos_raw = arena.add(vec![t1, t2], budget)?;
    let position_expr = simplify(arena, pos_raw, budget)?.final_expr;

    Ok(ShoSolution {
        omega_sq,
        omega_expr,
        period_expr,
        position_expr,
    })
}

/// Exact RLC series damping classification using `Delta = R^2 - 4*L/C`.
pub fn classify_rlc(
    r_ohm: &ExactRat,
    l_henry: &ExactRat,
    c_farad: &ExactRat,
    budget: &mut Budget,
) -> Result<RlcAnalysis, PhysError> {
    if r_ohm.is_neg() || l_henry.is_neg() || l_henry.is_zero() || c_farad.is_neg() || c_farad.is_zero()
    {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "RLC requires R >= 0, L > 0, C > 0",
        )));
    }
    let two_l = ExactRat::from_i32(2).mul(l_henry, budget)?;
    let alpha = r_ohm.div(&two_l, budget)?;
    let omega0_sq = l_henry.mul(c_farad, budget)?.inv(budget)?;
    let disc = r_ohm
        .mul(r_ohm, budget)?
        .sub(&ExactRat::from_i32(4).mul(l_henry, budget)?.div(c_farad, budget)?, budget)?;

    let damping = if disc.is_zero() {
        RlcDamping::CriticallyDamped
    } else if disc.is_neg() {
        RlcDamping::Underdamped
    } else {
        RlcDamping::Overdamped
    };

    Ok(RlcAnalysis {
        damping,
        alpha,
        omega0_sq,
        discriminant: disc,
    })
}
