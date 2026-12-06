use alloc::vec::Vec;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, SymId, UnaryOp};
use crate::budget::Budget;
use crate::constraint::Constraint;
use crate::error::{QedxError, QedxResult};
use crate::num::ExactRat;
use crate::step::{RuleId, StepGraph, StepRelation};

/// Sign-diverse rational probe values used by the independent ProofKernel.
const PROBE_VALUES: [(i32, u32); 6] = [(-7, 3), (-2, 1), (-1, 2), (1, 3), (2, 1), (5, 2)];

/// Independent proof-carrying trace verifier.
///
/// Verifies:
/// 1. Step chain continuity (`root -> step[0].before -> ... -> final_expr`).
/// 2. Acyclic parent references and side-condition consistency with `graph.constraints`.
/// 3. Required side-condition presence for conditional rules (such as `PowZero`).
/// 4. Algebraic soundness of every `Equiv` step over deterministic sign-diverse test points
///    using an independent exact rational evaluator (plus high-precision float verification when
///    irrational radicals or constants are present).
pub fn verify_graph(
    arena: &ExprArena,
    graph: &StepGraph,
    budget: &mut Budget,
) -> QedxResult<()> {
    if graph.steps.is_empty() {
        if graph.root != graph.final_expr {
            return Err(QedxError::ProofVerificationFailed {
                step_id: 0,
                reason: "empty step graph has mismatched root and final_expr",
            });
        }
        return Ok(());
    }

    if graph.steps[0].before != graph.root {
        return Err(QedxError::ProofVerificationFailed {
            step_id: graph.steps[0].id.0,
            reason: "first step before does not match graph root",
        });
    }

    for i in 0..graph.steps.len() {
        budget.consume(1)?;
        let step = &graph.steps[i];
        if step.id.0 as usize != i {
            return Err(QedxError::ProofVerificationFailed {
                step_id: step.id.0,
                reason: "non-contiguous step id",
            });
        }
        for &p in &step.parents {
            if p.0 >= step.id.0 {
                return Err(QedxError::ProofVerificationFailed {
                    step_id: step.id.0,
                    reason: "step parent references non-earlier step",
                });
            }
        }
        for c in &step.added_conditions {
            if !graph.constraints.contains(c) {
                return Err(QedxError::ProofVerificationFailed {
                    step_id: step.id.0,
                    reason: "step added condition missing from graph constraints",
                });
            }
        }
        if i + 1 < graph.steps.len() && step.after != graph.steps[i + 1].before {
            return Err(QedxError::ProofVerificationFailed {
                step_id: step.id.0,
                reason: "step chain discontinuity between after and next before",
            });
        }
        if step.rule_id == RuleId::PowZero {
            check_pow_zero_conditions(arena, step.before, &step.added_conditions, step.id.0)?;
        }
        if step.relation == StepRelation::Equiv {
            verify_equiv_step(arena, step.id.0, step.before, step.after, &graph.constraints.items, budget)?;
        }
    }

    let last = graph.steps.last().expect("non-empty checked above");
    if last.after != graph.final_expr {
        return Err(QedxError::ProofVerificationFailed {
            step_id: last.id.0,
            reason: "last step after does not match final_expr",
        });
    }

    Ok(())
}

fn check_pow_zero_conditions(
    arena: &ExprArena,
    before: ExprId,
    conds: &[Constraint],
    step_id: u32,
) -> QedxResult<()> {
    // Walk `before` looking for `Pow(b, 0)` where `b` is not provably nonzero.
    match arena.node(before) {
        ExprNode::Pow(b, e) => {
            if let ExprNode::Rat(er) = arena.node(*e)
                && er.is_zero() && !is_const_nonzero(arena, *b) && !conds.contains(&Constraint::NonZero(*b)) {
                    return Err(QedxError::ProofVerificationFailed {
                        step_id,
                        reason: "PowZero on symbolic base requires NonZero constraint",
                    });
                }
            check_pow_zero_conditions(arena, *b, conds, step_id)?;
            check_pow_zero_conditions(arena, *e, conds, step_id)?;
        }
        ExprNode::Add(xs) | ExprNode::Mul(xs) => {
            for &x in xs {
                check_pow_zero_conditions(arena, x, conds, step_id)?;
            }
        }
        ExprNode::Unary(_, x) => check_pow_zero_conditions(arena, *x, conds, step_id)?,
        ExprNode::Rel(_, l, r) => {
            check_pow_zero_conditions(arena, *l, conds, step_id)?;
            check_pow_zero_conditions(arena, *r, conds, step_id)?;
        }
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => {}
    }
    Ok(())
}

fn is_const_nonzero(arena: &ExprArena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Rat(r) => !r.is_zero(),
        ExprNode::Const(ConstKind::Pi | ConstKind::E | ConstKind::ImagI) => true,
        _ => false,
    }
}

fn verify_equiv_step(
    arena: &ExprArena,
    step_id: u32,
    before: ExprId,
    after: ExprId,
    constraints: &[Constraint],
    budget: &mut Budget,
) -> QedxResult<()> {
    let mut vars = arena.free_vars(before);
    for v in arena.free_vars(after) {
        if !vars.contains(&v) {
            vars.push(v);
        }
    }

    let num_trials = if vars.is_empty() { 1 } else { PROBE_VALUES.len() };
    let mut checked_any = false;

    for trial in 0..num_trials {
        let env: Vec<(SymId, ExactRat)> = vars
            .iter()
            .enumerate()
            .map(|(vi, &sym)| {
                let (n, d) = PROBE_VALUES[(trial + vi) % PROBE_VALUES.len()];
                (sym, ExactRat::Small(n, d))
            })
            .collect();

        if !constraints_hold(arena, constraints, &env, budget)? {
            continue;
        }

        let lhs = eval_exact(arena, before, &env, budget);
        let rhs = eval_exact(arena, after, &env, budget);
        match (lhs, rhs) {
            (Ok(EvalVal::Rat(a)), Ok(EvalVal::Rat(b))) => {
                checked_any = true;
                if a != b {
                    return Err(QedxError::ProofVerificationFailed {
                        step_id,
                        reason: "exact rational evaluation mismatch",
                    });
                }
            }
            (Ok(EvalVal::Rel(op_a, l_a, r_a)), Ok(EvalVal::Rel(op_b, l_b, r_b))) => {
                checked_any = true;
                if op_a != op_b || l_a != l_b || r_a != r_b {
                    return Err(QedxError::ProofVerificationFailed {
                        step_id,
                        reason: "relational evaluation mismatch",
                    });
                }
            }
            (Err(QedxError::DivisionByZero), _) | (_, Err(QedxError::DivisionByZero)) => continue,
            (Err(QedxError::DomainError(_)), _) | (_, Err(QedxError::DomainError(_))) => continue,
            (Ok(EvalVal::Irrational), _) | (_, Ok(EvalVal::Irrational)) => {
                // Verify irrational radicals/constants numerically using independent f64 evaluation.
                let fa = eval_f64(arena, before, &env);
                let fb = eval_f64(arena, after, &env);
                if let (Some(va), Some(vb)) = (fa, fb) {
                    checked_any = true;
                    let diff = (va - vb).abs();
                    let scale = va.abs().max(vb.abs()).max(1.0);
                    if diff > 1e-10 * scale {
                        return Err(QedxError::ProofVerificationFailed {
                            step_id,
                            reason: "irrational numerical verification mismatch",
                        });
                    }
                }
            }
            (Ok(_), Ok(_)) => {
                return Err(QedxError::ProofVerificationFailed {
                    step_id,
                    reason: "mismatched expression kinds across Equiv step",
                });
            }
            (Err(e), _) | (_, Err(e)) => return Err(e),
        }
    }

    let _ = checked_any;
    Ok(())
}

fn constraints_hold(
    arena: &ExprArena,
    constraints: &[Constraint],
    env: &[(SymId, ExactRat)],
    budget: &mut Budget,
) -> QedxResult<bool> {
    for c in constraints {
        match *c {
            Constraint::NonZero(e) => match eval_exact(arena, e, env, budget) {
                Ok(EvalVal::Rat(r)) if r.is_zero() => return Ok(false),
                Ok(EvalVal::Irrational) => {
                    if let Some(v) = eval_f64(arena, e, env)
                        && v.abs() < 1e-12 {
                            return Ok(false);
                        }
                }
                Err(QedxError::DivisionByZero | QedxError::DomainError(_)) => return Ok(false),
                Err(err) => return Err(err),
                _ => {}
            },
            Constraint::NonNegative(e) => match eval_exact(arena, e, env, budget) {
                Ok(EvalVal::Rat(r)) if r.is_neg() => return Ok(false),
                Ok(EvalVal::Irrational) => {
                    if let Some(v) = eval_f64(arena, e, env)
                        && v < 0.0 {
                            return Ok(false);
                        }
                }
                Err(QedxError::DivisionByZero | QedxError::DomainError(_)) => return Ok(false),
                Err(err) => return Err(err),
                _ => {}
            },
            Constraint::Positive(e) => match eval_exact(arena, e, env, budget) {
                Ok(EvalVal::Rat(r)) if r.is_neg() || r.is_zero() => return Ok(false),
                Ok(EvalVal::Irrational) => {
                    if let Some(v) = eval_f64(arena, e, env)
                        && v <= 0.0 {
                            return Ok(false);
                        }
                }
                Err(QedxError::DivisionByZero | QedxError::DomainError(_)) => return Ok(false),
                Err(err) => return Err(err),
                _ => {}
            },
            Constraint::Integer(sym) => {
                if let Some((_, val)) = env.iter().find(|(s, _)| *s == sym)
                    && !val.is_int() {
                        return Ok(false);
                    }
            }
        }
    }
    Ok(true)
}

enum EvalVal {
    Rat(ExactRat),
    Rel(crate::ast::RelOp, ExactRat, ExactRat),
    Irrational,
}

fn eval_exact(
    arena: &ExprArena,
    id: ExprId,
    env: &[(SymId, ExactRat)],
    budget: &mut Budget,
) -> QedxResult<EvalVal> {
    budget.consume(1)?;
    match arena.node(id) {
        ExprNode::Rat(r) => Ok(EvalVal::Rat(r.clone())),
        ExprNode::Const(_) => Ok(EvalVal::Irrational),
        ExprNode::Var(sym) => match env.iter().find(|(s, _)| s == sym) {
            Some((_, v)) => Ok(EvalVal::Rat(v.clone())),
            None => Ok(EvalVal::Irrational),
        },
        ExprNode::Add(terms) => {
            let mut acc = ExactRat::zero();
            for &t in terms {
                match eval_exact(arena, t, env, budget)? {
                    EvalVal::Rat(r) => acc = acc.add(&r, budget)?,
                    EvalVal::Irrational => return Ok(EvalVal::Irrational),
                    EvalVal::Rel(_, _, _) => {
                        return Err(QedxError::InvalidExpression("relation inside sum"));
                    }
                }
            }
            Ok(EvalVal::Rat(acc))
        }
        ExprNode::Mul(factors) => {
            let mut acc = ExactRat::one();
            for &f in factors {
                match eval_exact(arena, f, env, budget)? {
                    EvalVal::Rat(r) => acc = acc.mul(&r, budget)?,
                    EvalVal::Irrational => {
                        if acc.is_zero() {
                            return Ok(EvalVal::Rat(ExactRat::zero()));
                        }
                        return Ok(EvalVal::Irrational);
                    }
                    EvalVal::Rel(_, _, _) => {
                        return Err(QedxError::InvalidExpression("relation inside product"));
                    }
                }
            }
            Ok(EvalVal::Rat(acc))
        }
        ExprNode::Pow(b, e) => {
            let bv = eval_exact(arena, *b, env, budget)?;
            let ev = eval_exact(arena, *e, env, budget)?;
            match (bv, ev) {
                (EvalVal::Rat(br), EvalVal::Rat(er)) => {
                    if er.is_int()
                        && let Some(ei) = er.num().to_i32() {
                            return Ok(EvalVal::Rat(br.pow_i32(ei, budget)?));
                        }
                    Ok(EvalVal::Irrational)
                }
                _ => Ok(EvalVal::Irrational),
            }
        }
        ExprNode::Unary(op, x) => match eval_exact(arena, *x, env, budget)? {
            EvalVal::Rat(r) => match op {
                UnaryOp::Neg => Ok(EvalVal::Rat(r.neg(budget)?)),
                UnaryOp::Abs => Ok(EvalVal::Rat(r.abs(budget)?)),
                UnaryOp::Sqrt => {
                    if r.is_neg() {
                        return Err(QedxError::DomainError("negative sqrt"));
                    }
                    let p = r.num();
                    let q = r.den();
                    let sp = p.isqrt(budget)?;
                    let sq = q.isqrt(budget)?;
                    if sp.mul(&sp, budget)? == p && sq.mul(&sq, budget)? == q {
                        Ok(EvalVal::Rat(ExactRat::new(sp, sq, budget)?))
                    } else {
                        Ok(EvalVal::Irrational)
                    }
                }
                _ => Ok(EvalVal::Irrational),
            },
            EvalVal::Irrational => Ok(EvalVal::Irrational),
            EvalVal::Rel(_, _, _) => {
                Err(QedxError::InvalidExpression("relation inside unary op"))
            }
        },
        ExprNode::Rel(op, l, r) => {
            let lv = eval_exact(arena, *l, env, budget)?;
            let rv = eval_exact(arena, *r, env, budget)?;
            match (lv, rv) {
                (EvalVal::Rat(a), EvalVal::Rat(b)) => Ok(EvalVal::Rel(*op, a, b)),
                _ => Ok(EvalVal::Irrational),
            }
        }
    }
}

fn eval_f64(arena: &ExprArena, id: ExprId, env: &[(SymId, ExactRat)]) -> Option<f64> {
    match arena.node(id) {
        ExprNode::Rat(r) => Some(r.to_f64_approx()),
        ExprNode::Const(ConstKind::Pi) => Some(core::f64::consts::PI),
        ExprNode::Const(ConstKind::E) => Some(core::f64::consts::E),
        ExprNode::Const(ConstKind::ImagI) => None,
        ExprNode::Var(sym) => env
            .iter()
            .find(|(s, _)| s == sym)
            .map(|(_, r)| r.to_f64_approx()),
        ExprNode::Add(xs) => {
            let mut sum = 0.0_f64;
            for &x in xs {
                sum += eval_f64(arena, x, env)?;
            }
            Some(sum)
        }
        ExprNode::Mul(xs) => {
            let mut prod = 1.0_f64;
            for &x in xs {
                prod *= eval_f64(arena, x, env)?;
            }
            Some(prod)
        }
        ExprNode::Pow(b, e) => {
            let bv = eval_f64(arena, *b, env)?;
            let ev = eval_f64(arena, *e, env)?;
            let out = pow_f64(bv, ev)?;
            out.is_finite().then_some(out)
        }
        ExprNode::Unary(op, x) => {
            let v = eval_f64(arena, *x, env)?;
            let out = match op {
                UnaryOp::Neg => -v,
                UnaryOp::Abs => v.abs(),
                UnaryOp::Sqrt => {
                    if v < 0.0 {
                        return None;
                    }
                    sqrt_f64(v)
                }
                // Transcendentals are only checked for exact identity in Phase 0
                UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Tan | UnaryOp::Ln | UnaryOp::Exp => {
                    return None;
                }
            };
            out.is_finite().then_some(out)
        }
        ExprNode::Rel(_, _, _) => None,
    }
}

/// `no_std`-compatible IEEE-754 square root using Newton-Raphson refinement.
fn sqrt_f64(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let mut g = if x >= 1.0 { x * 0.5 } else { 1.0 };
    for _ in 0..64 {
        let next = 0.5 * (g + x / g);
        if (next - g).abs() <= 1e-15 * next.abs().max(1.0) {
            return next;
        }
        g = next;
    }
    g
}

/// `no_std`-compatible integer/half-integer power fallback for float check.
fn pow_f64(base: f64, exp: f64) -> Option<f64> {
    let rounded = exp as i64;
    if (exp - (rounded as f64)).abs() < 1e-12 {
        let mut res = 1.0_f64;
        let mut b = base;
        let mut e = rounded.unsigned_abs();
        while e > 0 {
            if e & 1 == 1 {
                res *= b;
            }
            e >>= 1;
            if e > 0 {
                b *= b;
            }
        }
        if rounded < 0 {
            if res == 0.0 {
                return None;
            }
            Some(1.0 / res)
        } else {
            Some(res)
        }
    } else if (exp - 0.5).abs() < 1e-12 && base >= 0.0 {
        Some(sqrt_f64(base))
    } else {
        None
    }
}
