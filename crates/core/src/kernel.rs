use alloc::vec::Vec;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, SymId, UnaryOp};
use crate::budget::Budget;
use crate::constraint::Constraint;
use crate::error::{QedxError, QedxResult};
use crate::float_math::{
    Complex64, acos_f64, acosh_f64, asin_f64, asinh_f64, atan_f64, atanh_f64, ceil_f64, cos_f64,
    cosh_f64, cot_f64, csc_f64, exp_f64, factorial_f64, floor_f64, ln_f64, log2_f64, log10_f64,
    pow_f64_strict, round_f64, sec_f64, sign_f64, sin_f64, sinh_f64, sqrt_f64, tan_f64, tanh_f64,
};
use crate::groebner::{MonomialOrder, MultiPoly};
use crate::num::{ExactInt, ExactRat};
use crate::step::{RuleId, StepGraph, StepRelation};

/// Twelve sign-diverse rational probe values (spanning negative/positive fractions and integers)
/// used by the independent ProofKernel.
const PROBE_VALUES: [(i32, u32); 12] = [
    (-17, 5),
    (-13, 5),
    (-7, 3),
    (-2, 1),
    (-3, 4),
    (-1, 3),
    (1, 4),
    (1, 3),
    (3, 2),
    (2, 1),
    (5, 2),
    (3, 1),
];

/// Co-prime strides so multi-variable assignments avoid correlated diagonal probe trajectories.
const PRIME_STRIDES: [usize; 8] = [1, 5, 7, 11, 13, 17, 19, 23];

/// Independent proof-carrying trace verifier.
///
/// Verifies:
/// 1. Step chain continuity (`root -> step[0].before -> ... -> final_expr`).
/// 2. Acyclic parent references and side-condition consistency with `graph.constraints`.
/// 3. Required side-condition presence for conditional rules (such as `PowZero`).
/// 4. Structural rule soundness (`verify_rule_structural`) and non-vacuous algebraic soundness
///    of every `Equiv` step across sign-diverse test points (exact rationals, IEEE-754 real
///    transcendentals, and `Complex64` when imaginary constants appear).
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
        match step.relation {
            StepRelation::Equiv => verify_equiv_step(
                arena,
                step.id.0,
                step.rule_id,
                step.before,
                step.after,
                &graph.constraints.items,
                budget,
            )?,
            _ => {
                return Err(QedxError::ProofVerificationFailed {
                    step_id: step.id.0,
                    reason: "non-Equiv step relation rejected: ProofKernel only certifies verified Equiv steps",
                });
            }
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

/// Structural AST invariant verification for closed algebraic rules, recursing cleanly
/// through identical outer AST context when a rewrite applies to a single subexpression.
fn verify_rule_structural(
    arena: &ExprArena,
    rule_id: RuleId,
    before: ExprId,
    after: ExprId,
) -> bool {
    if before == after {
        return true;
    }

    let direct = match rule_id {
        RuleId::FlattenAssoc => match (arena.node(before), arena.node(after)) {
            (ExprNode::Add(a), ExprNode::Add(b)) => {
                let mut flat = Vec::new();
                for &x in a {
                    if let ExprNode::Add(inner) = arena.node(x) {
                        flat.extend_from_slice(inner);
                    } else {
                        flat.push(x);
                    }
                }
                flat == *b
            }
            (ExprNode::Mul(a), ExprNode::Mul(b)) => {
                let mut flat = Vec::new();
                for &x in a {
                    if let ExprNode::Mul(inner) = arena.node(x) {
                        flat.extend_from_slice(inner);
                    } else {
                        flat.push(x);
                    }
                }
                flat == *b
            }
            _ => false,
        },
        RuleId::SortCanonical => match (arena.node(before), arena.node(after)) {
            (ExprNode::Add(a), ExprNode::Add(b)) | (ExprNode::Mul(a), ExprNode::Mul(b)) => {
                if a.len() != b.len() {
                    return false;
                }
                let mut sorted_a = a.clone();
                let mut sorted_b = b.clone();
                sorted_a.sort_unstable();
                sorted_b.sort_unstable();
                sorted_a == sorted_b
            }
            _ => false,
        },
        RuleId::AddIdentity => {
            if let ExprNode::Add(xs) = arena.node(before) {
                let rem: Vec<ExprId> = xs
                    .iter()
                    .copied()
                    .filter(|&x| !matches!(arena.node(x), ExprNode::Rat(r) if r.is_zero()))
                    .collect();
                if rem.len() < xs.len() {
                    return match rem.as_slice() {
                        [] => matches!(arena.node(after), ExprNode::Rat(r) if r.is_zero()),
                        [single] => *single == after,
                        _ => matches!(arena.node(after), ExprNode::Add(b) if *b == rem),
                    };
                }
            }
            false
        }
        RuleId::MulIdentity => {
            if let ExprNode::Mul(xs) = arena.node(before) {
                let rem: Vec<ExprId> = xs
                    .iter()
                    .copied()
                    .filter(|&x| !matches!(arena.node(x), ExprNode::Rat(r) if r.is_one()))
                    .collect();
                if rem.len() < xs.len() {
                    return match rem.as_slice() {
                        [] => matches!(arena.node(after), ExprNode::Rat(r) if r.is_one()),
                        [single] => *single == after,
                        _ => matches!(arena.node(after), ExprNode::Mul(b) if *b == rem),
                    };
                }
            }
            false
        }
        RuleId::MulZero => {
            if let ExprNode::Mul(xs) = arena.node(before) {
                xs.iter()
                    .any(|&x| matches!(arena.node(x), ExprNode::Rat(r) if r.is_zero()))
                    && matches!(arena.node(after), ExprNode::Rat(r) if r.is_zero())
            } else {
                false
            }
        }
        RuleId::PowOne => {
            if let ExprNode::Pow(b, e) = arena.node(before) {
                (matches!(arena.node(*e), ExprNode::Rat(r) if r.is_one()) && after == *b)
                    || (matches!(arena.node(*b), ExprNode::Rat(r) if r.is_one())
                        && matches!(arena.node(after), ExprNode::Rat(r) if r.is_one()))
            } else {
                false
            }
        }
        RuleId::NegateSimplify => {
            if let ExprNode::Unary(UnaryOp::Neg, inner) = arena.node(before) {
                if let ExprNode::Unary(UnaryOp::Neg, double_inner) = arena.node(*inner) {
                    return *double_inner == after;
                }
                if let (ExprNode::Rat(r), ExprNode::Rat(ar)) = (arena.node(*inner), arena.node(after))
                {
                    return r
                        .neg(&mut Budget::default_native())
                        .is_ok_and(|nr| nr == *ar);
                }
                if let ExprNode::Mul(fs) = arena.node(after)
                    && fs.len() == 2
                    && matches!(arena.node(fs[0]), ExprNode::Rat(r) if *r == ExactRat::from_i32(-1))
                    && fs[1] == *inner
                {
                    return true;
                }
                if let ExprNode::Mul(fs) = arena.node(*inner)
                    && !fs.is_empty()
                    && let ExprNode::Rat(r) = arena.node(fs[0])
                    && let Ok(neg_r) = r.neg(&mut Budget::default_native())
                {
                    if neg_r.is_one() && fs.len() > 1 {
                        if fs.len() == 2 && after == fs[1] {
                            return true;
                        }
                        if let ExprNode::Mul(afs) = arena.node(after)
                            && *afs == fs[1..]
                        {
                            return true;
                        }
                    } else if let ExprNode::Mul(afs) = arena.node(after)
                        && afs.len() == fs.len()
                        && matches!(arena.node(afs[0]), ExprNode::Rat(ar) if *ar == neg_r)
                        && afs[1..] == fs[1..]
                    {
                        return true;
                    }
                }
            }
            false
        }
        RuleId::DivRewrite => {
            if let ExprNode::Mul(xs) = arena.node(before)
                && let Some((pow_idx, q)) = xs.iter().enumerate().find_map(|(idx, &f)| {
                    if let ExprNode::Pow(b, e) = arena.node(f)
                        && matches!(arena.node(*e), ExprNode::Rat(er) if *er == ExactRat::from_i32(-1))
                        && let Some(q_val) = crate::simplify::extract_exact_rat_literal(arena, *b, &mut Budget::default_native())
                        && !q_val.is_zero()
                    {
                        Some((idx, q_val))
                    } else {
                        None
                    }
                })
            {
                let mut local_budget = Budget::default_native();
                if let Some(rat_idx) = xs
                    .iter()
                    .enumerate()
                    .position(|(idx, &f)| idx != pow_idx && matches!(arena.node(f), ExprNode::Rat(_)))
                {
                    if let ExprNode::Rat(p) = arena.node(xs[rat_idx])
                        && let Ok(quot) = p.div(&q, &mut local_budget)
                    {
                        let rest: Vec<ExprId> = xs
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| i != pow_idx && i != rat_idx)
                            .map(|(_, &f)| f)
                            .collect();
                        if rest.is_empty() {
                            return matches!(arena.node(after), ExprNode::Rat(ar) if *ar == quot);
                        }
                        if let ExprNode::Mul(ys) = arena.node(after)
                            && ys.len() + 1 == xs.len()
                        {
                            let new_rat_idx = if pow_idx < rat_idx { rat_idx - 1 } else { rat_idx };
                            if matches!(arena.node(ys[new_rat_idx]), ExprNode::Rat(ar) if *ar == quot)
                            {
                                let y_rest: Vec<ExprId> = ys
                                    .iter()
                                    .enumerate()
                                    .filter(|&(i, _)| i != new_rat_idx)
                                    .map(|(_, &f)| f)
                                    .collect();
                                return y_rest == rest;
                            }
                        }
                    }
                } else if let Ok(inv_q) = ExactRat::one().div(&q, &mut local_budget)
                    && let ExprNode::Mul(ys) = arena.node(after)
                    && ys.len() == xs.len()
                    && matches!(arena.node(ys[0]), ExprNode::Rat(ar) if *ar == inv_q)
                {
                    let rest: Vec<ExprId> = xs
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| i != pow_idx)
                        .map(|(_, &f)| f)
                        .collect();
                    return ys[1..] == rest[..];
                }
            }
            false
        }
        _ => false,
    };

    if direct {
        return true;
    }

    // Recurse when before and after differ at exactly one immediate child position.
    match (arena.node(before), arena.node(after)) {
        (ExprNode::Add(a), ExprNode::Add(b)) | (ExprNode::Mul(a), ExprNode::Mul(b))
            if a.len() == b.len() =>
        {
            let mut diff_idx = None;
            for i in 0..a.len() {
                if a[i] != b[i] {
                    if diff_idx.is_some() {
                        return false;
                    }
                    diff_idx = Some(i);
                }
            }
            diff_idx.is_some_and(|i| verify_rule_structural(arena, rule_id, a[i], b[i]))
        }
        (ExprNode::Pow(b1, e1), ExprNode::Pow(b2, e2)) => {
            if e1 == e2 && b1 != b2 {
                verify_rule_structural(arena, rule_id, *b1, *b2)
            } else if b1 == b2 && e1 != e2 {
                verify_rule_structural(arena, rule_id, *e1, *e2)
            } else {
                false
            }
        }
        (ExprNode::Unary(op1, x1), ExprNode::Unary(op2, x2)) if op1 == op2 && x1 != x2 => {
            verify_rule_structural(arena, rule_id, *x1, *x2)
        }
        (ExprNode::Rel(op1, l1, r1), ExprNode::Rel(op2, l2, r2)) if op1 == op2 => {
            if r1 == r2 && l1 != l2 {
                verify_rule_structural(arena, rule_id, *l1, *l2)
            } else if l1 == l2 && r1 != r2 {
                verify_rule_structural(arena, rule_id, *r1, *r2)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn check_pow_zero_conditions(
    arena: &ExprArena,
    before: ExprId,
    conds: &[Constraint],
    step_id: u32,
) -> QedxResult<()> {
    match arena.node(before) {
        ExprNode::Pow(b, e) => {
            if let ExprNode::Rat(er) = arena.node(*e)
                && er.is_zero()
                && !is_const_nonzero(arena, *b)
                && !conds.contains(&Constraint::NonZero(*b))
            {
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

fn contains_imag_i(arena: &ExprArena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Const(ConstKind::ImagI) => true,
        ExprNode::Add(xs) | ExprNode::Mul(xs) => xs.iter().any(|&x| contains_imag_i(arena, x)),
        ExprNode::Pow(b, e) | ExprNode::Rel(_, b, e) => {
            contains_imag_i(arena, *b) || contains_imag_i(arena, *e)
        }
        ExprNode::Unary(_, x) => contains_imag_i(arena, *x),
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => false,
    }
}

fn verify_equiv_step(
    arena: &ExprArena,
    step_id: u32,
    rule_id: RuleId,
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

    let has_complex = contains_imag_i(arena, before) || contains_imag_i(arena, after);
    let structural_ok = verify_rule_structural(arena, rule_id, before, after);
    if !matches!(arena.node(before), ExprNode::Rel(_, _, _))
        && !matches!(arena.node(after), ExprNode::Rel(_, _, _))
        && vars.len() <= 6
        && let (Ok(mp_before), Ok(mp_after)) = (
            MultiPoly::from_expr(arena, before, &vars, MonomialOrder::Lex, budget),
            MultiPoly::from_expr(arena, after, &vars, MonomialOrder::Lex, budget),
        )
        && mp_before == mp_after
    {
        return Ok(());
    }
    let num_trials = if vars.is_empty() { 1 } else { PROBE_VALUES.len() };
    let mut checked_any = false;

    for trial in 0..num_trials {
        let env: Vec<(SymId, ExactRat)> = vars
            .iter()
            .enumerate()
            .map(|(vi, &sym)| {
                let stride = PRIME_STRIDES[vi % PRIME_STRIDES.len()];
                let (n, d) = PROBE_VALUES[(trial * stride + vi * 3) % PROBE_VALUES.len()];
                (sym, ExactRat::Small(n, d))
            })
            .collect();

        if !constraints_hold(arena, constraints, &env, budget)? {
            continue;
        }

        if has_complex {
            if let (Some(ca), Some(cb)) = (eval_complex(arena, before, &env), eval_complex(arena, after, &env)) {
                checked_any = true;
                let diff = (ca - cb).abs();
                let scale = ca.abs().max(cb.abs()).max(1.0);
                if diff > 1e-9 * scale {
                    return Err(QedxError::ProofVerificationFailed {
                        step_id,
                        reason: "complex numerical verification mismatch",
                    });
                }
            }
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
                let fa = eval_f64(arena, before, &env);
                let fb = eval_f64(arena, after, &env);
                if let (Some(va), Some(vb)) = (fa, fb) {
                    checked_any = true;
                    let diff = (va - vb).abs();
                    let scale = va.abs().max(vb.abs()).max(1.0);
                    if diff > 1e-9 * scale {
                        return Err(QedxError::ProofVerificationFailed {
                            step_id,
                            reason: "irrational numerical verification mismatch",
                        });
                    }
                } else if let (Some(ca), Some(cb)) =
                    (eval_complex(arena, before, &env), eval_complex(arena, after, &env))
                {
                    // Handles expressions such as `sqrt(x)` on negative probes when verified structurally.
                    if structural_ok {
                        checked_any = true;
                        let diff = (ca - cb).abs();
                        let scale = ca.abs().max(cb.abs()).max(1.0);
                        if diff > 1e-9 * scale {
                            return Err(QedxError::ProofVerificationFailed {
                                step_id,
                                reason: "complex extension verification mismatch",
                            });
                        }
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

    if !checked_any && !structural_ok {
        return Err(QedxError::ProofVerificationFailed {
            step_id,
            reason: "no valid domain point verified (vacuous step rejected)",
        });
    }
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
                        && v.abs() < 1e-12
                    {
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
                        && v < 0.0
                    {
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
                        && v <= 0.0
                    {
                        return Ok(false);
                    }
                }
                Err(QedxError::DivisionByZero | QedxError::DomainError(_)) => return Ok(false),
                Err(err) => return Err(err),
                _ => {}
            },
            Constraint::Integer(sym) => {
                if let Some((_, val)) = env.iter().find(|(s, _)| *s == sym)
                    && !val.is_int()
                {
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
                        && let Some(ei) = er.num().to_i32()
                    {
                        return Ok(EvalVal::Rat(br.pow_i32(ei, budget)?));
                    }
                    if br.is_neg() && !er.is_int() {
                        return Err(QedxError::DomainError("fractional power of negative base"));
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
                UnaryOp::Ln if r.is_neg() || r.is_zero() => {
                    Err(QedxError::DomainError("ln of non-positive value"))
                }
                UnaryOp::Factorial => {
                    if !r.is_int() || r.is_neg() {
                        return Err(QedxError::DomainError(
                            "factorial requires non-negative integer",
                        ));
                    }
                    if let Some(n) = r.num().to_i64()
                        && (0..=1000).contains(&n)
                    {
                        let f = crate::combinatorics::factorial(n as u32, budget)?;
                        Ok(EvalVal::Rat(ExactRat::new(f, ExactInt::one(), budget)?))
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
    let out = match arena.node(id) {
        ExprNode::Rat(r) => r.to_f64_approx(),
        ExprNode::Const(ConstKind::Pi) => core::f64::consts::PI,
        ExprNode::Const(ConstKind::E) => core::f64::consts::E,
        ExprNode::Const(ConstKind::ImagI) => return None,
        ExprNode::Var(sym) => env
            .iter()
            .find(|(s, _)| s == sym)
            .map(|(_, r)| r.to_f64_approx())?,
        ExprNode::Add(xs) => {
            let mut sum = 0.0_f64;
            for &x in xs {
                sum += eval_f64(arena, x, env)?;
            }
            sum
        }
        ExprNode::Mul(xs) => {
            let mut prod = 1.0_f64;
            for &x in xs {
                prod *= eval_f64(arena, x, env)?;
            }
            prod
        }
        ExprNode::Pow(b, e) => {
            let bv = eval_f64(arena, *b, env)?;
            let ev = eval_f64(arena, *e, env)?;
            pow_f64_strict(bv, ev)?
        }
        ExprNode::Unary(op, x) => {
            let v = eval_f64(arena, *x, env)?;
            match op {
                UnaryOp::Neg => -v,
                UnaryOp::Abs => v.abs(),
                UnaryOp::Sqrt => {
                    if v < 0.0 {
                        return None;
                    }
                    sqrt_f64(v)
                }
                UnaryOp::Sin => sin_f64(v),
                UnaryOp::Cos => cos_f64(v),
                UnaryOp::Tan => tan_f64(v)?,
                UnaryOp::Sec => sec_f64(v)?,
                UnaryOp::Csc => csc_f64(v)?,
                UnaryOp::Cot => cot_f64(v)?,
                UnaryOp::Asin => asin_f64(v)?,
                UnaryOp::Acos => acos_f64(v)?,
                UnaryOp::Atan => atan_f64(v),
                UnaryOp::Sinh => sinh_f64(v)?,
                UnaryOp::Cosh => cosh_f64(v)?,
                UnaryOp::Tanh => tanh_f64(v),
                UnaryOp::Asinh => asinh_f64(v)?,
                UnaryOp::Acosh => acosh_f64(v)?,
                UnaryOp::Atanh => atanh_f64(v)?,
                UnaryOp::Ln => ln_f64(v)?,
                UnaryOp::Log10 => log10_f64(v)?,
                UnaryOp::Log2 => log2_f64(v)?,
                UnaryOp::Exp => exp_f64(v)?,
                UnaryOp::Factorial => factorial_f64(v)?,
                UnaryOp::Floor => floor_f64(v),
                UnaryOp::Ceil => ceil_f64(v),
                UnaryOp::Round => round_f64(v),
                UnaryOp::Sign => sign_f64(v),
            }
        }
        ExprNode::Rel(_, _, _) => return None,
    };
    out.is_finite().then_some(out)
}

fn eval_complex(arena: &ExprArena, id: ExprId, env: &[(SymId, ExactRat)]) -> Option<Complex64> {
    let out = match arena.node(id) {
        ExprNode::Rat(r) => Complex64::from_real(r.to_f64_approx()),
        ExprNode::Const(ConstKind::Pi) => Complex64::from_real(core::f64::consts::PI),
        ExprNode::Const(ConstKind::E) => Complex64::from_real(core::f64::consts::E),
        ExprNode::Const(ConstKind::ImagI) => Complex64::imag_i(),
        ExprNode::Var(sym) => env
            .iter()
            .find(|(s, _)| s == sym)
            .map(|(_, r)| Complex64::from_real(r.to_f64_approx()))?,
        ExprNode::Add(xs) => {
            let mut sum = Complex64::from_real(0.0);
            for &x in xs {
                sum = sum + eval_complex(arena, x, env)?;
            }
            sum
        }
        ExprNode::Mul(xs) => {
            let mut prod = Complex64::from_real(1.0);
            for &x in xs {
                prod = prod * eval_complex(arena, x, env)?;
            }
            prod
        }
        ExprNode::Pow(b, e) => {
            let bv = eval_complex(arena, *b, env)?;
            let ev = eval_complex(arena, *e, env)?;
            bv.pow(ev)?
        }
        ExprNode::Unary(op, x) => {
            let v = eval_complex(arena, *x, env)?;
            match op {
                UnaryOp::Neg => -v,
                UnaryOp::Abs => Complex64::from_real(v.abs()),
                UnaryOp::Sqrt => v.sqrt(),
                UnaryOp::Sin => v.sin()?,
                UnaryOp::Cos => v.cos()?,
                UnaryOp::Tan => v.tan()?,
                UnaryOp::Sec => v.sec()?,
                UnaryOp::Csc => v.csc()?,
                UnaryOp::Cot => v.cot()?,
                UnaryOp::Asin => v.asin()?,
                UnaryOp::Acos => v.acos()?,
                UnaryOp::Atan => v.atan()?,
                UnaryOp::Sinh => v.sinh()?,
                UnaryOp::Cosh => v.cosh()?,
                UnaryOp::Tanh => v.tanh()?,
                UnaryOp::Asinh => v.asinh()?,
                UnaryOp::Acosh => v.acosh()?,
                UnaryOp::Atanh => v.atanh()?,
                UnaryOp::Ln => v.ln()?,
                UnaryOp::Log10 => v.log10()?,
                UnaryOp::Log2 => v.log2()?,
                UnaryOp::Exp => v.exp()?,
                UnaryOp::Factorial => {
                    if v.im.abs() > 1e-12 {
                        return None;
                    }
                    Complex64::from_real(factorial_f64(v.re)?)
                }
                UnaryOp::Floor => {
                    if v.im.abs() > 1e-12 {
                        return None;
                    }
                    Complex64::from_real(floor_f64(v.re))
                }
                UnaryOp::Ceil => {
                    if v.im.abs() > 1e-12 {
                        return None;
                    }
                    Complex64::from_real(ceil_f64(v.re))
                }
                UnaryOp::Round => {
                    if v.im.abs() > 1e-12 {
                        return None;
                    }
                    Complex64::from_real(round_f64(v.re))
                }
                UnaryOp::Sign => {
                    if v.im.abs() > 1e-12 {
                        return None;
                    }
                    Complex64::from_real(sign_f64(v.re))
                }
            }
        }
        ExprNode::Rel(_, _, _) => return None,
    };
    out.is_finite().then_some(out)
}
