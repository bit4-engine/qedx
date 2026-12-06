use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, UnaryOp};
use crate::budget::Budget;
use crate::constraint::{Constraint, ConstraintSet};
use crate::error::{QedxError, QedxResult};
use crate::num::{ExactInt, ExactRat};
use crate::simplify::simplify;
use crate::step::{RuleId, Step, StepGraph, StepId, StepRelation};

/// Simplify algebraic, trigonometric, exponential, and logarithmic expressions
/// into a single continuous proof-carrying [`StepGraph`].
pub fn simplify_identities(
    arena: &mut ExprArena,
    root: ExprId,
    budget: &mut Budget,
) -> QedxResult<StepGraph> {
    let mut g = simplify(arena, root, budget)?;
    let mut cur = g.final_expr;

    for _pass in 0..16 {
        budget.consume(1)?;
        let mut conds = Vec::new();
        let mut rule_hit: Option<(RuleId, String)> = None;
        let next = apply_identities_node(arena, cur, &mut conds, &mut rule_hit, budget)?;
        if next == cur {
            break;
        }
        let (rule_id, note) = rule_hit.unwrap_or((
            RuleId::LogExpIdentity,
            String::from("apply transcendental identity"),
        ));
        g.constraints.extend(&conds);
        let step_id = StepId(g.steps.len() as u32);
        let parents = g.steps.last().map(|s| vec![s.id]).unwrap_or_default();
        g.steps.push(Step {
            id: step_id,
            parents,
            rule_id,
            relation: StepRelation::Equiv,
            before: cur,
            after: next,
            added_conditions: conds,
            cost: 2,
            note,
        });

        let simplified_next = simplify(arena, next, budget)?;
        g.constraints.extend(&simplified_next.constraints.items);
        for mut sub_step in simplified_next.steps {
            let sub_id = StepId(g.steps.len() as u32);
            let sub_parents = g.steps.last().map(|s| vec![s.id]).unwrap_or_default();
            sub_step.id = sub_id;
            sub_step.parents = sub_parents;
            g.steps.push(sub_step);
        }
        cur = simplified_next.final_expr;
    }

    g.final_expr = cur;
    Ok(g)
}

fn apply_identities_node(
    arena: &mut ExprArena,
    id: ExprId,
    conds: &mut Vec<Constraint>,
    rule_hit: &mut Option<(RuleId, String)>,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    budget.consume(1)?;
    if rule_hit.is_some() {
        return Ok(id);
    }
    match arena.node(id).clone() {
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => Ok(id),
        ExprNode::Pow(b, e) => {
            let sb = apply_identities_node(arena, b, conds, rule_hit, budget)?;
            let se = apply_identities_node(arena, e, conds, rule_hit, budget)?;
            if matches!(arena.node(sb), ExprNode::Const(ConstKind::E))
                && let ExprNode::Unary(UnaryOp::Ln, inner) = arena.node(se).clone()
            {
                if !is_provably_positive(arena, inner) {
                    conds.push(Constraint::Positive(inner));
                }
                *rule_hit = Some((RuleId::LogExpIdentity, String::from("e^ln(x) = x (x > 0)")));
                return Ok(inner);
            }
            if let ExprNode::Rat(r) = arena.node(sb).clone() {
                if r == ExactRat::from_i32(10)
                    && let ExprNode::Unary(UnaryOp::Log10, inner) = arena.node(se).clone()
                {
                    if !is_provably_positive(arena, inner) {
                        conds.push(Constraint::Positive(inner));
                    }
                    *rule_hit = Some((
                        RuleId::LogExpIdentity,
                        String::from("10^log10(x) = x (x > 0)"),
                    ));
                    return Ok(inner);
                }
                if r == ExactRat::from_i32(2)
                    && let ExprNode::Unary(UnaryOp::Log2, inner) = arena.node(se).clone()
                {
                    if !is_provably_positive(arena, inner) {
                        conds.push(Constraint::Positive(inner));
                    }
                    *rule_hit = Some((
                        RuleId::LogExpIdentity,
                        String::from("2^log2(x) = x (x > 0)"),
                    ));
                    return Ok(inner);
                }
            }
            arena.pow(sb, se, budget)
        }
        ExprNode::Rel(op, l, r) => {
            let sl = apply_identities_node(arena, l, conds, rule_hit, budget)?;
            let sr = apply_identities_node(arena, r, conds, rule_hit, budget)?;
            arena.rel(op, sl, sr, budget)
        }
        ExprNode::Unary(op, arg) => {
            let sarg = apply_identities_node(arena, arg, conds, rule_hit, budget)?;
            match op {
                UnaryOp::Asin | UnaryOp::Acos | UnaryOp::Atan => {
                    if let ExprNode::Rat(r) = arena.node(sarg).clone() {
                        if r.is_zero() {
                            *rule_hit = Some((
                                RuleId::TrigIdentity,
                                String::from("evaluate inverse trig at 0"),
                            ));
                            return match op {
                                UnaryOp::Asin | UnaryOp::Atan => arena.int(0, budget),
                                UnaryOp::Acos => {
                                    let pi = arena.sym_const(ConstKind::Pi, budget)?;
                                    let half = arena.rat(ExactRat::Small(1, 2), budget)?;
                                    arena.mul(vec![half, pi], budget)
                                }
                                _ => unreachable!(),
                            };
                        }
                        if r.is_one() && matches!(op, UnaryOp::Acos | UnaryOp::Asin | UnaryOp::Atan) {
                            *rule_hit = Some((
                                RuleId::TrigIdentity,
                                String::from("evaluate inverse trig at 1"),
                            ));
                            let pi = arena.sym_const(ConstKind::Pi, budget)?;
                            return match op {
                                UnaryOp::Acos => arena.int(0, budget),
                                UnaryOp::Asin => {
                                    let half = arena.rat(ExactRat::Small(1, 2), budget)?;
                                    arena.mul(vec![half, pi], budget)
                                }
                                UnaryOp::Atan => {
                                    let quarter = arena.rat(ExactRat::Small(1, 4), budget)?;
                                    arena.mul(vec![quarter, pi], budget)
                                }
                                _ => unreachable!(),
                            };
                        }
                    }
                    arena.unary(op, sarg, budget)
                }
                UnaryOp::Sinh | UnaryOp::Cosh | UnaryOp::Tanh => {
                    if let ExprNode::Rat(r) = arena.node(sarg).clone()
                        && r.is_zero()
                    {
                        *rule_hit = Some((
                            RuleId::TrigIdentity,
                            String::from("evaluate hyperbolic function at 0"),
                        ));
                        return match op {
                            UnaryOp::Sinh | UnaryOp::Tanh => arena.int(0, budget),
                            UnaryOp::Cosh => arena.int(1, budget),
                            _ => unreachable!(),
                        };
                    }
                    arena.unary(op, sarg, budget)
                }
                UnaryOp::Sin
                | UnaryOp::Cos
                | UnaryOp::Tan
                | UnaryOp::Sec
                | UnaryOp::Csc
                | UnaryOp::Cot => {
                    if let Some((val, note)) = eval_special_trig(arena, op, sarg, budget)? {
                        *rule_hit = Some((RuleId::TrigIdentity, note));
                        return Ok(val);
                    }
                    arena.unary(op, sarg, budget)
                }
                UnaryOp::Asinh | UnaryOp::Acosh | UnaryOp::Atanh => {
                    if let ExprNode::Rat(r) = arena.node(sarg).clone() {
                        match op {
                            UnaryOp::Asinh if r.is_zero() => {
                                *rule_hit = Some((
                                    RuleId::TrigIdentity,
                                    String::from("asinh(0) = 0"),
                                ));
                                return arena.int(0, budget);
                            }
                            UnaryOp::Acosh => {
                                if r < ExactRat::one() {
                                    return Err(QedxError::DomainError(
                                        "acosh requires argument >= 1",
                                    ));
                                }
                                if r.is_one() {
                                    *rule_hit = Some((
                                        RuleId::TrigIdentity,
                                        String::from("acosh(1) = 0"),
                                    ));
                                    return arena.int(0, budget);
                                }
                            }
                            UnaryOp::Atanh => {
                                if r >= ExactRat::one() || r <= ExactRat::from_i32(-1) {
                                    return Err(QedxError::DomainError(
                                        "atanh requires |x| < 1",
                                    ));
                                }
                                if r.is_zero() {
                                    *rule_hit = Some((
                                        RuleId::TrigIdentity,
                                        String::from("atanh(0) = 0"),
                                    ));
                                    return arena.int(0, budget);
                                }
                            }
                            _ => {}
                        }
                    }
                    arena.unary(op, sarg, budget)
                }
                UnaryOp::Log10 | UnaryOp::Log2 => {
                    let base_i32 = if op == UnaryOp::Log10 { 10 } else { 2 };
                    let fn_name = if op == UnaryOp::Log10 { "log10" } else { "log2" };
                    if let ExprNode::Rat(r) = arena.node(sarg).clone() {
                        if r.is_neg() || r.is_zero() {
                            return Err(QedxError::DomainError(if op == UnaryOp::Log10 {
                                "log10 of non-positive rational"
                            } else {
                                "log2 of non-positive rational"
                            }));
                        }
                        if r.is_one() {
                            *rule_hit =
                                Some((RuleId::LogExpIdentity, alloc::format!("{fn_name}(1) = 0")));
                            return arena.int(0, budget);
                        }
                        if let Some(k) = exact_log_base_int(&r, base_i32, budget)? {
                            *rule_hit = Some((
                                RuleId::LogExpIdentity,
                                alloc::format!("{fn_name}({r}) = {k}"),
                            ));
                            return arena.int(i64::from(k), budget);
                        }
                    }
                    if let ExprNode::Pow(b, e) = arena.node(sarg).clone()
                        && let ExprNode::Rat(br) = arena.node(b).clone()
                        && br == ExactRat::from_i32(base_i32)
                    {
                        *rule_hit = Some((
                            RuleId::LogExpIdentity,
                            alloc::format!("{fn_name}({base_i32}^x) = x"),
                        ));
                        return Ok(e);
                    }
                    arena.unary(op, sarg, budget)
                }
                UnaryOp::Ln => {
                    // ln(1) -> 0, ln(e) -> 1, ln(e^x) -> x, ln(exp(x)) -> x, ln(r^k) -> k*ln(r)
                    if let ExprNode::Rat(r) = arena.node(sarg).clone() {
                        if r.is_neg() || r.is_zero() {
                            return Err(QedxError::DomainError("ln of non-positive rational"));
                        }
                        if r.is_one() {
                            *rule_hit = Some((RuleId::LogExpIdentity, String::from("ln(1) = 0")));
                            return arena.int(0, budget);
                        }
                    }
                    if matches!(arena.node(sarg), ExprNode::Const(ConstKind::E)) {
                        *rule_hit = Some((RuleId::LogExpIdentity, String::from("ln(e) = 1")));
                        return arena.int(1, budget);
                    }
                    if let ExprNode::Pow(b, e) = arena.node(sarg).clone() {
                        if matches!(arena.node(b), ExprNode::Const(ConstKind::E)) {
                            *rule_hit = Some((RuleId::LogExpIdentity, String::from("ln(e^x) = x")));
                            return Ok(e);
                        }
                        if let (ExprNode::Rat(br), ExprNode::Rat(er)) =
                            (arena.node(b).clone(), arena.node(e).clone())
                            && !br.is_neg()
                            && !br.is_zero()
                            && er.is_int()
                        {
                            *rule_hit = Some((RuleId::LogExpIdentity, String::from("ln(a^k) = k*ln(a)")));
                            let k_e = arena.rat(er, budget)?;
                            let ln_a = arena.unary(UnaryOp::Ln, b, budget)?;
                            return arena.mul(vec![k_e, ln_a], budget);
                        }
                    }
                    if let ExprNode::Unary(UnaryOp::Exp, inner) = arena.node(sarg).clone() {
                        *rule_hit = Some((RuleId::LogExpIdentity, String::from("ln(exp(x)) = x")));
                        return Ok(inner);
                    }
                    arena.unary(UnaryOp::Ln, sarg, budget)
                }
                UnaryOp::Exp => {
                    // exp(0) -> 1, exp(ln(x)) -> x (with Positive(x))
                    if let ExprNode::Rat(r) = arena.node(sarg).clone()
                        && r.is_zero()
                    {
                        *rule_hit = Some((RuleId::LogExpIdentity, String::from("exp(0) = 1")));
                        return arena.int(1, budget);
                    }
                    if let ExprNode::Unary(UnaryOp::Ln, inner) = arena.node(sarg).clone() {
                        if !is_provably_positive(arena, inner) {
                            conds.push(Constraint::Positive(inner));
                        }
                        *rule_hit = Some((
                            RuleId::LogExpIdentity,
                            String::from("exp(ln(x)) = x (x > 0)"),
                        ));
                        return Ok(inner);
                    }
                    arena.unary(UnaryOp::Exp, sarg, budget)
                }
                _ => arena.unary(op, sarg, budget),
            }
        }
        ExprNode::Mul(factors) => {
            let mut new_factors = Vec::with_capacity(factors.len());
            for f in factors {
                new_factors.push(apply_identities_node(arena, f, conds, rule_hit, budget)?);
            }
            // Combine exp(a) * exp(b) -> exp(a + b)
            let mut exp_args: Vec<ExprId> = Vec::new();
            let mut others: Vec<ExprId> = Vec::new();
            for &f in &new_factors {
                if let ExprNode::Unary(UnaryOp::Exp, inner) = arena.node(f) {
                    exp_args.push(*inner);
                } else {
                    others.push(f);
                }
            }
            if exp_args.len() >= 2 {
                let sum = arena.add(exp_args, budget)?;
                let combined = arena.unary(UnaryOp::Exp, sum, budget)?;
                others.push(combined);
                *rule_hit = Some((
                    RuleId::LogExpIdentity,
                    String::from("exp(a)*exp(b) = exp(a + b)"),
                ));
                return arena.mul(others, budget);
            }
            arena.mul(new_factors, budget)
        }
        ExprNode::Add(terms) => {
            // Detect c*sin(u)^2 + c*cos(u)^2 -> c BEFORE evaluating individual trig terms.
            if let Some(reduced) = try_pythagorean(arena, &terms, budget)? {
                *rule_hit = Some((
                    RuleId::TrigIdentity,
                    String::from("sin(u)^2 + cos(u)^2 = 1"),
                ));
                return Ok(reduced);
            }

            let mut new_terms = Vec::with_capacity(terms.len());
            for t in terms {
                new_terms.push(apply_identities_node(arena, t, conds, rule_hit, budget)?);
            }

            if rule_hit.is_some() {
                return arena.add(new_terms, budget);
            }

            // Combine ln(a) + ln(b) -> ln(a*b) for positive rationals a, b
            let mut pos_rat_logs: Vec<ExactRat> = Vec::new();
            let mut other_terms: Vec<ExprId> = Vec::new();
            for &t in &new_terms {
                if let ExprNode::Unary(UnaryOp::Ln, inner) = arena.node(t)
                    && let ExprNode::Rat(r) = arena.node(*inner)
                    && !r.is_neg()
                    && !r.is_zero()
                {
                    pos_rat_logs.push(r.clone());
                    continue;
                }
                other_terms.push(t);
            }
            if pos_rat_logs.len() >= 2 {
                let mut prod = ExactRat::one();
                for r in &pos_rat_logs {
                    prod = prod.mul(r, budget)?;
                }
                let prod_e = arena.rat(prod, budget)?;
                let combined_ln = arena.unary(UnaryOp::Ln, prod_e, budget)?;
                other_terms.push(combined_ln);
                *rule_hit = Some((
                    RuleId::LogExpIdentity,
                    String::from("ln(a) + ln(b) = ln(a*b)"),
                ));
                return arena.add(other_terms, budget);
            }

            arena.add(new_terms, budget)
        }
    }
}

fn try_pythagorean(
    arena: &mut ExprArena,
    terms: &[ExprId],
    budget: &mut Budget,
) -> QedxResult<Option<ExprId>> {
    // Match (coeff, is_sin, arg_u)
    let mut trig_sq: Vec<(usize, ExactRat, bool, ExprId)> = Vec::new();
    for (idx, &t) in terms.iter().enumerate() {
        let (coeff, core) = match arena.node(t) {
            ExprNode::Mul(fs) if fs.len() == 2 => {
                if let ExprNode::Rat(r) = arena.node(fs[0]) {
                    (r.clone(), fs[1])
                } else {
                    continue;
                }
            }
            _ => (ExactRat::one(), t),
        };
        if let ExprNode::Pow(base, exp) = arena.node(core)
            && let ExprNode::Rat(er) = arena.node(*exp)
            && *er == ExactRat::from_i32(2)
        {
            match arena.node(*base) {
                ExprNode::Unary(UnaryOp::Sin, u) => trig_sq.push((idx, coeff, true, *u)),
                ExprNode::Unary(UnaryOp::Cos, u) => trig_sq.push((idx, coeff, false, *u)),
                _ => {}
            }
        }
    }

    for i in 0..trig_sq.len() {
        for j in (i + 1)..trig_sq.len() {
            let (idx_a, ref ca, sin_a, ua) = trig_sq[i];
            let (idx_b, ref cb, sin_b, ub) = trig_sq[j];
            if sin_a != sin_b && ua == ub && ca == cb {
                let mut rebuilt = Vec::new();
                for (k, &t) in terms.iter().enumerate() {
                    if k != idx_a && k != idx_b {
                        rebuilt.push(t);
                    }
                }
                rebuilt.push(arena.rat(ca.clone(), budget)?);
                if rebuilt.len() == 1 {
                    return Ok(Some(rebuilt[0]));
                }
                return Ok(Some(arena.add(rebuilt, budget)?));
            }
        }
    }
    Ok(None)
}

fn eval_special_trig(
    arena: &mut ExprArena,
    op: UnaryOp,
    arg: ExprId,
    budget: &mut Budget,
) -> QedxResult<Option<(ExprId, String)>> {
    let Some(r_pi) = extract_pi_multiple(arena, arg, budget)? else {
        return Ok(None);
    };

    // Reduce r_pi mod 2 into [0, 2)
    let two = ExactRat::from_i32(2);
    let div = r_pi.div(&two, budget)?;
    let k = floor_rat(&div, budget)?;
    let rem = r_pi.sub(&two.mul(&ExactRat::from_int(k), budget)?, budget)?;

    // Check denominator divides 12 (`q in {1, 2, 3, 4, 6}`)
    let Some(q) = rem.den().to_i64() else {
        return Ok(None);
    };
    if ![1, 2, 3, 4, 6].contains(&q) {
        return Ok(None);
    }
    let Some(p) = rem.num().to_i64() else {
        return Ok(None);
    };
    let m = (p * (12 / q)).rem_euclid(24);
    let Some((sin_e, cos_e)) = unit_circle_expr(arena, m, budget)? else {
        return Ok(None);
    };

    let ang_s = if r_pi.is_zero() {
        String::from("0")
    } else if r_pi.is_one() {
        String::from("pi")
    } else if r_pi.num().to_i64() == Some(1) {
        alloc::format!("pi/{}", r_pi.den())
    } else {
        alloc::format!("{r_pi}*pi")
    };

    match op {
        UnaryOp::Sin => Ok(Some((
            sin_e,
            alloc::format!("sin({ang_s}) = {}", fmt_trig_val_brief(arena, sin_e)),
        ))),
        UnaryOp::Cos => Ok(Some((
            cos_e,
            alloc::format!("cos({ang_s}) = {}", fmt_trig_val_brief(arena, cos_e)),
        ))),
        UnaryOp::Tan => {
            if matches!(arena.node(cos_e), ExprNode::Rat(r) if r.is_zero()) {
                return Err(QedxError::DomainError("tan undefined at odd multiples of pi/2"));
            }
            let raw = arena.div(sin_e, cos_e, budget)?;
            let res = simplify(arena, raw, budget)?.final_expr;
            Ok(Some((
                res,
                alloc::format!("tan({ang_s}) = {}", fmt_trig_val_brief(arena, res)),
            )))
        }
        UnaryOp::Sec => {
            if matches!(arena.node(cos_e), ExprNode::Rat(r) if r.is_zero()) {
                return Err(QedxError::DomainError("sec undefined at odd multiples of pi/2"));
            }
            let one = arena.int(1, budget)?;
            let raw = arena.div(one, cos_e, budget)?;
            let res = simplify(arena, raw, budget)?.final_expr;
            Ok(Some((
                res,
                alloc::format!("sec({ang_s}) = {}", fmt_trig_val_brief(arena, res)),
            )))
        }
        UnaryOp::Csc => {
            if matches!(arena.node(sin_e), ExprNode::Rat(r) if r.is_zero()) {
                return Err(QedxError::DomainError("csc undefined at multiples of pi"));
            }
            let one = arena.int(1, budget)?;
            let raw = arena.div(one, sin_e, budget)?;
            let res = simplify(arena, raw, budget)?.final_expr;
            Ok(Some((
                res,
                alloc::format!("csc({ang_s}) = {}", fmt_trig_val_brief(arena, res)),
            )))
        }
        UnaryOp::Cot => {
            if matches!(arena.node(sin_e), ExprNode::Rat(r) if r.is_zero()) {
                return Err(QedxError::DomainError("cot undefined at multiples of pi"));
            }
            let raw = arena.div(cos_e, sin_e, budget)?;
            let res = simplify(arena, raw, budget)?.final_expr;
            Ok(Some((
                res,
                alloc::format!("cot({ang_s}) = {}", fmt_trig_val_brief(arena, res)),
            )))
        }
        _ => Ok(None),
    }
}

fn fmt_trig_val_brief(arena: &ExprArena, id: ExprId) -> String {
    match arena.node(id) {
        ExprNode::Rat(r) => alloc::format!("{r}"),
        ExprNode::Unary(UnaryOp::Sqrt, inner) => match arena.node(*inner) {
            ExprNode::Rat(r) => alloc::format!("sqrt({r})"),
            _ => String::from("sqrt(...)"),
        },
        ExprNode::Mul(fs) if fs.len() == 2 => {
            if let (ExprNode::Rat(c), ExprNode::Unary(UnaryOp::Sqrt, inner)) =
                (arena.node(fs[0]), arena.node(fs[1]))
                && let ExprNode::Rat(rad) = arena.node(*inner)
            {
                return alloc::format!("{c}*sqrt({rad})");
            }
            String::from("exact")
        }
        _ => String::from("exact"),
    }
}

fn unit_circle_expr(
    arena: &mut ExprArena,
    m: i64,
    budget: &mut Budget,
) -> QedxResult<Option<(ExprId, ExprId)>> {
    // Returns (sin(m*pi/12), cos(m*pi/12)) for multiples of pi/6 and pi/4
    let (s_pair, c_pair): ((i32, i32, u32), (i32, i32, u32)) = match m {
        0 => ((0, 1, 1), (1, 1, 1)),
        2 => ((1, 2, 1), (1, 2, 3)),
        3 => ((1, 2, 2), (1, 2, 2)),
        4 => ((1, 2, 3), (1, 2, 1)),
        6 => ((1, 1, 1), (0, 1, 1)),
        8 => ((1, 2, 3), (-1, 2, 1)),
        9 => ((1, 2, 2), (-1, 2, 2)),
        10 => ((1, 2, 1), (-1, 2, 3)),
        12 => ((0, 1, 1), (-1, 1, 1)),
        14 => ((-1, 2, 1), (-1, 2, 3)),
        15 => ((-1, 2, 2), (-1, 2, 2)),
        16 => ((-1, 2, 3), (-1, 2, 1)),
        18 => ((-1, 1, 1), (0, 1, 1)),
        20 => ((-1, 2, 3), (1, 2, 1)),
        21 => ((-1, 2, 2), (1, 2, 2)),
        22 => ((-1, 2, 1), (1, 2, 3)),
        _ => return Ok(None),
    };
    let s = build_trig_val(arena, s_pair.0, s_pair.1, s_pair.2, budget)?;
    let c = build_trig_val(arena, c_pair.0, c_pair.1, c_pair.2, budget)?;
    Ok(Some((s, c)))
}

fn build_trig_val(
    arena: &mut ExprArena,
    num: i32,
    den: i32,
    rad: u32,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    if num == 0 {
        return arena.int(0, budget);
    }
    let coeff = ExactRat::new(ExactInt::from_i64(i64::from(num)), ExactInt::from_i64(i64::from(den)), budget)?;
    let coeff_e = arena.rat(coeff, budget)?;
    if rad == 1 {
        return Ok(coeff_e);
    }
    let rad_e = arena.int(i64::from(rad), budget)?;
    let sqrt_e = arena.unary(UnaryOp::Sqrt, rad_e, budget)?;
    arena.mul(vec![coeff_e, sqrt_e], budget)
}

fn extract_pi_multiple(
    arena: &ExprArena,
    id: ExprId,
    _budget: &mut Budget,
) -> QedxResult<Option<ExactRat>> {
    match arena.node(id) {
        ExprNode::Rat(r) if r.is_zero() => Ok(Some(ExactRat::zero())),
        ExprNode::Const(ConstKind::Pi) => Ok(Some(ExactRat::one())),
        ExprNode::Mul(fs) if fs.len() == 2 => {
            match (arena.node(fs[0]), arena.node(fs[1])) {
                (ExprNode::Rat(r), ExprNode::Const(ConstKind::Pi))
                | (ExprNode::Const(ConstKind::Pi), ExprNode::Rat(r)) => Ok(Some(r.clone())),
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

fn floor_rat(r: &ExactRat, budget: &mut Budget) -> QedxResult<ExactInt> {
    let (q, rem) = r.num().div_rem(&r.den(), budget)?;
    if rem.is_neg() {
        q.sub(&ExactInt::one(), budget)
    } else {
        Ok(q)
    }
}

fn exact_log_base_int(r: &ExactRat, base: i32, budget: &mut Budget) -> QedxResult<Option<i32>> {
    if r.is_neg() || r.is_zero() || base <= 1 {
        return Ok(None);
    }
    let b_int = ExactInt::from_i64(i64::from(base));
    if r.is_int() {
        let mut cur = r.num();
        let mut k = 0_i32;
        while !cur.is_one() {
            let (q, rem) = cur.div_rem(&b_int, budget)?;
            if !rem.is_zero() {
                return Ok(None);
            }
            cur = q;
            k += 1;
        }
        return Ok(Some(k));
    }
    if r.num().is_one() {
        let mut cur = r.den();
        let mut k = 0_i32;
        while !cur.is_one() {
            let (q, rem) = cur.div_rem(&b_int, budget)?;
            if !rem.is_zero() {
                return Ok(None);
            }
            cur = q;
            k -= 1;
        }
        return Ok(Some(k));
    }
    Ok(None)
}

fn is_provably_positive(arena: &ExprArena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Rat(r) => !r.is_neg() && !r.is_zero(),
        ExprNode::Const(ConstKind::Pi | ConstKind::E) => true,
        ExprNode::Unary(UnaryOp::Exp, _) => true,
        _ => false,
    }
}

pub fn merge_constraints(a: &ConstraintSet, b: &ConstraintSet) -> ConstraintSet {
    let mut out = a.clone();
    out.extend(&b.items);
    out
}
