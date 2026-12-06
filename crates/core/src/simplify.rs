use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, RelOp, UnaryOp};
use crate::budget::Budget;
use crate::constraint::{Constraint, ConstraintSet};
use crate::error::{QedxError, QedxResult};
use crate::num::{ExactInt, ExactRat};
use crate::step::{RuleId, Step, StepGraph, StepId, StepRelation};

#[derive(Debug, Clone)]
enum Frame {
    Add { items: Vec<ExprId>, idx: usize },
    Mul { items: Vec<ExprId>, idx: usize },
    PowBase { exp: ExprId },
    PowExp { base: ExprId },
    Unary(UnaryOp),
    RelLhs { op: RelOp, rhs: ExprId },
    RelRhs { op: RelOp, lhs: ExprId },
}

struct TraceRecorder {
    steps: Vec<Step>,
    constraints: ConstraintSet,
    stack: Vec<Frame>,
}

impl TraceRecorder {
    const fn new() -> Self {
        Self {
            steps: Vec::new(),
            constraints: ConstraintSet::new(),
            stack: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        arena: &mut ExprArena,
        old_sub: ExprId,
        new_sub: ExprId,
        rule_id: RuleId,
        relation: StepRelation,
        added_conditions: Vec<Constraint>,
        cost: u16,
        note: String,
        budget: &mut Budget,
    ) -> QedxResult<ExprId> {
        if old_sub == new_sub {
            return Ok(new_sub);
        }
        let before = rebuild(arena, &self.stack, old_sub, budget)?;
        let after = rebuild(arena, &self.stack, new_sub, budget)?;
        if before == after {
            return Ok(new_sub);
        }
        self.constraints.extend(&added_conditions);
        let id = StepId(self.steps.len() as u32);
        let parents = if let Some(prev) = self.steps.last() {
            vec![prev.id]
        } else {
            Vec::new()
        };
        self.steps.push(Step {
            id,
            parents,
            rule_id,
            relation,
            before,
            after,
            added_conditions,
            cost,
            note,
        });
        Ok(new_sub)
    }
}

fn rebuild(
    arena: &mut ExprArena,
    stack: &[Frame],
    mut cur: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    for frame in stack.iter().rev() {
        cur = match frame {
            Frame::Add { items, idx } => {
                let mut cloned = items.clone();
                cloned[*idx] = cur;
                arena.add(cloned, budget)?
            }
            Frame::Mul { items, idx } => {
                let mut cloned = items.clone();
                cloned[*idx] = cur;
                arena.mul(cloned, budget)?
            }
            Frame::PowBase { exp } => arena.pow(cur, *exp, budget)?,
            Frame::PowExp { base } => arena.pow(*base, cur, budget)?,
            Frame::Unary(op) => arena.unary(*op, cur, budget)?,
            Frame::RelLhs { op, rhs } => arena.rel(*op, cur, *rhs, budget)?,
            Frame::RelRhs { op, lhs } => arena.rel(*op, *lhs, cur, budget)?,
        };
    }
    Ok(cur)
}

/// Deterministically simplify `root` under `budget`, producing a proof-carrying [`StepGraph`].
pub fn simplify(
    arena: &mut ExprArena,
    root: ExprId,
    budget: &mut Budget,
) -> QedxResult<StepGraph> {
    let mut rec = TraceRecorder::new();
    let mut cur = root;
    for _pass in 0..16 {
        budget.consume(1)?;
        let next = simplify_expr(arena, cur, budget, &mut rec)?;
        if next == cur {
            break;
        }
        cur = next;
    }

    Ok(StepGraph {
        root,
        final_expr: cur,
        steps: rec.steps,
        constraints: rec.constraints,
    })
}

fn simplify_expr(
    arena: &mut ExprArena,
    id: ExprId,
    budget: &mut Budget,
    rec: &mut TraceRecorder,
) -> QedxResult<ExprId> {
    budget.consume(1)?;
    let node = arena.node(id).clone();
    match node {
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => Ok(id),
        ExprNode::Unary(op, arg) => simplify_unary(arena, id, op, arg, budget, rec),
        ExprNode::Pow(base, exp) => simplify_pow(arena, id, base, exp, budget, rec),
        ExprNode::Mul(items) => simplify_mul(arena, id, items, budget, rec),
        ExprNode::Add(items) => simplify_add(arena, id, items, budget, rec),
        ExprNode::Rel(op, lhs, rhs) => {
            rec.stack.push(Frame::RelLhs { op, rhs });
            let s_lhs = simplify_expr(arena, lhs, budget, rec)?;
            rec.stack.pop();

            rec.stack.push(Frame::RelRhs { op, lhs: s_lhs });
            let s_rhs = simplify_expr(arena, rhs, budget, rec)?;
            rec.stack.pop();

            arena.rel(op, s_lhs, s_rhs, budget)
        }
    }
}

fn simplify_unary(
    arena: &mut ExprArena,
    orig: ExprId,
    op: UnaryOp,
    arg: ExprId,
    budget: &mut Budget,
    rec: &mut TraceRecorder,
) -> QedxResult<ExprId> {
    rec.stack.push(Frame::Unary(op));
    let s_arg = simplify_expr(arena, arg, budget, rec)?;
    rec.stack.pop();

    let cur = arena.unary(op, s_arg, budget)?;
    let _ = orig;

    match op {
        UnaryOp::Neg => match arena.node(s_arg).clone() {
            ExprNode::Rat(r) => {
                let neg_r = r.neg(budget)?;
                let res = arena.rat(neg_r.clone(), budget)?;
                let (cost, note) = if r.is_neg() {
                    (1, format!("cancel double negation: -({r}) = {neg_r}"))
                } else {
                    (0, String::from("canonicalize negative literal"))
                };
                rec.record(
                    arena,
                    cur,
                    res,
                    RuleId::ConstantFold,
                    StepRelation::Equiv,
                    Vec::new(),
                    cost,
                    note,
                    budget,
                )
            }
            ExprNode::Unary(UnaryOp::Neg, inner) => rec.record(
                arena,
                cur,
                inner,
                RuleId::NegateSimplify,
                StepRelation::Equiv,
                Vec::new(),
                1,
                String::from("cancel double negation"),
                budget,
            ),
            ExprNode::Mul(mut fs) if !fs.is_empty() => {
                if let ExprNode::Rat(r) = arena.node(fs[0]).clone() {
                    let was_neg = r.is_neg();
                    let neg_r = r.neg(budget)?;
                    if neg_r.is_one() && fs.len() > 1 {
                        fs.remove(0);
                    } else {
                        fs[0] = arena.rat(neg_r, budget)?;
                    }
                    let next = if fs.len() == 1 {
                        fs[0]
                    } else {
                        arena.mul(fs, budget)?
                    };
                    let (cost, note) = if was_neg {
                        (1, String::from("cancel double negation"))
                    } else {
                        (0, String::from("internal sign association -(c*x) = (-c)*x"))
                    };
                    rec.record(
                        arena,
                        cur,
                        next,
                        RuleId::NegateSimplify,
                        StepRelation::Equiv,
                        Vec::new(),
                        cost,
                        note,
                        budget,
                    )
                } else {
                    let minus_one = arena.int(-1, budget)?;
                    let rewritten = arena.mul(vec![minus_one, s_arg], budget)?;
                    rec.record(
                        arena,
                        cur,
                        rewritten,
                        RuleId::NegateSimplify,
                        StepRelation::Equiv,
                        Vec::new(),
                        0,
                        String::from("internal negation form (-1)*x"),
                        budget,
                    )
                }
            }
            _ => {
                let minus_one = arena.int(-1, budget)?;
                let rewritten = arena.mul(vec![minus_one, s_arg], budget)?;
                rec.record(
                    arena,
                    cur,
                    rewritten,
                    RuleId::NegateSimplify,
                    StepRelation::Equiv,
                    Vec::new(),
                    0,
                    String::from("internal negation form (-1)*x"),
                    budget,
                )
            }
        },
        UnaryOp::Abs => match arena.node(s_arg).clone() {
            ExprNode::Rat(r) => {
                let abs_r = r.abs(budget)?;
                let res = arena.rat(abs_r, budget)?;
                rec.record(
                    arena,
                    cur,
                    res,
                    RuleId::ConstantFold,
                    StepRelation::Equiv,
                    Vec::new(),
                    1,
                    String::from("evaluate absolute value of rational"),
                    budget,
                )
            }
            _ => Ok(cur),
        },
        UnaryOp::Sqrt => match arena.node(s_arg).clone() {
            ExprNode::Rat(r) => simplify_sqrt_rat(arena, cur, &r, budget, rec),
            _ => Ok(cur),
        },
        UnaryOp::Factorial => match arena.node(s_arg).clone() {
            ExprNode::Rat(r) => {
                if !r.is_int() || r.is_neg() {
                    return Err(QedxError::DomainError(
                        "factorial requires non-negative integer",
                    ));
                }
                if let Some(n_u32) = r.num().to_i64().and_then(|v| u32::try_from(v).ok())
                    && n_u32 <= 1000
                {
                    let val = crate::combinatorics::factorial(n_u32, budget)?;
                    let res = arena.exact_int(val.clone(), budget)?;
                    return rec.record(
                        arena,
                        cur,
                        res,
                        RuleId::ConstantFold,
                        StepRelation::Equiv,
                        Vec::new(),
                        1,
                        format!("evaluate factorial: {n_u32}! = {val}"),
                        budget,
                    );
                }
                Ok(cur)
            }
            _ => Ok(cur),
        },
        UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Sign => {
            match arena.node(s_arg).clone() {
                ExprNode::Rat(r) => {
                    let (q, rem) = r.num().div_rem(&r.den(), budget)?;
                    let den = r.den();
                    let val = match op {
                        UnaryOp::Floor => {
                            if rem.is_neg() {
                                q.sub(&ExactInt::one(), budget)?
                            } else {
                                q
                            }
                        }
                        UnaryOp::Ceil => {
                            if !rem.is_zero() && !rem.is_neg() {
                                q.add(&ExactInt::one(), budget)?
                            } else {
                                q
                            }
                        }
                        UnaryOp::Round => {
                            let two = ExactInt::from_i64(2);
                            let two_abs_rem = rem.abs(budget)?.mul(&two, budget)?;
                            if two_abs_rem >= den {
                                if r.is_neg() {
                                    q.sub(&ExactInt::one(), budget)?
                                } else {
                                    q.add(&ExactInt::one(), budget)?
                                }
                            } else {
                                q
                            }
                        }
                        UnaryOp::Sign => {
                            if r.is_zero() {
                                ExactInt::zero()
                            } else if r.is_neg() {
                                ExactInt::from_i64(-1)
                            } else {
                                ExactInt::one()
                            }
                        }
                        _ => unreachable!(),
                    };
                    let fn_name = match op {
                        UnaryOp::Floor => "floor",
                        UnaryOp::Ceil => "ceil",
                        UnaryOp::Round => "round",
                        UnaryOp::Sign => "sign",
                        _ => unreachable!(),
                    };
                    let res = arena.exact_int(val.clone(), budget)?;
                    rec.record(
                        arena,
                        cur,
                        res,
                        RuleId::ConstantFold,
                        StepRelation::Equiv,
                        Vec::new(),
                        1,
                        format!("evaluate {fn_name}({r}) = {val}"),
                        budget,
                    )
                }
                ExprNode::Const(ConstKind::Pi) => {
                    let v = match op {
                        UnaryOp::Floor | UnaryOp::Round => 3,
                        UnaryOp::Ceil => 4,
                        UnaryOp::Sign => 1,
                        _ => unreachable!(),
                    };
                    let res = arena.int(v, budget)?;
                    rec.record(
                        arena,
                        cur,
                        res,
                        RuleId::ConstantFold,
                        StepRelation::Equiv,
                        Vec::new(),
                        1,
                        format!("evaluate discrete constant function at pi = {v}"),
                        budget,
                    )
                }
                ExprNode::Const(ConstKind::E) => {
                    let v = match op {
                        UnaryOp::Floor => 2,
                        UnaryOp::Ceil | UnaryOp::Round => 3,
                        UnaryOp::Sign => 1,
                        _ => unreachable!(),
                    };
                    let res = arena.int(v, budget)?;
                    rec.record(
                        arena,
                        cur,
                        res,
                        RuleId::ConstantFold,
                        StepRelation::Equiv,
                        Vec::new(),
                        1,
                        format!("evaluate discrete constant function at e = {v}"),
                        budget,
                    )
                }
                _ => Ok(cur),
            }
        }
        UnaryOp::Sin
        | UnaryOp::Cos
        | UnaryOp::Tan
        | UnaryOp::Sec
        | UnaryOp::Csc
        | UnaryOp::Cot
        | UnaryOp::Asin
        | UnaryOp::Acos
        | UnaryOp::Atan
        | UnaryOp::Sinh
        | UnaryOp::Cosh
        | UnaryOp::Tanh
        | UnaryOp::Asinh
        | UnaryOp::Acosh
        | UnaryOp::Atanh
        | UnaryOp::Ln
        | UnaryOp::Log10
        | UnaryOp::Log2
        | UnaryOp::Exp => Ok(cur),
    }
}

fn simplify_sqrt_rat(
    arena: &mut ExprArena,
    cur: ExprId,
    r: &ExactRat,
    budget: &mut Budget,
    rec: &mut TraceRecorder,
) -> QedxResult<ExprId> {
    if r.is_neg() {
        return Err(QedxError::DomainError("square root of negative rational"));
    }
    if r.is_zero() {
        let zero = arena.int(0, budget)?;
        return rec.record(
            arena,
            cur,
            zero,
            RuleId::SqrtSimplify,
            StepRelation::Equiv,
            Vec::new(),
            1,
            String::from("sqrt(0) = 0"),
            budget,
        );
    }
    if r.is_one() {
        let one = arena.int(1, budget)?;
        return rec.record(
            arena,
            cur,
            one,
            RuleId::SqrtSimplify,
            StepRelation::Equiv,
            Vec::new(),
            1,
            String::from("sqrt(1) = 1"),
            budget,
        );
    }

    let p = r.num();
    let q = r.den();
    let (a_num, rad_num) = extract_square_factor(&p, budget)?;
    let (a_den, rad_den) = extract_square_factor(&q, budget)?;

    // sqrt(p/q) = (a_num / (a_den * rad_den)) * sqrt(rad_num * rad_den)
    let rad = rad_num.mul(&rad_den, budget)?;
    let den_coeff = a_den.mul(&rad_den, budget)?;
    let coeff = ExactRat::new(a_num, den_coeff, budget)?;

    let note = if rad.is_one() {
        format!("exact square root: sqrt({r}) = {coeff}")
    } else {
        format!("extract square factor from sqrt({r})")
    };

    let target = if rad.is_one() {
        arena.rat(coeff, budget)?
    } else {
        let rad_expr = arena.exact_int(rad, budget)?;
        let sqrt_rad = arena.unary(UnaryOp::Sqrt, rad_expr, budget)?;
        if coeff.is_one() {
            sqrt_rad
        } else {
            let coeff_expr = arena.rat(coeff, budget)?;
            arena.mul(vec![coeff_expr, sqrt_rad], budget)?
        }
    };

    if target == cur {
        return Ok(cur);
    }

    rec.record(
        arena,
        cur,
        target,
        RuleId::SqrtSimplify,
        StepRelation::Equiv,
        Vec::new(),
        2,
        note,
        budget,
    )
}

/// Decompose `n >= 1` into `(s, r)` such that `n = s^2 * r` with maximal square factor `s^2`
/// found via exact integer square root plus bounded trial factoring.
fn extract_square_factor(n: &ExactInt, budget: &mut Budget) -> QedxResult<(ExactInt, ExactInt)> {
    if n.is_one() {
        return Ok((ExactInt::one(), ExactInt::one()));
    }
    let root = n.isqrt(budget)?;
    let sq = root.mul(&root, budget)?;
    if sq == *n {
        return Ok((root, ExactInt::one()));
    }

    let mut rem = n.clone();
    let mut square = ExactInt::one();

    // Factor out 2^2
    let two = ExactInt::from_i64(2);
    let four = ExactInt::from_i64(4);
    loop {
        budget.consume(1)?;
        let (q, r) = rem.div_rem(&four, budget)?;
        if r.is_zero() {
            square = square.mul(&two, budget)?;
            rem = q;
        } else {
            break;
        }
    }

    // Factor out odd square factors d^2 up to min(isqrt(rem), 10_000)
    let limit = rem.isqrt(budget)?;
    let cap = ExactInt::from_i64(10_000);
    let max_d = if limit < cap { limit } else { cap };
    let mut d: i64 = 3;
    while ExactInt::from_i64(d) <= max_d {
        let d_int = ExactInt::from_i64(d);
        let d_sq = ExactInt::from_i64(d * d);
        if d_sq > rem {
            break;
        }
        loop {
            budget.consume(1)?;
            let (q, r) = rem.div_rem(&d_sq, budget)?;
            if r.is_zero() {
                square = square.mul(&d_int, budget)?;
                rem = q;
            } else {
                break;
            }
        }
        // Also check if remaining rem became a perfect square after division
        let rem_root = rem.isqrt(budget)?;
        let rem_sq = rem_root.mul(&rem_root, budget)?;
        if rem_sq == rem {
            square = square.mul(&rem_root, budget)?;
            rem = ExactInt::one();
            break;
        }
        d += 2;
    }

    Ok((square, rem))
}

fn simplify_pow(
    arena: &mut ExprArena,
    _orig: ExprId,
    base: ExprId,
    exp: ExprId,
    budget: &mut Budget,
    rec: &mut TraceRecorder,
) -> QedxResult<ExprId> {
    rec.stack.push(Frame::PowBase { exp });
    let s_base = simplify_expr(arena, base, budget, rec)?;
    rec.stack.pop();

    rec.stack.push(Frame::PowExp { base: s_base });
    let s_exp = simplify_expr(arena, exp, budget, rec)?;
    rec.stack.pop();

    let cur = arena.pow(s_base, s_exp, budget)?;

    // Check 0^exp
    if let ExprNode::Rat(b_rat) = arena.node(s_base).clone() {
        if b_rat.is_zero() {
            if let ExprNode::Rat(e_rat) = arena.node(s_exp).clone() {
                if e_rat.is_zero() {
                    return Err(QedxError::DomainError("0^0 is undefined"));
                }
                if e_rat.is_neg() {
                    return Err(QedxError::DivisionByZero);
                }
                let zero = arena.int(0, budget)?;
                return rec.record(
                    arena,
                    cur,
                    zero,
                    RuleId::ConstantFold,
                    StepRelation::Equiv,
                    Vec::new(),
                    1,
                    String::from("0 raised to positive power is 0"),
                    budget,
                );
            }
        } else if b_rat.is_one() {
            let one = arena.int(1, budget)?;
            return rec.record(
                arena,
                cur,
                one,
                RuleId::PowOne,
                StepRelation::Equiv,
                Vec::new(),
                1,
                String::from("1^x = 1"),
                budget,
            );
        }
    }

    // Check base^0 and base^1 and rational power folding
    if let ExprNode::Rat(e_rat) = arena.node(s_exp).clone() {
        if e_rat.is_zero() {
            let provably_nonzero = is_provably_nonzero(arena, s_base);
            let conds = if provably_nonzero {
                Vec::new()
            } else {
                vec![Constraint::NonZero(s_base)]
            };
            let one = arena.int(1, budget)?;
            return rec.record(
                arena,
                cur,
                one,
                RuleId::PowZero,
                StepRelation::Equiv,
                conds,
                2,
                String::from("x^0 = 1 (with x != 0)"),
                budget,
            );
        }
        if e_rat.is_one() {
            return rec.record(
                arena,
                cur,
                s_base,
                RuleId::PowOne,
                StepRelation::Equiv,
                Vec::new(),
                1,
                String::from("x^1 = x"),
                budget,
            );
        }
        if let ExprNode::Rat(b_rat) = arena.node(s_base).clone()
            && e_rat.is_int()
                && let Some(e_i32) = e_rat.num().to_i32() {
                    let folded = b_rat.pow_i32(e_i32, budget)?;
                    let res = arena.rat(folded.clone(), budget)?;
                    let base_s = if b_rat.is_neg() || !b_rat.is_int() {
                        format!("({b_rat})")
                    } else {
                        format!("{b_rat}")
                    };
                    return rec.record(
                        arena,
                        cur,
                        res,
                        RuleId::ConstantFold,
                        StepRelation::Equiv,
                        Vec::new(),
                        1,
                        format!("evaluate power: {base_s}^{e_i32} = {folded}"),
                        budget,
                    );
                }
        // (x^a)^k = x^(a*k) when both a and k are integers
        if e_rat.is_int()
            && let ExprNode::Pow(inner_base, inner_exp) = arena.node(s_base).clone()
                && let ExprNode::Rat(inner_e) = arena.node(inner_exp).clone()
                    && inner_e.is_int() {
                        let combined = inner_e.mul(&e_rat, budget)?;
                        let mut conds = Vec::new();
                        if inner_e.is_neg()
                            && !e_rat.is_neg()
                            && !is_provably_nonzero(arena, inner_base)
                        {
                            conds.push(Constraint::NonZero(inner_base));
                        }
                        let new_exp = arena.rat(combined, budget)?;
                        let res = arena.pow(inner_base, new_exp, budget)?;
                        return rec.record(
                            arena,
                            cur,
                            res,
                            RuleId::CombinePowers,
                            StepRelation::Equiv,
                            conds,
                            2,
                            String::from("combine nested integer exponents"),
                            budget,
                        );
                    }
        // (a * b)^k = a^k * b^k when k is an integer
        if e_rat.is_int()
            && let ExprNode::Mul(factors) = arena.node(s_base).clone()
        {
            let mut pow_factors = Vec::with_capacity(factors.len());
            for f in factors {
                pow_factors.push(arena.pow(f, s_exp, budget)?);
            }
            let res = arena.mul(pow_factors, budget)?;
            let (cost, note) = if e_rat == ExactRat::from_i32(-1) {
                (0, String::from("split reciprocal of product"))
            } else {
                (2, String::from("distribute integer exponent over product"))
            };
            return rec.record(
                arena,
                cur,
                res,
                RuleId::CombinePowers,
                StepRelation::Equiv,
                Vec::new(),
                cost,
                note,
                budget,
            );
        }
        // sqrt(u)^(2*k) -> u^k for positive integer k (requiring NonNegative(u) if symbolic)
        if e_rat.is_int()
            && let Some(e_i32) = e_rat.num().to_i32()
            && e_i32 > 0
            && e_i32 % 2 == 0
            && let ExprNode::Unary(UnaryOp::Sqrt, inner) = arena.node(s_base).clone()
        {
            let k = e_i32 / 2;
            let res = if k == 1 {
                inner
            } else {
                let k_exp = arena.int(i64::from(k), budget)?;
                arena.pow(inner, k_exp, budget)?
            };
            let conds = if is_provably_nonneg(arena, inner) {
                Vec::new()
            } else {
                vec![Constraint::NonNegative(inner)]
            };
            return rec.record(
                arena,
                cur,
                res,
                RuleId::SqrtSimplify,
                StepRelation::Equiv,
                conds,
                2,
                String::from("cancel even integer power against square root"),
                budget,
            );
        }
        // Reduce exact complex rational power (a + b*i)^k for integer k (including i^k and (1+i)^2)
        if e_rat.is_int()
            && let Some(e_i32) = e_rat.num().to_i32()
            && e_i32.abs() <= 64
            && let Some((re, im)) = extract_complex_rat(arena, s_base, budget)?
            && !im.is_zero()
        {
            let (out_re, out_im) = complex_rat_pow_i32(&re, &im, e_i32, budget)?;
            let res = build_complex_rat_expr(arena, &out_re, &out_im, budget)?;
            if res != cur {
                return rec.record(
                    arena,
                    cur,
                    res,
                    RuleId::ConstantFold,
                    StepRelation::Equiv,
                    Vec::new(),
                    1,
                    format!("reduce complex integer power (^ {e_i32})"),
                    budget,
                );
            }
        }
    }

    Ok(cur)
}

fn simplify_mul(
    arena: &mut ExprArena,
    _orig: ExprId,
    mut items: Vec<ExprId>,
    budget: &mut Budget,
    rec: &mut TraceRecorder,
) -> QedxResult<ExprId> {
    let mut cur = arena.mul(items.clone(), budget)?;

    // 0. Fold literal rational division factors (`p / q`, `1/(1/2)`, `3/(-6)`) before descending into `Pow(q, -1)`.
    while let Some((pow_idx, q, base_was_exact_rat)) = items.iter().enumerate().find_map(|(idx, &f)| {
        if let ExprNode::Pow(b, e) = arena.node(f)
            && matches!(arena.node(*e), ExprNode::Rat(er) if *er == ExactRat::from_i32(-1))
            && let Some(q_val) = extract_exact_rat_literal(arena, *b, budget)
            && !q_val.is_zero()
        {
            Some((idx, q_val, matches!(arena.node(*b), ExprNode::Rat(_))))
        } else {
            None
        }
    }) {
        if let Some(rat_idx) = items
            .iter()
            .enumerate()
            .position(|(idx, &f)| idx != pow_idx && matches!(arena.node(f), ExprNode::Rat(_)))
        {
            let p = match arena.node(items[rat_idx]) {
                ExprNode::Rat(r) => r.clone(),
                _ => unreachable!(),
            };
            let quot = p.div(&q, budget)?;
            let mut next_items = items.clone();
            next_items[rat_idx] = arena.rat(quot.clone(), budget)?;
            next_items.remove(pow_idx);
            let next = if next_items.len() == 1 {
                next_items[0]
            } else {
                arena.mul(next_items.clone(), budget)?
            };
            let already_irreducible = base_was_exact_rat
                && p.is_int()
                && q.is_int()
                && !q.is_neg()
                && !quot.is_int()
                && p.num() == quot.num()
                && q.num() == quot.den();
            let q_disp = if q.is_neg() || !q.is_int() {
                format!("({q})")
            } else {
                format!("{q}")
            };
            let (cost, note) = if already_irreducible {
                (0, format!("canonicalize fraction {p}/{q_disp}"))
            } else if quot.is_int() {
                (1, format!("divide exact rationals: {p}/{q_disp} = {quot}"))
            } else {
                (1, format!("reduce fraction: {p}/{q_disp} = {quot}"))
            };
            cur = rec.record(
                arena,
                cur,
                next,
                RuleId::DivRewrite,
                StepRelation::Equiv,
                Vec::new(),
                cost,
                note,
                budget,
            )?;
            if next_items.len() == 1 {
                return simplify_expr(arena, cur, budget, rec);
            }
            items = next_items;
        } else {
            let inv_q = ExactRat::one().div(&q, budget)?;
            let mut next_items = items.clone();
            next_items.remove(pow_idx);
            next_items.insert(0, arena.rat(inv_q.clone(), budget)?);
            let next = arena.mul(next_items.clone(), budget)?;
            cur = rec.record(
                arena,
                cur,
                next,
                RuleId::DivRewrite,
                StepRelation::Equiv,
                Vec::new(),
                0,
                format!("rewrite division by {q} as factor {inv_q}"),
                budget,
            )?;
            items = next_items;
        }
    }

    for i in 0..items.len() {
        rec.stack.push(Frame::Mul {
            items: items.clone(),
            idx: i,
        });
        let s = simplify_expr(arena, items[i], budget, rec)?;
        rec.stack.pop();
        items[i] = s;
    }

    cur = arena.mul(items.clone(), budget)?;

    // 1. Flatten nested Mul
    if items
        .iter()
        .any(|&f| matches!(arena.node(f), ExprNode::Mul(_)))
    {
        let mut flat = Vec::new();
        for f in &items {
            if let ExprNode::Mul(sub) = arena.node(*f) {
                flat.extend(sub.iter().copied());
            } else {
                flat.push(*f);
            }
        }
        let next = arena.mul(flat.clone(), budget)?;
        cur = rec.record(
            arena,
            cur,
            next,
            RuleId::FlattenAssoc,
            StepRelation::Equiv,
            Vec::new(),
            1,
            String::from("flatten associative multiplication"),
            budget,
        )?;
        items = flat;
    }

    // 2a. Multiply by zero -> 0
    if items
        .iter()
        .any(|&f| matches!(arena.node(f), ExprNode::Rat(r) if r.is_zero()))
    {
        let zero = arena.int(0, budget)?;
        return rec.record(
            arena,
            cur,
            zero,
            RuleId::MulZero,
            StepRelation::Equiv,
            Vec::new(),
            1,
            String::from("multiplication by zero"),
            budget,
        );
    }

    // 2b. Drop explicit multiplicative identities (1 * ...) cleanly
    if items.len() > 1
        && items
            .iter()
            .any(|&f| matches!(arena.node(f), ExprNode::Rat(r) if r.is_one()))
    {
        let mut rem: Vec<ExprId> = items
            .iter()
            .copied()
            .filter(|&f| !matches!(arena.node(f), ExprNode::Rat(r) if r.is_one()))
            .collect();
        if rem.is_empty() {
            rem.push(arena.int(1, budget)?);
        }
        let next = if rem.len() == 1 {
            rem[0]
        } else {
            arena.mul(rem.clone(), budget)?
        };
        let is_reciprocal_canon = rem.len() == 1
            && matches!(arena.node(rem[0]), ExprNode::Pow(_, exp) if matches!(arena.node(*exp), ExprNode::Rat(er) if er.is_neg()));
        let (cost, note) = if is_reciprocal_canon {
            (0, String::from("internal reciprocal form"))
        } else {
            (1, String::from("drop multiplicative identity (1 *)"))
        };
        cur = rec.record(
            arena,
            cur,
            next,
            RuleId::MulIdentity,
            StepRelation::Equiv,
            Vec::new(),
            cost,
            note,
            budget,
        )?;
        if rem.len() == 1 {
            return Ok(cur);
        }
        items = rem;
    }

    // 2c. Fold remaining rational factors (`rat_count > 1`)
    let mut num_coeff = ExactRat::one();
    let mut rat_strs: Vec<String> = Vec::new();
    let mut non_rat: Vec<ExprId> = Vec::new();
    for &f in &items {
        if let ExprNode::Rat(r) = arena.node(f) {
            rat_strs.push(format!("{r}"));
            num_coeff = num_coeff.mul(r, budget)?;
        } else {
            non_rat.push(f);
        }
    }

    if rat_strs.len() > 1 {
        let mut next_items = Vec::new();
        if !num_coeff.is_one() || non_rat.is_empty() {
            next_items.push(arena.rat(num_coeff.clone(), budget)?);
        }
        next_items.extend(non_rat.iter().copied());
        let next = if next_items.len() == 1 {
            next_items[0]
        } else {
            arena.mul(next_items.clone(), budget)?
        };
        cur = rec.record(
            arena,
            cur,
            next,
            RuleId::ConstantFold,
            StepRelation::Equiv,
            Vec::new(),
            1,
            format!("multiply constants: {} = {num_coeff}", rat_strs.join(" * ")),
            budget,
        )?;
        if next_items.len() == 1 {
            return Ok(cur);
        }
        items = next_items;
    }

    // 3. Combine powers of matching bases ONE base group per step
    type PowerGroup = (ExprId, Vec<(usize, ExactRat, bool)>);
    loop {
        let mut groups: Vec<PowerGroup> = Vec::new();
        for (idx, &f) in items.iter().enumerate() {
            if matches!(arena.node(f), ExprNode::Rat(_)) {
                continue;
            }
            let (base, exp_rat) = match arena.node(f) {
                ExprNode::Pow(b, e) => match arena.node(*e) {
                    ExprNode::Rat(er) => (*b, er.clone()),
                    _ => (f, ExactRat::one()),
                },
                _ => (f, ExactRat::one()),
            };
            let had_neg = exp_rat.is_neg();
            if let Some(g) = groups.iter_mut().find(|(b, _)| *b == base) {
                g.1.push((idx, exp_rat, had_neg));
            } else {
                groups.push((base, vec![(idx, exp_rat, had_neg)]));
            }
        }

        let Some((target_base, occs)) = groups.into_iter().find(|(_, v)| v.len() > 1) else {
            break;
        };

        let mut sum_exp = ExactRat::zero();
        let mut any_neg = false;
        let mut exp_vals = Vec::with_capacity(occs.len());
        for (_, er, hn) in &occs {
            sum_exp = sum_exp.add(er, budget)?;
            any_neg |= *hn;
            exp_vals.push(er.clone());
        }
        let mut conds = Vec::new();
        if any_neg && !sum_exp.is_neg() && !is_provably_nonzero(arena, target_base) {
            conds.push(Constraint::NonZero(target_base));
        }

        let first_idx = occs[0].0;
        let mut next_items = Vec::with_capacity(items.len());
        for (idx, &f) in items.iter().enumerate() {
            if idx == first_idx {
                if !sum_exp.is_zero() {
                    if sum_exp.is_one() {
                        next_items.push(target_base);
                    } else {
                        let e_node = arena.rat(sum_exp.clone(), budget)?;
                        next_items.push(arena.pow(target_base, e_node, budget)?);
                    }
                }
            } else if occs.iter().any(|&(oi, _, _)| oi == idx) {
                continue;
            } else {
                next_items.push(f);
            }
        }
        if next_items.is_empty() {
            next_items.push(arena.int(1, budget)?);
        }
        let next = if next_items.len() == 1 {
            next_items[0]
        } else {
            arena.mul(next_items.clone(), budget)?
        };
        let note = format!(
            "combine exponents ({} = {sum_exp})",
            fmt_signed_sum(&exp_vals)
        );
        cur = rec.record(
            arena,
            cur,
            next,
            RuleId::CombinePowers,
            StepRelation::Equiv,
            conds,
            2,
            note,
            budget,
        )?;
        items = if matches!(arena.node(next), ExprNode::Mul(_)) {
            next_items
        } else {
            break;
        };
    }

    // 4. Canonical sort (rational coefficient first, then cmp_expr)
    if let ExprNode::Mul(mut sorted) = arena.node(cur).clone() {
        let orig_order = sorted.clone();
        sorted.sort_by(|&a, &b| match (arena.node(a), arena.node(b)) {
            (ExprNode::Rat(_), ExprNode::Rat(_)) => arena.cmp_expr(a, b),
            (ExprNode::Rat(_), _) => Ordering::Less,
            (_, ExprNode::Rat(_)) => Ordering::Greater,
            _ => arena.cmp_expr(a, b),
        });
        if sorted != orig_order {
            let next = arena.mul(sorted, budget)?;
            cur = rec.record(
                arena,
                cur,
                next,
                RuleId::SortCanonical,
                StepRelation::Equiv,
                Vec::new(),
                1,
                String::from("canonically order product factors"),
                budget,
            )?;
        }
    }

    let _ = items;
    Ok(cur)
}

fn simplify_add(
    arena: &mut ExprArena,
    _orig: ExprId,
    mut items: Vec<ExprId>,
    budget: &mut Budget,
    rec: &mut TraceRecorder,
) -> QedxResult<ExprId> {
    for i in 0..items.len() {
        rec.stack.push(Frame::Add {
            items: items.clone(),
            idx: i,
        });
        let s = simplify_expr(arena, items[i], budget, rec)?;
        rec.stack.pop();
        items[i] = s;
    }

    let mut cur = arena.add(items.clone(), budget)?;

    // 1. Flatten nested Add
    if items
        .iter()
        .any(|&t| matches!(arena.node(t), ExprNode::Add(_)))
    {
        let mut flat = Vec::new();
        for t in &items {
            if let ExprNode::Add(sub) = arena.node(*t) {
                flat.extend(sub.iter().copied());
            } else {
                flat.push(*t);
            }
        }
        let next = arena.add(flat.clone(), budget)?;
        cur = rec.record(
            arena,
            cur,
            next,
            RuleId::FlattenAssoc,
            StepRelation::Equiv,
            Vec::new(),
            1,
            String::from("flatten associative addition"),
            budget,
        )?;
        items = flat;
    }

    // 2a. Drop additive identity terms (+ 0) separately so AddIdentity structural checks match cleanly
    if items.len() > 1
        && items
            .iter()
            .any(|&t| matches!(arena.node(t), ExprNode::Rat(r) if r.is_zero()))
    {
        let mut rem: Vec<ExprId> = items
            .iter()
            .copied()
            .filter(|&t| !matches!(arena.node(t), ExprNode::Rat(r) if r.is_zero()))
            .collect();
        if rem.is_empty() {
            rem.push(arena.int(0, budget)?);
        }
        let next = if rem.len() == 1 {
            rem[0]
        } else {
            arena.add(rem.clone(), budget)?
        };
        cur = rec.record(
            arena,
            cur,
            next,
            RuleId::AddIdentity,
            StepRelation::Equiv,
            Vec::new(),
            1,
            String::from("drop additive identity (+ 0)"),
            budget,
        )?;
        if rem.len() == 1 {
            return Ok(cur);
        }
        items = rem;
    }

    // 2b. Fold remaining non-zero rational terms with common-denominator annotation when applicable
    let mut const_sum = ExactRat::zero();
    let mut rat_terms: Vec<ExactRat> = Vec::new();
    let mut non_rat = Vec::new();
    for &t in &items {
        if let ExprNode::Rat(r) = arena.node(t) {
            rat_terms.push(r.clone());
            const_sum = const_sum.add(r, budget)?;
        } else {
            non_rat.push(t);
        }
    }

    if rat_terms.len() > 1 {
        let mut next_items = non_rat.clone();
        if !const_sum.is_zero() || next_items.is_empty() {
            next_items.push(arena.rat(const_sum.clone(), budget)?);
        }
        let next = if next_items.len() == 1 {
            next_items[0]
        } else {
            arena.add(next_items.clone(), budget)?
        };
        let note = format_const_sum_note(&rat_terms, &const_sum);
        cur = rec.record(
            arena,
            cur,
            next,
            RuleId::ConstantFold,
            StepRelation::Equiv,
            Vec::new(),
            1,
            note,
            budget,
        )?;
        if next_items.len() == 1 {
            return Ok(cur);
        }
        items = next_items;
    }

    // 3. Combine like terms ONE group per step for clear pedagogical granularity
    type LikeTermGroup = (Vec<ExprId>, Vec<(usize, ExactRat)>);
    loop {
        let mut groups: Vec<LikeTermGroup> = Vec::new();
        for (idx, &t) in items.iter().enumerate() {
            if matches!(arena.node(t), ExprNode::Rat(_)) {
                continue;
            }
            let (coeff, core) = split_term_coeff(arena, t);
            if let Some(g) = groups.iter_mut().find(|(k, _)| *k == core) {
                g.1.push((idx, coeff));
            } else {
                groups.push((core, vec![(idx, coeff)]));
            }
        }

        let Some((core, occs)) = groups.into_iter().find(|(_, v)| v.len() > 1) else {
            break;
        };

        let mut sum_coeff = ExactRat::zero();
        let mut coeff_vals = Vec::with_capacity(occs.len());
        for (_, c) in &occs {
            sum_coeff = sum_coeff.add(c, budget)?;
            coeff_vals.push(c.clone());
        }

        let first_idx = occs[0].0;
        let mut rebuilt = Vec::with_capacity(items.len());
        for (idx, &t) in items.iter().enumerate() {
            if idx == first_idx {
                if !sum_coeff.is_zero() {
                    if sum_coeff.is_one() {
                        rebuilt.push(if core.len() == 1 {
                            core[0]
                        } else {
                            arena.mul(core.clone(), budget)?
                        });
                    } else {
                        let mut factors = Vec::with_capacity(core.len() + 1);
                        factors.push(arena.rat(sum_coeff.clone(), budget)?);
                        factors.extend(core.iter().copied());
                        rebuilt.push(arena.mul(factors, budget)?);
                    }
                }
            } else if occs.iter().any(|&(oi, _)| oi == idx) {
                continue;
            } else {
                rebuilt.push(t);
            }
        }
        if rebuilt.is_empty() {
            rebuilt.push(arena.int(0, budget)?);
        }
        let next = if rebuilt.len() == 1 {
            rebuilt[0]
        } else {
            arena.add(rebuilt.clone(), budget)?
        };
        let note = if sum_coeff.is_zero() {
            String::from("cancel opposite like terms (sum = 0)")
        } else {
            format!("combine like terms: {} = {sum_coeff}", fmt_signed_sum(&coeff_vals))
        };
        cur = rec.record(
            arena,
            cur,
            next,
            RuleId::CombineLikeTerms,
            StepRelation::Equiv,
            Vec::new(),
            2,
            note,
            budget,
        )?;
        items = if matches!(arena.node(next), ExprNode::Add(_)) {
            rebuilt
        } else {
            break;
        };
    }

    // 4. Canonical sort of sum terms
    if let ExprNode::Add(mut sorted) = arena.node(cur).clone() {
        let orig_order = sorted.clone();
        sorted.sort_by(|&a, &b| arena.cmp_expr(a, b));
        if sorted != orig_order {
            let next = arena.add(sorted, budget)?;
            cur = rec.record(
                arena,
                cur,
                next,
                RuleId::SortCanonical,
                StepRelation::Equiv,
                Vec::new(),
                1,
                String::from("canonically order sum terms"),
                budget,
            )?;
        }
    }

    Ok(cur)
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

pub(crate) fn extract_exact_rat_literal(
    arena: &ExprArena,
    id: ExprId,
    budget: &mut Budget,
) -> Option<ExactRat> {
    match arena.node(id) {
        ExprNode::Rat(r) => Some(r.clone()),
        ExprNode::Unary(UnaryOp::Neg, inner) => {
            if let ExprNode::Rat(r) = arena.node(*inner) {
                r.neg(budget).ok()
            } else {
                None
            }
        }
        ExprNode::Mul(fs) if fs.len() == 2 => {
            if let (ExprNode::Rat(n), ExprNode::Pow(d_id, e_id)) =
                (arena.node(fs[0]), arena.node(fs[1]))
                && let ExprNode::Rat(d) = arena.node(*d_id)
                && !d.is_zero()
                && matches!(arena.node(*e_id), ExprNode::Rat(e) if *e == ExactRat::from_i32(-1))
            {
                n.div(d, budget).ok()
            } else {
                None
            }
        }
        _ => None,
    }
}

fn fmt_signed_sum(terms: &[ExactRat]) -> String {
    let mut out = String::new();
    for (i, t) in terms.iter().enumerate() {
        if i == 0 {
            out.push_str(&format!("{t}"));
        } else if t.is_neg() {
            let abs_s = t
                .abs(&mut Budget::default_native())
                .map(|r| format!("{r}"))
                .unwrap_or_else(|_| String::from(format!("{t}").trim_start_matches('-')));
            out.push_str(" - ");
            out.push_str(&abs_s);
        } else {
            out.push_str(" + ");
            out.push_str(&format!("{t}"));
        }
    }
    out
}

fn format_const_sum_note(terms: &[ExactRat], sum: &ExactRat) -> String {
    if terms.len() == 2
        && let (Some(n1), Some(d1), Some(n2), Some(d2)) = (
            terms[0].num().to_i64(),
            terms[0].den().to_i64(),
            terms[1].num().to_i64(),
            terms[1].den().to_i64(),
        )
        && (d1 > 1 || d2 > 1)
        && d1 <= 100
        && d2 <= 100
        && d1 != d2
    {
        let lcd = (d1 / gcd_i64(d1, d2)) * d2;
        if lcd <= 1000 {
            let s1 = n1 * (lcd / d1);
            let s2 = n2 * (lcd / d2);
            let orig_expr = fmt_signed_sum(terms);
            let scaled_expr = if s2 < 0 {
                format!("{s1}/{lcd} - {}/{lcd}", -s2)
            } else {
                format!("{s1}/{lcd} + {s2}/{lcd}")
            };
            return format!("add fractions: {orig_expr} = {scaled_expr} = {sum}");
        }
    }
    format!("add constants: {} = {sum}", fmt_signed_sum(terms))
}

fn split_term_coeff(arena: &ExprArena, term: ExprId) -> (ExactRat, Vec<ExprId>) {
    match arena.node(term) {
        ExprNode::Mul(factors) if !factors.is_empty() => {
            if let ExprNode::Rat(r) = arena.node(factors[0]) {
                (r.clone(), factors[1..].to_vec())
            } else {
                (ExactRat::one(), factors.clone())
            }
        }
        _ => (ExactRat::one(), vec![term]),
    }
}

fn is_provably_nonzero(arena: &ExprArena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Rat(r) => !r.is_zero(),
        ExprNode::Const(ConstKind::Pi | ConstKind::E | ConstKind::ImagI) => true,
        _ => false,
    }
}

fn is_provably_nonneg(arena: &ExprArena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Rat(r) => !r.is_neg(),
        ExprNode::Const(ConstKind::Pi | ConstKind::E) => true,
        ExprNode::Unary(UnaryOp::Exp | UnaryOp::Abs | UnaryOp::Sqrt | UnaryOp::Cosh, _) => true,
        _ => false,
    }
}

/// Distribute sums over products and non-negative integer powers (`<= 8`),
/// then canonicalize the expanded form via [`simplify`].
pub fn expand_expr(
    arena: &mut ExprArena,
    id: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let raw = expand_dist_rec(arena, id, budget, 0)?;
    Ok(simplify(arena, raw, budget)?.final_expr)
}

fn expand_dist_rec(
    arena: &mut ExprArena,
    id: ExprId,
    budget: &mut Budget,
    depth: u8,
) -> QedxResult<ExprId> {
    budget.consume(1)?;
    if depth > 14 {
        return Ok(id);
    }
    match arena.node(id).clone() {
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => Ok(id),
        ExprNode::Unary(op, x) => {
            let sx = expand_dist_rec(arena, x, budget, depth + 1)?;
            arena.unary(op, sx, budget)
        }
        ExprNode::Add(terms) => {
            let mut out = Vec::with_capacity(terms.len());
            for t in terms {
                out.push(expand_dist_rec(arena, t, budget, depth + 1)?);
            }
            arena.add(out, budget)
        }
        ExprNode::Mul(factors) => {
            if factors.is_empty() {
                return arena.int(1, budget);
            }
            let mut acc = expand_dist_rec(arena, factors[0], budget, depth + 1)?;
            for &f in &factors[1..] {
                let sf = expand_dist_rec(arena, f, budget, depth + 1)?;
                acc = dist_mul_pair(arena, acc, sf, budget)?;
            }
            Ok(acc)
        }
        ExprNode::Pow(b, e) => {
            let sb = expand_dist_rec(arena, b, budget, depth + 1)?;
            if let ExprNode::Rat(er) = arena.node(e).clone()
                && er.is_int()
                && let Some(k) = er.num().to_i32()
                && (0..=8).contains(&k)
                && matches!(arena.node(sb), ExprNode::Add(_))
            {
                if k == 0 {
                    return arena.int(1, budget);
                }
                let mut acc = sb;
                for _ in 1..k {
                    acc = dist_mul_pair(arena, acc, sb, budget)?;
                }
                return Ok(acc);
            }
            arena.pow(sb, e, budget)
        }
        ExprNode::Rel(op, l, r) => {
            let sl = expand_dist_rec(arena, l, budget, depth + 1)?;
            let sr = expand_dist_rec(arena, r, budget, depth + 1)?;
            arena.rel(op, sl, sr, budget)
        }
    }
}

fn dist_mul_pair(
    arena: &mut ExprArena,
    a: ExprId,
    b: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let a_terms: Vec<ExprId> = match arena.node(a) {
        ExprNode::Add(ts) => ts.clone(),
        _ => vec![a],
    };
    let b_terms: Vec<ExprId> = match arena.node(b) {
        ExprNode::Add(ts) => ts.clone(),
        _ => vec![b],
    };
    if a_terms.len().saturating_mul(b_terms.len()) > 128 {
        return arena.mul(vec![a, b], budget);
    }
    let mut prod_terms = Vec::with_capacity(a_terms.len() * b_terms.len());
    for &at in &a_terms {
        for &bt in &b_terms {
            prod_terms.push(arena.mul(vec![at, bt], budget)?);
        }
    }
    arena.add(prod_terms, budget)
}

fn extract_complex_rat(
    arena: &ExprArena,
    id: ExprId,
    budget: &mut Budget,
) -> QedxResult<Option<(ExactRat, ExactRat)>> {
    budget.consume(1)?;
    match arena.node(id) {
        ExprNode::Rat(r) => Ok(Some((r.clone(), ExactRat::zero()))),
        ExprNode::Const(ConstKind::ImagI) => Ok(Some((ExactRat::zero(), ExactRat::one()))),
        ExprNode::Unary(UnaryOp::Neg, inner) => {
            let Some((re, im)) = extract_complex_rat(arena, *inner, budget)? else {
                return Ok(None);
            };
            Ok(Some((re.neg(budget)?, im.neg(budget)?)))
        }
        ExprNode::Mul(fs) => {
            let mut re = ExactRat::one();
            let mut im = ExactRat::zero();
            for &f in fs {
                let Some((fr, fi)) = extract_complex_rat(arena, f, budget)? else {
                    return Ok(None);
                };
                let next_re = re.mul(&fr, budget)?.sub(&im.mul(&fi, budget)?, budget)?;
                let next_im = re.mul(&fi, budget)?.add(&im.mul(&fr, budget)?, budget)?;
                re = next_re;
                im = next_im;
            }
            Ok(Some((re, im)))
        }
        ExprNode::Add(ts) => {
            let mut re = ExactRat::zero();
            let mut im = ExactRat::zero();
            for &t in ts {
                let Some((tr, ti)) = extract_complex_rat(arena, t, budget)? else {
                    return Ok(None);
                };
                re = re.add(&tr, budget)?;
                im = im.add(&ti, budget)?;
            }
            Ok(Some((re, im)))
        }
        _ => Ok(None),
    }
}

fn complex_rat_pow_i32(
    re: &ExactRat,
    im: &ExactRat,
    exp: i32,
    budget: &mut Budget,
) -> QedxResult<(ExactRat, ExactRat)> {
    if re.is_zero() && im.is_zero() && exp <= 0 {
        return Err(QedxError::DivisionByZero);
    }
    let (mut br, mut bi) = if exp < 0 {
        let norm2 = re.mul(re, budget)?.add(&im.mul(im, budget)?, budget)?;
        (re.div(&norm2, budget)?, im.neg(budget)?.div(&norm2, budget)?)
    } else {
        (re.clone(), im.clone())
    };
    let mut acc_r = ExactRat::one();
    let mut acc_i = ExactRat::zero();
    let mut e = exp.unsigned_abs();
    while e > 0 {
        budget.consume(1)?;
        if e & 1 == 1 {
            let nr = acc_r.mul(&br, budget)?.sub(&acc_i.mul(&bi, budget)?, budget)?;
            let ni = acc_r.mul(&bi, budget)?.add(&acc_i.mul(&br, budget)?, budget)?;
            acc_r = nr;
            acc_i = ni;
        }
        e >>= 1;
        if e > 0 {
            let nr = br.mul(&br, budget)?.sub(&bi.mul(&bi, budget)?, budget)?;
            let ni = br.mul(&bi, budget)?.add(&bi.mul(&br, budget)?, budget)?;
            br = nr;
            bi = ni;
        }
    }
    Ok((acc_r, acc_i))
}

fn build_complex_rat_expr(
    arena: &mut ExprArena,
    re: &ExactRat,
    im: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    if im.is_zero() {
        return arena.rat(re.clone(), budget);
    }
    let imag_i = arena.sym_const(ConstKind::ImagI, budget)?;
    let im_term = if im.is_one() {
        imag_i
    } else {
        let im_rat = arena.rat(im.clone(), budget)?;
        arena.mul(vec![im_rat, imag_i], budget)?
    };
    if re.is_zero() {
        Ok(im_term)
    } else {
        let re_term = arena.rat(re.clone(), budget)?;
        arena.add(vec![re_term, im_term], budget)
    }
}
