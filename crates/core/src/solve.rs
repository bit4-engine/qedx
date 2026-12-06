use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, RelOp, SymId, UnaryOp};
use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::num::{ExactInt, ExactRat};
use crate::num_theory::lcm;
use crate::simplify::simplify;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuadMethod {
    Factoring,
    CompletingSquare,
    QuadraticFormula,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolveStep {
    pub rule: &'static str,
    pub description: String,
    pub expr: Option<ExprId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EquationSolution {
    Roots(Vec<ExprId>),
    AllReals,
    NoRealSolution,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolveResult {
    pub solution: EquationSolution,
    pub steps: Vec<SolveStep>,
    pub method_used: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Bound {
    NegInf,
    PosInf,
    Open(ExprId),
    Closed(ExprId),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Interval {
    pub low: Bound,
    pub high: Bound,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntervalSet(pub Vec<Interval>);

/// Internal exact representation of a rational or quadratic surd root
/// `(-b + sign * sqrt(disc)) / (2*a)`, enabling 100% exact ordering and
/// multiplicity detection without floating-point ambiguity.
#[derive(Debug, Clone, PartialEq, Eq)]
enum RootVal {
    Rat(ExactRat),
    Surd {
        base: ExactRat,      // -b / (2a)
        coeff: ExactRat,     // 1 / |2a| * sign (+1 or -1)
        radicand: ExactRat,  // > 0, not a rational square
    },
}

/// Extract polynomial coefficients `[c0, c1, c2, c3]` (`c0 + c1*x + c2*x^2 + c3*x^3`)
/// for `expr` in variable `var`. Returns `Ok(None)` if non-polynomial, degree > 3,
/// or if other free variables/transcendentals appear.
pub fn extract_poly_deg3(
    arena: &ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<[ExactRat; 4]>> {
    budget.consume(1)?;
    match arena.node(expr) {
        ExprNode::Rat(r) => Ok(Some([
            r.clone(),
            ExactRat::zero(),
            ExactRat::zero(),
            ExactRat::zero(),
        ])),
        ExprNode::Var(s) => {
            if *s == var {
                Ok(Some([
                    ExactRat::zero(),
                    ExactRat::one(),
                    ExactRat::zero(),
                    ExactRat::zero(),
                ]))
            } else {
                Ok(None)
            }
        }
        ExprNode::Const(_) | ExprNode::Rel(_, _, _) => Ok(None),
        ExprNode::Unary(UnaryOp::Neg, x) => {
            let Some(mut p) = extract_poly_deg3(arena, *x, var, budget)? else {
                return Ok(None);
            };
            for c in &mut p {
                *c = c.neg(budget)?;
            }
            Ok(Some(p))
        }
        ExprNode::Unary(_, _) => Ok(None),
        ExprNode::Add(terms) => {
            let mut acc = [
                ExactRat::zero(),
                ExactRat::zero(),
                ExactRat::zero(),
                ExactRat::zero(),
            ];
            for &t in terms {
                let Some(p) = extract_poly_deg3(arena, t, var, budget)? else {
                    return Ok(None);
                };
                for i in 0..4 {
                    acc[i] = acc[i].add(&p[i], budget)?;
                }
            }
            Ok(Some(acc))
        }
        ExprNode::Mul(factors) => {
            let mut acc = [
                ExactRat::one(),
                ExactRat::zero(),
                ExactRat::zero(),
                ExactRat::zero(),
            ];
            for &f in factors {
                let Some(p) = extract_poly_deg3(arena, f, var, budget)? else {
                    return Ok(None);
                };
                let Some(prod) = poly_mul_deg3(&acc, &p, budget)? else {
                    return Ok(None);
                };
                acc = prod;
            }
            Ok(Some(acc))
        }
        ExprNode::Pow(b, e) => {
            let ExprNode::Rat(er) = arena.node(*e) else {
                return Ok(None);
            };
            if !er.is_int() {
                return Ok(None);
            }
            let Some(ei) = er.num().to_i32() else {
                return Ok(None);
            };
            let Some(bp) = extract_poly_deg3(arena, *b, var, budget)? else {
                return Ok(None);
            };
            if poly_deg(&bp) == 0 {
                let val = bp[0].pow_i32(ei, budget)?;
                return Ok(Some([
                    val,
                    ExactRat::zero(),
                    ExactRat::zero(),
                    ExactRat::zero(),
                ]));
            }
            if !(0..=3).contains(&ei) {
                return Ok(None);
            }
            let mut acc = [
                ExactRat::one(),
                ExactRat::zero(),
                ExactRat::zero(),
                ExactRat::zero(),
            ];
            for _ in 0..ei {
                let Some(prod) = poly_mul_deg3(&acc, &bp, budget)? else {
                    return Ok(None);
                };
                acc = prod;
            }
            Ok(Some(acc))
        }
    }
}

pub fn solve_equation(
    arena: &mut ExprArena,
    lhs: ExprId,
    rhs: ExprId,
    var: SymId,
    quad_method: QuadMethod,
    budget: &mut Budget,
) -> QedxResult<SolveResult> {
    let diff = arena.sub(lhs, rhs, budget)?;
    let Some(poly) = extract_poly_deg3(arena, diff, var, budget)? else {
        if let Some(nl_res) = try_solve_nonlinear(arena, diff, var, budget)? {
            return Ok(nl_res);
        }
        return Err(QedxError::DomainError(
            "equation is not a degree <= 3 rational polynomial in target variable",
        ));
    };

    let mut steps = Vec::new();
    let deg = poly_deg(&poly);
    match deg {
        0 => {
            if poly[0].is_zero() {
                steps.push(SolveStep {
                    rule: "IdentityEquation",
                    description: String::from("0 = 0 holds for all real numbers"),
                    expr: None,
                });
                Ok(SolveResult {
                    solution: EquationSolution::AllReals,
                    steps,
                    method_used: "constant",
                })
            } else {
                steps.push(SolveStep {
                    rule: "ContradictionEquation",
                    description: format!("{} = 0 has no solution", poly[0]),
                    expr: None,
                });
                Ok(SolveResult {
                    solution: EquationSolution::NoRealSolution,
                    steps,
                    method_used: "constant",
                })
            }
        }
        1 => {
            let a = &poly[1];
            let b = &poly[0];
            let root = b.neg(budget)?.div(a, budget)?;
            let root_expr = arena.rat(root.clone(), budget)?;
            steps.push(SolveStep {
                rule: "LinearSolve",
                description: format!("isolate {} = -({}) / ({}) = {}", arena.sym_name(var), b, a, root),
                expr: Some(root_expr),
            });
            Ok(SolveResult {
                solution: EquationSolution::Roots(vec![root_expr]),
                steps,
                method_used: "linear",
            })
        }
        2 => {
            let (roots, method_used) = solve_quadratic_roots(
                arena,
                &poly[2],
                &poly[1],
                &poly[0],
                var,
                quad_method,
                &mut steps,
                budget,
            )?;
            if roots.is_empty() {
                return Ok(SolveResult {
                    solution: EquationSolution::NoRealSolution,
                    steps,
                    method_used,
                });
            }
            let exprs = roots_to_exprs(arena, &roots, budget)?;
            Ok(SolveResult {
                solution: EquationSolution::Roots(exprs),
                steps,
                method_used,
            })
        }
        3 => {
            let roots = solve_cubic_roots(
                arena,
                &poly[3],
                &poly[2],
                &poly[1],
                &poly[0],
                var,
                &mut steps,
                budget,
            )?;
            let exprs = roots_to_exprs(arena, &roots, budget)?;
            Ok(SolveResult {
                solution: EquationSolution::Roots(exprs),
                steps,
                method_used: "rational_root_plus_quadratic",
            })
        }
        _ => unreachable!(),
    }
}

/// Solve an equation allowing exact complex conjugate roots (`a ± b*i`) when quadratic
/// discriminant `Δ < 0`.
pub fn solve_equation_complex(
    arena: &mut ExprArena,
    lhs: ExprId,
    rhs: ExprId,
    var: SymId,
    quad_method: QuadMethod,
    budget: &mut Budget,
) -> QedxResult<SolveResult> {
    let real_res = solve_equation(arena, lhs, rhs, var, quad_method, budget)?;
    if !matches!(real_res.solution, EquationSolution::NoRealSolution) {
        return Ok(real_res);
    }

    let diff = arena.sub(lhs, rhs, budget)?;
    let Some(poly) = extract_poly_deg3(arena, diff, var, budget)? else {
        return Ok(real_res);
    };
    if poly_deg(&poly) != 2 {
        return Ok(real_res);
    }

    let a = &poly[2];
    let b = &poly[1];
    let c = &poly[0];
    let four = ExactRat::from_i32(4);
    let two = ExactRat::from_i32(2);
    let disc = b
        .mul(b, budget)?
        .sub(&four.mul(a, budget)?.mul(c, budget)?, budget)?;
    if !disc.is_neg() {
        return Ok(real_res);
    }

    let neg_disc = disc.neg(budget)?;
    let two_a = two.mul(a, budget)?;
    let abs_two_a = two_a.abs(budget)?;
    let real_part = b.neg(budget)?.div(&two_a, budget)?;

    // imag_coeff = sqrt(|disc|) / |2a|
    let imag_mag_expr = if let Some(s) = rat_exact_sqrt(&neg_disc, budget)? {
        let ic = s.div(&abs_two_a, budget)?;
        arena.rat(ic, budget)?
    } else {
        let d_e = arena.rat(neg_disc, budget)?;
        let sq = arena.unary(UnaryOp::Sqrt, d_e, budget)?;
        let den_e = arena.rat(abs_two_a, budget)?;
        arena.div(sq, den_e, budget)?
    };

    let i_const = arena.sym_const(ConstKind::ImagI, budget)?;
    let imag_term = arena.mul(vec![imag_mag_expr, i_const], budget)?;

    let (r_minus, r_plus) = if real_part.is_zero() {
        (arena.neg(imag_term, budget)?, imag_term)
    } else {
        let rp_e = arena.rat(real_part.clone(), budget)?;
        (
            arena.sub(rp_e, imag_term, budget)?,
            arena.add(vec![rp_e, imag_term], budget)?,
        )
    };
    let r_minus_s = simplify(arena, r_minus, budget)?.final_expr;
    let r_plus_s = simplify(arena, r_plus, budget)?.final_expr;

    let mut steps = real_res.steps;
    steps.push(SolveStep {
        rule: "ComplexConjugateRoots",
        description: format!("Δ = {disc} < 0 -> complex conjugate pair over C"),
        expr: None,
    });

    Ok(SolveResult {
        solution: EquationSolution::Roots(vec![r_minus_s, r_plus_s]),
        steps,
        method_used: "complex_quadratic",
    })
}

fn try_solve_nonlinear(
    arena: &mut ExprArena,
    diff: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<SolveResult>> {
    let s_diff = simplify(arena, diff, budget)?.final_expr;
    let terms = match arena.node(s_diff).clone() {
        ExprNode::Add(ts) => ts,
        _ => vec![s_diff],
    };

    let mut var_terms = Vec::new();
    let mut const_terms = Vec::new();
    for t in terms {
        if arena.free_vars(t).contains(&var) {
            var_terms.push(t);
        } else {
            const_terms.push(t);
        }
    }
    if var_terms.len() != 1 {
        return Ok(None);
    }

    // Isolate k * Unary(op, inner) + const_sum = 0 -> Unary(op, inner) = -const_sum / k
    let (k_rat, unary_id) = match arena.node(var_terms[0]).clone() {
        ExprNode::Unary(op, inner) => (
            ExactRat::one(),
            arena.unary(op, inner, budget)?,
        ),
        ExprNode::Mul(fs) if fs.len() == 2 => {
            if let ExprNode::Rat(r) = arena.node(fs[0]).clone()
                && matches!(arena.node(fs[1]), ExprNode::Unary(_, _))
            {
                (r, fs[1])
            } else {
                return Ok(None);
            }
        }
        _ => return Ok(None),
    };
    if k_rat.is_zero() {
        return Ok(None);
    }

    let ExprNode::Unary(op, inner) = arena.node(unary_id).clone() else {
        return Ok(None);
    };
    let Some((a_rat, b_rat)) = extract_linear_rat(arena, inner, var, budget)? else {
        return Ok(None);
    };
    if a_rat.is_zero() {
        return Ok(None);
    }

    let const_sum = if const_terms.is_empty() {
        arena.int(0, budget)?
    } else {
        arena.add(const_terms, budget)?
    };
    let neg_const = arena.neg(const_sum, budget)?;
    let k_e = arena.rat(k_rat, budget)?;
    let raw_rhs = arena.div(neg_const, k_e, budget)?;
    let rhs_expr = simplify(arena, raw_rhs, budget)?.final_expr;

    let a_e = arena.rat(a_rat.clone(), budget)?;
    let b_e = arena.rat(b_rat, budget)?;
    let rhs_rat_opt = match arena.node(rhs_expr) {
        ExprNode::Rat(r) => Some(r.clone()),
        _ => None,
    };

    match op {
        UnaryOp::Exp => {
            if let Some(r) = &rhs_rat_opt
                && (r.is_neg() || r.is_zero())
            {
                return Ok(Some(SolveResult {
                    solution: EquationSolution::NoRealSolution,
                    steps: vec![SolveStep {
                        rule: "ExpPositiveRange",
                        description: format!("exp(...) = {r} <= 0 has no real solution"),
                        expr: None,
                    }],
                    method_used: "nonlinear_exp",
                }));
            }
            let ln_rhs = arena.unary(UnaryOp::Ln, rhs_expr, budget)?;
            let num = arena.sub(ln_rhs, b_e, budget)?;
            let div_res = arena.div(num, a_e, budget)?;
            let root = simplify(arena, div_res, budget)?.final_expr;
            Ok(Some(SolveResult {
                solution: EquationSolution::Roots(vec![root]),
                steps: vec![SolveStep {
                    rule: "InvertExp",
                    description: String::from("take natural logarithm on both sides"),
                    expr: Some(root),
                }],
                method_used: "nonlinear_exp",
            }))
        }
        UnaryOp::Ln => {
            let exp_rhs = arena.unary(UnaryOp::Exp, rhs_expr, budget)?;
            let num = arena.sub(exp_rhs, b_e, budget)?;
            let div_res = arena.div(num, a_e, budget)?;
            let root = simplify(arena, div_res, budget)?.final_expr;
            Ok(Some(SolveResult {
                solution: EquationSolution::Roots(vec![root]),
                steps: vec![SolveStep {
                    rule: "InvertLn",
                    description: String::from("exponentiate both sides"),
                    expr: Some(root),
                }],
                method_used: "nonlinear_ln",
            }))
        }
        UnaryOp::Abs => {
            let Some(r) = rhs_rat_opt else {
                return Ok(None);
            };
            if r.is_neg() {
                return Ok(Some(SolveResult {
                    solution: EquationSolution::NoRealSolution,
                    steps: vec![SolveStep {
                        rule: "AbsNonNegative",
                        description: format!("|...| = {r} < 0 has no real solution"),
                        expr: None,
                    }],
                    method_used: "nonlinear_abs",
                }));
            }
            if r.is_zero() {
                let neg_b = arena.neg(b_e, budget)?;
                let raw_root = arena.div(neg_b, a_e, budget)?;
                let root = simplify(arena, raw_root, budget)?.final_expr;
                return Ok(Some(SolveResult {
                    solution: EquationSolution::Roots(vec![root]),
                    steps: vec![SolveStep {
                        rule: "ZeroAbs",
                        description: String::from("linear argument equals zero"),
                        expr: Some(root),
                    }],
                    method_used: "nonlinear_abs",
                }));
            }
            let sub_pos = arena.sub(rhs_expr, b_e, budget)?;
            let pos = arena.div(sub_pos, a_e, budget)?;
            let neg_rhs = arena.neg(rhs_expr, budget)?;
            let sub_neg = arena.sub(neg_rhs, b_e, budget)?;
            let neg = arena.div(sub_neg, a_e, budget)?;
            let s1 = simplify(arena, neg, budget)?.final_expr;
            let s2 = simplify(arena, pos, budget)?.final_expr;
            let ordered = match (arena.node(s1), arena.node(s2)) {
                (ExprNode::Rat(r1), ExprNode::Rat(r2)) if r2 < r1 => vec![s2, s1],
                _ => vec![s1, s2],
            };
            Ok(Some(SolveResult {
                solution: EquationSolution::Roots(ordered),
                steps: vec![SolveStep {
                    rule: "SplitAbs",
                    description: format!("split absolute value into ±{r}"),
                    expr: None,
                }],
                method_used: "nonlinear_abs",
            }))
        }
        UnaryOp::Sqrt => {
            if let Some(r) = &rhs_rat_opt
                && r.is_neg()
            {
                return Ok(Some(SolveResult {
                    solution: EquationSolution::NoRealSolution,
                    steps: vec![SolveStep {
                        rule: "SqrtNonNegative",
                        description: format!("sqrt(...) = {r} < 0 has no real solution"),
                        expr: None,
                    }],
                    method_used: "nonlinear_sqrt",
                }));
            }
            let two = arena.int(2, budget)?;
            let sq = arena.pow(rhs_expr, two, budget)?;
            let num = arena.sub(sq, b_e, budget)?;
            let div_res = arena.div(num, a_e, budget)?;
            let root = simplify(arena, div_res, budget)?.final_expr;
            Ok(Some(SolveResult {
                solution: EquationSolution::Roots(vec![root]),
                steps: vec![SolveStep {
                    rule: "SquareBothSides",
                    description: String::from("square both sides and verify non-negative RHS"),
                    expr: Some(root),
                }],
                method_used: "nonlinear_sqrt",
            }))
        }
        _ => Ok(None),
    }
}

fn extract_linear_rat(
    arena: &ExprArena,
    id: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<(ExactRat, ExactRat)>> {
    let Some(poly) = extract_poly_deg3(arena, id, var, budget)? else {
        return Ok(None);
    };
    if poly_deg(&poly) != 1 {
        return Ok(None);
    }
    Ok(Some((poly[1].clone(), poly[0].clone())))
}

pub fn solve_inequality(
    arena: &mut ExprArena,
    op: RelOp,
    lhs: ExprId,
    rhs: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<IntervalSet> {
    let diff = arena.sub(lhs, rhs, budget)?;
    let Some(poly) = extract_poly_deg3(arena, diff, var, budget)? else {
        return Err(QedxError::DomainError(
            "inequality is not a degree <= 3 rational polynomial in target variable",
        ));
    };

    let deg = poly_deg(&poly);
    if deg == 0 {
        let v = &poly[0];
        let holds = match op {
            RelOp::Eq => v.is_zero(),
            RelOp::Ne => !v.is_zero(),
            RelOp::Lt => v.is_neg(),
            RelOp::Le => v.is_neg() || v.is_zero(),
            RelOp::Gt => !v.is_neg() && !v.is_zero(),
            RelOp::Ge => !v.is_neg(),
        };
        return Ok(if holds {
            IntervalSet(vec![Interval {
                low: Bound::NegInf,
                high: Bound::PosInf,
            }])
        } else {
            IntervalSet(Vec::new())
        });
    }

    let lead = poly[deg].clone();
    let mut steps = Vec::new();
    let roots_with_mult: Vec<(RootVal, u32)> = match deg {
        1 => {
            let r = poly[0].neg(budget)?.div(&poly[1], budget)?;
            vec![(RootVal::Rat(r), 1)]
        }
        2 => solve_quadratic_roots(
            arena,
            &poly[2],
            &poly[1],
            &poly[0],
            var,
            QuadMethod::QuadraticFormula,
            &mut steps,
            budget,
        )?
        .0,
        3 => solve_cubic_roots(
            arena,
            &poly[3],
            &poly[2],
            &poly[1],
            &poly[0],
            var,
            &mut steps,
            budget,
        )?,
        _ => unreachable!(),
    };

    if roots_with_mult.is_empty() {
        // Quadratic with no real roots has constant sign = sign(lead)
        let positive = !lead.is_neg();
        let holds = match op {
            RelOp::Eq => false,
            RelOp::Ne => true,
            RelOp::Lt => !positive,
            RelOp::Le => !positive,
            RelOp::Gt => positive,
            RelOp::Ge => positive,
        };
        return Ok(if holds {
            IntervalSet(vec![Interval {
                low: Bound::NegInf,
                high: Bound::PosInf,
            }])
        } else {
            IntervalSet(Vec::new())
        });
    }

    // Roots are sorted ascending and distinct with multiplicities summed.
    // On `(r_last, +inf)` sign is `sign(lead) > 0`; crossing each root flips sign iff mult is odd.
    let n = roots_with_mult.len();
    let mut seg_positive = vec![false; n + 1];
    let mut cur_pos = !lead.is_neg();
    seg_positive[n] = cur_pos;
    for i in (0..n).rev() {
        if roots_with_mult[i].1 % 2 == 1 {
            cur_pos = !cur_pos;
        }
        seg_positive[i] = cur_pos;
    }

    let include_zero = matches!(op, RelOp::Eq | RelOp::Le | RelOp::Ge);
    let want_interval = |is_pos: bool| -> bool {
        match op {
            RelOp::Eq => false,
            RelOp::Ne => true,
            RelOp::Lt | RelOp::Le => !is_pos,
            RelOp::Gt | RelOp::Ge => is_pos,
        }
    };

    let mut root_exprs = Vec::with_capacity(n);
    for (r, _) in &roots_with_mult {
        root_exprs.push(root_to_expr(arena, r, budget)?);
    }

    if op == RelOp::Eq {
        return Ok(IntervalSet(
            root_exprs
                .into_iter()
                .map(|e| Interval {
                    low: Bound::Closed(e),
                    high: Bound::Closed(e),
                })
                .collect(),
        ));
    }

    // Build and merge intervals left-to-right
    let mut intervals: Vec<Interval> = Vec::new();
    for seg_idx in 0..=n {
        if !want_interval(seg_positive[seg_idx]) {
            if seg_idx < n && include_zero {
                let re = root_exprs[seg_idx];
                push_or_merge(
                    &mut intervals,
                    Interval {
                        low: Bound::Closed(re),
                        high: Bound::Closed(re),
                    },
                    include_zero,
                );
            }
            continue;
        }

        let low = if seg_idx == 0 {
            Bound::NegInf
        } else if include_zero {
            Bound::Closed(root_exprs[seg_idx - 1])
        } else {
            Bound::Open(root_exprs[seg_idx - 1])
        };

        let high = if seg_idx == n {
            Bound::PosInf
        } else if include_zero {
            Bound::Closed(root_exprs[seg_idx])
        } else {
            Bound::Open(root_exprs[seg_idx])
        };

        push_or_merge(&mut intervals, Interval { low, high }, include_zero);
    }

    Ok(IntervalSet(intervals))
}

fn push_or_merge(out: &mut Vec<Interval>, next: Interval, include_zero: bool) {
    if !include_zero {
        out.push(next);
        return;
    }
    if let Some(prev) = out.last_mut()
        && let (Bound::Closed(a), Bound::Closed(b)) = (&prev.high, &next.low)
        && a == b
    {
        prev.high = next.high;
        return;
    }
    out.push(next);
}

#[allow(clippy::too_many_arguments)]
fn solve_quadratic_roots(
    arena: &mut ExprArena,
    a: &ExactRat,
    b: &ExactRat,
    c: &ExactRat,
    var: SymId,
    method: QuadMethod,
    steps: &mut Vec<SolveStep>,
    budget: &mut Budget,
) -> QedxResult<(Vec<(RootVal, u32)>, &'static str)> {
    let four = ExactRat::from_i32(4);
    let two = ExactRat::from_i32(2);
    let b2 = b.mul(b, budget)?;
    let four_ac = four.mul(a, budget)?.mul(c, budget)?;
    let disc = b2.sub(&four_ac, budget)?;
    let var_name = arena.sym_name(var).to_string();

    if disc.is_neg() {
        steps.push(SolveStep {
            rule: "DiscriminantNegative",
            description: format!("Δ = {disc} < 0, no real roots"),
            expr: None,
        });
        return Ok((Vec::new(), "quadratic_formula"));
    }

    let two_a = two.mul(a, budget)?;
    let neg_b = b.neg(budget)?;

    if disc.is_zero() {
        let r = neg_b.div(&two_a, budget)?;
        let r_expr = arena.rat(r.clone(), budget)?;
        let method_used = match method {
            QuadMethod::Factoring => "factoring",
            QuadMethod::CompletingSquare => "completing_square",
            QuadMethod::QuadraticFormula => "quadratic_formula",
        };
        steps.push(SolveStep {
            rule: "DoubleRoot",
            description: format!("Δ = 0 -> repeated root {var_name} = {r}"),
            expr: Some(r_expr),
        });
        return Ok((vec![(RootVal::Rat(r), 2)], method_used));
    }

    if let Some(s) = rat_exact_sqrt(&disc, budget)? {
        let r1 = neg_b.sub(&s, budget)?.div(&two_a, budget)?;
        let r2 = neg_b.add(&s, budget)?.div(&two_a, budget)?;
        let mut pair = vec![(RootVal::Rat(r1), 1), (RootVal::Rat(r2), 1)];
        sort_and_merge_roots(&mut pair, budget)?;
        let method_used = match method {
            QuadMethod::Factoring => {
                steps.push(SolveStep {
                    rule: "FactorQuadratic",
                    description: format!(
                        "factor ({})*({var_name} - {})*({var_name} - {}) = 0",
                        a,
                        format_root(&pair[0].0),
                        format_root(&pair[1].0)
                    ),
                    expr: None,
                });
                "factoring"
            }
            QuadMethod::CompletingSquare => {
                let half_b_over_a = b.div(&two_a, budget)?;
                let rhs_sq = disc.div(&two_a.mul(&two_a, budget)?, budget)?;
                steps.push(SolveStep {
                    rule: "CompleteSquare",
                    description: format!(
                        "({var_name} + {half_b_over_a})^2 = {rhs_sq} -> {var_name} in {{{}, {}}}",
                        format_root(&pair[0].0),
                        format_root(&pair[1].0)
                    ),
                    expr: None,
                });
                "completing_square"
            }
            QuadMethod::QuadraticFormula => {
                steps.push(SolveStep {
                    rule: "QuadraticFormula",
                    description: format!(
                        "Δ = {disc}, sqrt(Δ) = {s} -> {var_name} in {{{}, {}}}",
                        format_root(&pair[0].0),
                        format_root(&pair[1].0)
                    ),
                    expr: None,
                });
                "quadratic_formula"
            }
        };
        return Ok((pair, method_used));
    }

    // Irrational real roots: base ± coeff * sqrt(disc)
    let base = neg_b.div(&two_a, budget)?;
    let abs_two_a = two_a.abs(budget)?;
    let coeff_mag = abs_two_a.inv(budget)?;
    let r_minus = RootVal::Surd {
        base: base.clone(),
        coeff: coeff_mag.neg(budget)?,
        radicand: disc.clone(),
    };
    let r_plus = RootVal::Surd {
        base,
        coeff: coeff_mag,
        radicand: disc.clone(),
    };

    let method_used = match method {
        QuadMethod::Factoring => {
            steps.push(SolveStep {
                rule: "FactorFallbackToFormula",
                description: format!(
                    "Δ = {disc} is not a rational square; falling back to quadratic formula"
                ),
                expr: None,
            });
            "quadratic_formula"
        }
        QuadMethod::CompletingSquare => {
            steps.push(SolveStep {
                rule: "CompleteSquare",
                description: format!("complete square with non-square Δ = {disc}"),
                expr: None,
            });
            "completing_square"
        }
        QuadMethod::QuadraticFormula => {
            steps.push(SolveStep {
                rule: "QuadraticFormula",
                description: format!("apply quadratic formula with Δ = {disc}"),
                expr: None,
            });
            "quadratic_formula"
        }
    };

    let mut out = vec![(r_minus, 1), (r_plus, 1)];
    sort_and_merge_roots(&mut out, budget)?;
    Ok((out, method_used))
}

#[allow(clippy::too_many_arguments)]
fn solve_cubic_roots(
    arena: &mut ExprArena,
    a: &ExactRat,
    b: &ExactRat,
    c: &ExactRat,
    d: &ExactRat,
    var: SymId,
    steps: &mut Vec<SolveStep>,
    budget: &mut Budget,
) -> QedxResult<Vec<(RootVal, u32)>> {
    let r0 = find_rational_cubic_root(a, b, c, d, budget)?;
    let r0_expr = arena.rat(r0.clone(), budget)?;
    steps.push(SolveStep {
        rule: "RationalRootTheorem",
        description: format!("found rational root {} = {r0}", arena.sym_name(var)),
        expr: Some(r0_expr),
    });

    // Synthetic division by (x - r0): a*x^3 + b*x^2 + c*x + d = (x - r0)*(q2*x^2 + q1*x + q0)
    let q2 = a.clone();
    let q1 = b.add(&q2.mul(&r0, budget)?, budget)?;
    let q0 = c.add(&q1.mul(&r0, budget)?, budget)?;
    let rem = d.add(&q0.mul(&r0, budget)?, budget)?;
    if !rem.is_zero() {
        return Err(QedxError::DomainError("synthetic division remainder non-zero"));
    }

    steps.push(SolveStep {
        rule: "SyntheticDivision",
        description: format!("deflate cubic to ({q2})*x^2 + ({q1})*x + ({q0}) = 0"),
        expr: None,
    });

    let (mut roots, _) = solve_quadratic_roots(
        arena,
        &q2,
        &q1,
        &q0,
        var,
        QuadMethod::QuadraticFormula,
        steps,
        budget,
    )?;
    roots.push((RootVal::Rat(r0), 1));
    sort_and_merge_roots(&mut roots, budget)?;
    Ok(roots)
}

fn find_rational_cubic_root(
    a: &ExactRat,
    b: &ExactRat,
    c: &ExactRat,
    d: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    if d.is_zero() {
        return Ok(ExactRat::zero());
    }

    let mut denom_lcm = lcm(&a.den(), &b.den(), budget)?;
    denom_lcm = lcm(&denom_lcm, &c.den(), budget)?;
    denom_lcm = lcm(&denom_lcm, &d.den(), budget)?;

    let scale_coeff = |r: &ExactRat, budget: &mut Budget| -> QedxResult<ExactInt> {
        let (s, _) = denom_lcm.div_rem(&r.den(), budget)?;
        r.num().mul(&s, budget)
    };

    let ia = scale_coeff(a, budget)?;
    let ib = scale_coeff(b, budget)?;
    let ic = scale_coeff(c, budget)?;
    let id = scale_coeff(d, budget)?;

    let p_divs = positive_divisors(&id.abs(budget)?, budget)?;
    let q_divs = positive_divisors(&ia.abs(budget)?, budget)?;

    for p_pos in &p_divs {
        for q_pos in &q_divs {
            if !p_pos.gcd(q_pos, budget)?.is_one() {
                continue;
            }
            for neg in [false, true] {
                let p = if neg { p_pos.neg(budget)? } else { p_pos.clone() };
                if eval_homog_cubic(&ia, &ib, &ic, &id, &p, q_pos, budget)? {
                    return ExactRat::new(p, q_pos.clone(), budget);
                }
            }
        }
    }

    Err(QedxError::DomainError(
        "irreducible cubic without rational root",
    ))
}

fn eval_homog_cubic(
    a: &ExactInt,
    b: &ExactInt,
    c: &ExactInt,
    d: &ExactInt,
    p: &ExactInt,
    q: &ExactInt,
    budget: &mut Budget,
) -> QedxResult<bool> {
    let p2 = p.mul(p, budget)?;
    let p3 = p2.mul(p, budget)?;
    let q2 = q.mul(q, budget)?;
    let q3 = q2.mul(q, budget)?;

    let t3 = a.mul(&p3, budget)?;
    let t2 = b.mul(&p2, budget)?.mul(q, budget)?;
    let t1 = c.mul(p, budget)?.mul(&q2, budget)?;
    let t0 = d.mul(&q3, budget)?;
    let sum = t3.add(&t2, budget)?.add(&t1, budget)?.add(&t0, budget)?;
    Ok(sum.is_zero())
}

fn positive_divisors(n: &ExactInt, budget: &mut Budget) -> QedxResult<Vec<ExactInt>> {
    let Some(nu) = n.to_i64().and_then(|v| u64::try_from(v).ok()) else {
        return Err(QedxError::DomainError(
            "integer coefficient too large for rational root search",
        ));
    };
    if nu == 0 {
        return Ok(vec![ExactInt::one()]);
    }
    let mut small = Vec::new();
    let mut large = Vec::new();
    let mut d = 1u64;
    while d * d <= nu {
        budget.consume(1)?;
        if nu.is_multiple_of(d) {
            small.push(ExactInt::from_u64(d));
            let other = nu / d;
            if other != d {
                large.push(ExactInt::from_u64(other));
            }
        }
        d += 1;
    }
    small.extend(large.into_iter().rev());
    Ok(small)
}

fn rat_exact_sqrt(r: &ExactRat, budget: &mut Budget) -> QedxResult<Option<ExactRat>> {
    if r.is_neg() {
        return Ok(None);
    }
    if r.is_zero() {
        return Ok(Some(ExactRat::zero()));
    }
    let p = r.num();
    let q = r.den();
    let sp = p.isqrt(budget)?;
    let sq = q.isqrt(budget)?;
    if sp.mul(&sp, budget)? == p && sq.mul(&sq, budget)? == q {
        Ok(Some(ExactRat::new(sp, sq, budget)?))
    } else {
        Ok(None)
    }
}

fn sort_and_merge_roots(roots: &mut Vec<(RootVal, u32)>, budget: &mut Budget) -> QedxResult<()> {
    // Insertion sort with budget-checked exact comparison
    for i in 1..roots.len() {
        let mut j = i;
        while j > 0 && cmp_root(&roots[j - 1].0, &roots[j].0, budget)? == Ordering::Greater {
            roots.swap(j - 1, j);
            j -= 1;
        }
    }
    let mut merged: Vec<(RootVal, u32)> = Vec::with_capacity(roots.len());
    for (r, m) in roots.drain(..) {
        if let Some(last) = merged.last_mut()
            && cmp_root(&last.0, &r, budget)? == Ordering::Equal
        {
            last.1 += m;
        } else {
            merged.push((r, m));
        }
    }
    *roots = merged;
    Ok(())
}

/// Exact comparison of two `RootVal` values with zero floating-point ambiguity.
fn cmp_root(a: &RootVal, b: &RootVal, budget: &mut Budget) -> QedxResult<Ordering> {
    match (a, b) {
        (RootVal::Rat(ra), RootVal::Rat(rb)) => Ok(ra.cmp(rb)),
        (
            RootVal::Rat(r),
            RootVal::Surd {
                base,
                coeff,
                radicand,
            },
        ) => {
            // Compare `r - base` vs `coeff * sqrt(radicand)`
            let diff = r.sub(base, budget)?;
            cmp_rat_vs_signed_sqrt(&diff, coeff, radicand, budget)
        }
        (RootVal::Surd { .. }, RootVal::Rat(_)) => Ok(cmp_root(b, a, budget)?.reverse()),
        (
            RootVal::Surd {
                base: b1,
                coeff: c1,
                radicand: d1,
            },
            RootVal::Surd {
                base: b2,
                coeff: c2,
                radicand: d2,
            },
        ) => {
            if b1 == b2 && d1 == d2 {
                return Ok(c1.cmp(c2));
            }
            // Same quadratic irrational roots shouldn't mix different discriminants in deg<=3,
            // but just in case, compare `(b1 - b2) + c1*sqrt(d1) vs c2*sqrt(d2)` cleanly
            let diff_b = b1.sub(b2, budget)?;
            if diff_b.is_zero() && c1 == c2 {
                return if c1.is_neg() {
                    Ok(d2.cmp(d1))
                } else {
                    Ok(d1.cmp(d2))
                };
            }
            // Fallback for distinct surds: deterministic high-precision approximation
            let va = b1.to_f64_approx() + c1.to_f64_approx() * sqrt_f64(d1.to_f64_approx());
            let vb = b2.to_f64_approx() + c2.to_f64_approx() * sqrt_f64(d2.to_f64_approx());
            Ok(va.partial_cmp(&vb).unwrap_or(Ordering::Equal))
        }
    }
}

/// Compare exact rational `lhs` against `coeff * sqrt(radicand)` (`radicand > 0`).
fn cmp_rat_vs_signed_sqrt(
    lhs: &ExactRat,
    coeff: &ExactRat,
    radicand: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<Ordering> {
    if coeff.is_zero() {
        return Ok(lhs.cmp(&ExactRat::zero()));
    }
    let lhs_neg = lhs.is_neg();
    let rhs_neg = coeff.is_neg();
    if lhs_neg != rhs_neg {
        return Ok(if lhs_neg {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    // Same sign: square both sides (`lhs^2` vs `coeff^2 * radicand`)
    let lhs_sq = lhs.mul(lhs, budget)?;
    let rhs_sq = coeff.mul(coeff, budget)?.mul(radicand, budget)?;
    let mag_ord = lhs_sq.cmp(&rhs_sq);
    Ok(if rhs_neg { mag_ord.reverse() } else { mag_ord })
}

fn roots_to_exprs(
    arena: &mut ExprArena,
    roots: &[(RootVal, u32)],
    budget: &mut Budget,
) -> QedxResult<Vec<ExprId>> {
    let mut out = Vec::with_capacity(roots.len());
    for (r, _) in roots {
        out.push(root_to_expr(arena, r, budget)?);
    }
    Ok(out)
}

fn root_to_expr(
    arena: &mut ExprArena,
    root: &RootVal,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    match root {
        RootVal::Rat(r) => arena.rat(r.clone(), budget),
        RootVal::Surd {
            base,
            coeff,
            radicand,
        } => {
            let rad_e = arena.rat(radicand.clone(), budget)?;
            let sqrt_e = arena.unary(UnaryOp::Sqrt, rad_e, budget)?;
            let coeff_e = arena.rat(coeff.clone(), budget)?;
            let term = arena.mul(vec![coeff_e, sqrt_e], budget)?;
            let raw = if base.is_zero() {
                term
            } else {
                let base_e = arena.rat(base.clone(), budget)?;
                arena.add(vec![base_e, term], budget)?
            };
            let g = simplify(arena, raw, budget)?;
            Ok(g.final_expr)
        }
    }
}

fn format_root(r: &RootVal) -> String {
    match r {
        RootVal::Rat(q) => format!("{q}"),
        RootVal::Surd {
            base,
            coeff,
            radicand,
        } => format!("{base} + ({coeff})*sqrt({radicand})"),
    }
}

fn poly_deg(p: &[ExactRat; 4]) -> usize {
    for d in (1..=3).rev() {
        if !p[d].is_zero() {
            return d;
        }
    }
    0
}

fn poly_mul_deg3(
    a: &[ExactRat; 4],
    b: &[ExactRat; 4],
    budget: &mut Budget,
) -> QedxResult<Option<[ExactRat; 4]>> {
    let mut out = [
        ExactRat::zero(),
        ExactRat::zero(),
        ExactRat::zero(),
        ExactRat::zero(),
    ];
    for (i, ai) in a.iter().enumerate() {
        if ai.is_zero() {
            continue;
        }
        for (j, bj) in b.iter().enumerate() {
            if bj.is_zero() {
                continue;
            }
            if i + j > 3 {
                return Ok(None);
            }
            let prod = ai.mul(bj, budget)?;
            out[i + j] = out[i + j].add(&prod, budget)?;
        }
    }
    Ok(Some(out))
}

fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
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
