use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, RelOp, SymId, UnaryOp};
use crate::budget::Budget;
use crate::calculus::substitute;
use crate::error::{QedxError, QedxResult};
use crate::groebner::{MonomialOrder, MultiPoly, groebner_basis};
use crate::identities::simplify_identities;
use crate::num::{ExactInt, ExactRat};
use crate::num_theory::lcm;
use crate::numeric::eval_expr_f64;
use crate::poly::UniPoly;
use crate::simplify::{expand_expr, simplify};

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
        if let Some(upoly) = UniPoly::from_expr(arena, diff, var, budget)?
            && (4..=12).contains(&upoly.degree())
        {
            return solve_higher_deg_real(arena, &upoly, var, quad_method, budget);
        }
        if let Some(nl_res) = try_solve_nonlinear(arena, diff, var, budget)? {
            return Ok(nl_res);
        }
        if let Some(param_res) = try_solve_parametric(arena, diff, var, budget)? {
            return Ok(param_res);
        }
        return Err(QedxError::DomainError(
            "equation is not a solvable polynomial (deg <= 12) or elementary form in target variable",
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
/// factors have negative discriminant `Δ < 0`, up to degree 12 via rational factorization.
pub fn solve_equation_complex(
    arena: &mut ExprArena,
    lhs: ExprId,
    rhs: ExprId,
    var: SymId,
    quad_method: QuadMethod,
    budget: &mut Budget,
) -> QedxResult<SolveResult> {
    let diff = arena.sub(lhs, rhs, budget)?;
    if let Some(upoly) = UniPoly::from_expr(arena, diff, var, budget)?
        && upoly.degree() >= 4
        && upoly.degree() <= 12
    {
        return solve_higher_deg_complex(arena, &upoly, var, quad_method, budget);
    }

    let real_res = solve_equation(arena, lhs, rhs, var, quad_method, budget)?;
    if !matches!(real_res.solution, EquationSolution::NoRealSolution) {
        return Ok(real_res);
    }

    let Some(poly) = extract_poly_deg3(arena, diff, var, budget)? else {
        return Ok(real_res);
    };
    if poly_deg(&poly) != 2 {
        return Ok(real_res);
    }

    let (r_minus_s, r_plus_s, disc) =
        build_complex_conjugate_pair(arena, &poly[2], &poly[1], &poly[0], budget)?;
    if !disc.is_neg() {
        return Ok(real_res);
    }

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

fn build_complex_conjugate_pair(
    arena: &mut ExprArena,
    a: &ExactRat,
    b: &ExactRat,
    c: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<(ExprId, ExprId, ExactRat)> {
    let four = ExactRat::from_i32(4);
    let two = ExactRat::from_i32(2);
    let disc = b
        .mul(b, budget)?
        .sub(&four.mul(a, budget)?.mul(c, budget)?, budget)?;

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
        let rp_e = arena.rat(real_part, budget)?;
        (
            arena.sub(rp_e, imag_term, budget)?,
            arena.add(vec![rp_e, imag_term], budget)?,
        )
    };
    let r_minus_s = simplify(arena, r_minus, budget)?.final_expr;
    let r_plus_s = simplify(arena, r_plus, budget)?.final_expr;
    Ok((r_minus_s, r_plus_s, disc))
}

fn solve_higher_deg_real(
    arena: &mut ExprArena,
    upoly: &UniPoly,
    var: SymId,
    quad_method: QuadMethod,
    budget: &mut Budget,
) -> QedxResult<SolveResult> {
    let fact = upoly.factor_over_q(budget)?;
    if fact.factors.iter().any(|(f, _)| f.degree() > 2) {
        return Err(QedxError::DomainError(
            "polynomial has irreducible factor of degree >= 3 without rational roots",
        ));
    }
    let mut steps = vec![SolveStep {
        rule: "FactorOverQ",
        description: format!("factor polynomial as {} = 0", fact.format_plain(arena.sym_name(var))),
        expr: None,
    }];
    let mut all_roots: Vec<(RootVal, u32)> = Vec::new();
    for (f, mult) in &fact.factors {
        match f.degree() {
            1 => {
                let r = f.coeffs[0].neg(budget)?.div(&f.coeffs[1], budget)?;
                all_roots.push((RootVal::Rat(r), *mult));
            }
            2 => {
                let (q_roots, _) = solve_quadratic_roots(
                    arena,
                    &f.coeffs[2],
                    &f.coeffs[1],
                    &f.coeffs[0],
                    var,
                    quad_method,
                    &mut steps,
                    budget,
                )?;
                for (rv, rm) in q_roots {
                    all_roots.push((rv, rm * (*mult)));
                }
            }
            _ => {}
        }
    }
    sort_and_merge_roots(&mut all_roots, budget)?;
    if all_roots.is_empty() {
        return Ok(SolveResult {
            solution: EquationSolution::NoRealSolution,
            steps,
            method_used: "factor_deflation_deg4plus",
        });
    }
    let exprs = roots_to_exprs(arena, &all_roots, budget)?;
    Ok(SolveResult {
        solution: EquationSolution::Roots(exprs),
        steps,
        method_used: "factor_deflation_deg4plus",
    })
}

fn solve_higher_deg_complex(
    arena: &mut ExprArena,
    upoly: &UniPoly,
    var: SymId,
    quad_method: QuadMethod,
    budget: &mut Budget,
) -> QedxResult<SolveResult> {
    let fact = upoly.factor_over_q(budget)?;
    if fact.factors.iter().any(|(f, _)| f.degree() > 2) {
        return Err(QedxError::DomainError(
            "polynomial has irreducible factor of degree >= 3 without rational roots",
        ));
    }
    let mut steps = vec![SolveStep {
        rule: "FactorOverQ",
        description: format!("factor polynomial over Q: {} = 0", fact.format_plain(arena.sym_name(var))),
        expr: None,
    }];
    let mut real_roots: Vec<(RootVal, u32)> = Vec::new();
    let mut complex_roots: Vec<ExprId> = Vec::new();
    for (f, mult) in &fact.factors {
        match f.degree() {
            1 => {
                let r = f.coeffs[0].neg(budget)?.div(&f.coeffs[1], budget)?;
                real_roots.push((RootVal::Rat(r), *mult));
            }
            2 => {
                let (q_roots, _) = solve_quadratic_roots(
                    arena,
                    &f.coeffs[2],
                    &f.coeffs[1],
                    &f.coeffs[0],
                    var,
                    quad_method,
                    &mut steps,
                    budget,
                )?;
                if q_roots.is_empty() {
                    let (rm, rp, disc) = build_complex_conjugate_pair(
                        arena,
                        &f.coeffs[2],
                        &f.coeffs[1],
                        &f.coeffs[0],
                        budget,
                    )?;
                    steps.push(SolveStep {
                        rule: "ComplexConjugateRoots",
                        description: format!("factor Δ = {disc} < 0 -> complex conjugate pair"),
                        expr: None,
                    });
                    if !complex_roots.contains(&rm) {
                        complex_roots.push(rm);
                    }
                    if !complex_roots.contains(&rp) {
                        complex_roots.push(rp);
                    }
                } else {
                    for (rv, rm) in q_roots {
                        real_roots.push((rv, rm * (*mult)));
                    }
                }
            }
            _ => {}
        }
    }
    sort_and_merge_roots(&mut real_roots, budget)?;
    let mut exprs = roots_to_exprs(arena, &real_roots, budget)?;
    exprs.extend(complex_roots);
    Ok(SolveResult {
        solution: EquationSolution::Roots(exprs),
        steps,
        method_used: "complex_factor_deflation",
    })
}

fn try_solve_nonlinear(
    arena: &mut ExprArena,
    diff: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<SolveResult>> {
    let s_diff = simplify(arena, diff, budget)?.final_expr;

    if let Some(abs_res) = try_solve_abs_equations(arena, s_diff, var, budget)? {
        return Ok(Some(abs_res));
    }
    if let Some(rad_res) = try_solve_radical_equations(arena, s_diff, var, budget)? {
        return Ok(Some(rad_res));
    }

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
            // Exact surd comparison: compare `(b1 - b2) + c1*sqrt(d1)` vs `c2*sqrt(d2)` using exact `ExactRat` squaring
            let diff_b = b1.sub(b2, budget)?;
            if diff_b.is_zero() && c1 == c2 {
                return if c1.is_neg() {
                    Ok(d2.cmp(d1))
                } else {
                    Ok(d1.cmp(d2))
                };
            }
            if diff_b.is_zero() {
                let s1_neg = c1.is_neg();
                let s2_neg = c2.is_neg();
                if s1_neg != s2_neg {
                    return Ok(if s1_neg { Ordering::Less } else { Ordering::Greater });
                }
                let l_sq = c1.mul(c1, budget)?.mul(d1, budget)?;
                let r_sq = c2.mul(c2, budget)?.mul(d2, budget)?;
                let mag_ord = l_sq.cmp(&r_sq);
                return Ok(if s1_neg { mag_ord.reverse() } else { mag_ord });
            }
            // Sign of LHS = diff_b + c1*sqrt(d1): compare (-diff_b) vs c1*sqrt(d1)
            let neg_diff_b = diff_b.neg(budget)?;
            let lhs_sign = cmp_rat_vs_signed_sqrt(&neg_diff_b, c1, d1, budget)?.reverse();
            let rhs_sign = c2.cmp(&ExactRat::zero());
            if lhs_sign != rhs_sign {
                return Ok(lhs_sign.cmp(&rhs_sign));
            }
            if lhs_sign == Ordering::Equal {
                return Ok(Ordering::Equal);
            }
            // Same non-zero sign: square both sides:
            // L^2 = (diff_b^2 + c1^2*d1) + (2*diff_b*c1)*sqrt(d1) vs R^2 = c2^2*d2
            let two = ExactRat::from_i32(2);
            let a_sq = diff_b
                .mul(&diff_b, budget)?
                .add(&c1.mul(c1, budget)?.mul(d1, budget)?, budget)?;
            let b_sqrt = two.mul(&diff_b, budget)?.mul(c1, budget)?;
            let rhs_sq = c2.mul(c2, budget)?.mul(d2, budget)?;
            let rhs_minus_a = rhs_sq.sub(&a_sq, budget)?;
            let sq_ord = cmp_rat_vs_signed_sqrt(&rhs_minus_a, &b_sqrt, d1, budget)?.reverse();
            Ok(if lhs_sign == Ordering::Less {
                sq_ord.reverse()
            } else {
                sq_ord
            })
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

fn expr_to_eq_diff(arena: &mut ExprArena, eq: ExprId, budget: &mut Budget) -> QedxResult<ExprId> {
    let raw = match arena.node(eq).clone() {
        ExprNode::Rel(RelOp::Eq, l, r) => arena.sub(l, r, budget)?,
        ExprNode::Rel(_, _, _) => {
            return Err(QedxError::DomainError("system requires equality equations"));
        }
        _ => eq,
    };
    expand_expr(arena, raw, budget)
}

fn strip_linear_var_factor(
    arena: &mut ExprArena,
    term: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<ExprId>> {
    match arena.node(term).clone() {
        ExprNode::Var(s) if s == var => Ok(Some(arena.int(1, budget)?)),
        ExprNode::Unary(UnaryOp::Neg, x) => {
            let Some(c) = strip_linear_var_factor(arena, x, var, budget)? else {
                return Ok(None);
            };
            Ok(Some(arena.neg(c, budget)?))
        }
        ExprNode::Mul(factors) => {
            let mut found = false;
            let mut coeff_parts = Vec::with_capacity(factors.len());
            for f in factors {
                if !arena.free_vars(f).contains(&var) {
                    coeff_parts.push(f);
                } else if !found && let Some(sub_c) = strip_linear_var_factor(arena, f, var, budget)? {
                    found = true;
                    coeff_parts.push(sub_c);
                } else {
                    return Ok(None);
                }
            }
            if !found {
                return Ok(None);
            }
            if coeff_parts.is_empty() {
                Ok(Some(arena.int(1, budget)?))
            } else {
                Ok(Some(arena.mul(coeff_parts, budget)?))
            }
        }
        _ => Ok(None),
    }
}

fn try_isolate_linear_var(
    arena: &mut ExprArena,
    diff_expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<(ExprId, ExprId, ExprId)>> {
    let terms = match arena.node(diff_expr).clone() {
        ExprNode::Add(ts) => ts,
        _ => vec![diff_expr],
    };
    let mut a_terms = Vec::new();
    let mut b_terms = Vec::new();
    for t in terms {
        if !arena.free_vars(t).contains(&var) {
            b_terms.push(t);
        } else if let Some(coeff) = strip_linear_var_factor(arena, t, var, budget)? {
            a_terms.push(coeff);
        } else {
            return Ok(None);
        }
    }
    if a_terms.is_empty() {
        return Ok(None);
    }
    let a_raw = arena.add(a_terms, budget)?;
    let a_expr = simplify_identities(arena, a_raw, budget)?.final_expr;
    if matches!(arena.node(a_expr), ExprNode::Rat(r) if r.is_zero()) {
        return Ok(None);
    }
    let b_raw = if b_terms.is_empty() {
        arena.int(0, budget)?
    } else {
        arena.add(b_terms, budget)?
    };
    let neg_b = arena.neg(b_raw, budget)?;
    let rhs = arena.div(neg_b, a_expr, budget)?;
    let rhs_s = simplify_identities(arena, rhs, budget)?.final_expr;
    Ok(Some((rhs_s, a_expr, b_raw)))
}

fn max_var_degree_hint(arena: &ExprArena, id: ExprId, var: SymId) -> usize {
    match arena.node(id) {
        ExprNode::Rat(_) | ExprNode::Const(_) => 0,
        ExprNode::Var(s) => usize::from(*s == var),
        ExprNode::Unary(_, x) => max_var_degree_hint(arena, *x, var),
        ExprNode::Add(ts) => ts.iter().map(|&t| max_var_degree_hint(arena, t, var)).max().unwrap_or(0),
        ExprNode::Mul(fs) => fs.iter().map(|&f| max_var_degree_hint(arena, f, var)).sum(),
        ExprNode::Pow(b, e) => {
            let base_d = max_var_degree_hint(arena, *b, var);
            if base_d == 0 {
                return 0;
            }
            if let ExprNode::Rat(r) = arena.node(*e)
                && r.is_int()
                && let Some(k) = r.num().to_i64()
                && k >= 0
            {
                return base_d.saturating_mul(k as usize);
            }
            2
        }
        ExprNode::Rel(_, l, r) => max_var_degree_hint(arena, *l, var).max(max_var_degree_hint(arena, *r, var)),
    }
}

fn verify_pair_zero(
    arena: &mut ExprArena,
    eqs: [ExprId; 2],
    vars: (SymId, SymId),
    vals: (ExprId, ExprId),
    budget: &mut Budget,
) -> QedxResult<bool> {
    for f in eqs {
        let sx = substitute(arena, f, vars.0, vals.0, budget)?;
        let sxy = substitute(arena, sx, vars.1, vals.1, budget)?;
        let exp_e = expand_expr(arena, sxy, budget).unwrap_or(sxy);
        let simp = simplify_identities(arena, exp_e, budget)?.final_expr;
        let is_zero = match arena.node(simp) {
            ExprNode::Rat(r) => r.is_zero(),
            _ => eval_expr_f64(arena, simp, &[]).is_some_and(|v| v.abs() < 1e-11),
        };
        if !is_zero {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn solve_system_2x2(
    arena: &mut ExprArena,
    eq1: ExprId,
    eq2: ExprId,
    x: SymId,
    y: SymId,
    budget: &mut Budget,
) -> QedxResult<Vec<(ExprId, ExprId)>> {
    let f1 = expr_to_eq_diff(arena, eq1, budget)?;
    let f2 = expr_to_eq_diff(arena, eq2, budget)?;
    let mut saw_all_reals = false;

    for (elim_eq, other_eq, target, other_var, swapped) in [
        (f1, f2, y, x, false),
        (f1, f2, x, y, true),
        (f2, f1, y, x, false),
        (f2, f1, x, y, true),
    ] {
        if let Some((rhs_target, denom_expr, _)) =
            try_isolate_linear_var(arena, elim_eq, target, budget)?
        {
            let deg_hint = max_var_degree_hint(arena, other_eq, target).clamp(1, 6);
            let sub = substitute(arena, other_eq, target, rhs_target, budget)?;
            let cleared_raw = if !arena.free_vars(denom_expr).is_empty() {
                let p_e = arena.int(deg_hint as i64, budget)?;
                let mult = arena.pow(denom_expr, p_e, budget)?;
                arena.mul(vec![sub, mult], budget)?
            } else {
                sub
            };
            let cleared = expand_expr(arena, cleared_raw, budget)?;
            let zero_e = arena.int(0, budget)?;
            if let Ok(res) = solve_equation(
                arena,
                cleared,
                zero_e,
                other_var,
                QuadMethod::QuadraticFormula,
                budget,
            ) {
                let candidates: Vec<ExprId> = match res.solution {
                    EquationSolution::Roots(rs) => rs,
                    EquationSolution::AllReals => {
                        saw_all_reals = true;
                        continue;
                    }
                    _ => Vec::new(),
                };
                let mut pairs: Vec<(ExprId, ExprId)> = Vec::new();
                for cand in candidates {
                    if !arena.free_vars(denom_expr).is_empty() {
                        let d_sub = substitute(arena, denom_expr, other_var, cand, budget)?;
                        let d_simp = simplify_identities(arena, d_sub, budget)?.final_expr;
                        if matches!(arena.node(d_simp), ExprNode::Rat(r) if r.is_zero()) {
                            continue;
                        }
                    }
                    let tgt_raw = substitute(arena, rhs_target, other_var, cand, budget)?;
                    let tgt_val = simplify_identities(arena, tgt_raw, budget)?.final_expr;
                    let pair = if swapped { (tgt_val, cand) } else { (cand, tgt_val) };
                    if verify_pair_zero(arena, [f1, f2], (x, y), pair, budget)?
                        && !pairs.contains(&pair)
                    {
                        pairs.push(pair);
                    }
                }
                // Include singular denominator roots (e.g. x*y = 0 -> x = 0 branch)
                if !arena.free_vars(denom_expr).is_empty()
                    && let Ok(denom_sol) = solve_equation(
                        arena,
                        denom_expr,
                        zero_e,
                        other_var,
                        QuadMethod::QuadraticFormula,
                        budget,
                    )
                    && let EquationSolution::Roots(s_cands) = denom_sol.solution
                {
                    for s_other in s_cands {
                        let eq_a = substitute(arena, f1, other_var, s_other, budget)?;
                        let eq_b = substitute(arena, f2, other_var, s_other, budget)?;
                        for rem_eq in [eq_a, eq_b] {
                            let rem_s = simplify_identities(arena, rem_eq, budget)?.final_expr;
                            if matches!(arena.node(rem_s), ExprNode::Rat(r) if r.is_zero()) {
                                continue;
                            }
                            if let Ok(tsol) = solve_equation(
                                arena,
                                rem_s,
                                zero_e,
                                target,
                                QuadMethod::QuadraticFormula,
                                budget,
                            ) && let EquationSolution::Roots(ts) = tsol.solution
                            {
                                for tv in ts {
                                    let pair = if swapped { (tv, s_other) } else { (s_other, tv) };
                                    if verify_pair_zero(arena, [f1, f2], (x, y), pair, budget)?
                                        && !pairs.contains(&pair)
                                    {
                                        pairs.push(pair);
                                    }
                                }
                            }
                        }
                    }
                }
                return Ok(pairs);
            }
        }
    }

    if saw_all_reals {
        return Err(QedxError::DomainError(
            "2x2 system is dependent (infinitely many solutions)",
        ));
    }

    // Gröbner basis fallback for coupled polynomial 2x2 systems (e.g. x^2 + y^2 = 5, x*y = 2)
    if let (Ok(mp1), Ok(mp2)) = (
        MultiPoly::from_expr(arena, f1, &[x, y], MonomialOrder::Lex, budget),
        MultiPoly::from_expr(arena, f2, &[x, y], MonomialOrder::Lex, budget),
    ) && let Ok(gb) = groebner_basis(&[mp1, mp2], budget)
    {
        if gb.is_empty() {
            return Err(QedxError::DomainError(
                "2x2 system is dependent (infinitely many solutions)",
            ));
        }
        let zero_e = arena.int(0, budget)?;
        let mut pairs: Vec<(ExprId, ExprId)> = Vec::new();
        for b in &gb {
            let b_expr = b.to_expr(arena, &[x, y], budget)?;
            if arena.free_vars(b_expr) == vec![y]
                && let Ok(ysol) = solve_equation(
                    arena,
                    b_expr,
                    zero_e,
                    y,
                    QuadMethod::QuadraticFormula,
                    budget,
                )
            {
                match ysol.solution {
                    EquationSolution::Roots(ys) => {
                        for yv in ys {
                            for eq_k in [f1, f2] {
                                let sub_k = substitute(arena, eq_k, y, yv, budget)?;
                                let simp_k = simplify_identities(arena, sub_k, budget)?.final_expr;
                                if matches!(arena.node(simp_k), ExprNode::Rat(r) if r.is_zero()) {
                                    continue;
                                }
                                if let Ok(xsol) = solve_equation(
                                    arena,
                                    simp_k,
                                    zero_e,
                                    x,
                                    QuadMethod::QuadraticFormula,
                                    budget,
                                ) && let EquationSolution::Roots(xs) = xsol.solution
                                {
                                    for xv in xs {
                                        let pair = (xv, yv);
                                        if verify_pair_zero(arena, [f1, f2], (x, y), pair, budget)?
                                            && !pairs.contains(&pair)
                                        {
                                            pairs.push(pair);
                                        }
                                    }
                                }
                            }
                        }
                        return Ok(pairs);
                    }
                    EquationSolution::NoRealSolution => return Ok(Vec::new()),
                    EquationSolution::AllReals => {}
                }
            }
        }
        if gb.len() == 1 {
            let g0 = gb[0].to_expr(arena, &[x, y], budget)?;
            if let ExprNode::Rat(r) = arena.node(g0)
                && !r.is_zero()
            {
                return Ok(Vec::new());
            }
        }
    }

    Err(QedxError::DomainError(
        "2x2 system could not be reduced to a solvable univariate equation",
    ))
}

fn verify_root_satisfies(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    root: ExprId,
    budget: &mut Budget,
) -> QedxResult<bool> {
    let sub = substitute(arena, expr, var, root, budget)?;
    if let Ok(g) = simplify_identities(arena, sub, budget)
        && matches!(arena.node(g.final_expr), ExprNode::Rat(r) if r.is_zero())
    {
        return Ok(true);
    }
    let Some(r_f64) = eval_expr_f64(arena, root, &[]) else {
        return Ok(false);
    };
    let Some(val) = eval_expr_f64(arena, expr, &[(var, r_f64)]) else {
        return Ok(false);
    };
    Ok(val.abs() < 1e-9)
}

fn check_expr_nonneg_at(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    root: ExprId,
    budget: &mut Budget,
) -> QedxResult<bool> {
    let sub = substitute(arena, expr, var, root, budget)?;
    if let Ok(g) = simplify_identities(arena, sub, budget)
        && let ExprNode::Rat(r) = arena.node(g.final_expr)
    {
        return Ok(!r.is_neg());
    }
    let Some(r_f64) = eval_expr_f64(arena, root, &[]) else {
        return Ok(false);
    };
    let Some(val) = eval_expr_f64(arena, expr, &[(var, r_f64)]) else {
        return Ok(false);
    };
    Ok(val >= -1e-10)
}

fn sort_and_dedup_candidate_roots(arena: &ExprArena, roots: Vec<ExprId>) -> Vec<ExprId> {
    let mut out: Vec<ExprId> = Vec::new();
    for r in roots {
        if out.contains(&r) {
            continue;
        }
        if let Some(rf) = eval_expr_f64(arena, r, &[])
            && out
                .iter()
                .filter_map(|&e| eval_expr_f64(arena, e, &[]))
                .any(|ef| (ef - rf).abs() < 1e-11)
        {
            continue;
        }
        out.push(r);
    }
    out.sort_by(|&a, &b| {
        match (arena.node(a), arena.node(b)) {
            (ExprNode::Rat(ra), ExprNode::Rat(rb)) => ra.cmp(rb),
            _ => {
                let fa = eval_expr_f64(arena, a, &[]).unwrap_or(0.0);
                let fb = eval_expr_f64(arena, b, &[]).unwrap_or(0.0);
                fa.partial_cmp(&fb).unwrap_or(Ordering::Equal)
            }
        }
    });
    out
}

fn extract_scaled_unary_linear(
    arena: &ExprArena,
    term: ExprId,
    target_op: UnaryOp,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<(ExactRat, ExprId)>> {
    match arena.node(term) {
        ExprNode::Unary(op, inner) if *op == target_op => {
            if let Some((a, _)) = extract_linear_rat(arena, *inner, var, budget)?
                && !a.is_zero()
            {
                return Ok(Some((ExactRat::one(), *inner)));
            }
            Ok(None)
        }
        ExprNode::Mul(fs) if fs.len() == 2 => {
            if let (ExprNode::Rat(r), ExprNode::Unary(op, inner)) =
                (arena.node(fs[0]), arena.node(fs[1]))
                && *op == target_op
                && !r.is_zero()
                && let Some((a, _)) = extract_linear_rat(arena, *inner, var, budget)?
                && !a.is_zero()
            {
                return Ok(Some((r.clone(), *inner)));
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

fn try_solve_abs_equations(
    arena: &mut ExprArena,
    s_diff: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<SolveResult>> {
    let terms = match arena.node(s_diff).clone() {
        ExprNode::Add(ts) => ts,
        _ => vec![s_diff],
    };
    let mut abs_terms: Vec<(ExactRat, ExprId)> = Vec::new();
    let mut poly_terms: Vec<ExprId> = Vec::new();
    for t in terms {
        if let Some(pair) = extract_scaled_unary_linear(arena, t, UnaryOp::Abs, var, budget)? {
            abs_terms.push(pair);
        } else if let Some(p) = UniPoly::from_expr(arena, t, var, budget)?
            && p.degree() <= 1
        {
            poly_terms.push(t);
        } else {
            return Ok(None);
        }
    }
    if abs_terms.is_empty() || abs_terms.len() > 2 {
        return Ok(None);
    }

    let zero_e = arena.int(0, budget)?;
    let poly_sum = if poly_terms.is_empty() {
        zero_e
    } else {
        let sum = arena.add(poly_terms, budget)?;
        simplify(arena, sum, budget)?.final_expr
    };

    if abs_terms.len() == 2 {
        if !matches!(arena.node(poly_sum), ExprNode::Rat(r) if r.is_zero()) {
            return Ok(None);
        }
        let (k1, l1) = (&abs_terms[0].0, abs_terms[0].1);
        let (k2, l2) = (&abs_terms[1].0, abs_terms[1].1);
        let k1_neg = k1.is_neg();
        let k2_neg = k2.is_neg();
        if k1_neg == k2_neg {
            // Same sign: k1*|L1| + k2*|L2| = 0 only when L1 == 0 AND L2 == 0
            let r1 = solve_equation(arena, l1, zero_e, var, QuadMethod::QuadraticFormula, budget)?;
            let mut valid = Vec::new();
            if let EquationSolution::Roots(rs) = r1.solution {
                for r in rs {
                    if verify_root_satisfies(arena, s_diff, var, r, budget)? {
                        valid.push(r);
                    }
                }
            }
            let final_roots = sort_and_dedup_candidate_roots(arena, valid);
            return Ok(Some(SolveResult {
                solution: if final_roots.is_empty() {
                    EquationSolution::NoRealSolution
                } else {
                    EquationSolution::Roots(final_roots)
                },
                steps: vec![SolveStep {
                    rule: "AbsZeroSum",
                    description: String::from("sum of non-negative terms is zero only when both vanish"),
                    expr: None,
                }],
                method_used: "nonlinear_abs_pair",
            }));
        }
        let abs_k1 = arena.rat(k1.abs(budget)?, budget)?;
        let abs_k2 = arena.rat(k2.abs(budget)?, budget)?;
        let scaled1 = arena.mul(vec![abs_k1, l1], budget)?;
        let scaled2 = arena.mul(vec![abs_k2, l2], budget)?;
        let mut cands = Vec::new();
        for branch_eq in [
            arena.sub(scaled1, scaled2, budget)?,
            arena.add(vec![scaled1, scaled2], budget)?,
        ] {
            if let Ok(res) = solve_equation(
                arena,
                branch_eq,
                zero_e,
                var,
                QuadMethod::QuadraticFormula,
                budget,
            ) && let EquationSolution::Roots(rs) = res.solution
            {
                cands.extend(rs);
            }
        }
        let mut valid = Vec::new();
        for r in cands {
            if verify_root_satisfies(arena, s_diff, var, r, budget)? {
                valid.push(r);
            }
        }
        let final_roots = sort_and_dedup_candidate_roots(arena, valid);
        return Ok(Some(SolveResult {
            solution: if final_roots.is_empty() {
                EquationSolution::NoRealSolution
            } else {
                EquationSolution::Roots(final_roots)
            },
            steps: vec![SolveStep {
                rule: "SplitAbsPair",
                description: String::from("split |A| = |B| into A = B and A = -B"),
                expr: None,
            }],
            method_used: "nonlinear_abs_pair",
        }));
    }

    // abs_terms.len() == 1: k * |L1| + poly_sum = 0 -> |L1| = -poly_sum / k
    if !arena.free_vars(poly_sum).contains(&var) {
        return Ok(None);
    }
    let (k1, l1) = (&abs_terms[0].0, abs_terms[0].1);
    let neg_poly = arena.neg(poly_sum, budget)?;
    let k1_e = arena.rat(k1.clone(), budget)?;
    let rhs_expr = arena.div(neg_poly, k1_e, budget)?;
    let mut cands = Vec::new();
    for branch_eq in [
        arena.sub(l1, rhs_expr, budget)?,
        arena.add(vec![l1, rhs_expr], budget)?,
    ] {
        if let Ok(res) = solve_equation(
            arena,
            branch_eq,
            zero_e,
            var,
            QuadMethod::QuadraticFormula,
            budget,
        ) && let EquationSolution::Roots(rs) = res.solution
        {
            cands.extend(rs);
        }
    }
    let mut valid = Vec::new();
    for r in cands {
        if check_expr_nonneg_at(arena, rhs_expr, var, r, budget)?
            && verify_root_satisfies(arena, s_diff, var, r, budget)?
        {
            valid.push(r);
        }
    }
    let final_roots = sort_and_dedup_candidate_roots(arena, valid);
    Ok(Some(SolveResult {
        solution: if final_roots.is_empty() {
            EquationSolution::NoRealSolution
        } else {
            EquationSolution::Roots(final_roots)
        },
        steps: vec![SolveStep {
            rule: "SplitAbsLinear",
            description: String::from("split |L| = R(x) into branches and verify R(x) >= 0"),
            expr: None,
        }],
        method_used: "nonlinear_abs_linear",
    }))
}

fn try_solve_radical_equations(
    arena: &mut ExprArena,
    s_diff: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<SolveResult>> {
    let terms = match arena.node(s_diff).clone() {
        ExprNode::Add(ts) => ts,
        _ => vec![s_diff],
    };
    let mut rad_terms: Vec<(ExactRat, ExprId)> = Vec::new();
    let mut poly_terms: Vec<ExprId> = Vec::new();
    for t in terms {
        if let Some(pair) = extract_scaled_unary_linear(arena, t, UnaryOp::Sqrt, var, budget)? {
            rad_terms.push(pair);
        } else if let Some(p) = UniPoly::from_expr(arena, t, var, budget)?
            && p.degree() <= 1
        {
            poly_terms.push(t);
        } else {
            return Ok(None);
        }
    }
    if rad_terms.is_empty() || rad_terms.len() > 2 {
        return Ok(None);
    }

    let zero_e = arena.int(0, budget)?;
    let poly_sum = if poly_terms.is_empty() {
        zero_e
    } else {
        let sum = arena.add(poly_terms, budget)?;
        simplify(arena, sum, budget)?.final_expr
    };

    if rad_terms.len() == 1 {
        if !arena.free_vars(poly_sum).contains(&var) {
            return Ok(None);
        }
        let (c1, l1) = (&rad_terms[0].0, rad_terms[0].1);
        let c1_sq = arena.rat(c1.mul(c1, budget)?, budget)?;
        let lhs_sq = arena.mul(vec![c1_sq, l1], budget)?;
        let two = arena.int(2, budget)?;
        let rhs_sq = arena.pow(poly_sum, two, budget)?;
        let poly_eq = arena.sub(lhs_sq, rhs_sq, budget)?;
        let solved = solve_equation(
            arena,
            poly_eq,
            zero_e,
            var,
            QuadMethod::QuadraticFormula,
            budget,
        )?;
        let mut valid = Vec::new();
        if let EquationSolution::Roots(rs) = solved.solution {
            for r in rs {
                if check_expr_nonneg_at(arena, l1, var, r, budget)?
                    && verify_root_satisfies(arena, s_diff, var, r, budget)?
                {
                    valid.push(r);
                }
            }
        }
        let final_roots = sort_and_dedup_candidate_roots(arena, valid);
        return Ok(Some(SolveResult {
            solution: if final_roots.is_empty() {
                EquationSolution::NoRealSolution
            } else {
                EquationSolution::Roots(final_roots)
            },
            steps: vec![SolveStep {
                rule: "SquareRadicalAndFilter",
                description: String::from("isolate sqrt(L1), square both sides, and reject extraneous roots"),
                expr: None,
            }],
            method_used: "nonlinear_sqrt_linear",
        }));
    }

    // Two linear radicals + constant c0: c1*sqrt(L1) + c2*sqrt(L2) + c0 = 0
    let ExprNode::Rat(c0) = arena.node(poly_sum).clone() else {
        return Ok(None);
    };
    let (c1, l1) = (&rad_terms[0].0, rad_terms[0].1);
    let (c2, l2) = (&rad_terms[1].0, rad_terms[1].1);

    let c1_sq_e = arena.rat(c1.mul(c1, budget)?, budget)?;
    let c2_sq_e = arena.rat(c2.mul(c2, budget)?, budget)?;
    let c0_sq_e = arena.rat(c0.mul(&c0, budget)?, budget)?;

    let term1 = arena.mul(vec![c1_sq_e, l1], budget)?;
    let term2 = arena.mul(vec![c2_sq_e, l2], budget)?;
    let d1 = arena.sub(term1, term2, budget)?;
    let poly_a = arena.sub(d1, c0_sq_e, budget)?;

    let poly_eq = if c0.is_zero() {
        poly_a
    } else {
        let two = arena.int(2, budget)?;
        let four = arena.rat(ExactRat::from_i32(4), budget)?;
        let a_sq = arena.pow(poly_a, two, budget)?;
        let c0_c2_sq = arena.rat(
            c0.mul(&c0, budget)?.mul(&c2.mul(c2, budget)?, budget)?,
            budget,
        )?;
        let rhs_sq = arena.mul(vec![four, c0_c2_sq, l2], budget)?;
        arena.sub(a_sq, rhs_sq, budget)?
    };

    let solved = solve_equation(
        arena,
        poly_eq,
        zero_e,
        var,
        QuadMethod::QuadraticFormula,
        budget,
    )?;
    let mut valid = Vec::new();
    if let EquationSolution::Roots(rs) = solved.solution {
        for r in rs {
            if check_expr_nonneg_at(arena, l1, var, r, budget)?
                && check_expr_nonneg_at(arena, l2, var, r, budget)?
                && verify_root_satisfies(arena, s_diff, var, r, budget)?
            {
                valid.push(r);
            }
        }
    }
    let final_roots = sort_and_dedup_candidate_roots(arena, valid);
    Ok(Some(SolveResult {
        solution: if final_roots.is_empty() {
            EquationSolution::NoRealSolution
        } else {
            EquationSolution::Roots(final_roots)
        },
        steps: vec![SolveStep {
            rule: "DoubleSquareTwoRadicals",
            description: String::from("square twice to eliminate two radicals and verify domain + original equation"),
            expr: None,
        }],
        method_used: "nonlinear_two_radicals",
    }))
}

fn classify_term_degree_in(
    arena: &mut ExprArena,
    term: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<(u8, ExprId)>> {
    if !arena.free_vars(term).contains(&var) {
        return Ok(Some((0, term)));
    }
    match arena.node(term).clone() {
        ExprNode::Var(s) if s == var => Ok(Some((1, arena.int(1, budget)?))),
        ExprNode::Pow(b, e) if matches!(arena.node(b), ExprNode::Var(s) if *s == var) => {
            if let ExprNode::Rat(er) = arena.node(e)
                && er.is_int()
                && let Some(ei) = er.num().to_i64()
                && (1..=2).contains(&ei)
            {
                return Ok(Some((ei as u8, arena.int(1, budget)?)));
            }
            Ok(None)
        }
        ExprNode::Unary(UnaryOp::Neg, inner) => {
            let Some((deg, c)) = classify_term_degree_in(arena, inner, var, budget)? else {
                return Ok(None);
            };
            Ok(Some((deg, arena.neg(c, budget)?)))
        }
        ExprNode::Mul(fs) => {
            let mut deg: u8 = 0;
            let mut coeffs = Vec::new();
            for f in fs {
                if !arena.free_vars(f).contains(&var) {
                    coeffs.push(f);
                    continue;
                }
                match arena.node(f).clone() {
                    ExprNode::Var(s) if s == var => {
                        deg = deg.saturating_add(1);
                    }
                    ExprNode::Pow(b, e) if matches!(arena.node(b), ExprNode::Var(s) if *s == var) => {
                        if let ExprNode::Rat(er) = arena.node(e)
                            && er.is_int()
                            && let Some(ei) = er.num().to_i64()
                            && (1..=2).contains(&ei)
                        {
                            deg = deg.saturating_add(ei as u8);
                        } else {
                            return Ok(None);
                        }
                    }
                    _ => return Ok(None),
                }
                if deg > 2 {
                    return Ok(None);
                }
            }
            let c_expr = if coeffs.is_empty() {
                arena.int(1, budget)?
            } else {
                arena.mul(coeffs, budget)?
            };
            Ok(Some((deg, c_expr)))
        }
        _ => Ok(None),
    }
}

fn try_solve_parametric(
    arena: &mut ExprArena,
    diff: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Option<SolveResult>> {
    let expanded = expand_expr(arena, diff, budget)?;
    let terms = match arena.node(expanded).clone() {
        ExprNode::Add(ts) => ts,
        _ => vec![expanded],
    };
    let mut t0 = Vec::new();
    let mut t1 = Vec::new();
    let mut t2 = Vec::new();
    for t in terms {
        let Some((deg, c)) = classify_term_degree_in(arena, t, var, budget)? else {
            return Ok(None);
        };
        match deg {
            0 => t0.push(c),
            1 => t1.push(c),
            2 => t2.push(c),
            _ => return Ok(None),
        }
    }
    let zero_e = arena.int(0, budget)?;
    let c0_raw = if t0.is_empty() { zero_e } else { arena.add(t0, budget)? };
    let c1_raw = if t1.is_empty() { zero_e } else { arena.add(t1, budget)? };
    let c2_raw = if t2.is_empty() { zero_e } else { arena.add(t2, budget)? };
    let c0 = simplify_identities(arena, c0_raw, budget)?.final_expr;
    let c1 = simplify_identities(arena, c1_raw, budget)?.final_expr;
    let c2 = simplify_identities(arena, c2_raw, budget)?.final_expr;

    let is_rat_zero = |a: &ExprArena, e: ExprId| matches!(a.node(e), ExprNode::Rat(r) if r.is_zero());

    if is_rat_zero(arena, c2) {
        if is_rat_zero(arena, c1) {
            if is_rat_zero(arena, c0) {
                return Ok(Some(SolveResult {
                    solution: EquationSolution::AllReals,
                    steps: vec![SolveStep {
                        rule: "ParametricIdentity",
                        description: String::from("parametric equation reduces to 0 = 0"),
                        expr: None,
                    }],
                    method_used: "parametric_linear",
                }));
            }
            if matches!(arena.node(c0), ExprNode::Rat(_)) {
                return Ok(Some(SolveResult {
                    solution: EquationSolution::NoRealSolution,
                    steps: vec![SolveStep {
                        rule: "ParametricContradiction",
                        description: String::from("non-zero constant equals zero"),
                        expr: None,
                    }],
                    method_used: "parametric_linear",
                }));
            }
            return Ok(None);
        }
        let neg_c0 = arena.neg(c0, budget)?;
        let raw_root = arena.div(neg_c0, c1, budget)?;
        let root = simplify_identities(arena, raw_root, budget)?.final_expr;
        return Ok(Some(SolveResult {
            solution: EquationSolution::Roots(vec![root]),
            steps: vec![SolveStep {
                rule: "ParametricLinear",
                description: format!("solve parametric linear equation for {}", arena.sym_name(var)),
                expr: Some(root),
            }],
            method_used: "parametric_linear",
        }));
    }

    if is_rat_zero(arena, c1) {
        let neg_c0 = arena.neg(c0, budget)?;
        let raw_rhs = arena.div(neg_c0, c2, budget)?;
        let rhs_sq = simplify_identities(arena, raw_rhs, budget)?.final_expr;
        let sq_root = match arena.node(rhs_sq).clone() {
            ExprNode::Pow(base, exp)
                if matches!(arena.node(exp), ExprNode::Rat(r) if *r == ExactRat::from_i32(2)) =>
            {
                base
            }
            _ => arena.unary(UnaryOp::Sqrt, rhs_sq, budget)?,
        };
        let raw_neg_r = arena.neg(sq_root, budget)?;
        let neg_r = simplify_identities(arena, raw_neg_r, budget)?.final_expr;
        let pos_r = simplify_identities(arena, sq_root, budget)?.final_expr;
        let roots = if neg_r == pos_r {
            vec![pos_r]
        } else {
            vec![neg_r, pos_r]
        };
        return Ok(Some(SolveResult {
            solution: EquationSolution::Roots(roots),
            steps: vec![SolveStep {
                rule: "ParametricPureQuadratic",
                description: String::from("isolate squared variable and take symbolic square roots"),
                expr: None,
            }],
            method_used: "parametric_quadratic",
        }));
    }

    // Discriminant c1^2 - 4*c2*c0
    let two = arena.int(2, budget)?;
    let four = arena.int(4, budget)?;
    let c1_sq = arena.pow(c1, two, budget)?;
    let four_c2_c0 = arena.mul(vec![four, c2, c0], budget)?;
    let raw_disc = arena.sub(c1_sq, four_c2_c0, budget)?;
    let disc = simplify_identities(arena, raw_disc, budget)?.final_expr;
    let two_c2 = arena.mul(vec![two, c2], budget)?;
    let neg_c1 = arena.neg(c1, budget)?;

    if is_rat_zero(arena, disc) {
        let raw_r = arena.div(neg_c1, two_c2, budget)?;
        let r = simplify_identities(arena, raw_r, budget)?.final_expr;
        return Ok(Some(SolveResult {
            solution: EquationSolution::Roots(vec![r]),
            steps: vec![SolveStep {
                rule: "ParametricQuadraticFormula",
                description: String::from("discriminant vanishes; repeated symbolic root"),
                expr: Some(r),
            }],
            method_used: "parametric_quadratic",
        }));
    }

    let sqrt_disc = match arena.node(disc).clone() {
        ExprNode::Pow(base, exp)
            if matches!(arena.node(exp), ExprNode::Rat(r) if *r == ExactRat::from_i32(2)) =>
        {
            base
        }
        _ => arena.unary(UnaryOp::Sqrt, disc, budget)?,
    };
    let num1 = arena.sub(neg_c1, sqrt_disc, budget)?;
    let num2 = arena.add(vec![neg_c1, sqrt_disc], budget)?;
    let raw_r1 = arena.div(num1, two_c2, budget)?;
    let raw_r2 = arena.div(num2, two_c2, budget)?;
    let r1 = simplify_identities(arena, raw_r1, budget)?.final_expr;
    let r2 = simplify_identities(arena, raw_r2, budget)?.final_expr;
    Ok(Some(SolveResult {
        solution: EquationSolution::Roots(vec![r1, r2]),
        steps: vec![SolveStep {
            rule: "ParametricQuadraticFormula",
            description: String::from("apply symbolic quadratic formula"),
            expr: None,
        }],
        method_used: "parametric_quadratic",
    }))
}
