use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use qedx_chem::{BalancedReaction, verify_conservation};
use qedx_core::{
    Budget, EquationSolution, ExactInt, ExactRat, ExprArena, ExprId, ExprNode, QuadMethod, RelOp,
    SymId, solve_equation,
};
use qedx_parse::{ParseMode, parse_expr};

use crate::equiv::{is_equiv_expr, strip_answer_wrappers};
use crate::eval::{ExactEvalVal, PROBE_VALUES, eval_exact_rat, eval_f64_strict};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrmErrorKind {
    None,
    AlgebraicMismatch,
    UnitMismatch,
    ConservationViolation,
    DomainDropped,
    ExtraneousRoot,
    ParseFailure,
    NoProgress,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepScore {
    pub step_index: usize,
    pub soundness: f32,
    pub progress: f32,
    pub bridgeability: f32,
    pub error_kind: PrmErrorKind,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PrmReport {
    pub step_scores: Vec<StepScore>,
    pub first_error_step: Option<usize>,
    pub overall_score: f32,
}

/// Score a sequence of reasoning steps `steps[0] -> steps[1] -> ... -> steps[k]`
/// along `(soundness, progress, bridgeability)` and pinpoint `first_error_step`.
pub fn score_math_steps(steps: &[&str], budget: &mut Budget) -> PrmReport {
    if steps.len() < 2 {
        return PrmReport {
            step_scores: Vec::new(),
            first_error_step: None,
            overall_score: 0.0,
        };
    }

    let mut scores = Vec::with_capacity(steps.len() - 1);
    let mut first_error_step = None;

    for i in 0..steps.len() - 1 {
        let score = score_single_transition(i, steps[i], steps[i + 1], budget);
        if score.soundness < 0.5 && first_error_step.is_none() {
            first_error_step = Some(i);
        }
        scores.push(score);
    }

    let overall_score = if scores.is_empty() {
        1.0
    } else if first_error_step.is_some() {
        let valid_prefix = first_error_step.unwrap_or(0) as f32;
        valid_prefix / (scores.len() as f32)
    } else {
        let sum: f32 = scores
            .iter()
            .map(|s| {
                if s.error_kind == PrmErrorKind::NoProgress {
                    0.0
                } else {
                    0.7 * s.soundness + 0.2 * s.progress + 0.1 * s.bridgeability
                }
            })
            .sum();
        sum / (scores.len() as f32)
    };

    PrmReport {
        step_scores: scores,
        first_error_step,
        overall_score,
    }
}

fn score_single_transition(
    idx: usize,
    prev_s: &str,
    next_s: &str,
    budget: &mut Budget,
) -> StepScore {
    let mut arena = ExprArena::new();
    let a = match parse_expr(
        strip_answer_wrappers(prev_s),
        ParseMode::Lenient,
        &mut arena,
        budget,
    ) {
        Ok(id) => id,
        Err(err) => {
            return StepScore {
                step_index: idx,
                soundness: 0.0,
                progress: 0.0,
                bridgeability: 0.0,
                error_kind: PrmErrorKind::ParseFailure,
                note: format!("step {idx} parse error: {err}"),
            };
        }
    };
    let b = match parse_expr(
        strip_answer_wrappers(next_s),
        ParseMode::Lenient,
        &mut arena,
        budget,
    ) {
        Ok(id) => id,
        Err(err) => {
            return StepScore {
                step_index: idx,
                soundness: 0.0,
                progress: 0.0,
                bridgeability: 0.0,
                error_kind: PrmErrorKind::ParseFailure,
                note: format!("step {} parse error: {err}", idx + 1),
            };
        }
    };

    if a == b {
        return StepScore {
            step_index: idx,
            soundness: 1.0,
            progress: 0.0,
            bridgeability: 1.0,
            error_kind: PrmErrorKind::NoProgress,
            note: String::from("redundant identity transition"),
        };
    }

    let size_a = ast_size(&arena, a);
    let size_b = ast_size(&arena, b);
    let progress = if size_b < size_a {
        1.0
    } else if size_b == size_a {
        0.5
    } else {
        0.2
    };
    let bridgeability = compute_bridgeability(size_a, size_b);

    match (arena.node(a).clone(), arena.node(b).clone()) {
        (ExprNode::Rel(RelOp::Eq, l1, r1), ExprNode::Rel(RelOp::Eq, l2, r2)) => {
            score_equation_transition(&mut arena, idx, l1, r1, l2, r2, progress, bridgeability, budget)
        }
        (ExprNode::Rel(_, _, _), _) | (_, ExprNode::Rel(_, _, _)) => StepScore {
            step_index: idx,
            soundness: 0.0,
            progress: 0.0,
            bridgeability: 0.0,
            error_kind: PrmErrorKind::AlgebraicMismatch,
            note: String::from("cannot transition between relation and bare expression"),
        },
        _ => {
            let eq = is_equiv_expr(&mut arena, a, b, budget);
            if eq.equivalent {
                StepScore {
                    step_index: idx,
                    soundness: 1.0,
                    progress,
                    bridgeability,
                    error_kind: PrmErrorKind::None,
                    note: format!("valid algebraic step via {}", eq.method),
                }
            } else {
                StepScore {
                    step_index: idx,
                    soundness: 0.0,
                    progress: 0.0,
                    bridgeability: 0.0,
                    error_kind: PrmErrorKind::AlgebraicMismatch,
                    note: format!("invalid step: {:?}", eq.status),
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn score_equation_transition(
    arena: &mut ExprArena,
    idx: usize,
    l1: ExprId,
    r1: ExprId,
    l2: ExprId,
    r2: ExprId,
    progress: f32,
    bridgeability: f32,
    budget: &mut Budget,
) -> StepScore {
    let mut vars = arena.free_vars(l1);
    for e in [r1, l2, r2] {
        for v in arena.free_vars(e) {
            if !vars.contains(&v) {
                vars.push(v);
            }
        }
    }

    // If univariate degree <= 3 polynomial equation, compare exact root sets to detect ExtraneousRoot / DomainDropped
    if vars.len() == 1 {
        let var = vars[0];
        if let (Ok(s1), Ok(s2)) = (
            solve_equation(arena, l1, r1, var, QuadMethod::QuadraticFormula, budget),
            solve_equation(arena, l2, r2, var, QuadMethod::QuadraticFormula, budget),
        ) {
            match (s1.solution, s2.solution) {
                (EquationSolution::Roots(roots1), EquationSolution::Roots(roots2)) => {
                    let all_1_in_2 = roots1
                        .iter()
                        .all(|&x| roots2.iter().any(|&y| is_equiv_expr(arena, x, y, budget).equivalent));
                    let all_2_in_1 = roots2
                        .iter()
                        .all(|&y| roots1.iter().any(|&x| is_equiv_expr(arena, x, y, budget).equivalent));
                    return match (all_1_in_2, all_2_in_1) {
                        (true, true) => StepScore {
                            step_index: idx,
                            soundness: 1.0,
                            progress,
                            bridgeability,
                            error_kind: PrmErrorKind::None,
                            note: String::from("equivalent equation root set"),
                        },
                        (true, false) => StepScore {
                            step_index: idx,
                            soundness: 0.0,
                            progress: 0.0,
                            bridgeability: 0.0,
                            error_kind: PrmErrorKind::ExtraneousRoot,
                            note: String::from("next equation introduced extraneous root(s)"),
                        },
                        (false, true) => StepScore {
                            step_index: idx,
                            soundness: 0.0,
                            progress: 0.0,
                            bridgeability: 0.0,
                            error_kind: PrmErrorKind::DomainDropped,
                            note: String::from("next equation dropped valid root(s)"),
                        },
                        (false, false) => StepScore {
                            step_index: idx,
                            soundness: 0.0,
                            progress: 0.0,
                            bridgeability: 0.0,
                            error_kind: PrmErrorKind::AlgebraicMismatch,
                            note: String::from("equation root sets do not match"),
                        },
                    };
                }
                (EquationSolution::AllReals, EquationSolution::AllReals)
                | (EquationSolution::NoRealSolution, EquationSolution::NoRealSolution) => {
                    return StepScore {
                        step_index: idx,
                        soundness: 1.0,
                        progress,
                        bridgeability,
                        error_kind: PrmErrorKind::None,
                        note: String::from("equivalent degenerate equation"),
                    };
                }
                _ => {
                    return StepScore {
                        step_index: idx,
                        soundness: 0.0,
                        progress: 0.0,
                        bridgeability: 0.0,
                        error_kind: PrmErrorKind::AlgebraicMismatch,
                        note: String::from("equation solution set changed"),
                    };
                }
            }
        }
    }

    // General equation check: test constant nonzero ratio `(l1 - r1) / (l2 - r2)` across sign-diverse probes
    let Ok(d1) = arena.sub(l1, r1, budget) else {
        return bad_eq(idx, "failed to form d1");
    };
    let Ok(d2) = arena.sub(l2, r2, budget) else {
        return bad_eq(idx, "failed to form d2");
    };
    let mut ratio_f64: Option<f64> = None;
    let trials = if vars.is_empty() { 1 } else { PROBE_VALUES.len() };
    for trial in 0..trials {
        let env: Vec<(SymId, ExactRat)> = vars
            .iter()
            .enumerate()
            .map(|(vi, &sym)| {
                let (n, d) = PROBE_VALUES[(trial + vi) % PROBE_VALUES.len()];
                (sym, ExactRat::Small(n, d))
            })
            .collect();
        let v1 = match eval_exact_rat(arena, d1, &env, budget) {
            Ok(ExactEvalVal::Rat(r)) => r.to_f64_approx(),
            _ => match eval_f64_strict(arena, d1, &env) {
                Some(v) => v,
                None => continue,
            },
        };
        let v2 = match eval_exact_rat(arena, d2, &env, budget) {
            Ok(ExactEvalVal::Rat(r)) => r.to_f64_approx(),
            _ => match eval_f64_strict(arena, d2, &env) {
                Some(v) => v,
                None => continue,
            },
        };
        if v2.abs() < 1e-12 {
            if v1.abs() > 1e-9 {
                return bad_eq(idx, "equation zero mismatch");
            }
            continue;
        }
        let k = v1 / v2;
        if k.abs() < 1e-12 {
            return bad_eq(idx, "equation collapsed to zero");
        }
        if let Some(prev_k) = ratio_f64 {
            if (k - prev_k).abs() > 1e-7 * prev_k.abs().max(1.0) {
                return bad_eq(idx, "equations are not equivalent");
            }
        } else {
            ratio_f64 = Some(k);
        }
    }

    StepScore {
        step_index: idx,
        soundness: 1.0,
        progress,
        bridgeability,
        error_kind: PrmErrorKind::None,
        note: String::from("equations are scalar-equivalent"),
    }
}

fn compute_bridgeability(size_a: usize, size_b: usize) -> f32 {
    match size_a.abs_diff(size_b) {
        0..=4 => 1.0,
        5..=8 => 0.8,
        9..=14 => 0.6,
        _ => 0.4,
    }
}

fn bad_eq(idx: usize, msg: &str) -> StepScore {
    StepScore {
        step_index: idx,
        soundness: 0.0,
        progress: 0.0,
        bridgeability: 0.0,
        error_kind: PrmErrorKind::AlgebraicMismatch,
        note: msg.to_string(),
    }
}

/// Verify atom and net-charge conservation of a balanced chemical reaction step
/// such as `"2 H2 + O2 -> 2 H2O"` or `"H2 + O2 -> H2O"` (missing coefficient).
pub fn score_chem_reaction_step(rxn_str: &str, budget: &mut Budget) -> StepScore {
    let Some((lhs, rhs)) = split_chem_arrow(rxn_str) else {
        return StepScore {
            step_index: 0,
            soundness: 0.0,
            progress: 0.0,
            bridgeability: 0.0,
            error_kind: PrmErrorKind::ParseFailure,
            note: String::from("missing reaction arrow"),
        };
    };

    let Ok(lhs_parsed) = parse_coeff_side(lhs) else {
        return StepScore {
            step_index: 0,
            soundness: 0.0,
            progress: 0.0,
            bridgeability: 0.0,
            error_kind: PrmErrorKind::ParseFailure,
            note: String::from("failed to parse reactant coefficients/species"),
        };
    };
    let Ok(rhs_parsed) = parse_coeff_side(rhs) else {
        return StepScore {
            step_index: 0,
            soundness: 0.0,
            progress: 0.0,
            bridgeability: 0.0,
            error_kind: PrmErrorKind::ParseFailure,
            note: String::from("failed to parse product coefficients/species"),
        };
    };

    let balanced = BalancedReaction {
        reactants: lhs_parsed,
        products: rhs_parsed,
        rref_steps: 0,
    };

    match verify_conservation(&balanced, budget) {
        Ok(()) => StepScore {
            step_index: 0,
            soundness: 1.0,
            progress: 1.0,
            bridgeability: 1.0,
            error_kind: PrmErrorKind::None,
            note: String::from("atom and charge conservation verified"),
        },
        Err(err) => StepScore {
            step_index: 0,
            soundness: 0.0,
            progress: 0.0,
            bridgeability: 0.0,
            error_kind: PrmErrorKind::ConservationViolation,
            note: format!("{err}"),
        },
    }
}

fn split_chem_arrow(s: &str) -> Option<(&str, &str)> {
    for arrow in ["->", "=>", "→", "="] {
        if let Some((l, r)) = s.split_once(arrow) {
            return Some((l, r));
        }
    }
    None
}

fn parse_coeff_side(side: &str) -> Result<Vec<(ExactInt, qedx_chem::Species)>, ()> {
    // Strip leading integer coefficient from each `+`-separated term before calling `parse_reaction`
    let parsed_side = parse_reaction_terms_preserving_ions(side);
    let mut out = Vec::with_capacity(parsed_side.len());
    for term in parsed_side {
        let t = term.trim();
        let mut idx = 0usize;
        let bytes = t.as_bytes();
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        let (coeff, formula_str) = if idx > 0 {
            let c: i64 = t[..idx].parse().map_err(|_| ())?;
            (ExactInt::from_i64(c), t[idx..].trim())
        } else {
            (ExactInt::one(), t)
        };
        let sp = qedx_chem::parse_species(formula_str).map_err(|_| ())?;
        out.push((coeff, sp));
    }
    Ok(out)
}

fn parse_reaction_terms_preserving_ions(side: &str) -> Vec<&str> {
    #[derive(Clone, Copy)]
    enum CaretState {
        Normal,
        AfterCaret,
        AfterCaretSign,
    }
    let mut state = CaretState::Normal;
    let mut out = Vec::new();
    let mut start = 0usize;
    for (i, &b) in side.as_bytes().iter().enumerate() {
        match state {
            CaretState::Normal => {
                if b == b'^' {
                    state = CaretState::AfterCaret;
                } else if b == b'+' {
                    let seg = side[start..i].trim();
                    if !seg.is_empty() {
                        out.push(seg);
                    }
                    start = i + 1;
                }
            }
            CaretState::AfterCaret => {
                if b.is_ascii_digit() {
                } else if b == b'+' || b == b'-' {
                    state = CaretState::AfterCaretSign;
                } else {
                    state = CaretState::Normal;
                }
            }
            CaretState::AfterCaretSign => {
                if !b.is_ascii_digit() {
                    state = CaretState::Normal;
                    if b == b'+' {
                        let seg = side[start..i].trim();
                        if !seg.is_empty() {
                            out.push(seg);
                        }
                        start = i + 1;
                    }
                }
            }
        }
    }
    let tail = side[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn ast_size(arena: &ExprArena, id: ExprId) -> usize {
    match arena.node(id) {
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => 1,
        ExprNode::Add(xs) | ExprNode::Mul(xs) => {
            1 + xs.iter().map(|&c| ast_size(arena, c)).sum::<usize>()
        }
        ExprNode::Pow(b, e) | ExprNode::Rel(_, b, e) => {
            1 + ast_size(arena, *b) + ast_size(arena, *e)
        }
        ExprNode::Unary(_, x) => 1 + ast_size(arena, *x),
    }
}
