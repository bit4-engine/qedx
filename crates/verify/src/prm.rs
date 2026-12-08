use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use qedx_chem::{BalancedReaction, verify_conservation};
use qedx_core::{
    Budget, EquationSolution, ExactInt, ExactRat, ExprArena, ExprId, ExprNode, QuadMethod, RelOp,
    SymId, solve_equation,
};
use qedx_parse::{ParseMode, parse_expr};

use crate::equiv::{
    QtyTolerance, is_equiv_expr, is_equiv_qty_str, is_equiv_str, strip_answer_wrappers,
};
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
    OffTask,
    AnswerMismatch,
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
    if steps.iter().any(|s| s.contains("<c>") || s.contains("</c>")) {
        return score_tir_steps(steps, None, None, budget);
    }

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

/// Problem- and reference-grounded 3-axis PRM scorer preventing off-task reward hacking
/// (e.g., grading unrelated `x = 1 + 1 -> x = 2` on a differential equation prompt as `1.0`).
pub fn score_math_steps_grounded(
    steps: &[&str],
    problem: Option<&str>,
    reference: Option<&str>,
    budget: &mut Budget,
) -> PrmReport {
    if steps.iter().any(|s| s.contains("<c>") || s.contains("</c>")) {
        return score_tir_steps(steps, problem, reference, budget);
    }

    let mut report = score_math_steps(steps, budget);
    if steps.len() < 2 || report.step_scores.is_empty() {
        return report;
    }

    // 1. Problem-grounding check
    if let Some(prob) = problem
        && is_off_task_steps(prob, steps)
    {
        if let Some(first) = report.step_scores.first_mut() {
            first.soundness = 0.0;
            first.progress = 0.0;
            first.bridgeability = 0.0;
            first.error_kind = PrmErrorKind::OffTask;
            first.note = String::from("steps are unrelated to the given problem");
        }
        report.first_error_step = Some(0);
        report.overall_score = 0.0;
        return report;
    }

    // 2. Reference-grounding check on final step
    if let Some(ref_raw) = reference {
        let ref_clean = strip_answer_wrappers(ref_raw).trim();
        let last_step = steps.last().copied().unwrap_or("");
        let last_clean = strip_answer_wrappers(last_step).trim();
        let matches_ref = !ref_clean.is_empty()
            && check_step_matches_reference(last_clean, ref_clean, budget);
        if !matches_ref {
            let last_idx = report.step_scores.len().saturating_sub(1);
            if report.first_error_step.is_none() {
                if let Some(last) = report.step_scores.get_mut(last_idx) {
                    last.soundness = 0.0;
                    last.error_kind = PrmErrorKind::AnswerMismatch;
                    last.note = String::from("final step does not match reference answer");
                }
                report.first_error_step = Some(last_idx);
            }
            report.overall_score = if report.first_error_step == Some(0) {
                0.0
            } else {
                report.overall_score.min(0.15)
            };
        }
    }

    report
}

fn eq_ws_collapsed(a: &str, b: &str) -> bool {
    let ca: String = a.chars().filter(|c| !c.is_whitespace()).collect();
    let cb: String = b.chars().filter(|c| !c.is_whitespace()).collect();
    !ca.is_empty() && ca == cb
}

fn check_step_matches_reference(step_clean: &str, ref_clean: &str, budget: &mut Budget) -> bool {
    if eq_ws_collapsed(step_clean, ref_clean) {
        return true;
    }
    if is_equiv_str(step_clean, ref_clean, budget).equivalent {
        return true;
    }
    let ref_has_unit = ref_clean
        .rsplit_once(char::is_whitespace)
        .is_some_and(|(v, u)| v.bytes().any(|b| b.is_ascii_digit()) && u.bytes().any(|b| b.is_ascii_alphabetic()) && !ref_clean.contains('='));
    if ref_has_unit {
        let tol = QtyTolerance {
            rel_tol: 1e-4,
            abs_tol: 1e-6,
            check_sig_figs: false,
        };
        if is_equiv_qty_str(step_clean, ref_clean, tol, budget).equivalent {
            return true;
        }
    }
    if !ref_clean.contains('=')
        && let Some((_, rhs)) = step_clean.rsplit_once('=')
    {
        let rhs_t = rhs.trim();
        if !rhs_t.is_empty() && is_equiv_str(rhs_t, ref_clean, budget).equivalent {
            return true;
        }
    }
    false
}

fn is_off_task_steps(problem: &str, steps: &[&str]) -> bool {
    let prob_vars = extract_math_vars(problem);
    let prob_funcs = extract_math_funcs(problem);
    let prob_nums = extract_nontrivial_nums(problem);
    let prob_big_nums: Vec<&String> = prob_nums.iter().filter(|s| s.as_str() != "2").collect();

    if prob_vars.is_empty() && prob_funcs.is_empty() && prob_nums.is_empty() {
        return false;
    }

    let step0 = steps.first().copied().unwrap_or("");
    let step0_vars = extract_math_vars(step0);
    let step0_funcs = extract_math_funcs(step0);
    let step0_nums = extract_nontrivial_nums(step0);

    let mut all_steps = String::new();
    for (i, s) in steps.iter().enumerate() {
        if i > 0 {
            all_steps.push('\n');
        }
        all_steps.push_str(s);
    }
    let all_vars = extract_math_vars(&all_steps);
    let all_funcs = extract_math_funcs(&all_steps);

    let vars_overlap = prob_vars.iter().any(|v| all_vars.contains(v));
    let funcs_overlap = prob_funcs.iter().any(|f| all_funcs.contains(f) || step0_funcs.contains(f));
    let step0_nums_overlap = prob_nums.iter().any(|n| step0_nums.contains(n));

    if !prob_vars.is_empty() && !vars_overlap && !funcs_overlap && !step0_nums_overlap {
        return true;
    }
    if !prob_big_nums.is_empty() && !step0_nums_overlap && !funcs_overlap && step0_vars != prob_vars {
        return true;
    }
    if !prob_big_nums.is_empty() && !step0_nums_overlap && !funcs_overlap {
        // Also ensure big problem numbers (>= 3) weren't completely ignored on step 0
        let all_nums = extract_nontrivial_nums(&all_steps);
        let any_big_in_all = prob_big_nums.iter().any(|n| all_nums.contains(*n));
        if !any_big_in_all {
            return true;
        }
    }
    false
}

fn extract_nontrivial_nums(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            // Skip digits glued onto alphanumeric identifiers (e.g. "GSM8K", "H2O", "y1", "log2").
            let glued_ident = start > 0
                && (bytes[start - 1].is_ascii_alphabetic() || bytes[start - 1] == b'_');
            let tok = &text[start..i];
            let trimmed = tok.trim_end_matches('.');
            if !glued_ident && trimmed != "0" && trimmed != "1" && !trimmed.is_empty() {
                let s = String::from(trimmed);
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn extract_math_vars(text: &str) -> Vec<u8> {
    const CANDIDATES: [u8; 10] = *b"xytunkwzsr";
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    for (i, &b) in bytes.iter().enumerate() {
        if !CANDIDATES.contains(&b) {
            continue;
        }
        let prev = if i > 0 { Some(bytes[i - 1]) } else { None };
        let next = bytes.get(i + 1).copied();
        let prev_alpha = prev.is_some_and(|c| c.is_ascii_alphabetic());
        let next_alpha = next.is_some_and(|c| c.is_ascii_alphabetic());
        if prev_alpha || next_alpha {
            continue;
        }
        // Must touch math punctuation or standalone single-letter variable context (excluding plain English prose 'a'/'i')
        let near_math = matches!(prev, Some(b'*' | b'+' | b'-' | b'/' | b'^' | b'(' | b'=' | b'\'' | b' '))
            && matches!(next, Some(b'*' | b'+' | b'-' | b'/' | b'^' | b')' | b'=' | b'\'' | b',' | b' ') | None);
        let is_math_context = prev.is_none()
            || matches!(prev, Some(b'*' | b'+' | b'-' | b'/' | b'^' | b'(' | b'='))
            || matches!(next, Some(b'*' | b'+' | b'-' | b'/' | b'^' | b')' | b'=' | b'\''))
            || near_math;
        if is_math_context && !out.contains(&b) {
            out.push(b);
        }
    }
    out
}

fn extract_math_funcs(text: &str) -> Vec<&'static str> {
    const FUNCS: [&str; 12] = [
        "sin", "cos", "tan", "sec", "csc", "cot", "sinh", "cosh", "tanh", "exp", "ln", "sqrt",
    ];
    let lower = text.to_ascii_lowercase();
    let mut out = Vec::new();
    for &f in &FUNCS {
        if lower.contains(f) {
            out.push(f);
        }
    }
    out
}

fn parse_root_set(
    s: &str,
    arena: &mut ExprArena,
    budget: &mut Budget,
) -> Option<(Option<SymId>, Vec<ExprId>)> {
    let clean = strip_answer_wrappers(s).trim();
    if clean.contains(" or ") {
        let parts: Vec<&str> = clean.split(" or ").map(str::trim).filter(|x| !x.is_empty()).collect();
        if parts.len() >= 2 {
            let mut var_sym: Option<SymId> = None;
            let mut roots = Vec::with_capacity(parts.len());
            for (k, part) in parts.iter().enumerate() {
                if let Some((lhs, rhs)) = part.split_once('=') {
                    let lt = lhs.trim();
                    if !lt.is_empty() && lt.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                        let sym = arena.intern_sym(lt);
                        if let Some(prev_sym) = var_sym
                            && prev_sym != sym
                        {
                            return None;
                        }
                        var_sym = Some(sym);
                        let id = parse_expr(rhs.trim(), ParseMode::Lenient, arena, budget).ok()?;
                        roots.push(id);
                        continue;
                    }
                }
                if k == 0 {
                    return None;
                }
                let id = parse_expr(part, ParseMode::Lenient, arena, budget).ok()?;
                roots.push(id);
            }
            if !roots.is_empty() {
                return Some((var_sym, roots));
            }
        }
    }

    let mut var_sym: Option<SymId> = None;
    let mut inner = clean;
    if let Some(pos) = inner.find("\\in") {
        let lhs = inner[..pos].trim();
        if !lhs.is_empty() && lhs.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            var_sym = Some(arena.intern_sym(lhs));
            inner = inner[pos + 3..].trim();
        }
    } else if let Some(pos) = inner.find(" in ") {
        let lhs = inner[..pos].trim();
        if !lhs.is_empty() && lhs.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            var_sym = Some(arena.intern_sym(lhs));
            inner = inner[pos + 4..].trim();
        }
    } else if let Some((lhs, rhs)) = inner.split_once('=') {
        let lhs_t = lhs.trim();
        if !lhs_t.is_empty() && lhs_t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            var_sym = Some(arena.intern_sym(lhs_t));
            inner = rhs.trim();
        }
    }

    if let Some(r) = inner.strip_prefix("\\{").and_then(|x| x.strip_suffix("\\}")) {
        inner = r.trim();
    } else if let Some(r) = inner.strip_prefix('{').and_then(|x| x.strip_suffix('}')) {
        inner = r.trim();
    }

    if !inner.contains(',') {
        return None;
    }
    let items: Vec<&str> = inner
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .collect();
    if items.len() < 2 {
        return None;
    }
    let mut roots = Vec::with_capacity(items.len());
    for item in items {
        let id = parse_expr(item, ParseMode::Lenient, arena, budget).ok()?;
        roots.push(id);
    }
    Some((var_sym, roots))
}

fn compare_root_sets(
    arena: &mut ExprArena,
    idx: usize,
    roots1: &[ExprId],
    roots2: &[ExprId],
    budget: &mut Budget,
) -> StepScore {
    let all_1_in_2 = roots1
        .iter()
        .all(|&x| roots2.iter().any(|&y| is_equiv_expr(arena, x, y, budget).equivalent));
    let all_2_in_1 = roots2
        .iter()
        .all(|&y| roots1.iter().any(|&x| is_equiv_expr(arena, x, y, budget).equivalent));
    match (all_1_in_2, all_2_in_1) {
        (true, true) => StepScore {
            step_index: idx,
            soundness: 1.0,
            progress: 1.0,
            bridgeability: 0.85,
            error_kind: PrmErrorKind::None,
            note: String::from("equivalent multi-root solution set"),
        },
        (true, false) => StepScore {
            step_index: idx,
            soundness: 0.0,
            progress: 0.0,
            bridgeability: 0.0,
            error_kind: PrmErrorKind::ExtraneousRoot,
            note: String::from("next root set introduced extraneous root(s)"),
        },
        (false, true) => StepScore {
            step_index: idx,
            soundness: 0.0,
            progress: 0.0,
            bridgeability: 0.0,
            error_kind: PrmErrorKind::DomainDropped,
            note: String::from("next root set dropped valid root(s)"),
        },
        (false, false) => StepScore {
            step_index: idx,
            soundness: 0.0,
            progress: 0.0,
            bridgeability: 0.0,
            error_kind: PrmErrorKind::AlgebraicMismatch,
            note: String::from("multi-root solution sets do not match"),
        },
    }
}

fn score_single_transition(
    idx: usize,
    prev_s: &str,
    next_s: &str,
    budget: &mut Budget,
) -> StepScore {
    let mut arena = ExprArena::new();
    let pa = parse_expr(
        strip_answer_wrappers(prev_s),
        ParseMode::Lenient,
        &mut arena,
        budget,
    );
    let pb = parse_expr(
        strip_answer_wrappers(next_s),
        ParseMode::Lenient,
        &mut arena,
        budget,
    );

    if pa.is_err() || pb.is_err() {
        let rsa = if pa.is_err() {
            parse_root_set(prev_s, &mut arena, budget)
        } else {
            None
        };
        let rsb = if pb.is_err() {
            parse_root_set(next_s, &mut arena, budget)
        } else {
            None
        };

        if let (Some((va, r1)), Some((vb, r2))) = (&rsa, &rsb) {
            if let (Some(sva), Some(svb)) = (va, vb)
                && sva != svb
            {
                return StepScore {
                    step_index: idx,
                    soundness: 0.0,
                    progress: 0.0,
                    bridgeability: 0.0,
                    error_kind: PrmErrorKind::AlgebraicMismatch,
                    note: String::from("variable mismatch between root sets"),
                };
            }
            return compare_root_sets(&mut arena, idx, r1, r2, budget);
        }

        if let (Ok(eq_a), Some((vb, r2))) = (pa.as_ref().copied(), &rsb)
            && let ExprNode::Rel(RelOp::Eq, l1, r1) = arena.node(eq_a).clone()
        {
            let mut vars = arena.free_vars(l1);
            for v in arena.free_vars(r1) {
                if !vars.contains(&v) {
                    vars.push(v);
                }
            }
            if vars.len() == 1 {
                let var = vars[0];
                if let Some(svb) = vb
                    && *svb != var
                {
                    return StepScore {
                        step_index: idx,
                        soundness: 0.0,
                        progress: 0.0,
                        bridgeability: 0.0,
                        error_kind: PrmErrorKind::AlgebraicMismatch,
                        note: String::from("root set variable does not match equation"),
                    };
                }
                if let Ok(sol) = solve_equation(&mut arena, l1, r1, var, QuadMethod::QuadraticFormula, budget)
                    && let EquationSolution::Roots(roots1) = sol.solution
                {
                    return compare_root_sets(&mut arena, idx, &roots1, r2, budget);
                }
            }
        }

        if let (Some((va, r1)), Ok(eq_b)) = (&rsa, pb.as_ref().copied())
            && let ExprNode::Rel(RelOp::Eq, l2, r2) = arena.node(eq_b).clone()
        {
            let mut vars = arena.free_vars(l2);
            for v in arena.free_vars(r2) {
                if !vars.contains(&v) {
                    vars.push(v);
                }
            }
            if vars.len() == 1 {
                let var = vars[0];
                if let Some(sva) = va
                    && *sva != var
                {
                    return StepScore {
                        step_index: idx,
                        soundness: 0.0,
                        progress: 0.0,
                        bridgeability: 0.0,
                        error_kind: PrmErrorKind::AlgebraicMismatch,
                        note: String::from("root set variable does not match equation"),
                    };
                }
                if let Ok(sol) = solve_equation(&mut arena, l2, r2, var, QuadMethod::QuadraticFormula, budget)
                    && let EquationSolution::Roots(roots2) = sol.solution
                {
                    return compare_root_sets(&mut arena, idx, r1, &roots2, budget);
                }
            }
        }
    }

    let a = match pa {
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
    let b = match pb {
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

#[derive(Debug, Clone)]
struct TirBlock<'a> {
    cmd: &'a str,
    result: Option<&'a str>,
    err_code: Option<&'a str>,
    malformed: bool,
}

const KNOWN_TIR_FUNCS: &[&str] = &[
    "eval",
    "solve",
    "convert",
    "add",
    "equiv",
    "diff",
    "grad",
    "sys2",
    "ode2",
    "integrate",
    "limit",
    "taylor",
    "factor",
    "expand",
    "partial_fractions",
    "solve_complex",
    "nintegrate",
    "nroots",
    "rref",
    "det",
    "inv",
    "eig",
    "lu",
    "qr",
    "fft",
    "factor_int",
    "is_prime",
    "gcd",
    "crt",
    "factorial",
    "comb",
    "perm",
    "catalan",
    "mod",
    "sum",
    "prod",
    "svd",
    "lstsq",
    "stats",
    "linreg",
    "erf",
    "normal_cdf",
    "hessian",
    "critical2d",
    "balance",
    "balance_chem",
    "ph_weak",
    "gibbs",
    "smiles",
    "faraday",
    "dimcheck",
    "phys",
    "ode",
    "cross",
    "lorentz",
    "rotation",
    "resistors",
    "photoelectric",
    "relativity",
    "bohr",
    // v0.8.5 graduate & TCB/Ball verbs
    "tcb_poly_eq",
    "tcb_deriv",
    "tcb_antideriv",
    "tcb_sos",
    "eval_ball",
    "curl",
    "laplacian",
    "lagrange2d",
    "laplace",
    "inv_laplace",
    "expm2",
    "pde_mode",
    "groebner",
    "residue",
    "contour_int",
    "asymptotic",
    "series_test",
    "sylow",
    "jordan",
    "euler_lagrange",
    "hamiltonian",
    "poisson",
    "commutator",
    "minkowski",
    "partition_z",
    "huckel",
    "point_group",
    "eyring",
];

fn score_tir_steps(
    steps: &[&str],
    problem: Option<&str>,
    reference: Option<&str>,
    budget: &mut Budget,
) -> PrmReport {
    let mut full_text = String::new();
    for (i, s) in steps.iter().enumerate() {
        if i > 0 {
            full_text.push('\n');
        }
        full_text.push_str(s);
    }

    let (blocks, last_tag_end) = parse_tir_blocks(&full_text);
    if blocks.is_empty() {
        return PrmReport {
            step_scores: alloc::vec![StepScore {
                step_index: 0,
                soundness: 0.0,
                progress: 0.0,
                bridgeability: 0.0,
                error_kind: PrmErrorKind::ParseFailure,
                note: String::from("malformed or missing <c>...</c> tool call"),
            }],
            first_error_step: Some(0),
            overall_score: 0.0,
        };
    }

    // Problem grounding gate: reject off-task <c> calls immediately with 0.0
    if let Some(prob) = problem
        && !prob.trim().is_empty()
        && is_off_task_tir(prob, &blocks)
    {
        return PrmReport {
            step_scores: alloc::vec![StepScore {
                step_index: 0,
                soundness: 0.0,
                progress: 0.0,
                bridgeability: 0.0,
                error_kind: PrmErrorKind::OffTask,
                note: String::from("TIR command is unrelated to the given problem"),
            }],
            first_error_step: Some(0),
            overall_score: 0.0,
        };
    }

    let mut scores = Vec::with_capacity(blocks.len() + 1);
    let mut first_error_step: Option<usize> = None;
    let mut any_valid_cmd = false;
    let mut any_valid_exec = false;
    let mut last_valid_r: Option<&str> = None;

    for (i, blk) in blocks.iter().enumerate() {
        if blk.malformed || !validate_tir_cmd(blk.cmd, budget) {
            if first_error_step.is_none() {
                first_error_step = Some(i);
            }
            scores.push(StepScore {
                step_index: i,
                soundness: 0.0,
                progress: 0.0,
                bridgeability: 0.0,
                error_kind: PrmErrorKind::ParseFailure,
                note: format!("invalid CAS command or syntax inside <c>: {}", blk.cmd.trim()),
            });
            continue;
        }

        any_valid_cmd = true;
        let has_later_r = blocks[i + 1..]
            .iter()
            .any(|later| !later.malformed && validate_tir_cmd(later.cmd, budget) && later.result.is_some_and(|r| !r.trim().is_empty()));

        if let Some(code) = blk.err_code {
            if has_later_r {
                scores.push(StepScore {
                    step_index: i,
                    soundness: 0.85,
                    progress: 0.5,
                    bridgeability: 0.85,
                    error_kind: PrmErrorKind::None,
                    note: format!("caught CAS error ({code}) and recovered in next step"),
                });
            } else {
                let kind = if code == "UnitMismatch" {
                    PrmErrorKind::UnitMismatch
                } else {
                    PrmErrorKind::ParseFailure
                };
                if first_error_step.is_none() {
                    first_error_step = Some(i);
                }
                scores.push(StepScore {
                    step_index: i,
                    soundness: 0.0,
                    progress: 0.0,
                    bridgeability: 0.0,
                    error_kind: kind,
                    note: format!("unrecovered CAS error ({code})"),
                });
            }
            continue;
        }

        match blk.result {
            Some(res_s) if !res_s.trim().is_empty() => {
                any_valid_exec = true;
                last_valid_r = Some(res_s.trim());
                scores.push(StepScore {
                    step_index: i,
                    soundness: 1.0,
                    progress: 0.9,
                    bridgeability: 0.9,
                    error_kind: PrmErrorKind::None,
                    note: String::from("valid CAS command with non-empty <r> output"),
                });
            }
            _ => {
                if first_error_step.is_none() {
                    first_error_step = Some(i);
                }
                scores.push(StepScore {
                    step_index: i,
                    soundness: 0.0,
                    progress: 0.0,
                    bridgeability: 0.0,
                    error_kind: PrmErrorKind::ParseFailure,
                    note: String::from("missing or empty <r> output after <c>"),
                });
            }
        }
    }

    // Final step: consistency with <r> and reference grounding
    let final_idx = scores.len();
    let final_ans = extract_tir_final_answer(&full_text, last_tag_end, last_valid_r);
    let consistent_with_r = match (final_ans.as_deref(), last_valid_r) {
        (Some(fa), Some(lr)) if !fa.is_empty() => check_final_consistent_with_r(fa, lr, budget),
        _ => false,
    };

    let ref_clean = reference.map(|r| strip_answer_wrappers(r).trim()).unwrap_or("");
    let ref_ok = if !ref_clean.is_empty() {
        final_ans
            .as_deref()
            .is_some_and(|fa| check_step_matches_reference(fa, ref_clean, budget))
    } else {
        true
    };

    if !consistent_with_r || !ref_ok {
        let err_kind = if !ref_ok {
            PrmErrorKind::AnswerMismatch
        } else {
            PrmErrorKind::AlgebraicMismatch
        };
        let note = if !ref_ok {
            String::from("final answer does not match reference")
        } else {
            String::from("final answer is inconsistent with CAS <r> result")
        };
        if first_error_step.is_none() {
            first_error_step = Some(final_idx);
        }
        scores.push(StepScore {
            step_index: final_idx,
            soundness: 0.0,
            progress: 0.0,
            bridgeability: 0.0,
            error_kind: err_kind,
            note,
        });
    } else {
        scores.push(StepScore {
            step_index: final_idx,
            soundness: 1.0,
            progress: 1.0,
            bridgeability: 1.0,
            error_kind: PrmErrorKind::None,
            note: String::from("final answer consistent with CAS <r> output"),
        });
    }

    let overall_score = if !ref_clean.is_empty() && !ref_ok {
        // Strict RLVR wrong-final cap (<= 0.02): still gives tiny dense signal for well-formed on-task TIR
        if first_error_step == Some(0) {
            if any_valid_exec {
                0.02
            } else if any_valid_cmd {
                0.01
            } else {
                0.0
            }
        } else if any_valid_exec {
            0.02
        } else if any_valid_cmd {
            0.01
        } else {
            0.0
        }
    } else if first_error_step.is_some() {
        let prefix = first_error_step.unwrap_or(0) as f32;
        (prefix / (scores.len().max(1) as f32)).min(0.15)
    } else {
        let sum: f32 = scores
            .iter()
            .map(|s| 0.7 * s.soundness + 0.2 * s.progress + 0.1 * s.bridgeability)
            .sum();
        sum / (scores.len().max(1) as f32)
    };

    PrmReport {
        step_scores: scores,
        first_error_step,
        overall_score,
    }
}

fn parse_tir_blocks(text: &str) -> (Vec<TirBlock<'_>>, usize) {
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    let mut last_tag_end = 0usize;

    while pos < text.len() {
        let rest = &text[pos..];
        let next_open = rest.find("<c>");
        let next_close = rest.find("</c>");

        if let Some(close_rel) = next_close
            && next_open.is_none_or(|open_rel| close_rel < open_rel)
        {
            let stray_cmd = rest[..close_rel].trim();
            blocks.push(TirBlock {
                cmd: stray_cmd,
                result: None,
                err_code: None,
                malformed: true,
            });
            pos += close_rel + 4;
            last_tag_end = pos;
            continue;
        }

        let Some(open_rel) = next_open else {
            break;
        };
        let cmd_start = pos + open_rel + 3;
        let after_open = &text[cmd_start..];
        let Some(close_rel) = after_open.find("</c>") else {
            blocks.push(TirBlock {
                cmd: after_open,
                result: None,
                err_code: None,
                malformed: true,
            });
            last_tag_end = text.len();
            break;
        };

        // Check nested <c> before closing </c>
        if after_open[..close_rel].contains("<c>") {
            blocks.push(TirBlock {
                cmd: &after_open[..close_rel],
                result: None,
                err_code: None,
                malformed: true,
            });
            pos = cmd_start + close_rel + 4;
            last_tag_end = pos;
            continue;
        }

        let cmd = &after_open[..close_rel];
        let mut cur = cmd_start + close_rel + 4;
        last_tag_end = cur;

        let after_ws_len = text[cur..].len() - text[cur..].trim_start().len();
        let tag_pos = cur + after_ws_len;
        let tail = &text[tag_pos..];

        let mut result = None;
        let mut err_code = None;
        let mut malformed = false;

        if let Some(after_r) = tail.strip_prefix("<r>") {
            if let Some(end_r) = after_r.find("</r>") {
                result = Some(&after_r[..end_r]);
                cur = tag_pos + 3 + end_r + 4;
                last_tag_end = cur;
            } else {
                malformed = true;
                cur = text.len();
                last_tag_end = cur;
            }
        } else if tail.starts_with("<err") {
            if let Some(gt) = tail.find('>')
                && let Some(end_e) = tail[gt + 1..].find("</err>")
            {
                let header = &tail[..gt];
                let code = header
                    .split("code=\"")
                    .nth(1)
                    .and_then(|s| s.split('"').next())
                    .unwrap_or("Error");
                err_code = Some(code);
                cur = tag_pos + gt + 1 + end_e + 6;
                last_tag_end = cur;
            } else {
                malformed = true;
                cur = text.len();
                last_tag_end = cur;
            }
        }

        blocks.push(TirBlock {
            cmd,
            result,
            err_code,
            malformed,
        });
        pos = cur;
    }

    (blocks, last_tag_end)
}

fn validate_tir_cmd(cmd: &str, budget: &mut Budget) -> bool {
    let trimmed = cmd.trim();
    if trimmed.is_empty() || trimmed.ends_with(';') {
        return false;
    }
    if !has_balanced_delims(trimmed) {
        return false;
    }
    let stmts: Vec<&str> = split_top_semicolons(trimmed);
    if stmts.is_empty() {
        return false;
    }
    for stmt in stmts {
        if !validate_tir_stmt(stmt, budget) {
            return false;
        }
    }
    true
}

fn has_balanced_delims(s: &str) -> bool {
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    for ch in s.chars() {
        match ch {
            '(' => p += 1,
            ')' => {
                p -= 1;
                if p < 0 {
                    return false;
                }
            }
            '[' => b += 1,
            ']' => {
                b -= 1;
                if b < 0 {
                    return false;
                }
            }
            '{' => c += 1,
            '}' => {
                c -= 1;
                if c < 0 {
                    return false;
                }
            }
            _ => {}
        }
    }
    p == 0 && b == 0 && c == 0
}

fn split_top_semicolons(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => p += 1,
            ')' => p = p.saturating_sub(1),
            '[' => b += 1,
            ']' => b = b.saturating_sub(1),
            '{' => c += 1,
            '}' => c = c.saturating_sub(1),
            ';' if p == 0 && b == 0 && c == 0 => {
                let seg = s[start..idx].trim();
                if seg.is_empty() {
                    return Vec::new();
                }
                out.push(seg);
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if tail.is_empty() {
        return Vec::new();
    }
    out.push(tail);
    out
}

fn split_top_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => p += 1,
            ')' => p = p.saturating_sub(1),
            '[' => b += 1,
            ']' => b = b.saturating_sub(1),
            '{' => c += 1,
            '}' => c = c.saturating_sub(1),
            ',' if p == 0 && b == 0 && c == 0 => {
                out.push(s[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() || !out.is_empty() {
        out.push(tail);
    }
    out
}

fn strip_balanced_call(s: &str) -> Option<(&str, &str)> {
    let open = s.find('(')?;
    let fn_name = s[..open].trim();
    if fn_name.is_empty() || !fn_name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    let rest = &s[open..];
    let mut depth = 0i32;
    let mut end = None;
    for (idx, ch) in rest.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let close = end?;
    if close + 1 != rest.len() {
        return None;
    }
    Some((fn_name, rest[1..close].trim()))
}

fn has_adjacent_word_prose(s: &str) -> bool {
    let mut prev_pure_alpha = false;
    for tok in s.split_whitespace() {
        let is_pure_alpha = tok.len() >= 2 && tok.bytes().all(|b| b.is_ascii_alphabetic());
        if prev_pure_alpha && is_pure_alpha {
            return true;
        }
        prev_pure_alpha = is_pure_alpha;
    }
    false
}

fn validate_tir_stmt(stmt: &str, budget: &mut Budget) -> bool {
    if let Some((fn_name, inner)) = strip_balanced_call(stmt) {
        if !KNOWN_TIR_FUNCS.contains(&fn_name) || inner.is_empty() {
            return false;
        }
        let args = split_top_commas(inner);
        if args.iter().any(|a| a.is_empty()) {
            return false;
        }
        return match fn_name {
            "balance" | "balance_chem" => args.len() == 1 && inner.contains("->"),
            "convert" | "resistors" => args.len() == 3,
            "add" | "equiv" | "comb" | "perm" | "gcd" | "mod" | "linreg" | "ph_weak"
            | "photoelectric" | "relativity" | "bohr" => args.len() == 2,
            "lorentz" => args.len() == 10,
            "rotation" => args.len() == 4 || args.len() == 5,
            "diff" | "integrate" | "solve" | "solve_complex" | "factor" => {
                args.len() == 1 || args.len() == 2
            }
            "partial_fractions" | "grad" | "hessian" | "critical2d" | "limit" => {
                (2..=4).contains(&args.len())
            }
            "sys2" => (2..=4).contains(&args.len()),
            "ode2" => (5..=6).contains(&args.len()),
            "stats" => !args.is_empty(),
            _ => !args.is_empty(),
        };
    }

    if let Some((lhs, rhs)) = stmt.split_once(":=").or_else(|| stmt.split_once('=')) {
        let lt = lhs.trim();
        let rt = rhs.trim();
        if !lt.is_empty()
            && lt.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && !rt.is_empty()
        {
            return !has_adjacent_word_prose(rt)
                && (strip_balanced_call(rt).is_some_and(|_| validate_tir_stmt(rt, budget))
                    || parse_expr(rt, ParseMode::Lenient, &mut ExprArena::new(), budget).is_ok());
        }
    }

    if has_adjacent_word_prose(stmt) {
        return false;
    }

    if parse_expr(stmt, ParseMode::Lenient, &mut ExprArena::new(), budget).is_ok() {
        return true;
    }

    // Allow compound combinatorics expressions like "comb(18, 2) * comb(24, 2)"
    let mut found_comb_call = false;
    for kw in ["comb(", "perm(", "catalan(", "factorial("] {
        if stmt.contains(kw) {
            found_comb_call = true;
            break;
        }
    }
    found_comb_call && !stmt.contains('?') && !stmt.contains(':')
}

fn is_off_task_tir(prob: &str, blocks: &[TirBlock<'_>]) -> bool {
    let mut all_cmds = String::new();
    for (i, b) in blocks.iter().enumerate() {
        if i > 0 {
            all_cmds.push(' ');
        }
        all_cmds.push_str(b.cmd);
        if let Some(r) = b.result {
            all_cmds.push(' ');
            all_cmds.push_str(r);
        }
    }

    let prob_nums = extract_nontrivial_nums(prob);
    let prob_big_nums: Vec<&String> = prob_nums.iter().filter(|s| s.as_str() != "2").collect();
    let prob_vars = extract_math_vars(prob);
    let prob_funcs = extract_math_funcs(prob);
    let prob_lower = prob.to_ascii_lowercase();

    let cmd_nums = extract_nontrivial_nums(&all_cmds);
    let cmd_vars = extract_math_vars(&all_cmds);
    let cmd_funcs = extract_math_funcs(&all_cmds);
    let cmd_lower = all_cmds.to_ascii_lowercase();

    let nums_overlap = prob_nums.iter().any(|n| cmd_nums.contains(n));
    let big_nums_overlap = prob_big_nums.iter().any(|n| cmd_nums.contains(*n));
    let vars_overlap = prob_vars.iter().any(|v| cmd_vars.contains(v));
    let funcs_overlap = prob_funcs.iter().any(|f| cmd_funcs.contains(f));

    // Check shared chemical / alphanumeric identifier tokens >= 2 chars (e.g. CO2, H2O, C2H5OH, O2, Al)
    let mut prob_has_chem = prob.contains("->");
    let mut shared_chem_or_kw = false;
    for tok in prob.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '^' && c != '-') {
        let tt = tok.trim();
        let has_upper_and_digit_or_plus = tt.len() >= 2
            && tt.bytes().any(|b| b.is_ascii_uppercase())
            && (tt.bytes().any(|b| b.is_ascii_digit()) || prob.contains("->"));
        if has_upper_and_digit_or_plus {
            prob_has_chem = true;
            if all_cmds.contains(tt) {
                shared_chem_or_kw = true;
                break;
            }
        }
    }

    // Domain keyword alignment (e.g. bohr, relativity, photoelectric)
        let domain_kw_overlap = (cmd_lower.contains("bohr(") && (prob_lower.contains("bohr") || prob_lower.contains("hydrogen") || prob_lower.contains("n =")))
        || (cmd_lower.contains("relativity(") && (prob_lower.contains("lorentz") || prob_lower.contains("relativistic") || prob_lower.contains("beta")))
        || (cmd_lower.contains("photoelectric(") && (prob_lower.contains("work function") || prob_lower.contains("photoelectron") || prob_lower.contains("wavelength")))
        || (cmd_lower.contains("smiles(") && prob_lower.contains("smiles"))
        || (cmd_lower.contains("faraday(") && (prob_lower.contains("faraday") || prob_lower.contains("current") || prob_lower.contains("electrolysis")))
        || (cmd_lower.contains("point_group(") && (prob_lower.contains("c2v") || prob_lower.contains("c3v") || prob_lower.contains("d2h") || prob_lower.contains("d3h") || prob_lower.contains("td") || prob_lower.contains("oh") || prob_lower.contains("point group") || prob_lower.contains("reducible")))
        || (cmd_lower.contains("huckel(") && (prob_lower.contains("huckel") || prob_lower.contains("annulene") || prob_lower.contains("polyene") || prob_lower.contains("conjugated")))
        || (cmd_lower.contains("eyring(") && (prob_lower.contains("eyring") || prob_lower.contains("activation")))
        || (cmd_lower.contains("sylow(") && (prob_lower.contains("sylow") || prob_lower.contains("group")))
        || (cmd_lower.contains("euler_lagrange(") && prob_lower.contains("lagrangian"))
        || (cmd_lower.contains("hamiltonian(") && (prob_lower.contains("hamiltonian") || prob_lower.contains("legendre")))
        || (cmd_lower.contains("pde_mode(") && (prob_lower.contains("heat") || prob_lower.contains("wave") || prob_lower.contains("laplace") || prob_lower.contains("pde")));

    if prob_has_chem && !shared_chem_or_kw && !domain_kw_overlap && !big_nums_overlap {
        return true;
    }

    if !prob_big_nums.is_empty() && !big_nums_overlap && !funcs_overlap && !shared_chem_or_kw && !domain_kw_overlap {
        return true;
    }

    if !prob_vars.is_empty() && !vars_overlap && !nums_overlap && !funcs_overlap && !domain_kw_overlap {
        return true;
    }

    if !prob_nums.is_empty() && !nums_overlap && !vars_overlap && !funcs_overlap && !shared_chem_or_kw && !domain_kw_overlap {
        return true;
    }

    false
}

fn extract_tir_final_answer(
    full_text: &str,
    last_tag_end: usize,
    last_valid_r: Option<&str>,
) -> Option<String> {
    if let Some(boxed) = extract_last_boxed(full_text) {
        return Some(boxed);
    }
    let tail = full_text.get(last_tag_end..).unwrap_or("").trim();
    if !tail.is_empty() {
        for prefix in ["Final answer:", "Answer:", "Result:", "final answer:", "answer:", "result:"] {
            if let Some(pos) = tail.rfind(prefix) {
                let cand = tail[pos + prefix.len()..].trim().trim_end_matches('.');
                if !cand.is_empty() {
                    return Some(String::from(strip_answer_wrappers(cand)));
                }
            }
        }
        return Some(String::from(strip_answer_wrappers(tail)));
    }
    last_valid_r.map(|s| String::from(strip_answer_wrappers(s)))
}

fn extract_last_boxed(s: &str) -> Option<String> {
    let idx = s.rfind("\\boxed{")?;
    let after = &s[idx + 7..];
    let mut depth = 1i32;
    for (rel, ch) in after.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(String::from(after[..rel].trim()));
                }
            }
            _ => {}
        }
    }
    None
}

fn check_final_consistent_with_r(final_ans: &str, last_r: &str, budget: &mut Budget) -> bool {
    let fa = strip_answer_wrappers(final_ans).trim();
    let lr = strip_answer_wrappers(last_r).trim();
    if fa.is_empty() || lr.is_empty() {
        return false;
    }
    if eq_ws_collapsed(fa, lr) {
        return true;
    }
    if let Some((_, rhs)) = lr.rsplit_once("-> f=")
        && (eq_ws_collapsed(fa, rhs.trim()) || is_equiv_str(fa, rhs.trim(), budget).equivalent)
    {
        return true;
    }
    if is_equiv_str(fa, lr, budget).equivalent {
        return true;
    }
    if is_equiv_qty_str(fa, lr, QtyTolerance::stem_default(), budget).equivalent {
        return true;
    }
    // Single-var solve set notation: "<v> in {<root>}" or "<v> in {<r1>, <r2>}"
    if let Some(pos) = lr.find(" in {")
        && let Some(inner) = lr[pos + 5..].strip_suffix('}')
        && (is_equiv_str(fa, inner.trim(), budget).equivalent
            || is_equiv_str(fa, &format!("{} = {}", lr[..pos].trim(), inner.trim()), budget).equivalent)
    {
        return true;
    }
    // Scalar <r> followed by unit-tagged final boxed answer (e.g. "<r>570</r>" & "\boxed{570 m}")
    if let Some((fa_val, _)) = fa.rsplit_once(char::is_whitespace)
        && fa_val.bytes().any(|b| b.is_ascii_digit())
        && is_equiv_str(fa_val.trim(), lr, budget).equivalent
    {
        return true;
    }
    // Faraday / labeled output: "<label>=<qty> (...)" (e.g. "m=0.5788 g (0.0104 mol)" vs "0.5788 g")
    let lr_stripped = lr
        .split_once('(')
        .map_or(lr, |(before, _)| before.trim());
    if let Some((_, rhs)) = lr_stripped.split_once('=')
        && !lr_stripped.contains(',')
    {
        let r_val = rhs.trim();
        if is_equiv_str(fa, r_val, budget).equivalent
            || is_equiv_qty_str(fa, r_val, QtyTolerance::stem_default(), budget).equivalent
        {
            return true;
        }
    }

    // Multi-field summary (e.g. relativity / bohr / smiles / stats / linreg): check shared normalized segments
    if lr.contains('=') && (fa.contains('=') || lr.contains('(')) {
        let fa_compact = fa.replace("std_sample=", "std=").replace(' ', "");
        let lr_compact = lr.replace("std_sample=", "std=").replace(' ', "");
        let fa_parts: Vec<&str> = fa_compact
            .split([',', '(', ')'])
            .filter(|p| !p.is_empty())
            .collect();
        let lr_parts: Vec<&str> = lr_compact
            .split([',', '(', ')'])
            .filter(|p| !p.is_empty())
            .collect();
        let all_match = !fa_parts.is_empty()
            && fa_parts.iter().all(|p| {
                if lr_compact.contains(p) {
                    return true;
                }
                if let Some((k, v)) = p.split_once('=') {
                    return lr_parts.iter().any(|lp| {
                        if let Some((lk, lv)) = lp.split_once('=')
                            && lk == k
                        {
                            if let (Some(fv), Some(rv)) = (leading_f64(v), leading_f64(lv)) {
                                let bound = 0.02_f64.max(1e-2 * rv.abs());
                                return (fv - rv).abs() <= bound;
                            }
                            return v == lv;
                        }
                        false
                    });
                }
                false
            });
        if all_match {
            return true;
        }
    }
    false
}

fn leading_f64(s: &str) -> Option<f64> {
    let mut end = 0usize;
    for (idx, b) in s.bytes().enumerate() {
        if b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'+' | b'e' | b'E') {
            end = idx + 1;
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    s[..end].parse::<f64>().ok().filter(|v| v.is_finite())
}
