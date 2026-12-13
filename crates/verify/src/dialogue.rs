use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use qedx_core::{Budget, ExprArena, ExprNode, RelOp};
use qedx_parse::{ParseMode, parse_expr};
use qedx_units::lookup_unit;

use crate::coach::{check_answer_leak, json_escape};
use crate::equiv::{QtyTolerance, is_equiv_qty_str, is_equiv_str, strip_answer_wrappers};
use crate::prm::{
    PrmErrorKind, TirExecutor, check_final_consistent_with_r, is_off_task_tir_for_dialogue,
    score_chem_reaction_step, score_prose_equation_chain,
};
use crate::prose::{
    check_user_invariants_preserved, extract_all_math_from_step, is_known_math_word,
    is_true_if_constant_eq,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnKind {
    Problem,
    Solve,
    Followup,
    SocraticHint,
    StudentRetry,
    Confirm,
}

impl TurnKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Problem => "problem",
            Self::Solve => "solve",
            Self::Followup => "followup",
            Self::SocraticHint => "socratic_hint",
            Self::StudentRetry => "student_retry",
            Self::Confirm => "confirm",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "problem" => Some(Self::Problem),
            "solve" => Some(Self::Solve),
            "followup" => Some(Self::Followup),
            "socratic_hint" | "socratic" | "hint" => Some(Self::SocraticHint),
            "student_retry" | "retry" => Some(Self::StudentRetry),
            "confirm" => Some(Self::Confirm),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DialogueTurnInput<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

#[derive(Debug, Clone)]
pub struct TurnCheckSpec<'a> {
    pub role: &'a str,
    pub kind: TurnKind,
    pub expected_answer: Option<&'a str>,
    pub expected_unit: Option<&'a str>,
    pub require_tir: bool,
    pub forbidden_leaks: &'a [&'a str],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnVerifyResult {
    pub turn_index: usize,
    pub passed: bool,
    pub reject_reason: Option<&'static str>,
    pub answer_leaked: bool,
    pub tir_blocks: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialogueVerifyReport {
    pub verified: bool,
    pub reject_reason: Option<&'static str>,
    pub failed_turn: Option<usize>,
    pub answer_leaked: bool,
    pub tir_blocks_total: usize,
    pub turns: Vec<TurnVerifyResult>,
}

impl DialogueVerifyReport {
    pub fn to_json(&self) -> String {
        let rr = match self.reject_reason {
            Some(r) => format!("\"{}\"", json_escape(r)),
            None => String::from("null"),
        };
        let ft = match self.failed_turn {
            Some(i) => i.to_string(),
            None => String::from("null"),
        };
        let turns_json: Vec<String> = self
            .turns
            .iter()
            .map(|t| {
                let trr = match t.reject_reason {
                    Some(r) => format!("\"{}\"", json_escape(r)),
                    None => String::from("null"),
                };
                format!(
                    "{{\"turn_index\":{},\"passed\":{},\"reject_reason\":{},\"answer_leaked\":{},\"tir_blocks\":{}}}",
                    t.turn_index, t.passed, trr, t.answer_leaked, t.tir_blocks
                )
            })
            .collect();

        format!(
            "{{\"verified\":{},\"reject_reason\":{},\"failed_turn\":{},\"answer_leaked\":{},\"tir_blocks_total\":{},\"turns\":[{}]}}",
            self.verified,
            rr,
            ft,
            self.answer_leaked,
            self.tir_blocks_total,
            turns_json.join(",")
        )
    }
}

/// Verify an entire multi-turn STEM dialogue against its ground-truth `TurnCheckSpec`s.
/// Checks role/turn integrity, zero `<think>` / repetition loops, Socratic `answer_leaked == false`,
/// TIR tag hygiene, assistant math prose soundness, and symbolic/unit/chemistry equivalence.
pub fn verify_dialogue(
    turns: &[DialogueTurnInput<'_>],
    specs: &[TurnCheckSpec<'_>],
    budget: &mut Budget,
) -> DialogueVerifyReport {
    verify_dialogue_with_tir(turns, specs, None, None, budget)
}

/// Full dialogue verifier with optional `source_turns` (for checking verbalized user-turn invariant
/// preservation) and live `TirExecutor` (executing every `<c>...</c>` sequentially and checking
/// problem grounding + final-answer derivation from `<r>`).
pub fn verify_dialogue_with_tir(
    turns: &[DialogueTurnInput<'_>],
    specs: &[TurnCheckSpec<'_>],
    source_turns: Option<&[&str]>,
    mut tir_exec: Option<&mut dyn TirExecutor>,
    budget: &mut Budget,
) -> DialogueVerifyReport {
    if turns.len() < 2 || turns.len() != specs.len() {
        return DialogueVerifyReport {
            verified: false,
            reject_reason: Some("TurnMismatch"),
            failed_turn: Some(0),
            answer_leaked: false,
            tir_blocks_total: 0,
            turns: Vec::new(),
        };
    }

    let mut turn_results = Vec::with_capacity(turns.len());
    let mut first_fail: Option<(usize, &'static str)> = None;
    let mut any_leak = false;
    let mut tir_blocks_total = 0usize;
    let mut cumulative_user_ctx = String::new();
    let mut last_user_turn = String::new();
    let mut prior_tir_cmds = String::new();

    for (idx, (turn, spec)) in turns.iter().zip(specs.iter()).enumerate() {
        let mut reason: Option<&'static str> = None;
        let mut leaked = false;
        let mut tir_blocks = 0usize;

        let role_ok = turn.role.trim().eq_ignore_ascii_case(spec.role.trim());
        let trimmed = turn.content.trim();
        let is_user = spec.role.trim().eq_ignore_ascii_case("user");
        let is_asst = spec.role.trim().eq_ignore_ascii_case("assistant");

        if is_user && !trimmed.is_empty() {
            last_user_turn = trimmed.to_string();
            if !cumulative_user_ctx.is_empty() {
                cumulative_user_ctx.push('\n');
            }
            cumulative_user_ctx.push_str(trimmed);
        }

        if !role_ok {
            reason = Some("TurnMismatch");
        } else if trimmed.is_empty() {
            reason = Some("FormatError");
        } else if has_thinking_tag(trimmed) {
            reason = Some("ThinkingTagLeak");
        } else if has_repetition_loop(trimmed) {
            reason = Some("RepetitionLoop");
        } else if trimmed.contains("</r>;") || has_empty_boxed(trimmed) || has_unclosed_boxed(trimmed)
        {
            reason = Some("FormatError");
        } else if is_user
            && let Some(srcs) = source_turns
            && srcs.len() == turns.len()
            && !check_user_invariants_preserved(srcs[idx], trimmed)
        {
            reason = Some("DriftPrompt");
        }

        // TIR tag hygiene + stray `<c>`/`<r>` ban when `require_tir == false`
        let has_any_tir_tag =
            trimmed.contains("<c>") || trimmed.contains("</c>") || trimmed.contains("<r>") || trimmed.contains("</r>") || trimmed.contains("<err");
        if reason.is_none() && is_asst && !spec.require_tir && has_any_tir_tag {
            reason = Some("BadTir");
        }

        if reason.is_none() && is_asst && (spec.require_tir || has_any_tir_tag) {
            match count_valid_tir_blocks(trimmed) {
                Some(n) => {
                    tir_blocks = n;
                    if spec.require_tir && n == 0 {
                        reason = Some("BadTir");
                    }
                }
                None => {
                    reason = Some("BadTir");
                }
            }
        }
        tir_blocks_total += tir_blocks;

        // Live sequential TirSession execution + problem grounding + answer derivation check
        if reason.is_none()
            && is_asst
            && tir_blocks > 0
            && let Some(exec) = tir_exec.as_deref_mut()
            && let Some(pairs) = extract_tir_pairs(trimmed)
        {
            let mut full_ground_ctx = cumulative_user_ctx.clone();
            if !prior_tir_cmds.is_empty() {
                full_ground_ctx.push('\n');
                full_ground_ctx.push_str(&prior_tir_cmds);
            }
            if !full_ground_ctx.trim().is_empty()
                && !uses_prior_tir_binding(&prior_tir_cmds, &pairs)
                && is_off_task_tir_for_dialogue(&full_ground_ctx, &last_user_turn, trimmed)
            {
                reason = Some("BadTir");
            }
            let mut actual_rs: Vec<String> = Vec::with_capacity(pairs.len());
            if reason.is_none() {
                for (cmd, claimed_r) in &pairs {
                    let live = exec.exec_tir(cmd);
                    let live_ok = live
                        .strip_prefix("<r>")
                        .and_then(|s| s.strip_suffix("</r>"))
                        .is_some_and(|actual| {
                            actual_rs.push(actual.trim().to_string());
                            compact_eq_check(actual, claimed_r)
                                || is_equiv_str(actual, claimed_r, budget).equivalent
                                || ((actual.contains('.') || claimed_r.contains('.') || actual.contains(' ') || claimed_r.contains(' '))
                                    && is_equiv_qty_str(
                                        actual,
                                        claimed_r,
                                        QtyTolerance::stem_default(),
                                        budget,
                                    )
                                    .equivalent)
                        });
                    if !live_ok {
                        reason = Some("BadTir");
                        break;
                    }
                    if !prior_tir_cmds.is_empty() {
                        prior_tir_cmds.push('\n');
                    }
                    prior_tir_cmds.push_str(cmd);
                }
            }
            // Final candidate answer on Solve/Confirm turns must match/derive from at least one live `<r>`
            if reason.is_none()
                && spec.kind != TurnKind::SocraticHint
                && spec.expected_answer.is_some()
                && let Some(cand) = extract_candidate_answer(trimmed)
            {
                let derived_from_r = actual_rs.iter().any(|rv| {
                    check_final_consistent_with_r(cand, rv, budget)
                        || answers_match(cand, rv, spec.expected_unit, budget)
                });
                if !derived_from_r {
                    reason = Some("BadTir");
                }
            }
        }

        if reason.is_none() && spec.kind == TurnKind::SocraticHint {
            for &leak in spec.forbidden_leaks {
                if !leak.trim().is_empty() && check_answer_leak(trimmed, leak, budget) {
                    leaked = true;
                    reason = Some("LeakedHint");
                    break;
                }
            }
            if !leaked
                && let Some(exp) = spec.expected_answer
                && !exp.trim().is_empty()
                && check_answer_leak(trimmed, exp, budget)
            {
                leaked = true;
                reason = Some("LeakedHint");
            }
        }

        if reason.is_none()
            && is_asst
            && spec.kind != TurnKind::SocraticHint
            && let Some(expected) = spec.expected_answer
        {
            if let Some(cand) = extract_candidate_answer(trimmed) {
                if !answers_match(cand, expected, spec.expected_unit, budget) {
                    reason = Some("DriftAnswer");
                }
            } else {
                reason = Some("DriftAnswer");
            }
        }

        // Assistant intermediate prose math sanity check (false constant equalities or contradictory steps)
        if reason.is_none()
            && is_asst
            && spec.kind != TurnKind::SocraticHint
            && !verify_assistant_prose_steps(trimmed, budget)
        {
            reason = Some("DriftStep");
        }

        if let Some(r) = reason
            && first_fail.is_none()
        {
            first_fail = Some((idx, r));
        }
        if leaked {
            any_leak = true;
        }

        turn_results.push(TurnVerifyResult {
            turn_index: idx,
            passed: reason.is_none(),
            reject_reason: reason,
            answer_leaked: leaked,
            tir_blocks,
        });
    }

    DialogueVerifyReport {
        verified: first_fail.is_none(),
        reject_reason: first_fail.map(|(_, r)| r),
        failed_turn: first_fail.map(|(i, _)| i),
        answer_leaked: any_leak,
        tir_blocks_total,
        turns: turn_results,
    }
}

fn uses_prior_tir_binding(prior_tir_cmds: &str, pairs: &[(String, String)]) -> bool {
    if prior_tir_cmds.trim().is_empty() {
        return false;
    }
    let mut bound_names: Vec<&str> = Vec::new();
    for seg in prior_tir_cmds.split(['\n', ';']) {
        let st = seg.trim();
        let Some((lhs, _)) = st.split_once(":=").or_else(|| st.split_once('=')) else {
            continue;
        };
        let lt = lhs.trim();
        let valid_ident = !lt.is_empty()
            && lt
                .bytes()
                .enumerate()
                .all(|(i, b)| (b.is_ascii_alphabetic() || b == b'_') || (i > 0 && b.is_ascii_digit()));
        if valid_ident {
            bound_names.push(lt);
        }
    }
    if bound_names.is_empty() {
        return false;
    }
    pairs.iter().any(|(cmd, _)| {
        bound_names.iter().any(|name| {
            cmd.match_indices(name).any(|(idx, _)| {
                let left_ok = idx == 0
                    || !(cmd.as_bytes()[idx - 1].is_ascii_alphanumeric()
                        || cmd.as_bytes()[idx - 1] == b'_');
                let end = idx + name.len();
                let right_ok = end == cmd.len()
                    || !(cmd.as_bytes()[end].is_ascii_alphanumeric() || cmd.as_bytes()[end] == b'_');
                left_ok && right_ok
            })
        })
    })
}

pub fn verify_assistant_prose_steps(text: &str, budget: &mut Budget) -> bool {
    let mut filtered_lines: Vec<&str> = Vec::new();
    for line in text.lines() {
        let lt = line.trim();
        if lt.is_empty()
            || lt.starts_with("<c>")
            || lt.starts_with("<r>")
            || lt.starts_with("\\boxed{")
        {
            continue;
        }
        // Strip inline `<c>...</c><r>...</r>` if on same line
        if lt.contains("<c>") && lt.contains("</r>") {
            continue;
        }
        filtered_lines.push(lt);
    }
    if filtered_lines.is_empty() {
        return true;
    }

    let prose_lines = filtered_lines.join("\n");
    let mut all_chains: Vec<Vec<String>> = Vec::new();
    let mut pure_eq_steps: Vec<String> = Vec::new();
    for lt in filtered_lines {
        if is_branch_or_section_header(lt) && !pure_eq_steps.is_empty() {
            all_chains.push(core::mem::take(&mut pure_eq_steps));
        }
        let extracted = extract_all_math_from_step(lt, budget);
        for stmt in &extracted {
            if !is_true_if_constant_eq(stmt, budget) {
                return false;
            }
            if let Some((lhs, rhs)) = stmt.split_once('=')
                && !stmt.contains("==")
                && !stmt.contains("!=")
                && !stmt.contains("<=")
                && !stmt.contains(">=")
            {
            let lhs_u = split_simple_num_unit(lhs.trim(), budget);
            let rhs_u = split_simple_num_unit(rhs.trim(), budget);
            match (lhs_u, rhs_u) {
                (Some(_), Some(_)) => {
                    if !is_equiv_qty_str(lhs.trim(), rhs.trim(), QtyTolerance::stem_default(), budget)
                        .equivalent
                    {
                        return false;
                    }
                    continue;
                }
                (None, Some((rhs_num, _))) if is_closed_const_expr(lhs.trim(), budget) => {
                    let eq_s = format!("{} = {}", lhs.trim(), rhs_num);
                    if is_equiv_str(lhs.trim(), rhs_num, budget).equivalent
                        || is_true_if_constant_eq(&eq_s, budget)
                    {
                        continue;
                    }
                    return false;
                }
                (Some((lhs_num, _)), None) if is_closed_const_expr(rhs.trim(), budget) => {
                    let eq_s = format!("{} = {}", lhs_num, rhs.trim());
                    if is_equiv_str(lhs_num, rhs.trim(), budget).equivalent
                        || is_true_if_constant_eq(&eq_s, budget)
                    {
                        continue;
                    }
                    return false;
                }
                _ => {}
            }
            let mut tmp_arena = ExprArena::new();
            if !has_user_func_call(lhs) && !has_user_func_call(rhs) {
                if let Some(expanded_roots) = expand_comma_roots_to_or(stmt, budget) {
                    push_eq_with_branch_split(&mut all_chains, &mut pure_eq_steps, expanded_roots, lt, budget);
                } else if let Ok(eq_id) = parse_expr(stmt, ParseMode::Lenient, &mut tmp_arena, budget)
                    && matches!(tmp_arena.node(eq_id), ExprNode::Rel(RelOp::Eq, _, _))
                    && !tmp_arena.free_vars(eq_id).is_empty()
                {
                    push_eq_with_branch_split(&mut all_chains, &mut pure_eq_steps, stmt.clone(), lt, budget);
                }
            }
        }
        }
    }

    if !pure_eq_steps.is_empty() {
        all_chains.push(pure_eq_steps);
    }
    for chain in all_chains {
        if !verify_eq_chain(&chain, &prose_lines, budget) {
            return false;
        }
    }
    true
}

fn is_branch_or_section_header(line: &str) -> bool {
    let trimmed = line
        .trim_start_matches(['-', '*', '•', '#', ' '])
        .to_ascii_lowercase();
    const PREFIXES: [&str; 14] = [
        "branch ",
        "branch:",
        "case ",
        "case:",
        "subcase ",
        "subcase:",
        "method ",
        "method:",
        "path ",
        "path:",
        "check ",
        "check:",
        "verify ",
        "verify:",
    ];
    PREFIXES.iter().any(|p| trimmed.starts_with(p))
}

fn is_root_assignment_step(stmt: &str, budget: &mut Budget) -> bool {
    if single_var_const_assignment(stmt, budget).is_some() {
        return true;
    }
    if stmt.contains(" or ") {
        return stmt
            .split(" or ")
            .all(|part| single_var_const_assignment(part.trim(), budget).is_some());
    }
    false
}

fn stmt_var_names(stmt: &str, budget: &mut Budget) -> Vec<String> {
    let mut arena = ExprArena::new();
    let Ok(id) = parse_expr(stmt, ParseMode::Lenient, &mut arena, budget) else {
        return Vec::new();
    };
    let mut vars: Vec<String> = arena
        .free_vars(id)
        .into_iter()
        .map(|s| arena.sym_name(s).to_string())
        .collect();
    vars.sort();
    vars.dedup();
    vars
}

fn is_inline_def_followed_by_target(prev: &str, cur_line: &str, cur_vars: &[String], budget: &mut Budget) -> bool {
    let Some((lhs, _)) = prev.split_once('=') else {
        return false;
    };
    let lhs_t = lhs.trim();
    if lhs_t.is_empty()
        || !lhs_t
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '\''))
    {
        return false;
    }
    cur_line.matches('=').count() >= 2
        && !cur_vars.iter().any(|v| v == lhs_t)
        && {
            let mut a = ExprArena::new();
            parse_expr(lhs_t, ParseMode::Lenient, &mut a, budget)
                .is_ok_and(|id| matches!(a.node(id), ExprNode::Var(_)))
        }
}

fn push_eq_with_branch_split(
    all_chains: &mut Vec<Vec<String>>,
    cur: &mut Vec<String>,
    eq_str: String,
    cur_line: &str,
    budget: &mut Budget,
) {
    let cur_vars = stmt_var_names(&eq_str, budget);
    if let Some(prev) = cur.last().cloned() {
        if is_inline_def_followed_by_target(&prev, cur_line, &cur_vars, budget) {
            cur.pop();
        } else {
            let prev_vars = stmt_var_names(&prev, budget);
            let var_set_changed =
                !prev_vars.is_empty() && !cur_vars.is_empty() && prev_vars != cur_vars;
            let after_root =
                is_root_assignment_step(&prev, budget) && !is_root_assignment_step(&eq_str, budget);
            if after_root || var_set_changed {
                all_chains.push(core::mem::take(cur));
            }
        }
    }
    cur.push(eq_str);
}

fn verify_eq_chain(chain: &[String], prose_lines: &str, budget: &mut Budget) -> bool {
    let coalesced = coalesce_same_var_root_assignments(chain, budget);
    let eq_refs: Vec<&str> = coalesced.iter().map(String::as_str).collect();
    if eq_refs.len() >= 2 {
        let rep = score_prose_equation_chain(&eq_refs, budget);
        if let Some(err_idx) = rep.first_error_step
            && let Some(sc) = rep.step_scores.get(err_idx)
        {
            let lower_prose = prose_lines.to_ascii_lowercase();
            let has_explicit_domain_prune = prose_lines.contains("> 0")
                || prose_lines.contains(">= 0")
                || prose_lines.contains("< 0")
                || lower_prose.contains("positive")
                || lower_prose.contains("domain requires");
            let fail = match sc.error_kind {
                PrmErrorKind::AlgebraicMismatch | PrmErrorKind::ExtraneousRoot => true,
                PrmErrorKind::DomainDropped => !has_explicit_domain_prune,
                _ => false,
            };
            if fail {
                return false;
            }
        }
    }
    true
}

fn single_var_const_assignment(stmt: &str, budget: &mut Budget) -> Option<(String, String)> {
    let mut arena = ExprArena::new();
    let id = parse_expr(stmt, ParseMode::Lenient, &mut arena, budget).ok()?;
    if let ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(id).clone()
        && let ExprNode::Var(sym) = arena.node(lhs).clone()
        && arena.free_vars(rhs).is_empty()
    {
        let (_, rhs_raw) = stmt.split_once('=')?;
        return Some((arena.sym_name(sym).to_string(), rhs_raw.trim().to_string()));
    }
    None
}

fn coalesce_same_var_root_assignments(eqs: &[String], budget: &mut Budget) -> Vec<String> {
    let mut out = Vec::with_capacity(eqs.len());
    let mut i = 0usize;
    while i < eqs.len() {
        if let Some((var_name, rhs0)) = single_var_const_assignment(&eqs[i], budget) {
            let mut joined = alloc::vec![format!("{var_name} = {rhs0}")];
            let mut j = i + 1;
            while j < eqs.len() {
                if let Some((vn, rj)) = single_var_const_assignment(&eqs[j], budget)
                    && vn == var_name
                {
                    let entry = format!("{vn} = {rj}");
                    if !joined.contains(&entry) {
                        joined.push(entry);
                    }
                    j += 1;
                } else {
                    break;
                }
            }
            if joined.len() >= 2 {
                out.push(joined.join(" or "));
            } else {
                out.push(eqs[i].clone());
            }
            i = j;
        } else {
            out.push(eqs[i].clone());
            i += 1;
        }
    }
    out
}

fn expand_comma_roots_to_or(stmt: &str, budget: &mut Budget) -> Option<String> {
    let (lhs, rhs) = stmt.split_once('=')?;
    let lt = lhs.trim();
    if lt.is_empty() || lt.len() > 3 || !lt.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    if stmt.contains(" or ") {
        return Some(stmt.to_string());
    }
    if !rhs.contains(',') {
        return None;
    }
    let items: Vec<&str> = rhs.split(',').map(str::trim).collect();
    if items.len() < 2 {
        return None;
    }
    for it in &items {
        let mut a = ExprArena::new();
        if parse_expr(it, ParseMode::Lenient, &mut a, budget).is_err() {
            return None;
        }
    }
    let parts: Vec<String> = items.iter().map(|it| format!("{lt} = {it}")).collect();
    Some(parts.join(" or "))
}

fn has_user_func_call(s: &str) -> bool {
    let bytes = s.as_bytes();
    for i in 1..bytes.len() {
        if bytes[i] == b'(' && (bytes[i - 1].is_ascii_alphabetic() || bytes[i - 1] == b'\'') {
            let mut start = i;
            while start > 0
                && (bytes[start - 1].is_ascii_alphanumeric()
                    || matches!(bytes[start - 1], b'_' | b'\''))
            {
                start -= 1;
            }
            let ident = &s[start..i];
            let alpha_only: String = ident.chars().filter(|c| c.is_ascii_alphabetic()).collect();
            if !alpha_only.is_empty() && !is_known_math_word(&alpha_only) {
                return true;
            }
        }
    }
    false
}

fn is_closed_const_expr(s: &str, budget: &mut Budget) -> bool {
    let mut arena = ExprArena::new();
    parse_expr(s, ParseMode::Lenient, &mut arena, budget)
        .is_ok_and(|id| arena.free_vars(id).is_empty())
}

fn split_simple_num_unit<'a>(s: &'a str, budget: &mut Budget) -> Option<(&'a str, &'a str)> {
    let (num_s, unit_s) = s.rsplit_once(' ')?;
    let num_t = num_s.trim();
    let unit_t = unit_s.trim();
    if num_t.is_empty()
        || unit_t.is_empty()
        || num_t.contains(' ')
        || !num_t.bytes().any(|b| b.is_ascii_digit())
        || !num_t
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'/' | b'-' | b'+'))
        || !unit_t.bytes().any(|b| b.is_ascii_alphabetic())
    {
        return None;
    }
    if lookup_unit(unit_t, budget).is_ok() {
        Some((num_t, unit_t))
    } else {
        None
    }
}

fn has_thinking_tag(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("<think>") || lower.contains("</think>")
}

fn has_empty_boxed(s: &str) -> bool {
    s.contains("\\boxed{}") || s.contains("\\boxed{ }")
}

fn has_unclosed_boxed(s: &str) -> bool {
    s.contains("\\boxed{") && extract_last_boxed(s).is_none()
}

fn has_repetition_loop(s: &str) -> bool {
    let mut prev: Option<&str> = None;
    let mut run = 0usize;
    let mut words: Vec<String> = Vec::new();
    for tok in s.split(|c: char| c.is_whitespace() || matches!(c, ';' | ',')) {
        let t = tok.trim();
        if t.len() < 2 {
            continue;
        }
        words.push(t.to_ascii_lowercase());
        if prev == Some(t) {
            run += 1;
            if run >= 6 {
                return true;
            }
        } else {
            prev = Some(t);
            run = 1;
        }
    }
    // Also detect >= 4 consecutive identical 2-word or 3-word phrases
    for n in [2usize, 3] {
        if words.len() >= n * 4 {
            let mut i = 0usize;
            while i + n * 4 <= words.len() {
                let pat = &words[i..i + n];
                let mut repeats = 1usize;
                let mut j = i + n;
                while j + n <= words.len() && &words[j..j + n] == pat {
                    repeats += 1;
                    j += n;
                    if repeats >= 4 {
                        return true;
                    }
                }
                i += 1;
            }
        }
    }
    false
}

/// Validate `<c>...</c><r>...</r>` pairs inside `s` and return the count of valid pairs.
pub fn count_valid_tir_blocks(s: &str) -> Option<usize> {
    extract_tir_pairs(s).map(|v| v.len())
}

/// Extract ordered `(cmd, result)` pairs from `<c>...</c><r>...</r>` blocks.
pub fn extract_tir_pairs(s: &str) -> Option<Vec<(String, String)>> {
    let mut pairs = Vec::new();
    let mut rest = s;
    while let Some(c_start) = rest.find("<c>") {
        let after_c = &rest[c_start + 3..];
        let c_end = after_c.find("</c>")?;
        let cmd = after_c[..c_end].trim();
        if cmd.is_empty() || cmd.contains("<c>") {
            return None;
        }
        let after_c_close = after_c[c_end + 4..].trim_start();
        let r_after = after_c_close.strip_prefix("<r>")?;
        let r_end = r_after.find("</r>")?;
        let r_val = r_after[..r_end].trim();
        if r_val.is_empty() || r_val.contains("<err") {
            return None;
        }
        pairs.push((cmd.to_string(), r_val.to_string()));
        rest = &r_after[r_end + 4..];
    }
    if rest.contains("</c>") || rest.contains("<r>") || rest.contains("</r>") || rest.contains("<err") {
        return None;
    }
    Some(pairs)
}

fn extract_last_boxed(s: &str) -> Option<&str> {
    let idx = s.rfind("\\boxed{")?;
    let inner_start = idx + "\\boxed{".len();
    let bytes = s.as_bytes();
    let mut depth = 1usize;
    let mut i = inner_start;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(s[inner_start..i].trim());
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn extract_last_r_tag(s: &str) -> Option<&str> {
    let end = s.rfind("</r>")?;
    let prefix = &s[..end];
    let start = prefix.rfind("<r>")? + 3;
    if start <= end {
        Some(prefix[start..].trim())
    } else {
        None
    }
}

pub(crate) fn extract_candidate_answer(text: &str) -> Option<&str> {
    if let Some(boxed) = extract_last_boxed(text)
        && !boxed.is_empty()
    {
        return Some(boxed);
    }
    if let Some(r_tag) = extract_last_r_tag(text)
        && !r_tag.is_empty()
    {
        return Some(r_tag);
    }
    let last_line = text
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())?;
    Some(last_line)
}

fn chem_reaction_species(rxn: &str) -> Option<(Vec<String>, Vec<String>)> {
    let (lhs, rhs) = rxn.split_once("->")?;
    let parse_side = |side: &str| -> Vec<String> {
        let mut out = Vec::new();
        for term in side.split(" + ").map(str::trim).filter(|t| !t.is_empty()) {
            // Strip optional leading numeric stoichiometry coefficient like "2 H2O" -> "H2O"
            let species = term
                .split_once(' ')
                .and_then(|(coef, sp)| {
                    if coef.chars().all(|c| c.is_ascii_digit() || c == '/') {
                        Some(sp.trim())
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| term.trim_start_matches(|c: char| c.is_ascii_digit()));
            let mut clean = String::with_capacity(species.len());
            for ch in species.chars() {
                if !ch.is_whitespace() {
                    clean.push(ch);
                }
            }
            out.push(clean);
        }
        out.sort();
        out
    };
    Some((parse_side(lhs), parse_side(rhs)))
}

fn strip_leading_var_eq(s: &str) -> Option<&str> {
    let (lhs, rhs) = s.rsplit_once('=')?;
    let lhs_t = lhs.trim();
    if lhs_t.is_empty() || rhs.trim().is_empty() {
        return None;
    }
    if lhs_t
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '(' | ')' | ',' | ' '))
    {
        Some(rhs.trim())
    } else {
        None
    }
}

fn compact_eq_check(a: &str, b: &str) -> bool {
    let norm = |s: &str| -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            if !ch.is_whitespace() {
                out.push(ch.to_ascii_lowercase());
            }
        }
        out
    };
    norm(a) == norm(b)
}

fn answers_match(
    cand: &str,
    expected: &str,
    expected_unit: Option<&str>,
    budget: &mut Budget,
) -> bool {
    let c = strip_answer_wrappers(cand).trim();
    let e = strip_answer_wrappers(expected).trim();
    if c.is_empty() || e.is_empty() {
        return false;
    }
    if compact_eq_check(c, e) {
        return true;
    }

    // Chemistry reaction conservation + species check
    if e.contains("->") {
        if !c.contains("->") {
            return false;
        }
        let sc = score_chem_reaction_step(c, budget);
        if sc.soundness < 0.99 {
            return false;
        }
        return match (chem_reaction_species(c), chem_reaction_species(e)) {
            (Some((cl, cr)), Some((el, er))) => cl == el && cr == er,
            _ => false,
        };
    }

    // Strip `var = ...` on RHS if one side is an assignment ("v = 10 m/s" vs "10 m/s")
    let c_rhs = strip_leading_var_eq(c).unwrap_or(c);
    let e_rhs = strip_leading_var_eq(e).unwrap_or(e);
    if compact_eq_check(c_rhs, e_rhs) {
        return true;
    }

    if let Some(unit) = expected_unit
        && !unit.trim().is_empty()
    {
        let u = unit.trim();
        let ref_qty = if e_rhs.ends_with(u) {
            e_rhs.to_string()
        } else {
            format!("{e_rhs} {u}")
        };
        if is_equiv_qty_str(c, &ref_qty, QtyTolerance::exact(), budget).equivalent
            || is_equiv_qty_str(c_rhs, &ref_qty, QtyTolerance::exact(), budget).equivalent
            || is_equiv_qty_str(c, &ref_qty, QtyTolerance::stem_default(), budget).equivalent
            || is_equiv_qty_str(c_rhs, &ref_qty, QtyTolerance::stem_default(), budget).equivalent
        {
            return true;
        }
    }

    if is_equiv_str(c, e, budget).equivalent || is_equiv_str(c_rhs, e_rhs, budget).equivalent {
        return true;
    }

    let exact_ok = is_equiv_qty_str(c, e, QtyTolerance::exact(), budget).equivalent
        || is_equiv_qty_str(c_rhs, e_rhs, QtyTolerance::exact(), budget).equivalent;
    if exact_ok {
        return true;
    }

    // Never allow `stem_default()` (1e-3) float tolerance on exact rational / symbolic targets without units!
    let expected_has_float_or_unit = e.contains('.')
        || (e.contains('e') && e.bytes().any(|b| b.is_ascii_digit()))
        || e.trim().contains(' ');
    if expected_has_float_or_unit
        && !e.contains("->")
        && (is_equiv_qty_str(c, e, QtyTolerance::stem_default(), budget).equivalent
            || is_equiv_qty_str(c_rhs, e_rhs, QtyTolerance::stem_default(), budget).equivalent)
    {
        return true;
    }

    false
}
