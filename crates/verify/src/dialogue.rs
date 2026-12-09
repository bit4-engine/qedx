use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use qedx_core::Budget;

use crate::coach::{check_answer_leak, json_escape};
use crate::equiv::{QtyTolerance, is_equiv_qty_str, is_equiv_str, strip_answer_wrappers};
use crate::prm::score_chem_reaction_step;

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
/// TIR tag hygiene, and symbolic/unit/chemistry equivalence on every answer turn.
pub fn verify_dialogue(
    turns: &[DialogueTurnInput<'_>],
    specs: &[TurnCheckSpec<'_>],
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

    for (idx, (turn, spec)) in turns.iter().zip(specs.iter()).enumerate() {
        let mut reason: Option<&'static str> = None;
        let mut leaked = false;
        let mut tir_blocks = 0usize;

        let role_ok = turn.role.trim().eq_ignore_ascii_case(spec.role.trim());
        let trimmed = turn.content.trim();
        if !role_ok {
            reason = Some("TurnMismatch");
        } else if trimmed.is_empty() {
            reason = Some("FormatError");
        } else if has_thinking_tag(trimmed) {
            reason = Some("ThinkingTagLeak");
        } else if has_repetition_loop(trimmed) {
            reason = Some("RepetitionLoop");
        } else if trimmed.contains("</r>;") || has_empty_boxed(trimmed) {
            reason = Some("FormatError");
        }

        if reason.is_none()
            && spec.role.trim().eq_ignore_ascii_case("assistant")
            && (spec.require_tir || trimmed.contains("<c>") || trimmed.contains("<r>"))
        {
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
            && spec.role.trim().eq_ignore_ascii_case("assistant")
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

fn has_thinking_tag(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("<think>") || lower.contains("</think>")
}

fn has_empty_boxed(s: &str) -> bool {
    s.contains("\\boxed{}") || s.contains("\\boxed{ }")
}

fn has_repetition_loop(s: &str) -> bool {
    let mut prev: Option<&str> = None;
    let mut run = 0usize;
    for tok in s.split(|c: char| c.is_whitespace() || matches!(c, ';' | ',')) {
        let t = tok.trim();
        if t.len() < 2 {
            continue;
        }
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

    is_equiv_qty_str(c, e, QtyTolerance::exact(), budget).equivalent
        || is_equiv_qty_str(c_rhs, e_rhs, QtyTolerance::exact(), budget).equivalent
        || is_equiv_qty_str(c, e, QtyTolerance::stem_default(), budget).equivalent
        || is_equiv_qty_str(c_rhs, e_rhs, QtyTolerance::stem_default(), budget).equivalent
}
