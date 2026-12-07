use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use qedx_core::{Budget, ExprArena, ExprNode, RelOp};
use qedx_parse::{ParseMode, parse_expr};
use qedx_verify::{
    PrmErrorKind, QtyTolerance, is_equiv_qty_str, is_equiv_str, score_chem_reaction_step,
    score_math_steps_grounded,
};
use rayon::prelude::*;

use crate::config::json_escape;

type VerifyOutcome = Result<(String, f64, bool), (String, String)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProseStepsMode {
    Strict,
    #[default]
    Extract,
    Skip,
}

#[derive(Debug, Clone)]
pub struct FilterConfig {
    pub input_path: String,
    pub out_pass: String,
    pub out_reject: Option<String>,
    pub min_prm: f64,
    pub reject_first_error: bool,
    pub max_records: Option<usize>,
    pub prose_steps_mode: ProseStepsMode,
}

#[derive(Debug, Clone)]
pub struct FilterReport {
    pub total_records: u64,
    pub passed_records: u64,
    pub rejected_records: u64,
    pub prose_steps_skipped: u64,
    pub reject_reasons: BTreeMap<String, u64>,
    pub elapsed_secs: f64,
}

enum OutWriter {
    Plain(BufWriter<File>),
    Zstd(zstd::stream::write::Encoder<'static, BufWriter<File>>),
}

impl OutWriter {
    fn open(path: &str) -> io::Result<Self> {
        if let Some(parent) = Path::new(path).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let f = File::create(path)?;
        let bw = BufWriter::with_capacity(128 * 1024, f);
        if path.ends_with(".zst") {
            Ok(Self::Zstd(zstd::stream::write::Encoder::new(bw, 3)?))
        } else {
            Ok(Self::Plain(bw))
        }
    }

    fn write_line(&mut self, line: &str) -> io::Result<()> {
        match self {
            Self::Plain(w) => {
                w.write_all(line.as_bytes())?;
                w.write_all(b"\n")
            }
            Self::Zstd(w) => {
                w.write_all(line.as_bytes())?;
                w.write_all(b"\n")
            }
        }
    }

    fn finish(self) -> io::Result<()> {
        match self {
            Self::Plain(mut w) => w.flush(),
            Self::Zstd(w) => w.finish()?.flush(),
        }
    }
}

/// Layer-B verification & PRM filter gate for external open STEM JSONL(.zst) datasets.
pub fn filter_dataset(cfg: &FilterConfig) -> io::Result<FilterReport> {
    let t0 = Instant::now();
    let f = File::open(&cfg.input_path)?;
    let reader: Box<dyn BufRead> = if cfg.input_path.ends_with(".zst") {
        let dec = zstd::stream::read::Decoder::new(BufReader::with_capacity(128 * 1024, f))?;
        Box::new(BufReader::new(dec))
    } else {
        Box::new(BufReader::with_capacity(128 * 1024, f))
    };

    let mut pass_w = OutWriter::open(&cfg.out_pass)?;
    let mut rej_w = match &cfg.out_reject {
        Some(p) => Some(OutWriter::open(p)?),
        None => None,
    };

    let mut total_records = 0u64;
    let mut passed_records = 0u64;
    let mut rejected_records = 0u64;
    let mut prose_steps_skipped = 0u64;
    let mut reject_reasons: BTreeMap<String, u64> = BTreeMap::new();

    const CHUNK: usize = 2048;
    let mut buf: Vec<String> = Vec::with_capacity(CHUNK);

    let process_chunk = |lines: &[String]| -> Vec<VerifyOutcome> {
        lines
            .par_iter()
            .map(|line| verify_record(line, cfg))
            .collect()
    };

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        buf.push(trimmed.to_string());
        if let Some(limit) = cfg.max_records
            && (total_records as usize) + buf.len() >= limit
        {
            break;
        }
        if buf.len() >= CHUNK {
            let results = process_chunk(&buf);
            for (orig, res) in buf.iter().zip(results) {
                total_records += 1;
                match res {
                    Ok((_, prm_score, prose_skipped)) => {
                        passed_records += 1;
                        if prose_skipped {
                            prose_steps_skipped += 1;
                        }
                        let out = append_json_field(orig, "qedx_prm_score", &format!("{prm_score:.4}"));
                        pass_w.write_line(&out)?;
                    }
                    Err((orig_line, reason)) => {
                        rejected_records += 1;
                        *reject_reasons.entry(reason.clone()).or_insert(0) += 1;
                        if let Some(rw) = rej_w.as_mut() {
                            let out = append_json_field(
                                &orig_line,
                                "reject_reason",
                                &format!("\"{}\"", json_escape(&reason)),
                            );
                            rw.write_line(&out)?;
                        }
                    }
                }
            }
            buf.clear();
        }
    }

    if !buf.is_empty() {
        let results = process_chunk(&buf);
        for (orig, res) in buf.iter().zip(results) {
            total_records += 1;
            match res {
                Ok((_, prm_score, prose_skipped)) => {
                    passed_records += 1;
                    if prose_skipped {
                        prose_steps_skipped += 1;
                    }
                    let out = append_json_field(orig, "qedx_prm_score", &format!("{prm_score:.4}"));
                    pass_w.write_line(&out)?;
                }
                Err((orig_line, reason)) => {
                    rejected_records += 1;
                    *reject_reasons.entry(reason.clone()).or_insert(0) += 1;
                    if let Some(rw) = rej_w.as_mut() {
                        let out = append_json_field(
                            &orig_line,
                            "reject_reason",
                            &format!("\"{}\"", json_escape(&reason)),
                        );
                        rw.write_line(&out)?;
                    }
                }
            }
        }
    }

    pass_w.finish()?;
    if let Some(rw) = rej_w {
        rw.finish()?;
    }

    Ok(FilterReport {
        total_records,
        passed_records,
        rejected_records,
        prose_steps_skipped,
        reject_reasons,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

fn verify_record(line: &str, cfg: &FilterConfig) -> VerifyOutcome {
    let mut budget = Budget::default_native();

    let answer = extract_json_str(line, "final_answer")
        .or_else(|| extract_json_str(line, "answer"));
    let reference = extract_json_str(line, "reference")
        .or_else(|| extract_json_str(line, "ground_truth"));
    let prompt = extract_json_str(line, "prompt");
    let domain = extract_json_str(line, "domain").unwrap_or_default();

    // 1. Answer equivalence gate (when reference is supplied)
    if let (Some(ans), Some(ref_ans)) = (&answer, &reference) {
        let ok = if looks_like_quantity(ans) || looks_like_quantity(ref_ans) {
            is_equiv_qty_str(ans, ref_ans, QtyTolerance::exact(), &mut budget).equivalent
        } else {
            is_equiv_str(ans, ref_ans, &mut budget).equivalent
        };
        if !ok {
            return Err((line.to_string(), String::from("AnswerMismatch")));
        }
    }

    // 2. Chemistry reaction conservation gate
    if (domain.eq_ignore_ascii_case("chemistry") || answer.as_deref().is_some_and(|a| a.contains("->")))
        && let Some(ans) = &answer
        && ans.contains("->")
    {
        let chem_score = score_chem_reaction_step(ans, &mut budget);
        if chem_score.soundness < 1.0 {
            return Err((line.to_string(), String::from("ConservationViolation")));
        }
        return Ok((line.to_string(), f64::from(chem_score.soundness), false));
    }

    // 3. Step-by-step PRM gate (with optional prose/GSM8K/chained math extraction)
    let steps = extract_json_string_array(line, "steps");
    let mut prose_skipped = false;
    if steps.len() >= 2 || (cfg.prose_steps_mode == ProseStepsMode::Extract && !steps.is_empty()) {
        match cfg.prose_steps_mode {
            ProseStepsMode::Skip => {
                prose_skipped = true;
            }
            ProseStepsMode::Strict if steps.len() >= 2 => {
                let step_refs: Vec<&str> = steps.iter().map(String::as_str).collect();
                let rep = score_math_steps_grounded(
                    &step_refs,
                    prompt.as_deref(),
                    reference.as_deref(),
                    &mut budget,
                );
                if cfg.reject_first_error
                    && let Some(err_idx) = rep.first_error_step
                {
                    let err_kind = rep
                        .step_scores
                        .get(err_idx)
                        .map_or("AlgebraicMismatch", |s| prm_err_str(s.error_kind));
                    return Err((line.to_string(), err_kind.to_string()));
                }
                if f64::from(rep.overall_score) < cfg.min_prm {
                    return Err((line.to_string(), String::from("LowPrmScore")));
                }
                return Ok((line.to_string(), f64::from(rep.overall_score), false));
            }
            ProseStepsMode::Strict => {}
            ProseStepsMode::Extract => {
                let mut extracted: Vec<String> = Vec::new();
                for step in &steps {
                    let parts = extract_all_math_from_step(step, &mut budget);
                    for p in parts {
                        if !is_true_if_constant_eq(&p, &mut budget) {
                            return Err((line.to_string(), String::from("AlgebraicMismatch")));
                        }
                        extracted.push(p);
                    }
                }
                if extracted.len() >= 2 {
                    let step_refs: Vec<&str> = extracted.iter().map(String::as_str).collect();
                    let rep = score_math_steps_grounded(
                        &step_refs,
                        prompt.as_deref(),
                        reference.as_deref(),
                        &mut budget,
                    );
                    if cfg.reject_first_error
                        && let Some(err_idx) = rep.first_error_step
                    {
                        let err_kind = rep
                            .step_scores
                            .get(err_idx)
                            .map_or("AlgebraicMismatch", |s| prm_err_str(s.error_kind));
                        return Err((line.to_string(), err_kind.to_string()));
                    }
                    if f64::from(rep.overall_score) < cfg.min_prm {
                        return Err((line.to_string(), String::from("LowPrmScore")));
                    }
                    return Ok((line.to_string(), f64::from(rep.overall_score), false));
                }
                if steps.len() >= 2 {
                    prose_skipped = true;
                }
            }
        }
    }

    // Fallback: if answer exists and passed reference/chemistry gates, accept cleanly.
    if answer.is_none() && (steps.is_empty() || !prose_skipped) {
        return Err((line.to_string(), String::from("MissingAnswerAndSteps")));
    }
    if answer.is_none() {
        return Err((line.to_string(), String::from("MissingAnswerAndSteps")));
    }
    Ok((line.to_string(), 1.0, prose_skipped))
}

fn clean_candidate(s: &str) -> &str {
    let mut t = s.trim();
    t = t.trim_matches('$').trim();
    while let Some(stripped) = t.strip_suffix('.').or_else(|| t.strip_suffix(',')).or_else(|| t.strip_suffix(';')) {
        t = stripped.trim();
    }
    t
}

fn is_known_math_word(w: &str) -> bool {
    matches!(
        w.to_ascii_lowercase().as_str(),
        "sin"
            | "cos"
            | "tan"
            | "cot"
            | "sec"
            | "csc"
            | "asin"
            | "acos"
            | "atan"
            | "sinh"
            | "cosh"
            | "tanh"
            | "sqrt"
            | "abs"
            | "exp"
            | "ln"
            | "log"
            | "pi"
            | "inf"
            | "alpha"
            | "beta"
            | "gamma"
            | "delta"
            | "theta"
            | "lambda"
            | "sigma"
            | "omega"
            | "phi"
            | "psi"
            | "frac"
            | "dfrac"
            | "tfrac"
            | "boxed"
            | "cdot"
            | "times"
            | "left"
            | "right"
            | "mod"
            | "in"
    )
}

fn is_plausible_math_candidate(s: &str, budget: &mut Budget) -> bool {
    let t = clean_candidate(s);
    if t.is_empty() {
        return false;
    }
    let has_signal = t
        .bytes()
        .any(|b| b.is_ascii_digit() || matches!(b, b'=' | b'+' | b'-' | b'*' | b'/' | b'^' | b'<' | b'>' | b'\\' | b'('));
    if !has_signal && t.len() > 1 {
        return false;
    }

    // Reject English prose words that Lenient mode would join as implicit multiplication.
    let mut cur = String::new();
    for ch in t.chars() {
        if ch.is_ascii_alphabetic() {
            cur.push(ch);
        } else {
            if cur.len() >= 2 && !is_known_math_word(&cur) {
                return false;
            }
            cur.clear();
        }
    }
    if cur.len() >= 2 && !is_known_math_word(&cur) {
        return false;
    }

    let mut arena = ExprArena::new();
    parse_expr(t, ParseMode::Lenient, &mut arena, budget).is_ok()
}

fn extract_delimited_spans(s: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    for (open, close) in [("$$", "$$"), ("\\(", "\\)"), ("\\[", "\\]"), ("$", "$")] {
        let mut rest = s;
        while let Some(start) = rest.find(open) {
            let after_open = &rest[start + open.len()..];
            if let Some(end) = after_open.find(close) {
                let inner = after_open[..end].trim();
                if !inner.is_empty() {
                    spans.push(inner);
                }
                rest = &after_open[end + close.len()..];
            } else {
                break;
            }
        }
    }
    spans
}

fn extract_embedded_equation(s: &str) -> Option<&str> {
    let eq_pos = s.rfind('=')?;
    if eq_pos == 0 || eq_pos + 1 >= s.len() {
        return None;
    }
    let bytes = s.as_bytes();
    let is_math_byte = |b: u8| -> bool {
        b.is_ascii_alphanumeric()
            || matches!(
                b,
                b' ' | b'+' | b'-' | b'*' | b'/' | b'^' | b'(' | b')' | b'{' | b'}' | b'.' | b'\\'
            )
    };
    let mut l = eq_pos;
    while l > 0 && is_math_byte(bytes[l - 1]) {
        l -= 1;
    }
    let mut r = eq_pos + 1;
    while r < bytes.len() && is_math_byte(bytes[r]) {
        r += 1;
    }
    // Trim leading English prose words before the math LHS (e.g. "Start with 2*x + 4")
    let raw_slice = &s[l..r];
    if let Some((lhs_raw, rhs_raw)) = raw_slice.split_once('=') {
        let lhs_tokens: Vec<&str> = lhs_raw.split_whitespace().collect();
        let mut keep_from = lhs_tokens.len();
        for (idx, tok) in lhs_tokens.iter().enumerate().rev() {
            let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            if clean.len() >= 2 && clean.chars().all(|c| c.is_ascii_alphabetic()) && !is_known_math_word(clean) {
                break;
            }
            keep_from = idx;
        }
        if keep_from < lhs_tokens.len() {
            let lhs_clean = lhs_tokens[keep_from..].join(" ");
            let rhs_clean = clean_candidate(rhs_raw);
            if !lhs_clean.is_empty() && !rhs_clean.is_empty() {
                let needle = format!("{lhs_clean} = {rhs_clean}");
                let _ = needle;
                // Find the original byte span inside `raw_slice` matching the kept token
                let first_tok = lhs_tokens[keep_from];
                if let Some(tok_off) = lhs_raw.rfind(first_tok) {
                    let start = l + tok_off;
                    return Some(clean_candidate(&s[start..r]));
                }
            }
        }
    }
    None
}

/// Extract one or more mathematical statements from a prose/GSM8K/markdown/chained step.
fn extract_all_math_from_step(raw: &str, budget: &mut Budget) -> Vec<String> {
    let trimmed = strip_markdown_step_prefix(raw);

    // 1. Check for GSM8K calculator annotations `<<expr=val>>`
    let mut gsm8k_found = Vec::new();
    let mut rest = trimmed;
    while let Some(start) = rest.find("<<") {
        let after = &rest[start + 2..];
        if let Some(end) = after.find(">>") {
            let cand = clean_candidate(&after[..end]);
            if is_plausible_math_candidate(cand, budget) {
                gsm8k_found.push(cand.to_string());
            }
            rest = &after[end + 2..];
        } else {
            break;
        }
    }
    if !gsm8k_found.is_empty() {
        return gsm8k_found;
    }

    // 2. Check for single-line chained `=>` derivations (e.g. "2*x + 4 = 10 => 2*x = 6 => x = 3")
    if trimmed.contains("=>") {
        let chained: Vec<String> = trimmed
            .split("=>")
            .filter_map(|seg| extract_math_from_step(seg, budget))
            .collect();
        if chained.len() >= 2 {
            return chained;
        }
    }

    extract_math_from_step(trimmed, budget).into_iter().collect()
}

fn is_true_if_constant_eq(expr_s: &str, budget: &mut Budget) -> bool {
    let mut arena = ExprArena::new();
    let Ok(id) = parse_expr(expr_s, ParseMode::Lenient, &mut arena, budget) else {
        return true;
    };
    if let ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(id).clone()
        && arena.free_vars(lhs).is_empty()
        && arena.free_vars(rhs).is_empty()
    {
        return qedx_core::simplify_identities(&mut arena, id, budget).is_ok_and(|g| {
            matches!(arena.node(g.final_expr), ExprNode::Rat(r) if !r.is_zero())
                || qedx_verify::is_equiv_expr(&mut arena, lhs, rhs, budget).equivalent
        });
    }
    true
}

fn strip_markdown_step_prefix(s: &str) -> &str {
    let mut t = s.trim();
    for bullet in ["- ", "* ", "• "] {
        if let Some(rest) = t.strip_prefix(bullet) {
            t = rest.trim();
        }
    }
    t = t.trim_start_matches('*').trim();
    let lower = t.to_ascii_lowercase();
    if lower.starts_with("step ")
        && let Some(colon) = t.find(':')
        && colon <= 14
    {
        t = t[colon + 1..].trim().trim_start_matches('*').trim();
    } else if let Some(dot) = t.find('.')
        && dot > 0
        && dot <= 3
        && t[..dot].bytes().all(|b| b.is_ascii_digit())
    {
        t = t[dot + 1..].trim();
    }
    t
}

/// Extract a parseable algebraic expression or equation from a prose+math reasoning step.
pub fn extract_math_from_step(raw: &str, budget: &mut Budget) -> Option<String> {
    let raw = strip_markdown_step_prefix(raw);
    let cleaned = clean_candidate(raw);
    if is_plausible_math_candidate(cleaned, budget) {
        return Some(cleaned.to_string());
    }

    for span in extract_delimited_spans(raw).into_iter().rev() {
        let cand = clean_candidate(span);
        if is_plausible_math_candidate(cand, budget) {
            return Some(cand.to_string());
        }
    }

    let lower = raw.to_ascii_lowercase();
    for conn in ["to get", "gives", "yields", "therefore", "thus", "hence", "=>", "->", ":"] {
        if let Some(pos) = lower.rfind(conn) {
            let tail = clean_candidate(&raw[pos + conn.len()..]);
            if is_plausible_math_candidate(tail, budget) {
                return Some(tail.to_string());
            }
        }
    }

    if let Some(eq_cand) = extract_embedded_equation(raw)
        && is_plausible_math_candidate(eq_cand, budget)
    {
        return Some(eq_cand.to_string());
    }

    None
}

fn prm_err_str(k: PrmErrorKind) -> &'static str {
    match k {
        PrmErrorKind::None => "None",
        PrmErrorKind::AlgebraicMismatch => "AlgebraicMismatch",
        PrmErrorKind::UnitMismatch => "UnitMismatch",
        PrmErrorKind::ConservationViolation => "ConservationViolation",
        PrmErrorKind::DomainDropped => "DomainDropped",
        PrmErrorKind::ExtraneousRoot => "ExtraneousRoot",
        PrmErrorKind::ParseFailure => "ParseFailure",
        PrmErrorKind::NoProgress => "NoProgress",
        PrmErrorKind::OffTask => "OffTask",
        PrmErrorKind::AnswerMismatch => "AnswerMismatch",
    }
}

fn looks_like_quantity(s: &str) -> bool {
    let t = s.trim();
    t.split_once(' ').is_some_and(|(num, unit)| {
        !num.is_empty()
            && !unit.is_empty()
            && unit.chars().all(|c| c.is_ascii_alphabetic() || matches!(c, '/' | '*' | '^' | '-' | '0'..='9'))
    })
}

fn append_json_field(obj_line: &str, key: &str, raw_json_val: &str) -> String {
    let trimmed = obj_line.trim();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        let sep = if prefix.trim_end().ends_with('{') { "" } else { "," };
        format!("{prefix}{sep}\"{key}\":{raw_json_val}}}")
    } else {
        obj_line.to_string()
    }
}

fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = line.find(&needle)?;
    let rest = line[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    parse_json_str_body(rest).map(|(s, _)| s)
}

fn extract_json_string_array(line: &str, key: &str) -> Vec<String> {
    let needle = format!("\"{key}\"");
    let Some(pos) = line.find(&needle) else {
        return Vec::new();
    };
    let rest = line[pos + needle.len()..].trim_start();
    let Some(rest) = rest.strip_prefix(':').map(str::trim_start) else {
        return Vec::new();
    };
    let Some(mut cur) = rest.strip_prefix('[') else {
        return Vec::new();
    };
    let mut out = Vec::new();
    loop {
        cur = cur.trim_start();
        if cur.starts_with(']') || cur.is_empty() {
            break;
        }
        if let Some(after_q) = cur.strip_prefix('"') {
            if let Some((item, next_rest)) = parse_json_str_body(after_q) {
                out.push(item);
                cur = next_rest.trim_start();
                if let Some(after_comma) = cur.strip_prefix(',') {
                    cur = after_comma;
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }
    out
}

fn parse_json_str_body(s: &str) -> Option<(String, &str)> {
    let mut out = String::new();
    let mut chars = s.char_indices();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '"' => return Some((out, &s[idx + 1..])),
            '\\' => {
                let (_, esc) = chars.next()?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            }
            c => out.push(c),
        }
    }
    None
}
