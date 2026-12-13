use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use qedx_core::Budget;
use qedx_verify::{
    PrmErrorKind, QtyTolerance, is_equiv_qty_str, is_equiv_str, score_chem_reaction_step,
    score_math_steps_grounded,
};
pub use qedx_verify::prose::extract_math_from_step;
use qedx_verify::prose::{extract_all_math_from_step, is_true_if_constant_eq};
use rayon::prelude::*;

use crate::config::json_escape;

type VerifyOutcome = Result<(String, f64, bool), (String, String)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProseStepsMode {
    Strict,
    #[default]
    Extract,
    ExtractStrict,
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

#[allow(clippy::too_many_arguments)]
fn flush_chunk(
    buf: &[String],
    cfg: &FilterConfig,
    pass_w: &mut OutWriter,
    rej_w: Option<&mut OutWriter>,
    total_records: &mut u64,
    passed_records: &mut u64,
    rejected_records: &mut u64,
    prose_steps_skipped: &mut u64,
    reject_reasons: &mut BTreeMap<String, u64>,
) -> io::Result<()> {
    let results: Vec<VerifyOutcome> = buf
        .par_iter()
        .map(|line| verify_record(line, cfg))
        .collect();
    let mut rej_writer = rej_w;
    for (orig, res) in buf.iter().zip(results) {
        *total_records += 1;
        match res {
            Ok((_, prm_score, prose_skipped)) => {
                *passed_records += 1;
                if prose_skipped {
                    *prose_steps_skipped += 1;
                }
                let mut out = append_json_field(orig, "qedx_prm_score", &format!("{prm_score:.4}"));
                if prose_skipped {
                    out = append_json_field(&out, "qedx_unverified_prose", "true");
                }
                pass_w.write_line(&out)?;
            }
            Err((orig_line, reason)) => {
                *rejected_records += 1;
                *reject_reasons.entry(reason.clone()).or_insert(0) += 1;
                if let Some(rw) = rej_writer.as_deref_mut() {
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
    Ok(())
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
            flush_chunk(
                &buf,
                cfg,
                &mut pass_w,
                rej_w.as_mut(),
                &mut total_records,
                &mut passed_records,
                &mut rejected_records,
                &mut prose_steps_skipped,
                &mut reject_reasons,
            )?;
            buf.clear();
        }
    }

    if !buf.is_empty() {
        flush_chunk(
            &buf,
            cfg,
            &mut pass_w,
            rej_w.as_mut(),
            &mut total_records,
            &mut passed_records,
            &mut rejected_records,
            &mut prose_steps_skipped,
            &mut reject_reasons,
        )?;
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

    let answer = extract_json_str(line, "final_answer").or_else(|| extract_json_str(line, "answer"));
    let reference =
        extract_json_str(line, "reference").or_else(|| extract_json_str(line, "ground_truth"));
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
    if (domain.eq_ignore_ascii_case("chemistry")
        || answer.as_deref().is_some_and(|a| a.contains("->")))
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
    let use_extract = matches!(
        cfg.prose_steps_mode,
        ProseStepsMode::Extract | ProseStepsMode::ExtractStrict
    );
    if steps.len() >= 2 || (use_extract && !steps.is_empty()) {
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
            ProseStepsMode::Extract | ProseStepsMode::ExtractStrict => {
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
                    if cfg.prose_steps_mode == ProseStepsMode::ExtractStrict {
                        return Err((line.to_string(), String::from("UnverifiedProse")));
                    }
                    prose_skipped = true;
                }
            }
        }
    }

    if answer.is_none() {
        return Err((line.to_string(), String::from("MissingAnswerAndSteps")));
    }
    if prose_skipped {
        // Do NOT award 1.0 to unparseable multi-step prose when `< 2` math steps could be extracted.
        return Ok((line.to_string(), 0.0, true));
    }
    Ok((line.to_string(), 1.0, false))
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
            && unit
                .chars()
                .all(|c| c.is_ascii_alphabetic() || matches!(c, '/' | '*' | '^' | '-' | '0'..='9'))
    })
}

fn append_json_field(obj_line: &str, key: &str, raw_json_val: &str) -> String {
    let trimmed = obj_line.trim();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        let sep = if prefix.trim_end().ends_with('{') {
            ""
        } else {
            ","
        };
        format!("{prefix}{sep}\"{key}\":{raw_json_val}}}")
    } else {
        obj_line.to_string()
    }
}

/// Top-level JSON object value-slice locator that respects string escapes and nesting depth
/// (never matches keys embedded inside string values such as `"prompt"`).
fn find_top_level_json_value<'a>(line: &'a str, target_key: &str) -> Option<&'a str> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if bytes.get(i).copied() != Some(b'{') {
        return None;
    }
    i += 1;

    loop {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'}' {
            return None;
        }
        if bytes[i] != b'"' {
            return None;
        }
        let (key_str, after_key) = parse_json_str_body(&line[i + 1..])?;
        let mut rest = after_key.trim_start();
        rest = rest.strip_prefix(':')?.trim_start();
        if key_str == target_key {
            return Some(rest);
        }
        let val_len = skip_json_value(rest)?;
        let consumed = line.len() - rest.len() + val_len;
        i = consumed;
    }
}

fn skip_json_value(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let first = *bytes.first()?;
    if first == b'"' {
        let (_, after) = parse_json_str_body(&s[1..])?;
        return Some(s.len() - after.len());
    }
    if first == b'{' || first == b'[' {
        let mut depth = 0i32;
        let mut idx = 0usize;
        let mut in_str = false;
        let mut escaped = false;
        while idx < bytes.len() {
            let b = bytes[idx];
            if in_str {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(idx + 1);
                        }
                    }
                    _ => {}
                }
            }
            idx += 1;
        }
        return None;
    }
    // Primitive (number, true, false, null)
    let mut idx = 0usize;
    while idx < bytes.len() && !matches!(bytes[idx], b',' | b'}' | b']') {
        idx += 1;
    }
    if idx > 0 { Some(idx) } else { None }
}

fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let rest = find_top_level_json_value(line, key)?;
    let after_q = rest.strip_prefix('"')?;
    parse_json_str_body(after_q).map(|(s, _)| s)
}

fn extract_json_string_array(line: &str, key: &str) -> Vec<String> {
    let Some(rest) = find_top_level_json_value(line, key) else {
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
