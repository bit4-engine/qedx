use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use qedx_core::Budget;
use qedx_verify::{
    PrmErrorKind, QtyTolerance, is_equiv_qty_str, is_equiv_str, score_chem_reaction_step,
    score_math_steps,
};
use rayon::prelude::*;

use crate::config::json_escape;

#[derive(Debug, Clone)]
pub struct FilterConfig {
    pub input_path: String,
    pub out_pass: String,
    pub out_reject: Option<String>,
    pub min_prm: f64,
    pub reject_first_error: bool,
    pub max_records: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct FilterReport {
    pub total_records: u64,
    pub passed_records: u64,
    pub rejected_records: u64,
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
    let mut reject_reasons: BTreeMap<String, u64> = BTreeMap::new();

    const CHUNK: usize = 2048;
    let mut buf: Vec<String> = Vec::with_capacity(CHUNK);

    let process_chunk = |lines: &[String]| -> Vec<Result<(String, f64), (String, String)>> {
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
                    Ok((_, prm_score)) => {
                        passed_records += 1;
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
                Ok((_, prm_score)) => {
                    passed_records += 1;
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
        reject_reasons,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

fn verify_record(line: &str, cfg: &FilterConfig) -> Result<(String, f64), (String, String)> {
    let mut budget = Budget::default_native();

    let answer = extract_json_str(line, "final_answer")
        .or_else(|| extract_json_str(line, "answer"));
    let reference = extract_json_str(line, "reference")
        .or_else(|| extract_json_str(line, "ground_truth"));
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
        return Ok((line.to_string(), f64::from(chem_score.soundness)));
    }

    // 3. Step-by-step PRM gate
    let steps = extract_json_string_array(line, "steps");
    if steps.len() >= 2 {
        let step_refs: Vec<&str> = steps.iter().map(String::as_str).collect();
        let rep = score_math_steps(&step_refs, &mut budget);
        if cfg.reject_first_error && let Some(err_idx) = rep.first_error_step {
            let err_kind = rep
                .step_scores
                .get(err_idx)
                .map_or("AlgebraicMismatch", |s| prm_err_str(s.error_kind));
            return Err((line.to_string(), err_kind.to_string()));
        }
        if f64::from(rep.overall_score) < cfg.min_prm {
            return Err((line.to_string(), String::from("LowPrmScore")));
        }
        return Ok((line.to_string(), f64::from(rep.overall_score)));
    }

    // If only final_answer exists and matched reference (or neither failed), verify parseability if non-empty
    if answer.is_none() && steps.is_empty() {
        return Err((line.to_string(), String::from("MissingAnswerAndSteps")));
    }
    Ok((line.to_string(), 1.0))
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
