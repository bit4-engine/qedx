use qedx_chem::balance_reaction;
use qedx_core::{Budget, ExprArena, diff};
use qedx_gen::{
    DifficultyVec, Domain, FailureTelemetry, GenConfig, generate_batch, mine_hard_examples,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::{PrmErrorKind, QtyTolerance, is_equiv_qty_str, is_equiv_str, score_math_steps};
use qedx_wasm::TirSession;

pub fn is_equiv(lhs: &str, rhs: &str) -> bool {
    let mut budget = Budget::default_native();
    is_equiv_str(lhs, rhs, &mut budget).equivalent
}

pub fn is_equiv_qty(
    lhs: &str,
    rhs: &str,
    rel_tol: f64,
    abs_tol: f64,
    check_sig_figs: bool,
) -> bool {
    let mut budget = Budget::default_native();
    let tol = QtyTolerance {
        rel_tol,
        abs_tol,
        check_sig_figs,
    };
    is_equiv_qty_str(lhs, rhs, tol, &mut budget).equivalent
}

pub fn score_prm_json(steps: &[&str]) -> String {
    let mut budget = Budget::default_native();
    let report = score_math_steps(steps, &mut budget);

    let first_err = match report.first_error_step {
        Some(i) => i.to_string(),
        None => String::from("null"),
    };
    let steps_json: Vec<String> = report
        .step_scores
        .iter()
        .map(|s| {
            format!(
                "{{\"step_index\":{},\"soundness\":{:.4},\"progress\":{:.4},\"bridgeability\":{:.4},\"error_kind\":\"{}\",\"note\":\"{}\"}}",
                s.step_index,
                s.soundness,
                s.progress,
                s.bridgeability,
                prm_err_name(s.error_kind),
                json_escape(&s.note)
            )
        })
        .collect();

    format!(
        "{{\"first_error_step\":{},\"overall_score\":{:.4},\"steps\":[{}]}}",
        first_err,
        report.overall_score,
        steps_json.join(",")
    )
}

pub fn balance_reaction_str(rxn: &str) -> Result<String, String> {
    let mut budget = Budget::default_native();
    balance_reaction(rxn, &mut budget)
        .map(|b| b.to_string())
        .map_err(|e| e.to_string())
}

pub fn generate_jsonl(seed: u64, shard_id: u32, count: usize, domain: &str) -> String {
    let dom = parse_domain(domain);
    let cfg = GenConfig {
        seed,
        shard_id,
        count,
        domain: dom,
        difficulty: DifficultyVec::default(),
    };
    let batch = generate_batch(&cfg);
    batch
        .iter()
        .map(|s| s.to_jsonl())
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn mine_hard_jsonl(
    seed: u64,
    shard_id: u32,
    count: usize,
    failed_rules_csv: &str,
    failed_domains_csv: &str,
) -> String {
    let telemetry = FailureTelemetry {
        failed_rules: parse_weighted_csv(failed_rules_csv),
        failed_domains: parse_weighted_csv(failed_domains_csv),
    };
    let cfg = GenConfig {
        seed,
        shard_id,
        count,
        domain: Domain::Mixed,
        difficulty: DifficultyVec::default(),
    };
    let batch = mine_hard_examples(&telemetry, &cfg);
    batch
        .iter()
        .map(|s| s.to_jsonl())
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn tir_exec(cmd: &str) -> String {
    let mut sess = TirSession::new();
    sess.exec(cmd)
}

pub fn diff_str(expr_str: &str, var_name: &str) -> Result<String, String> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(expr_str, ParseMode::Lenient, &mut arena, &mut budget)
        .map_err(|e| e.to_string())?;
    let var = arena.intern_sym(var_name);
    let d = diff(&mut arena, expr, var, &mut budget).map_err(|e| e.to_string())?;
    Ok(format_expr(&arena, d, FormatKind::Plain))
}

fn parse_domain(s: &str) -> Domain {
    match s.trim().to_ascii_lowercase().as_str() {
        "math" => Domain::Math,
        "phys" | "physics" => Domain::Physics,
        "chem" | "chemistry" => Domain::Chemistry,
        _ => Domain::Mixed,
    }
}

fn parse_weighted_csv(csv: &str) -> Vec<(String, u32)> {
    csv.split(',')
        .filter(|item| !item.trim().is_empty())
        .map(|item| {
            let (name, w) = item.split_once(':').unwrap_or((item, "1"));
            let weight = w.trim().parse::<u32>().unwrap_or(1);
            (name.trim().to_string(), weight)
        })
        .collect()
}

fn prm_err_name(k: PrmErrorKind) -> &'static str {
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

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}
