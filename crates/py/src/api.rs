use qedx_chem::balance_reaction;
use qedx_core::{
    Budget, EquationSolution, ExprArena, ExprNode, LimitPoint, LimitValue, QuadMethod, RelOp,
    diff, eval_expr_ball, gradient, integrate, limit, linear_regression, solve_equation, summarize,
};
use qedx_tcb::{check_antiderivative_str, check_derivative_str, check_poly_identity_str};
use qedx_gen::{
    Compression, CurriculumProfile, DialogueGenConfig, DialogueLevel, DifficultyVec, Domain,
    FailureTelemetry, FilterConfig, GenConfig, OutputFormat, ProseStepsMode, StreamGenConfig,
    TraceMode, filter_dataset, generate_batch, generate_batch_for_families, generate_batch_with,
    generate_dialogues, generate_didactic_batch, generate_drill_for_families, generate_level_exam,
    generate_level_exam_multiturn, generate_stream, mine_hard_examples,
    mine_hard_examples_for_families, mine_hard_examples_with, normalized_math_signature,
    prompt_fingerprint,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::{
    CoachInput, DialogueTurnInput, EquivMode, PrmErrorKind, PrmReport, QtyTolerance,
    TirExecutor, TurnCheckSpec, TurnKind, diagnose_and_coach, is_equiv_qty_str, is_equiv_str,
    is_equiv_str_with_options, score_math_steps_grounded_with_tir, score_proof_chain_tcb,
    verify_dialogue_with_tir,
};
use qedx_wasm::TirSession;

struct LiveTirAdapter(TirSession);

impl TirExecutor for LiveTirAdapter {
    fn exec_tir(&mut self, cmd: &str) -> String {
        self.0.exec(cmd)
    }
}

pub fn is_equiv(lhs: &str, rhs: &str) -> bool {
    let mut budget = Budget::default_native();
    is_equiv_str(lhs, rhs, &mut budget).equivalent
}

pub fn is_equiv_seeded(lhs: &str, rhs: &str, seed: u64) -> bool {
    let mut budget = Budget::default_native();
    is_equiv_str_with_options(lhs, rhs, EquivMode::StrictDomain, seed, &mut budget).equivalent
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

fn format_prm_report_json(report: &PrmReport) -> String {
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

pub fn score_prm_json(steps: &[&str]) -> String {
    let mut budget = Budget::default_native();
    let mut adapter = LiveTirAdapter(TirSession::new());
    let report = score_math_steps_grounded_with_tir(steps, None, None, Some(&mut adapter), &mut budget);
    format_prm_report_json(&report)
}

pub fn score_prm_grounded_json(
    steps: &[&str],
    problem: Option<&str>,
    reference: Option<&str>,
) -> String {
    let mut budget = Budget::default_native();
    let mut adapter = LiveTirAdapter(TirSession::new());
    let report =
        score_math_steps_grounded_with_tir(steps, problem, reference, Some(&mut adapter), &mut budget);
    format_prm_report_json(&report)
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

pub fn generate_jsonl_with(
    seed: u64,
    shard_id: u32,
    count: usize,
    domain: &str,
    curriculum: &str,
    trace_mode: &str,
) -> String {
    let dom = parse_domain(domain);
    let tmode = parse_trace_mode(trace_mode);
    let prof = parse_curriculum(curriculum);
    let cfg = GenConfig {
        seed,
        shard_id,
        count,
        domain: dom,
        difficulty: DifficultyVec {
            depth: match prof {
                CurriculumProfile::Easy => 1,
                CurriculumProfile::Pretrain | CurriculumProfile::Balanced => 2,
                CurriculumProfile::Hard => 4,
                CurriculumProfile::Grad => 7,
            },
            include_tir: tmode != TraceMode::PureCoT,
            ..DifficultyVec::default()
        },
    };
    let batch = generate_batch_with(&cfg, tmode, prof);
    batch
        .iter()
        .map(|s| s.to_jsonl())
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn generate_jsonl_filtered(
    seed: u64,
    shard_id: u32,
    count: usize,
    domain: &str,
    curriculum: &str,
    trace_mode: &str,
    families_csv: &str,
) -> String {
    let dom = parse_domain(domain);
    let tmode = parse_trace_mode(trace_mode);
    let prof = parse_curriculum(curriculum);
    let fams = parse_csv_list(families_csv);
    let cfg = GenConfig {
        seed,
        shard_id,
        count,
        domain: dom,
        difficulty: DifficultyVec {
            depth: match prof {
                CurriculumProfile::Easy => 1,
                CurriculumProfile::Pretrain | CurriculumProfile::Balanced => 2,
                CurriculumProfile::Hard => 4,
                CurriculumProfile::Grad => 7,
            },
            include_tir: tmode != TraceMode::PureCoT,
            ..DifficultyVec::default()
        },
    };
    let batch = generate_batch_for_families(&cfg, tmode, prof, &fams);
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

pub fn mine_hard_jsonl_with(
    seed: u64,
    shard_id: u32,
    count: usize,
    failed_rules_csv: &str,
    failed_domains_csv: &str,
    curriculum: &str,
    trace_mode: &str,
) -> String {
    let telemetry = FailureTelemetry {
        failed_rules: parse_weighted_csv(failed_rules_csv),
        failed_domains: parse_weighted_csv(failed_domains_csv),
    };
    let prof = parse_curriculum(curriculum);
    let tmode = parse_trace_mode(trace_mode);
    let cfg = GenConfig {
        seed,
        shard_id,
        count,
        domain: Domain::Mixed,
        difficulty: DifficultyVec {
            depth: match prof {
                CurriculumProfile::Easy => 1,
                CurriculumProfile::Pretrain | CurriculumProfile::Balanced => 2,
                CurriculumProfile::Hard => 4,
                CurriculumProfile::Grad => 7,
            },
            include_tir: tmode != TraceMode::PureCoT,
            ..DifficultyVec::default()
        },
    };
    let batch = mine_hard_examples_with(&telemetry, &cfg, tmode, prof);
    batch
        .iter()
        .map(|s| s.to_jsonl())
        .collect::<Vec<_>>()
        .join("\n")
}

#[allow(clippy::too_many_arguments)]
pub fn mine_hard_jsonl_filtered(
    seed: u64,
    shard_id: u32,
    count: usize,
    failed_rules_csv: &str,
    failed_domains_csv: &str,
    curriculum: &str,
    trace_mode: &str,
    families_csv: &str,
) -> String {
    let telemetry = FailureTelemetry {
        failed_rules: parse_weighted_csv(failed_rules_csv),
        failed_domains: parse_weighted_csv(failed_domains_csv),
    };
    let prof = parse_curriculum(curriculum);
    let tmode = parse_trace_mode(trace_mode);
    let fams = parse_csv_list(families_csv);
    let cfg = GenConfig {
        seed,
        shard_id,
        count,
        domain: Domain::Mixed,
        difficulty: DifficultyVec {
            depth: match prof {
                CurriculumProfile::Easy => 1,
                CurriculumProfile::Pretrain | CurriculumProfile::Balanced => 2,
                CurriculumProfile::Hard => 4,
                CurriculumProfile::Grad => 7,
            },
            include_tir: tmode != TraceMode::PureCoT,
            ..DifficultyVec::default()
        },
    };
    let batch = mine_hard_examples_for_families(&telemetry, &cfg, tmode, prof, &fams);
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

pub fn grad_str(expr_str: &str, vars_csv: &str) -> Result<String, String> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(expr_str, ParseMode::Lenient, &mut arena, &mut budget)
        .map_err(|e| e.to_string())?;
    let syms: Vec<_> = vars_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| arena.intern_sym(s))
        .collect();
    if syms.is_empty() {
        return Err(String::from("vars_csv must contain at least one variable"));
    }
    let parts = gradient(&mut arena, expr, &syms, &mut budget).map_err(|e| e.to_string())?;
    let rendered: Vec<String> = parts
        .iter()
        .map(|&p| format_expr(&arena, p, FormatKind::Plain))
        .collect();
    Ok(format!("[{}]", rendered.join(", ")))
}

#[allow(clippy::too_many_arguments)]
pub fn generate_stream_json(
    out_dir: &str,
    seed: u64,
    start_shard_id: u32,
    target_tokens: u64,
    shard_tokens: u64,
    domain: &str,
    format: &str,
    trace_mode: &str,
    curriculum: &str,
    compress: &str,
) -> Result<String, String> {
    let fmt = match format.trim().to_ascii_lowercase().as_str() {
        "chatml" => OutputFormat::ChatMl,
        "jsonl" => OutputFormat::Jsonl,
        _ => OutputFormat::Textbook,
    };
    let tmode = parse_trace_mode(trace_mode);
    let prof = parse_curriculum(curriculum);
    let comp = match compress.trim().to_ascii_lowercase().as_str() {
        "none" => Compression::None,
        _ => Compression::Zstd,
    };
    let cfg = StreamGenConfig {
        out_dir: out_dir.to_string(),
        seed,
        start_shard_id,
        target_tokens,
        shard_tokens,
        chunk_size: 16_384,
        domain: parse_domain(domain),
        format: fmt,
        trace_mode: tmode,
        curriculum: prof,
        compression: comp,
        max_samples: None,
    };
    let m = generate_stream(&cfg).map_err(|e| e.to_string())?;
    let shards: Vec<String> = m.shards.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
    Ok(format!(
        "{{\"out_dir\":\"{}\",\"total_samples\":{},\"total_approx_tokens\":{},\"elapsed_secs\":{:.3},\"tokens_per_sec\":{:.1},\"dedup_rejects\":{},\"quota_rejects\":{},\"shards\":[{}]}}",
        json_escape(&m.out_dir),
        m.total_samples,
        m.total_approx_tokens,
        m.elapsed_secs,
        m.tokens_per_sec,
        m.dedup_rejects,
        m.quota_rejects,
        shards.join(","),
    ))
}

pub fn filter_dataset_json(
    input_path: &str,
    out_pass: &str,
    out_reject: Option<&str>,
    min_prm: f64,
    reject_first_error: bool,
    prose_steps_mode: &str,
    max_records: Option<usize>,
) -> Result<String, String> {
    let pmode = match prose_steps_mode.trim().to_ascii_lowercase().as_str() {
        "strict" => ProseStepsMode::Strict,
        "extract-strict" | "extract_strict" => ProseStepsMode::ExtractStrict,
        "skip" => ProseStepsMode::Skip,
        _ => ProseStepsMode::Extract,
    };
    let cfg = FilterConfig {
        input_path: input_path.to_string(),
        out_pass: out_pass.to_string(),
        out_reject: out_reject.filter(|s| !s.is_empty()).map(str::to_string),
        min_prm,
        reject_first_error,
        max_records,
        prose_steps_mode: pmode,
    };
    let rep = filter_dataset(&cfg).map_err(|e| e.to_string())?;
    let reasons: Vec<String> = rep
        .reject_reasons
        .iter()
        .map(|(k, v)| format!("\"{}\":{v}", json_escape(k)))
        .collect();
    Ok(format!(
        "{{\"total_records\":{},\"passed_records\":{},\"rejected_records\":{},\"prose_steps_skipped\":{},\"elapsed_secs\":{:.3},\"reject_reasons\":{{{}}}}}",
        rep.total_records,
        rep.passed_records,
        rep.rejected_records,
        rep.prose_steps_skipped,
        rep.elapsed_secs,
        reasons.join(","),
    ))
}

pub fn solve_str(eq_str: &str, var_name: &str) -> Result<String, String> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let parsed = parse_expr(eq_str, ParseMode::Lenient, &mut arena, &mut budget)
        .map_err(|e| e.to_string())?;
    let var = arena.intern_sym(var_name);
    let (lhs, rhs) = match arena.node(parsed).clone() {
        ExprNode::Rel(RelOp::Eq, l, r) => (l, r),
        _ => (parsed, arena.int(0, &mut budget).map_err(|e| e.to_string())?),
    };
    let res = solve_equation(&mut arena, lhs, rhs, var, QuadMethod::QuadraticFormula, &mut budget)
        .map_err(|e| e.to_string())?;
    match res.solution {
        EquationSolution::AllReals => Ok(String::from("AllReals")),
        EquationSolution::NoRealSolution => Ok(String::from("NoRealSolution")),
        EquationSolution::Roots(rs) => {
            let items: Vec<String> = rs
                .iter()
                .map(|&r| format_expr(&arena, r, FormatKind::Plain))
                .collect();
            Ok(items.join(", "))
        }
    }
}

pub fn integrate_str(expr_str: &str, var_name: &str) -> Result<String, String> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(expr_str, ParseMode::Lenient, &mut arena, &mut budget)
        .map_err(|e| e.to_string())?;
    let var = arena.intern_sym(var_name);
    let res = integrate(&mut arena, expr, var, &mut budget).map_err(|e| e.to_string())?;
    Ok(format_expr(&arena, res.antiderivative, FormatKind::Plain))
}

pub fn limit_str(expr_str: &str, var_name: &str, pt_str: &str) -> Result<String, String> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(expr_str, ParseMode::Lenient, &mut arena, &mut budget)
        .map_err(|e| e.to_string())?;
    let var = arena.intern_sym(var_name);
    let pt_trim = pt_str.trim();
    let pt = match pt_trim {
        "inf" | "+inf" | "oo" => LimitPoint::PosInf,
        "-inf" | "-oo" => LimitPoint::NegInf,
        s if s.ends_with('+') => {
            let c = s.strip_suffix('+').unwrap_or(s).trim();
            let r = qedx_wasm::tir::parse_rat_or_decimal(c, &mut budget).map_err(|e| e.to_string())?;
            LimitPoint::FromRight(r)
        }
        s if s.ends_with('-') => {
            let c = s.strip_suffix('-').unwrap_or(s).trim();
            let r = qedx_wasm::tir::parse_rat_or_decimal(c, &mut budget).map_err(|e| e.to_string())?;
            LimitPoint::FromLeft(r)
        }
        s => LimitPoint::Finite(
            qedx_wasm::tir::parse_rat_or_decimal(s, &mut budget).map_err(|e| e.to_string())?,
        ),
    };
    match limit(&mut arena, expr, var, pt, &mut budget).map_err(|e| e.to_string())? {
        LimitValue::Finite(id) => Ok(format_expr(&arena, id, FormatKind::Plain)),
        LimitValue::PosInf => Ok(String::from("+inf")),
        LimitValue::NegInf => Ok(String::from("-inf")),
        LimitValue::DoesNotExist => Ok(String::from("DNE")),
        LimitValue::Indeterminate => Ok(String::from("indeterminate")),
    }
}

pub fn stats_json(values_csv: &str) -> String {
    let toks: Vec<&str> = values_csv
        .split([',', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let mut vals = Vec::with_capacity(toks.len());
    for t in toks {
        let Ok(v) = t.parse::<f64>() else {
            return format!("{{\"error\":\"invalid float '{t}'\"}}");
        };
        vals.push(v);
    }
    match summarize(&vals) {
        Ok(s) => format!(
            "{{\"count\":{},\"mean\":{},\"median\":{},\"q1\":{},\"q3\":{},\"min\":{},\"max\":{},\"variance_pop\":{},\"variance_sample\":{},\"std_pop\":{},\"std_sample\":{}}}",
            s.count,
            s.mean,
            s.median,
            s.q1,
            s.q3,
            s.min,
            s.max,
            s.variance_pop,
            s.variance_sample,
            s.std_pop,
            s.std_sample
        ),
        Err(e) => format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string())),
    }
}

pub fn linreg_json(xs_csv: &str, ys_csv: &str) -> String {
    let parse_vec = |csv: &str| -> Result<Vec<f64>, String> {
        csv.split([',', ';'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|t| t.parse::<f64>().map_err(|_| format!("invalid float '{t}'")))
            .collect()
    };
    let (xs, ys) = match (parse_vec(xs_csv), parse_vec(ys_csv)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return format!("{{\"error\":\"{}\"}}", json_escape(&e)),
    };
    match linear_regression(&xs, &ys) {
        Ok(lr) => format!(
            "{{\"slope\":{},\"intercept\":{},\"r\":{},\"r_squared\":{},\"rmse\":{}}}",
            lr.slope, lr.intercept, lr.r, lr.r_squared, lr.rmse
        ),
        Err(e) => format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string())),
    }
}

pub fn matrix_op_json(op: &str, matrix_a: &str, extra_b: &str) -> String {
    qedx_wasm::matrix_api::matrix_op_json(op, matrix_a, extra_b)
}

pub fn diagnose_and_coach_json(
    problem: &str,
    reference: &str,
    model_answer: &str,
    steps: &[&str],
    family: &str,
    domain: &str,
) -> String {
    let mut budget = Budget::default_native();
    let fam_opt = if family.trim().is_empty() {
        None
    } else {
        Some(family.trim())
    };
    let dom_opt = if domain.trim().is_empty() {
        None
    } else {
        Some(domain.trim())
    };
    let report = diagnose_and_coach(
        &CoachInput {
            problem_prompt: problem,
            reference_answer: reference,
            model_answer,
            steps,
            family: fam_opt,
            domain: dom_opt,
        },
        &mut budget,
    );
    report.to_json()
}

pub fn generate_drill_jsonl(
    family_or_rule: &str,
    difficulty_tier: u8,
    count: usize,
    seed: u64,
    exclude_fps_csv: &str,
) -> String {
    generate_drill_jsonl_filtered(
        family_or_rule,
        difficulty_tier,
        count,
        seed,
        exclude_fps_csv,
        "",
    )
}

fn parse_u64_csv(csv: &str) -> Vec<u64> {
    let mut out = Vec::new();
    for tok in csv
        .split([',', ';', ' '])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            if let Ok(v) = u64::from_str_radix(hex, 16) {
                out.push(v);
            }
        } else if let Ok(v) = tok.parse::<u64>() {
            out.push(v);
        }
    }
    out
}

pub fn generate_drill_jsonl_filtered(
    family_or_rule: &str,
    difficulty_tier: u8,
    count: usize,
    seed: u64,
    exclude_fps_csv: &str,
    families_csv: &str,
) -> String {
    let exclude = parse_u64_csv(exclude_fps_csv);
    let fams = parse_csv_list(families_csv);
    let samples = generate_drill_for_families(
        family_or_rule,
        difficulty_tier,
        count,
        seed,
        &exclude,
        &fams,
    );
    samples
        .iter()
        .map(|s| s.to_jsonl())
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn prompt_fingerprint_u64(prompt: &str) -> u64 {
    prompt_fingerprint(prompt)
}

pub fn normalized_math_signature_u64(prompt: &str) -> u64 {
    normalized_math_signature(prompt)
}

fn parse_csv_list(csv: &str) -> Vec<String> {
    csv.split([',', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect()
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

fn parse_trace_mode(s: &str) -> TraceMode {
    match s.trim().to_ascii_lowercase().as_str() {
        "tir" => TraceMode::Tir,
        "mixed" => TraceMode::Mixed,
        _ => TraceMode::PureCoT,
    }
}

pub fn tcb_check_poly_eq(lhs: &str, rhs: &str) -> bool {
    check_poly_identity_str(lhs, rhs).is_ok()
}

pub fn tcb_check_deriv(expr: &str, var: &str, claimed: &str) -> bool {
    check_derivative_str(expr, var, claimed).is_ok()
}

pub fn tcb_check_antideriv(integrand: &str, var: &str, claimed: &str) -> bool {
    check_antiderivative_str(integrand, var, claimed).is_ok()
}

pub fn score_proof_chain_tcb_json(steps: &[&str]) -> String {
    let rep = score_proof_chain_tcb(steps);
    format!(
        "{{\"steps_checked\":{},\"steps_verified\":{},\"soundness\":{},\"any_tampered\":{},\"summary\":\"{}\"}}",
        rep.steps_checked,
        rep.steps_verified,
        rep.soundness,
        rep.any_tampered,
        json_escape(&rep.summary)
    )
}

pub fn eval_ball_json(expr_s: &str) -> String {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = match parse_expr(expr_s, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&format!("{err}"))),
    };
    match eval_expr_ball(&arena, expr, &[], &mut budget) {
        Ok(b) => format!(
            "{{\"ok\":true,\"mid\":{:?},\"rad\":{:?},\"lo\":{:?},\"hi\":{:?},\"contains_zero\":{}}}",
            b.mid,
            b.rad,
            b.lo(),
            b.hi(),
            b.contains_zero()
        ),
        Err(err) => format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&format!("{err}"))),
    }
}

pub fn parse_curriculum(s: &str) -> CurriculumProfile {
    match s.trim().to_ascii_lowercase().as_str() {
        "easy" => CurriculumProfile::Easy,
        "pretrain" => CurriculumProfile::Pretrain,
        "hard" => CurriculumProfile::Hard,
        "grad" | "graduate" => CurriculumProfile::Grad,
        _ => CurriculumProfile::Balanced,
    }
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
        PrmErrorKind::OffTask => "OffTask",
        PrmErrorKind::AnswerMismatch => "AnswerMismatch",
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

pub fn generate_dialogues_jsonl(
    level_str: &str,
    count: usize,
    seed: u64,
    trace_mode_str: &str,
    include_replay: bool,
    families_csv: &str,
) -> String {
    let level = DialogueLevel::parse_str(level_str).unwrap_or(DialogueLevel::L0);
    let trace_mode = parse_trace_mode(trace_mode_str);
    let families = parse_csv_list(families_csv);
    let cfg = DialogueGenConfig {
        level,
        count,
        seed,
        trace_mode,
        include_replay,
        families,
    };
    generate_dialogues(&cfg)
        .iter()
        .map(|d| d.to_jsonl())
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn generate_level_exam_jsonl(
    level_str: &str,
    count: usize,
    eval_seed: u64,
    trace_mode_str: &str,
    exclude_fps_csv: &str,
) -> String {
    let level = DialogueLevel::parse_str(level_str).unwrap_or(DialogueLevel::L0);
    let trace_mode = parse_trace_mode(trace_mode_str);
    let exclude = parse_u64_csv(exclude_fps_csv);
    generate_level_exam(level, count, eval_seed, trace_mode, &exclude)
        .iter()
        .map(|s| s.to_jsonl())
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn generate_level_exam_multiturn_jsonl(
    level_str: &str,
    count: usize,
    eval_seed: u64,
    _trace_mode_str: &str,
    exclude_fps_csv: &str,
) -> String {
    let level = DialogueLevel::parse_str(level_str).unwrap_or(DialogueLevel::L0);
    let exclude = parse_u64_csv(exclude_fps_csv);
    generate_level_exam_multiturn(level, count, eval_seed, &exclude)
        .iter()
        .map(|d| d.to_jsonl())
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn generate_didactic_jsonl(count: usize, seed: u64, families_csv: &str) -> String {
    let families = parse_csv_list(families_csv);
    let cfg = qedx_gen::DidacticConfig {
        seed,
        count,
        families,
        check_prm: true,
    };
    generate_didactic_batch(&cfg)
        .iter()
        .map(|d| d.to_jsonl())
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(Debug, Clone)]
enum MiniJson {
    Null,
    Bool(bool),
    Str(String),
    Arr(Vec<MiniJson>),
    Obj(Vec<(String, MiniJson)>),
}

impl MiniJson {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[MiniJson]> {
        match self {
            Self::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&MiniJson> {
        match self {
            Self::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

struct JsonCursor<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> JsonCursor<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.s.get(self.i).copied()
    }

    fn parse_value(&mut self) -> Result<MiniJson, ()> {
        let ch = self.peek().ok_or(())?;
        match ch {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(MiniJson::Str(self.parse_str()?)),
            b't' if self.s[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(MiniJson::Bool(true))
            }
            b'f' if self.s[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(MiniJson::Bool(false))
            }
            b'n' if self.s[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(MiniJson::Null)
            }
            b'-' | b'0'..=b'9' => {
                let start = self.i;
                while self.i < self.s.len()
                    && (self.s[self.i].is_ascii_digit()
                        || matches!(self.s[self.i], b'-' | b'+' | b'.' | b'e' | b'E'))
                {
                    self.i += 1;
                }
                let raw = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| ())?;
                Ok(MiniJson::Str(raw.to_string()))
            }
            _ => Err(()),
        }
    }

    fn parse_str(&mut self) -> Result<String, ()> {
        self.skip_ws();
        if self.s.get(self.i).copied() != Some(b'"') {
            return Err(());
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.s.len() {
            let b = self.s[self.i];
            if b == b'"' {
                self.i += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.i += 1;
                let esc = *self.s.get(self.i).ok_or(())?;
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = self.s.get(self.i..self.i + 4).ok_or(())?;
                        let hs = std::str::from_utf8(hex).map_err(|_| ())?;
                        let code = u32::from_str_radix(hs, 16).map_err(|_| ())?;
                        if let Some(c) = char::from_u32(code) {
                            out.push(c);
                        }
                        self.i += 4;
                    }
                    other => out.push(other as char),
                }
            } else {
                let rest = std::str::from_utf8(&self.s[self.i..]).map_err(|_| ())?;
                let ch = rest.chars().next().ok_or(())?;
                out.push(ch);
                self.i += ch.len_utf8();
            }
        }
        Err(())
    }

    fn parse_arr(&mut self) -> Result<MiniJson, ()> {
        self.skip_ws();
        if self.s.get(self.i).copied() != Some(b'[') {
            return Err(());
        }
        self.i += 1;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(MiniJson::Arr(out));
        }
        loop {
            out.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(MiniJson::Arr(out));
                }
                _ => return Err(()),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<MiniJson, ()> {
        self.skip_ws();
        if self.s.get(self.i).copied() != Some(b'{') {
            return Err(());
        }
        self.i += 1;
        let mut out = Vec::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(MiniJson::Obj(out));
        }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(());
            }
            self.i += 1;
            let v = self.parse_value()?;
            out.push((k, v));
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(MiniJson::Obj(out));
                }
                _ => return Err(()),
            }
        }
    }
}

pub fn verify_dialogue_json(payload_json: &str) -> String {
    let mut cur = JsonCursor {
        s: payload_json.as_bytes(),
        i: 0,
    };
    let Ok(root) = cur.parse_value() else {
        return String::from("{\"verified\":false,\"reject_reason\":\"InvalidJson\",\"failed_turn\":0,\"answer_leaked\":false,\"tir_blocks_total\":0,\"turns\":[]}");
    };
    let Some(msg_arr) = root.get("messages").and_then(MiniJson::as_arr) else {
        return String::from("{\"verified\":false,\"reject_reason\":\"MissingMessages\",\"failed_turn\":0,\"answer_leaked\":false,\"tir_blocks_total\":0,\"turns\":[]}");
    };
    let Some(spec_arr) = root
        .get("turn_specs")
        .or_else(|| root.get("specs"))
        .and_then(MiniJson::as_arr)
    else {
        return String::from("{\"verified\":false,\"reject_reason\":\"MissingTurnSpecs\",\"failed_turn\":0,\"answer_leaked\":false,\"tir_blocks_total\":0,\"turns\":[]}");
    };

    let mut msg_owned: Vec<(String, String)> = Vec::with_capacity(msg_arr.len());
    for item in msg_arr {
        let role = item
            .get("role")
            .and_then(MiniJson::as_str)
            .unwrap_or("")
            .to_string();
        let content = item
            .get("content")
            .and_then(MiniJson::as_str)
            .unwrap_or("")
            .to_string();
        msg_owned.push((role, content));
    }

    struct OwnedSpec {
        role: String,
        kind: TurnKind,
        expected_answer: Option<String>,
        expected_unit: Option<String>,
        require_tir: bool,
        forbidden_leaks: Vec<String>,
    }

    let mut specs_owned: Vec<OwnedSpec> = Vec::with_capacity(spec_arr.len());
    for item in spec_arr {
        let role = item
            .get("role")
            .and_then(MiniJson::as_str)
            .unwrap_or("assistant")
            .to_string();
        let kind = item
            .get("kind")
            .and_then(MiniJson::as_str)
            .and_then(TurnKind::parse_str)
            .unwrap_or(TurnKind::Solve);
        let expected_answer = item
            .get("expected_answer")
            .and_then(MiniJson::as_str)
            .map(ToString::to_string);
        let expected_unit = item
            .get("expected_unit")
            .and_then(MiniJson::as_str)
            .map(ToString::to_string);
        let require_tir = item
            .get("require_tir")
            .and_then(MiniJson::as_bool)
            .unwrap_or(false);
        let forbidden_leaks: Vec<String> = item
            .get("forbidden_leaks")
            .and_then(MiniJson::as_arr)
            .map(|arr| {
                arr.iter()
                    .filter_map(MiniJson::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        specs_owned.push(OwnedSpec {
            role,
            kind,
            expected_answer,
            expected_unit,
            require_tir,
            forbidden_leaks,
        });
    }

    let turns: Vec<DialogueTurnInput<'_>> = msg_owned
        .iter()
        .map(|(r, c)| DialogueTurnInput {
            role: r.as_str(),
            content: c.as_str(),
        })
        .collect();
    let leak_refs: Vec<Vec<&str>> = specs_owned
        .iter()
        .map(|s| s.forbidden_leaks.iter().map(String::as_str).collect())
        .collect();
    let specs: Vec<TurnCheckSpec<'_>> = specs_owned
        .iter()
        .enumerate()
        .map(|(idx, s)| TurnCheckSpec {
            role: s.role.as_str(),
            kind: s.kind,
            expected_answer: s.expected_answer.as_deref(),
            expected_unit: s.expected_unit.as_deref(),
            require_tir: s.require_tir,
            forbidden_leaks: &leak_refs[idx],
        })
        .collect();

    let source_owned: Option<Vec<String>> = root
        .get("source_messages")
        .or_else(|| root.get("skeleton_messages"))
        .and_then(MiniJson::as_arr)
        .map(|arr| {
            arr.iter()
                .map(|item| {
                    item.get("content")
                        .and_then(MiniJson::as_str)
                        .unwrap_or("")
                        .to_string()
                })
                .collect()
        });
    let source_refs: Option<Vec<&str>> = source_owned
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());

    let mut budget = Budget::default_native();
    let mut adapter = LiveTirAdapter(TirSession::new());
    let report = verify_dialogue_with_tir(
        &turns,
        &specs,
        source_refs.as_deref(),
        Some(&mut adapter),
        &mut budget,
    );
    report.to_json()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graduate_tir_batch_executes_with_zero_err_and_prm_above_half() {
        let cfg = GenConfig {
            seed: 2026,
            shard_id: 0,
            count: 100,
            domain: Domain::Mixed,
            difficulty: DifficultyVec {
                depth: 7,
                include_tir: true,
                ..DifficultyVec::default()
            },
        };
        let batch = generate_batch_with(&cfg, TraceMode::Tir, CurriculumProfile::Grad);
        assert_eq!(batch.len(), 100);

        let mut sess = TirSession::new();
        let mut budget = Budget::default_native();
        for s in &batch {
            assert!((6..=8).contains(&s.difficulty_tier));
            assert!(s.response.contains("<c>"), "missing <c> in {}", s.family);
            assert!(s.response.contains("</r>\n\\boxed{"), "bad closing in {}", s.response);
            assert!(!s.response.contains("</r>;"), "found </r>; in {}", s.response);

            let c_start = s.response.find("<c>").unwrap() + 3;
            let c_end = s.response.find("</c>").unwrap();
            let cmd = &s.response[c_start..c_end];

            let r_start = s.response.find("<r>").unwrap() + 3;
            let r_end = s.response.find("</r>").unwrap();
            let expected_r = &s.response[r_start..r_end];

            let live = sess.exec(cmd);
            assert!(
                live.starts_with("<r>") && live.ends_with("</r>"),
                "live TIR failed on `{cmd}` -> `{live}` (family={})",
                s.family
            );
            let live_inner = &live[3..live.len() - 4];
            assert_eq!(
                live_inner, expected_r,
                "TIR parity mismatch on `{cmd}` ({})",
                s.family
            );

            let steps: Vec<&str> = s.response.lines().collect();
            let mut adapter = LiveTirAdapter(TirSession::new());
            let prm = score_math_steps_grounded_with_tir(
                &steps,
                Some(&s.prompt),
                Some(&s.final_answer),
                Some(&mut adapter),
                &mut budget,
            );
            assert!(
                prm.overall_score > 0.5,
                "expected PRM > 0.5 for grad TIR sample ({}), got {}",
                s.family,
                prm.overall_score
            );
        }
    }
}
