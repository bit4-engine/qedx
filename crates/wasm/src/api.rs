use qedx_core::{
    Budget, Constraint, EquationSolution, ExactRat, ExprArena, InequalityProof, PropProofResult,
    QuadMethod, UniPoly, Verbosity, erf_f64, eval_expr_f64, expand_expr, fft_1d, linear_regression,
    nintegrate_simpson, normal_cdf, normal_pdf, nroots_interval, ode_rk4_1st, ode_rk4_2nd,
    parse_prop, partial_fractions, prove_poly_nonneg, prove_prop, prove_sum_induction,
    sample_implicit_2d, sample_plot_2d, sample_surface_3d, simplify_identities,
    solve_equation_complex, summarize, verify_graph,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::{
    EquivMode, EquivStatus, PrmErrorKind, is_equiv_str_with_options, score_math_steps,
};

#[cfg(feature = "chem")]
use qedx_chem::{AmountInput, balance_reaction, gibbs_free_energy, ph_weak_acid, solve_stoichiometry};
#[cfg(feature = "phys")]
use qedx_phys::{
    PhysVar, classify_rlc, solve_harmonic_oscillator, solve_physics, solve_rc_charging,
};

use crate::tir::{TirSession, parse_rat_or_decimal};

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use core::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

pub(crate) fn json_str(s: &str) -> String {
    format!("\"{}\"", json_escape(s))
}

pub(crate) fn json_opt_str(s: Option<&str>) -> String {
    match s {
        Some(v) => json_str(v),
        None => String::from("null"),
    }
}

pub(crate) fn try_latex(expr_str: &str) -> Option<String> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_wasm();
    let id = parse_expr(expr_str, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    Some(format_expr(&arena, id, FormatKind::LaTeX))
}

fn format_constraint(arena: &ExprArena, c: &Constraint) -> String {
    match c {
        Constraint::NonZero(id) => format!("{} != 0", format_expr(arena, *id, FormatKind::Plain)),
        Constraint::NonNegative(id) => {
            format!("{} >= 0", format_expr(arena, *id, FormatKind::Plain))
        }
        Constraint::Positive(id) => format!("{} > 0", format_expr(arena, *id, FormatKind::Plain)),
        Constraint::Integer(sym) => format!("{} in Z", arena.sym_name(*sym)),
    }
}

pub fn eval_detailed_json(expr: &str, verbosity_str: &str) -> String {
    let mut budget = Budget::default_wasm();
    let mut arena = ExprArena::new();
    let verbosity = match verbosity_str.trim().to_ascii_lowercase().as_str() {
        "compact" => Verbosity::Compact,
        "pedagogic" => Verbosity::Pedagogic,
        _ => Verbosity::Standard,
    };

    let root = match parse_expr(expr, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => {
            return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
        }
    };

    let graph = match simplify_identities(&mut arena, root, &mut budget) {
        Ok(g) => g,
        Err(err) => {
            return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
        }
    };

    let (verified, verify_error) = match verify_graph(&arena, &graph, &mut budget) {
        Ok(()) => (true, None),
        Err(err) => (false, Some(err.to_string())),
    };

    let root_plain = format_expr(&arena, graph.root, FormatKind::Plain);
    let root_latex = format_expr(&arena, graph.root, FormatKind::LaTeX);
    let final_plain = format_expr(&arena, graph.final_expr, FormatKind::Plain);
    let final_latex = format_expr(&arena, graph.final_expr, FormatKind::LaTeX);
    let total_steps = graph.steps.len();

    let visible_steps = graph.steps_for_verbosity(verbosity);
    let mut steps_json = String::from("[");
    let mut first_step = true;
    for s in visible_steps {
        let b_plain = format_expr(&arena, s.before, FormatKind::Plain);
        let b_latex = format_expr(&arena, s.before, FormatKind::LaTeX);
        let a_plain = format_expr(&arena, s.after, FormatKind::Plain);
        let a_latex = format_expr(&arena, s.after, FormatKind::LaTeX);
        if verbosity != Verbosity::Pedagogic && b_plain == a_plain && b_latex == a_latex {
            continue;
        }
        if !first_step {
            steps_json.push(',');
        }
        first_step = false;
        steps_json.push_str(&format!(
            "{{\"id\":{},\"rule\":{},\"before_plain\":{},\"before_latex\":{},\"after_plain\":{},\"after_latex\":{},\"note\":{},\"cost\":{}}}",
            s.id.0,
            json_str(s.rule_id.as_str()),
            json_str(&b_plain),
            json_str(&b_latex),
            json_str(&a_plain),
            json_str(&a_latex),
            json_str(&s.note),
            s.cost
        ));
    }
    steps_json.push(']');

    let mut constraints_json = String::from("[");
    for (idx, c) in graph.constraints.items.iter().enumerate() {
        if idx > 0 {
            constraints_json.push(',');
        }
        constraints_json.push_str(&json_str(&format_constraint(&arena, c)));
    }
    constraints_json.push(']');

    format!(
        "{{\"ok\":true,\"root_plain\":{},\"root_latex\":{},\"final_plain\":{},\"final_latex\":{},\"verified\":{},\"verify_error\":{},\"total_steps\":{},\"steps\":{},\"constraints\":{}}}",
        json_str(&root_plain),
        json_str(&root_latex),
        json_str(&final_plain),
        json_str(&final_latex),
        verified,
        json_opt_str(verify_error.as_deref()),
        total_steps,
        steps_json,
        constraints_json
    )
}

pub fn equiv_detailed_json(lhs: &str, rhs: &str) -> String {
    equiv_detailed_json_mode(lhs, rhs, true)
}

pub fn equiv_detailed_json_mode(lhs: &str, rhs: &str, strict_domain: bool) -> String {
    let mut budget = Budget::default_wasm();
    let mode = if strict_domain {
        EquivMode::StrictDomain
    } else {
        EquivMode::AlgebraicGeneric
    };
    let res = is_equiv_str_with_options(lhs, rhs, mode, 0, &mut budget);
    let (status_str, detail) = match &res.status {
        EquivStatus::Equivalent => ("Equivalent", "Expressions are algebraically equivalent"),
        EquivStatus::NotEquivalent(msg) => ("NotEquivalent", msg.as_str()),
        EquivStatus::Indeterminate(msg) => ("Indeterminate", msg.as_str()),
    };
    let lhs_latex = try_latex(lhs).unwrap_or_else(|| lhs.trim().to_string());
    let rhs_latex = try_latex(rhs).unwrap_or_else(|| rhs.trim().to_string());

    format!(
        "{{\"equivalent\":{},\"mode\":{},\"method\":{},\"status\":{},\"detail\":{},\"lhs_latex\":{},\"rhs_latex\":{}}}",
        res.equivalent,
        json_str(if strict_domain {
            "StrictDomain"
        } else {
            "AlgebraicGeneric"
        }),
        json_str(res.method),
        json_str(status_str),
        json_str(detail),
        json_str(&lhs_latex),
        json_str(&rhs_latex),
    )
}

fn prm_error_str(kind: PrmErrorKind) -> &'static str {
    match kind {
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

pub fn score_prm_json(steps_text: &str) -> String {
    let raw_steps: Vec<&str> = if steps_text.contains("||") {
        steps_text
            .split("||")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        steps_text
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect()
    };

    let mut budget = Budget::default_wasm();
    let report = score_math_steps(&raw_steps, &mut budget);

    let mut steps_json = String::from("[");
    for (idx, s) in report.step_scores.iter().enumerate() {
        if idx > 0 {
            steps_json.push(',');
        }
        let from_s = raw_steps.get(s.step_index).copied().unwrap_or("");
        let to_s = raw_steps.get(s.step_index + 1).copied().unwrap_or("");
        steps_json.push_str(&format!(
            "{{\"step_index\":{},\"from\":{},\"to\":{},\"soundness\":{:.3},\"progress\":{:.3},\"bridgeability\":{:.3},\"error_kind\":{},\"note\":{}}}",
            s.step_index,
            json_str(from_s),
            json_str(to_s),
            s.soundness,
            s.progress,
            s.bridgeability,
            json_str(prm_error_str(s.error_kind)),
            json_str(&s.note)
        ));
    }
    steps_json.push(']');

    let first_err = match report.first_error_step {
        Some(idx) => idx.to_string(),
        None => String::from("null"),
    };

    format!(
        "{{\"overall_score\":{:.3},\"first_error_step\":{},\"steps\":{}}}",
        report.overall_score, first_err, steps_json
    )
}

pub fn prove_json(kind: &str, input: &str) -> String {
    let mut budget = Budget::default_wasm();
    match kind.trim().to_ascii_lowercase().as_str() {
        "prop" => prove_prop_json(input, &mut budget),
        "sos" => prove_sos_json(input, &mut budget),
        "induction" => prove_induction_json(input, &mut budget),
        other => format!(
            "{{\"ok\":false,\"error\":{}}}",
            json_str(&format!("unknown proof kind '{other}'"))
        ),
    }
}

fn prove_prop_json(input: &str, budget: &mut Budget) -> String {
    let (prem_str, goal_str) = input.split_once("|-").unwrap_or(("", input));
    let mut premises = Vec::new();
    for p in prem_str.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match parse_prop(p) {
            Ok(prop) => premises.push(prop),
            Err(err) => {
                return format!(
                    "{{\"ok\":false,\"error\":{}}}",
                    json_str(&format!("premise '{p}': {err}"))
                );
            }
        }
    }
    let goal = match parse_prop(goal_str.trim()) {
        Ok(g) => g,
        Err(err) => {
            return format!(
                "{{\"ok\":false,\"error\":{}}}",
                json_str(&format!("goal: {err}"))
            );
        }
    };

    match prove_prop(&premises, &goal, budget) {
        Ok(PropProofResult::Valid { steps, atoms }) => {
            let steps_arr = steps
                .iter()
                .map(|s| json_str(s))
                .collect::<Vec<_>>()
                .join(",");
            let atoms_arr = atoms
                .iter()
                .map(|a| json_str(a))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "{{\"ok\":true,\"kind\":\"prop\",\"valid\":true,\"steps\":[{steps_arr}],\"atoms\":[{atoms_arr}],\"counterexample\":[],\"note\":\"Truth-table / deduction verification succeeded across all valuations.\"}}"
            )
        }
        Ok(PropProofResult::Refuted {
            counterexample,
            note,
        }) => {
            let ce_arr = counterexample
                .iter()
                .map(|(atom, val)| format!("[{},{}]", json_str(atom), val))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "{{\"ok\":true,\"kind\":\"prop\",\"valid\":false,\"steps\":[],\"atoms\":[],\"counterexample\":[{ce_arr}],\"note\":{}}}",
                json_str(&note)
            )
        }
        Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    }
}

fn prove_sos_json(input: &str, budget: &mut Budget) -> String {
    let (poly_str, var_name) = match input.split_once(';') {
        Some((p, v)) if !v.trim().is_empty() => (p.trim(), v.trim()),
        _ => (input.trim(), "x"),
    };
    let mut arena = ExprArena::new();
    let expr = match parse_expr(poly_str, ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => {
            return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
        }
    };
    let sym = arena.intern_sym(var_name);
    let poly = match UniPoly::from_expr(&arena, expr, sym, budget) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return format!(
                "{{\"ok\":false,\"error\":{}}}",
                json_str(&format!(
                    "expected univariate rational polynomial in '{var_name}'"
                ))
            );
        }
        Err(err) => {
            return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
        }
    };

    match prove_poly_nonneg(&poly, budget) {
        Ok(InequalityProof::Proved {
            certificate,
            explanation,
        }) => {
            let terms: Vec<String> = certificate
                .iter()
                .map(|t| {
                    let p_str = t.poly.format_plain(var_name);
                    if t.coeff.is_one() {
                        format!("({p_str})^2")
                    } else {
                        format!("{}*({p_str})^2", t.coeff)
                    }
                })
                .collect();
            let cert_str = if terms.is_empty() {
                explanation.clone()
            } else {
                terms.join(" + ")
            };
            format!(
                "{{\"ok\":true,\"kind\":\"sos\",\"valid\":true,\"explanation\":{},\"certificate\":{},\"counterexample\":null,\"value\":null}}",
                json_str(&explanation),
                json_str(&cert_str)
            )
        }
        Ok(InequalityProof::Refuted {
            counterexample,
            value,
            explanation,
        }) => format!(
            "{{\"ok\":true,\"kind\":\"sos\",\"valid\":false,\"explanation\":{},\"certificate\":null,\"counterexample\":{},\"value\":{}}}",
            json_str(&explanation),
            json_str(&format!("{var_name} = {counterexample}")),
            json_str(&value.to_string())
        ),
        Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    }
}

fn prove_induction_json(input: &str, budget: &mut Budget) -> String {
    let Some((term_raw, closed_raw)) = input.split_once("||") else {
        return format!(
            "{{\"ok\":false,\"error\":{}}}",
            json_str("expected '<f(k)> || <F(n)>' (e.g. '2*k - 1 || n^2')")
        );
    };
    let mut arena = ExprArena::new();
    let term_e = match parse_expr(term_raw.trim(), ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => {
            return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
        }
    };
    let closed_e = match parse_expr(closed_raw.trim(), ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => {
            return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
        }
    };
    let k_sym = arena.intern_sym("k");
    let n_sym = arena.intern_sym("n");
    let term_p = match UniPoly::from_expr(&arena, term_e, k_sym, budget) {
        Ok(Some(p)) => p,
        _ => {
            return format!(
                "{{\"ok\":false,\"error\":{}}}",
                json_str("f(k) must be a polynomial in k")
            );
        }
    };
    let closed_p = match UniPoly::from_expr(&arena, closed_e, n_sym, budget) {
        Ok(Some(p)) => p,
        _ => {
            return format!(
                "{{\"ok\":false,\"error\":{}}}",
                json_str("F(n) must be a polynomial in n")
            );
        }
    };

    match prove_sum_induction(&term_p, &closed_p, budget) {
        Ok(res) => {
            let ce = match res.counterexample_n {
                Some(n) => n.to_string(),
                None => String::from("null"),
            };
            format!(
                "{{\"ok\":true,\"kind\":\"induction\",\"valid\":{},\"base_case_note\":{},\"inductive_step_note\":{},\"counterexample_n\":{ce}}}",
                res.valid,
                json_str(&res.base_case_note),
                json_str(&res.inductive_step_note)
            )
        }
        Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    }
}

pub fn factor_json(poly_str: &str, var: &str) -> String {
    let var_name = if var.trim().is_empty() {
        "x"
    } else {
        var.trim()
    };
    let mut budget = Budget::default_wasm();
    let mut arena = ExprArena::new();
    let expr = match parse_expr(poly_str, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => {
            return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
        }
    };
    let sym = arena.intern_sym(var_name);
    let poly = match UniPoly::from_expr(&arena, expr, sym, &mut budget) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return format!(
                "{{\"ok\":false,\"error\":{}}}",
                json_str(&format!(
                    "expression is not a univariate rational polynomial in '{var_name}'"
                ))
            );
        }
        Err(err) => {
            return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
        }
    };
    match poly.factor_over_q(&mut budget) {
        Ok(fact) => {
            let plain = fact.format_plain(var_name);
            let latex = try_latex(&plain).unwrap_or_else(|| plain.clone());
            format!(
                "{{\"ok\":true,\"plain\":{},\"latex\":{}}}",
                json_str(&plain),
                json_str(&latex)
            )
        }
        Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    }
}

fn format_tir_result_latex(val: &str) -> Option<String> {
    let trimmed = val.trim();
    if trimmed.is_empty()
        || matches!(trimmed, "true" | "false" | "valid" | "NoRealSolution" | "Empty" | "indeterminate")
        || trimmed.contains("->")
    {
        return None;
    }
    // Equation root set `x in {1/3, 2}`
    if let Some((var, rest)) = trimmed.split_once(" in {")
        && let Some(inner) = rest.strip_suffix('}')
    {
        let mut items = Vec::new();
        for part in inner.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let tex = try_latex(part).unwrap_or_else(|| part.to_string());
            items.push(tex);
        }
        return Some(format!(
            "{} \\in \\left\\{{{}\\right\\}}",
            var.trim(),
            items.join(", ")
        ));
    }
    // Quantity like `20 m/s` — keep plain or render fraction if purely numeric/algebraic
    if let Some((head, unit)) = trimmed.split_once(' ')
        && !matches!(unit, "+" | "-" | "*" | "/")
        && !trimmed.contains(" in ")
        && try_latex(unit).is_some()
        && let Some(h_tex) = try_latex(head)
    {
        return Some(format!("{h_tex}\\,\\mathrm{{{}}}", unit.trim()));
    }
    try_latex(trimmed)
}

pub fn tir_exec_json(session: &mut TirSession, cmd: &str) -> String {
    let raw = session.exec(cmd);
    let (ok, value, error_code) = if let Some(inner) = raw
        .strip_prefix("<r>")
        .and_then(|r| r.strip_suffix("</r>"))
    {
        (true, inner.to_string(), None)
    } else if let Some(rest) = raw.strip_prefix("<err code=\"")
        && let Some((code, msg_rest)) = rest.split_once("\">")
        && let Some(msg) = msg_rest.strip_suffix("</err>")
    {
        (false, msg.to_string(), Some(code.to_string()))
    } else {
        (false, raw.clone(), Some(String::from("Unknown")))
    };

    let latex = if ok {
        format_tir_result_latex(&value)
    } else {
        None
    };

    let bindings_json = session
        .bindings()
        .iter()
        .map(|(k, v)| format!("[{},{}]", json_str(k), json_str(v)))
        .collect::<Vec<_>>()
        .join(",");

    format!(
        "{{\"ok\":{},\"raw\":{},\"value\":{},\"error_code\":{},\"latex\":{},\"bindings\":[{bindings_json}]}}",
        ok,
        json_str(&raw),
        json_str(&value),
        json_opt_str(error_code.as_deref()),
        json_opt_str(latex.as_deref()),
    )
}

#[cfg(feature = "phys")]
pub fn solve_physics_json(target: &str, givens_str: &str) -> String {
    let mut budget = Budget::default_wasm();
    let Some(target_var) = PhysVar::from_symbol(target.trim()) else {
        return format!(
            "{{\"ok\":false,\"error\":{}}}",
            json_str(&format!("unknown physics target variable '{}'", target.trim()))
        );
    };
    let givens = match crate::tir::parse_phys_givens(givens_str, &[], &mut budget) {
        Ok(g) => g,
        Err(err_xml) => {
            let clean_err = err_xml
                .strip_prefix("<err code=\"")
                .and_then(|rest| rest.split_once("\">"))
                .and_then(|(_, msg_rest)| msg_rest.strip_suffix("</err>"))
                .unwrap_or(&err_xml);
            return format!("{{\"ok\":false,\"error\":{}}}", json_str(clean_err));
        }
    };
    let mut arena = ExprArena::new();
    match solve_physics(&mut arena, &givens, target_var, 4, &mut budget) {
        Ok(paths) => {
            let mut paths_json = String::from("[");
            for (pi, path) in paths.iter().enumerate() {
                if pi > 0 {
                    paths_json.push(',');
                }
                let val_plain = format_expr(&arena, path.final_expr, FormatKind::Plain);
                let val_latex = format_expr(&arena, path.final_expr, FormatKind::LaTeX);
                let mut steps_json = String::from("[");
                for (si, st) in path.steps.iter().enumerate() {
                    if si > 0 {
                        steps_json.push(',');
                    }
                    let res_plain = format_expr(&arena, st.value_expr, FormatKind::Plain);
                    steps_json.push_str(&format!(
                        "{{\"law\":{},\"solved_var\":{},\"result\":{}}}",
                        json_str(st.law.formula_str()),
                        json_str(st.solved_var.symbol()),
                        json_str(&res_plain),
                    ));
                }
                steps_json.push(']');
                let laws_json = path
                    .steps
                    .iter()
                    .map(|s| json_str(s.law.formula_str()))
                    .collect::<Vec<_>>()
                    .join(",");
                paths_json.push_str(&format!(
                    "{{\"laws\":[{laws_json}],\"value_plain\":{},\"value_latex\":{},\"unit\":{},\"steps\":{steps_json}}}",
                    json_str(&val_plain),
                    json_str(&val_latex),
                    json_str(&path.si_unit.symbol),
                ));
            }
            paths_json.push(']');
            format!(
                "{{\"ok\":true,\"target\":{},\"paths\":{paths_json}}}",
                json_str(target_var.symbol())
            )
        }
        Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    }
}

#[cfg(not(feature = "phys"))]
pub fn solve_physics_json(_target: &str, _givens_str: &str) -> String {
    String::from("{\"ok\":false,\"error\":\"phys feature disabled\"}")
}

#[cfg(feature = "phys")]
pub fn solve_ode_json(kind: &str, params: &str) -> String {
    let mut budget = Budget::default_wasm();
    let mut arena = ExprArena::new();
    let t_sym = arena.intern_sym("t");
    let parts: Vec<&str> = params
        .split([',', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    match kind.trim().to_ascii_lowercase().as_str() {
        "rlc" if parts.len() == 3 => {
            let (Ok(r), Ok(l), Ok(c)) = (
                parse_rat_or_decimal(parts[0], &mut budget),
                parse_rat_or_decimal(parts[1], &mut budget),
                parse_rat_or_decimal(parts[2], &mut budget),
            ) else {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("expected numeric R, L, C"));
            };
            match classify_rlc(&r, &l, &c, &mut budget) {
                Ok(res) => format!(
                    "{{\"ok\":true,\"kind\":\"rlc\",\"damping\":{},\"alpha\":{},\"omega0_sq\":{},\"discriminant\":{}}}",
                    json_str(&format!("{:?}", res.damping)),
                    json_str(&res.alpha.to_string()),
                    json_str(&res.omega0_sq.to_string()),
                    json_str(&res.discriminant.to_string()),
                ),
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "rc" if parts.len() == 3 => {
            let (Ok(r), Ok(c), Ok(v0)) = (
                parse_rat_or_decimal(parts[0], &mut budget),
                parse_rat_or_decimal(parts[1], &mut budget),
                parse_rat_or_decimal(parts[2], &mut budget),
            ) else {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("expected numeric R, C, V0"));
            };
            match solve_rc_charging(&mut arena, &r, &c, &v0, t_sym, &mut budget) {
                Ok(sol) => format!(
                    "{{\"ok\":true,\"kind\":\"rc\",\"tau_s\":{},\"voltage_plain\":{},\"voltage_latex\":{},\"current_plain\":{},\"current_latex\":{}}}",
                    json_str(&sol.tau_s.to_string()),
                    json_str(&format_expr(&arena, sol.voltage_expr, FormatKind::Plain)),
                    json_str(&format_expr(&arena, sol.voltage_expr, FormatKind::LaTeX)),
                    json_str(&format_expr(&arena, sol.current_expr, FormatKind::Plain)),
                    json_str(&format_expr(&arena, sol.current_expr, FormatKind::LaTeX)),
                ),
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "sho" if parts.len() == 4 => {
            let (Ok(m), Ok(k), Ok(x0), Ok(v0)) = (
                parse_rat_or_decimal(parts[0], &mut budget),
                parse_rat_or_decimal(parts[1], &mut budget),
                parse_rat_or_decimal(parts[2], &mut budget),
                parse_rat_or_decimal(parts[3], &mut budget),
            ) else {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("expected numeric m, k, x0, v0"));
            };
            match solve_harmonic_oscillator(&mut arena, &m, &k, &x0, &v0, t_sym, &mut budget) {
                Ok(sol) => format!(
                    "{{\"ok\":true,\"kind\":\"sho\",\"omega_plain\":{},\"period_plain\":{},\"position_plain\":{},\"position_latex\":{}}}",
                    json_str(&format_expr(&arena, sol.omega_expr, FormatKind::Plain)),
                    json_str(&format_expr(&arena, sol.period_expr, FormatKind::Plain)),
                    json_str(&format_expr(&arena, sol.position_expr, FormatKind::Plain)),
                    json_str(&format_expr(&arena, sol.position_expr, FormatKind::LaTeX)),
                ),
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        _ => format!("{{\"ok\":false,\"error\":{}}}", json_str("invalid ODE parameters")),
    }
}

#[cfg(not(feature = "phys"))]
pub fn solve_ode_json(_kind: &str, _params: &str) -> String {
    String::from("{\"ok\":false,\"error\":\"phys feature disabled\"}")
}

#[cfg(feature = "chem")]
pub fn chem_eq_json(kind: &str, params: &str) -> String {
    let mut budget = Budget::default_wasm();
    match kind.trim().to_ascii_lowercase().as_str() {
        "ph-weak" => {
            let parts: Vec<&str> = params
                .split([',', ';'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if parts.len() != 2 {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("expected C, Ka"));
            }
            let (Ok(c), Ok(ka)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) else {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("invalid numeric C or Ka"));
            };
            match ph_weak_acid(c, ka) {
                Ok(res) => format!(
                    "{{\"ok\":true,\"kind\":\"ph-weak\",\"ph\":{:.4},\"poh\":{:.4},\"h_plus_m\":{}}}",
                    res.ph,
                    res.poh,
                    json_str(&format!("{:.4e} M", res.h_plus_m))
                ),
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "gibbs" => {
            let parts: Vec<&str> = params
                .split([',', ';'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if parts.len() != 3 {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("expected dH_kJ, dS_J_K, T_K"));
            }
            let (Ok(dh_kj), Ok(ds_j), Ok(t_k)) = (
                parse_rat_or_decimal(parts[0], &mut budget),
                parse_rat_or_decimal(parts[1], &mut budget),
                parse_rat_or_decimal(parts[2], &mut budget),
            ) else {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("invalid Gibbs numeric inputs"));
            };
            let Ok(dh_j) = dh_kj.mul(&ExactRat::from_i32(1000), &mut budget) else {
                return String::from("{\"ok\":false,\"error\":\"budget overflow\"}");
            };
            match gibbs_free_energy(&dh_j, &ds_j, &t_k, &mut budget) {
                Ok(res) => {
                    let t_star = res
                        .crossover_temp_k
                        .as_ref()
                        .map(|ts| format!("{ts} K (~{:.1} K)", ts.to_f64_approx()));
                    format!(
                        "{{\"ok\":true,\"kind\":\"gibbs\",\"delta_g_kj_mol\":{:.3},\"delta_g_exact\":{},\"spontaneity\":{},\"regime\":{},\"crossover_temp_k\":{}}}",
                        res.delta_g_j_mol.to_f64_approx() / 1000.0,
                        json_str(&format!("{} J/mol", res.delta_g_j_mol)),
                        json_str(&format!("{:?}", res.spontaneity)),
                        json_str(res.spontaneous_regime),
                        json_opt_str(t_star.as_deref()),
                    )
                }
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "stoich" => {
            let Some((rxn_str, inputs_str)) = params.split_once("||") else {
                return format!(
                    "{{\"ok\":false,\"error\":{}}}",
                    json_str("expected '<reaction> || <amt1 unit1>; <amt2 unit2>'")
                );
            };
            let balanced = match balance_reaction(rxn_str.trim(), &mut budget) {
                Ok(b) => b,
                Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            };
            let items: Vec<&str> = inputs_str
                .split([';', ','])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            let mut amt_inputs = Vec::new();
            for (idx, item) in items.iter().enumerate() {
                let rhs = item.split_once('=').map_or(*item, |(_, r)| r.trim());
                let mut ws = rhs.split_whitespace();
                let Some(val_s) = ws.next() else {
                    return format!("{{\"ok\":false,\"error\":{}}}", json_str("missing reactant amount"));
                };
                let unit_s = ws.next().unwrap_or("mol");
                let Ok(amount) = parse_rat_or_decimal(val_s, &mut budget) else {
                    return format!("{{\"ok\":false,\"error\":{}}}", json_str(&format!("invalid amount '{val_s}'")));
                };
                let is_grams = unit_s.eq_ignore_ascii_case("g");
                amt_inputs.push(AmountInput {
                    species_index: idx,
                    amount,
                    is_grams,
                });
            }
            match solve_stoichiometry(&balanced, &amt_inputs, &mut budget) {
                Ok(rep) => {
                    let limiting = rep
                        .limiting_indices
                        .iter()
                        .filter_map(|&i| balanced.reactants.get(i).map(|r| r.1.raw.clone()))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let products = rep
                        .product_grams
                        .iter()
                        .zip(rep.product_moles.iter())
                        .map(|((name, g), (_, m))| {
                            json_str(&format!("{name}: {m} mol ({g} g)"))
                        })
                        .collect::<Vec<_>>()
                        .join(",");
                    format!(
                        "{{\"ok\":true,\"kind\":\"stoich\",\"balanced\":{},\"limiting\":{},\"extent_mol\":{},\"products\":[{products}]}}",
                        json_str(&balanced.to_string()),
                        json_str(&limiting),
                        json_str(&rep.reaction_extent_mol.to_string()),
                    )
                }
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        other => format!(
            "{{\"ok\":false,\"error\":{}}}",
            json_str(&format!("unknown chem-eq kind '{other}'"))
        ),
    }
}

#[cfg(not(feature = "chem"))]
pub fn chem_eq_json(_kind: &str, _params: &str) -> String {
    String::from("{\"ok\":false,\"error\":\"chem feature disabled\"}")
}

pub fn expand_json(expr_str: &str) -> String {
    let mut budget = Budget::default_wasm();
    let mut arena = ExprArena::new();
    let root = match parse_expr(expr_str, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };
    match expand_expr(&mut arena, root, &mut budget) {
        Ok(expanded) => {
            let plain = format_expr(&arena, expanded, FormatKind::Plain);
            let latex = format_expr(&arena, expanded, FormatKind::LaTeX);
            format!(
                "{{\"ok\":true,\"plain\":{},\"latex\":{}}}",
                json_str(&plain),
                json_str(&latex)
            )
        }
        Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    }
}

pub fn partial_fractions_json(numer_str: &str, denom_str: &str, var: &str) -> String {
    let var_name = if var.trim().is_empty() { "x" } else { var.trim() };
    let mut budget = Budget::default_wasm();
    let mut arena = ExprArena::new();
    let n_id = match parse_expr(numer_str, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };
    let d_id = match parse_expr(denom_str, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };
    let sym = arena.intern_sym(var_name);
    let numer = match UniPoly::from_expr(&arena, n_id, sym, &mut budget) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return format!(
                "{{\"ok\":false,\"error\":{}}}",
                json_str(&format!("numerator is not a univariate polynomial in '{var_name}'"))
            );
        }
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };
    let denom = match UniPoly::from_expr(&arena, d_id, sym, &mut budget) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return format!(
                "{{\"ok\":false,\"error\":{}}}",
                json_str(&format!("denominator is not a univariate polynomial in '{var_name}'"))
            );
        }
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };
    match partial_fractions(&numer, &denom, &mut budget) {
        Ok((quot, terms)) => {
            let mut plain_parts: Vec<String> = Vec::new();
            let mut latex_parts: Vec<String> = Vec::new();
            if !quot.is_zero()
                && let Ok(q_id) = quot.to_expr(&mut arena, sym, &mut budget)
            {
                plain_parts.push(format_expr(&arena, q_id, FormatKind::Plain));
                latex_parts.push(format_expr(&arena, q_id, FormatKind::LaTeX));
            }
            let mut term_json = Vec::new();
            for t in &terms {
                let (Ok(tn_id), Ok(td_id)) = (
                    t.numer.to_expr(&mut arena, sym, &mut budget),
                    t.denom.to_expr(&mut arena, sym, &mut budget),
                ) else {
                    continue;
                };
                let np = format_expr(&arena, tn_id, FormatKind::Plain);
                let nl = format_expr(&arena, tn_id, FormatKind::LaTeX);
                let dp = format_expr(&arena, td_id, FormatKind::Plain);
                let dl = format_expr(&arena, td_id, FormatKind::LaTeX);
                let tp = if t.power == 1 {
                    format!("({np})/({dp})")
                } else {
                    format!("({np})/({dp})^{}", t.power)
                };
                let tl = if t.power == 1 {
                    format!("\\frac{{{nl}}}{{{dl}}}")
                } else {
                    format!("\\frac{{{nl}}}{{({dl})^{}}}", t.power)
                };
                plain_parts.push(tp.clone());
                latex_parts.push(tl.clone());
                term_json.push(format!(
                    "{{\"power\":{},\"plain\":{},\"latex\":{}}}",
                    t.power,
                    json_str(&tp),
                    json_str(&tl)
                ));
            }
            let combined_plain = if plain_parts.is_empty() {
                String::from("0")
            } else {
                plain_parts.join(" + ")
            };
            let combined_latex = if latex_parts.is_empty() {
                String::from("0")
            } else {
                latex_parts.join(" + ")
            };
            format!(
                "{{\"ok\":true,\"plain\":{},\"latex\":{},\"terms\":[{}]}}",
                json_str(&combined_plain),
                json_str(&combined_latex),
                term_json.join(",")
            )
        }
        Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    }
}

pub fn solve_complex_json(eq_str: &str, var: &str) -> String {
    let var_name = if var.trim().is_empty() { "x" } else { var.trim() };
    let mut budget = Budget::default_wasm();
    let mut arena = ExprArena::new();
    let (lhs_s, rhs_s) = match eq_str.split_once('=') {
        Some((l, r)) => (l.trim(), r.trim()),
        None => (eq_str.trim(), "0"),
    };
    let lhs = match parse_expr(lhs_s, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };
    let rhs = match parse_expr(rhs_s, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };
    let sym = arena.intern_sym(var_name);
    match solve_equation_complex(&mut arena, lhs, rhs, sym, QuadMethod::QuadraticFormula, &mut budget) {
        Ok(res) => {
            let (status, rp, rl) = match res.solution {
                EquationSolution::Roots(roots) => {
                    let rp: Vec<String> = roots
                        .iter()
                        .map(|&r| json_str(&format_expr(&arena, r, FormatKind::Plain)))
                        .collect();
                    let rl: Vec<String> = roots
                        .iter()
                        .map(|&r| json_str(&format_expr(&arena, r, FormatKind::LaTeX)))
                        .collect();
                    ("roots", rp, rl)
                }
                EquationSolution::AllReals => ("all_reals", Vec::new(), Vec::new()),
                EquationSolution::NoRealSolution => ("no_solution", Vec::new(), Vec::new()),
            };
            let steps: Vec<String> = res
                .steps
                .iter()
                .map(|s| json_str(&s.description))
                .collect();
            format!(
                "{{\"ok\":true,\"status\":{},\"method\":{},\"roots_plain\":[{}],\"roots_latex\":[{}],\"steps\":[{}]}}",
                json_str(status),
                json_str(res.method_used),
                rp.join(","),
                rl.join(","),
                steps.join(",")
            )
        }
        Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    }
}

pub fn numeric_json(kind: &str, params: &str) -> String {
    let parts: Vec<&str> = if params.contains(';') {
        params.split(';').map(str::trim).filter(|s| !s.is_empty()).collect()
    } else {
        params.split(',').map(str::trim).filter(|s| !s.is_empty()).collect()
    };
    let mut budget = Budget::default_wasm();
    let mut arena = ExprArena::new();

    match kind.trim().to_ascii_lowercase().as_str() {
        "nintegrate" => {
            let (expr_s, var_s, a_s, b_s, tol_s) = match parts.as_slice() {
                [e, a, b] => (*e, "x", *a, *b, "1e-7"),
                [e, v, a, b] => (*e, *v, *a, *b, "1e-7"),
                [e, v, a, b, tol] => (*e, *v, *a, *b, *tol),
                _ => {
                    return format!(
                        "{{\"ok\":false,\"error\":{}}}",
                        json_str("nintegrate expects 'expr; [var;] a; b [; tol]'")
                    );
                }
            };
            let expr = match parse_expr(expr_s, ParseMode::Lenient, &mut arena, &mut budget) {
                Ok(id) => id,
                Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            };
            let var = arena.intern_sym(var_s);
            let (Ok(a), Ok(b), Ok(tol)) = (
                a_s.parse::<f64>(),
                b_s.parse::<f64>(),
                tol_s.parse::<f64>(),
            ) else {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("invalid numeric bounds/tol"));
            };
            match nintegrate_simpson(&arena, expr, var, a, b, tol, &mut budget) {
                Ok(val) => format!("{{\"ok\":true,\"kind\":\"nintegrate\",\"value\":{val}}}"),
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "nroots" => {
            let (expr_s, var_s, a_s, b_s, samples) = match parts.as_slice() {
                [e, a, b] => (*e, "x", *a, *b, 400usize),
                [e, v, a, b] => (*e, *v, *a, *b, 400usize),
                [e, v, a, b, s] => (*e, *v, *a, *b, s.parse::<usize>().unwrap_or(400)),
                _ => {
                    return format!(
                        "{{\"ok\":false,\"error\":{}}}",
                        json_str("nroots expects 'expr; [var;] a; b'")
                    );
                }
            };
            let expr = match parse_expr(expr_s, ParseMode::Lenient, &mut arena, &mut budget) {
                Ok(id) => id,
                Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            };
            let var = arena.intern_sym(var_s);
            let (Ok(a), Ok(b)) = (a_s.parse::<f64>(), b_s.parse::<f64>()) else {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("invalid numeric interval"));
            };
            match nroots_interval(&arena, expr, var, a, b, samples, &mut budget) {
                Ok(roots) => {
                    let rs: Vec<String> = roots.iter().map(|r| format!("{r}")).collect();
                    format!("{{\"ok\":true,\"kind\":\"nroots\",\"roots\":[{}]}}", rs.join(","))
                }
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "rk4_1" => {
            if parts.len() != 7 {
                return format!(
                    "{{\"ok\":false,\"error\":{}}}",
                    json_str("rk4_1 expects 'rhs; t_var; y_var; t0; y0; t1; steps'")
                );
            }
            let rhs = match parse_expr(parts[0], ParseMode::Lenient, &mut arena, &mut budget) {
                Ok(id) => id,
                Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            };
            let t_sym = arena.intern_sym(parts[1]);
            let y_sym = arena.intern_sym(parts[2]);
            let (Ok(t0), Ok(y0), Ok(t1), Ok(steps)) = (
                parts[3].parse::<f64>(),
                parts[4].parse::<f64>(),
                parts[5].parse::<f64>(),
                parts[6].parse::<usize>(),
            ) else {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("invalid RK4 numeric parameter"));
            };
            match ode_rk4_1st(&arena, rhs, t_sym, y_sym, t0, y0, t1, steps, &mut budget) {
                Ok(pts) => {
                    let ps: Vec<String> = pts.iter().map(|(t, y)| format!("[{t},{y}]")).collect();
                    format!("{{\"ok\":true,\"kind\":\"rk4_1\",\"points\":[{}]}}", ps.join(","))
                }
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "rk4_2" => {
            if parts.len() != 9 {
                return format!(
                    "{{\"ok\":false,\"error\":{}}}",
                    json_str("rk4_2 expects 'rhs; t_var; y_var; v_var; t0; y0; v0; t1; steps'")
                );
            }
            let rhs = match parse_expr(parts[0], ParseMode::Lenient, &mut arena, &mut budget) {
                Ok(id) => id,
                Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            };
            let t_sym = arena.intern_sym(parts[1]);
            let y_sym = arena.intern_sym(parts[2]);
            let v_sym = arena.intern_sym(parts[3]);
            let (Ok(t0), Ok(y0), Ok(v0), Ok(t1), Ok(steps)) = (
                parts[4].parse::<f64>(),
                parts[5].parse::<f64>(),
                parts[6].parse::<f64>(),
                parts[7].parse::<f64>(),
                parts[8].parse::<usize>(),
            ) else {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("invalid RK4 numeric parameter"));
            };
            match ode_rk4_2nd(&arena, rhs, t_sym, y_sym, v_sym, t0, y0, v0, t1, steps, &mut budget) {
                Ok(pts) => {
                    let ps: Vec<String> = pts
                        .iter()
                        .map(|(t, y, v)| format!("[{t},{y},{v}]"))
                        .collect();
                    format!("{{\"ok\":true,\"kind\":\"rk4_2\",\"points\":[{}]}}", ps.join(","))
                }
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "fft" => {
            let trimmed = params.trim().trim_start_matches('[').trim_end_matches(']');
            let mut vals = Vec::new();
            let raw_tokens: Vec<&str> = if trimmed.contains(',') || trimmed.contains(';') {
                trimmed
                    .split([',', ';'])
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect()
            } else {
                trimmed.split_whitespace().collect()
            };
            for tok in raw_tokens {
                let Ok(v) = tok.parse::<f64>() else {
                    return format!("{{\"ok\":false,\"error\":{}}}", json_str("fft expects numeric float list"));
                };
                vals.push(v);
            }
            match fft_1d(&vals, &mut budget) {
                Ok(bins) => {
                    let bins_json: Vec<String> = bins
                        .iter()
                        .map(|b| {
                            format!(
                                "{{\"k\":{},\"re\":{},\"im\":{},\"mag\":{},\"phase\":{}}}",
                                b.index, b.re, b.im, b.magnitude, b.phase_rad
                            )
                        })
                        .collect();
                    format!(
                        "{{\"ok\":true,\"kind\":\"fft\",\"n\":{},\"bins\":[{}]}}",
                        bins.len(),
                        bins_json.join(",")
                    )
                }
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "stats" => {
            let trimmed = params.trim().trim_start_matches('[').trim_end_matches(']');
            let mut vals = Vec::new();
            let raw_tokens: Vec<&str> = if trimmed.contains(',') || trimmed.contains(';') {
                trimmed
                    .split([',', ';'])
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect()
            } else {
                trimmed.split_whitespace().collect()
            };
            for tok in raw_tokens {
                let Ok(v) = tok.parse::<f64>() else {
                    return format!("{{\"ok\":false,\"error\":{}}}", json_str("stats expects numeric float list"));
                };
                vals.push(v);
            }
            match summarize(&vals) {
                Ok(s) => format!(
                    "{{\"ok\":true,\"kind\":\"stats\",\"count\":{},\"mean\":{},\"median\":{},\"q1\":{},\"q3\":{},\"min\":{},\"max\":{},\"variance_pop\":{},\"variance_sample\":{},\"std_pop\":{},\"std_sample\":{}}}",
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
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "linreg" => {
            let Some((x_part, y_part)) = params.split_once(';') else {
                return format!(
                    "{{\"ok\":false,\"error\":{}}}",
                    json_str("linreg expects 'x1, x2, ...; y1, y2, ...'")
                );
            };
            let parse_list = |s: &str| -> Result<Vec<f64>, ()> {
                let t = s.trim().trim_start_matches('[').trim_end_matches(']');
                let toks: Vec<&str> = if t.contains(',') {
                    t.split(',').map(str::trim).filter(|x| !x.is_empty()).collect()
                } else {
                    t.split_whitespace().collect()
                };
                let mut out = Vec::with_capacity(toks.len());
                for tok in toks {
                    out.push(tok.parse::<f64>().map_err(|_| ())?);
                }
                Ok(out)
            };
            let (Ok(xs), Ok(ys)) = (parse_list(x_part), parse_list(y_part)) else {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("invalid numeric vectors for linreg"));
            };
            match linear_regression(&xs, &ys) {
                Ok(lr) => format!(
                    "{{\"ok\":true,\"kind\":\"linreg\",\"slope\":{},\"intercept\":{},\"r\":{},\"r_squared\":{},\"rmse\":{}}}",
                    lr.slope, lr.intercept, lr.r, lr.r_squared, lr.rmse
                ),
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "normal_cdf" => {
            let (Ok(x), mu, sigma) = (match parts.as_slice() {
                [xs] => (xs.parse::<f64>(), 0.0_f64, 1.0_f64),
                [xs, mus, sigs] => (
                    xs.parse::<f64>(),
                    mus.parse::<f64>().unwrap_or(f64::NAN),
                    sigs.parse::<f64>().unwrap_or(f64::NAN),
                ),
                _ => {
                    return format!(
                        "{{\"ok\":false,\"error\":{}}}",
                        json_str("normal_cdf expects 'x' or 'x; mu; sigma'")
                    );
                }
            }) else {
                return format!("{{\"ok\":false,\"error\":{}}}", json_str("invalid numeric argument for normal_cdf"));
            };
            match (normal_pdf(x, mu, sigma), normal_cdf(x, mu, sigma)) {
                (Ok(pdf), Ok(cdf)) => {
                    let erf_val = erf_f64((x - mu) / (sigma * core::f64::consts::SQRT_2));
                    format!(
                        "{{\"ok\":true,\"kind\":\"normal_cdf\",\"x\":{},\"mu\":{},\"sigma\":{},\"erf\":{},\"pdf\":{},\"cdf\":{}}}",
                        x, mu, sigma, erf_val, pdf, cdf
                    )
                }
                (Err(e), _) | (_, Err(e)) => {
                    format!("{{\"ok\":false,\"error\":{}}}", json_str(&e.to_string()))
                }
            }
        }
        other => format!(
            "{{\"ok\":false,\"error\":{}}}",
            json_str(&format!("unknown numeric op '{other}'"))
        ),
    }
}

pub fn plot_sample_json(
    expr_str: &str,
    params_str: &str,
    xmin: f64,
    xmax: f64,
    samples: usize,
) -> String {
    let mut budget = Budget::default_wasm();
    let mut arena = ExprArena::new();

    let clean_expr = if let Some((lhs, rhs)) = expr_str.split_once('=') {
        let l = lhs.trim();
        if matches!(l, "y" | "f(x)" | "g(x)" | "h(x)") {
            rhs.trim()
        } else {
            expr_str.trim()
        }
    } else {
        expr_str.trim()
    };

    let expr = match parse_expr(clean_expr, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };
    let x_sym = arena.intern_sym("x");
    let latex = format_expr(&arena, expr, FormatKind::LaTeX);

    let free_syms = arena.free_vars(expr);
    let mut free_params = Vec::new();
    for sym in free_syms {
        if sym != x_sym {
            free_params.push(json_str(arena.sym_name(sym)));
        }
    }

    let mut bound_params = Vec::new();
    if !params_str.trim().is_empty() {
        for item in params_str
            .split([';', ','])
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let Some((k, v)) = item.split_once('=') else {
                continue;
            };
            if let Ok(val) = v.trim().parse::<f64>()
                && val.is_finite()
            {
                let sym = arena.intern_sym(k.trim());
                bound_params.push((sym, val));
            }
        }
    }

    match sample_plot_2d(&mut arena, expr, x_sym, &bound_params, xmin, xmax, samples, &mut budget) {
        Ok(rep) => {
            let segments: Vec<String> = rep
                .segments
                .iter()
                .map(|seg| {
                    let pts: Vec<String> = seg.iter().map(|(x, y)| format!("[{x},{y}]")).collect();
                    format!("[{}]", pts.join(","))
                })
                .collect();
            let roots: Vec<String> = rep.roots.iter().map(|r| format!("{r}")).collect();
            let extrema: Vec<String> = rep
                .extrema
                .iter()
                .map(|(x, y)| format!("[{x},{y}]"))
                .collect();
            let poles: Vec<String> = rep.poles.iter().map(|p| format!("{p}")).collect();
            let holes: Vec<String> = rep.holes.iter().map(|(x, y)| format!("[{x},{y}]")).collect();

            format!(
                "{{\"ok\":true,\"latex\":{},\"free_params\":[{}],\"segments\":[{}],\"roots\":[{}],\"extrema\":[{}],\"poles\":[{}],\"holes\":[{}]}}",
                json_str(&latex),
                free_params.join(","),
                segments.join(","),
                roots.join(","),
                extrema.join(","),
                poles.join(","),
                holes.join(",")
            )
        }
        Err(err) => format!(
            "{{\"ok\":false,\"error\":{},\"latex\":{},\"free_params\":[{}]}}",
            json_str(&err.to_string()),
            json_str(&latex),
            free_params.join(",")
        ),
    }
}

fn parse_bound_params(arena: &mut ExprArena, params_str: &str) -> Vec<(qedx_core::SymId, f64)> {
    let mut bound_params = Vec::new();
    if !params_str.trim().is_empty() {
        for item in params_str
            .split([';', ','])
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let Some((k, v)) = item.split_once('=') else {
                continue;
            };
            if let Ok(val) = v.trim().parse::<f64>()
                && val.is_finite()
            {
                let sym = arena.intern_sym(k.trim());
                bound_params.push((sym, val));
            }
        }
    }
    bound_params
}

pub fn plot_implicit_json(
    expr_str: &str,
    params_str: &str,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
    grid_n: usize,
) -> String {
    let mut budget = Budget::default_wasm();
    let mut arena = ExprArena::new();

    let owned_expr = if let Some((lhs, rhs)) = expr_str.split_once('=') {
        format!("({}) - ({})", lhs.trim(), rhs.trim())
    } else {
        expr_str.trim().to_string()
    };

    let expr = match parse_expr(&owned_expr, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };
    let x_sym = arena.intern_sym("x");
    let y_sym = arena.intern_sym("y");
    let latex = format_expr(&arena, expr, FormatKind::LaTeX);

    let free_syms = arena.free_vars(expr);
    let mut free_params = Vec::new();
    for sym in free_syms {
        if sym != x_sym && sym != y_sym {
            free_params.push(json_str(arena.sym_name(sym)));
        }
    }

    let bound_params = parse_bound_params(&mut arena, params_str);
    match sample_implicit_2d(
        &mut arena,
        expr,
        x_sym,
        y_sym,
        &bound_params,
        xmin,
        xmax,
        ymin,
        ymax,
        grid_n,
        &mut budget,
    ) {
        Ok(rep) => {
            let segs: Vec<String> = rep
                .segments
                .iter()
                .map(|&((x1, y1), (x2, y2))| format!("[{x1},{y1},{x2},{y2}]"))
                .collect();
            format!(
                "{{\"ok\":true,\"latex\":{},\"free_params\":[{}],\"segments\":[{}]}}",
                json_str(&latex),
                free_params.join(","),
                segs.join(",")
            )
        }
        Err(err) => format!(
            "{{\"ok\":false,\"error\":{},\"latex\":{},\"free_params\":[{}]}}",
            json_str(&err.to_string()),
            json_str(&latex),
            free_params.join(",")
        ),
    }
}

pub fn plot_surface_3d_json(
    expr_str: &str,
    params_str: &str,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
    grid_n: usize,
) -> String {
    let mut budget = Budget::default_wasm();
    let mut arena = ExprArena::new();

    let clean_expr = if let Some((lhs, rhs)) = expr_str.split_once('=') {
        let l = lhs.trim();
        if l == "z" || l.starts_with("f(") || l.starts_with("g(") {
            rhs.trim()
        } else {
            expr_str.trim()
        }
    } else {
        expr_str.trim()
    };

    let expr = match parse_expr(clean_expr, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };
    let x_sym = arena.intern_sym("x");
    let y_sym = arena.intern_sym("y");
    let latex = format_expr(&arena, expr, FormatKind::LaTeX);

    let free_syms = arena.free_vars(expr);
    let mut free_params = Vec::new();
    for sym in free_syms {
        if sym != x_sym && sym != y_sym {
            free_params.push(json_str(arena.sym_name(sym)));
        }
    }

    let bound_params = parse_bound_params(&mut arena, params_str);
    match sample_surface_3d(
        &mut arena,
        expr,
        x_sym,
        y_sym,
        &bound_params,
        xmin,
        xmax,
        ymin,
        ymax,
        grid_n,
        &mut budget,
    ) {
        Ok(rep) => {
            let xs_s: Vec<String> = rep.xs.iter().map(|v| format!("{v}")).collect();
            let ys_s: Vec<String> = rep.ys.iter().map(|v| format!("{v}")).collect();
            let zs_s: Vec<String> = rep
                .zs
                .iter()
                .map(|z| match z {
                    Some(v) => format!("{v}"),
                    None => String::from("null"),
                })
                .collect();
            format!(
                "{{\"ok\":true,\"latex\":{},\"free_params\":[{}],\"nx\":{},\"ny\":{},\"xs\":[{}],\"ys\":[{}],\"zs\":[{}],\"z_min\":{},\"z_max\":{}}}",
                json_str(&latex),
                free_params.join(","),
                rep.nx,
                rep.ny,
                xs_s.join(","),
                ys_s.join(","),
                zs_s.join(","),
                rep.z_min,
                rep.z_max
            )
        }
        Err(err) => format!(
            "{{\"ok\":false,\"error\":{},\"latex\":{},\"free_params\":[{}]}}",
            json_str(&err.to_string()),
            json_str(&latex),
            free_params.join(",")
        ),
    }
}

fn strip_assigned_lhs<'a>(expr_str: &'a str, lhs_names: &[&str]) -> &'a str {
    if let Some((lhs, rhs)) = expr_str.split_once('=') {
        let l = lhs.trim();
        if lhs_names.contains(&l) {
            return rhs.trim();
        }
    }
    expr_str.trim()
}

pub fn plot_parametric_json(
    x_expr: &str,
    y_expr: &str,
    params_str: &str,
    tmin: f64,
    tmax: f64,
    samples: usize,
) -> String {
    if !tmin.is_finite() || !tmax.is_finite() || tmax <= tmin {
        return format!(
            "{{\"ok\":false,\"error\":{}}}",
            json_str("parametric plot requires finite tmin < tmax")
        );
    }

    let mut budget = Budget::default_wasm();
    let mut arena = ExprArena::new();

    let clean_x = strip_assigned_lhs(x_expr, &["x", "x(t)"]);
    let clean_y = strip_assigned_lhs(y_expr, &["y", "y(t)"]);

    let x_id = match parse_expr(clean_x, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };
    let y_id = match parse_expr(clean_y, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
    };

    let t_sym = arena.intern_sym("t");
    let x_latex = format_expr(&arena, x_id, FormatKind::LaTeX);
    let y_latex = format_expr(&arena, y_id, FormatKind::LaTeX);

    let mut free_syms = arena.free_vars(x_id);
    for sym in arena.free_vars(y_id) {
        if !free_syms.contains(&sym) {
            free_syms.push(sym);
        }
    }
    let mut free_params = Vec::new();
    for sym in free_syms {
        if sym != t_sym {
            free_params.push(json_str(arena.sym_name(sym)));
        }
    }

    let bound_params = parse_bound_params(&mut arena, params_str);
    let n = samples.clamp(8, 2000);
    let mut env = Vec::with_capacity(bound_params.len() + 1);
    env.push((t_sym, tmin));
    env.extend_from_slice(&bound_params);

    let mut segments: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut cur: Vec<(f64, f64)> = Vec::new();
    let mut prev: Option<(f64, f64)> = None;

    for i in 0..n {
        let t = tmin + (tmax - tmin) * (i as f64) / ((n - 1) as f64);
        env[0].1 = t;
        let xv = eval_expr_f64(&arena, x_id, &env);
        let yv = eval_expr_f64(&arena, y_id, &env);
        match (xv, yv) {
            (Some(x), Some(y)) if x.is_finite() && y.is_finite() && x.abs() <= 1e5 && y.abs() <= 1e5 => {
                if let Some((px, py)) = prev
                    && (x - px).hypot(y - py) > 1e3
                    && !cur.is_empty()
                {
                    segments.push(core::mem::take(&mut cur));
                }
                cur.push((x, y));
                prev = Some((x, y));
            }
            _ => {
                if !cur.is_empty() {
                    segments.push(core::mem::take(&mut cur));
                }
                prev = None;
            }
        }
    }
    if !cur.is_empty() {
        segments.push(cur);
    }

    let segs_json: Vec<String> = segments
        .iter()
        .map(|seg| {
            let pts: Vec<String> = seg.iter().map(|(x, y)| format!("[{x},{y}]")).collect();
            format!("[{}]", pts.join(","))
        })
        .collect();

    format!(
        "{{\"ok\":true,\"x_latex\":{},\"y_latex\":{},\"free_params\":[{}],\"segments\":[{}]}}",
        json_str(&x_latex),
        json_str(&y_latex),
        free_params.join(","),
        segs_json.join(",")
    )
}
