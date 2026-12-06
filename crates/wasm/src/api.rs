use qedx_core::{
    Budget, Constraint, ExprArena, InequalityProof, PropProofResult, UniPoly, Verbosity,
    parse_prop, prove_poly_nonneg, prove_prop, prove_sum_induction, simplify, verify_graph,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::{EquivStatus, PrmErrorKind, is_equiv_str, score_math_steps};

use crate::tir::TirSession;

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

fn json_str(s: &str) -> String {
    format!("\"{}\"", json_escape(s))
}

fn json_opt_str(s: Option<&str>) -> String {
    match s {
        Some(v) => json_str(v),
        None => String::from("null"),
    }
}

fn try_latex(expr_str: &str) -> Option<String> {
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

    let graph = match simplify(&mut arena, root, &mut budget) {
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
    for (idx, s) in visible_steps.iter().enumerate() {
        if idx > 0 {
            steps_json.push(',');
        }
        let b_plain = format_expr(&arena, s.before, FormatKind::Plain);
        let b_latex = format_expr(&arena, s.before, FormatKind::LaTeX);
        let a_plain = format_expr(&arena, s.after, FormatKind::Plain);
        let a_latex = format_expr(&arena, s.after, FormatKind::LaTeX);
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
    let mut budget = Budget::default_wasm();
    let res = is_equiv_str(lhs, rhs, &mut budget);
    let (status_str, detail) = match &res.status {
        EquivStatus::Equivalent => ("Equivalent", "Expressions are algebraically equivalent"),
        EquivStatus::NotEquivalent(msg) => ("NotEquivalent", msg.as_str()),
        EquivStatus::Indeterminate(msg) => ("Indeterminate", msg.as_str()),
    };
    let lhs_latex = try_latex(lhs).unwrap_or_else(|| lhs.trim().to_string());
    let rhs_latex = try_latex(rhs).unwrap_or_else(|| rhs.trim().to_string());

    format!(
        "{{\"equivalent\":{},\"method\":{},\"status\":{},\"detail\":{},\"lhs_latex\":{},\"rhs_latex\":{}}}",
        res.equivalent,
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
