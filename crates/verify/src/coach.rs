use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use qedx_core::Budget;

use crate::equiv::{QtyTolerance, is_equiv_qty_str, is_equiv_str, strip_answer_wrappers};
use crate::prm::{PrmErrorKind, score_chem_reaction_step, score_math_steps_grounded};
use crate::prose::extract_all_math_from_step;

#[derive(Debug, Clone)]
pub struct CoachInput<'a> {
    pub problem_prompt: &'a str,
    pub reference_answer: &'a str,
    pub model_answer: &'a str,
    pub steps: &'a [&'a str],
    pub family: Option<&'a str>,
    pub domain: Option<&'a str>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoachReport {
    pub needs_coaching: bool,
    pub error_kind: &'static str,
    pub first_error_step: Option<usize>,
    pub diagnosis: String,
    pub rule_tip: String,
    pub coach_prompt: String,
    pub answer_leaked: bool,
}

impl CoachReport {
    pub fn to_json(&self) -> String {
        let first_err = match self.first_error_step {
            Some(idx) => idx.to_string(),
            None => String::from("null"),
        };
        format!(
            "{{\"needs_coaching\":{},\"error_kind\":\"{}\",\"first_error_step\":{},\"diagnosis\":\"{}\",\"rule_tip\":\"{}\",\"coach_prompt\":\"{}\",\"answer_leaked\":{}}}",
            self.needs_coaching,
            json_escape(self.error_kind),
            first_err,
            json_escape(&self.diagnosis),
            json_escape(&self.rule_tip),
            json_escape(&self.coach_prompt),
            self.answer_leaked
        )
    }
}

/// Deterministic zero-LLM-teacher diagnostic coach over RLVR + PRM telemetry.
/// Guarantees `answer_leaked == false`, zero `<think>` / `\boxed{}`, and `coach_prompt <= 35` words.
pub fn diagnose_and_coach(input: &CoachInput<'_>, budget: &mut Budget) -> CoachReport {
    let model_clean = strip_answer_wrappers(input.model_answer).trim();
    let ref_clean = strip_answer_wrappers(input.reference_answer).trim();

    let outcome_ok = check_outcome_ok(input, model_clean, ref_clean, budget);
    let has_tir = input
        .steps
        .iter()
        .any(|s| s.contains("<c>") || s.contains("</c>"));
    let prm = if input.steps.len() >= 2 || has_tir {
        Some(score_math_steps_grounded(
            input.steps,
            Some(input.problem_prompt),
            Some(ref_clean),
            budget,
        ))
    } else {
        None
    };
    let prm_first_err = prm.as_ref().and_then(|r| r.first_error_step);

    if outcome_ok && prm_first_err.is_none() {
        return CoachReport {
            needs_coaching: false,
            error_kind: "None",
            first_error_step: None,
            diagnosis: String::new(),
            rule_tip: String::new(),
            coach_prompt: String::new(),
            answer_leaked: false,
        };
    }

    let prm_kind = prm.as_ref().and_then(|r| {
        r.first_error_step
            .and_then(|idx| r.step_scores.get(idx).map(|s| s.error_kind))
    });

    let is_tir_failure = input
        .steps
        .iter()
        .any(|s| s.contains("<c>") || s.contains("</c>") || s.contains("<err"))
        || model_clean.contains("<c>")
        || model_clean.contains("</c>");

    let (error_kind, base_diag, base_tip) = if is_tir_failure
        && let Some(tir_diag) = detect_tir_coaching(input, prm_kind)
    {
        tir_diag
    } else {
        classify_error(input, model_clean, ref_clean, prm_kind, budget)
    };

    let mut diagnosis = base_diag;
    let mut rule_tip = base_tip;
    let mut coach_prompt = if is_tir_failure {
        clamp_words(&rule_tip, 25)
    } else {
        build_coach_prompt(error_kind, prm_first_err, &rule_tip)
    };

    // Hard anti-leak gate across all outgoing strings
    let leaked_raw = check_answer_leak(&diagnosis, input.reference_answer, budget)
        || check_answer_leak(&rule_tip, input.reference_answer, budget)
        || check_answer_leak(&coach_prompt, input.reference_answer, budget);

    if leaked_raw {
        diagnosis = String::from("Derivation rule violation detected before final result.");
        rule_tip = String::from("Recheck algebraic transformations, signs, and constraints step by step.");
        coach_prompt = build_coach_prompt(error_kind, prm_first_err, &rule_tip);
    }

    coach_prompt = clamp_words(&coach_prompt, if is_tir_failure { 25 } else { 35 });
    let answer_leaked = check_answer_leak(&diagnosis, input.reference_answer, budget)
        || check_answer_leak(&rule_tip, input.reference_answer, budget)
        || check_answer_leak(&coach_prompt, input.reference_answer, budget);

    CoachReport {
        needs_coaching: true,
        error_kind,
        first_error_step: prm_first_err,
        diagnosis,
        rule_tip,
        coach_prompt,
        answer_leaked,
    }
}

/// Detect whether `text` leaks the reference answer, any equivalent numeric/algebraic value,
/// or forbidden formatting tags (`<think>`, `\boxed{}`).
pub fn check_answer_leak(text: &str, reference_answer: &str, budget: &mut Budget) -> bool {
    let lower = text.to_ascii_lowercase();
    if lower.contains("<think>") || lower.contains("</think>") || lower.contains("\\boxed{") {
        return true;
    }

    let ref_clean = strip_answer_wrappers(reference_answer).trim();
    if ref_clean.is_empty() {
        return false;
    }
    let ref_val = extract_eq_rhs(ref_clean);
    let candidates = [ref_clean, ref_val];

    let text_compact = compact_ascii_lower(text);
    let text_mul_norm = normalize_implicit_mul_compact(text);
    let extracted_spans = extract_all_math_from_step(text, budget);
    for cand in candidates {
        let cand_compact = compact_ascii_lower(cand);
        let cand_mul_norm = normalize_implicit_mul_compact(cand);
        if cand_compact.is_empty() {
            continue;
        }
        if (cand_compact.len() >= 3 && text_compact.contains(&cand_compact))
            || (cand_mul_norm.len() >= 3 && text_mul_norm.contains(&cand_mul_norm))
        {
            return true;
        }
        for span in &extracted_spans {
            if is_equiv_str(span, cand, budget).equivalent {
                return true;
            }
        }
        // Token-by-token check (keep decimal dots like 0.375 intact, trim trailing sentence punctuation)
        for raw_tok in text.split(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ';' | ':' | '!' | '?' | '(' | ')' | '[' | ']' | '{' | '}')
        }) {
            let tok = raw_tok.trim_matches('.');
            if tok.is_empty() {
                continue;
            }
            if compact_ascii_lower(tok) == cand_compact {
                return true;
            }
            let has_math_payload = tok
                .bytes()
                .any(|b| b.is_ascii_digit() || matches!(b, b'/' | b'^' | b'*' | b'+'));
            if has_math_payload
                && cand.bytes().any(|b| b.is_ascii_digit() || b.is_ascii_alphabetic())
                && is_equiv_str(tok, cand, budget).equivalent
            {
                return true;
            }
        }
    }

    false
}

fn normalize_implicit_mul_compact(s: &str) -> String {
    let mut no_ws = Vec::with_capacity(s.len());
    for b in s.bytes() {
        if !b.is_ascii_whitespace() {
            no_ws.push(b.to_ascii_lowercase());
        }
    }
    let mut out = String::with_capacity(no_ws.len() + 8);
    for i in 0..no_ws.len() {
        let cur = no_ws[i];
        if i > 0 {
            let prev = no_ws[i - 1];
            let need_mul = (prev.is_ascii_digit() && cur.is_ascii_alphabetic() && cur != b'e')
                || (prev == b')' && (cur == b'(' || cur.is_ascii_alphabetic() || cur.is_ascii_digit()));
            if need_mul {
                out.push('*');
            }
        }
        out.push(cur as char);
    }
    out
}

fn check_outcome_ok(
    input: &CoachInput<'_>,
    model_clean: &str,
    ref_clean: &str,
    budget: &mut Budget,
) -> bool {
    if model_clean.is_empty() {
        return false;
    }
    let is_chem = matches!(input.domain, Some(d) if d.eq_ignore_ascii_case("chemistry"))
        || ref_clean.contains("->")
        || model_clean.contains("->");
    if is_chem {
        let eq = is_equiv_str(model_clean, ref_clean, budget).equivalent;
        if model_clean.contains("->") {
            let rxn_ok = score_chem_reaction_step(model_clean, budget).soundness >= 0.5;
            return eq && rxn_ok;
        }
        return eq;
    }

    let is_phys = matches!(input.domain, Some(d) if d.eq_ignore_ascii_case("physics"))
        || has_unit_suffix(ref_clean);
    if is_phys {
        let tol = QtyTolerance {
            rel_tol: 1e-4,
            abs_tol: 1e-6,
            check_sig_figs: false,
        };
        if is_equiv_qty_str(model_clean, ref_clean, tol, budget).equivalent {
            return true;
        }
    }

    if is_equiv_str(model_clean, ref_clean, budget).equivalent {
        return true;
    }
    if !ref_clean.contains('=') && model_clean.contains('=') {
        let m_rhs = extract_eq_rhs(model_clean);
        return is_equiv_str(m_rhs, ref_clean, budget).equivalent;
    }
    false
}

fn has_unit_suffix(s: &str) -> bool {
    let trimmed = s.trim();
    if let Some((val, unit)) = trimmed.rsplit_once(char::is_whitespace) {
        let val_has_digit = val.bytes().any(|b| b.is_ascii_digit());
        let unit_has_alpha = unit.bytes().any(|b| b.is_ascii_alphabetic());
        return val_has_digit && unit_has_alpha && !trimmed.contains('=');
    }
    false
}

fn extract_eq_rhs(s: &str) -> &str {
    if let Some((_, rhs)) = s.rsplit_once('=') {
        let r = rhs.trim();
        if !r.is_empty() {
            return r;
        }
    }
    s
}

fn is_sign_flip(model_clean: &str, ref_clean: &str, budget: &mut Budget) -> bool {
    if model_clean.is_empty() || ref_clean.is_empty() {
        return false;
    }
    let m_rhs = extract_eq_rhs(model_clean);
    let r_rhs = extract_eq_rhs(ref_clean);
    if is_equiv_str(r_rhs, "0", budget).equivalent {
        return false;
    }
    let neg_ref = format!("-({r_rhs})");
    is_equiv_str(m_rhs, &neg_ref, budget).equivalent
}

fn classify_error(
    input: &CoachInput<'_>,
    model_clean: &str,
    ref_clean: &str,
    prm_kind: Option<PrmErrorKind>,
    budget: &mut Budget,
) -> (&'static str, String, String) {
    if is_sign_flip(model_clean, ref_clean, budget) {
        return (
            "SignError",
            String::from("Final expression has the opposite sign of the valid result."),
            String::from("Check sign distribution across parentheses and when moving terms across equality."),
        );
    }

    match prm_kind {
        Some(PrmErrorKind::ConservationViolation) => (
            "ConservationViolation",
            String::from("Reaction balancing violated atom count or net charge conservation."),
            String::from("Verify element atom counts and net ionic charge match on both sides."),
        ),
        Some(PrmErrorKind::UnitMismatch) => (
            "UnitMismatch",
            String::from("Dimensional analysis or unit conversion factor failed across steps."),
            String::from("Align SI base units and check unit cancellation before simplifying."),
        ),
        Some(PrmErrorKind::DomainDropped) => (
            "DomainDropped",
            String::from("Variable division or transformation dropped part of the solution domain."),
            String::from("Factor instead of dividing by variable terms unless nonzero is guaranteed."),
        ),
        Some(PrmErrorKind::ExtraneousRoot) => (
            "ExtraneousRoot",
            String::from("Candidate root violates constraints of the original radical or log equation."),
            String::from("Substitute each candidate back into the original equation to discard false roots."),
        ),
        Some(PrmErrorKind::NoProgress) => (
            "NoProgress",
            String::from("Step repeated an identical expression without making derivation progress."),
            String::from("Apply a concrete simplification, factoring, or variable isolation rule."),
        ),
        Some(PrmErrorKind::ParseFailure) => (
            "ParseFailure",
            String::from("Derivation step could not be parsed as valid mathematics."),
            String::from("Write balanced parentheses and explicit operators cleanly on each line."),
        ),
        Some(PrmErrorKind::OffTask) => (
            "OffTask",
            String::from("Reasoning steps are unrelated to the assigned problem."),
            String::from("Start directly from the given problem variables, numbers, and equation."),
        ),
        Some(PrmErrorKind::AnswerMismatch) => (
            "AnswerMismatch",
            String::from("Final derivation result does not match the required solution."),
            String::from("Recheck arithmetic, algebraic steps, and problem conditions from the start."),
        ),
        _ => classify_by_context(input, model_clean),
    }
}

fn classify_by_context(input: &CoachInput<'_>, model_clean: &str) -> (&'static str, String, String) {
    let fam = input.family.unwrap_or("").to_ascii_lowercase();
    let dom = input.domain.unwrap_or("").to_ascii_lowercase();
    let prompt = input.problem_prompt.to_ascii_lowercase();

    if dom == "chemistry" || fam.starts_with("chem_") || model_clean.contains("->") || prompt.contains("balance the") {
        return (
            "ConservationViolation",
            String::from("Chemical stoichiometry, equilibrium, or reaction conservation failed."),
            String::from("Balance atoms and charge first, then recheck molar ratios and limiting factors."),
        );
    }
    if dom == "physics" || fam.starts_with("phys_") || fam.contains("unit") || prompt.contains("convert ") {
        return (
            "UnitMismatch",
            String::from("Physical unit scaling or dimensional formula consistency failed."),
            String::from("Convert quantities to coherent SI units before applying the physics relation."),
        );
    }
    if fam.contains("diff")
        || fam.contains("taylor")
        || fam.contains("critical2d")
        || fam.contains("grad")
        || prompt.contains("derivative")
        || prompt.contains("gradient")
        || prompt.contains("differentiate")
    {
        return (
            "DerivativeRuleError",
            String::from("Differentiation step missed a power, product, quotient, or chain factor."),
            String::from("Re-apply the product, quotient, and chain rules term by term."),
        );
    }
    if fam.contains("integrate")
        || fam.contains("integral")
        || prompt.contains("integral")
        || prompt.contains("antiderivative")
    {
        return (
            "IntegralRuleError",
            String::from("Integration step missed an antiderivative factor or bound evaluation."),
            String::from("Recheck antiderivative coefficients, substitution scaling, and definite limits."),
        );
    }
    if fam.contains("limit") || prompt.contains("limit") || prompt.contains("lim_") {
        return (
            "LimitRuleError",
            String::from("Limit evaluation mishandled indeterminate cancellation or directional sign."),
            String::from("Cancel common zero factors or inspect one-sided approach signs carefully."),
        );
    }
    if fam.contains("combinatorics")
        || fam.contains("stats")
        || fam.contains("linreg")
        || prompt.contains("probability")
        || prompt.contains("regression")
        || prompt.contains("median")
    {
        return (
            "CombinatoricsStatsError",
            String::from("Counting formula, probability weights, or statistical summary step failed."),
            String::from("Verify ordered versus unordered counts, reduced weights, or deviation sums."),
        );
    }

    (
        "AlgebraicMismatch",
        String::from("Algebraic equivalence broke between problem setup and final result."),
        String::from("Recheck term expansion, factoring, sign placement, and fraction denominators."),
    )
}

fn build_coach_prompt(
    error_kind: &str,
    first_error_step: Option<usize>,
    rule_tip: &str,
) -> String {
    let raw = match first_error_step {
        Some(idx) => {
            let ord = ordinal_word(idx);
            format!("Error at the {ord} step ({error_kind}). {rule_tip} Retry cleanly.")
        }
        None => format!("Incorrect result ({error_kind}). {rule_tip} Re-derive cleanly."),
    };
    clamp_words(&raw, 35)
}

fn detect_tir_coaching(
    input: &CoachInput<'_>,
    prm_kind: Option<PrmErrorKind>,
) -> Option<(&'static str, String, String)> {
    let fam = input.family.unwrap_or("").to_ascii_lowercase();
    let dom = input.domain.unwrap_or("").to_ascii_lowercase();
    let prompt = input.problem_prompt.to_ascii_lowercase();

    if matches!(
        prm_kind,
        Some(PrmErrorKind::AnswerMismatch) | Some(PrmErrorKind::AlgebraicMismatch)
    ) && !input.steps.iter().any(|s| s.contains("<err"))
    {
        return Some((
            if prm_kind == Some(PrmErrorKind::AnswerMismatch) {
                "AnswerMismatch"
            } else {
                "AlgebraicMismatch"
            },
            String::from("CAS command executed, but arguments or final answer mismatched."),
            String::from("Recheck CAS function arguments against the prompt and copy the exact verified <r> result into your final boxed answer."),
        ));
    }

    let (kind, tip) = if prm_kind == Some(PrmErrorKind::UnitMismatch)
        || fam == "adv_tir_recovery"
        || prompt.contains("convert ")
    {
        (
            "UnitMismatch",
            "Unit mismatch inside <c>; first call convert(value, from_unit, to_unit) to match units, then evaluate.",
        )
    } else if fam == "chem_balance_dense" || (dom == "chemistry" && prompt.contains("balance")) {
        (
            "ConservationViolation",
            "Invalid CAS syntax inside <c>; use balance_chem(reactants -> products) with exact formulas and return balanced reaction.",
        )
    } else if fam == "phys_modern_vec" || dom == "physics" {
        if prompt.contains("lorentz") || prompt.contains("magnetic") {
            (
                "ParseFailure",
                "Invalid CAS syntax inside <c>; use lorentz(q, ex, ey, ez, vx, vy, vz, bx, by, bz) cleanly.",
            )
        } else if prompt.contains("torque") || prompt.contains("angular") || prompt.contains("inertia") {
            (
                "ParseFailure",
                "Invalid CAS syntax inside <c>; use rotation(I, tau, omega0, t, ke) or rotation(I, tau, omega0, t, theta).",
            )
        } else if prompt.contains("resistor") || prompt.contains("ohm") || prompt.contains("parallel") {
            (
                "ParseFailure",
                "Invalid CAS syntax inside <c>; use resistors(r1, r2, r3) with positive numeric resistance values.",
            )
        } else if prompt.contains("work function") || prompt.contains("photoelectron") {
            (
                "ParseFailure",
                "Invalid CAS syntax inside <c>; use photoelectric(lambda_nm, phi_ev) with numeric wavelength and work function.",
            )
        } else if prompt.contains("bohr") || prompt.contains("hydrogen") {
            (
                "ParseFailure",
                "Invalid CAS syntax inside <c>; use bohr(n_init, n_final) with positive integer energy levels.",
            )
        } else if prompt.contains("relativistic") || prompt.contains("lorentz factor") {
            (
                "ParseFailure",
                "Invalid CAS syntax inside <c>; use relativity(mass_kg, beta) with dimensionless speed ratio beta.",
            )
        } else {
            (
                "UnitMismatch",
                "Invalid CAS syntax inside <c>; call convert, lorentz, rotation, resistors, photoelectric, relativity, or bohr cleanly.",
            )
        }
    } else if fam.contains("diff") || prompt.contains("differentiate") || prompt.contains("derivative") {
        (
            "DerivativeRuleError",
            "Invalid CAS syntax inside <c>; use diff(expr, var) with explicit * multiplication and balanced parentheses.",
        )
    } else if fam.contains("integrate") || prompt.contains("integrate") || prompt.contains("antiderivative") {
        (
            "IntegralRuleError",
            "Invalid CAS syntax inside <c>; use integrate(expr, var) with explicit * multiplication and balanced parentheses.",
        )
    } else if fam.contains("limit") || prompt.contains("limit") || fam.contains("critical") {
        (
            "LimitRuleError",
            "Invalid CAS syntax inside <c>; use limit(expr, var, point) or critical2d(expr, x, y).",
        )
    } else if fam.contains("complex") || fam.contains("solve") || prompt.contains("solve") {
        (
            "ParseFailure",
            "Invalid CAS syntax inside <c>; use solve(eq, var) or solve_complex(eq, var) with balanced parentheses.",
        )
    } else if fam.contains("matrix") || prompt.contains("rref") || prompt.contains("eigen") {
        (
            "ParseFailure",
            "Invalid CAS syntax inside <c>; use rref([[...]]), det([[...]]), inv([[...]]), or eig([[...]]).",
        )
    } else if fam.contains("combinatorics") || fam.contains("stats") || fam.contains("linreg") {
        (
            "CombinatoricsStatsError",
            "Invalid CAS syntax inside <c>; use comb(n, k), perm(n, k), stats(...), or linreg([x...], [y...]).",
        )
    } else if fam == "grad_pure_math" || prompt.contains("residue") || prompt.contains("sylow") || prompt.contains("groebner") || prompt.contains("jordan") {
        (
            "ParseFailure",
            "Invalid CAS syntax inside <c>; use residue(expr, z, z0), contour_int(num, den, x), sylow(order), asymptotic(expr, x), or groebner(p1; p2, x, y).",
        )
    } else if fam == "grad_multivar_vec" || prompt.contains("curl") || prompt.contains("laplacian") || prompt.contains("lagrange") {
        (
            "ParseFailure",
            "Invalid CAS syntax inside <c>; use curl(fx, fy, fz, x, y, z), laplacian(f, x, y, z), or lagrange2d(f, g, x, y).",
        )
    } else if fam == "grad_transforms_pde" || prompt.contains("laplace") || prompt.contains("pde") || prompt.contains("matrix exp") {
        (
            "ParseFailure",
            "Invalid CAS syntax inside <c>; use laplace(f, t, s), inv_laplace(F, s, t), expm2(a, b, c, d, t), or pde_mode(heat|wave|laplace, param, L, n).",
        )
    } else if fam == "grad_phys_theoretical" || prompt.contains("lagrangian") || prompt.contains("hamiltonian") || prompt.contains("poisson") || prompt.contains("minkowski") || prompt.contains("partition") {
        (
            "ParseFailure",
            "Invalid CAS syntax inside <c>; use euler_lagrange(L, q, dq, t), hamiltonian(L, dq, p), poisson(f, g, q, p), or minkowski(...).",
        )
    } else if fam == "grad_chem_quantum" || prompt.contains("huckel") || prompt.contains("point group") || prompt.contains("eyring") {
        (
            "ParseFailure",
            "Invalid CAS syntax inside <c>; use huckel(linear|cyclic, n), point_group(group, c1, c2, ...), or eyring(T_K, dG_kJ).",
        )
    } else {
        (
            "ParseFailure",
            "Invalid CAS syntax inside <c>; call one valid CAS function with balanced parentheses and return exact output.",
        )
    };

    Some((
        kind,
        String::from("CAS command or syntax inside <c> failed validation or execution."),
        String::from(tip),
    ))
}

fn ordinal_word(idx: usize) -> &'static str {
    match idx {
        0 => "first",
        1 => "second",
        2 => "third",
        3 => "fourth",
        4 => "fifth",
        5 => "sixth",
        6 => "seventh",
        7 => "eighth",
        8 => "ninth",
        9 => "tenth",
        _ => "marked",
    }
}

fn clamp_words(s: &str, max_words: usize) -> String {
    let mut out = String::with_capacity(s.len());
    for (i, w) in s.split_whitespace().take(max_words).enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(w);
    }
    out
}

fn compact_ascii_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if !ch.is_whitespace() {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

pub(crate) fn json_escape(s: &str) -> String {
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
