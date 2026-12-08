use qedx_core::Budget;
use qedx_verify::{CoachInput, check_answer_leak, diagnose_and_coach};

#[test]
fn coach_detects_sign_derivative_unit_chem_domain_and_clean_pass() {
    let mut budget = Budget::default_native();

    // 1. Correct derivation -> needs_coaching == false
    let ok_rep = diagnose_and_coach(
        &CoachInput {
            problem_prompt: "Expand (x + 2)^2",
            reference_answer: "x^2 + 4*x + 4",
            model_answer: "(x + 2)^2 = x^2 + 4*x + 4",
            steps: &["(x + 2)^2", "x^2 + 2*x + 2*x + 4", "x^2 + 4*x + 4"],
            family: Some("poly_expand_factor"),
            domain: Some("math"),
        },
        &mut budget,
    );
    assert!(!ok_rep.needs_coaching);
    assert_eq!(ok_rep.error_kind, "None");
    assert!(!ok_rep.answer_leaked);

    // 2. Sign flip error
    let sign_rep = diagnose_and_coach(
        &CoachInput {
            problem_prompt: "Compute 3 - 10",
            reference_answer: "-7",
            model_answer: "7",
            steps: &["3 - 10", "7"],
            family: Some("exact_frac_chain"),
            domain: Some("math"),
        },
        &mut budget,
    );
    assert!(sign_rep.needs_coaching);
    assert_eq!(sign_rep.error_kind, "SignError");
    assert_eq!(sign_rep.first_error_step, Some(0));
    assert!(!sign_rep.answer_leaked);
    assert!(sign_rep.coach_prompt.split_whitespace().count() <= 35);

    // 3. Derivative rule error
    let deriv_rep = diagnose_and_coach(
        &CoachInput {
            problem_prompt: "Find the derivative d/dx (x^3 + 2*x)",
            reference_answer: "3*x^2 + 2",
            model_answer: "x^2 + 2",
            steps: &[],
            family: Some("diff_dense"),
            domain: Some("math"),
        },
        &mut budget,
    );
    assert!(deriv_rep.needs_coaching);
    assert_eq!(deriv_rep.error_kind, "DerivativeRuleError");
    assert!(!deriv_rep.answer_leaked);
    assert!(deriv_rep.coach_prompt.split_whitespace().count() <= 35);

    // 4. Unit mismatch error
    let unit_rep = diagnose_and_coach(
        &CoachInput {
            problem_prompt: "Convert 216 km/h to m/s",
            reference_answer: "60 m/s",
            model_answer: "21.6 m/s",
            steps: &[],
            family: Some("phys_units_dense"),
            domain: Some("physics"),
        },
        &mut budget,
    );
    assert!(unit_rep.needs_coaching);
    assert_eq!(unit_rep.error_kind, "UnitMismatch");
    assert!(!unit_rep.answer_leaked);

    // 5. Chemistry conservation error
    let chem_rep = diagnose_and_coach(
        &CoachInput {
            problem_prompt: "Balance the reaction H2 + O2 -> H2O",
            reference_answer: "2 H2 + O2 -> 2 H2O",
            model_answer: "H2 + O2 -> H2O",
            steps: &[],
            family: Some("chem_balance_dense"),
            domain: Some("chemistry"),
        },
        &mut budget,
    );
    assert!(chem_rep.needs_coaching);
    assert_eq!(chem_rep.error_kind, "ConservationViolation");
    assert!(!chem_rep.answer_leaked);

    // 6. Extraneous root / domain error via PRM steps
    let rad_rep = diagnose_and_coach(
        &CoachInput {
            problem_prompt: "Solve sqrt(x + 3) + sqrt(x) = 3",
            reference_answer: "1",
            model_answer: "{1, 4}",
            steps: &["sqrt(x + 3) = 3 - sqrt(x)", "x = 1", "x = 1"],
            family: Some("v07_rational_gcd_radical"),
            domain: Some("math"),
        },
        &mut budget,
    );
    assert!(rad_rep.needs_coaching);
    assert!(!rad_rep.answer_leaked);
    assert!(!rad_rep.coach_prompt.contains("<think>"));
    assert!(!rad_rep.coach_prompt.contains("\\boxed{"));

    // 7. JSON serialization schema check
    let j = sign_rep.to_json();
    for key in [
        "\"needs_coaching\":true",
        "\"error_kind\":\"SignError\"",
        "\"first_error_step\":0",
        "\"diagnosis\":",
        "\"rule_tip\":",
        "\"coach_prompt\":",
        "\"answer_leaked\":false",
    ] {
        assert!(j.contains(key), "missing key {key} in {j}");
    }
}

#[test]
fn anti_leak_gate_catches_direct_and_equivalent_leaks_across_answers() {
    let mut budget = Budget::default_native();

    // Direct leak check verifies detector works
    assert!(check_answer_leak("The result simplifies to 3/8.", "3/8", &mut budget));
    assert!(check_answer_leak("Try writing 0.375 instead.", "3/8", &mut budget));
    assert!(check_answer_leak("Check <think>x=2</think>", "5", &mut budget));
    assert!(check_answer_leak("Put \\boxed{y} here", "5", &mut budget));
    assert!(!check_answer_leak(
        "Error at the second step (AlgebraicMismatch). Recheck signs.",
        "2",
        &mut budget
    ));

    // Stress diagnose_and_coach over tricky single-digit, negative, fraction, and symbolic answers
    for (ref_ans, bad_ans) in [
        ("1", "2"),
        ("2", "3"),
        ("e", "1"),
        ("-5", "5"),
        ("3/8", "1/2"),
        ("x^2 + 4*x + 4", "x^2 + 4"),
        ("2 H2 + O2 -> 2 H2O", "H2 + O2 -> H2O"),
    ] {
        let rep = diagnose_and_coach(
            &CoachInput {
                problem_prompt: "Solve carefully",
                reference_answer: ref_ans,
                model_answer: bad_ans,
                steps: &["step_a", "step_b"],
                family: None,
                domain: None,
            },
            &mut budget,
        );
        assert!(rep.needs_coaching);
        assert!(!rep.answer_leaked, "leaked for ref={ref_ans}: {:?}", rep);
        assert!(
            rep.coach_prompt.split_whitespace().count() <= 35,
            "coach_prompt too long for ref={ref_ans}: {}",
            rep.coach_prompt
        );
    }
}

#[test]
fn tir_coach_targets_exact_cas_command_under_25_words_zero_leak() {
    let mut budget = Budget::default_native();

    for (family, domain, prompt, reference, expected_kw) in [
        (
            "chem_balance_dense",
            "chemistry",
            "Balance the chemical reaction with smallest positive integers: Al + HCl -> AlCl3 + H2",
            "2 Al + 6 HCl -> 2 AlCl3 + 3 H2",
            "balance_chem(",
        ),
        (
            "phys_modern_vec",
            "physics",
            "A charge q = 2 C moves at v = [0, 3, 0] m/s in fields E = [1, 0, 0] V/m and B = [0, 0, 4] T. Find the Lorentz force vector F.",
            "[26, 0, 0] N",
            "lorentz(",
        ),
        (
            "diff_dense",
            "math",
            "Differentiate with respect to x: f(x) = x^3 + 2*x",
            "3*x^2 + 2",
            "diff(",
        ),
        (
            "adv_tir_recovery",
            "physics",
            "A car travels at 108 km/h for 19 s. How many meters does it cover?",
            "570 m",
            "convert(",
        ),
    ] {
        let rep = diagnose_and_coach(
            &CoachInput {
                problem_prompt: prompt,
                reference_answer: reference,
                model_answer: "10",
                steps: &["<c>power theory;</c>", "\\boxed{10}"],
                family: Some(family),
                domain: Some(domain),
            },
            &mut budget,
        );
        assert!(rep.needs_coaching, "expected coaching for {family}");
        assert!(!rep.answer_leaked, "leaked for {family}: {:?}", rep);
        assert!(!rep.coach_prompt.contains("<think>") && !rep.coach_prompt.contains("\\boxed{"));
        let wc = rep.coach_prompt.split_whitespace().count();
        assert!(wc <= 25, "TIR coach exceeded 25 words ({wc}): {}", rep.coach_prompt);
        assert!(
            rep.coach_prompt.contains(expected_kw),
            "expected '{expected_kw}' in TIR coach prompt: {}",
            rep.coach_prompt
        );
    }
}
