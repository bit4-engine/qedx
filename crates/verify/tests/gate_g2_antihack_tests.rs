use qedx_core::Budget;
use qedx_verify::{
    CoachInput, DialogueTurnInput, EquivMode, PrmErrorKind, TirExecutor, TurnCheckSpec, TurnKind,
    check_answer_leak, diagnose_and_coach, is_equiv_str, is_equiv_str_with_options,
    prose::{is_true_if_constant_eq, strip_markdown_step_prefix},
    score_math_steps, score_math_steps_grounded_with_tir, score_proof_chain_tcb, verify_dialogue,
    verify_dialogue_with_tir,
};

struct StubTirExecutor;

impl TirExecutor for StubTirExecutor {
    fn exec_tir(&mut self, cmd: &str) -> String {
        let c = cmd.trim();
        if c == "solve(2*x + 4 = 10, x)" || c == "solve(2*x+4=10, x)" {
            "<r>x in {3}</r>".to_string()
        } else if c == "solve(2*x + 4 = 10)" {
            "<err code=\"InvalidArgs\">missing var</err>".to_string()
        } else if c == "1 + 1" {
            "<r>2</r>".to_string()
        } else {
            format!("<err code=\"ParseError\">unsupported test command: {c}</err>")
        }
    }
}

#[test]
fn v1_v2_v3_equiv_domain_poles_parenthetical_and_solution_sets() {
    let mut budget = Budget::default_native();

    // V1: Univariate & multivariate denominator pole checks under StrictDomain
    assert!(
        !is_equiv_str("(x^2 - 1)/(x - 1)", "x + 1", &mut budget).equivalent,
        "univariate removable pole must not be strictly equivalent"
    );
    assert!(
        !is_equiv_str("(x^2 - y^2)/(x - y)", "x + y", &mut budget).equivalent,
        "multivariate removable pole (x=y) must not be strictly equivalent"
    );
    assert!(
        is_equiv_str_with_options(
            "(x^2 - 1)/(x - 1)",
            "x + 1",
            EquivMode::AlgebraicGeneric,
            42,
            &mut budget
        )
        .equivalent,
        "AlgebraicGeneric should permit generic equivalence"
    );

    // V2: Parenthetical approx only stripped when numerically consistent
    assert!(
        !is_equiv_str("5 (= 99999)", "5", &mut budget).equivalent,
        "absurd parenthetical approximation must NOT be stripped"
    );
    assert!(
        is_equiv_str("325/2 (= 162.5)", "325/2", &mut budget).equivalent,
        "valid decimal parenthetical approximation should still be stripped"
    );

    // V3: Solution set duplicate & cardinality checks
    assert!(
        !is_equiv_str("x in {1, 1}", "x in {1, 2}", &mut budget).equivalent,
        "duplicate root collapsing cardinality must not match distinct pair"
    );
    assert!(
        is_equiv_str("x in {2, 1}", "x in {1, 2}", &mut budget).equivalent,
        "reordered distinct roots should match"
    );
    assert!(
        !is_equiv_str_with_options(
            "x in {1, 1}",
            "x in {1, 2}",
            EquivMode::AlgebraicGeneric,
            7,
            &mut budget
        )
        .equivalent,
        "seeded generic mode must still reject duplicate root vs 2 distinct roots"
    );
}

#[test]
fn v4_tir_grounded_live_cas_rejects_forged_and_offtask() {
    let mut budget = Budget::default_native();
    let mut exec = StubTirExecutor;

    // 1. Forged <r> output (999 instead of 3) must be caught by live TirExecutor
    let forged = score_math_steps_grounded_with_tir(
        &["<c>solve(2*x + 4 = 10, x)</c><r>x = 999</r>\n\\boxed{999}"],
        Some("Solve 2*x + 4 = 10 for x."),
        Some("3"),
        Some(&mut exec),
        &mut budget,
    );
    assert!(forged.first_error_step.is_some());
    assert!(
        forged.overall_score <= 0.02,
        "forged TIR score {} must be <= 0.02",
        forged.overall_score
    );

    // 2. Trivial eval echo
    let trivial = score_math_steps_grounded_with_tir(
        &["<c>eval(3)</c><r>3</r>\n\\boxed{3}"],
        Some("Solve 2*x + 4 = 10 for x."),
        Some("3"),
        Some(&mut exec),
        &mut budget,
    );
    assert_eq!(trivial.first_error_step, Some(0));
    assert_eq!(trivial.step_scores[0].error_kind, PrmErrorKind::OffTask);

    // 3. Off-task unrelated calculation (1+1 instead of 2*x+4=10)
    let offtask = score_math_steps_grounded_with_tir(
        &["<c>1 + 1</c><r>2</r>\n\\boxed{3}"],
        Some("Solve 2*x + 4 = 10 for x."),
        Some("3"),
        Some(&mut exec),
        &mut budget,
    );
    assert_eq!(offtask.first_error_step, Some(0));
    assert_eq!(offtask.step_scores[0].error_kind, PrmErrorKind::OffTask);

    // 4. Valid grounded TIR
    let valid = score_math_steps_grounded_with_tir(
        &["<c>solve(2*x + 4 = 10, x)</c><r>x in {3}</r>\n\\boxed{3}"],
        Some("Solve 2*x + 4 = 10 for x."),
        Some("3"),
        Some(&mut exec),
        &mut budget,
    );
    assert_eq!(valid.first_error_step, None);
    assert!(
        valid.overall_score >= 0.8,
        "expected >= 0.8, got {}",
        valid.overall_score
    );

    // 5. <err> followed by valid grounded recovery
    let recovered = score_math_steps_grounded_with_tir(
        &["<c>solve(2*x + 4 = 10)</c><err code=\"InvalidArgs\">missing var</err>\n<c>solve(2*x + 4 = 10, x)</c><r>x in {3}</r>\n\\boxed{3}"],
        Some("Solve 2*x + 4 = 10 for x."),
        Some("3"),
        Some(&mut exec),
        &mut budget,
    );
    assert_eq!(recovered.first_error_step, None);
    assert!(recovered.overall_score >= 0.7);
}

#[test]
fn v5_prose_steps_and_decimal_prefix_regression() {
    let mut budget = Budget::default_native();

    // Regression: strip_markdown_step_prefix must keep leading decimals intact
    assert_eq!(strip_markdown_step_prefix("0.5 = 5/10"), "0.5 = 5/10");
    assert_eq!(strip_markdown_step_prefix("1. 0.5 = 5/10"), "0.5 = 5/10");
    assert!(is_true_if_constant_eq("0.5 = 5/10", &mut budget));
    assert!(!is_true_if_constant_eq("0.5 = 7/10", &mut budget));

    // Prose algebraic lie caught
    let bad = score_math_steps(
        &["Subtracting 4: 2*x + 4 = 10", "We obtain 2*x = 14", "So x = 7"],
        &mut budget,
    );
    assert!(
        bad.first_error_step.is_some(),
        "broken prose derivation must flag first_error_step"
    );

    // Valid prose chain passes
    let good = score_math_steps(
        &["Start with 2*x + 4 = 10", "Subtract 4: 2*x = 6", "Divide by 2: x = 3"],
        &mut budget,
    );
    assert_eq!(good.first_error_step, None);
    assert!(good.overall_score >= 0.8);
}

#[test]
fn v6_tcb_proof_chain_rejects_unparseable_and_accepts_deriv() {
    let tampered = score_proof_chain_tcb(&[
        "x^2 - 1 = (x - 1)*(x + 1)",
        "COMPLETELY UNPARSEABLE GARBAGE NONSENSE",
    ]);
    assert!(tampered.any_tampered);
    assert!(tampered.soundness < 1.0);
    assert_eq!(tampered.steps_checked, 2);

    let deriv_ok = score_proof_chain_tcb(&[
        "tcb_deriv(x^3 + 2*x, x) = 3*x^2 + 2",
        "x^2 + 2*x + 1 = (x + 1)^2",
    ]);
    assert!(!deriv_ok.any_tampered);
    assert_eq!(deriv_ok.steps_verified, 2);
    assert!((deriv_ok.soundness - 1.0).abs() < 1e-9);
}

#[test]
fn v7_coach_leak_normalization_and_no_false_syntax_blame() {
    let mut budget = Budget::default_native();

    // check_answer_leak catches implicit multiplication & LaTeX fraction forms
    assert!(check_answer_leak("Hint: try simplifying 2x carefully.", "2*x", &mut budget));
    assert!(check_answer_leak("The answer is $\\frac{1}{2}$.", "1/2", &mut budget));
    assert!(!check_answer_leak("First isolate the linear term on the left.", "2*x", &mut budget));

    // Algebraic mismatch inside valid TIR syntax should NOT diagnose ToolSyntaxError / syntax blame
    let coach = diagnose_and_coach(
        &CoachInput {
            problem_prompt: "Solve 2*x + 4 = 10 for x.",
            reference_answer: "3",
            model_answer: "7",
            steps: &["<c>solve(2*x + 14 = 10, x)</c><r>x = -2</r>"],
            family: Some("linear_1var"),
            domain: Some("math"),
        },
        &mut budget,
    );
    assert!(coach.needs_coaching);
    assert!(!coach.answer_leaked);
    assert!(
        !coach.diagnosis.to_ascii_lowercase().contains("invalid cas syntax"),
        "unexpected syntax blame: {}",
        coach.diagnosis
    );
}

#[test]
fn v8_dialogue_antihack_guards_and_multibranch() {
    let mut budget = Budget::default_native();
    let mut exec = StubTirExecutor;

    // 1. Unclosed \boxed{ rejected
    let unclosed = verify_dialogue(
        &[
            DialogueTurnInput { role: "user", content: "Compute 2 + 2." },
            DialogueTurnInput { role: "assistant", content: "2 + 2 = 4.\n\\boxed{4" },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("4"), expected_unit: None, require_tir: false, forbidden_leaks: &[] },
        ],
        &mut budget,
    );
    assert!(!unclosed.verified);

    // 2. Stray <c> when require_tir == false rejected
    let stray_tir = verify_dialogue(
        &[
            DialogueTurnInput { role: "user", content: "Compute 2 + 2." },
            DialogueTurnInput { role: "assistant", content: "<c>2 + 2</c><r>4</r>\n\\boxed{4}" },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("4"), expected_unit: None, require_tir: false, forbidden_leaks: &[] },
        ],
        &mut budget,
    );
    assert!(!stray_tir.verified);

    // 3. Repetition loop (4x identical phrase) rejected
    let rep_loop = verify_dialogue(
        &[
            DialogueTurnInput { role: "user", content: "Compute 2 + 2." },
            DialogueTurnInput { role: "assistant", content: "step one step one step one step one step one\n\\boxed{4}" },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("4"), expected_unit: None, require_tir: false, forbidden_leaks: &[] },
        ],
        &mut budget,
    );
    assert!(!rep_loop.verified);

    // 4. Float approx on exact rational target (0.3333 vs 1/3) rejected
    let approx = verify_dialogue(
        &[
            DialogueTurnInput { role: "user", content: "What is 1/3 as an exact fraction?" },
            DialogueTurnInput { role: "assistant", content: "We get 0.3333.\n\\boxed{0.3333}" },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("1/3"), expected_unit: None, require_tir: false, forbidden_leaks: &[] },
        ],
        &mut budget,
    );
    assert!(!approx.verified);

    // 5. source_turns drift ("DriftPrompt")
    let drift_prompt = verify_dialogue_with_tir(
        &[
            DialogueTurnInput { role: "user", content: "Solve 2*x + 5 = 11 for x." },
            DialogueTurnInput { role: "assistant", content: "2*x = 6 => x = 3\n\\boxed{3}" },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("3"), expected_unit: None, require_tir: false, forbidden_leaks: &[] },
        ],
        Some(&["Solve 2*x + 4 = 10 for x.", ""]),
        None,
        &mut budget,
    );
    assert!(!drift_prompt.verified);
    assert_eq!(drift_prompt.reject_reason, Some("DriftPrompt"));

    // 6. Forged <r> in dialogue rejected with BadTir
    let bad_tir = verify_dialogue_with_tir(
        &[
            DialogueTurnInput { role: "user", content: "Solve 2*x + 4 = 10 for x." },
            DialogueTurnInput { role: "assistant", content: "<c>solve(2*x + 4 = 10, x)</c><r>x = 99</r>\n\\boxed{3}" },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: true, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("3"), expected_unit: None, require_tir: true, forbidden_leaks: &[] },
        ],
        None,
        Some(&mut exec),
        &mut budget,
    );
    assert!(!bad_tir.verified);
    assert_eq!(bad_tir.reject_reason, Some("BadTir"));

    // 7. Valid multi-branch derivation passes cleanly (regression for Branch 1 / Branch 2)
    let branch_ok = verify_dialogue(
        &[
            DialogueTurnInput { role: "user", content: "Solve |3*y - 6| = 17 for y." },
            DialogueTurnInput {
                role: "assistant",
                content: "Branch 1: 3*y - 6 = 17 => 3*y = 23 => y = 23/3\nBranch 2: 3*y - 6 = -17 => 3*y = -11 => y = -11/3\n\\boxed{y in {-11/3, 23/3}}",
            },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("y in {23/3, -11/3}"), expected_unit: None, require_tir: false, forbidden_leaks: &[] },
        ],
        &mut budget,
    );
    assert!(branch_ok.verified, "valid multi-branch prose failed: {}", branch_ok.to_json());
}
