use qedx_core::Budget;
use qedx_verify::{
    EquivMode, PrmErrorKind, QtyTolerance, is_equiv_qty_str, is_equiv_str,
    is_equiv_str_with_options, score_chem_reaction_step, score_math_steps,
    score_math_steps_grounded,
};

#[test]
fn rlvr_equivalence_and_anti_reward_hacking() {
    let mut budget = Budget::default_native();

    // Boxed LaTeX + fraction + like-term equivalence
    assert!(is_equiv_str(r"\boxed{\frac12 x + \frac13 x}", "5/6 * x", &mut budget).equivalent);
    // Distributive expansion equivalence
    assert!(is_equiv_str("(x + 1)*(x - 1)", "x^2 - 1", &mut budget).equivalent);
    assert!(is_equiv_str("(x + 2)^3", "x^3 + 6*x^2 + 12*x + 8", &mut budget).equivalent);

    // Unordered solution sets
    assert!(is_equiv_str("x in {2, 1/3}", r"\boxed{1/3, 2}", &mut budget).equivalent);

    // Anti-reward-hacking: branch cuts & domain mismatches MUST return false!
    assert!(!is_equiv_str("sqrt(x^2)", "x", &mut budget).equivalent);
    assert!(!is_equiv_str("ln(a * b)", "ln(a) + ln(b)", &mut budget).equivalent);
    assert!(!is_equiv_str("x + 1", "x + 2", &mut budget).equivalent);

    // Removable singularity: StrictDomain rejects at x = 1, AlgebraicGeneric accepts!
    assert!(!is_equiv_str("(x^2 - 1)/(x - 1)", "x + 1", &mut budget).equivalent);
    assert!(
        is_equiv_str_with_options(
            "(x^2 - 1)/(x - 1)",
            "x + 1",
            EquivMode::AlgebraicGeneric,
            0,
            &mut budget,
        )
        .equivalent
    );

    // Complex numbers and Euler's identity
    assert!(is_equiv_str("exp(i*pi)", "-1", &mut budget).equivalent);
    assert!(is_equiv_str("(1 + i)^2", "2*i", &mut budget).equivalent);
    assert!(!is_equiv_str("(1 + i)^2", "-2*i", &mut budget).equivalent);

    // Seeded multi-variable equivalence
    assert!(
        is_equiv_str_with_options(
            "(x + y)^2",
            "x^2 + 2*x*y + y^2",
            EquivMode::StrictDomain,
            99,
            &mut budget,
        )
        .equivalent
    );
}

#[test]
fn quantity_equivalence_units_affine_and_sig_figs() {
    let mut budget = Budget::default_native();
    let exact = QtyTolerance::exact();

    assert!(is_equiv_qty_str("1000 m", "1 km", exact, &mut budget).equivalent);
    assert!(is_equiv_qty_str("25 °C", "298.15 K", exact, &mut budget).equivalent);
    assert!(is_equiv_qty_str("72 km/h", "20 m/s", exact, &mut budget).equivalent);
    assert!(is_equiv_qty_str("1 J", "1 kg*m^2/s^2", exact, &mut budget).equivalent);
    assert!(!is_equiv_qty_str("1 m", "1 s", exact, &mut budget).equivalent);

    // Significant figure check
    let sig = QtyTolerance {
        rel_tol: 1e-3,
        abs_tol: 1e-9,
        check_sig_figs: true,
    };
    assert!(!is_equiv_qty_str("2.50 m", "2.5 m", sig, &mut budget).equivalent);
    assert!(is_equiv_qty_str("2.50 m", "0.00250 km", sig, &mut budget).equivalent);
}

#[test]
fn prm_detects_first_error_step_extraneous_roots_and_chem_conservation() {
    let mut budget = Budget::default_native();

    // Clean valid trace
    let good = score_math_steps(&["2*x + 4 = 10", "2*x = 6", "x = 3"], &mut budget);
    assert_eq!(good.first_error_step, None);
    assert!(good.overall_score > 0.7);

    // Sign mistake at step 1 -> 2
    let bad = score_math_steps(&["2*x + 4 = 10", "2*x = 14", "x = 7"], &mut budget);
    assert_eq!(bad.first_error_step, Some(0));

    // Extraneous root introduced by squaring x = 3 -> x^2 = 9
    let ext = score_math_steps(&["x = 3", "x^2 = 9"], &mut budget);
    assert_eq!(ext.first_error_step, Some(0));
    assert_eq!(ext.step_scores[0].error_kind, PrmErrorKind::ExtraneousRoot);

    // Redundant no-op step and insufficient-step traces receive zero PRM reward (anti-reward-hacking)
    let noop = score_math_steps(&["x + 1", "x + 1"], &mut budget);
    assert_eq!(noop.step_scores[0].error_kind, PrmErrorKind::NoProgress);
    assert_eq!(noop.step_scores[0].progress, 0.0);
    assert_eq!(noop.overall_score, 0.0);

    let single = score_math_steps(&["x = 3"], &mut budget);
    assert_eq!(single.overall_score, 0.0);
    let empty = score_math_steps(&[], &mut budget);
    assert_eq!(empty.overall_score, 0.0);

    // Chemistry conservation check
    let chem_ok = score_chem_reaction_step("MnO4^- + 5 Fe^2+ + 8 H^+ -> Mn^2+ + 5 Fe^3+ + 4 H2O", &mut budget);
    assert_eq!(chem_ok.soundness, 1.0);
    assert_eq!(chem_ok.error_kind, PrmErrorKind::None);

    let chem_bad = score_chem_reaction_step("H2 + O2 -> H2O", &mut budget);
    assert_eq!(chem_bad.soundness, 0.0);
    assert_eq!(chem_bad.error_kind, PrmErrorKind::ConservationViolation);

    // BUG Q2 regression: grounded PRM rejects off-task reward hacking ("x = 1 + 1 -> x = 2" on 4th-order ODE)
    let hacked = score_math_steps_grounded(
        &["x = 1 + 1", "x = 2"],
        Some("Solve the ODE y'''' - 16*y = 0"),
        Some("c1*exp(2*t) + c2*exp(-2*t) + c3*cos(2*t) + c4*sin(2*t)"),
        &mut budget,
    );
    assert_eq!(hacked.overall_score, 0.0);
    assert_eq!(hacked.first_error_step, Some(0));
    assert_eq!(hacked.step_scores[0].error_kind, PrmErrorKind::OffTask);

    let on_task_wrong_end = score_math_steps_grounded(
        &["2*x + 4 = 10", "2*x = 6"],
        Some("Solve 2*x + 4 = 10 for x"),
        Some("3"),
        &mut budget,
    );
    assert!(on_task_wrong_end.overall_score <= 0.15);
    assert_eq!(on_task_wrong_end.step_scores[0].error_kind, PrmErrorKind::AnswerMismatch);

    let grounded_ok = score_math_steps_grounded(
        &["2*x + 4 = 10", "2*x = 6", "x = 3"],
        Some("Solve 2*x + 4 = 10 for x"),
        Some("3"),
        &mut budget,
    );
    assert!(grounded_ok.overall_score > 0.85, "grounded_ok={grounded_ok:?}");
    assert_eq!(grounded_ok.first_error_step, None);
}

#[test]
fn bug_q4_and_q6_structured_equiv_and_multi_root_prm() {
    let mut budget = Budget::default_native();

    // BUG Q4: parenthetical annotations & unit quantities inside is_equiv_str
    assert!(is_equiv_str("325/2 (= 162.5) m/s", "162.5 m/s", &mut budget).equivalent);
    assert!(is_equiv_str("1764/5 (= 352.8) km/h", "98 m/s", &mut budget).equivalent);
    assert!(is_equiv_str("1000 m", "1 km", &mut budget).equivalent);

    // Bracketed vectors/matrices with trailing units, coordinate tuple sets, semicolon records
    assert!(is_equiv_str("[4, -13, 38] N", "[4, -13, 38] N", &mut budget).equivalent);
    assert!(is_equiv_str("[[1, 2], [3, 4]]", "[[2/2, 4/2], [6/2, 8/2]]", &mut budget).equivalent);
    assert!(is_equiv_str("(3, 5), (5, 3)", "(5, 3), (3, 5)", &mut budget).equivalent);
    assert!(
        is_equiv_str(
            "(-7, -9): saddle; (2, 1): local_min",
            "(2, 1): local_min; (-7, -9): saddle",
            &mut budget
        )
        .equivalent
    );

    // Modular congruences, chemistry reactions, non-parseable structured verdicts
    assert!(is_equiv_str("17 (mod 23)", "40 (mod 23)", &mut budget).equivalent);
    assert!(!is_equiv_str("18 (mod 23)", "40 (mod 23)", &mut budget).equivalent);
    assert!(is_equiv_str("2 H2 + O2 -> 2 H2O", "O2 + 2 H2 -> 2 H2O", &mut budget).equivalent);
    assert!(!is_equiv_str("H2 + O2 -> H2O", "2 H2 + O2 -> 2 H2O", &mut budget).equivalent);
    assert!(is_equiv_str("False (counterexample: x = 1)", "False (counterexample: x = 1)", &mut budget).equivalent);
    assert!(!is_equiv_str("True", "False (counterexample: x = 1)", &mut budget).equivalent);

    // Ensure algebraic mismatch is still rejected strictly
    assert!(!is_equiv_str("(x + 1)^2", "x^2 + 1", &mut budget).equivalent);

    // BUG Q6: multi-root step transitions in PRM
    let multi_ok = score_math_steps_grounded(
        &["x^2 - 5*x + 6 = 0", "(x - 2)*(x - 3) = 0", "x = 2, 3"],
        Some("Solve x^2 - 5*x + 6 = 0"),
        Some("x in {2, 3}"),
        &mut budget,
    );
    assert!(multi_ok.overall_score > 0.85, "multi_ok={multi_ok:?}");
    assert_eq!(multi_ok.first_error_step, None);

    let multi_bad = score_math_steps_grounded(
        &["x^2 - 5*x + 6 = 0", "(x - 2)*(x - 3) = 0", "x = 2, 3, 4"],
        Some("Solve x^2 - 5*x + 6 = 0"),
        Some("x in {2, 3}"),
        &mut budget,
    );
    assert_eq!(multi_bad.first_error_step, Some(1));
    assert_eq!(multi_bad.step_scores[1].error_kind, PrmErrorKind::ExtraneousRoot);

    // BUG Q11: single-root assignment & percentage equivalences
    assert!(is_equiv_str("x = 3", "3", &mut budget).equivalent);
    assert!(is_equiv_str("3", "x = 3", &mut budget).equivalent);
    assert!(!is_equiv_str("x = 3", "4", &mut budget).equivalent);
    assert!(!is_equiv_str("x = 3", "x", &mut budget).equivalent);
    assert!(!is_equiv_str("x = 2", "x = 3", &mut budget).equivalent);
    assert!(is_equiv_str("25%", "0.25", &mut budget).equivalent);
    assert!(is_equiv_str("25 %", "1/4", &mut budget).equivalent);
    assert!(!is_equiv_str("25%", "0.26", &mut budget).equivalent);

    // v0.7.1 TIR-native score_prm checks
    let tir_ok = score_math_steps_grounded(
        &["Let's evaluate using the exact computation engine:\n<c>diff(x^3 + 2*x, x)</c><r>3*x^2 + 2</r>\n\\boxed{3*x^2 + 2}"],
        Some("Differentiate with respect to x: f(x) = x^3 + 2*x"),
        Some("3*x^2 + 2"),
        &mut budget,
    );
    assert!(tir_ok.overall_score > 0.5, "tir_ok={tir_ok:?}");
    assert_eq!(tir_ok.first_error_step, None);

    let tir_rec = score_math_steps_grounded(
        &[
            "<c>add(108 km/h, 19 s)</c><err code=\"UnitMismatch\">cannot combine L·T^-1 with T</err>",
            "<c>convert(108, km/h, m/s)</c><r>30 m/s</r>",
            "<c>30 * 19</c><r>570</r>",
            "\\boxed{570 m}",
        ],
        Some("A car travels at 108 km/h for 19 s. How many meters does it cover?"),
        Some("570 m"),
        &mut budget,
    );
    assert!(tir_rec.overall_score > 0.5, "tir_rec={tir_rec:?}");
    assert_eq!(tir_rec.first_error_step, None);

    let tir_offtask = score_math_steps_grounded(
        &["<c>1 + 1</c><r>2</r>\n\\boxed{2}"],
        Some("Solve the ODE y'''' - 16*y = 0"),
        Some("c1*exp(2*t) + c2*exp(-2*t)"),
        &mut budget,
    );
    assert_eq!(tir_offtask.overall_score, 0.0);
    assert_eq!(tir_offtask.first_error_step, Some(0));
    assert_eq!(tir_offtask.step_scores[0].error_kind, PrmErrorKind::OffTask);

    let tir_chem_offtask = score_math_steps_grounded(
        &["<c>1 + 1</c><r>2</r>\n\\boxed{2}"],
        Some("Balance the chemical reaction: Al + HCl -> AlCl3 + H2"),
        Some("2 Al + 6 HCl -> 2 AlCl3 + 3 H2"),
        &mut budget,
    );
    assert_eq!(tir_chem_offtask.overall_score, 0.0);
    assert_eq!(tir_chem_offtask.first_error_step, Some(0));
    assert_eq!(tir_chem_offtask.step_scores[0].error_kind, PrmErrorKind::OffTask);

    let tir_bad_cmd = score_math_steps_grounded(
        &["<c>power theory;</c>", "\\boxed{10}"],
        Some("Find equivalent resistance R_eq for R1 = 6 Ohm, R2 = 3 Ohm, R3 = 8 Ohm."),
        Some("10 Ohm"),
        &mut budget,
    );
    assert_eq!(tir_bad_cmd.overall_score, 0.0);
    assert_eq!(tir_bad_cmd.first_error_step, Some(0));

    let tir_wrong_final = score_math_steps_grounded(
        &["<c>diff(x^3 + 2*x, x)</c><r>3*x^2 + 2</r>\n\\boxed{3*x^2}"],
        Some("Differentiate with respect to x: f(x) = x^3 + 2*x"),
        Some("3*x^2 + 2"),
        &mut budget,
    );
    assert!(tir_wrong_final.overall_score > 0.0 && tir_wrong_final.overall_score <= 0.02);
    assert_eq!(tir_wrong_final.first_error_step, Some(1));

    // Seeded & AST-boundary probing closes shifted piecewise / periodic blind spots
    assert!(!is_equiv_str("|x - 1000|", "1000 - x", &mut budget).equivalent);
    assert!(!is_equiv_str("sqrt((x - 500)^2)", "500 - x", &mut budget).equivalent);
    assert!(!is_equiv_str("sin(pi*x)", "0", &mut budget).equivalent);
    assert!(
        qedx_verify::is_equiv_str_with_options(
            "(x + 1)^2",
            "x^2 + 2*x + 1",
            qedx_verify::EquivMode::StrictDomain,
            999,
            &mut budget
        )
        .equivalent
    );
    assert!(
        !qedx_verify::is_equiv_str_with_options(
            "|x - 1000|",
            "1000 - x",
            qedx_verify::EquivMode::StrictDomain,
            999,
            &mut budget
        )
        .equivalent
    );
}
