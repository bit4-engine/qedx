use qedx_core::{
    Budget, ConstKind, Constraint, ExactRat, ExprArena, QedxError, RuleId, Step, StepGraph, StepId,
    StepRelation, UnaryOp, simplify, simplify_identities, verify_graph,
};

#[test]
fn like_terms_and_exact_radicals_simplify_and_verify() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    // (1/2)*x + (1/3)*x + sqrt(12) -> (5/6)*x + 2*sqrt(3)
    let half = arena.rat(ExactRat::Small(1, 2), &mut budget).unwrap();
    let third = arena.rat(ExactRat::Small(1, 3), &mut budget).unwrap();
    let x = arena.var("x", &mut budget).unwrap();
    let t1 = arena.mul(vec![half, x], &mut budget).unwrap();
    let t2 = arena.mul(vec![third, x], &mut budget).unwrap();
    let twelve = arena.int(12, &mut budget).unwrap();
    let rad12 = arena.unary(UnaryOp::Sqrt, twelve, &mut budget).unwrap();
    let root = arena.add(vec![t1, t2, rad12], &mut budget).unwrap();

    let graph = simplify(&mut arena, root, &mut budget).unwrap();
    verify_graph(&arena, &graph, &mut budget).unwrap();

    let five_sixths = arena.rat(ExactRat::Small(5, 6), &mut budget).unwrap();
    let lhs = arena.mul(vec![five_sixths, x], &mut budget).unwrap();
    let two = arena.int(2, &mut budget).unwrap();
    let three = arena.int(3, &mut budget).unwrap();
    let rad3 = arena.unary(UnaryOp::Sqrt, three, &mut budget).unwrap();
    let rhs = arena.mul(vec![two, rad3], &mut budget).unwrap();
    let expected = arena.add(vec![lhs, rhs], &mut budget).unwrap();

    assert_eq!(graph.final_expr, expected);
}

#[test]
fn sqrt_of_exact_rational_square() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    let nine_fourths = arena.rat(ExactRat::Small(9, 4), &mut budget).unwrap();
    let root = arena.unary(UnaryOp::Sqrt, nine_fourths, &mut budget).unwrap();
    let graph = simplify(&mut arena, root, &mut budget).unwrap();
    verify_graph(&arena, &graph, &mut budget).unwrap();

    let expected = arena.rat(ExactRat::Small(3, 2), &mut budget).unwrap();
    assert_eq!(graph.final_expr, expected);
}

#[test]
fn power_laws_record_nonzero_side_condition_and_reject_zero_pow_zero() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    let x = arena.var("x", &mut budget).unwrap();
    let zero = arena.int(0, &mut budget).unwrap();
    let x_pow_0 = arena.pow(x, zero, &mut budget).unwrap();
    let graph = simplify(&mut arena, x_pow_0, &mut budget).unwrap();
    verify_graph(&arena, &graph, &mut budget).unwrap();

    assert_eq!(graph.final_expr, arena.int(1, &mut budget).unwrap());
    assert!(graph.constraints.contains(&Constraint::NonZero(x)));

    // x * x^(-1) -> 1 with NonZero(x)
    let minus_one = arena.int(-1, &mut budget).unwrap();
    let inv_x = arena.pow(x, minus_one, &mut budget).unwrap();
    let prod = arena.mul(vec![x, inv_x], &mut budget).unwrap();
    let prod_graph = simplify(&mut arena, prod, &mut budget).unwrap();
    verify_graph(&arena, &prod_graph, &mut budget).unwrap();
    assert_eq!(prod_graph.final_expr, arena.int(1, &mut budget).unwrap());
    assert!(prod_graph.constraints.contains(&Constraint::NonZero(x)));

    // 0^0 must fail with DomainError
    let z_pow_z = arena.pow(zero, zero, &mut budget).unwrap();
    let err = simplify(&mut arena, z_pow_z, &mut budget).unwrap_err();
    assert!(matches!(err, QedxError::DomainError(_)));
}

#[test]
fn proof_kernel_rejects_tampered_step_and_missing_side_condition() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    // Build valid graph for x + x -> 2*x
    let x = arena.var("x", &mut budget).unwrap();
    let root = arena.add(vec![x, x], &mut budget).unwrap();
    let mut graph = simplify(&mut arena, root, &mut budget).unwrap();
    verify_graph(&arena, &graph, &mut budget).unwrap();

    // Tamper final step's `after` to 3*x
    let three = arena.int(3, &mut budget).unwrap();
    let bogus = arena.mul(vec![three, x], &mut budget).unwrap();
    graph.steps[0].after = bogus;
    graph.final_expr = bogus;

    let err = verify_graph(&arena, &graph, &mut budget).unwrap_err();
    assert!(matches!(err, QedxError::ProofVerificationFailed { .. }));

    // Tamper a PowZero step by stripping its NonZero condition
    let zero = arena.int(0, &mut budget).unwrap();
    let x_pow_0 = arena.pow(x, zero, &mut budget).unwrap();
    let mut pz_graph = simplify(&mut arena, x_pow_0, &mut budget).unwrap();
    assert_eq!(pz_graph.steps[0].rule_id, RuleId::PowZero);
    pz_graph.steps[0].added_conditions.clear();
    let pz_err = verify_graph(&arena, &pz_graph, &mut budget).unwrap_err();
    assert!(matches!(pz_err, QedxError::ProofVerificationFailed { .. }));
}

#[test]
fn proof_kernel_rejects_vacuous_domain_steps_and_verifies_transcendental_identities() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    // Vacuous step: ln(-x^2 - 1) -> 42 has zero valid real probe points; MUST fail ProofKernel.
    let x = arena.var("x", &mut budget).unwrap();
    let two = arena.int(2, &mut budget).unwrap();
    let x2 = arena.pow(x, two, &mut budget).unwrap();
    let neg_x2 = arena.neg(x2, &mut budget).unwrap();
    let minus_one = arena.int(-1, &mut budget).unwrap();
    let neg_arg = arena.add(vec![neg_x2, minus_one], &mut budget).unwrap();
    let ln_neg = arena.unary(UnaryOp::Ln, neg_arg, &mut budget).unwrap();
    let bogus = arena.int(42, &mut budget).unwrap();

    let vacuous_graph = StepGraph {
        root: ln_neg,
        final_expr: bogus,
        steps: vec![Step {
            id: StepId(0),
            parents: vec![],
            rule_id: RuleId::LogExpIdentity,
            relation: StepRelation::Equiv,
            before: ln_neg,
            after: bogus,
            added_conditions: vec![],
            cost: 1,
            note: String::from("bogus vacuous rewrite"),
        }],
        constraints: qedx_core::ConstraintSet::new(),
    };
    let vac_err = verify_graph(&arena, &vacuous_graph, &mut budget).unwrap_err();
    assert!(matches!(vac_err, QedxError::ProofVerificationFailed { .. }));

    // Tampered trig step: sin(pi/6) -> 1 must be caught by float_math trig evaluation.
    let pi = arena.sym_const(ConstKind::Pi, &mut budget).unwrap();
    let six = arena.int(6, &mut budget).unwrap();
    let pi_6 = arena.div(pi, six, &mut budget).unwrap();
    let sin_pi_6 = arena.unary(UnaryOp::Sin, pi_6, &mut budget).unwrap();
    let one = arena.int(1, &mut budget).unwrap();
    let bogus_trig = StepGraph {
        root: sin_pi_6,
        final_expr: one,
        steps: vec![Step {
            id: StepId(0),
            parents: vec![],
            rule_id: RuleId::TrigIdentity,
            relation: StepRelation::Equiv,
            before: sin_pi_6,
            after: one,
            added_conditions: vec![],
            cost: 1,
            note: String::from("tampered trig"),
        }],
        constraints: qedx_core::ConstraintSet::new(),
    };
    assert!(matches!(
        verify_graph(&arena, &bogus_trig, &mut budget).unwrap_err(),
        QedxError::ProofVerificationFailed { .. }
    ));

    // Non-Equiv relation (Implies) must fail closed in ProofKernel
    let bogus_implies = StepGraph {
        root: sin_pi_6,
        final_expr: one,
        steps: vec![Step {
            id: StepId(0),
            parents: vec![],
            rule_id: RuleId::TrigIdentity,
            relation: StepRelation::Implies,
            before: sin_pi_6,
            after: one,
            added_conditions: vec![],
            cost: 1,
            note: String::from("disguised bogus Implies"),
        }],
        constraints: qedx_core::ConstraintSet::new(),
    };
    assert!(matches!(
        verify_graph(&arena, &bogus_implies, &mut budget).unwrap_err(),
        QedxError::ProofVerificationFailed { .. }
    ));

    // Genuine identity: sin(pi/6)^2 + cos(pi/6)^2 + ln(e^3) -> 4 passes verify_graph.
    let cos_pi_6 = arena.unary(UnaryOp::Cos, pi_6, &mut budget).unwrap();
    let s2 = arena.pow(sin_pi_6, two, &mut budget).unwrap();
    let c2 = arena.pow(cos_pi_6, two, &mut budget).unwrap();
    let e_const = arena.sym_const(ConstKind::E, &mut budget).unwrap();
    let three = arena.int(3, &mut budget).unwrap();
    let e3 = arena.pow(e_const, three, &mut budget).unwrap();
    let ln_e3 = arena.unary(UnaryOp::Ln, e3, &mut budget).unwrap();
    let sum = arena.add(vec![s2, c2, ln_e3], &mut budget).unwrap();

    let id_graph = simplify_identities(&mut arena, sum, &mut budget).unwrap();
    verify_graph(&arena, &id_graph, &mut budget).unwrap();
    assert_eq!(id_graph.final_expr, arena.int(4, &mut budget).unwrap());
}
