use qedx_core::{
    Budget, ConstraintSet, ConvergenceVerdict, CriticalPointKind, EquationSolution, ExactRat,
    ExprArena, ExprNode, LimitPoint, LimitValue, QedxError, QuadMethod, RuleId, Step, StepGraph,
    StepId, StepRelation, UnaryOp, UniPoly, classify_critical_2d, diff, eval_expr_f64, integrate,
    lagrange_multipliers_2d_exact, limit, series_convergence, solve_equation, solve_system_2x2,
    verify_graph,
};

#[test]
fn gate_g1_proof_kernel_exact_large_factorial_and_tamper_rejection() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    let n171 = arena.int(171, &mut budget).unwrap();
    let fact171 = arena.unary(UnaryOp::Factorial, n171, &mut budget).unwrap();
    let n170 = arena.int(170, &mut budget).unwrap();
    let fact170 = arena.unary(UnaryOp::Factorial, n170, &mut budget).unwrap();
    let lhs = arena.mul(vec![n171, fact170], &mut budget).unwrap();

    // 171! == 171 * 170! must verify via exact BigInt evaluation in ProofKernel (beyond f64::MAX)
    let valid_graph = StepGraph {
        root: fact171,
        final_expr: lhs,
        steps: vec![Step {
            id: StepId(0),
            parents: vec![],
            rule_id: RuleId::ConstantFold,
            relation: StepRelation::Equiv,
            before: fact171,
            after: lhs,
            added_conditions: vec![],
            cost: 1,
            note: String::from("171! = 171 * 170!"),
        }],
        constraints: ConstraintSet::new(),
    };
    verify_graph(&arena, &valid_graph, &mut budget).unwrap();

    // 200! -> 1 must be rejected (was previously vacuously skipped as overflow!)
    let n200 = arena.int(200, &mut budget).unwrap();
    let fact200 = arena.unary(UnaryOp::Factorial, n200, &mut budget).unwrap();
    let one = arena.int(1, &mut budget).unwrap();
    let bogus_graph = StepGraph {
        root: fact200,
        final_expr: one,
        steps: vec![Step {
            id: StepId(0),
            parents: vec![],
            rule_id: RuleId::ConstantFold,
            relation: StepRelation::Equiv,
            before: fact200,
            after: one,
            added_conditions: vec![],
            cost: 1,
            note: String::from("bogus 200! = 1"),
        }],
        constraints: ConstraintSet::new(),
    };
    assert!(matches!(
        verify_graph(&arena, &bogus_graph, &mut budget).unwrap_err(),
        QedxError::ProofVerificationFailed { .. }
    ));
}

#[test]
fn gate_g1_factorial_series_asymptotics_stirling() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let n_sym = arena.intern_sym("n");
    let n = arena.sym_var(n_sym, &mut budget).unwrap();
    let two = arena.int(2, &mut budget).unwrap();
    let three = arena.int(3, &mut budget).unwrap();

    let n_fact = arena.unary(UnaryOp::Factorial, n, &mut budget).unwrap();
    let two_n = arena.mul(vec![two, n], &mut budget).unwrap();
    let two_n_fact = arena.unary(UnaryOp::Factorial, two_n, &mut budget).unwrap();

    // 1. (2*n)! / n! -> Divergent
    let e1 = arena.div(two_n_fact, n_fact, &mut budget).unwrap();
    assert_eq!(
        series_convergence(&mut arena, e1, n_sym, &mut budget).unwrap().verdict,
        ConvergenceVerdict::Divergent
    );

    // 2. n^n / n! -> Divergent
    let n_pow_n = arena.pow(n, n, &mut budget).unwrap();
    let e2 = arena.div(n_pow_n, n_fact, &mut budget).unwrap();
    assert_eq!(
        series_convergence(&mut arena, e2, n_sym, &mut budget).unwrap().verdict,
        ConvergenceVerdict::Divergent
    );

    // 3. 2^(n^2) / n! -> Divergent
    let n_sq = arena.pow(n, two, &mut budget).unwrap();
    let two_pow_n2 = arena.pow(two, n_sq, &mut budget).unwrap();
    let e3 = arena.div(two_pow_n2, n_fact, &mut budget).unwrap();
    assert_eq!(
        series_convergence(&mut arena, e3, n_sym, &mut budget).unwrap().verdict,
        ConvergenceVerdict::Divergent
    );

    // 4. (n!)^2 / (2*n)! -> Convergent
    let n_fact_sq = arena.pow(n_fact, two, &mut budget).unwrap();
    let e4 = arena.div(n_fact_sq, two_n_fact, &mut budget).unwrap();
    assert_eq!(
        series_convergence(&mut arena, e4, n_sym, &mut budget).unwrap().verdict,
        ConvergenceVerdict::Convergent
    );

    // 5. 3^n / n! -> Convergent
    let three_pow_n = arena.pow(three, n, &mut budget).unwrap();
    let e5 = arena.div(three_pow_n, n_fact, &mut budget).unwrap();
    assert_eq!(
        series_convergence(&mut arena, e5, n_sym, &mut budget).unwrap().verdict,
        ConvergenceVerdict::Convergent
    );
}

#[test]
fn gate_g1_one_sided_floor_limits_no_lhopital_panic() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x_sym = arena.intern_sym("x");
    let x = arena.sym_var(x_sym, &mut budget).unwrap();
    let floor_x = arena.unary(UnaryOp::Floor, x, &mut budget).unwrap();
    let expr = arena.add(vec![x, floor_x], &mut budget).unwrap();

    let right = limit(&mut arena, expr, x_sym, LimitPoint::FromRight(ExactRat::zero()), &mut budget).unwrap();
    assert_eq!(right, LimitValue::Finite(arena.int(0, &mut budget).unwrap()));

    let left = limit(&mut arena, expr, x_sym, LimitPoint::FromLeft(ExactRat::zero()), &mut budget).unwrap();
    assert_eq!(left, LimitValue::Finite(arena.int(-1, &mut budget).unwrap()));

    let two_sided = limit(&mut arena, expr, x_sym, LimitPoint::Finite(ExactRat::zero()), &mut budget).unwrap();
    assert_eq!(two_sided, LimitValue::DoesNotExist);
}

#[test]
fn gate_g1_nonlinear_systems_dependent_rejection_and_surd_root_ordering() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x_sym = arena.intern_sym("x");
    let y_sym = arena.intern_sym("y");
    let x = arena.sym_var(x_sym, &mut budget).unwrap();
    let y = arena.sym_var(y_sym, &mut budget).unwrap();
    let two = arena.int(2, &mut budget).unwrap();
    let one = arena.int(1, &mut budget).unwrap();
    let five = arena.int(5, &mut budget).unwrap();

    // 1. Singular denominator branch: x*y = 0, x^2 + y^2 - 1 = 0 -> 4 axis points
    let xy = arena.mul(vec![x, y], &mut budget).unwrap();
    let x2 = arena.pow(x, two, &mut budget).unwrap();
    let y2 = arena.pow(y, two, &mut budget).unwrap();
    let x2_y2 = arena.add(vec![x2, y2], &mut budget).unwrap();
    let circle = arena.sub(x2_y2, one, &mut budget).unwrap();
    let pts1 = solve_system_2x2(&mut arena, xy, circle, x_sym, y_sym, &mut budget).unwrap();
    assert_eq!(pts1.len(), 4, "expected 4 axis roots, got {}", pts1.len());

    // 2. Coupled symmetric system via Groebner fallback: x^2 + y^2 - 5 = 0, x*y - 2 = 0 -> 4 roots
    let eq_c = arena.sub(x2_y2, five, &mut budget).unwrap();
    let eq_p = arena.sub(xy, two, &mut budget).unwrap();
    let pts2 = solve_system_2x2(&mut arena, eq_c, eq_p, x_sym, y_sym, &mut budget).unwrap();
    assert_eq!(pts2.len(), 4, "expected 4 coupled roots, got {}", pts2.len());
    for (xv, yv) in &pts2 {
        let xf = eval_expr_f64(&arena, *xv, &[]).unwrap();
        let yf = eval_expr_f64(&arena, *yv, &[]).unwrap();
        assert!((xf * xf + yf * yf - 5.0).abs() < 1e-9);
        assert!((xf * yf - 2.0).abs() < 1e-9);
    }

    // 3. Dependent linear system (x + y - 1 = 0, 2*x + 2*y - 2 = 0) must return DomainError
    let xp_y = arena.add(vec![x, y], &mut budget).unwrap();
    let dep1 = arena.sub(xp_y, one, &mut budget).unwrap();
    let dep2 = arena.mul(vec![two, dep1], &mut budget).unwrap();
    let dep_err = solve_system_2x2(&mut arena, dep1, dep2, x_sym, y_sym, &mut budget).unwrap_err();
    assert!(matches!(dep_err, QedxError::DomainError(_)));

    // 4. Exact cmp_root ordering on catastrophic cancellation surd: (x^2 - 200000*x - 1)*x = 0
    // Smaller surd is 10^5 - sqrt(10^10 + 1) ~ -5e-6 < 0 < 2*10^5
    let c2e5 = arena.int(-200_000, &mut budget).unwrap();
    let lin = arena.mul(vec![c2e5, x], &mut budget).unwrap();
    let quad = arena.add(vec![x2, lin], &mut budget).unwrap();
    let quad_m1 = arena.sub(quad, one, &mut budget).unwrap();
    let cubic = arena.mul(vec![quad_m1, x], &mut budget).unwrap();
    let zero = arena.int(0, &mut budget).unwrap();
    let sol = solve_equation(&mut arena, cubic, zero, x_sym, QuadMethod::QuadraticFormula, &mut budget).unwrap();
    let EquationSolution::Roots(roots) = sol.solution else {
        panic!("expected Roots, got {:?}", sol.solution);
    };
    assert_eq!(roots.len(), 3, "expected 3 distinct roots, got {}", roots.len());
    let r0 = eval_expr_f64(&arena, roots[0], &[]).unwrap();
    let r1 = eval_expr_f64(&arena, roots[1], &[]).unwrap();
    let r2 = eval_expr_f64(&arena, roots[2], &[]).unwrap();
    assert!(r0 < 0.0 && r1 == 0.0 && r2 > 199_999.0, "roots: {r0}, {r1}, {r2}");
}

#[test]
fn gate_g1_lagrange_quartic_factoring_integrals_and_exact_hessian() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x_sym = arena.intern_sym("x");
    let y_sym = arena.intern_sym("y");
    let x = arena.sym_var(x_sym, &mut budget).unwrap();
    let y = arena.sym_var(y_sym, &mut budget).unwrap();
    let one = arena.int(1, &mut budget).unwrap();
    let two = arena.int(2, &mut budget).unwrap();

    // 1. Lagrange exact on x + y subject to x^2 + y^2 - 1 = 0 -> (±sqrt(2)/2, ±sqrt(2)/2)
    let f = arena.add(vec![x, y], &mut budget).unwrap();
    let x2 = arena.pow(x, two, &mut budget).unwrap();
    let y2 = arena.pow(y, two, &mut budget).unwrap();
    let sum_sq = arena.add(vec![x2, y2], &mut budget).unwrap();
    let g = arena.sub(sum_sq, one, &mut budget).unwrap();
    let lag_pts = lagrange_multipliers_2d_exact(&mut arena, f, g, x_sym, y_sym, &mut budget).unwrap();
    assert_eq!(lag_pts.len(), 2);

    // 2. Quartic polynomial factoring over Q
    // (x^2 + x + 1)(x^2 - x + 2) = 2 + x + 2x^2 + 0x^3 + x^4
    let p1 = UniPoly::from_coeffs(vec![
        ExactRat::from_i32(2),
        ExactRat::from_i32(1),
        ExactRat::from_i32(2),
        ExactRat::zero(),
        ExactRat::one(),
    ]);
    let f1 = p1.factor_over_q(&mut budget).unwrap();
    assert_eq!(f1.factors.len(), 2, "expected 2 quadratic factors for (x^2+x+1)(x^2-x+2)");

    // Sophie Germain: x^4 + 4 = (x^2 - 2x + 2)(x^2 + 2x + 2)
    let sg = UniPoly::from_coeffs(vec![
        ExactRat::from_i32(4),
        ExactRat::zero(),
        ExactRat::zero(),
        ExactRat::zero(),
        ExactRat::one(),
    ]);
    let f_sg = sg.factor_over_q(&mut budget).unwrap();
    assert_eq!(f_sg.factors.len(), 2, "expected 2 quadratic factors for x^4 + 4");

    // 3. Calculus integrals: 1/(x^2 + 1)^2, sec(x), atan(x) verified via diff
    let x2_p1 = arena.add(vec![x2, one], &mut budget).unwrap();
    let denom = arena.pow(x2_p1, two, &mut budget).unwrap();
    let rat_fn = arena.div(one, denom, &mut budget).unwrap();
    let sec_fn = arena.unary(UnaryOp::Sec, x, &mut budget).unwrap();
    let atan_fn = arena.unary(UnaryOp::Atan, x, &mut budget).unwrap();

    for (name, integrand) in [
        ("1/(x^2+1)^2", rat_fn),
        ("sec(x)", sec_fn),
        ("atan(x)", atan_fn),
    ] {
        let ir = integrate(&mut arena, integrand, x_sym, &mut budget)
            .unwrap_or_else(|e| panic!("integrate({name}) failed: {e}"));
        let deriv = diff(&mut arena, ir.antiderivative, x_sym, &mut budget).unwrap();
        for pt in [0.25_f64, 0.5_f64, 0.7_f64] {
            let expected = eval_expr_f64(&arena, integrand, &[(x_sym, pt)]).unwrap();
            let got = eval_expr_f64(&arena, deriv, &[(x_sym, pt)]).unwrap();
            assert!(
                (got - expected).abs() < 1e-9,
                "FTC check failed for {name} at x={pt}: got={got}, expected={expected}"
            );
        }
    }

    // 4. classify_critical_2d exact signs
    let f_min = arena.add(vec![x2, y2], &mut budget).unwrap();
    let c_min = classify_critical_2d(&mut arena, f_min, x_sym, y_sym, &mut budget).unwrap();
    assert_eq!(c_min.len(), 1);
    assert_eq!(c_min[0].kind, CriticalPointKind::LocalMin);

    let f_max = arena.neg(f_min, &mut budget).unwrap();
    let c_max = classify_critical_2d(&mut arena, f_max, x_sym, y_sym, &mut budget).unwrap();
    assert_eq!(c_max.len(), 1);
    assert_eq!(c_max[0].kind, CriticalPointKind::LocalMax);

    let f_sad = arena.sub(x2, y2, &mut budget).unwrap();
    let c_sad = classify_critical_2d(&mut arena, f_sad, x_sym, y_sym, &mut budget).unwrap();
    assert_eq!(c_sad.len(), 1);
    assert_eq!(c_sad[0].kind, CriticalPointKind::Saddle);
    assert!(!matches!(arena.node(c_sad[0].hessian_det), ExprNode::Var(_)));
}
