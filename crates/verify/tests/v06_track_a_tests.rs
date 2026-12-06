use qedx_core::{
    Budget, EquationSolution, ExactRat, ExprArena, OdeForcing, QuadMethod, RelOp,
    diff, diff_n, divergence, gradient, hessian, integrate, jacobian, solve_equation,
    solve_equation_complex, solve_ode2_const_coeff, solve_system_2x2, substitute,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::is_equiv_expr;

#[test]
fn deg4_plus_real_and_complex_polynomial_roots() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");
    let zero = arena.int(0, &mut budget).unwrap();

    // x^4 - 5*x^2 + 4 = 0 -> -2, -1, 1, 2
    let p4 = parse_expr("x^4 - 5*x^2 + 4", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let res = solve_equation(&mut arena, p4, zero, x, QuadMethod::QuadraticFormula, &mut budget).unwrap();
    let EquationSolution::Roots(rs) = res.solution else {
        panic!("expected 4 real roots");
    };
    let s: Vec<String> = rs.iter().map(|&r| format_expr(&arena, r, FormatKind::Plain)).collect();
    assert_eq!(s, vec!["-2", "-1", "1", "2"]);

    // x^4 - 1 = 0 -> real: [-1, 1], complex: [-1, 1, -i, i]
    let p_c = parse_expr("x^4 - 1", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let res_r = solve_equation(&mut arena, p_c, zero, x, QuadMethod::QuadraticFormula, &mut budget).unwrap();
    let EquationSolution::Roots(rr) = res_r.solution else {
        panic!("expected real roots");
    };
    assert_eq!(rr.len(), 2);

    let res_c = solve_equation_complex(&mut arena, p_c, zero, x, QuadMethod::QuadraticFormula, &mut budget).unwrap();
    let EquationSolution::Roots(rc) = res_c.solution else {
        panic!("expected 4 roots in C");
    };
    let cs: Vec<String> = rc.iter().map(|&r| format_expr(&arena, r, FormatKind::Plain)).collect();
    assert_eq!(cs, vec!["-1", "1", "-i", "i"]);

    // Deg 5: x*(x - 2)*(x + 3)*(x^2 + 4) = 0 -> 5 roots in C
    let p5 = parse_expr(
        "x*(x - 2)*(x + 3)*(x^2 + 4)",
        ParseMode::Lenient,
        &mut arena,
        &mut budget,
    )
    .unwrap();
    let res5 = solve_equation_complex(&mut arena, p5, zero, x, QuadMethod::QuadraticFormula, &mut budget).unwrap();
    let EquationSolution::Roots(r5) = res5.solution else {
        panic!("expected 5 roots");
    };
    assert_eq!(r5.len(), 5);
}

#[test]
fn nonlinear_2x2_system_solver() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");
    let y = arena.intern_sym("y");

    // 1. Product & sum: x + y = 7, x*y = 12 -> (3, 4), (4, 3)
    let e1 = parse_expr("x + y = 7", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let e2 = parse_expr("x*y = 12", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let pairs = solve_system_2x2(&mut arena, e1, e2, x, y, &mut budget).unwrap();
    let rendered: Vec<(String, String)> = pairs
        .iter()
        .map(|&(px, py)| {
            (
                format_expr(&arena, px, FormatKind::Plain),
                format_expr(&arena, py, FormatKind::Plain),
            )
        })
        .collect();
    assert_eq!(
        rendered,
        vec![
            (String::from("3"), String::from("4")),
            (String::from("4"), String::from("3"))
        ]
    );

    // 2. Circle & line: x + y = 5, x^2 + y^2 = 13 -> (2, 3), (3, 2)
    let c1 = parse_expr("x + y = 5", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let c2 = parse_expr("x^2 + y^2 = 13", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let cpairs = solve_system_2x2(&mut arena, c1, c2, x, y, &mut budget).unwrap();
    assert_eq!(cpairs.len(), 2);

    // 3. Hyperbola & circle: x*y = 6, x^2 + y^2 = 13 -> 4 solutions (±2, ±3), (±3, ±2)
    let h1 = parse_expr("x*y = 6", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let hpairs = solve_system_2x2(&mut arena, h1, c2, x, y, &mut budget).unwrap();
    assert_eq!(hpairs.len(), 4);
}

#[test]
fn multivariate_calculus_and_trig_integrals() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");
    let y = arena.intern_sym("y");
    let z = arena.intern_sym("z");

    let f = parse_expr("x^2 * y + 3*y*z^2", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let grad = gradient(&mut arena, f, &[x, y, z], &mut budget).unwrap();
    let exp_gx = parse_expr("2*x*y", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let exp_gy = parse_expr("x^2 + 3*z^2", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let exp_gz = parse_expr("6*y*z", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, grad[0], exp_gx, &mut budget).equivalent);
    assert!(is_equiv_expr(&mut arena, grad[1], exp_gy, &mut budget).equivalent);
    assert!(is_equiv_expr(&mut arena, grad[2], exp_gz, &mut budget).equivalent);

    let f1 = parse_expr("x^2 + y", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let f2 = parse_expr("x*y", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let jac = jacobian(&mut arena, &[f1, f2], &[x, y], &mut budget).unwrap();
    assert_eq!(jac.len(), 2);
    assert_eq!(jac[0].len(), 2);

    let div = divergence(&mut arena, &[f1, f2], &[x, y], &mut budget).unwrap();
    let exp_div = parse_expr("3*x", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, div, exp_div, &mut budget).equivalent);

    let hess = hessian(&mut arena, f1, &[x, y], &mut budget).unwrap();
    let two = arena.int(2, &mut budget).unwrap();
    let zero = arena.int(0, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, hess[0][0], two, &mut budget).equivalent);
    assert!(is_equiv_expr(&mut arena, hess[0][1], zero, &mut budget).equivalent);

    // int 1/cos(2*x)^2 dx = tan(2*x)/2; verify by diff
    let sec2 = parse_expr("cos(2*x)^(-2)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let int_sec2 = integrate(&mut arena, sec2, x, &mut budget).unwrap();
    let d_sec2 = diff(&mut arena, int_sec2.antiderivative, x, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, d_sec2, sec2, &mut budget).equivalent);

    // int tan(3*x) dx verified by diff
    let tan_e = parse_expr("tan(3*x)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let int_tan = integrate(&mut arena, tan_e, x, &mut budget).unwrap();
    let d_tan = diff(&mut arena, int_tan.antiderivative, x, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, d_tan, tan_e, &mut budget).equivalent);
}

#[test]
fn general_ode2_const_coeff_ivp_all_regimes_and_forcing() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let t = arena.intern_sym("t");
    let zero = arena.int(0, &mut budget).unwrap();

    // 1. Distinct real + constant forcing: y'' - 3y' + 2y = 4, y(0)=3, y'(0)=1
    let sol1 = solve_ode2_const_coeff(
        &mut arena,
        &ExactRat::from_i32(1),
        &ExactRat::from_i32(-3),
        &ExactRat::from_i32(2),
        &ExactRat::from_i32(3),
        &ExactRat::from_i32(1),
        t,
        &OdeForcing::Constant(ExactRat::from_i32(4)),
        &mut budget,
    )
    .unwrap();
    assert_eq!(sol1.regime, "distinct_real");
    let dy1 = diff(&mut arena, sol1.y_expr, t, &mut budget).unwrap();
    let ddy1 = diff_n(&mut arena, sol1.y_expr, t, 2, &mut budget).unwrap();
    let check_ode1 = parse_expr("0", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let _ = check_ode1;
    let three_e = arena.int(3, &mut budget).unwrap();
    let two_e = arena.int(2, &mut budget).unwrap();
    let four_e = arena.int(4, &mut budget).unwrap();
    let lhs1 = {
        let m3dy = arena.mul(vec![three_e, dy1], &mut budget).unwrap();
        let m2y = arena.mul(vec![two_e, sol1.y_expr], &mut budget).unwrap();
        let sub1 = arena.sub(ddy1, m3dy, &mut budget).unwrap();
        arena.add(vec![sub1, m2y], &mut budget).unwrap()
    };
    assert!(is_equiv_expr(&mut arena, lhs1, four_e, &mut budget).equivalent);
    let y1_0 = substitute(&mut arena, sol1.y_expr, t, zero, &mut budget).unwrap();
    let dy1_0 = substitute(&mut arena, dy1, t, zero, &mut budget).unwrap();
    let one_e = arena.int(1, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, y1_0, three_e, &mut budget).equivalent);
    assert!(is_equiv_expr(&mut arena, dy1_0, one_e, &mut budget).equivalent);

    // 2. Repeated real + exp forcing: y'' - 2y' + y = exp(2*t), y(0)=0, y'(0)=0
    let sol2 = solve_ode2_const_coeff(
        &mut arena,
        &ExactRat::from_i32(1),
        &ExactRat::from_i32(-2),
        &ExactRat::from_i32(1),
        &ExactRat::from_i32(0),
        &ExactRat::from_i32(0),
        t,
        &OdeForcing::Exp {
            coeff: ExactRat::from_i32(1),
            rate: ExactRat::from_i32(2),
        },
        &mut budget,
    )
    .unwrap();
    assert_eq!(sol2.regime, "repeated_real");
    let dy2 = diff(&mut arena, sol2.y_expr, t, &mut budget).unwrap();
    let y2_0 = substitute(&mut arena, sol2.y_expr, t, zero, &mut budget).unwrap();
    let dy2_0 = substitute(&mut arena, dy2, t, zero, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, y2_0, zero, &mut budget).equivalent);
    assert!(is_equiv_expr(&mut arena, dy2_0, zero, &mut budget).equivalent);

    // 3. Complex conjugate + cos forcing: y'' + 4y = 5*cos(t), y(0)=1, y'(0)=2
    let sol3 = solve_ode2_const_coeff(
        &mut arena,
        &ExactRat::from_i32(1),
        &ExactRat::from_i32(0),
        &ExactRat::from_i32(4),
        &ExactRat::from_i32(1),
        &ExactRat::from_i32(2),
        t,
        &OdeForcing::Cos {
            coeff: ExactRat::from_i32(5),
            omega: ExactRat::from_i32(1),
        },
        &mut budget,
    )
    .unwrap();
    assert_eq!(sol3.regime, "complex_conjugate");
    let dy3 = diff(&mut arena, sol3.y_expr, t, &mut budget).unwrap();
    let ddy3 = diff_n(&mut arena, sol3.y_expr, t, 2, &mut budget).unwrap();
    let m4y = arena.mul(vec![four_e, sol3.y_expr], &mut budget).unwrap();
    let lhs3 = arena.add(vec![ddy3, m4y], &mut budget).unwrap();
    let rhs3 = parse_expr("5*cos(t)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, lhs3, rhs3, &mut budget).equivalent);
    let y3_0 = substitute(&mut arena, sol3.y_expr, t, zero, &mut budget).unwrap();
    let dy3_0 = substitute(&mut arena, dy3, t, zero, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, y3_0, one_e, &mut budget).equivalent);
    assert!(is_equiv_expr(&mut arena, dy3_0, two_e, &mut budget).equivalent);
}

#[test]
fn ensure_eq_node_type_in_scope() {
    let _ = RelOp::Eq;
}
