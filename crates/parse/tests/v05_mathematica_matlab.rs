use qedx_core::linalg::ExactMatrix;
use qedx_core::{
    Budget, EquationSolution, ExactRat, ExprArena, QuadMethod, UniPoly, diff, eval_expr_f64,
    expand_expr, integrate, nintegrate_simpson, nroots_interval, ode_rk4_1st, ode_rk4_2nd,
    partial_fractions, sample_plot_2d, simplify, solve_equation, solve_equation_complex,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};

#[test]
fn expand_binomial_cube_and_trig_fraction_format() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    let e = parse_expr("(x + 1)^3", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let exp = expand_expr(&mut arena, e, &mut budget).unwrap();
    let x = arena.intern_sym("x");

    let target =
        parse_expr("x^3 + 3*x^2 + 3*x + 1", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    for sample in [-2.5_f64, -1.0, 0.0, 0.5, 2.0, 4.25] {
        let a = eval_expr_f64(&arena, exp, &[(x, sample)]).unwrap();
        let b = eval_expr_f64(&arena, target, &[(x, sample)]).unwrap();
        assert!((a - b).abs() < 1e-10, "expanded mismatch at x={sample}: {a} vs {b}");
    }

    // Verify symbolic fraction formatting as well
    let frac = parse_expr("1/x + 1/x", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let frac_s = simplify(&mut arena, frac, &mut budget).unwrap();
    assert_eq!(format_expr(&arena, frac_s.final_expr, FormatKind::Plain), "2/x");
    assert_eq!(format_expr(&arena, frac_s.final_expr, FormatKind::LaTeX), "\\frac{2}{x}");
}

#[test]
fn partial_fractions_and_rational_trig_hyperbolic_integrals() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");

    // 1 / (x^2 - 1) = (1/2)/(x - 1) - (1/2)/(x + 1)
    let numer = UniPoly::from_coeffs(vec![ExactRat::one()]);
    let denom = UniPoly::from_coeffs(vec![
        ExactRat::from_i64(-1),
        ExactRat::zero(),
        ExactRat::one(),
    ]);
    let (quot, terms) = partial_fractions(&numer, &denom, &mut budget).unwrap();
    assert!(quot.is_zero());
    assert_eq!(terms.len(), 2);

    // Rational integrate: integrate(1/(x^2 - 1), x)
    let rat_expr =
        parse_expr("1/(x^2 - 1)", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let rat_int = integrate(&mut arena, rat_expr, x, &mut budget).unwrap();
    let antideriv = rat_int.antiderivative;
    let check_deriv = diff(&mut arena, antideriv, x, &mut budget).unwrap();
    for sample in [2.0_f64, 3.5, -2.5] {
        let expected = eval_expr_f64(&arena, rat_expr, &[(x, sample)]).unwrap();
        let got = eval_expr_f64(&arena, check_deriv, &[(x, sample)]).unwrap();
        assert!((got - expected).abs() < 1e-9, "d/dx F({sample})={got}, expected {expected}");
    }

    // Inverse trig / rational: integrate(1/(x^2 + 4), x) => 1/2 * atan(x/2)
    let atan_integrand =
        parse_expr("1/(x^2 + 4)", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let atan_res = integrate(&mut arena, atan_integrand, x, &mut budget).unwrap();
    let atan_deriv = diff(&mut arena, atan_res.antiderivative, x, &mut budget).unwrap();
    for sample in [-3.0_f64, 0.0, 1.5, 4.0] {
        let expected = eval_expr_f64(&arena, atan_integrand, &[(x, sample)]).unwrap();
        let got = eval_expr_f64(&arena, atan_deriv, &[(x, sample)]).unwrap();
        assert!((got - expected).abs() < 1e-9, "atan deriv mismatch at {sample}: {got} vs {expected}");
    }

    // Trig power & hyperbolic integrals
    for expr_s in ["sin(x)^2", "cos(x)^2", "sinh(2*x)", "cosh(3*x)", "1/sqrt(9 - x^2)"] {
        let ex = parse_expr(expr_s, ParseMode::Lenient, &mut arena, &mut budget).unwrap();
        let res = integrate(&mut arena, ex, x, &mut budget)
            .unwrap_or_else(|e| panic!("failed to integrate {expr_s}: {e}"));
        let d = diff(&mut arena, res.antiderivative, x, &mut budget).unwrap();
        for sample in [0.25_f64, 0.7, -0.4] {
            let expected = eval_expr_f64(&arena, ex, &[(x, sample)]).unwrap();
            let got = eval_expr_f64(&arena, d, &[(x, sample)]).unwrap();
            assert!(
                (got - expected).abs() < 1e-8,
                "{expr_s}: deriv mismatch at {sample}: {got} vs {expected}"
            );
        }
    }
}

#[test]
fn complex_quadratic_and_nonlinear_elementary_solving() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");
    let zero = arena.int(0, &mut budget).unwrap();

    // Complex conjugate roots: x^2 + 2*x + 5 = 0 => {-1 - 2*i, -1 + 2*i}
    let q = parse_expr("x^2 + 2*x + 5", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let c_res =
        solve_equation_complex(&mut arena, q, zero, x, QuadMethod::QuadraticFormula, &mut budget)
            .unwrap();
    match c_res.solution {
        EquationSolution::Roots(roots) => {
            assert_eq!(roots.len(), 2);
            let s0 = format_expr(&arena, roots[0], FormatKind::Plain);
            let s1 = format_expr(&arena, roots[1], FormatKind::Plain);
            assert!(s0.contains('i') && s1.contains('i'), "got roots: {s0}, {s1}");
        }
        other => panic!("expected complex roots, got {other:?}"),
    }

    // Nonlinear: exp(2*x) = 5 => x = 1/2*ln(5)
    let lhs_e = parse_expr("exp(2*x)", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let rhs_5 = arena.int(5, &mut budget).unwrap();
    let exp_res =
        solve_equation(&mut arena, lhs_e, rhs_5, x, QuadMethod::QuadraticFormula, &mut budget)
            .unwrap();
    let EquationSolution::Roots(roots) = exp_res.solution else {
        panic!("expected exp root");
    };
    let val = eval_expr_f64(&arena, roots[0], &[]).unwrap();
    assert!((val - 0.5 * 5.0_f64.ln()).abs() < 1e-10);

    // Nonlinear: abs(x - 3) = 5 => {-2, 8}
    let lhs_a = parse_expr("abs(x - 3)", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let abs_res =
        solve_equation(&mut arena, lhs_a, rhs_5, x, QuadMethod::QuadraticFormula, &mut budget)
            .unwrap();
    let EquationSolution::Roots(abs_roots) = abs_res.solution else {
        panic!("expected abs roots");
    };
    let rendered: Vec<String> = abs_roots
        .iter()
        .map(|&r| format_expr(&arena, r, FormatKind::Plain))
        .collect();
    assert_eq!(rendered, vec!["-2", "8"]);

    // Nonlinear: ln(x + 1) = 2 => exp(2) - 1
    let lhs_l = parse_expr("ln(x + 1)", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let rhs_2 = arena.int(2, &mut budget).unwrap();
    let ln_res =
        solve_equation(&mut arena, lhs_l, rhs_2, x, QuadMethod::QuadraticFormula, &mut budget)
            .unwrap();
    let EquationSolution::Roots(ln_roots) = ln_res.solution else {
        panic!("expected ln root");
    };
    let ln_val = eval_expr_f64(&arena, ln_roots[0], &[]).unwrap();
    assert!((ln_val - (2.0_f64.exp() - 1.0)).abs() < 1e-10);
}

#[test]
fn matrix_transpose_matmul_and_numeric_rk4_plot_sampler() {
    let mut budget = Budget::default_native();
    let a = ExactMatrix::new(
        2,
        3,
        vec![
            ExactRat::from_i64(1),
            ExactRat::from_i64(2),
            ExactRat::from_i64(3),
            ExactRat::from_i64(4),
            ExactRat::from_i64(5),
            ExactRat::from_i64(6),
        ],
    )
    .unwrap();
    let at = a.transpose();
    assert_eq!((at.rows, at.cols), (3, 2));
    assert_eq!(at.get(2, 0), &ExactRat::from_i64(3));
    let gram = a.matmul(&at, &mut budget).unwrap();
    assert_eq!((gram.rows, gram.cols), (2, 2));
    assert_eq!(gram.get(0, 0), &ExactRat::from_i64(14));
    assert_eq!(gram.get(0, 1), &ExactRat::from_i64(32));
    assert_eq!(gram.get(1, 1), &ExactRat::from_i64(77));

    let mut arena = ExprArena::new();
    let x = arena.intern_sym("x");
    let t = arena.intern_sym("t");
    let y = arena.intern_sym("y");
    let v = arena.intern_sym("v");

    // Simpson quadrature: int_0^pi sin(x) dx = 2.0
    let sinx = parse_expr("sin(x)", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let integral =
        nintegrate_simpson(&arena, sinx, x, 0.0, core::f64::consts::PI, 1e-8, &mut budget).unwrap();
    assert!((integral - 2.0).abs() < 1e-7, "simpson sin(x)={integral}");

    // Root finder: cos(x) - x = 0 on [0, 1] => Dottie number ~ 0.7390851332
    let dottie = parse_expr("cos(x) - x", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let roots = nroots_interval(&arena, dottie, x, 0.0, 1.0, 200, &mut budget).unwrap();
    assert_eq!(roots.len(), 1);
    assert!((roots[0] - 0.7390851332151607).abs() < 1e-8);

    // RK4 1st order: y' = -y, y(0) = 1 => y(1) = e^-1
    let rhs1 = parse_expr("-y", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let sol1 = ode_rk4_1st(&arena, rhs1, t, y, 0.0, 1.0, 1.0, 50, &mut budget).unwrap();
    let (_, y_end) = *sol1.last().unwrap();
    assert!((y_end - (-1.0_f64).exp()).abs() < 1e-6);

    // RK4 2nd order: y'' = -y, y(0)=1, y'(0)=0 => y(pi/2)=0, y'(pi/2)=-1
    let sol2 = ode_rk4_2nd(
        &arena,
        rhs1,
        t,
        y,
        v,
        0.0,
        1.0,
        0.0,
        core::f64::consts::FRAC_PI_2,
        100,
        &mut budget,
    )
    .unwrap();
    let (_, y_f, v_f) = *sol2.last().unwrap();
    assert!(y_f.abs() < 1e-6 && (v_f + 1.0).abs() < 1e-6);

    // Plot sampler: removable hole at (1, 2) and root at x = -1 for (x^2 - 1)/(x - 1)
    let hole_expr =
        parse_expr("(x^2 - 1)/(x - 1)", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let rep = sample_plot_2d(&mut arena, hole_expr, x, &[], -3.0, 3.0, 240, &mut budget).unwrap();
    assert!(!rep.segments.is_empty());
    assert!(rep.roots.iter().any(|&r| (r + 1.0).abs() < 1e-4), "roots: {:?}", rep.roots);
    assert!(
        rep.holes.iter().any(|&(hx, hy)| (hx - 1.0).abs() < 0.05 && (hy - 2.0).abs() < 0.1),
        "holes: {:?}",
        rep.holes
    );

    // Plot sampler with parameter binding a*sin(x), a=2.5
    let param_expr =
        parse_expr("a*sin(x)", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let a_sym = arena.intern_sym("a");
    let rep2 = sample_plot_2d(
        &mut arena,
        param_expr,
        x,
        &[(a_sym, 2.5)],
        -3.5,
        3.5,
        240,
        &mut budget,
    )
    .unwrap();
    assert!(
        rep2.extrema.iter().any(|&(ex, ey)| (ex - core::f64::consts::FRAC_PI_2).abs() < 0.05 && (ey - 2.5).abs() < 0.05),
        "extrema: {:?}",
        rep2.extrema
    );
}
