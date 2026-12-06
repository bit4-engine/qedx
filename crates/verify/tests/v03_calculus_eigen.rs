use qedx_core::{
    Budget, EquationSolution, ExactMatrix, ExactRat, ExprArena, LimitPoint, LimitValue,
    definite_integral, diff, integrate, limit, taylor_series,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::is_equiv_expr;

#[test]
fn symbolic_diff_integrate_u_sub_by_parts_and_definite() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");

    // diff(x^3 * sin(x), x) == 3*x^2*sin(x) + x^3*cos(x)
    let e = parse_expr("x^3 * sin(x)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let d = diff(&mut arena, e, x, &mut budget).unwrap();
    let expected_d = parse_expr(
        "3*x^2*sin(x) + x^3*cos(x)",
        ParseMode::Strict,
        &mut arena,
        &mut budget,
    )
    .unwrap();
    assert!(is_equiv_expr(&mut arena, d, expected_d, &mut budget).equivalent);

    // u-substitution: integrate(2*x*exp(x^2), x) -> exp(x^2), verified via diff
    let u_in = parse_expr("2*x*exp(x^2)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let u_res = integrate(&mut arena, u_in, x, &mut budget).unwrap();
    assert_eq!(u_res.method, "u_substitution");
    let u_check = diff(&mut arena, u_res.antiderivative, x, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, u_check, u_in, &mut budget).equivalent);

    // Integration by parts: integrate(x*exp(x), x) -> (x - 1)*exp(x), verified via diff
    let bp_in = parse_expr("x*exp(x)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let bp_res = integrate(&mut arena, bp_in, x, &mut budget).unwrap();
    assert_eq!(bp_res.method, "by_parts");
    let bp_check = diff(&mut arena, bp_res.antiderivative, x, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, bp_check, bp_in, &mut budget).equivalent);

    // Definite integral: int_0^1 (3*x^2 + 2*x) dx = 1 + 1 = 2
    let def_e = parse_expr("3*x^2 + 2*x", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let zero = arena.int(0, &mut budget).unwrap();
    let one = arena.int(1, &mut budget).unwrap();
    let area = definite_integral(&mut arena, def_e, x, zero, one, &mut budget).unwrap();
    assert_eq!(format_expr(&arena, area, FormatKind::Plain), "2");
}

#[test]
fn limits_lhopital_taylor_and_matrix_eigenvalues() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");

    // Removable discontinuity: (x^2 - 1)/(x - 1) as x -> 1 == 2
    let rem_e = parse_expr("(x^2 - 1)/(x - 1)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let lim1 = limit(&mut arena, rem_e, x, LimitPoint::Finite(ExactRat::one()), &mut budget).unwrap();
    assert_eq!(lim1, LimitValue::Finite(arena.int(2, &mut budget).unwrap()));

    // L'Hopital: sin(x)/x as x -> 0 == 1
    let sinc = parse_expr("sin(x)/x", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let lim2 = limit(&mut arena, sinc, x, LimitPoint::Finite(ExactRat::zero()), &mut budget).unwrap();
    assert_eq!(lim2, LimitValue::Finite(arena.int(1, &mut budget).unwrap()));

    // Second-order L'Hopital: (1 - cos(x))/x^2 as x -> 0 == 1/2
    let cos_lim = parse_expr("(1 - cos(x))/x^2", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let lim3 = limit(&mut arena, cos_lim, x, LimitPoint::Finite(ExactRat::zero()), &mut budget).unwrap();
    assert_eq!(
        lim3,
        LimitValue::Finite(arena.rat(ExactRat::Small(1, 2), &mut budget).unwrap())
    );

    // Infinity limit: (3*x^2 + 1)/(2*x^2 - 5) as x -> +inf == 3/2
    let inf_e = parse_expr("(3*x^2 + 1)/(2*x^2 - 5)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let lim_inf = limit(&mut arena, inf_e, x, LimitPoint::PosInf, &mut budget).unwrap();
    assert_eq!(
        lim_inf,
        LimitValue::Finite(arena.rat(ExactRat::Small(3, 2), &mut budget).unwrap())
    );

    // Taylor polynomial of sin(x) around 0 order 5 == x - x^3/6 + x^5/120
    let sin_x = parse_expr("sin(x)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let t5 = taylor_series(&mut arena, sin_x, x, &ExactRat::zero(), 5, &mut budget).unwrap();
    let expected_t5 = parse_expr(
        "x - x^3/6 + x^5/120",
        ParseMode::Strict,
        &mut arena,
        &mut budget,
    )
    .unwrap();
    assert!(is_equiv_expr(&mut arena, t5, expected_t5, &mut budget).equivalent);

    // 2x2 eigenvalues: [[2, 1], [1, 2]] -> {1, 3}
    let m2 = ExactMatrix::new(
        2,
        2,
        vec![
            ExactRat::from_i32(2),
            ExactRat::from_i32(1),
            ExactRat::from_i32(1),
            ExactRat::from_i32(2),
        ],
    )
    .unwrap();
    assert_eq!(
        m2.eigenvalues(&mut arena, &mut budget).unwrap(),
        EquationSolution::Roots(vec![
            arena.int(1, &mut budget).unwrap(),
            arena.int(3, &mut budget).unwrap(),
        ])
    );

    // 3x3 diagonal/triangular eigenvalues: diag(1, 2, 3) -> {1, 2, 3}
    let m3 = ExactMatrix::new(
        3,
        3,
        vec![
            ExactRat::from_i32(1),
            ExactRat::from_i32(4),
            ExactRat::from_i32(7),
            ExactRat::zero(),
            ExactRat::from_i32(2),
            ExactRat::from_i32(5),
            ExactRat::zero(),
            ExactRat::zero(),
            ExactRat::from_i32(3),
        ],
    )
    .unwrap();
    assert_eq!(
        m3.eigenvalues(&mut arena, &mut budget).unwrap(),
        EquationSolution::Roots(vec![
            arena.int(1, &mut budget).unwrap(),
            arena.int(2, &mut budget).unwrap(),
            arena.int(3, &mut budget).unwrap(),
        ])
    );
}
