use qedx_core::{
    Budget, EquationSolution, ExactRat, ExprArena, LimitPoint, LimitValue, QuadMethod, diff,
    eval_expr_f64, integrate, limit, simplify_identities, solve_equation, verify_graph,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::is_equiv_str;

fn eval_id_plain(src: &str) -> (String, bool) {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let root = parse_expr(src, ParseMode::Lenient, &mut arena, &mut budget)
        .unwrap_or_else(|e| panic!("parse failed for `{src}`: {e}"));
    let g = simplify_identities(&mut arena, root, &mut budget)
        .unwrap_or_else(|e| panic!("simplify_identities failed for `{src}`: {e}"));
    let verified = verify_graph(&arena, &g, &mut budget).is_ok();
    (format_expr(&arena, g.final_expr, FormatKind::Plain), verified)
}

fn solve_plain(eq_src: &str, var_name: &str) -> Vec<String> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let eq = parse_expr(eq_src, ParseMode::Lenient, &mut arena, &mut budget)
        .unwrap_or_else(|e| panic!("parse failed for `{eq_src}`: {e}"));
    let qedx_core::ExprNode::Rel(qedx_core::RelOp::Eq, lhs, rhs) = arena.node(eq).clone() else {
        panic!("expected equality in `{eq_src}`");
    };
    let var = arena.intern_sym(var_name);
    let res = solve_equation(&mut arena, lhs, rhs, var, QuadMethod::QuadraticFormula, &mut budget)
        .unwrap_or_else(|e| panic!("solve failed for `{eq_src}`: {e}"));
    match res.solution {
        EquationSolution::Roots(rs) => rs
            .iter()
            .map(|&r| format_expr(&arena, r, FormatKind::Plain))
            .collect(),
        EquationSolution::NoRealSolution => Vec::new(),
        EquationSolution::AllReals => vec![String::from("AllReals")],
    }
}

#[test]
fn phase2_rational_poly_gcd_radicals_and_logs() {
    let (s1, ok1) = eval_id_plain("(x^2 - 1)/(x - 1)");
    assert!(ok1 && (s1 == "x + 1" || s1 == "1 + x"), "got {s1}");

    let (s2, ok2) = eval_id_plain("(x^3 - 1)/(x - 1)");
    assert!(ok2);
    let mut budget = Budget::default_native();
    assert!(is_equiv_str(&s2, "x^2 + x + 1", &mut budget).equivalent, "got {s2}");

    let (s3, ok3) = eval_id_plain("(x^2 - 1)/(x^2 - 2*x + 1)");
    assert!(ok3);
    assert!(is_equiv_str(&s3, "(x + 1)/(x - 1)", &mut budget).equivalent, "got {s3}");

    assert_eq!(eval_id_plain("sqrt(2)*sqrt(8)"), ("4".into(), true));
    let (r_prod, ok_rp) = eval_id_plain("sqrt(6)*sqrt(10)");
    assert!(ok_rp && r_prod == "2*sqrt(15)", "got {r_prod}");

    assert_eq!(eval_id_plain("1/sqrt(2)"), ("1/2*sqrt(2)".into(), true));
    let (r1, ok_r1) = eval_id_plain("1/(sqrt(3) + 1)");
    assert!(ok_r1 && is_equiv_str(&r1, "(sqrt(3) - 1)/2", &mut budget).equivalent, "got {r1}");
    assert!(!r1.contains("/(sqrt(3)"), "denominator still contains radical: {r1}");

    let (r2, ok_r2) = eval_id_plain("1/(2 - sqrt(3))");
    assert!(ok_r2 && is_equiv_str(&r2, "2 + sqrt(3)", &mut budget).equivalent, "got {r2}");

    let (r3, ok_r3) = eval_id_plain("1/(sqrt(5) - sqrt(2))");
    assert!(
        ok_r3 && is_equiv_str(&r3, "(sqrt(5) + sqrt(2))/3", &mut budget).equivalent,
        "got {r3}"
    );
    assert!(!r3.contains("/(sqrt("), "denominator still contains radical: {r3}");

    assert_eq!(eval_id_plain("ln(6) - ln(2)"), ("ln(3)".into(), true));
    assert_eq!(eval_id_plain("2*ln(3) - ln(9)"), ("0".into(), true));
    assert_eq!(eval_id_plain("ln(2*x) - ln(x)"), ("ln(2)".into(), true));
}

#[test]
fn phase2_parametric_abs_and_radical_equations() {
    let mut budget = Budget::default_native();

    // Parametric linear & quadratic
    let p_lin = solve_plain("a*x + b = c", "x");
    assert_eq!(p_lin.len(), 1);
    assert!(is_equiv_str(&p_lin[0], "(c - b)/a", &mut budget).equivalent, "got {:?}", p_lin);

    let p_quad = solve_plain("x^2 - a^2 = 0", "x");
    assert_eq!(p_quad, vec!["-a", "a"]);

    // Abs equations
    assert_eq!(solve_plain("|2*x - 1| = x + 3", "x"), vec!["-2/3", "4"]);
    assert!(solve_plain("|x| = x - 2", "x").is_empty());
    assert_eq!(solve_plain("|x - 1| = |2*x + 3|", "x"), vec!["-4", "-2/3"]);

    // Radical equations with extraneous root rejection
    assert_eq!(solve_plain("sqrt(x + 6) = x", "x"), vec!["3"]);
    assert_eq!(solve_plain("sqrt(x + 3) + sqrt(x) = 3", "x"), vec!["1"]);
    assert_eq!(solve_plain("sqrt(2*x + 1) - sqrt(x) = 1", "x"), vec!["0", "4"]);
}

#[test]
fn phase2_inverse_trig_hyperbolic_and_log_integrals() {
    let cases = [
        ("1/sqrt(x^2 + 4)", 1.3),
        ("1/sqrt(x^2 - 4)", 3.1),
        ("sec(x)^2", 0.4),
        ("csc(x)^2", 0.7),
        ("sec(x)*tan(x)", 0.4),
        ("csc(x)*cot(x)", 0.7),
        ("sec(x)", 0.4),
        ("csc(x)", 0.7),
        ("cot(x)", 0.7),
        ("tanh(x)", 0.6),
        ("asin(x)", 0.4),
        ("acos(x)", 0.4),
        ("atan(x)", 0.8),
        ("asinh(x)", 0.7),
        ("acosh(x)", 1.8),
        ("atanh(x)", 0.4),
        ("ln(2*x + 1)", 1.2),
        ("log10(x)", 1.7),
        ("log2(x)", 1.7),
    ];

    for (src, pt) in cases {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();
        let x = arena.intern_sym("x");
        let f = parse_expr(src, ParseMode::Lenient, &mut arena, &mut budget).unwrap();
        let res = integrate(&mut arena, f, x, &mut budget)
            .unwrap_or_else(|e| panic!("integrate failed for `{src}`: {e}"));
        let deriv = diff(&mut arena, res.antiderivative, x, &mut budget).unwrap();
        let f_val = eval_expr_f64(&arena, f, &[(x, pt)]).unwrap();
        let d_val = eval_expr_f64(&arena, deriv, &[(x, pt)]).unwrap();
        assert!(
            (f_val - d_val).abs() < 1e-9,
            "integral check failed for `{src}` at x={pt}: d/dx(F)={d_val} vs f={f_val} (F={})",
            format_expr(&arena, res.antiderivative, FormatKind::Plain)
        );
    }
}

#[test]
fn phase2_one_sided_and_transcendental_limits() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");

    let run_lim = |a: &mut ExprArena, b: &mut Budget, s: &str, pt: LimitPoint| -> LimitValue {
        let e = parse_expr(s, ParseMode::Lenient, a, b).unwrap();
        limit(a, e, x, pt, b).unwrap()
    };

    assert_eq!(run_lim(&mut arena, &mut budget, "1/x", LimitPoint::FromRight(ExactRat::zero())), LimitValue::PosInf);
    assert_eq!(run_lim(&mut arena, &mut budget, "1/x", LimitPoint::FromLeft(ExactRat::zero())), LimitValue::NegInf);
    assert_eq!(run_lim(&mut arena, &mut budget, "1/x", LimitPoint::Finite(ExactRat::zero())), LimitValue::DoesNotExist);
    assert_eq!(run_lim(&mut arena, &mut budget, "1/x^2", LimitPoint::Finite(ExactRat::zero())), LimitValue::PosInf);

    let zero = ExactRat::zero();
    assert_eq!(
        run_lim(&mut arena, &mut budget, "|x|/x", LimitPoint::FromRight(zero.clone())),
        LimitValue::Finite(arena.int(1, &mut budget).unwrap())
    );
    assert_eq!(
        run_lim(&mut arena, &mut budget, "|x|/x", LimitPoint::FromLeft(zero.clone())),
        LimitValue::Finite(arena.int(-1, &mut budget).unwrap())
    );
    assert_eq!(run_lim(&mut arena, &mut budget, "|x|/x", LimitPoint::Finite(zero)), LimitValue::DoesNotExist);

    assert_eq!(
        run_lim(&mut arena, &mut budget, "floor(x)", LimitPoint::FromLeft(ExactRat::one())),
        LimitValue::Finite(arena.int(0, &mut budget).unwrap())
    );
    assert_eq!(
        run_lim(&mut arena, &mut budget, "floor(x)", LimitPoint::FromRight(ExactRat::one())),
        LimitValue::Finite(arena.int(1, &mut budget).unwrap())
    );
    assert_eq!(
        run_lim(&mut arena, &mut budget, "floor(x)", LimitPoint::Finite(ExactRat::one())),
        LimitValue::DoesNotExist
    );

    let euler1 = run_lim(&mut arena, &mut budget, "(1 + 1/x)^x", LimitPoint::PosInf);
    let LimitValue::Finite(e1_id) = euler1 else {
        panic!("expected Finite(e), got {:?}", euler1);
    };
    assert_eq!(format_expr(&arena, e1_id, FormatKind::Plain), "e");

    let euler6 = run_lim(&mut arena, &mut budget, "(1 + 2/x)^(3*x)", LimitPoint::PosInf);
    let LimitValue::Finite(e6_id) = euler6 else {
        panic!("expected Finite(e^6), got {:?}", euler6);
    };
    assert_eq!(format_expr(&arena, e6_id, FormatKind::Plain), "e^6");

    assert_eq!(
        run_lim(&mut arena, &mut budget, "x^2 * exp(-x)", LimitPoint::PosInf),
        LimitValue::Finite(arena.int(0, &mut budget).unwrap())
    );
    assert_eq!(
        run_lim(&mut arena, &mut budget, "x * ln(x)", LimitPoint::FromRight(ExactRat::zero())),
        LimitValue::Finite(arena.int(0, &mut budget).unwrap())
    );
    assert_eq!(
        run_lim(&mut arena, &mut budget, "(e^(2*x) - 1)/x", LimitPoint::Finite(ExactRat::zero())),
        LimitValue::Finite(arena.int(2, &mut budget).unwrap())
    );
    assert_eq!(
        run_lim(&mut arena, &mut budget, "ln(1 + 3*x)/x", LimitPoint::Finite(ExactRat::zero())),
        LimitValue::Finite(arena.int(3, &mut budget).unwrap())
    );
}
