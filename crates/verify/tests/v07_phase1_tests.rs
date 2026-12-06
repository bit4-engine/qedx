use qedx_core::{
    Budget, ExprArena, diff, eval_expr_f64, simplify, simplify_identities, verify_graph,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_phys::prove_dimensional_consistency;
use qedx_units::DimVec;
use qedx_verify::is_equiv_str;

fn eval_plain(src: &str) -> (String, bool) {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let root = parse_expr(src, ParseMode::Lenient, &mut arena, &mut budget)
        .unwrap_or_else(|e| panic!("parse failed for `{src}`: {e}"));
    let g = simplify_identities(&mut arena, root, &mut budget)
        .unwrap_or_else(|e| panic!("simplify failed for `{src}`: {e}"));
    let verified = verify_graph(&arena, &g, &mut budget).is_ok();
    (format_expr(&arena, g.final_expr, FormatKind::Plain), verified)
}

#[test]
fn phase1_factorial_parsing_eval_and_errors() {
    assert_eq!(eval_plain("5!"), ("120".into(), true));
    assert_eq!(eval_plain("0!"), ("1".into(), true));
    assert_eq!(eval_plain("factorial(6)"), ("720".into(), true));
    assert_eq!(eval_plain("-5!"), ("-120".into(), true));
    assert_eq!(eval_plain("2^3!"), ("64".into(), true));
    assert_eq!(eval_plain("(2 + 3)!"), ("120".into(), true));
    assert_eq!(eval_plain("5! + log10(1000) + i^2"), ("122".into(), true));

    // Large exact factorial: 25!
    let (f25, ok) = eval_plain("25!");
    assert!(ok);
    assert_eq!(f25, "15511210043330985984000000");

    // Negative / non-integer factorial must fail with DomainError
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let neg_f = parse_expr("(-3)!", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    assert!(simplify(&mut arena, neg_f, &mut budget).is_err());

    let half_f = parse_expr("(1/2)!", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    assert!(simplify(&mut arena, half_f, &mut budget).is_err());

    // Differentiating discrete x! rejects variable dependency, constant 5! gives 0
    let dx_sym = parse_expr("x!", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let x = arena.intern_sym("x");
    assert!(diff(&mut arena, dx_sym, x, &mut budget).is_err());
    let dx_const = parse_expr("5!", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let d_const = diff(&mut arena, dx_const, x, &mut budget).unwrap();
    let d_sim = simplify(&mut arena, d_const, &mut budget).unwrap().final_expr;
    assert_eq!(format_expr(&arena, d_sim, FormatKind::Plain), "0");
}

#[test]
fn phase1_log10_log2_and_exp_inverse_identities() {
    assert_eq!(eval_plain("log10(1000)"), ("3".into(), true));
    assert_eq!(eval_plain("log10(1/100)"), ("-2".into(), true));
    assert_eq!(eval_plain("log(100)"), ("2".into(), true));
    assert_eq!(eval_plain("log2(32)"), ("5".into(), true));
    assert_eq!(eval_plain("log2(1/8)"), ("-3".into(), true));
    assert_eq!(eval_plain("log(2, 8)"), ("3".into(), true));
    assert_eq!(eval_plain("log(10, 10000)"), ("4".into(), true));
    assert_eq!(eval_plain(r"\log_{10}(100)"), ("2".into(), true));
    assert_eq!(eval_plain(r"\log_{2}(16)"), ("4".into(), true));

    let mut budget = Budget::default_native();
    let eq_log = is_equiv_str("log(3, 9)", "2", &mut budget);
    assert!(eq_log.equivalent);
    let eq_ltex = is_equiv_str(r"\log_{3}(27)", "3", &mut budget);
    assert!(eq_ltex.equivalent);

    // e^ln(x) -> x and 10^log10(x) -> x
    assert_eq!(eval_plain("e^ln(x)"), ("x".into(), true));
    assert_eq!(eval_plain("10^log10(x)"), ("x".into(), true));
    assert_eq!(eval_plain("2^log2(x)"), ("x".into(), true));
}

#[test]
fn phase1_trig_reciprocals_hyperbolics_and_derivatives() {
    assert_eq!(eval_plain("sec(0)"), ("1".into(), true));
    assert_eq!(eval_plain("sec(pi/3)"), ("2".into(), true));
    assert_eq!(eval_plain("csc(pi/6)"), ("2".into(), true));
    assert_eq!(eval_plain("cot(pi/4)"), ("1".into(), true));
    assert_eq!(eval_plain("asinh(0)"), ("0".into(), true));
    assert_eq!(eval_plain("acosh(1)"), ("0".into(), true));
    assert_eq!(eval_plain("atanh(0)"), ("0".into(), true));

    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");

    let cases = [
        ("sec(x)", "sec(x)*tan(x)", 0.4),
        ("csc(x)", "-csc(x)*cot(x)", 0.7),
        ("cot(x)", "-csc(x)^2", 0.7),
        ("asinh(x)", "1/sqrt(x^2 + 1)", 0.6),
        ("acosh(x)", "1/sqrt(x^2 - 1)", 1.5),
        ("atanh(x)", "1/(1 - x^2)", 0.4),
        ("log10(x)", "1/(x*ln(10))", 1.7),
        ("log2(x)", "1/(x*ln(2))", 1.7),
    ];
    for (expr_s, expected_s, pt) in cases {
        let e = parse_expr(expr_s, ParseMode::Lenient, &mut arena, &mut budget).unwrap();
        let d = diff(&mut arena, e, x, &mut budget).unwrap();
        let exp_e = parse_expr(expected_s, ParseMode::Lenient, &mut arena, &mut budget).unwrap();
        let got_v = eval_expr_f64(&arena, d, &[(x, pt)]).unwrap();
        let exp_v = eval_expr_f64(&arena, exp_e, &[(x, pt)]).unwrap();
        assert!(
            (got_v - exp_v).abs() < 1e-10,
            "derivative mismatch for {expr_s}: got {got_v} vs {exp_v}"
        );
    }
}

#[test]
fn phase1_floor_ceil_round_sign_pipes_and_binom() {
    assert_eq!(eval_plain("floor(7/2)"), ("3".into(), true));
    assert_eq!(eval_plain("floor(-7/2)"), ("-4".into(), true));
    assert_eq!(eval_plain("ceil(7/2)"), ("4".into(), true));
    assert_eq!(eval_plain("ceil(-7/2)"), ("-3".into(), true));
    assert_eq!(eval_plain("round(5/2)"), ("3".into(), true));
    assert_eq!(eval_plain("round(-5/2)"), ("-3".into(), true));
    assert_eq!(eval_plain("sign(-42)"), ("-1".into(), true));
    assert_eq!(eval_plain("sign(0)"), ("0".into(), true));
    assert_eq!(eval_plain("sign(pi)"), ("1".into(), true));

    // LaTeX delimiters and binomial
    assert_eq!(eval_plain(r"\lfloor 7/2 \rfloor"), ("3".into(), true));
    assert_eq!(eval_plain(r"\lceil -3/2 \rceil"), ("-1".into(), true));
    assert_eq!(eval_plain(r"\binom{10}{3}"), ("120".into(), true));

    // Pipe absolute value syntax
    assert_eq!(eval_plain("|2 - 9| + floor(7/2)"), ("10".into(), true));
    assert_eq!(eval_plain("|-5| + |3 - 10|"), ("12".into(), true));
    assert_eq!(eval_plain("|1 - |2 - 5||"), ("2".into(), true));

    // Combinatorics / mod in expression parser
    assert_eq!(eval_plain("comb(6, 2)"), ("15".into(), true));
    assert_eq!(eval_plain("perm(5, 3)"), ("60".into(), true));
    assert_eq!(eval_plain("catalan(4)"), ("14".into(), true));
    assert_eq!(eval_plain("mod(-3, 5)"), ("2".into(), true));
}

#[test]
fn phase1_complex_powers_and_latex_roundtrip() {
    assert_eq!(eval_plain("i^0"), ("1".into(), true));
    assert_eq!(eval_plain("i^2"), ("-1".into(), true));
    assert_eq!(eval_plain("i^3"), ("-i".into(), true));
    assert_eq!(eval_plain("i^4"), ("1".into(), true));
    assert_eq!(eval_plain("i^-1"), ("-i".into(), true));
    assert_eq!(eval_plain("(1 + i)^2"), ("2*i".into(), true));
    assert_eq!(eval_plain("(1 + i)^4"), ("-4".into(), true));
    let (v, ok) = eval_plain("(2 + i)^2");
    assert!(ok);
    assert!(v == "3 + 4*i" || v == "4*i + 3", "got {v}");

    // LaTeX formatting roundtrip
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let e = parse_expr(
        "floor(x) + ceil(y) + log10(z) + sec(x) + x!",
        ParseMode::Lenient,
        &mut arena,
        &mut budget,
    )
    .unwrap();
    let ltx = format_expr(&arena, e, FormatKind::LaTeX);
    assert!(ltx.contains(r"\lfloor") && ltx.contains(r"\lceil") && ltx.contains(r"\log_{10}"));

    // Physical dimensional consistency: new transcendental/discrete ops require dimensionless
    let rel_bad = parse_expr("y = floor(m)", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let dims_bad = [
        (String::from("y"), DimVec::DIMENSIONLESS),
        (String::from("m"), DimVec::MASS),
    ];
    assert!(!prove_dimensional_consistency(&arena, rel_bad, &dims_bad).valid);

    let rel_ok =
        parse_expr("y = log10(r) + sec(th)", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let dims_ok = [
        (String::from("y"), DimVec::DIMENSIONLESS),
        (String::from("r"), DimVec::DIMENSIONLESS),
        (String::from("th"), DimVec::DIMENSIONLESS),
    ];
    assert!(prove_dimensional_consistency(&arena, rel_ok, &dims_ok).valid);
}
