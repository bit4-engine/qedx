use qedx_core::{Budget, ExprArena, Verbosity, simplify, verify_graph};
use qedx_parse::{FormatKind, ParseMode, format_expr, format_step_graph, parse_expr};

#[test]
fn strict_precedence_and_right_associative_power() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    // 2^3^2 = 2^9 = 512
    let e = parse_expr("2^3^2", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let g = simplify(&mut arena, e, &mut budget).unwrap();
    verify_graph(&arena, &g, &mut budget).unwrap();
    assert_eq!(format_expr(&arena, g.final_expr, FormatKind::Plain), "512");

    // -2^2 = -(2^2) = -4
    let neg_sq = parse_expr("-2^2", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let g2 = simplify(&mut arena, neg_sq, &mut budget).unwrap();
    verify_graph(&arena, &g2, &mut budget).unwrap();
    assert_eq!(format_expr(&arena, g2.final_expr, FormatKind::Plain), "-4");

    // Exact decimal addition
    let dec = parse_expr("0.1 + 0.2", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let g3 = simplify(&mut arena, dec, &mut budget).unwrap();
    verify_graph(&arena, &g3, &mut budget).unwrap();
    assert_eq!(format_expr(&arena, g3.final_expr, FormatKind::Plain), "3/10");
}

#[test]
fn lenient_latex_boxed_shorthand_and_all_formatters() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    let expr = parse_expr(
        r"\boxed{\frac12 x + \frac13 x + \sqrt{12}}",
        ParseMode::Lenient,
        &mut arena,
        &mut budget,
    )
    .unwrap();
    let graph = simplify(&mut arena, expr, &mut budget).unwrap();
    verify_graph(&arena, &graph, &mut budget).unwrap();

    assert_eq!(
        format_expr(&arena, graph.final_expr, FormatKind::Plain),
        "5/6*x + 2*sqrt(3)"
    );
    assert_eq!(
        format_expr(&arena, graph.final_expr, FormatKind::LaTeX),
        r"\frac{5}{6} x + 2\sqrt{3}"
    );

    let json = format_step_graph(&arena, &graph, Verbosity::Compact, FormatKind::Json);
    assert!(json.contains("\"final\":\"5/6*x + 2*sqrt(3)\""));

    let chatml = format_step_graph(&arena, &graph, Verbosity::Standard, FormatKind::ChatMl);
    assert!(chatml.contains("<|im_start|>assistant"));
    assert!(chatml.contains(r"\boxed{\frac{5}{6} x + 2\sqrt{3}}"));
    assert!(chatml.contains("<|im_end|>"));

    // Implicit multiplication with parens
    let imp = parse_expr(
        r"\left(2x + 3x\right)",
        ParseMode::Lenient,
        &mut arena,
        &mut budget,
    )
    .unwrap();
    let imp_g = simplify(&mut arena, imp, &mut budget).unwrap();
    verify_graph(&arena, &imp_g, &mut budget).unwrap();
    assert_eq!(format_expr(&arena, imp_g.final_expr, FormatKind::Plain), "5*x");

    // Descending-degree polynomial rendering (does not alter canonical AST)
    let poly_in = parse_expr("2 + 3*x^2 - 7*x", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let poly_g = simplify(&mut arena, poly_in, &mut budget).unwrap();
    verify_graph(&arena, &poly_g, &mut budget).unwrap();
    assert_eq!(format_expr(&arena, poly_g.final_expr, FormatKind::Plain), "3*x^2 - 7*x + 2");
    assert_eq!(format_expr(&arena, poly_g.final_expr, FormatKind::LaTeX), "3x^{2} - 7x + 2");

    // True fraction rendering for negative integer powers
    let frac_in = parse_expr("1/x + 1/x", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let frac_g = simplify(&mut arena, frac_in, &mut budget).unwrap();
    verify_graph(&arena, &frac_g, &mut budget).unwrap();
    assert_eq!(format_expr(&arena, frac_g.final_expr, FormatKind::Plain), "2/x");
    assert_eq!(format_expr(&arena, frac_g.final_expr, FormatKind::LaTeX), r"\frac{2}{x}");
}
