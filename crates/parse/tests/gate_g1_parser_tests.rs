use qedx_core::{Budget, ExprArena, ExprNode, UnaryOp, simplify, verify_graph};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn gen_ast(rng: &mut Rng, arena: &mut ExprArena, depth: u8, budget: &mut Budget) -> qedx_core::ExprId {
    if depth == 0 {
        return match rng.next() % 5 {
            0 => arena.int((rng.next() % 7) as i64 - 3, budget).unwrap(),
            1 => arena.int((rng.next() % 11) as i64 + 1, budget).unwrap(),
            2 => arena.var("x", budget).unwrap(),
            3 => arena.var("y", budget).unwrap(),
            _ => arena.var("z", budget).unwrap(),
        };
    }

    match rng.next() % 8 {
        0 => {
            let a = gen_ast(rng, arena, depth - 1, budget);
            let b = gen_ast(rng, arena, depth - 1, budget);
            arena.add(vec![a, b], budget).unwrap()
        }
        1 => {
            let a = gen_ast(rng, arena, depth - 1, budget);
            let b = gen_ast(rng, arena, depth - 1, budget);
            arena.sub(a, b, budget).unwrap()
        }
        2 => {
            let a = gen_ast(rng, arena, depth - 1, budget);
            let b = gen_ast(rng, arena, depth - 1, budget);
            arena.mul(vec![a, b], budget).unwrap()
        }
        3 => {
            let a = gen_ast(rng, arena, depth - 1, budget);
            let exp = arena.int(((rng.next() % 3) + 1) as i64, budget).unwrap();
            arena.pow(a, exp, budget).unwrap()
        }
        4 => {
            let a = gen_ast(rng, arena, depth - 1, budget);
            arena.unary(UnaryOp::Sin, a, budget).unwrap()
        }
        5 => {
            let a = gen_ast(rng, arena, depth - 1, budget);
            arena.unary(UnaryOp::Cos, a, budget).unwrap()
        }
        6 => {
            let a = gen_ast(rng, arena, depth - 1, budget);
            arena.neg(a, budget).unwrap()
        }
        _ => gen_ast(rng, arena, 0, budget),
    }
}

#[test]
fn gate_g1_trig_power_juxtaposition_and_unknown_function_policy() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    // sin^2(x) must parse identically to (sin(x))^2 in both modes
    let trig_pow_strict = parse_expr("sin^2(x)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let trig_pow_plain = parse_expr("sin(x)^2", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    assert_eq!(trig_pow_strict, trig_pow_plain);

    let trig_pow_neg = parse_expr("cos^-1(x)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let trig_pow_neg_plain =
        parse_expr("cos(x)^-1", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    assert_eq!(trig_pow_neg, trig_pow_neg_plain);
    let x = arena.var("x", &mut budget).unwrap();
    let cos_x = arena.unary(UnaryOp::Cos, x, &mut budget).unwrap();
    let minus_one = arena.int(-1, &mut budget).unwrap();
    let expected_cos_neg1 = arena.pow(cos_x, minus_one, &mut budget).unwrap();
    assert_eq!(
        simplify(&mut arena, trig_pow_neg, &mut budget).unwrap().final_expr,
        simplify(&mut arena, expected_cos_neg1, &mut budget).unwrap().final_expr
    );

    // sin x: allowed in Lenient as unary function call, rejected in Strict
    let sin_x_len = parse_expr("sin x", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    assert_eq!(sin_x_len, arena.unary(UnaryOp::Sin, x, &mut budget).unwrap());
    assert!(parse_expr("sin x", ParseMode::Strict, &mut arena, &mut budget).is_err());

    // Unknown function f(x) vs implicit multiplication x(x + 1)
    let f_err = parse_expr("f(x)", ParseMode::Strict, &mut arena, &mut budget).unwrap_err();
    assert!(format!("{f_err}").contains("unknown function 'f(...)'"), "f_err={f_err}");
    assert!(parse_expr("x(x + 1)", ParseMode::Lenient, &mut arena, &mut budget).is_ok());

    // Ensure "sin*x" does NOT parse as sin(x) (lexer/parser must not collapse sin into Sin(x))
    assert!(parse_expr("sin*x", ParseMode::Strict, &mut arena, &mut budget).is_err());

    // Verify simplified form isn't ExprNode::Var("sin")
    let g = simplify(&mut arena, trig_pow_strict, &mut budget).unwrap();
    verify_graph(&arena, &g, &mut budget).unwrap();
    assert!(!matches!(arena.node(g.final_expr), ExprNode::Var(_)));
}

#[test]
fn gate_g1_strict_formatter_roundtrip_200_asts() {
    let mut rng = Rng(0x6a09_e667_f3bc_c908_u64);
    for idx in 0..200 {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();
        let depth = ((rng.next() % 3) + 1) as u8;
        let ast = gen_ast(&mut rng, &mut arena, depth, &mut budget);
        let formatted = format_expr(&arena, ast, FormatKind::Plain);
        let reparsed = parse_expr(&formatted, ParseMode::Strict, &mut arena, &mut budget)
            .unwrap_or_else(|e| panic!("roundtrip parse failed at #{idx} '{formatted}': {e}"));
        let g_orig = simplify(&mut arena, ast, &mut budget).unwrap();
        let g_re = simplify(&mut arena, reparsed, &mut budget).unwrap();
        assert_eq!(
            g_orig.final_expr, g_re.final_expr,
            "mismatch at #{idx}: formatted='{formatted}'"
        );
    }
}
