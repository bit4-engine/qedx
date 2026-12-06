use qedx_core::{
    Budget, Constraint, ExactInt, ExactRat, ExprArena, InequalityProof, PropProofResult, UniPoly,
    binomial_prob, catalan, combinations, factorial, hypergeometric_prob, multinomial, parse_prop,
    permutations, prove_cauchy_schwarz, prove_poly_nonneg, prove_prop, prove_sum_induction,
    simplify_identities, verify_graph,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};

#[test]
fn polynomial_division_gcd_and_factoring_over_q() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");

    // 2*x^3 - 2*x = 2*x*(x - 1)*(x + 1)
    let e1 = parse_expr("2*x^3 - 2*x", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let p1 = UniPoly::from_expr(&arena, e1, x, &mut budget).unwrap().unwrap();
    let f1 = p1.factor_over_q(&mut budget).unwrap();
    assert_eq!(f1.content, ExactRat::from_i32(2));
    assert_eq!(f1.factors.len(), 3);

    // x^4 - 1 = (x - 1)*(x + 1)*(x^2 + 1)
    let e2 = parse_expr("x^4 - 1", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let p2 = UniPoly::from_expr(&arena, e2, x, &mut budget).unwrap().unwrap();
    let f2 = p2.factor_over_q(&mut budget).unwrap();
    assert_eq!(f2.factors.len(), 3);

    // Repeated root: (x - 2)^2 * (x + 3)
    let e3 = parse_expr("(x - 2)^2 * (x + 3)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let p3 = UniPoly::from_expr(&arena, e3, x, &mut budget).unwrap().unwrap();
    let f3 = p3.factor_over_q(&mut budget).unwrap();
    assert!(f3.factors.iter().any(|(_, m)| *m == 2));

    // Polynomial div_rem and GCD
    let (q, r) = p2.div_rem(&p1.monic(&mut budget).unwrap(), &mut budget).unwrap();
    let recon = q.mul(&p1.monic(&mut budget).unwrap(), &mut budget).unwrap().add(&r, &mut budget).unwrap();
    assert_eq!(recon, p2);
    let g = p1.gcd(&p2, &mut budget).unwrap();
    // GCD(2x(x-1)(x+1), (x-1)(x+1)(x^2+1)) = x^2 - 1
    assert_eq!(g.degree(), 2);
    assert_eq!(g.coeffs[0], ExactRat::from_i32(-1));
}

#[test]
fn combinatorics_and_exact_discrete_probability() {
    let mut budget = Budget::default_native();
    assert_eq!(factorial(6, &mut budget).unwrap(), ExactInt::from_i64(720));
    assert_eq!(permutations(10, 3, &mut budget).unwrap(), ExactInt::from_i64(720));
    assert_eq!(combinations(52, 5, &mut budget).unwrap(), ExactInt::from_i64(2_598_960));
    assert_eq!(catalan(5, &mut budget).unwrap(), ExactInt::from_i64(42));
    assert_eq!(multinomial(&[2, 2, 1], &mut budget).unwrap(), ExactInt::from_i64(30));

    // Binomial(4, 2, 1/2) = 6 * (1/16) = 3/8
    let p = ExactRat::Small(1, 2);
    assert_eq!(
        binomial_prob(4, 2, &p, &mut budget).unwrap(),
        ExactRat::Small(3, 8)
    );

    // Hypergeometric: 52 cards, 4 aces, draw 5, get 2 aces
    let hg = hypergeometric_prob(52, 4, 5, 2, &mut budget).unwrap();
    assert!(hg > ExactRat::zero() && hg < ExactRat::one());
}

#[test]
fn trig_log_exp_exact_identities() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    let e1 = parse_expr("sin(pi/6) + cos(pi/3)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let g1 = simplify_identities(&mut arena, e1, &mut budget).unwrap();
    verify_graph(&arena, &g1, &mut budget).unwrap();
    assert_eq!(format_expr(&arena, g1.final_expr, FormatKind::Plain), "1");

    let e2 = parse_expr("sin(x)^2 + cos(x)^2", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let g2 = simplify_identities(&mut arena, e2, &mut budget).unwrap();
    verify_graph(&arena, &g2, &mut budget).unwrap();
    assert_eq!(format_expr(&arena, g2.final_expr, FormatKind::Plain), "1");

    let e3 = parse_expr("ln(e^x) + exp(ln(y))", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let g3 = simplify_identities(&mut arena, e3, &mut budget).unwrap();
    verify_graph(&arena, &g3, &mut budget).unwrap();
    let y_var = arena.var("y", &mut budget).unwrap();
    assert!(g3.constraints.contains(&Constraint::Positive(y_var)));
    assert_eq!(format_expr(&arena, g3.final_expr, FormatKind::Plain), "x + y");
}

#[test]
fn formal_proofs_logic_sos_cauchy_schwarz_and_induction() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    // 1. Propositional logic: P -> Q, Q -> R |- P -> R (valid)
    let p1 = parse_prop("P -> Q").unwrap();
    let p2 = parse_prop("Q -> R").unwrap();
    let goal = parse_prop("P -> R").unwrap();
    let res = prove_prop(&[p1.clone(), p2], &goal, &mut budget).unwrap();
    assert!(matches!(res, PropProofResult::Valid { .. }));

    // Affirming the consequent: P -> Q, Q |- P (refuted with P=false, Q=true)
    let q_atom = parse_prop("Q").unwrap();
    let p_atom = parse_prop("P").unwrap();
    let bad = prove_prop(&[p1, q_atom], &p_atom, &mut budget).unwrap();
    assert!(matches!(bad, PropProofResult::Refuted { .. }));

    // 2. SOS proofs & refutations
    let x = arena.intern_sym("x");
    let sos_e = parse_expr("x^2 - 4*x + 5", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let sos_p = UniPoly::from_expr(&arena, sos_e, x, &mut budget).unwrap().unwrap();
    assert!(matches!(
        prove_poly_nonneg(&sos_p, &mut budget).unwrap(),
        InequalityProof::Proved { .. }
    ));

    let biquad_e = parse_expr("x^4 - 2*x^2 + 1", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let biquad_p = UniPoly::from_expr(&arena, biquad_e, x, &mut budget).unwrap().unwrap();
    assert!(matches!(
        prove_poly_nonneg(&biquad_p, &mut budget).unwrap(),
        InequalityProof::Proved { .. }
    ));

    let ref_e = parse_expr("x^2 - 4*x + 3", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let ref_p = UniPoly::from_expr(&arena, ref_e, x, &mut budget).unwrap().unwrap();
    let refuted = prove_poly_nonneg(&ref_p, &mut budget).unwrap();
    match refuted {
        InequalityProof::Refuted { counterexample, value, .. } => {
            assert_eq!(counterexample, ExactRat::from_i32(2));
            assert_eq!(value, ExactRat::from_i32(-1));
        }
        _ => panic!("expected Refuted"),
    }

    // 3. Cauchy-Schwarz Lagrange identity
    let u = vec![ExactRat::from_i32(1), ExactRat::from_i32(2), ExactRat::from_i32(3)];
    let v = vec![ExactRat::from_i32(4), ExactRat::from_i32(-5), ExactRat::from_i32(6)];
    let (lhs, rhs, gap) = prove_cauchy_schwarz(&u, &v, &mut budget).unwrap();
    assert!(lhs <= rhs && rhs.sub(&lhs, &mut budget).unwrap() == gap);

    // 4. Induction: sum_{k=1}^n k^2 = n(n+1)(2n+1)/6 (valid) vs n^2/2 (refuted)
    let k_sym = arena.intern_sym("k");
    let n_sym = arena.intern_sym("n");
    let fk = parse_expr("k^2", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let fn_ok = parse_expr("n*(n+1)*(2*n+1)/6", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let pk = UniPoly::from_expr(&arena, fk, k_sym, &mut budget).unwrap().unwrap();
    let pn_ok = UniPoly::from_expr(&arena, fn_ok, n_sym, &mut budget).unwrap().unwrap();
    assert!(prove_sum_induction(&pk, &pn_ok, &mut budget).unwrap().valid);

    let fn_bad = parse_expr("n^2 / 2", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let pn_bad = UniPoly::from_expr(&arena, fn_bad, n_sym, &mut budget).unwrap().unwrap();
    let ind_bad = prove_sum_induction(&pk, &pn_bad, &mut budget).unwrap();
    assert!(!ind_bad.valid);
    assert_eq!(ind_bad.counterexample_n, Some(1));
}
