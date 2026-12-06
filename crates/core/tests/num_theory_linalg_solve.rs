use qedx_core::{
    Bound, Budget, CongruenceSolution, EquationSolution, ExactInt, ExactMatrix, ExactRat,
    ExprArena, Interval, LinearSolution, QuadMethod, RelOp, UnaryOp, extended_gcd, is_prime, lcm,
    mod_euclid, mod_inv, mod_pow, prime_factorize, solve_crt, solve_equation, solve_inequality,
    solve_linear_congruence, solve_linear_diophantine, solve_linear_system,
};

#[test]
fn number_theory_gcd_lcm_primes_modular_crt_diophantine() {
    let mut budget = Budget::default_native();

    let a = ExactInt::from_i64(240);
    let b = ExactInt::from_i64(46);
    let eg = extended_gcd(&a, &b, &mut budget).unwrap();
    assert_eq!(eg.g, ExactInt::from_i64(2));
    let bezout = a.mul(&eg.x, &mut budget).unwrap().add(&b.mul(&eg.y, &mut budget).unwrap(), &mut budget).unwrap();
    assert_eq!(bezout, eg.g);

    assert_eq!(
        lcm(&ExactInt::from_i64(12), &ExactInt::from_i64(18), &mut budget).unwrap(),
        ExactInt::from_i64(36)
    );
    assert_eq!(
        mod_euclid(&ExactInt::from_i64(-3), &ExactInt::from_i64(7), &mut budget).unwrap(),
        ExactInt::from_i64(4)
    );
    assert_eq!(
        mod_pow(
            &ExactInt::from_i64(3),
            &ExactInt::from_i64(13),
            &ExactInt::from_i64(17),
            &mut budget
        )
        .unwrap(),
        ExactInt::from_i64(12)
    );
    assert_eq!(
        mod_inv(&ExactInt::from_i64(3), &ExactInt::from_i64(11), &mut budget).unwrap(),
        Some(ExactInt::from_i64(4))
    );
    assert_eq!(
        mod_inv(&ExactInt::from_i64(6), &ExactInt::from_i64(12), &mut budget).unwrap(),
        None
    );

    assert!(is_prime(&ExactInt::from_i64(1_000_000_007), &mut budget).unwrap());
    assert!(is_prime(&ExactInt::from_i64(1_000_000_009), &mut budget).unwrap());
    assert!(!is_prime(&ExactInt::from_i64(1_000_000_003), &mut budget).unwrap());
    assert!(is_prime(&ExactInt::from_i64(2_147_483_647), &mut budget).unwrap());

    // 360 = 2^3 * 3^2 * 5^1
    let f360 = prime_factorize(&ExactInt::from_i64(360), &mut budget).unwrap();
    assert_eq!(
        f360,
        vec![
            (ExactInt::from_i64(2), 3),
            (ExactInt::from_i64(3), 2),
            (ExactInt::from_i64(5), 1),
        ]
    );
    // Large semiprime requiring Pollard's rho: 1000003 * 1000033 = 1000036000099
    let semi = ExactInt::from_i64(1_000_036_000_099);
    let f_semi = prime_factorize(&semi, &mut budget).unwrap();
    assert_eq!(
        f_semi,
        vec![
            (ExactInt::from_i64(1_000_003), 1),
            (ExactInt::from_i64(1_000_033), 1),
        ]
    );

    // 6x ≡ 4 (mod 10) -> x ≡ 4 (mod 5)
    let cong = solve_linear_congruence(
        &ExactInt::from_i64(6),
        &ExactInt::from_i64(4),
        &ExactInt::from_i64(10),
        &mut budget,
    )
    .unwrap();
    assert_eq!(
        cong,
        Some(CongruenceSolution {
            remainder: ExactInt::from_i64(4),
            modulus: ExactInt::from_i64(5),
        })
    );

    // Non-coprime CRT: x ≡ 3 (mod 6), x ≡ 5 (mod 8) -> x ≡ 21 (mod 24)
    let crt = solve_crt(
        &[
            (ExactInt::from_i64(3), ExactInt::from_i64(6)),
            (ExactInt::from_i64(5), ExactInt::from_i64(8)),
        ],
        &mut budget,
    )
    .unwrap();
    assert_eq!(
        crt,
        Some(CongruenceSolution {
            remainder: ExactInt::from_i64(21),
            modulus: ExactInt::from_i64(24),
        })
    );

    // Inconsistent CRT: x ≡ 1 (mod 2), x ≡ 2 (mod 4)
    let bad_crt = solve_crt(
        &[
            (ExactInt::from_i64(1), ExactInt::from_i64(2)),
            (ExactInt::from_i64(2), ExactInt::from_i64(4)),
        ],
        &mut budget,
    )
    .unwrap();
    assert_eq!(bad_crt, None);

    // Diophantine 6x + 9y = 15 -> verify parametric family for t = -3..=3
    let dio = solve_linear_diophantine(
        &ExactInt::from_i64(6),
        &ExactInt::from_i64(9),
        &ExactInt::from_i64(15),
        &mut budget,
    )
    .unwrap()
    .unwrap();
    for t in -3..=3 {
        let tv = ExactInt::from_i64(t);
        let x = dio.x0.add(&dio.step_x.mul(&tv, &mut budget).unwrap(), &mut budget).unwrap();
        let y = dio.y0.add(&dio.step_y.mul(&tv, &mut budget).unwrap(), &mut budget).unwrap();
        let val = ExactInt::from_i64(6)
            .mul(&x, &mut budget)
            .unwrap()
            .add(&ExactInt::from_i64(9).mul(&y, &mut budget).unwrap(), &mut budget)
            .unwrap();
        assert_eq!(val, ExactInt::from_i64(15));
    }
}

#[test]
fn linalg_rref_nullspace_det_inverse_and_systems() {
    let mut budget = Budget::default_native();

    // 2x + y = 5, x - 3y = -1 -> x = 2, y = 1
    let a = ExactMatrix::new(
        2,
        2,
        vec![
            ExactRat::from_i32(2),
            ExactRat::from_i32(1),
            ExactRat::from_i32(1),
            ExactRat::from_i32(-3),
        ],
    )
    .unwrap();
    let b = vec![ExactRat::from_i32(5), ExactRat::from_i32(-1)];
    let sol = solve_linear_system(&a, &b, &mut budget).unwrap();
    assert_eq!(
        sol,
        LinearSolution::Unique(vec![ExactRat::from_i32(2), ExactRat::from_i32(1)])
    );

    assert_eq!(a.det(&mut budget).unwrap(), ExactRat::from_i32(-7));
    let inv = a.inverse(&mut budget).unwrap().unwrap();
    // Verify A * A^-1 == I
    for r in 0..2 {
        for c in 0..2 {
            let mut sum = ExactRat::zero();
            for k in 0..2 {
                sum = sum
                    .add(&a.get(r, k).mul(inv.get(k, c), &mut budget).unwrap(), &mut budget)
                    .unwrap();
            }
            let expected = if r == c { ExactRat::one() } else { ExactRat::zero() };
            assert_eq!(sum, expected);
        }
    }

    // Infinite & inconsistent systems
    let singular = ExactMatrix::new(
        2,
        2,
        vec![
            ExactRat::from_i32(1),
            ExactRat::from_i32(2),
            ExactRat::from_i32(2),
            ExactRat::from_i32(4),
        ],
    )
    .unwrap();
    assert_eq!(singular.det(&mut budget).unwrap(), ExactRat::zero());
    assert_eq!(singular.inverse(&mut budget).unwrap(), None);

    let inf = solve_linear_system(
        &singular,
        &[ExactRat::from_i32(3), ExactRat::from_i32(6)],
        &mut budget,
    )
    .unwrap();
    assert!(matches!(inf, LinearSolution::Infinite { .. }));

    let none = solve_linear_system(
        &singular,
        &[ExactRat::from_i32(3), ExactRat::from_i32(5)],
        &mut budget,
    )
    .unwrap();
    assert_eq!(none, LinearSolution::NoSolution);

    // Nullspace integer basis of Fe + O2 -> Fe2O3 conservation matrix:
    // Fe: [1, 0, -2], O: [0, 2, -3] -> [4, 3, 2]
    let rxn_mat = ExactMatrix::new(
        2,
        3,
        vec![
            ExactRat::from_i32(1),
            ExactRat::from_i32(0),
            ExactRat::from_i32(-2),
            ExactRat::from_i32(0),
            ExactRat::from_i32(2),
            ExactRat::from_i32(-3),
        ],
    )
    .unwrap();
    let ns = rxn_mat.nullspace_integer_basis(&mut budget).unwrap();
    assert_eq!(
        ns,
        vec![vec![
            ExactInt::from_i64(4),
            ExactInt::from_i64(3),
            ExactInt::from_i64(2),
        ]]
    );
}

#[test]
fn equations_deg1_to_3_and_inequalities() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x_sym = arena.intern_sym("x");
    let x = arena.sym_var(x_sym, &mut budget).unwrap();
    let zero = arena.int(0, &mut budget).unwrap();

    // 3x^2 - 7x + 2 = 0 across all 3 quadratic methods -> {1/3, 2}
    let three = arena.int(3, &mut budget).unwrap();
    let two = arena.int(2, &mut budget).unwrap();
    let neg_seven = arena.int(-7, &mut budget).unwrap();
    let x2 = arena.pow(x, two, &mut budget).unwrap();
    let t_3x2 = arena.mul(vec![three, x2], &mut budget).unwrap();
    let t_neg7x = arena.mul(vec![neg_seven, x], &mut budget).unwrap();
    let q_lhs = arena.add(vec![t_3x2, t_neg7x, two], &mut budget).unwrap();

    let r_third = arena.rat(ExactRat::Small(1, 3), &mut budget).unwrap();
    let expected_roots = vec![r_third, two];
    for method in [
        QuadMethod::Factoring,
        QuadMethod::CompletingSquare,
        QuadMethod::QuadraticFormula,
    ] {
        let res = solve_equation(&mut arena, q_lhs, zero, x_sym, method, &mut budget).unwrap();
        assert_eq!(res.solution, EquationSolution::Roots(expected_roots.clone()));
    }

    // Cubic: x^3 - 6x^2 + 11x - 6 = 0 -> {1, 2, 3}
    let x3 = arena.pow(x, three, &mut budget).unwrap();
    let neg_six = arena.int(-6, &mut budget).unwrap();
    let eleven = arena.int(11, &mut budget).unwrap();
    let t_neg6x2 = arena.mul(vec![neg_six, x2], &mut budget).unwrap();
    let t_11x = arena.mul(vec![eleven, x], &mut budget).unwrap();
    let c_lhs = arena
        .add(vec![x3, t_neg6x2, t_11x, neg_six], &mut budget)
        .unwrap();
    let cub = solve_equation(&mut arena, c_lhs, zero, x_sym, QuadMethod::QuadraticFormula, &mut budget).unwrap();
    let one = arena.int(1, &mut budget).unwrap();
    assert_eq!(
        cub.solution,
        EquationSolution::Roots(vec![one, two, three])
    );

    // Inequality: x^2 - 5x + 6 <= 0 -> [2, 3]
    let neg_five = arena.int(-5, &mut budget).unwrap();
    let six = arena.int(6, &mut budget).unwrap();
    let t_neg5x = arena.mul(vec![neg_five, x], &mut budget).unwrap();
    let ineq1 = arena.add(vec![x2, t_neg5x, six], &mut budget).unwrap();
    let s1 = solve_inequality(&mut arena, RelOp::Le, ineq1, zero, x_sym, &mut budget).unwrap();
    assert_eq!(
        s1.0,
        vec![Interval {
            low: Bound::Closed(two),
            high: Bound::Closed(three),
        }]
    );

    // Inequality with irrational roots: x^2 - 2 < 0 -> (-sqrt(2), sqrt(2))
    let neg_two = arena.int(-2, &mut budget).unwrap();
    let ineq2 = arena.add(vec![x2, neg_two], &mut budget).unwrap();
    let s2 = solve_inequality(&mut arena, RelOp::Lt, ineq2, zero, x_sym, &mut budget).unwrap();
    let sqrt2 = arena.unary(UnaryOp::Sqrt, two, &mut budget).unwrap();
    let neg_one = arena.int(-1, &mut budget).unwrap();
    let neg_sqrt2 = arena.mul(vec![neg_one, sqrt2], &mut budget).unwrap();
    assert_eq!(
        s2.0,
        vec![Interval {
            low: Bound::Open(neg_sqrt2),
            high: Bound::Open(sqrt2),
        }]
    );

    // Inequality: x^2 - 1 > 0 -> (-inf, -1) U (1, +inf)
    let ineq3 = arena.add(vec![x2, neg_one], &mut budget).unwrap();
    let s3 = solve_inequality(&mut arena, RelOp::Gt, ineq3, zero, x_sym, &mut budget).unwrap();
    assert_eq!(
        s3.0,
        vec![
            Interval {
                low: Bound::NegInf,
                high: Bound::Open(neg_one),
            },
            Interval {
                low: Bound::Open(one),
                high: Bound::PosInf,
            },
        ]
    );
}
