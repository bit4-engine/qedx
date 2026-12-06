use qedx_core::{BigInt, Budget, ExactInt, ExactRat, QedxError};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_i64(&mut self) -> i64 {
        self.next_u64() as i64
    }

    fn next_big(&mut self, max_limbs: usize) -> ExactInt {
        let choice = self.next_u64() % 10;
        if choice < 4 {
            return ExactInt::from_i64(self.next_i64());
        }
        let limbs_len = 1 + (self.next_u64() as usize % max_limbs.max(1));
        let mut b = BigInt::zero();
        let mut cur = ExactInt::zero();
        let mut budget = Budget::default_native();
        let shift = ExactInt::from_u64(1u64 << 32);
        for _ in 0..limbs_len {
            let limb = ExactInt::from_u64(u64::from(self.next_u64() as u32));
            cur = cur.mul(&shift, &mut budget).unwrap();
            cur = cur.add(&limb, &mut budget).unwrap();
        }
        if self.next_u64() & 1 == 1 {
            cur = cur.neg(&mut budget).unwrap();
        }
        let _ = &mut b;
        cur
    }
}

#[test]
fn zero_point_one_plus_zero_point_two_is_exact_three_tenths() {
    let mut budget = Budget::default_native();
    let a = ExactRat::from_decimal_str("0.1", &mut budget).unwrap();
    let b = ExactRat::from_decimal_str("0.2", &mut budget).unwrap();
    let sum = a.add(&b, &mut budget).unwrap();
    let expected = ExactRat::new(ExactInt::from_i64(3), ExactInt::from_i64(10), &mut budget).unwrap();
    assert_eq!(sum, expected);
    assert_eq!(sum.to_string(), "3/10");

    let sci = ExactRat::from_decimal_str("-1.5e-3", &mut budget).unwrap();
    assert_eq!(sci.to_string(), "-3/2000");
}

#[test]
fn i64_min_edge_cases_never_overflow_or_panic() {
    let mut budget = Budget::default_native();
    let min = ExactInt::from_i64(i64::MIN);
    let neg_min = min.neg(&mut budget).unwrap();
    assert_eq!(neg_min.to_string(), "9223372036854775808");
    assert_eq!(min.abs(&mut budget).unwrap(), neg_min);

    let minus_one = ExactInt::from_i64(-1);
    let (q, r) = min.div_rem(&minus_one, &mut budget).unwrap();
    assert_eq!(q, neg_min);
    assert!(r.is_zero());

    let g = min.gcd(&ExactInt::zero(), &mut budget).unwrap();
    assert_eq!(g, neg_min);

    // Demotion back to Small when subtracting 1 from -i64::MIN
    let back = neg_min.sub(&ExactInt::one(), &mut budget).unwrap();
    assert_eq!(back, ExactInt::from_i64(i64::MAX));
}

#[test]
fn seeded_bigint_and_exact_int_properties() {
    let mut rng = SplitMix64(0x1234_5678_9abc_def0);
    let mut budget = Budget::custom(50_000_000, 100_000, 16_384);

    for _ in 0..1_000 {
        let a = rng.next_big(4);
        let b = rng.next_big(4);
        let c = rng.next_big(3);

        // Commutativity
        assert_eq!(a.add(&b, &mut budget).unwrap(), b.add(&a, &mut budget).unwrap());
        assert_eq!(a.mul(&b, &mut budget).unwrap(), b.mul(&a, &mut budget).unwrap());

        // Associativity of addition & distributivity
        let ab_c = a.add(&b, &mut budget).unwrap().add(&c, &mut budget).unwrap();
        let a_bc = a.add(&b.add(&c, &mut budget).unwrap(), &mut budget).unwrap();
        assert_eq!(ab_c, a_bc);

        let lhs = a.mul(&b.add(&c, &mut budget).unwrap(), &mut budget).unwrap();
        let rhs = a
            .mul(&b, &mut budget)
            .unwrap()
            .add(&a.mul(&c, &mut budget).unwrap(), &mut budget)
            .unwrap();
        assert_eq!(lhs, rhs);

        // Euclidean division identity & gcd divisibility
        if !b.is_zero() {
            let (q, r) = a.div_rem(&b, &mut budget).unwrap();
            let recon = q.mul(&b, &mut budget).unwrap().add(&r, &mut budget).unwrap();
            assert_eq!(recon, a);
            assert!(r.abs(&mut budget).unwrap() < b.abs(&mut budget).unwrap());

            let g = a.gcd(&b, &mut budget).unwrap();
            assert!(!g.is_neg() && !g.is_zero());
            assert!(a.div_rem(&g, &mut budget).unwrap().1.is_zero());
            assert!(b.div_rem(&g, &mut budget).unwrap().1.is_zero());
        }
    }
}

#[test]
fn seeded_rational_field_properties() {
    let mut rng = SplitMix64(0xdead_beef_cafe_babe);
    let mut budget = Budget::custom(50_000_000, 100_000, 16_384);

    for _ in 0..1_000 {
        let an = ExactInt::from_i64(rng.next_i64() % 100_000);
        let ad = ExactInt::from_i64(1 + (rng.next_u64() % 10_000) as i64);
        let bn = ExactInt::from_i64(rng.next_i64() % 100_000);
        let bd = ExactInt::from_i64(1 + (rng.next_u64() % 10_000) as i64);

        let a = ExactRat::new(an, ad, &mut budget).unwrap();
        let b = ExactRat::new(bn, bd, &mut budget).unwrap();

        assert_eq!(a.add(&b, &mut budget).unwrap(), b.add(&a, &mut budget).unwrap());
        assert_eq!(a.mul(&b, &mut budget).unwrap(), b.mul(&a, &mut budget).unwrap());

        let diff = a.sub(&a, &mut budget).unwrap();
        assert!(diff.is_zero());

        if !b.is_zero() {
            let q = a.div(&b, &mut budget).unwrap();
            assert_eq!(q.mul(&b, &mut budget).unwrap(), a);
        }
    }
}

#[test]
fn budget_exhaustion_returns_clean_errors_without_panicking() {
    let mut tiny_fuel = Budget::custom(2, 100, 4096);
    let big = ExactInt::from_i64(123_456_789);
    let err = big.pow_u32(64, &mut tiny_fuel).unwrap_err();
    assert_eq!(err, QedxError::FuelExhausted);

    let mut tiny_bits = Budget::custom(100_000, 100, 64);
    let base = ExactInt::from_i64(2);
    let err_bits = base.pow_u32(100_000, &mut tiny_bits).unwrap_err();
    assert_eq!(err_bits, QedxError::BitLimitExceeded);

    let mut arena = qedx_core::ExprArena::new();
    let mut tiny_nodes = Budget::custom(100_000, 2, 4096);
    arena.int(1, &mut tiny_nodes).unwrap();
    arena.int(2, &mut tiny_nodes).unwrap();
    // Deduplicating an existing node consumes 0 new nodes:
    assert!(arena.int(1, &mut tiny_nodes).is_ok());
    // Inserting a 3rd distinct node fails cleanly:
    let err_nodes = arena.int(3, &mut tiny_nodes).unwrap_err();
    assert_eq!(err_nodes, QedxError::NodeLimitExceeded);
}
