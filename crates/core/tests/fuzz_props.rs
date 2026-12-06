use qedx_core::{Budget, ExactInt, ExactRat, UniPoly};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next() % span) as i64
    }
}

#[test]
fn fuzz_exact_arithmetic_and_isqrt_invariants_5000() {
    let mut rng = Rng(0x5eed_cafe_1234_u64);
    let mut budget = Budget::default_native();

    for _ in 0..5_000 {
        let a_i = rng.range(-100_000, 100_000);
        let b_i = match rng.range(-500, 500) {
            0 => 1,
            v => v,
        };
        let a = ExactInt::from_i64(a_i);
        let b = ExactInt::from_i64(b_i);
        let (q, r) = a.div_rem(&b, &mut budget).unwrap();
        let recon = q.mul(&b, &mut budget).unwrap().add(&r, &mut budget).unwrap();
        assert_eq!(recon, a);
        assert!(r.abs(&mut budget).unwrap() < b.abs(&mut budget).unwrap());

        let n_i = rng.range(0, 1_000_000);
        let n = ExactInt::from_i64(n_i);
        let s = n.isqrt(&mut budget).unwrap();
        let s2 = s.mul(&s, &mut budget).unwrap();
        let s1 = s.add(&ExactInt::one(), &mut budget).unwrap();
        let s1_sq = s1.mul(&s1, &mut budget).unwrap();
        assert!(s2 <= n && n < s1_sq);

        let d1 = match rng.range(-50, 50) {
            0 => 1,
            v => v,
        };
        let d2 = match rng.range(-50, 50) {
            0 => 1,
            v => v,
        };
        let r1 = ExactRat::new(ExactInt::from_i64(a_i % 500), ExactInt::from_i64(d1), &mut budget)
            .unwrap();
        let r2 = ExactRat::new(ExactInt::from_i64(b_i), ExactInt::from_i64(d2), &mut budget)
            .unwrap();
        let sum = r1.add(&r2, &mut budget).unwrap();
        let back = sum.sub(&r2, &mut budget).unwrap();
        assert_eq!(back, r1);
    }
}

#[test]
fn fuzz_polynomial_factorization_roundtrip_500() {
    let mut rng = Rng(0xface_b00c_7777_u64);

    for _ in 0..500 {
        let mut budget = Budget::default_native();
        let mut poly = UniPoly::constant(ExactRat::from_i64(match rng.range(-3, 3) {
            0 => 1,
            v => v,
        }));
        let n_factors = rng.range(1, 3);
        for _ in 0..n_factors {
            let lead = ExactRat::from_i64(match rng.range(-2, 2) {
                0 => 1,
                v => v,
            });
            let c0 = ExactRat::from_i64(rng.range(-5, 5));
            let lin = UniPoly::from_coeffs(vec![c0, lead]);
            poly = poly.mul(&lin, &mut budget).unwrap();
        }
        // Optional irreducible quadratic factor x^2 + k
        if rng.next().is_multiple_of(2) {
            let k = ExactRat::from_i64(rng.range(1, 5));
            let quad = UniPoly::from_coeffs(vec![k, ExactRat::zero(), ExactRat::one()]);
            poly = poly.mul(&quad, &mut budget).unwrap();
        }

        let fact = poly.factor_over_q(&mut budget).unwrap();
        let mut recon = UniPoly::constant(fact.content.clone());
        for (f, mult) in &fact.factors {
            for _ in 0..*mult {
                recon = recon.mul(f, &mut budget).unwrap();
            }
        }
        assert_eq!(recon, poly);
    }
}
