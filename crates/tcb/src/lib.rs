#![no_std]
#![warn(clippy::all)]

//! Physically isolated, zero-dependency LCF-style proof certificate checker (`qedx-tcb`).
//!
//! Unlike intra-core rewrite auditors, `qedx-tcb` shares zero AST, rational, parser,
//! or simplifier code with `qedx-core` or `qedx-parse`. External solvers supply witnesses;
//! `qedx-tcb` independently checks them against a minimal fixed axiom set.

extern crate alloc;

pub mod cert;
pub mod poly;
pub mod rat;
pub mod term;

pub use cert::{AxiomRule, ProofCert, ProofReceipt, TcbError, check_certificate};
pub use poly::{Atom, TcbPoly, diff_term, expand_to_poly, format_tcb_poly, poly_eq};
pub use rat::{TcbInt, TcbRat, parse_decimal_or_int};
pub use term::{TcbTerm, parse_tcb_term};

/// Check a polynomial ring identity from raw ASCII strings inside the isolated TCB.
pub fn check_poly_identity_str(lhs: &str, rhs: &str) -> Result<ProofReceipt, TcbError> {
    let l = parse_tcb_term(lhs).map_err(|reason| TcbError::RuleFailure { step: 0, reason })?;
    let r = parse_tcb_term(rhs).map_err(|reason| TcbError::RuleFailure { step: 0, reason })?;
    check_certificate(&ProofCert::PolyIdentity { lhs: l, rhs: r })
}

/// Check a sum-of-squares certificate `poly == sum w_i * q_i^2` (`w_i >= 0`) from ASCII strings.
pub fn check_sos_str(poly_s: &str, terms_s: &[(&str, &str)]) -> Result<ProofReceipt, TcbError> {
    let poly = parse_tcb_term(poly_s).map_err(|reason| TcbError::RuleFailure { step: 0, reason })?;
    let mut terms = alloc::vec::Vec::with_capacity(terms_s.len());
    for (idx, (w_s, q_s)) in terms_s.iter().enumerate() {
        let w = parse_decimal_or_int(w_s).ok_or_else(|| TcbError::RuleFailure {
            step: idx,
            reason: alloc::format!("invalid SOS weight '{w_s}'"),
        })?;
        let q = parse_tcb_term(q_s).map_err(|reason| TcbError::RuleFailure { step: idx, reason })?;
        terms.push((w, q));
    }
    check_certificate(&ProofCert::SosNonNeg { poly, terms })
}

/// Independently verify `d(expr)/d(var) == claimed` inside the isolated TCB.
pub fn check_derivative_str(expr_s: &str, var: &str, claimed_s: &str) -> Result<ProofReceipt, TcbError> {
    let expr = parse_tcb_term(expr_s).map_err(|reason| TcbError::RuleFailure { step: 0, reason })?;
    let claimed =
        parse_tcb_term(claimed_s).map_err(|reason| TcbError::RuleFailure { step: 0, reason })?;
    check_certificate(&ProofCert::DerivativeCheck {
        expr,
        var: alloc::string::String::from(var),
        claimed,
    })
}

/// Independently verify that `claimed` is an antiderivative of `integrand` w.r.t. `var`.
pub fn check_antiderivative_str(
    integrand_s: &str,
    var: &str,
    claimed_s: &str,
) -> Result<ProofReceipt, TcbError> {
    let integrand =
        parse_tcb_term(integrand_s).map_err(|reason| TcbError::RuleFailure { step: 0, reason })?;
    let claimed =
        parse_tcb_term(claimed_s).map_err(|reason| TcbError::RuleFailure { step: 0, reason })?;
    check_certificate(&ProofCert::AntiderivativeCheck {
        integrand,
        var: alloc::string::String::from(var),
        claimed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn tcb_poly_identity_accepts_binomial_and_rejects_mismatch() {
        let ok = check_poly_identity_str("(x + y)^3", "x^3 + 3*x^2*y + 3*x*y^2 + y^3");
        assert!(ok.is_ok());

        let bad = check_poly_identity_str("(x + y)^2", "x^2 + y^2");
        assert!(bad.is_err());
    }

    #[test]
    fn tcb_keeps_sqrt_square_strictly_distinct_from_var() {
        // An ungrounded rewrite trying to equate sqrt(x^2) with x MUST fail TCB check!
        let bad = check_poly_identity_str("sqrt(x^2)", "x");
        assert!(bad.is_err());

        // Commutative algebra inside opaque function args still works safely:
        let ok = check_poly_identity_str("sin(x + y) - sin(y + x)", "0");
        assert!(ok.is_ok());
    }

    #[test]
    fn tcb_sos_witness_accepts_valid_and_rejects_negative_weight() {
        let ok = check_sos_str("2*x^2 - 4*x + 5", &[("2", "x - 1"), ("3", "1")]);
        assert!(ok.is_ok());

        // Sneaking a negative weight must fail!
        let bad_neg = check_sos_str("x^2 - 1", &[("1", "x"), ("-1", "1")]);
        assert!(matches!(bad_neg, Err(TcbError::NegativeSosWeight { index: 1 })));

        // Wrong polynomial reconstruction must fail!
        let bad_sum = check_sos_str("x^2 + 2", &[("1", "x"), ("1", "1")]);
        assert!(bad_sum.is_err());
    }

    #[test]
    fn tcb_derivative_and_antiderivative_independent_check() {
        assert!(check_derivative_str("x^3 + 2*x + 5", "x", "3*x^2 + 2").is_ok());
        assert!(check_derivative_str("sin(x^2)", "x", "2*x*cos(x^2)").is_ok());
        assert!(check_derivative_str("sin(x^2)", "x", "cos(x^2)").is_err());

        assert!(check_antiderivative_str("3*x^2 + cos(x)", "x", "x^3 + sin(x)").is_ok());
        assert!(check_antiderivative_str("2*x / (x^2 + 1)", "x", "ln(x^2 + 1)").is_ok());
        assert!(check_antiderivative_str("2*x", "x", "x^3").is_err());
    }

    #[test]
    fn tcb_ideal_membership_and_tampered_cofactors() {
        let cert = ProofCert::IdealMembership {
            target: parse_tcb_term("x^2 - y^2").unwrap(),
            generators: vec![parse_tcb_term("x - y").unwrap(), parse_tcb_term("x + y").unwrap()],
            cofactors: vec![parse_tcb_term("y").unwrap(), parse_tcb_term("x - y").unwrap()],
        };
        // Wait: y*(x-y) + (x-y)*(x+y) = x*y - y^2 + x^2 - y^2 != x^2 - y^2. Let's test exact cofactor:
        assert!(check_certificate(&cert).is_err());

        let valid = ProofCert::IdealMembership {
            target: parse_tcb_term("x^2 - y^2").unwrap(),
            generators: vec![parse_tcb_term("x - y").unwrap(), parse_tcb_term("x + y").unwrap()],
            cofactors: vec![parse_tcb_term("x + y").unwrap(), parse_tcb_term("0").unwrap()],
        };
        assert!(check_certificate(&valid).is_ok());
    }

    #[test]
    fn tcb_linear_and_eigenpair_witnesses() {
        let lin_ok = ProofCert::LinearSystemWitness {
            a: vec![
                vec![TcbRat::from_i64(2), TcbRat::from_i64(1)],
                vec![TcbRat::from_i64(1), TcbRat::from_i64(-1)],
            ],
            b: vec![TcbRat::from_i64(5), TcbRat::from_i64(1)],
            x: vec![TcbRat::from_i64(2), TcbRat::from_i64(1)],
        };
        assert!(check_certificate(&lin_ok).is_ok());

        let eig_ok = ProofCert::EigenpairWitness {
            a: vec![
                vec![TcbRat::from_i64(2), TcbRat::from_i64(1)],
                vec![TcbRat::from_i64(1), TcbRat::from_i64(2)],
            ],
            lambda: TcbRat::from_i64(3),
            v: vec![TcbRat::from_i64(1), TcbRat::from_i64(1)],
        };
        assert!(check_certificate(&eig_ok).is_ok());

        let eig_zero = ProofCert::EigenpairWitness {
            a: vec![vec![TcbRat::from_i64(2)]],
            lambda: TcbRat::from_i64(99),
            v: vec![TcbRat::zero()],
        };
        assert!(matches!(check_certificate(&eig_zero), Err(TcbError::ZeroEigenvector)));
    }

    #[test]
    fn tcb_equational_chain_valid_and_rejects_zero_mul() {
        // Strict EquationalChain: continuous pure equality steps pass
        let eq_chain = ProofCert::EquationalChain {
            steps: vec![
                (
                    parse_tcb_term("(x + 1)^2").unwrap(),
                    parse_tcb_term("x^2 + 2*x + 1").unwrap(),
                    AxiomRule::PolyRingEq,
                ),
                (
                    parse_tcb_term("x^2 + 2*x + 1").unwrap(),
                    parse_tcb_term("1 + 2*x + x^2").unwrap(),
                    AxiomRule::PolyRingEq,
                ),
            ],
        };
        assert_eq!(check_certificate(&eq_chain).unwrap().steps_checked, 2);

        // Disconnected EquationalChain must be rejected
        let disconnected_eq = ProofCert::EquationalChain {
            steps: vec![
                (
                    parse_tcb_term("x + 1").unwrap(),
                    parse_tcb_term("1 + x").unwrap(),
                    AxiomRule::PolyRingEq,
                ),
                (
                    parse_tcb_term("99").unwrap(),
                    parse_tcb_term("99").unwrap(),
                    AxiomRule::Refl,
                ),
            ],
        };
        assert!(matches!(
            check_certificate(&disconnected_eq),
            Err(TcbError::RuleFailure { step: 1, .. })
        ));

        // Transformation rules rejected inside strict EquationalChain
        let mixed_eq = ProofCert::EquationalChain {
            steps: vec![(
                parse_tcb_term("2*x + 2").unwrap(),
                parse_tcb_term("2*x + 5").unwrap(),
                AxiomRule::AddSame(TcbTerm::rat_i64(3)),
            )],
        };
        assert!(matches!(
            check_certificate(&mixed_eq),
            Err(TcbError::RuleFailure { step: 0, .. })
        ));

        // Continuous DerivationChain allows witnessed transformations
        let chain = ProofCert::DerivationChain {
            steps: vec![
                (
                    parse_tcb_term("(x + 1)^2").unwrap(),
                    parse_tcb_term("x^2 + 2*x + 1").unwrap(),
                    AxiomRule::PolyRingEq,
                ),
                (
                    parse_tcb_term("x^2 + 2*x + 1").unwrap(),
                    parse_tcb_term("2*x + 2").unwrap(),
                    AxiomRule::DiffEq(String::from("x")),
                ),
                (
                    parse_tcb_term("2*x + 2").unwrap(),
                    parse_tcb_term("2*x + 5").unwrap(),
                    AxiomRule::AddSame(TcbTerm::rat_i64(3)),
                ),
                (
                    parse_tcb_term("2*x + 5").unwrap(),
                    parse_tcb_term("4*x + 10").unwrap(),
                    AxiomRule::MulNonZero(TcbRat::from_i64(2)),
                ),
            ],
        };
        let receipt = check_certificate(&chain).unwrap();
        assert_eq!(receipt.kind, "DerivationChain");
        assert_eq!(receipt.steps_checked, 4);

        // Disconnected DerivationChain rejected
        let disconnected_deriv = ProofCert::DerivationChain {
            steps: vec![
                (
                    parse_tcb_term("x + 1").unwrap(),
                    parse_tcb_term("1 + x").unwrap(),
                    AxiomRule::PolyRingEq,
                ),
                (
                    parse_tcb_term("x").unwrap(),
                    parse_tcb_term("1").unwrap(),
                    AxiomRule::DiffEq(String::from("x")),
                ),
            ],
        };
        assert!(matches!(
            check_certificate(&disconnected_deriv),
            Err(TcbError::RuleFailure { step: 1, .. })
        ));

        let bad_mul = ProofCert::DerivationChain {
            steps: vec![(
                parse_tcb_term("x + 1").unwrap(),
                parse_tcb_term("0").unwrap(),
                AxiomRule::MulNonZero(TcbRat::zero()),
            )],
        };
        assert!(matches!(check_certificate(&bad_mul), Err(TcbError::ZeroMultiplier)));
    }

    #[test]
    fn tcb_rejects_empty_chain_and_refl_mismatch() {
        assert!(matches!(
            check_certificate(&ProofCert::EquationalChain { steps: Vec::new() }),
            Err(TcbError::EmptyChain)
        ));
        let bad_refl = ProofCert::EquationalChain {
            steps: vec![(
                parse_tcb_term("x + 1").unwrap(),
                parse_tcb_term("1 + x").unwrap(),
                AxiomRule::Refl,
            )],
        };
        assert!(matches!(check_certificate(&bad_refl), Err(TcbError::RuleFailure { step: 0, .. })));
    }

    #[test]
    fn tcb_rejects_arity_mismatch_in_ideal_and_linear_witness() {
        let bad_ideal = ProofCert::IdealMembership {
            target: parse_tcb_term("x").unwrap(),
            generators: vec![parse_tcb_term("x").unwrap(), parse_tcb_term("y").unwrap()],
            cofactors: vec![parse_tcb_term("1").unwrap()],
        };
        assert!(matches!(
            check_certificate(&bad_ideal),
            Err(TcbError::ArityMismatch { expected: 2, got: 1 })
        ));

        let bad_lin = ProofCert::LinearSystemWitness {
            a: vec![vec![TcbRat::from_i64(1), TcbRat::from_i64(2)]],
            b: vec![TcbRat::from_i64(4)],
            x: vec![TcbRat::from_i64(1), TcbRat::from_i64(1)],
        };
        assert!(matches!(
            check_certificate(&bad_lin),
            Err(TcbError::IdentityMismatch { .. })
        ));
    }

    #[test]
    fn tcb_exp_ln_and_chain_rule_derivatives() {
        assert!(check_derivative_str("exp(3*x)", "x", "3*exp(3*x)").is_ok());
        assert!(check_derivative_str("ln(x^2 + 1)", "x", "2*x/(x^2 + 1)").is_ok());
        assert!(check_antiderivative_str("cos(2*x)", "x", "sin(2*x)/2").is_ok());
    }

    #[test]
    fn tcb_bigint_mul_and_div_exactness() {
        let a = TcbInt::parse_str("12345678901234567890").unwrap();
        let b = TcbInt::parse_str("98765432109876543210").unwrap();
        let prod = a.mul(&b);
        let (q, r) = prod.div_rem(&b).unwrap();
        assert_eq!(q, a);
        assert!(r.is_zero());
    }

    #[test]
    fn tcb_eigenpair_rejects_false_eigenvalue() {
        let bad_eig = ProofCert::EigenpairWitness {
            a: vec![
                vec![TcbRat::from_i64(2), TcbRat::from_i64(1)],
                vec![TcbRat::from_i64(1), TcbRat::from_i64(2)],
            ],
            lambda: TcbRat::from_i64(4),
            v: vec![TcbRat::from_i64(1), TcbRat::from_i64(1)],
        };
        assert!(matches!(
            check_certificate(&bad_eig),
            Err(TcbError::IdentityMismatch { .. })
        ));
    }

    #[test]
    fn tcb_chain_complex_and_lie_jacobi_certificates() {
        let z = TcbRat::zero();
        let o = TcbRat::from_i64(1);
        let m = TcbRat::from_i64(-1);
        // Filled triangle boundary d_1 * d_2 == 0
        let d1 = vec![
            vec![m.clone(), z.clone(), o.clone()],
            vec![o.clone(), m.clone(), z.clone()],
            vec![z.clone(), o.clone(), m.clone()],
        ];
        let d2 = vec![vec![o.clone()], vec![o.clone()], vec![o.clone()]];
        let ok = check_certificate(&ProofCert::ChainComplexExactness {
            d_k: d1.clone(),
            d_k_plus_1: d2,
        });
        assert!(ok.is_ok());

        let d2_bad = vec![vec![o.clone()], vec![z.clone()], vec![z.clone()]];
        assert!(matches!(
            check_certificate(&ProofCert::ChainComplexExactness {
                d_k: d1.clone(),
                d_k_plus_1: d2_bad,
            }),
            Err(TcbError::IdentityMismatch { .. })
        ));

        // Hollow triangle S^1: d_1 * d_2 == 0, but rank(d_1) + rank(d_2) = 2 != 3 (H_1 != 0, not exact!)
        let d2_hollow = vec![vec![z.clone()], vec![z.clone()], vec![z.clone()]];
        assert!(matches!(
            check_certificate(&ProofCert::ChainComplexExactness {
                d_k: d1,
                d_k_plus_1: d2_hollow,
            }),
            Err(TcbError::IdentityMismatch { .. })
        ));

        // so(3) structure constants f[a][b][c] = eps_{abc}
        let mut so3 = vec![vec![vec![z.clone(); 3]; 3]; 3];
        so3[0][1][2] = o.clone();
        so3[1][0][2] = m.clone();
        so3[1][2][0] = o.clone();
        so3[2][1][0] = m.clone();
        so3[2][0][1] = o.clone();
        so3[0][2][1] = m.clone();
        assert!(check_certificate(&ProofCert::LieJacobiCheck { structure: so3.clone() }).is_ok());

        // Break antisymmetry -> must reject!
        so3[1][0][2] = o;
        assert!(matches!(
            check_certificate(&ProofCert::LieJacobiCheck { structure: so3 }),
            Err(TcbError::IdentityMismatch { .. })
        ));
    }
}
