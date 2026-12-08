use alloc::string::String;
use alloc::vec::Vec;

use qedx_tcb::{
    check_antiderivative_str, check_derivative_str, check_poly_identity_str, parse_tcb_term,
};

#[derive(Debug, Clone, PartialEq)]
pub struct TcbProofScore {
    pub steps_checked: usize,
    pub steps_verified: usize,
    pub soundness: f64,
    pub any_tampered: bool,
    pub summary: String,
}

/// Strategy-agnostic TCB step verifier (`0.0` mode collapse):
/// Checks equational (`lhs = rhs`), derivative (`d/dx(f) = g`), or antiderivative claims
/// directly against `qedx-tcb`'s isolated axioms, regardless of whether the student picked
/// a canonical or alternative valid derivation path.
pub fn score_proof_chain_tcb(steps: &[&str]) -> TcbProofScore {
    if steps.is_empty() {
        return TcbProofScore {
            steps_checked: 0,
            steps_verified: 0,
            soundness: 0.0,
            any_tampered: false,
            summary: String::from("empty proof chain"),
        };
    }

    let mut verified = 0usize;
    let mut checked = 0usize;
    let mut any_tampered = false;

    for raw in steps {
        let s = raw.trim();
        if s.is_empty() {
            continue;
        }
        if let Some((lhs, rhs)) = s.split_once("==") {
            checked += 1;
            if check_poly_identity_str(lhs, rhs).is_ok() {
                verified += 1;
            } else {
                any_tampered = true;
            }
            continue;
        }
        // Check explicit `deriv(expr, var) = claimed` or `antideriv(integrand, var) = claimed`
        if let Some((lhs, rhs)) = s.split_once('=') {
            let l = lhs.trim();
            let r = rhs.trim();
            if let Some(inner) = l.strip_prefix("deriv(").and_then(|x| x.strip_suffix(')')) {
                let parts: Vec<&str> = inner.split(',').collect();
                if parts.len() == 2 {
                    checked += 1;
                    if check_derivative_str(parts[0], parts[1].trim(), r).is_ok() {
                        verified += 1;
                    } else {
                        any_tampered = true;
                    }
                    continue;
                }
            }
            if let Some(inner) = l
                .strip_prefix("antideriv(")
                .and_then(|x| x.strip_suffix(')'))
            {
                let parts: Vec<&str> = inner.split(',').collect();
                if parts.len() == 2 {
                    checked += 1;
                    if check_antiderivative_str(parts[0], parts[1].trim(), r).is_ok() {
                        verified += 1;
                    } else {
                        any_tampered = true;
                    }
                    continue;
                }
            }
            // Equational step where both sides parse cleanly inside TCB: must satisfy polynomial ring identity
            if parse_tcb_term(l).is_ok() && parse_tcb_term(r).is_ok() {
                checked += 1;
                if check_poly_identity_str(l, r).is_ok() {
                    verified += 1;
                } else {
                    any_tampered = true;
                }
            }
        }
    }

    let soundness = if checked == 0 {
        0.0
    } else if any_tampered {
        (verified as f64 / checked as f64) * 0.5
    } else {
        verified as f64 / checked as f64
    };

    TcbProofScore {
        steps_checked: checked,
        steps_verified: verified,
        soundness,
        any_tampered,
        summary: alloc::format!("tcb verified {verified}/{checked} steps"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternative_valid_factoring_and_antideriv_score_full_without_mode_collapse() {
        let s1 = score_proof_chain_tcb(&[
            "(x + 1)^2 - (x - 1)^2 = (x^2 + 2*x + 1) - (x^2 - 2*x + 1)",
            "(x^2 + 2*x + 1) - (x^2 - 2*x + 1) = 4*x",
            "antideriv(4*x, x) = 2*x^2",
        ]);
        assert!(!s1.any_tampered);
        assert_eq!(s1.steps_checked, 3);
        assert!((s1.soundness - 1.0).abs() < 1e-12);

        // Tampered sqrt(x^2) = x step gets flagged!
        let s2 = score_proof_chain_tcb(&["sqrt(x^2) = x"]);
        assert!(s2.any_tampered);
        assert!(s2.soundness < 0.5);
    }
}
