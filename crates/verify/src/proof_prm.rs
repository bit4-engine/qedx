use alloc::string::String;
use alloc::vec::Vec;

use qedx_tcb::{
    Atom, TcbPoly, check_antiderivative_str, check_derivative_str, check_poly_identity_str,
    expand_to_poly, parse_tcb_term,
};

#[derive(Debug, Clone, PartialEq)]
pub struct TcbProofScore {
    pub steps_checked: usize,
    pub steps_verified: usize,
    pub soundness: f64,
    pub any_tampered: bool,
    pub summary: String,
}

fn strip_call_prefix<'a>(s: &'a str, name_a: &str, name_b: &str) -> Option<&'a str> {
    s.strip_prefix(name_a)
        .or_else(|| s.strip_prefix(name_b))
        .and_then(|x| x.strip_suffix(')'))
}

fn poly_is_pure_var_poly(p: &TcbPoly) -> bool {
    let mut has_var = false;
    for mono in p.terms.keys() {
        for atom in mono.keys() {
            match atom {
                Atom::Var(_) => has_var = true,
                Atom::App(_, _) => return false,
            }
        }
    }
    has_var
}

fn tcb_poly_scalar_equiv(prev_diff: &TcbPoly, cur_diff: &TcbPoly) -> bool {
    if prev_diff.is_zero() || cur_diff.is_zero() {
        return false;
    }
    let Some((m0, c_prev)) = prev_diff.terms.iter().next() else {
        return false;
    };
    let Some(c_cur) = cur_diff.terms.get(m0) else {
        return false;
    };
    let Some(ratio) = c_prev.div(c_cur) else {
        return false;
    };
    if ratio.is_zero() {
        return false;
    }
    let scaled = cur_diff.mul(&TcbPoly::from_rat(ratio));
    prev_diff == &scaled
}

/// Strategy-agnostic TCB step verifier (`0.0` mode collapse):
/// Checks equational identities (`lhs == rhs` / `lhs = rhs`), derivative (`deriv`/`tcb_deriv`),
/// antiderivative (`antideriv`/`tcb_antideriv`), and multi-step polynomial solving chains
/// directly against `qedx-tcb`'s isolated axioms. Unparseable non-empty steps are counted and flagged.
pub fn score_proof_chain_tcb(steps: &[&str]) -> TcbProofScore {
    let non_empty: Vec<&str> = steps.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    if non_empty.is_empty() {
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
    let mut prev_eq_diff: Option<TcbPoly> = None;

    for (idx, &s) in non_empty.iter().enumerate() {
        checked += 1;
        if let Some((lhs, rhs)) = s.split_once("==") {
            prev_eq_diff = None;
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
            if let Some(inner) = strip_call_prefix(l, "deriv(", "tcb_deriv(") {
                prev_eq_diff = None;
                let parts: Vec<&str> = inner.split(',').collect();
                if parts.len() == 2 && check_derivative_str(parts[0], parts[1].trim(), r).is_ok() {
                    verified += 1;
                } else {
                    any_tampered = true;
                }
                continue;
            }
            if let Some(inner) = strip_call_prefix(l, "antideriv(", "tcb_antideriv(") {
                prev_eq_diff = None;
                let parts: Vec<&str> = inner.split(',').collect();
                if parts.len() == 2
                    && check_antiderivative_str(parts[0], parts[1].trim(), r).is_ok()
                {
                    verified += 1;
                } else {
                    any_tampered = true;
                }
                continue;
            }

            if let (Ok(tl), Ok(tr)) = (parse_tcb_term(l), parse_tcb_term(r)) {
                if check_poly_identity_str(l, r).is_ok() {
                    verified += 1;
                    prev_eq_diff = None;
                    continue;
                }

                // Polynomial solving transition support (`2*x + 4 = 10` -> `2*x = 6` -> `x = 3`)
                let pl = expand_to_poly(&tl);
                let pr = expand_to_poly(&tr);
                let diff = pl.sub(&pr);
                if poly_is_pure_var_poly(&diff) {
                    if let Some(ref prev_d) = prev_eq_diff {
                        if tcb_poly_scalar_equiv(prev_d, &diff) {
                            verified += 1;
                            prev_eq_diff = Some(diff);
                        } else {
                            any_tampered = true;
                        }
                        continue;
                    } else if idx + 1 < non_empty.len() {
                        // Accept initial polynomial equation premise when followed by derivation steps
                        verified += 1;
                        prev_eq_diff = Some(diff);
                        continue;
                    }
                }
                any_tampered = true;
                continue;
            }
        }

        // Unparseable / unsupported non-empty step counts as checked & tampered (never silently skipped)
        prev_eq_diff = None;
        any_tampered = true;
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

        // Solving equation chain inside isolated TCB
        let s_eq = score_proof_chain_tcb(&["2*x + 4 = 10", "2*x = 6", "x = 3"]);
        assert!(!s_eq.any_tampered, "s_eq={s_eq:?}");
        assert_eq!(s_eq.steps_checked, 3);
        assert!((s_eq.soundness - 1.0).abs() < 1e-12);

        // Tampered sqrt(x^2) = x step gets flagged!
        let s2 = score_proof_chain_tcb(&["sqrt(x^2) = x"]);
        assert!(s2.any_tampered);
        assert!(s2.soundness < 0.5);
    }
}
