use alloc::format;
use alloc::string::String;

use qedx_core::{Ball64, Budget, ExactRat};

use crate::formula_graph::PhysError;

/// Minkowski metric `eta^{mu nu} = diag(+1, -1, -1, -1)` for indices `0..=3`.
pub fn minkowski_eta(mu: usize, nu: usize) -> Result<ExactRat, PhysError> {
    if mu >= 4 || nu >= 4 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "Lorentz index must be in 0..=3",
        )));
    }
    if mu != nu {
        Ok(ExactRat::zero())
    } else if mu == 0 {
        Ok(ExactRat::one())
    } else {
        Ok(ExactRat::from_i64(-1))
    }
}

/// 4D Dirac trace identity `Tr(gamma^mu gamma^nu) = 4 * eta^{mu nu}`.
pub fn dirac_trace_2(mu: usize, nu: usize) -> Result<ExactRat, PhysError> {
    let mut budget = Budget::default_native();
    minkowski_eta(mu, nu)?
        .mul(&ExactRat::from_i64(4), &mut budget)
        .map_err(PhysError::from)
}

/// 4D Dirac trace identity:
/// `Tr(gamma^mu gamma^nu gamma^rho gamma^sigma) = 4*(eta^{mu nu} eta^{rho sigma} - eta^{mu rho} eta^{nu sigma} + eta^{mu sigma} eta^{nu rho})`.
pub fn dirac_trace_4(
    mu: usize,
    nu: usize,
    rho: usize,
    sigma: usize,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    let e_mn = minkowski_eta(mu, nu)?;
    let e_rs = minkowski_eta(rho, sigma)?;
    let e_mr = minkowski_eta(mu, rho)?;
    let e_ns = minkowski_eta(nu, sigma)?;
    let e_ms = minkowski_eta(mu, sigma)?;
    let e_nr = minkowski_eta(nu, rho)?;
    let t1 = e_mn.mul(&e_rs, budget)?;
    let t2 = e_mr.mul(&e_ns, budget)?;
    let t3 = e_ms.mul(&e_nr, budget)?;
    t1.sub(&t2, budget)?
        .add(&t3, budget)?
        .mul(&ExactRat::from_i64(4), budget)
        .map_err(PhysError::from)
}

/// Exact Mandelstam conservation `s + t + u = sum_i m_i^2`.
pub fn mandelstam_missing_var(
    known1: &ExactRat,
    known2: &ExactRat,
    masses_sq: &[ExactRat; 4],
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    let mut sum_m2 = ExactRat::zero();
    for m2 in masses_sq {
        if m2.is_neg() {
            return Err(PhysError::InvalidPhysicalDomain(String::from(
                "squared masses must be non-negative",
            )));
        }
        sum_m2 = sum_m2.add(m2, budget)?;
    }
    sum_m2
        .sub(known1, budget)?
        .sub(known2, budget)
        .map_err(PhysError::from)
}

/// Second-quantization bosonic (`a`, `adag`, `n_op`) and fermionic (`c`, `cdag`)
/// ladder operator action on Fock number state `|n>`.
pub fn fock_ladder_action(op: &str, n: u32) -> Result<String, PhysError> {
    match op.trim().to_ascii_lowercase().as_str() {
        "a" => {
            if n == 0 {
                Ok(String::from("0"))
            } else {
                Ok(format!("sqrt({n})*|{}>", n - 1))
            }
        }
        "adag" | "a_dag" | "a+" => Ok(format!("sqrt({})*|{}>", n + 1, n + 1)),
        "n_op" | "num" => Ok(format!("{n}*|{n}>")),
        "c" => match n {
            0 => Ok(String::from("0")),
            1 => Ok(String::from("|0>")),
            _ => Err(PhysError::InvalidPhysicalDomain(String::from(
                "fermionic occupation n must be 0 or 1",
            ))),
        },
        "cdag" | "c_dag" | "c+" => match n {
            0 => Ok(String::from("|1>")),
            1 => Ok(String::from("0")),
            _ => Err(PhysError::InvalidPhysicalDomain(String::from(
                "fermionic occupation n must be 0 or 1",
            ))),
        },
        _ => Err(PhysError::InvalidPhysicalDomain(String::from(
            "unknown ladder operator (use a, adag, n_op, c, cdag)",
        ))),
    }
}

/// Exact Schwarzschild gravitational redshift squared factor:
/// `(nu_inf / nu_e)^2 = 1 - r_s / r`, strictly outside the event horizon (`r / r_s > 1`).
pub fn schwarzschild_redshift_sq(
    r_over_rs: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    let diff = r_over_rs.sub(&ExactRat::one(), budget)?;
    if diff.is_neg() || diff.is_zero() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "radius must lie strictly outside event horizon (r/r_s > 1)",
        )));
    }
    let inv = ExactRat::one().div(r_over_rs, budget)?;
    ExactRat::one().sub(&inv, budget).map_err(PhysError::from)
}

/// Certified `Ball64` eigenvalues `(lambda_+, lambda_-)` of the 1D Ising transfer matrix
/// `T = [[exp(K+h), exp(-K)], [exp(-K), exp(K-h)]]`.
pub fn ising_1d_transfer_eigenvalues(j_beta: f64, h_beta: f64) -> Result<(Ball64, Ball64), PhysError> {
    if !j_beta.is_finite() || !h_beta.is_finite() || j_beta.abs() > 20.0 || h_beta.abs() > 20.0 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "Ising couplings K, h must be finite and within [-20, 20]",
        )));
    }
    let k = Ball64::from_f64(j_beta).map_err(PhysError::from)?;
    let h = Ball64::from_f64(h_beta).map_err(PhysError::from)?;
    let two = Ball64::from_f64(2.0).map_err(PhysError::from)?;
    let ek = k.exp().map_err(PhysError::from)?;
    let e_neg_k = k.neg().exp().map_err(PhysError::from)?;
    let eh = h.exp().map_err(PhysError::from)?;
    let e_neg_h = h.neg().exp().map_err(PhysError::from)?;
    let ch = eh.add(e_neg_h).map_err(PhysError::from)?.div(two).map_err(PhysError::from)?;
    let sh = eh.sub(e_neg_h).map_err(PhysError::from)?.div(two).map_err(PhysError::from)?;
    let mean = ek.mul(ch).map_err(PhysError::from)?;
    let term1 = ek.mul(sh).map_err(PhysError::from)?;
    let t1_sq = term1.mul(term1).map_err(PhysError::from)?;
    let en_sq = e_neg_k.mul(e_neg_k).map_err(PhysError::from)?;
    let disc = t1_sq.add(en_sq).map_err(PhysError::from)?;
    let root = disc.sqrt().map_err(PhysError::from)?;
    Ok((
        mean.add(root).map_err(PhysError::from)?,
        mean.sub(root).map_err(PhysError::from)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedx_core::ExactInt;
    use alloc::string::ToString;

    #[test]
    fn dirac_fock_mandelstam_schwarzschild_and_ising() {
        let mut b = Budget::default_native();
        assert_eq!(dirac_trace_2(0, 0).unwrap(), ExactRat::from_i64(4));
        assert_eq!(dirac_trace_2(1, 1).unwrap(), ExactRat::from_i64(-4));
        assert_eq!(dirac_trace_4(0, 1, 0, 1, &mut b).unwrap(), ExactRat::from_i64(4));
        assert_eq!(dirac_trace_4(0, 0, 1, 1, &mut b).unwrap(), ExactRat::from_i64(-4));

        assert_eq!(fock_ladder_action("a", 0).unwrap(), "0");
        assert_eq!(fock_ladder_action("adag", 2).unwrap(), "sqrt(3)*|3>");
        assert_eq!(fock_ladder_action("cdag", 1).unwrap(), "0");
        assert!(fock_ladder_action("c", 2).is_err());

        let m2 = [
            ExactRat::from_i64(1),
            ExactRat::from_i64(1),
            ExactRat::from_i64(1),
            ExactRat::from_i64(1),
        ];
        assert_eq!(
            mandelstam_missing_var(&ExactRat::from_i64(10), &ExactRat::from_i64(-3), &m2, &mut b).unwrap(),
            ExactRat::from_i64(-3)
        );
        assert_eq!(
            schwarzschild_redshift_sq(&ExactRat::from_i64(4), &mut b).unwrap().to_string(),
            "3/4"
        );
        assert!(
            schwarzschild_redshift_sq(
                &ExactRat::new(ExactInt::from_i64(1), ExactInt::from_i64(2), &mut b).unwrap(),
                &mut b
            )
            .is_err()
        );

        let (lp, lm) = ising_1d_transfer_eigenvalues(1.0, 0.0).unwrap();
        // At h=0: lambda_+ = 2*cosh(1) = e + e^-1, lambda_- = 2*sinh(1) = e - e^-1
        let e = core::f64::consts::E;
        let expected_p = e + 1.0 / e;
        let expected_m = e - 1.0 / e;
        assert!((lp.mid - expected_p).abs() < 1e-6);
        assert!((lm.mid - expected_m).abs() < 1e-6);
    }
}
