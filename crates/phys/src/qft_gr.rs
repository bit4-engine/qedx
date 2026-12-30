use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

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

/// Exact 4D Minkowski inner product `p . q = p0*q0 - p1*q1 - p2*q2 - p3*q3`.
pub fn minkowski_dot_4(
    p: &[ExactRat; 4],
    q: &[ExactRat; 4],
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    let mut acc = p[0].mul(&q[0], budget)?;
    for i in 1..4 {
        let term = p[i].mul(&q[i], budget)?;
        acc = acc.sub(&term, budget)?;
    }
    Ok(acc)
}

/// Exact momentum-slashed trace `Tr(p_slash q_slash) = 4 * (p . q)`.
pub fn dirac_trace_slashed_2(
    p: &[ExactRat; 4],
    q: &[ExactRat; 4],
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    minkowski_dot_4(p, q, budget)?
        .mul(&ExactRat::from_i64(4), budget)
        .map_err(PhysError::from)
}

/// Exact momentum-slashed 4-Dirac trace:
/// `Tr(p1_slash p2_slash p3_slash p4_slash) = 4*((p1.p2)(p3.p4) - (p1.p3)(p2.p4) + (p1.p4)(p2.p3))`.
pub fn dirac_trace_slashed_4(
    p1: &[ExactRat; 4],
    p2: &[ExactRat; 4],
    p3: &[ExactRat; 4],
    p4: &[ExactRat; 4],
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    let d12 = minkowski_dot_4(p1, p2, budget)?;
    let d34 = minkowski_dot_4(p3, p4, budget)?;
    let d13 = minkowski_dot_4(p1, p3, budget)?;
    let d24 = minkowski_dot_4(p2, p4, budget)?;
    let d14 = minkowski_dot_4(p1, p4, budget)?;
    let d23 = minkowski_dot_4(p2, p3, budget)?;
    let t1 = d12.mul(&d34, budget)?;
    let t2 = d13.mul(&d24, budget)?;
    let t3 = d14.mul(&d23, budget)?;
    t1.sub(&t2, budget)?
        .add(&t3, budget)?
        .mul(&ExactRat::from_i64(4), budget)
        .map_err(PhysError::from)
}

/// 4D Levi-Civita symbol `eps^{mu nu rho sigma}` with convention `eps^{0123} = +1`.
fn levi_civita_4(mu: usize, nu: usize, rho: usize, sigma: usize) -> i64 {
    let idx = [mu, nu, rho, sigma];
    let mut inv = 0usize;
    for i in 0..4 {
        for j in (i + 1)..4 {
            if idx[i] == idx[j] {
                return 0;
            }
            if idx[i] > idx[j] {
                inv += 1;
            }
        }
    }
    if inv.is_multiple_of(2) { 1 } else { -1 }
}

/// Exact coefficient of `i` in `Tr(gamma^5 gamma^mu gamma^nu gamma^rho gamma^sigma) = -4 i eps^{mu nu rho sigma}`.
pub fn dirac_trace_gamma5_4(
    mu: usize,
    nu: usize,
    rho: usize,
    sigma: usize,
) -> Result<i64, PhysError> {
    if mu >= 4 || nu >= 4 || rho >= 4 || sigma >= 4 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "Lorentz index must be in 0..=3",
        )));
    }
    Ok(-4 * levi_civita_4(mu, nu, rho, sigma))
}

/// Exact 15-pairing Wick reduction of `Tr(gamma^{i0} ... gamma^{i5})`.
pub fn dirac_trace_6(idx: [usize; 6], budget: &mut Budget) -> Result<ExactRat, PhysError> {
    for &i in &idx {
        if i >= 4 {
            return Err(PhysError::InvalidPhysicalDomain(String::from(
                "Lorentz index must be in 0..=3",
            )));
        }
    }
    let mut acc = ExactRat::zero();
    for k in 1..6 {
        let eta = minkowski_eta(idx[0], idx[k])?;
        if eta.is_zero() {
            continue;
        }
        let mut rem = [0usize; 4];
        let mut pos = 0usize;
        for (j, &val) in idx.iter().enumerate().skip(1) {
            if j != k {
                rem[pos] = val;
                pos += 1;
            }
        }
        let sub = dirac_trace_4(rem[0], rem[1], rem[2], rem[3], budget)?;
        let term = eta.mul(&sub, budget)?;
        acc = if (k - 1).is_multiple_of(2) {
            acc.add(&term, budget)?
        } else {
            acc.sub(&term, budget)?
        };
    }
    Ok(acc)
}

/// Single bosonic creation (`is_dag = true`) or annihilation (`is_dag = false`) operator for `mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct BosonOp {
    pub is_dag: bool,
    pub mode: u8,
}

const MAX_BOSON_OPS: usize = 12;

/// Parses comma/whitespace-separated multi-mode bosonic operators, e.g. `"a0, a0+, a1, a1_dag"`.
pub fn parse_boson_ops(s: &str) -> Result<Vec<BosonOp>, PhysError> {
    let mut out = Vec::new();
    for raw in s.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        if out.len() >= MAX_BOSON_OPS {
            return Err(PhysError::InvalidPhysicalDomain(String::from(
                "bosonic operator word exceeds max length 12",
            )));
        }
        let low = tok.to_ascii_lowercase();
        let (is_dag, mode_s) = if let Some(rest) = low.strip_prefix("adag_") {
            (true, rest)
        } else if let Some(rest) = low.strip_prefix("adag") {
            (true, rest)
        } else if let Some(rest) = low.strip_prefix("a_") {
            if let Some(m) = rest.strip_suffix('+').or_else(|| rest.strip_suffix("dag")) {
                (true, m.trim_end_matches('_'))
            } else {
                (false, rest)
            }
        } else if let Some(rest) = low.strip_prefix('a') {
            if let Some(m) = rest
                .strip_suffix('+')
                .or_else(|| rest.strip_suffix("_dag"))
                .or_else(|| rest.strip_suffix("dag"))
            {
                (true, m.trim_end_matches('_'))
            } else {
                (false, rest)
            }
        } else {
            return Err(PhysError::InvalidPhysicalDomain(format!(
                "invalid bosonic operator token '{tok}'"
            )));
        };
        let mode: u8 = if mode_s.is_empty() {
            0
        } else {
            mode_s.parse::<u8>().map_err(|_| {
                PhysError::InvalidPhysicalDomain(format!("invalid mode index in '{tok}'"))
            })?
        };
        out.push(BosonOp { is_dag, mode });
    }
    Ok(out)
}

/// Exact vacuum expectation value `<0| ops |0>` under `[a_i, a_j^dag] = delta_{ij}`.
pub fn wick_vev_boson(
    ops: &[BosonOp],
    budget: &mut Budget,
) -> Result<qedx_core::ExactInt, PhysError> {
    if ops.len() > MAX_BOSON_OPS {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "bosonic operator word exceeds max length 12",
        )));
    }
    wick_vev_rec(ops, budget)
}

fn wick_vev_rec(
    ops: &[BosonOp],
    budget: &mut Budget,
) -> Result<qedx_core::ExactInt, PhysError> {
    budget.consume(1)?;
    if ops.is_empty() {
        return Ok(qedx_core::ExactInt::from_i64(1));
    }
    if !ops.len().is_multiple_of(2) || ops[0].is_dag || !ops[ops.len() - 1].is_dag {
        return Ok(qedx_core::ExactInt::from_i64(0));
    }
    let first = ops[0];
    let mut total = qedx_core::ExactInt::from_i64(0);
    for k in 1..ops.len() {
        if ops[k].is_dag && ops[k].mode == first.mode {
            let mut rem = Vec::with_capacity(ops.len() - 2);
            for (j, &op) in ops.iter().enumerate().skip(1) {
                if j != k {
                    rem.push(op);
                }
            }
            let sub = wick_vev_rec(&rem, budget)?;
            total = total.add(&sub, budget)?;
        }
    }
    Ok(total)
}

/// Normal-orders a multi-mode bosonic operator product using `[a_i, a_j^dag] = delta_{ij}`.
pub fn normal_order_boson_str(ops: &[BosonOp], budget: &mut Budget) -> Result<String, PhysError> {
    if ops.len() > MAX_BOSON_OPS {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "bosonic operator word exceeds max length 12",
        )));
    }
    let mut acc: BTreeMap<Vec<BosonOp>, i64> = BTreeMap::new();
    normal_order_rec(ops.to_vec(), 1, &mut acc, budget)?;
    let mut parts = Vec::new();
    for (word, coeff) in acc.into_iter().rev() {
        if coeff == 0 {
            continue;
        }
        let body = if word.is_empty() {
            String::from("1")
        } else {
            let toks: Vec<String> = word
                .iter()
                .map(|op| {
                    if op.is_dag {
                        format!("a{}+", op.mode)
                    } else {
                        format!("a{}", op.mode)
                    }
                })
                .collect();
            toks.join(" ")
        };
        if word.is_empty() {
            parts.push(format!("{coeff}"));
        } else if coeff == 1 {
            parts.push(body);
        } else {
            parts.push(format!("{coeff}*{body}"));
        }
    }
    if parts.is_empty() {
        Ok(String::from("0"))
    } else {
        Ok(parts.join(" + "))
    }
}

fn normal_order_rec(
    mut word: Vec<BosonOp>,
    coeff: i64,
    out: &mut BTreeMap<Vec<BosonOp>, i64>,
    budget: &mut Budget,
) -> Result<(), PhysError> {
    budget.consume(1)?;
    if let Some(i) = word.windows(2).position(|w| !w[0].is_dag && w[1].is_dag) {
        let same_mode = word[i].mode == word[i + 1].mode;
        if same_mode {
            let mut contracted = Vec::with_capacity(word.len() - 2);
            for (j, &op) in word.iter().enumerate() {
                if j != i && j != i + 1 {
                    contracted.push(op);
                }
            }
            normal_order_rec(contracted, coeff, out, budget)?;
        }
        word.swap(i, i + 1);
        normal_order_rec(word, coeff, out, budget)
    } else {
        // Sort creation operators left-to-right and annihilation operators left-to-right
        let split = word.iter().position(|op| !op.is_dag).unwrap_or(word.len());
        word[..split].sort_by_key(|op| op.mode);
        word[split..].sort_by_key(|op| op.mode);
        *out.entry(word).or_insert(0) += coeff;
        Ok(())
    }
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

        // Phase 3: momentum-slashed Dirac, gamma5, 6-gamma, and multi-mode bosonic Wick
        let z = ExactRat::zero();
        let o = ExactRat::one();
        let p1 = [o.clone(), z.clone(), z.clone(), z.clone()];
        let p2 = [o.clone(), z.clone(), z.clone(), z.clone()];
        let p3 = [z.clone(), o.clone(), z.clone(), z.clone()];
        let p4 = [z.clone(), o.clone(), z.clone(), z.clone()];
        assert_eq!(dirac_trace_slashed_2(&p1, &p2, &mut b).unwrap(), ExactRat::from_i64(4));
        // (p1.p2)(p3.p4) = (1)(-1) = -1, other dots 0 -> 4*(-1) = -4
        assert_eq!(dirac_trace_slashed_4(&p1, &p2, &p3, &p4, &mut b).unwrap(), ExactRat::from_i64(-4));
        assert_eq!(dirac_trace_gamma5_4(0, 1, 2, 3).unwrap(), -4);
        assert_eq!(dirac_trace_gamma5_4(1, 0, 2, 3).unwrap(), 4);
        assert_eq!(dirac_trace_gamma5_4(0, 0, 2, 3).unwrap(), 0);
        // Tr(g0 g0 g1 g1 g2 g2) = 4 * (+1)*(-1)*(-1) = 4
        assert_eq!(dirac_trace_6([0, 0, 1, 1, 2, 2], &mut b).unwrap(), ExactRat::from_i64(4));

        // Bosonic Wick: <0| a0 a0 a0+ a0+ |0> = 2, <0| a0 a0+ a1 a1+ |0> = 1, <0| a0 a1+ |0> = 0
        let ops_2 = parse_boson_ops("a0, a0, a0+, a0+").unwrap();
        assert_eq!(wick_vev_boson(&ops_2, &mut b).unwrap(), ExactInt::from_i64(2));
        let ops_mix = parse_boson_ops("a0 a0+ a1 a1+").unwrap();
        assert_eq!(wick_vev_boson(&ops_mix, &mut b).unwrap(), ExactInt::from_i64(1));
        let ops_0 = parse_boson_ops("a0, a1+").unwrap();
        assert_eq!(wick_vev_boson(&ops_0, &mut b).unwrap(), ExactInt::from_i64(0));
        let no = normal_order_boson_str(&parse_boson_ops("a0, a0+").unwrap(), &mut b).unwrap();
        assert!(no.contains("a0+ a0") && no.contains('1'), "unexpected normal order: {no}");
    }
}
