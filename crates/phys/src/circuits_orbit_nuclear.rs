use alloc::string::String;

use qedx_core::{Budget, ExactInt, ExactRat};

use crate::formula_graph::PhysError;

fn ensure_pos(v: &ExactRat, msg: &'static str) -> Result<(), PhysError> {
    if v.is_neg() || v.is_zero() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(msg)));
    }
    Ok(())
}

/// Exact 2-loop Kirchhoff mesh solver for shared resistor `R3`:
/// `(R1 + R3) * I1 - R3 * I2 = V1`
/// `-R3 * I1 + (R2 + R3) * I2 = V2`.
pub fn kirchhoff_two_loop(
    v1: &ExactRat,
    v2: &ExactRat,
    r1: &ExactRat,
    r2: &ExactRat,
    r3: &ExactRat,
    budget: &mut Budget,
) -> Result<(ExactRat, ExactRat), PhysError> {
    ensure_pos(r1, "R1 must be > 0")?;
    ensure_pos(r2, "R2 must be > 0")?;
    ensure_pos(r3, "R3 must be > 0")?;

    let a = r1.add(r3, budget)?;
    let d = r2.add(r3, budget)?;
    let det = a.mul(&d, budget)?.sub(&r3.mul(r3, budget)?, budget)?;
    if det.is_zero() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "singular Kirchhoff mesh matrix",
        )));
    }
    let i1 = v1.mul(&d, budget)?.add(&v2.mul(r3, budget)?, budget)?.div(&det, budget)?;
    let i2 = a.mul(v2, budget)?.add(&r3.mul(v1, budget)?, budget)?.div(&det, budget)?;
    Ok((i1, i2))
}

/// LC resonance squared angular frequency `omega0^2 = 1 / (L * C)`.
pub fn lc_resonance_omega_sq(
    l_h: &ExactRat,
    c_f: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    ensure_pos(l_h, "inductance L must be > 0")?;
    ensure_pos(c_f, "capacitance C must be > 0")?;
    ExactRat::one().div(&l_h.mul(c_f, budget)?, budget).map_err(PhysError::from)
}

/// Final shared voltage when two capacitors `(C1, V1)` and `(C2, V2)` are connected in parallel:
/// `V_f = (C1 * V1 + C2 * V2) / (C1 + C2)`.
pub fn capacitor_parallel_shared_v(
    c1: &ExactRat,
    v1: &ExactRat,
    c2: &ExactRat,
    v2: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    ensure_pos(c1, "C1 must be > 0")?;
    ensure_pos(c2, "C2 must be > 0")?;
    let q_tot = c1.mul(v1, budget)?.add(&c2.mul(v2, budget)?, budget)?;
    let c_tot = c1.add(c2, budget)?;
    q_tot.div(&c_tot, budget).map_err(PhysError::from)
}

/// Kepler's 3rd law squared period ratio `(T2 / T1)^2 = (a2 / a1)^3`.
pub fn kepler_period_ratio_sq(
    a1: &ExactRat,
    a2: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    ensure_pos(a1, "semi-major axis a1 must be > 0")?;
    ensure_pos(a2, "semi-major axis a2 must be > 0")?;
    let r = a2.div(a1, budget)?;
    r.mul(&r, budget)?.mul(&r, budget).map_err(PhysError::from)
}

/// Squared escape velocity ratio `(v_esc / v_esc0)^2 = (M / M0) / (R / R0)`.
pub fn escape_velocity_sq_ratio(
    m_ratio: &ExactRat,
    r_ratio: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    ensure_pos(m_ratio, "mass ratio must be > 0")?;
    ensure_pos(r_ratio, "radius ratio must be > 0")?;
    m_ratio.div(r_ratio, budget).map_err(PhysError::from)
}

/// Exact radioactive quantity remaining after `k` half-lives: `N0 / 2^k` (`k <= 30`).
pub fn radioactive_remaining(
    n0: &ExactRat,
    half_lives: u32,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    if n0.is_neg() || n0.is_zero() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "initial amount N0 must be > 0",
        )));
    }
    if half_lives > 30 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "half_lives k must be <= 30",
        )));
    }
    let denom = ExactRat::from_int(ExactInt::from_u64(1u64 << half_lives));
    n0.div(&denom, budget).map_err(PhysError::from)
}

/// Exact acoustic Doppler frequency `f = f0 * (v_sound + v_obs) / (v_sound - v_src)`,
/// with positive `v_obs` moving toward source and positive `v_src` moving toward observer.
pub fn acoustic_doppler_freq(
    f0: &ExactRat,
    v_sound: &ExactRat,
    v_obs: &ExactRat,
    v_src: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    ensure_pos(f0, "source frequency f0 must be > 0")?;
    ensure_pos(v_sound, "sound speed must be > 0")?;
    let denom = v_sound.sub(v_src, budget)?;
    ensure_pos(&denom, "v_sound - v_src must be > 0")?;
    let num = v_sound.add(v_obs, budget)?;
    if num.is_neg() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "observer recedes faster than sound",
        )));
    }
    f0.mul(&num, budget)?.div(&denom, budget).map_err(PhysError::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn kirchhoff_kepler_nuclear_and_doppler_exact() {
        let mut b = Budget::default_native();
        let (i1, i2) = kirchhoff_two_loop(
            &ExactRat::from_i64(12),
            &ExactRat::from_i64(6),
            &ExactRat::from_i64(2),
            &ExactRat::from_i64(3),
            &ExactRat::from_i64(4),
            &mut b,
        )
        .unwrap();
        // (2+4)*I1 - 4*I2 = 12, -4*I1 + (3+4)*I2 = 6 -> det=26, I1=108/26=54/13, I2=84/26=42/13
        assert_eq!(i1.to_string(), "54/13");
        assert_eq!(i2.to_string(), "42/13");

        assert_eq!(
            lc_resonance_omega_sq(&ExactRat::from_i64(2), &ExactRat::from_i64(8), &mut b).unwrap().to_string(),
            "1/16"
        );
        assert_eq!(
            capacitor_parallel_shared_v(
                &ExactRat::from_i64(2),
                &ExactRat::from_i64(10),
                &ExactRat::from_i64(3),
                &ExactRat::from_i64(5),
                &mut b,
            )
            .unwrap()
            .to_string(),
            "7"
        );
        assert_eq!(
            kepler_period_ratio_sq(&ExactRat::from_i64(1), &ExactRat::from_i64(4), &mut b).unwrap(),
            ExactRat::from_i64(64)
        );
        assert_eq!(
            escape_velocity_sq_ratio(&ExactRat::from_i64(8), &ExactRat::from_i64(2), &mut b).unwrap(),
            ExactRat::from_i64(4)
        );
        assert_eq!(
            radioactive_remaining(&ExactRat::from_i64(100), 3, &mut b).unwrap().to_string(),
            "25/2"
        );
        assert_eq!(
            acoustic_doppler_freq(
                &ExactRat::from_i64(300),
                &ExactRat::from_i64(340),
                &ExactRat::from_i64(0),
                &ExactRat::from_i64(40),
                &mut b,
            )
            .unwrap()
            .to_string(),
            "340"
        );
    }
}
