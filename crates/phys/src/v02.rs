use alloc::format;
use alloc::string::String;

use qedx_core::{Budget, ExactRat, QedxError, QedxResult};
use qedx_units::{DimVec, Unit, convert_rat, lookup_unit};

use crate::constants::gas_constant;
use crate::formula_graph::PhysError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdealGasQuery {
    pub p: Option<(ExactRat, Unit)>,
    pub v: Option<(ExactRat, Unit)>,
    pub n: Option<(ExactRat, Unit)>,
    pub t: Option<(ExactRat, Unit)>,
}

/// Solve `P * V = n * R * T` for the single `None` field, converting all provided
/// quantities to coherent SI (`Pa`, `m^3`, `mol`, `K`) with exact CODATA `R`.
pub fn solve_ideal_gas(
    query: &IdealGasQuery,
    budget: &mut Budget,
) -> Result<(ExactRat, Unit), PhysError> {
    let missing = [
        query.p.is_none(),
        query.v.is_none(),
        query.n.is_none(),
        query.t.is_none(),
    ]
    .iter()
    .filter(|&&m| m)
    .count();

    if missing != 1 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "ideal gas solver requires exactly 3 known variables and 1 unknown",
        )));
    }

    let pa = lookup_unit("Pa", budget)?;
    let m3 = lookup_unit("m^3", budget)?;
    let mol = lookup_unit("mol", budget)?;
    let kelvin = lookup_unit("K", budget)?;
    let r_const = gas_constant(budget)?;

    let p_si = match &query.p {
        Some((val, u)) => Some(convert_rat(val, u, &pa, budget)?),
        None => None,
    };
    let v_si = match &query.v {
        Some((val, u)) => Some(convert_rat(val, u, &m3, budget)?),
        None => None,
    };
    let n_si = match &query.n {
        Some((val, u)) => Some(convert_rat(val, u, &mol, budget)?),
        None => None,
    };
    let t_si = match &query.t {
        Some((val, u)) => Some(convert_rat(val, u, &kelvin, budget)?),
        None => None,
    };

    if let Some(t) = &t_si
        && (t.is_neg() || t.is_zero())
    {
        return Err(PhysError::InvalidPhysicalDomain(format!(
            "absolute temperature must be > 0 K, got {t} K"
        )));
    }
    if let Some(v) = &v_si
        && (v.is_neg() || v.is_zero())
    {
        return Err(PhysError::InvalidPhysicalDomain(format!(
            "volume must be > 0 m^3, got {v}"
        )));
    }

    match (p_si, v_si, n_si, t_si) {
        (None, Some(v), Some(n), Some(t)) => {
            let p = n.mul(&r_const.value, budget)?.mul(&t, budget)?.div(&v, budget)?;
            Ok((p, pa))
        }
        (Some(p), None, Some(n), Some(t)) => {
            if p.is_zero() {
                return Err(PhysError::InvalidPhysicalDomain(String::from("pressure cannot be zero")));
            }
            let v = n.mul(&r_const.value, budget)?.mul(&t, budget)?.div(&p, budget)?;
            Ok((v, m3))
        }
        (Some(p), Some(v), None, Some(t)) => {
            let n = p.mul(&v, budget)?.div(&r_const.value.mul(&t, budget)?, budget)?;
            Ok((n, mol))
        }
        (Some(p), Some(v), Some(n), None) => {
            if n.is_zero() {
                return Err(PhysError::InvalidPhysicalDomain(String::from("moles n must be > 0")));
            }
            let t = p.mul(&v, budget)?.div(&n.mul(&r_const.value, budget)?, budget)?;
            Ok((t, kelvin))
        }
        _ => unreachable!(),
    }
}

/// Exact Carnot efficiency `η = 1 - T_cold / T_hot` after converting temperatures to Kelvin.
pub fn carnot_efficiency(
    t_cold: &ExactRat,
    u_cold: &Unit,
    t_hot: &ExactRat,
    u_hot: &Unit,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    let kelvin = lookup_unit("K", budget)?;
    let tc = convert_rat(t_cold, u_cold, &kelvin, budget)?;
    let th = convert_rat(t_hot, u_hot, &kelvin, budget)?;
    if tc.is_neg() || tc.is_zero() || tc >= th {
        return Err(PhysError::InvalidPhysicalDomain(format!(
            "Carnot requires 0 < T_cold < T_hot (got {tc} K and {th} K)"
        )));
    }
    Ok(ExactRat::one().sub(&tc.div(&th, budget)?, budget)?)
}

/// Sensible heat transfer `Q = m * c * delta_T`.
pub fn heat_transfer(
    mass: &ExactRat,
    c_specific: &ExactRat,
    delta_t: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    mass.mul(c_specific, budget)?.mul(delta_t, budget)
}

/// Wave speed `v = f * lambda`.
pub fn wave_speed(
    freq: &ExactRat,
    wavelength: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    if freq.is_neg() || wavelength.is_neg() {
        return Err(QedxError::DomainError("frequency and wavelength must be non-negative"));
    }
    freq.mul(wavelength, budget)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinLensResult {
    pub image_dist: ExactRat,
    pub magnification: ExactRat,
    pub is_real: bool,
}

/// Exact thin-lens equation `1/d_i = 1/f - 1/d_o` and lateral magnification `M = -d_i / d_o`.
pub fn solve_thin_lens(
    focal_len: &ExactRat,
    obj_dist: &ExactRat,
    budget: &mut Budget,
) -> Result<ThinLensResult, PhysError> {
    if focal_len.is_zero() || obj_dist.is_zero() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "focal length and object distance must be non-zero",
        )));
    }
    let inv_di = focal_len.inv(budget)?.sub(&obj_dist.inv(budget)?, budget)?;
    if inv_di.is_zero() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "object at focal point forms image at infinity",
        )));
    }
    let di = inv_di.inv(budget)?;
    let mag = di.neg(budget)?.div(obj_dist, budget)?;
    let is_real = !di.is_neg();
    Ok(ThinLensResult {
        image_dist: di,
        magnification: mag,
        is_real,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct SnellResult {
    pub sin_theta2: f64,
    pub total_internal_reflection: bool,
}

/// Snell's Law `n1 * sin(theta1) = n2 * sin(theta2)` with Total Internal Reflection (TIR) detection.
pub fn solve_snell(
    n1: &ExactRat,
    sin_theta1: f64,
    n2: &ExactRat,
) -> Result<SnellResult, PhysError> {
    if n1.is_neg() || n1.is_zero() || n2.is_neg() || n2.is_zero() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "refractive indices must be > 0",
        )));
    }
    if !(0.0..=1.0).contains(&sin_theta1) {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "sin(theta1) must lie in [0, 1]",
        )));
    }
    let ratio = (n1.to_f64_approx() / n2.to_f64_approx()) * sin_theta1;
    if ratio > 1.0 + 1e-12 {
        Ok(SnellResult {
            sin_theta2: 1.0,
            total_internal_reflection: true,
        })
    } else {
        Ok(SnellResult {
            sin_theta2: ratio.clamp(0.0, 1.0),
            total_internal_reflection: false,
        })
    }
}

/// Hydrostatic pressure `P = P_0 + rho * g * h`.
pub fn hydrostatic_pressure(
    p0: &ExactRat,
    rho: &ExactRat,
    g: &ExactRat,
    h: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    p0.add(&rho.mul(g, budget)?.mul(h, budget)?, budget)
}

/// Buoyant force `F_b = rho * V * g`.
pub fn buoyant_force(
    rho: &ExactRat,
    vol: &ExactRat,
    g: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    rho.mul(vol, budget)?.mul(g, budget)
}

/// Coulomb electrostatic force magnitude `F = k_e * q1 * q2 / r^2` (`k_e = 8.9875517923e9 N*m^2/C^2`).
pub fn coulomb_force(
    q1: &ExactRat,
    q2: &ExactRat,
    r: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    if r.is_zero() || r.is_neg() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "separation r must be strictly positive",
        )));
    }
    let ke = ExactRat::from_decimal_str("8987551792.3", budget)?;
    let r2 = r.mul(r, budget)?;
    Ok(ke.mul(q1, budget)?.mul(q2, budget)?.div(&r2, budget)?)
}

/// Energy stored in a capacitor `U = (1/2) * C * V^2`.
pub fn capacitor_energy(
    capacitance: &ExactRat,
    voltage: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    if capacitance.is_neg() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "capacitance cannot be negative",
        )));
    }
    let _ = DimVec::ENERGY;
    Ok(ExactRat::Small(1, 2)
        .mul(capacitance, budget)?
        .mul(&voltage.mul(voltage, budget)?, budget)?)
}
