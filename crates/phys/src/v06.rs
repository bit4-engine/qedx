use alloc::string::String;

use qedx_core::float_math::{cos_f64, sin_f64, sqrt_f64};
use qedx_core::{Budget, ExactRat};

use crate::formula_graph::PhysError;

/// Exact CODATA speed of light in vacuum (`m/s`).
pub const C_LIGHT_MS: f64 = 299_792_458.0;
/// Exact CODATA Planck constant (`J*s`).
pub const H_PLANCK_JS: f64 = 6.626_070_15e-34;
/// Exact CODATA elementary charge (`C`).
pub const E_CHARGE_C: f64 = 1.602_176_634e-19;
/// Rydberg hydrogen ground-state ionization energy (`eV`).
pub const RYDBERG_EV: f64 = 13.605_693_122_994;

/// Exact 3D Cartesian vector over `ExactRat`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vec3Rat {
    pub x: ExactRat,
    pub y: ExactRat,
    pub z: ExactRat,
}

impl Vec3Rat {
    pub fn new(x: ExactRat, y: ExactRat, z: ExactRat) -> Self {
        Self { x, y, z }
    }

    pub fn from_i64(x: i64, y: i64, z: i64) -> Self {
        Self {
            x: ExactRat::from_i64(x),
            y: ExactRat::from_i64(y),
            z: ExactRat::from_i64(z),
        }
    }

    pub fn add(&self, rhs: &Self, budget: &mut Budget) -> Result<Self, PhysError> {
        Ok(Self {
            x: self.x.add(&rhs.x, budget)?,
            y: self.y.add(&rhs.y, budget)?,
            z: self.z.add(&rhs.z, budget)?,
        })
    }

    pub fn sub(&self, rhs: &Self, budget: &mut Budget) -> Result<Self, PhysError> {
        Ok(Self {
            x: self.x.sub(&rhs.x, budget)?,
            y: self.y.sub(&rhs.y, budget)?,
            z: self.z.sub(&rhs.z, budget)?,
        })
    }

    pub fn scale(&self, s: &ExactRat, budget: &mut Budget) -> Result<Self, PhysError> {
        Ok(Self {
            x: self.x.mul(s, budget)?,
            y: self.y.mul(s, budget)?,
            z: self.z.mul(s, budget)?,
        })
    }

    pub fn dot(&self, rhs: &Self, budget: &mut Budget) -> Result<ExactRat, PhysError> {
        let xx = self.x.mul(&rhs.x, budget)?;
        let yy = self.y.mul(&rhs.y, budget)?;
        let zz = self.z.mul(&rhs.z, budget)?;
        Ok(xx.add(&yy, budget)?.add(&zz, budget)?)
    }

    pub fn cross(&self, rhs: &Self, budget: &mut Budget) -> Result<Self, PhysError> {
        let cx = self
            .y
            .mul(&rhs.z, budget)?
            .sub(&self.z.mul(&rhs.y, budget)?, budget)?;
        let cy = self
            .z
            .mul(&rhs.x, budget)?
            .sub(&self.x.mul(&rhs.z, budget)?, budget)?;
        let cz = self
            .x
            .mul(&rhs.y, budget)?
            .sub(&self.y.mul(&rhs.x, budget)?, budget)?;
        Ok(Self {
            x: cx,
            y: cy,
            z: cz,
        })
    }

    pub fn norm_sq(&self, budget: &mut Budget) -> Result<ExactRat, PhysError> {
        self.dot(self, budget)
    }
}

/// Exact Lorentz force `F = q * (E + v × B)` in Newtons.
pub fn lorentz_force(
    q: &ExactRat,
    e_field: &Vec3Rat,
    v: &Vec3Rat,
    b_field: &Vec3Rat,
    budget: &mut Budget,
) -> Result<Vec3Rat, PhysError> {
    let v_cross_b = v.cross(b_field, budget)?;
    let total_field = e_field.add(&v_cross_b, budget)?;
    total_field.scale(q, budget)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectileResult {
    pub vx: f64,
    pub vy: f64,
    pub flight_time_s: f64,
    pub max_height_m: f64,
    pub range_m: f64,
}

/// Flat-ground 2D projectile launch at speed `v0_ms` and elevation `angle_deg`.
pub fn solve_projectile(
    v0_ms: f64,
    angle_deg: f64,
    g_ms2: f64,
) -> Result<ProjectileResult, PhysError> {
    if !v0_ms.is_finite() || !angle_deg.is_finite() || !g_ms2.is_finite() || v0_ms < 0.0 || g_ms2 <= 0.0 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "projectile requires v0 >= 0 and g > 0",
        )));
    }
    if !(0.0..=90.0).contains(&angle_deg) {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "launch angle must lie in [0, 90] degrees",
        )));
    }
    let rad = angle_deg * core::f64::consts::PI / 180.0;
    let vx = v0_ms * cos_f64(rad);
    let vy = v0_ms * sin_f64(rad);
    let flight_time_s = 2.0 * vy / g_ms2;
    let max_height_m = (vy * vy) / (2.0 * g_ms2);
    let range_m = vx * flight_time_s;
    Ok(ProjectileResult {
        vx,
        vy,
        flight_time_s,
        max_height_m,
        range_m,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RotationResult {
    pub alpha: ExactRat,
    pub omega: ExactRat,
    pub delta_theta: ExactRat,
    pub ke_rot_j: ExactRat,
    pub angular_momentum: ExactRat,
}

/// Exact rotational dynamics with constant torque `tau = I * alpha`.
pub fn solve_rotation_const_alpha(
    inertia: &ExactRat,
    torque: &ExactRat,
    omega0: &ExactRat,
    t: &ExactRat,
    budget: &mut Budget,
) -> Result<RotationResult, PhysError> {
    if inertia.is_neg() || inertia.is_zero() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "moment of inertia I must be positive",
        )));
    }
    if t.is_neg() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "elapsed time t must be non-negative",
        )));
    }
    let alpha = torque.div(inertia, budget)?;
    let omega = omega0.add(&alpha.mul(t, budget)?, budget)?;
    let half = ExactRat::Small(1, 2);
    let t2 = t.mul(t, budget)?;
    let delta_theta = omega0
        .mul(t, budget)?
        .add(&half.mul(&alpha, budget)?.mul(&t2, budget)?, budget)?;
    let omega2 = omega.mul(&omega, budget)?;
    let ke_rot_j = half.mul(inertia, budget)?.mul(&omega2, budget)?;
    let angular_momentum = inertia.mul(&omega, budget)?;
    Ok(RotationResult {
        alpha,
        omega,
        delta_theta,
        ke_rot_j,
        angular_momentum,
    })
}

pub fn resistors_series(rs: &[ExactRat], budget: &mut Budget) -> Result<ExactRat, PhysError> {
    if rs.is_empty() {
        return Err(PhysError::InvalidPhysicalDomain(String::from("empty resistor list")));
    }
    let mut sum = ExactRat::zero();
    for r in rs {
        if r.is_neg() {
            return Err(PhysError::InvalidPhysicalDomain(String::from("resistance cannot be negative")));
        }
        sum = sum.add(r, budget)?;
    }
    Ok(sum)
}

pub fn resistors_parallel(rs: &[ExactRat], budget: &mut Budget) -> Result<ExactRat, PhysError> {
    if rs.is_empty() {
        return Err(PhysError::InvalidPhysicalDomain(String::from("empty resistor list")));
    }
    let mut inv_sum = ExactRat::zero();
    for r in rs {
        if r.is_neg() || r.is_zero() {
            return Err(PhysError::InvalidPhysicalDomain(String::from(
                "parallel resistors must be strictly positive",
            )));
        }
        inv_sum = inv_sum.add(&r.inv(budget)?, budget)?;
    }
    Ok(inv_sum.inv(budget)?)
}

pub fn capacitors_parallel(cs: &[ExactRat], budget: &mut Budget) -> Result<ExactRat, PhysError> {
    resistors_series(cs, budget)
}

pub fn capacitors_series(cs: &[ExactRat], budget: &mut Budget) -> Result<ExactRat, PhysError> {
    resistors_parallel(cs, budget)
}

/// Lorentz factor `gamma = 1 / sqrt(1 - beta^2)` for `0 <= beta < 1`.
pub fn lorentz_gamma(beta: f64) -> Result<f64, PhysError> {
    if !beta.is_finite() || !(0.0..1.0).contains(&beta) {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "speed parameter beta = v/c must satisfy 0 <= beta < 1",
        )));
    }
    let rad = 1.0 - beta * beta;
    let sq = sqrt_f64(rad);
    if !sq.is_finite() || sq <= 0.0 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "beta too close to 1",
        )));
    }
    Ok(1.0 / sq)
}

#[derive(Debug, Clone, PartialEq)]
pub struct RelativityResult {
    pub gamma: f64,
    pub rest_energy_j: f64,
    pub total_energy_j: f64,
    pub kinetic_energy_j: f64,
    pub momentum_kg_ms: f64,
}

pub fn relativistic_kinematics(mass_kg: f64, beta: f64) -> Result<RelativityResult, PhysError> {
    if !mass_kg.is_finite() || mass_kg <= 0.0 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "rest mass must be positive",
        )));
    }
    let gamma = lorentz_gamma(beta)?;
    let rest_energy_j = mass_kg * C_LIGHT_MS * C_LIGHT_MS;
    let total_energy_j = gamma * rest_energy_j;
    let kinetic_energy_j = (gamma - 1.0) * rest_energy_j;
    let momentum_kg_ms = gamma * mass_kg * (beta * C_LIGHT_MS);
    Ok(RelativityResult {
        gamma,
        rest_energy_j,
        total_energy_j,
        kinetic_energy_j,
        momentum_kg_ms,
    })
}

pub fn time_dilation(proper_time_s: f64, beta: f64) -> Result<f64, PhysError> {
    if !proper_time_s.is_finite() || proper_time_s < 0.0 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "proper time must be non-negative",
        )));
    }
    Ok(lorentz_gamma(beta)? * proper_time_s)
}

pub fn length_contraction(proper_len_m: f64, beta: f64) -> Result<f64, PhysError> {
    if !proper_len_m.is_finite() || proper_len_m < 0.0 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "proper length must be non-negative",
        )));
    }
    Ok(proper_len_m / lorentz_gamma(beta)?)
}

/// Non-relativistic de Broglie wavelength `lambda = h / (m * v)` in meters.
pub fn de_broglie_wavelength(mass_kg: f64, velocity_ms: f64) -> Result<f64, PhysError> {
    if !mass_kg.is_finite() || !velocity_ms.is_finite() || mass_kg <= 0.0 || velocity_ms <= 0.0 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "mass and velocity must be strictly positive",
        )));
    }
    Ok(H_PLANCK_JS / (mass_kg * velocity_ms))
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhotoelectricResult {
    pub photon_energy_ev: f64,
    pub ejected: bool,
    pub max_ke_ev: f64,
    pub stopping_potential_v: f64,
}

/// Photoelectric effect for wavelength in nanometers (`nm`) and work function in `eV`.
pub fn photoelectric_max_ke_ev(
    wavelength_nm: f64,
    work_function_ev: f64,
) -> Result<PhotoelectricResult, PhysError> {
    if !wavelength_nm.is_finite() || wavelength_nm <= 0.0 || !work_function_ev.is_finite() || work_function_ev <= 0.0 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "wavelength and work function must be strictly positive",
        )));
    }
    let lambda_m = wavelength_nm * 1e-9;
    let e_j = (H_PLANCK_JS * C_LIGHT_MS) / lambda_m;
    let photon_energy_ev = e_j / E_CHARGE_C;
    if photon_energy_ev > work_function_ev {
        let max_ke_ev = photon_energy_ev - work_function_ev;
        Ok(PhotoelectricResult {
            photon_energy_ev,
            ejected: true,
            max_ke_ev,
            stopping_potential_v: max_ke_ev,
        })
    } else {
        Ok(PhotoelectricResult {
            photon_energy_ev,
            ejected: false,
            max_ke_ev: 0.0,
            stopping_potential_v: 0.0,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BohrTransition {
    pub delta_e_ev: f64,
    pub is_emission: bool,
    pub wavelength_nm: f64,
}

/// Hydrogen atom Bohr transition between levels `n_init -> n_final`.
pub fn bohr_hydrogen_transition(n_init: u32, n_final: u32) -> Result<BohrTransition, PhysError> {
    if n_init == 0 || n_final == 0 || n_init == n_final {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "Bohr levels must be positive and distinct",
        )));
    }
    let ni = f64::from(n_init);
    let nf = f64::from(n_final);
    let e_init = -RYDBERG_EV / (ni * ni);
    let e_final = -RYDBERG_EV / (nf * nf);
    let diff = e_init - e_final;
    let is_emission = n_init > n_final;
    let delta_e_ev = diff.abs();
    let e_j = delta_e_ev * E_CHARGE_C;
    let lambda_m = (H_PLANCK_JS * C_LIGHT_MS) / e_j;
    Ok(BohrTransition {
        delta_e_ev,
        is_emission,
        wavelength_nm: lambda_m * 1e9,
    })
}
