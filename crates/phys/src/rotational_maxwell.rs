use alloc::string::String;

use qedx_core::{Budget, ExactInt, ExactRat};

use crate::formula_graph::PhysError;

/// Standard rigid-body geometries with exact rational moment-of-inertia factor `k` in `I = k*m*R^2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RigidBodyShape {
    SolidSphere,
    HollowSphere,
    SolidCylinder,
    ThinHoop,
    ThinRodCenter,
    ThinRodEnd,
}

impl RigidBodyShape {
    pub const ALL: [Self; 6] = [
        Self::SolidSphere,
        Self::HollowSphere,
        Self::SolidCylinder,
        Self::ThinHoop,
        Self::ThinRodCenter,
        Self::ThinRodEnd,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SolidSphere => "solid_sphere",
            Self::HollowSphere => "hollow_sphere",
            Self::SolidCylinder => "solid_cylinder",
            Self::ThinHoop => "thin_hoop",
            Self::ThinRodCenter => "thin_rod_center",
            Self::ThinRodEnd => "thin_rod_end",
        }
    }

    pub fn parse_shape(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "solid_sphere" | "sphere" => Some(Self::SolidSphere),
            "hollow_sphere" | "spherical_shell" | "shell" => Some(Self::HollowSphere),
            "solid_cylinder" | "cylinder" | "disk" => Some(Self::SolidCylinder),
            "thin_hoop" | "hoop" | "ring" => Some(Self::ThinHoop),
            "thin_rod_center" | "rod_center" => Some(Self::ThinRodCenter),
            "thin_rod_end" | "rod_end" => Some(Self::ThinRodEnd),
            _ => None,
        }
    }

    pub fn inertia_factor(self, budget: &mut Budget) -> Result<ExactRat, PhysError> {
        let (n, d) = match self {
            Self::SolidSphere => (2, 5),
            Self::HollowSphere => (2, 3),
            Self::SolidCylinder => (1, 2),
            Self::ThinHoop => (1, 1),
            Self::ThinRodCenter => (1, 12),
            Self::ThinRodEnd => (1, 3),
        };
        Ok(ExactRat::new(ExactInt::from_i64(n), ExactInt::from_i64(d), budget)?)
    }
}

fn ensure_pos(v: &ExactRat, msg: &'static str) -> Result<(), PhysError> {
    if v.is_zero() || v.is_neg() {
        return Err(PhysError::InvalidPhysicalDomain(String::from(msg)));
    }
    Ok(())
}

/// Exact moment of inertia `I = k * m * R^2` (using length `L` for rods).
pub fn moment_of_inertia(
    shape: RigidBodyShape,
    mass: &ExactRat,
    radius_or_len: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    ensure_pos(mass, "mass must be > 0")?;
    ensure_pos(radius_or_len, "radius/length must be > 0")?;
    let k = shape.inertia_factor(budget)?;
    let r2 = radius_or_len.mul(radius_or_len, budget)?;
    Ok(k.mul(mass, budget)?.mul(&r2, budget)?)
}

/// Squared translational speed at the bottom of a frictionless-rolling incline:
/// `v^2 = 2 * g * h / (1 + k)`.
pub fn rolling_incline_speed_sq(
    shape: RigidBodyShape,
    height: &ExactRat,
    g: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    ensure_pos(height, "height must be > 0")?;
    ensure_pos(g, "gravity g must be > 0")?;
    let k = shape.inertia_factor(budget)?;
    let denom = ExactRat::one().add(&k, budget)?;
    let num = ExactRat::from_i64(2).mul(g, budget)?.mul(height, budget)?;
    Ok(num.div(&denom, budget)?)
}

/// Conservation of angular momentum `I1 * omega1 = I2 * omega2` -> returns exact `omega2`.
pub fn angular_momentum_omega2(
    i1: &ExactRat,
    omega1: &ExactRat,
    i2: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    ensure_pos(i1, "I1 must be > 0")?;
    ensure_pos(i2, "I2 must be > 0")?;
    Ok(i1.mul(omega1, budget)?.div(i2, budget)?)
}

/// Faraday's law of induction (Maxwell-Faraday): `EMF = -N * dPhi_B / dt`.
pub fn faraday_emf(
    n_turns: i64,
    dflux_dt: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    if n_turns < 1 {
        return Err(PhysError::InvalidPhysicalDomain(String::from(
            "number of turns N must be >= 1",
        )));
    }
    Ok(ExactRat::from_i64(-n_turns).mul(dflux_dt, budget)?)
}

/// Young's double-slit fringe spacing (small-angle): `delta_y = lambda * L / d`.
pub fn double_slit_fringe_spacing(
    lambda: &ExactRat,
    screen_dist: &ExactRat,
    slit_sep: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    ensure_pos(lambda, "wavelength lambda must be > 0")?;
    ensure_pos(screen_dist, "screen distance L must be > 0")?;
    ensure_pos(slit_sep, "slit separation d must be > 0")?;
    Ok(lambda.mul(screen_dist, budget)?.div(slit_sep, budget)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotational_maxwell_and_optics_exact() {
        let mut b = Budget::default_native();
        let i_sph = moment_of_inertia(
            RigidBodyShape::SolidSphere,
            &ExactRat::from_i64(5),
            &ExactRat::from_i64(2),
            &mut b,
        )
        .unwrap();
        assert_eq!(i_sph, ExactRat::from_i64(8));

        let v2 = rolling_incline_speed_sq(
            RigidBodyShape::SolidSphere,
            &ExactRat::from_i64(7),
            &ExactRat::from_i64(10),
            &mut b,
        )
        .unwrap();
        assert_eq!(v2, ExactRat::from_i64(100));

        let w2 = angular_momentum_omega2(
            &ExactRat::from_i64(6),
            &ExactRat::from_i64(4),
            &ExactRat::from_i64(3),
            &mut b,
        )
        .unwrap();
        assert_eq!(w2, ExactRat::from_i64(8));

        let emf = faraday_emf(50, &ExactRat::from_i64(3), &mut b).unwrap();
        assert_eq!(emf, ExactRat::from_i64(-150));

        let dy = double_slit_fringe_spacing(
            &ExactRat::from_i64(6),
            &ExactRat::from_i64(2),
            &ExactRat::from_i64(3),
            &mut b,
        )
        .unwrap();
        assert_eq!(dy, ExactRat::from_i64(4));
        assert!(faraday_emf(0, &ExactRat::one(), &mut b).is_err());
    }
}
