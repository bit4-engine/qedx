use qedx_core::{Budget, ExactRat};
use qedx_phys::{
    C_LIGHT_MS, Vec3Rat, bohr_hydrogen_transition, capacitors_series, de_broglie_wavelength,
    length_contraction, lorentz_force, lorentz_gamma, photoelectric_max_ke_ev,
    relativistic_kinematics, resistors_parallel, resistors_series, solve_projectile,
    solve_rotation_const_alpha, time_dilation,
};

#[test]
fn vector_lorentz_rotation_projectile_and_circuits() {
    let mut budget = Budget::default_native();

    // Lorentz force F = q * (E + v x B)
    let q = ExactRat::from_i64(2);
    let e = Vec3Rat::from_i64(1, 0, -2);
    let v = Vec3Rat::from_i64(3, 4, 0);
    let b = Vec3Rat::from_i64(0, 0, 5);
    // v x B = (20, -15, 0) => E + v x B = (21, -15, -2) => 2* = (42, -30, -4)
    let f = lorentz_force(&q, &e, &v, &b, &mut budget).unwrap();
    assert_eq!(f, Vec3Rat::from_i64(42, -30, -4));

    // Projectile at 45 deg
    let proj = solve_projectile(20.0, 45.0, 10.0).unwrap();
    assert!((proj.range_m - 40.0).abs() < 1e-9);
    assert!((proj.max_height_m - 10.0).abs() < 1e-9);

    // Rotation tau = 12 N*m, I = 4 kg*m^2 -> alpha = 3 rad/s^2, t = 2 s, omega0 = 1 -> omega = 7
    let rot = solve_rotation_const_alpha(
        &ExactRat::from_i64(4),
        &ExactRat::from_i64(12),
        &ExactRat::from_i64(1),
        &ExactRat::from_i64(2),
        &mut budget,
    )
    .unwrap();
    assert_eq!(rot.alpha, ExactRat::from_i64(3));
    assert_eq!(rot.omega, ExactRat::from_i64(7));
    assert_eq!(rot.delta_theta, ExactRat::from_i64(8));
    assert_eq!(rot.ke_rot_j, ExactRat::from_i64(98));
    assert_eq!(rot.angular_momentum, ExactRat::from_i64(28));

    // Circuits
    let r_par = resistors_parallel(&[ExactRat::from_i64(6), ExactRat::from_i64(3)], &mut budget).unwrap();
    assert_eq!(r_par, ExactRat::from_i64(2));
    let r_ser = resistors_series(&[ExactRat::from_i64(4), ExactRat::from_i64(7)], &mut budget).unwrap();
    assert_eq!(r_ser, ExactRat::from_i64(11));
    let c_ser = capacitors_series(&[ExactRat::from_i64(10), ExactRat::from_i64(10)], &mut budget).unwrap();
    assert_eq!(c_ser, ExactRat::from_i64(5));
}

#[test]
fn special_relativity_and_quantum_relations() {
    // beta = 0.6 -> gamma = 1.25 exactly!
    let g = lorentz_gamma(0.6).unwrap();
    assert!((g - 1.25).abs() < 1e-12);

    let rel = relativistic_kinematics(2.0, 0.6).unwrap();
    // E^2 = (p*c)^2 + (m*c^2)^2 invariant check
    let lhs = rel.total_energy_j * rel.total_energy_j;
    let pc = rel.momentum_kg_ms * C_LIGHT_MS;
    let rhs = pc * pc + rel.rest_energy_j * rel.rest_energy_j;
    assert!((lhs - rhs).abs() / lhs < 1e-12);

    assert!((time_dilation(4.0, 0.6).unwrap() - 5.0).abs() < 1e-12);
    assert!((length_contraction(10.0, 0.6).unwrap() - 8.0).abs() < 1e-12);

    // Electron de Broglie wavelength at v = 1e6 m/s
    let lam = de_broglie_wavelength(9.109_383_701_5e-31, 1.0e6).unwrap();
    assert!((lam - 7.274e-10).abs() < 5e-12);

    // Bohr Balmer-alpha n=3 -> n=2 (~656.11 nm)
    let balmer = bohr_hydrogen_transition(3, 2).unwrap();
    assert!(balmer.is_emission);
    assert!((balmer.delta_e_ev - 1.8896796).abs() < 1e-5);
    assert!((balmer.wavelength_nm - 656.11).abs() < 0.2);

    // Photoelectric effect: 250 nm (~4.96 eV) on gold (phi=5.1 eV -> not ejected) vs potassium (2.3 eV -> ejected)
    let no_ej = photoelectric_max_ke_ev(250.0, 5.1).unwrap();
    assert!(!no_ej.ejected);
    let ej = photoelectric_max_ke_ev(250.0, 2.3).unwrap();
    assert!(ej.ejected);
    assert!((ej.photon_energy_ev - 4.95936).abs() < 1e-3);
}
