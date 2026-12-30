#![no_std]
#![warn(clippy::all)]

//! Physics layer (`qedx-phys`, v0.1 + v0.2 + v0.3):
//! - Exact CODATA 2018/2019 constants (`constants`)
//! - Dimensional consistency proofs (`dim_proof`)
//! - Multi-Path `FormulaGraph` solver with physical domain pruning (`formula_graph`)
//! - Thermodynamics, waves, optics, fluids, and electromagnetism (`v02`)
//! - Symbolic RC/RLC and harmonic oscillator ODEs (`ode`)

extern crate alloc;

pub mod circuits_orbit_nuclear;
pub mod constants;
pub mod dim_proof;
pub mod formula_graph;
pub mod grad;
pub mod ode;
pub mod qft_gr;
pub mod rotational_maxwell;
pub mod v02;
pub mod v06;

pub use circuits_orbit_nuclear::{
    acoustic_doppler_freq, capacitor_parallel_shared_v, escape_velocity_sq_ratio,
    kepler_period_ratio_sq, kirchhoff_two_loop, lc_resonance_omega_sq, radioactive_remaining,
};
pub use constants::{
    PhysicalConstant, avogadro, boltzmann, elementary_charge, gas_constant, gravitational_const,
    planck, speed_of_light, standard_gravity,
};
pub use dim_proof::{DimProofResult, infer_dim, parse_dim_name, prove_dimensional_consistency};
pub use formula_graph::{LawId, PhysDerivation, PhysError, PhysStep, PhysVar, solve_physics};
pub use grad::{
    ComplexMat2, ComplexRat, StatMechResult, canonical_partition_discrete, euler_lagrange,
    infinite_well_energy_ratio, invariant_mass_sq, legendre_hamiltonian, matrix_anticommutator,
    matrix_commutator, minkowski_dot, poisson_bracket, qho_energy_level,
};
pub use ode::{
    RcCircuitSolution, RlcAnalysis, RlcDamping, ShoSolution, classify_rlc,
    solve_harmonic_oscillator, solve_rc_charging, solve_rc_discharging,
};
pub use qft_gr::{
    BosonOp, dirac_trace_2, dirac_trace_4, dirac_trace_6, dirac_trace_gamma5_4,
    dirac_trace_slashed_2, dirac_trace_slashed_4, fock_ladder_action,
    ising_1d_transfer_eigenvalues, mandelstam_missing_var, minkowski_dot_4, minkowski_eta,
    normal_order_boson_str, parse_boson_ops, schwarzschild_redshift_sq, wick_vev_boson,
};
pub use rotational_maxwell::{
    RigidBodyShape, angular_momentum_omega2, double_slit_fringe_spacing, faraday_emf,
    moment_of_inertia, rolling_incline_speed_sq,
};
pub use v02::{
    IdealGasQuery, SnellResult, ThinLensResult, buoyant_force, capacitor_energy, carnot_efficiency,
    coulomb_force, heat_transfer, hydrostatic_pressure, solve_ideal_gas, solve_snell,
    solve_thin_lens, wave_speed,
};
pub use v06::{
    BohrTransition, C_LIGHT_MS, E_CHARGE_C, H_PLANCK_JS, PhotoelectricResult, ProjectileResult,
    RYDBERG_EV, RelativityResult, RotationResult, Vec3Rat, bohr_hydrogen_transition,
    capacitors_parallel, capacitors_series, de_broglie_wavelength, length_contraction,
    lorentz_force, lorentz_gamma, photoelectric_max_ke_ev, relativistic_kinematics,
    resistors_parallel, resistors_series, solve_projectile, solve_rotation_const_alpha,
    time_dilation,
};
