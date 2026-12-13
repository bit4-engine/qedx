use qedx_core::{Budget, ExactRat};
use qedx_phys::{
    IdealGasQuery, buoyant_force, capacitor_energy, carnot_efficiency, coulomb_force,
    hydrostatic_pressure, solve_ideal_gas, solve_snell, solve_thin_lens, wave_speed,
};
use qedx_units::{DimVec, lookup_unit};

#[test]
fn thermodynamics_ideal_gas_and_carnot() {
    let mut budget = Budget::default_native();

    // P = 1 atm, V = 22.4 L, n = 1 mol -> solve T in K
    let atm = lookup_unit("atm", &mut budget).unwrap();
    let liter = lookup_unit("L", &mut budget).unwrap();
    let mol = lookup_unit("mol", &mut budget).unwrap();
    let q = IdealGasQuery {
        p: Some((ExactRat::one(), atm)),
        v: Some((ExactRat::from_decimal_str("22.4", &mut budget).unwrap(), liter)),
        n: Some((ExactRat::one(), mol)),
        t: None,
    };
    let (t_val, t_unit) = solve_ideal_gas(&q, &mut budget).unwrap();
    assert_eq!(t_unit.dim, DimVec::TEMP);
    let tf = t_val.to_f64_approx();
    assert!((tf - 273.0).abs() < 0.3, "expected ~273 K, got {tf}");

    // Carnot efficiency between 27 °C (300.15 K) -> exact test with 300 K and 600 K = 1/2
    let k = lookup_unit("K", &mut budget).unwrap();
    let eta = carnot_efficiency(
        &ExactRat::from_i32(300),
        &k,
        &ExactRat::from_i32(600),
        &k,
        &mut budget,
    )
    .unwrap();
    assert_eq!(eta, ExactRat::Small(1, 2));
}

#[test]
fn waves_optics_fluids_and_electromagnetism() {
    let mut budget = Budget::default_native();

    // Wave speed: f = 440 Hz, lambda = 3/4 m -> v = 330 m/s
    let v = wave_speed(
        &ExactRat::from_i32(440),
        &ExactRat::Small(3, 4),
        &mut budget,
    )
    .unwrap();
    assert_eq!(v, ExactRat::from_i32(330));

    // Thin lens: f = 10, d_o = 15 -> d_i = 30, M = -2, real
    let lens = solve_thin_lens(&ExactRat::from_i32(10), &ExactRat::from_i32(15), &mut budget).unwrap();
    assert_eq!(lens.image_dist, ExactRat::from_i32(30));
    assert_eq!(lens.magnification, ExactRat::from_i32(-2));
    assert!(lens.is_real);

    // Snell's Law + TIR (glass n1=1.5 to air n2=1.0 at sin(theta1) = 0.8 -> TIR!)
    let n1 = ExactRat::Small(3, 2);
    let n2 = ExactRat::one();
    let tir = solve_snell(&n1, 0.8, &n2).unwrap();
    assert!(tir.total_internal_reflection);
    let refr = solve_snell(&n2, 0.6, &n1).unwrap();
    assert!(!refr.total_internal_reflection);
    assert!((refr.sin_theta2 - 0.4).abs() < 1e-12);

    // Hydrostatics & buoyancy & capacitor energy
    let p = hydrostatic_pressure(
        &ExactRat::from_i32(100_000),
        &ExactRat::from_i32(1000),
        &ExactRat::from_i32(10),
        &ExactRat::from_i32(5),
        &mut budget,
    )
    .unwrap();
    assert_eq!(p, ExactRat::from_i32(150_000));

    let fb = buoyant_force(
        &ExactRat::from_i32(1000),
        &ExactRat::Small(1, 10),
        &ExactRat::from_i32(10),
        &mut budget,
    )
    .unwrap();
    assert_eq!(fb, ExactRat::from_i32(1000));

    let u_cap = capacitor_energy(
        &ExactRat::Small(1, 100),
        &ExactRat::from_i32(10),
        &mut budget,
    )
    .unwrap();
    assert_eq!(u_cap, ExactRat::Small(1, 2));

    let f_coul = coulomb_force(
        &ExactRat::from_i32(1),
        &ExactRat::from_i32(1),
        &ExactRat::from_i32(1),
        &mut budget,
    )
    .unwrap();
    assert!((f_coul.to_f64_approx() - 8.9875517923e9).abs() < 1.0);
}

#[test]
fn gate_g1_formula_graph_propagates_through_irrational_speed() {
    use qedx_core::{ExprArena, eval_expr_f64};
    use qedx_phys::{PhysVar, solve_physics};

    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let j = lookup_unit("J", &mut budget).unwrap();
    let kg = lookup_unit("kg", &mut budget).unwrap();

    // K = 10 J, m = 3 kg -> v = sqrt(20/3) -> p = m*v = sqrt(60) ~ 7.7459666924
    let derivations = solve_physics(
        &mut arena,
        &[
            (PhysVar::K, ExactRat::from_i32(10), j),
            (PhysVar::M, ExactRat::from_i32(3), kg),
        ],
        PhysVar::Momentum,
        3,
        &mut budget,
    )
    .unwrap();
    assert!(!derivations.is_empty());
    let val = eval_expr_f64(&arena, derivations[0].final_expr, &[]).unwrap();
    let expected = 60.0_f64.sqrt();
    assert!((val - expected).abs() < 1e-12, "got {val}, expected {expected}");
    assert_eq!(derivations[0].si_unit.dim, DimVec::MOMENTUM);
}
