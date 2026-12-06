use qedx_core::{Budget, ExactRat, ExprArena, ExprNode};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_phys::{
    LawId, PhysError, PhysVar, avogadro, boltzmann, gas_constant, parse_dim_name,
    prove_dimensional_consistency, solve_physics,
};
use qedx_units::{DimVec, UnitError, lookup_unit};

#[test]
fn codata_exact_gas_constant_identity() {
    let mut budget = Budget::default_native();
    let na = avogadro(&mut budget).unwrap();
    let kb = boltzmann(&mut budget).unwrap();
    let r = gas_constant(&mut budget).unwrap();
    assert_eq!(na.value.mul(&kb.value, &mut budget).unwrap(), r.value);
    assert_eq!(r.unit.dim, DimVec([1, 2, -2, 0, -1, -1, 0]));
}

#[test]
fn dimensional_consistency_proofs_and_refutations() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    let dims = vec![
        ("F".to_string(), parse_dim_name("force").unwrap()),
        ("m".to_string(), parse_dim_name("mass").unwrap()),
        ("a".to_string(), parse_dim_name("accel").unwrap()),
        ("v".to_string(), parse_dim_name("velocity").unwrap()),
        ("E".to_string(), parse_dim_name("energy").unwrap()),
        ("T".to_string(), parse_dim_name("time").unwrap()),
        ("L".to_string(), parse_dim_name("length").unwrap()),
        ("g".to_string(), parse_dim_name("gravity").unwrap()),
    ];

    let f_ma = parse_expr("F = m * a", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    assert!(prove_dimensional_consistency(&arena, f_ma, &dims).valid);

    let ke = parse_expr("E = (1/2) * m * v^2", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    assert!(prove_dimensional_consistency(&arena, ke, &dims).valid);

    let pend = parse_expr("T = 2 * pi * sqrt(L / g)", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    assert!(prove_dimensional_consistency(&arena, pend, &dims).valid);

    let bad = parse_expr("F = m * v", ParseMode::Strict, &mut arena, &mut budget).unwrap();
    let bad_res = prove_dimensional_consistency(&arena, bad, &dims);
    assert!(!bad_res.valid);
    assert!(bad_res.reason.unwrap().contains("dimensional mismatch"));
}

#[test]
fn multi_path_physics_solver_domain_pruning_and_circuits() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    let kg = lookup_unit("kg", &mut budget).unwrap();
    let newton = lookup_unit("N", &mut budget).unwrap();
    let meter = lookup_unit("m", &mut budget).unwrap();
    let m_s = lookup_unit("m/s", &mut budget).unwrap();

    // Multi-path: m=2 kg, F=10 N, dx=10 m, v0=0 m/s -> v = 10 m/s via both kinematics and work-energy
    let paths = solve_physics(
        &mut arena,
        &[
            (PhysVar::M, ExactRat::from_i32(2), kg.clone()),
            (PhysVar::F, ExactRat::from_i32(10), newton.clone()),
            (PhysVar::Dx, ExactRat::from_i32(10), meter.clone()),
            (PhysVar::V0, ExactRat::zero(), m_s.clone()),
        ],
        PhysVar::V,
        4,
        &mut budget,
    )
    .unwrap();

    assert!(paths.len() >= 2);
    for p in &paths {
        assert_eq!(format_expr(&arena, p.final_expr, FormatKind::Plain), "10");
        assert_eq!(p.si_unit.dim, DimVec::VELOCITY);
    }
    let has_torricelli = paths.iter().any(|p| p.steps.iter().any(|s| s.law == LawId::KinematicsTorricelli));
    let has_work_energy = paths.iter().any(|p| p.steps.iter().any(|s| s.law == LawId::WorkEnergyTheorem));
    assert!(has_torricelli && has_work_energy);

    // Quadratic kinematics pruning: dx = 10 m, v0 = 3 m/s, a = 4 m/s^2 -> 2*t^2 + 3*t - 10 = 0
    // Roots: t = -3.5 (pruned!) and t = 2 (Wait: (t-2)(2t+5)=0 -> t=2 and t=-5/2!)
    let sec_unit = lookup_unit("m/s^2", &mut budget).unwrap();
    let t_paths = solve_physics(
        &mut arena,
        &[
            (PhysVar::Dx, ExactRat::from_i32(14), meter.clone()),
            (PhysVar::V0, ExactRat::from_i32(3), m_s),
            (PhysVar::A, ExactRat::from_i32(4), sec_unit),
        ],
        PhysVar::T,
        2,
        &mut budget,
    )
    .unwrap();
    // 2*t^2 + 3*t - 14 = (2t + 7)(t - 2) = 0 -> t = 2 s, negative root -7/2 pruned!
    assert_eq!(t_paths[0].final_expr, arena.int(2, &mut budget).unwrap());
    assert!(t_paths[0].pruned_notes.iter().any(|n| n.contains("pruned")));

    // DC circuits: V = 12 V, R = 4 Ohm -> P = 36 W
    let volt = lookup_unit("V", &mut budget).unwrap();
    let ohm = lookup_unit("Ohm", &mut budget).unwrap();
    let p_paths = solve_physics(
        &mut arena,
        &[
            (PhysVar::Volt, ExactRat::from_i32(12), volt),
            (PhysVar::Res, ExactRat::from_i32(4), ohm),
        ],
        PhysVar::Power,
        2,
        &mut budget,
    )
    .unwrap();
    assert_eq!(
        arena.node(p_paths[0].final_expr),
        &ExprNode::Rat(ExactRat::from_i32(36))
    );

    // Unit mismatch must fail cleanly
    let sec = lookup_unit("s", &mut budget).unwrap();
    let err = solve_physics(
        &mut arena,
        &[(PhysVar::M, ExactRat::from_i32(2), sec)],
        PhysVar::V,
        1,
        &mut budget,
    )
    .unwrap_err();
    assert!(matches!(err, PhysError::Unit(UnitError::Mismatch { .. })));
}
