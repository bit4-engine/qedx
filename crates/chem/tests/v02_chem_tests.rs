use qedx_chem::{
    EquilibriumShift, HessStep, Spontaneity, buffer_ph, gibbs_free_energy, kinetics_conc,
    kinetics_half_life, molar_solubility_ksp, nernst_potential, ph_strong_acid, ph_strong_base,
    ph_weak_acid, predict_shift, solve_hess_law,
};
use qedx_core::{Budget, ExactRat};

#[test]
fn acid_base_buffers_and_ksp_solubility() {
    // 0.01 M HCl -> pH = 2.0
    let sa = ph_strong_acid(0.01).unwrap();
    assert!((sa.ph - 2.0).abs() < 1e-9);

    // 0.001 M NaOH -> pOH = 3.0, pH = 11.0
    let sb = ph_strong_base(0.001).unwrap();
    assert!((sb.ph - 11.0).abs() < 1e-9);

    // Weak acid exact quadratic: C = 0.1 M, Ka = 1.8e-5 -> [H+] ~ 1.3326e-3, pH ~ 2.875
    let wa = ph_weak_acid(0.1, 1.8e-5).unwrap();
    assert!((wa.ph - 2.875).abs() < 0.01);

    // Henderson-Hasselbalch: equal [HA] and [A-] -> pH == pKa
    let bph = buffer_ph(4.76, 0.2, 0.2).unwrap();
    assert!((bph - 4.76).abs() < 1e-9);

    // Ksp: CaF2 (m=1, n=2), Ksp = 3.2e-11 -> 4*s^3 = 3.2e-11 -> s = 2e-4 M
    let s = molar_solubility_ksp(3.2e-11, 1, 2).unwrap();
    assert!((s - 2.0e-4).abs() < 1e-8);

    assert_eq!(
        predict_shift(&ExactRat::Small(1, 2), &ExactRat::from_i32(2)).unwrap(),
        EquilibriumShift::Forward
    );
}

#[test]
fn hess_law_gibbs_nernst_and_kinetics() {
    let mut budget = Budget::default_native();

    // Hess's Law:
    //   C + O2 -> CO2        dH = -393.5 kJ
    //   CO + 1/2 O2 -> CO2   dH = -283.0 kJ
    // Target: C + 1/2 O2 -> CO  => multiplier [1, -1], dH = -110.5 kJ (-221/2)
    let basis = vec![
        HessStep {
            reaction: String::from("C + O2 -> CO2"),
            delta_h_kj: ExactRat::from_decimal_str("-393.5", &mut budget).unwrap(),
        },
        HessStep {
            reaction: String::from("CO + 1/2 O2 -> CO2"),
            delta_h_kj: ExactRat::from_decimal_str("-283.0", &mut budget).unwrap(),
        },
    ];
    let hess = solve_hess_law(&basis, "C + 1/2 O2 -> CO", &mut budget).unwrap();
    assert_eq!(hess.multipliers, vec![ExactRat::one(), ExactRat::from_i32(-1)]);
    assert_eq!(
        hess.target_delta_h_kj,
        ExactRat::from_decimal_str("-110.5", &mut budget).unwrap()
    );

    // Gibbs: dH = 100_000 J/mol, dS = 200 J/(mol*K) -> T* = 500 K; at T=600 K -> dG = -20_000 (Spontaneous)
    let g = gibbs_free_energy(
        &ExactRat::from_i32(100_000),
        &ExactRat::from_i32(200),
        &ExactRat::from_i32(600),
        &mut budget,
    )
    .unwrap();
    assert_eq!(g.delta_g_j_mol, ExactRat::from_i32(-20_000));
    assert_eq!(g.spontaneity, Spontaneity::Spontaneous);
    assert_eq!(g.crossover_temp_k, Some(ExactRat::from_i32(500)));

    // Nernst at Q = 1 -> E == E°
    let e_std = nernst_potential(1.10, 2, 1.0, 298.15).unwrap();
    assert!((e_std - 1.10).abs() < 1e-12);

    // First-order half-life & decay: after 1 half-life, [A] == c0 / 2
    let k = 0.05;
    let t_half = kinetics_half_life(1, 1.0, k).unwrap();
    let conc = kinetics_conc(1, 2.0, k, t_half).unwrap();
    assert!((conc - 1.0).abs() < 1e-9);
}
