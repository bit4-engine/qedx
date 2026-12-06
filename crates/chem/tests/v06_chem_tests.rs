use qedx_chem::{
    arrhenius_rate_ratio, clausius_clapeyron_p2, diprotic_weak_acid_ph, faraday_electrolysis,
    parse_smiles_formula, solve_ice_ab_to_cd,
};
use qedx_core::{Budget, ExactRat};

#[test]
fn ice_arrhenius_clausius_faraday_and_diprotic() {
    // ICE table: H2 + I2 <-> 2 HI (modeled as A + B <-> C + D with Kc=4, [A]0=[B]0=1, [C]0=[D]0=0)
    // x^2 / (1-x)^2 = 4 => x / (1-x) = 2 => x = 2/3
    let ice = solve_ice_ab_to_cd(1.0, 1.0, 0.0, 0.0, 4.0).unwrap();
    assert!((ice.x - (2.0 / 3.0)).abs() < 1e-9);
    let q_check = (ice.eq_c * ice.eq_d) / (ice.eq_a * ice.eq_b);
    assert!((q_check - 4.0).abs() < 1e-8);

    // Arrhenius: Ea = 50 kJ/mol, 300 K -> 310 K roughly ~1.91x faster
    let ratio = arrhenius_rate_ratio(50.0, 300.0, 310.0).unwrap();
    assert!((ratio - 1.908).abs() < 0.01);

    // Clausius-Clapeyron: water dH_vap = 40.66 kJ/mol from 373.15 K (1 atm) -> 353.15 K (~0.47 atm)
    let p2 = clausius_clapeyron_p2(1.0, 40.66, 373.15, 353.15).unwrap();
    assert!(p2 > 0.4 && p2 < 0.55);

    // Faraday: Cu2+ (n=2, M=63.546 g/mol), I=2 A for 964.8533 s -> Q = 1929.7066 C = 0.02 mol e- -> 0.01 mol Cu = 0.63546 g
    let far = faraday_electrolysis(2.0, 964.853_321_2, 2, 63.546).unwrap();
    assert!((far.moles_deposited - 0.01).abs() < 1e-6);
    assert!((far.mass_deposited_g - 0.63546).abs() < 1e-5);

    // Diprotic weak acid (e.g. carbonic H2CO3 0.10 M, Ka1=4.3e-7, Ka2=4.7e-11)
    let dip = diprotic_weak_acid_ph(0.10, 4.3e-7, 4.7e-11).unwrap();
    assert!((dip.ph - 3.68).abs() < 0.05);
    assert!((dip.a2_minus_m - 4.7e-11).abs() < 1e-12);
}

#[test]
fn organic_smiles_formula_mass_and_ihd() {
    let mut budget = Budget::default_native();

    let eth = parse_smiles_formula("CCO", &mut budget).unwrap();
    assert_eq!(eth.hill_formula, "C2H6O");
    assert_eq!(eth.ihd, ExactRat::from_i64(0));

    let ben = parse_smiles_formula("c1ccccc1", &mut budget).unwrap();
    assert_eq!(ben.hill_formula, "C6H6");
    assert_eq!(ben.ring_count, 1);
    assert_eq!(ben.ihd, ExactRat::from_i64(4));

    let acet = parse_smiles_formula("CC(=O)O", &mut budget).unwrap();
    assert_eq!(acet.hill_formula, "C2H4O2");
    assert_eq!(acet.ihd, ExactRat::from_i64(1));

    let acry = parse_smiles_formula("C=CC#N", &mut budget).unwrap();
    assert_eq!(acry.hill_formula, "C3H3N");
    assert_eq!(acry.ihd, ExactRat::from_i64(3));

    let asp = parse_smiles_formula("CC(=O)Oc1ccccc1C(=O)O", &mut budget).unwrap();
    assert_eq!(asp.hill_formula, "C9H8O4");
    assert_eq!(asp.ihd, ExactRat::from_i64(6));

    let caf = parse_smiles_formula("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", &mut budget).unwrap();
    assert_eq!(caf.hill_formula, "C8H10N4O2");
    assert_eq!(caf.ring_count, 2);
    assert_eq!(caf.ihd, ExactRat::from_i64(6));

    // Bracketed ion + pyrrole
    let amm = parse_smiles_formula("[NH4+]", &mut budget).unwrap();
    assert_eq!(amm.hill_formula, "H4N^+");
    assert_eq!(amm.charge, 1);

    let pyr = parse_smiles_formula("c1cc[nH]c1", &mut budget).unwrap();
    assert_eq!(pyr.hill_formula, "C4H5N");
    assert_eq!(pyr.ihd, ExactRat::from_i64(3));
}
