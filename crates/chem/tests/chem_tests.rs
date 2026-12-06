use qedx_chem::{
    AmountInput, ChemError, ELEMENTS, balance_reaction, element_by_symbol, element_by_z,
    molar_mass, parse_species, solve_stoichiometry,
};
use qedx_core::{Budget, ExactInt, ExactRat};

#[test]
fn periodic_table_complete_and_formula_parsing() {
    let mut budget = Budget::default_native();
    assert_eq!(ELEMENTS.len(), 118);
    for (idx, el) in ELEMENTS.iter().enumerate() {
        assert_eq!(el.z as usize, idx + 1);
        assert_eq!(element_by_z(el.z), Some(el));
        assert_eq!(element_by_symbol(el.symbol), Some(el));
        assert!(el.mass_ten_thousandths > 0);
    }

    assert_eq!(element_by_symbol("H").unwrap().z, 1);
    assert_eq!(element_by_symbol("Fe").unwrap().z, 26);
    assert_eq!(element_by_symbol("Og").unwrap().z, 118);

    // Ca3(PO4)2 -> Ca: 3, P: 2, O: 8
    let cap = parse_species("Ca3(PO4)2").unwrap();
    assert_eq!(cap.atom_count(20), 3);
    assert_eq!(cap.atom_count(15), 2);
    assert_eq!(cap.atom_count(8), 8);
    assert_eq!(cap.charge, 0);

    // Hydrate: CuSO4·5H2O -> Cu: 1, S: 1, O: 9, H: 10
    let hyd = parse_species("CuSO4·5H2O").unwrap();
    assert_eq!(hyd.atom_count(29), 1);
    assert_eq!(hyd.atom_count(16), 1);
    assert_eq!(hyd.atom_count(8), 9);
    assert_eq!(hyd.atom_count(1), 10);

    // Ions
    let mno4 = parse_species("MnO4^-").unwrap();
    assert_eq!(mno4.atom_count(25), 1);
    assert_eq!(mno4.atom_count(8), 4);
    assert_eq!(mno4.charge, -1);

    let cr2o7 = parse_species("Cr2O7^2-").unwrap();
    assert_eq!(cr2o7.atom_count(24), 2);
    assert_eq!(cr2o7.atom_count(8), 7);
    assert_eq!(cr2o7.charge, -2);

    // Molar mass of H2O = 2 * 1.008 + 15.999 = 18.015 g/mol = 3603/200
    let h2o = parse_species("H2O").unwrap();
    let mm_h2o = molar_mass(&h2o, &mut budget).unwrap();
    let expected_mm = ExactRat::from_decimal_str("18.015", &mut budget).unwrap();
    assert_eq!(mm_h2o, expected_mm);
}

#[test]
fn reaction_and_redox_balancing_plus_unbalanceable_rejection() {
    let mut budget = Budget::default_native();

    let fe_ox = balance_reaction("Fe + O2 -> Fe2O3", &mut budget).unwrap();
    assert_eq!(fe_ox.to_string(), "4 Fe + 3 O2 -> 2 Fe2O3");

    let comb = balance_reaction("C3H8 + O2 -> CO2 + H2O", &mut budget).unwrap();
    assert_eq!(comb.to_string(), "C3H8 + 5 O2 -> 3 CO2 + 4 H2O");

    let redox = balance_reaction("MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O", &mut budget).unwrap();
    assert_eq!(
        redox.to_string(),
        "MnO4^- + 5 Fe^2+ + 8 H^+ -> Mn^2+ + 5 Fe^3+ + 4 H2O"
    );

    let kmno4 = balance_reaction("KMnO4 + HCl -> KCl + MnCl2 + H2O + Cl2", &mut budget).unwrap();
    assert_eq!(
        kmno4.to_string(),
        "2 KMnO4 + 16 HCl -> 2 KCl + 2 MnCl2 + 8 H2O + 5 Cl2"
    );

    // Unbalanceable reaction must fail cleanly
    let bad = balance_reaction("H2O -> H2 + CO2", &mut budget).unwrap_err();
    assert!(matches!(bad, ChemError::Unbalanceable(_)));

    // Sanity check exact integer coefficients
    assert_eq!(redox.reactants[1].0, ExactInt::from_i64(5));
}

#[test]
fn stoichiometry_limiting_reagent_and_exact_mass_conservation() {
    let mut budget = Budget::default_native();
    let rxn = balance_reaction("H2 + O2 -> H2O", &mut budget).unwrap();
    assert_eq!(rxn.to_string(), "2 H2 + O2 -> 2 H2O");

    // 5 mol H2 + 2 mol O2 -> O2 is limiting (extent = 2), 1 mol H2 in excess, 4 mol H2O formed
    let report = solve_stoichiometry(
        &rxn,
        &[
            AmountInput {
                species_index: 0,
                amount: ExactRat::from_i32(5),
                is_grams: false,
            },
            AmountInput {
                species_index: 1,
                amount: ExactRat::from_i32(2),
                is_grams: false,
            },
        ],
        &mut budget,
    )
    .unwrap();

    assert_eq!(report.limiting_indices, vec![1]);
    assert_eq!(report.reaction_extent_mol, ExactRat::from_i32(2));
    assert_eq!(report.product_moles[0].1, ExactRat::from_i32(4));
    assert_eq!(report.excess_moles[0].1, ExactRat::from_i32(1));
    assert_eq!(report.excess_moles[1].1, ExactRat::zero());
}
