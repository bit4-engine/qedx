use qedx_core::{Budget, ExactInt, ExactRat};
use qedx_units::{DimVec, UnitError, convert_rat, lookup_unit, unit_div, unit_mul, unit_pow};

#[test]
fn exact_speed_and_temperature_conversions() {
    let mut budget = Budget::default_native();

    let km_h = lookup_unit("km/h", &mut budget).unwrap();
    let m_s = lookup_unit("m/s", &mut budget).unwrap();
    let seventy_two = ExactRat::from_i32(72);
    assert_eq!(
        convert_rat(&seventy_two, &km_h, &m_s, &mut budget).unwrap(),
        ExactRat::from_i32(20)
    );

    let celsius = lookup_unit("C", &mut budget).unwrap();
    let kelvin = lookup_unit("K", &mut budget).unwrap();
    let fahrenheit = lookup_unit("F", &mut budget).unwrap();

    // 0 C == 5463/20 K (273.15 K)
    let zero_c = ExactRat::zero();
    let zero_k = convert_rat(&zero_c, &celsius, &kelvin, &mut budget).unwrap();
    let expected_k = ExactRat::new(ExactInt::from_i64(5463), ExactInt::from_i64(20), &mut budget).unwrap();
    assert_eq!(zero_k, expected_k);

    // 100 C == 212 F
    let hundred_c = ExactRat::from_i32(100);
    let boiling_f = convert_rat(&hundred_c, &celsius, &fahrenheit, &mut budget).unwrap();
    assert_eq!(boiling_f, ExactRat::from_i32(212));
}

#[test]
fn derived_si_dimensions_and_mismatch_errors() {
    let mut budget = Budget::default_native();

    let joule = lookup_unit("J", &mut budget).unwrap();
    let newton = lookup_unit("N", &mut budget).unwrap();
    let meter = lookup_unit("m", &mut budget).unwrap();
    let kg = lookup_unit("kg", &mut budget).unwrap();
    let sec = lookup_unit("s", &mut budget).unwrap();

    let n_m = unit_mul(&newton, &meter, &mut budget).unwrap();
    assert_eq!(joule.dim, n_m.dim);
    assert_eq!(joule.dim, DimVec::ENERGY);

    let m2 = unit_pow(&meter, 2, &mut budget).unwrap();
    let s2 = unit_pow(&sec, 2, &mut budget).unwrap();
    let kg_m2 = unit_mul(&kg, &m2, &mut budget).unwrap();
    let kg_m2_s2 = unit_div(&kg_m2, &s2, &mut budget).unwrap();
    assert_eq!(joule.dim, kg_m2_s2.dim);
    assert_eq!(
        convert_rat(&ExactRat::one(), &joule, &kg_m2_s2, &mut budget).unwrap(),
        ExactRat::one()
    );

    // Dimension mismatch: m -> s
    let err = convert_rat(&ExactRat::one(), &meter, &sec, &mut budget).unwrap_err();
    assert_eq!(
        err,
        UnitError::Mismatch {
            expected: DimVec::TIME,
            found: DimVec::LENGTH,
        }
    );

    // Affine unit arithmetic forbidden: C * m
    let c_unit = lookup_unit("°C", &mut budget).unwrap();
    let affine_err = unit_mul(&c_unit, &meter, &mut budget).unwrap_err();
    assert!(matches!(affine_err, UnitError::AffineUnitArithmetic(_)));
}

#[test]
fn gate_g1_parenthesized_compound_units_and_missing_si_prefixes() {
    let mut budget = Budget::default_native();

    // Nested parenthesized compound unit: (J/mol)/K == J/(mol*K)
    let parens = lookup_unit("(J/mol)/K", &mut budget).unwrap();
    let flat = lookup_unit("J/(mol*K)", &mut budget).unwrap();
    assert_eq!(parens.dim, flat.dim);
    assert_eq!(
        convert_rat(&ExactRat::one(), &parens, &flat, &mut budget).unwrap(),
        ExactRat::one()
    );

    // Kilotonne (prefix + tonne "t") -> 1e6 kg
    let kt = lookup_unit("kt", &mut budget).unwrap();
    let kg = lookup_unit("kg", &mut budget).unwrap();
    assert_eq!(
        convert_rat(&ExactRat::one(), &kt, &kg, &mut budget).unwrap(),
        ExactRat::from_i64(1_000_000)
    );

    // Missing SI prefixes: fg, ps, dam, hm, TW
    let g = lookup_unit("g", &mut budget).unwrap();
    let fg = lookup_unit("fg", &mut budget).unwrap();
    assert_eq!(
        convert_rat(&ExactRat::from_i64(1_000_000_000_000_000), &fg, &g, &mut budget).unwrap(),
        ExactRat::one()
    );

    let s = lookup_unit("s", &mut budget).unwrap();
    let ps = lookup_unit("ps", &mut budget).unwrap();
    assert_eq!(
        convert_rat(&ExactRat::from_i64(1_000_000_000_000), &ps, &s, &mut budget).unwrap(),
        ExactRat::one()
    );

    let m = lookup_unit("m", &mut budget).unwrap();
    let dam = lookup_unit("dam", &mut budget).unwrap();
    let hm = lookup_unit("hm", &mut budget).unwrap();
    assert_eq!(
        convert_rat(&ExactRat::one(), &dam, &m, &mut budget).unwrap(),
        ExactRat::from_i32(10)
    );
    assert_eq!(
        convert_rat(&ExactRat::one(), &hm, &m, &mut budget).unwrap(),
        ExactRat::from_i32(100)
    );

    let w = lookup_unit("W", &mut budget).unwrap();
    let tw = lookup_unit("TW", &mut budget).unwrap();
    assert_eq!(
        convert_rat(&ExactRat::one(), &tw, &w, &mut budget).unwrap(),
        ExactRat::from_i64(1_000_000_000_000)
    );
}
