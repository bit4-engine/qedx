use qedx_core::{Budget, ExactInt, ExactRat};

use crate::formula::ChemError;

/// Standard electrochemical cell potential `E0_cell = E0_cathode - E0_anode`
/// and spontaneity verdict (`E0_cell > 0`).
pub fn standard_cell_potential(
    e_cathode: &ExactRat,
    e_anode: &ExactRat,
    budget: &mut Budget,
) -> Result<(ExactRat, bool), ChemError> {
    let e_cell = e_cathode.sub(e_anode, budget)?;
    let spontaneous = !e_cell.is_neg() && !e_cell.is_zero();
    Ok((e_cell, spontaneous))
}

/// Exact standard Gibbs free energy change from cell potential (in kJ/mol):
/// `Delta G0 = -n * (96485 / 1000) * E0_cell`.
pub fn gibbs_from_cell_kj(
    n_e: i64,
    e_cell: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, ChemError> {
    if n_e <= 0 {
        return Err(ChemError::InvalidStoichiometry("electron count n must be > 0"));
    }
    let faraday_kj = ExactRat::new(ExactInt::from_i64(96485), ExactInt::from_i64(1000), budget)?;
    ExactRat::from_i64(-n_e)
        .mul(&faraday_kj, budget)?
        .mul(e_cell, budget)
        .map_err(ChemError::from)
}

/// Exact octahedral Crystal Field Stabilization Energy (in `Dq`) and unpaired electron count
/// for `d^0..d^10` in weak-field (high-spin) or strong-field (low-spin) ligands.
/// Each `t2g` electron contributes `-4 Dq`; each `eg` electron contributes `+6 Dq`.
pub fn octahedral_cfse_dq(
    d_electrons: u8,
    strong_field: bool,
    budget: &mut Budget,
) -> Result<(ExactRat, u8), ChemError> {
    if d_electrons > 10 {
        return Err(ChemError::InvalidStoichiometry("d electron count must be in 0..=10"));
    }
    let (t2g, eg, unpaired): (i64, i64, u8) = if strong_field {
        match d_electrons {
            0 => (0, 0, 0),
            1 => (1, 0, 1),
            2 => (2, 0, 2),
            3 => (3, 0, 3),
            4 => (4, 0, 2),
            5 => (5, 0, 1),
            6 => (6, 0, 0),
            7 => (6, 1, 1),
            8 => (6, 2, 2),
            9 => (6, 3, 1),
            _ => (6, 4, 0),
        }
    } else {
        match d_electrons {
            0 => (0, 0, 0),
            1 => (1, 0, 1),
            2 => (2, 0, 2),
            3 => (3, 0, 3),
            4 => (3, 1, 4),
            5 => (3, 2, 5),
            6 => (4, 2, 4),
            7 => (5, 2, 3),
            8 => (6, 2, 2),
            9 => (6, 3, 1),
            _ => (6, 4, 0),
        }
    };
    let cfse = ExactRat::from_i64(-4)
        .mul(&ExactRat::from_i64(t2g), budget)?
        .add(&ExactRat::from_i64(6).mul(&ExactRat::from_i64(eg), budget)?, budget)?;
    Ok((cfse, unpaired))
}

/// Huckel `4n + 2` aromaticity classification.
pub fn huckel_aromaticity(pi_electrons: u32, cyclic_planar_conjugated: bool) -> &'static str {
    if !cyclic_planar_conjugated || pi_electrons == 0 {
        return "nonaromatic";
    }
    if pi_electrons >= 2 && (pi_electrons - 2).is_multiple_of(4) {
        "aromatic"
    } else if pi_electrons >= 4 && pi_electrons.is_multiple_of(4) {
        "antiaromatic"
    } else {
        "nonaromatic"
    }
}

/// Formal charge `V - N - B/2` (requires non-negative even bonding electrons `B`).
pub fn formal_charge(valence_e: i64, nonbonding_e: i64, bonding_e: i64) -> Result<i64, ChemError> {
    if valence_e < 0 || nonbonding_e < 0 || bonding_e < 0 || bonding_e % 2 != 0 {
        return Err(ChemError::InvalidStoichiometry(
            "electron counts must be non-negative and bonding_e must be even",
        ));
    }
    Ok(valence_e - nonbonding_e - bonding_e / 2)
}

/// Regioselectivity classifier for electrophilic/radical alkene addition.
pub fn alkene_addition_regio(reagent: &str) -> Result<&'static str, ChemError> {
    match reagent.trim().to_ascii_lowercase().as_str() {
        "hbr" | "hcl" | "hi" | "h2o_h+" | "h2o_hgoac2" => Ok("Markovnikov"),
        "hbr_roor" | "bh3_h2o2" => Ok("anti-Markovnikov"),
        _ => Err(ChemError::InvalidStoichiometry(
            "unknown alkene addition reagent",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn electro_cfse_aromaticity_formal_and_regio() {
        let mut b = Budget::default_native();
        let e_cu = ExactRat::new(ExactInt::from_i64(34), ExactInt::from_i64(100), &mut b).unwrap();
        let e_zn = ExactRat::new(ExactInt::from_i64(-76), ExactInt::from_i64(100), &mut b).unwrap();
        let (ecell, spont) = standard_cell_potential(&e_cu, &e_zn, &mut b).unwrap();
        assert_eq!(ecell.to_string(), "11/10");
        assert!(spont);
        let dg = gibbs_from_cell_kj(2, &ecell, &mut b).unwrap();
        assert_eq!(dg.to_string(), "-212267/1000");

        let (cfse_s, u_s) = octahedral_cfse_dq(6, true, &mut b).unwrap();
        assert_eq!(cfse_s, ExactRat::from_i64(-24));
        assert_eq!(u_s, 0);
        let (cfse_w, u_w) = octahedral_cfse_dq(6, false, &mut b).unwrap();
        assert_eq!(cfse_w, ExactRat::from_i64(-4));
        assert_eq!(u_w, 4);

        assert_eq!(huckel_aromaticity(6, true), "aromatic");
        assert_eq!(huckel_aromaticity(4, true), "antiaromatic");
        assert_eq!(huckel_aromaticity(6, false), "nonaromatic");
        assert_eq!(formal_charge(5, 0, 8).unwrap(), 1);
        assert!(formal_charge(4, 0, 3).is_err());
        assert_eq!(alkene_addition_regio("HBr").unwrap(), "Markovnikov");
        assert_eq!(alkene_addition_regio("HBr_ROOR").unwrap(), "anti-Markovnikov");
    }
}
