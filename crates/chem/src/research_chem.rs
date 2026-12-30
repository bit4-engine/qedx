use qedx_core::{Budget, ExactRat};

use crate::formula::ChemError;

/// Organometallic electron-counting report using the neutral-ligand convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrganometReport {
    pub valence_electrons: i64,
    pub oxidation_state: i64,
    pub d_electrons: i64,
    pub status: &'static str,
}

/// Counts valence electrons, formal oxidation state, and `d^n` configuration for a
/// mononuclear transition-metal complex with `X`-type (1e-), `L`-type (2e-), and `eta^5-Cp` (5e-) ligands.
pub fn organometallic_electron_count(
    metal_group: u8,
    charge: i8,
    x_ligands: u8,
    l_ligands: u8,
    eta5_cp: u8,
) -> Result<OrganometReport, ChemError> {
    organometallic_electron_count_ext(metal_group, charge, x_ligands, l_ligands, 0, eta5_cp, 0, 0)
}

/// Extended organometallic electron counting supporting `eta^3-allyl` (LX, 3e-, OS +1),
/// `eta^5-Cp` (L2X, 5e-, OS +1), `eta^6-arene` (L3, 6e-, OS 0), and metal-metal bonds (+1e-, OS 0).
#[allow(clippy::too_many_arguments)]
pub fn organometallic_electron_count_ext(
    metal_group: u8,
    charge: i8,
    x_ligands: u8,
    l_ligands: u8,
    eta3_allyl: u8,
    eta5_cp: u8,
    eta6_arene: u8,
    m_m_bonds: u8,
) -> Result<OrganometReport, ChemError> {
    if !(3..=12).contains(&metal_group) {
        return Err(ChemError::InvalidStoichiometry(
            "transition-metal group must be in 3..=12",
        ));
    }
    let grp = i64::from(metal_group);
    let q = i64::from(charge);
    let x = i64::from(x_ligands);
    let l = i64::from(l_ligands);
    let allyl = i64::from(eta3_allyl);
    let cp = i64::from(eta5_cp);
    let arene = i64::from(eta6_arene);
    let mm = i64::from(m_m_bonds);

    let oxidation_state = q + x + allyl + cp;
    let d_electrons = grp - oxidation_state;
    if d_electrons < 0 {
        return Err(ChemError::InvalidStoichiometry(
            "formal oxidation state exceeds metal group valence electrons",
        ));
    }
    let valence_electrons = grp - q + x + 2 * l + 3 * allyl + 5 * cp + 6 * arene + mm;
    let status = if valence_electrons == 18 {
        "18e_saturated"
    } else if valence_electrons < 18 {
        "unsaturated"
    } else {
        "electron_rich"
    };
    Ok(OrganometReport {
        valence_electrons,
        oxidation_state,
        d_electrons,
        status,
    })
}

/// Returns `(delta_VE, delta_OS, delta_CN)` for elementary organometallic catalytic cycle steps.
pub fn catalytic_step_delta(step_kind: &str) -> Result<(i8, i8, i8), ChemError> {
    match step_kind.trim().to_ascii_lowercase().as_str() {
        "oxidative_addition" | "oa" => Ok((2, 2, 2)),
        "reductive_elimination" | "re" => Ok((-2, -2, -2)),
        "migratory_insertion" | "mi" => Ok((-2, 0, -1)),
        "beta_hydride_elim" | "bhe" => Ok((2, 0, 1)),
        "ligand_dissociation" | "ld" => Ok((-2, 0, -1)),
        "ligand_association" | "la" => Ok((2, 0, 1)),
        _ => Err(ChemError::InvalidStoichiometry("unknown catalytic step kind")),
    }
}

/// Woodward-Hoffmann stereochemical selection rule for electrocyclic ring opening/closure.
pub fn woodward_hoffmann_electrocyclic(
    pi_electrons: u32,
    condition: &str,
) -> Result<&'static str, ChemError> {
    if pi_electrons < 2 || !pi_electrons.is_multiple_of(2) {
        return Err(ChemError::InvalidStoichiometry(
            "electrocyclic pi electron count must be even and >= 2",
        ));
    }
    let is_4n2 = (pi_electrons - 2).is_multiple_of(4);
    match condition.trim().to_ascii_lowercase().as_str() {
        "thermal" | "heat" | "delta" => Ok(if is_4n2 { "disrotatory" } else { "conrotatory" }),
        "photochemical" | "hv" | "light" => Ok(if is_4n2 { "conrotatory" } else { "disrotatory" }),
        _ => Err(ChemError::InvalidStoichiometry(
            "condition must be thermal or photochemical",
        )),
    }
}

/// Woodward-Hoffmann suprafacial-suprafacial selection rule for `[m + n]` cycloadditions.
pub fn woodward_hoffmann_cycloaddition(
    m_pi: u32,
    n_pi: u32,
    condition: &str,
) -> Result<&'static str, ChemError> {
    let total = m_pi + n_pi;
    if total < 4 || !total.is_multiple_of(2) {
        return Err(ChemError::InvalidStoichiometry(
            "total cycloaddition pi electrons must be even and >= 4",
        ));
    }
    let is_4k2 = (total - 2).is_multiple_of(4);
    match condition.trim().to_ascii_lowercase().as_str() {
        "thermal" | "heat" | "delta" => Ok(if is_4k2 {
            "allowed_supra_supra"
        } else {
            "forbidden_supra_supra"
        }),
        "photochemical" | "hv" | "light" => Ok(if is_4k2 {
            "forbidden_supra_supra"
        } else {
            "allowed_supra_supra"
        }),
        _ => Err(ChemError::InvalidStoichiometry(
            "condition must be thermal or photochemical",
        )),
    }
}

/// Aromatic electrophilic substitution (EAS) directing and activation effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EasEffect {
    pub activation: &'static str,
    pub directing: &'static str,
}

/// Classifies common monosubstituted benzene directing/activation groups for EAS.
pub fn eas_directing_effect(substituent: &str) -> Result<EasEffect, ChemError> {
    match substituent.trim().to_ascii_lowercase().as_str() {
        "oh" | "-oh" | "nh2" | "-nh2" | "och3" | "-och3" | "ch3" | "-ch3" => Ok(EasEffect {
            activation: "activating",
            directing: "ortho_para",
        }),
        "cl" | "-cl" | "br" | "-br" => Ok(EasEffect {
            activation: "deactivating",
            directing: "ortho_para",
        }),
        "no2" | "-no2" | "cn" | "-cn" | "cooh" | "-cooh" | "cho" | "-cho" | "cf3" | "-cf3" => {
            Ok(EasEffect {
                activation: "deactivating",
                directing: "meta",
            })
        }
        _ => Err(ChemError::InvalidStoichiometry("unknown EAS substituent")),
    }
}

/// Deterministic multi-step organic functional group transformation chain.
pub fn synthesis_chain_product(
    start_group: &str,
    reagents: &[&str],
) -> Result<&'static str, ChemError> {
    let mut cur = match start_group.trim().to_ascii_lowercase().as_str() {
        "alkene" => "alkene",
        "alkyne" => "alkyne",
        "primary_bromide" => "primary_bromide",
        "secondary_bromide" => "secondary_bromide",
        "primary_alcohol" => "primary_alcohol",
        "secondary_alcohol" => "secondary_alcohol",
        "aldehyde" => "aldehyde",
        "ketone" => "ketone",
        "carboxylic_acid" => "carboxylic_acid",
        "acyl_chloride" => "acyl_chloride",
        "nitrile" => "nitrile",
        "ester" => "ester",
        "amide" => "amide",
        _ => return Err(ChemError::InvalidStoichiometry("unknown starting functional group")),
    };
    for &raw in reagents {
        let r = raw.trim().to_ascii_lowercase();
        cur = match (cur, r.as_str()) {
            ("alkene", "hbr") => "secondary_bromide",
            ("alkene", "hbr_roor") => "primary_bromide",
            ("alkene", "bh3_h2o2") => "primary_alcohol",
            ("alkene", "h2o_h+") => "secondary_alcohol",
            ("alkyne", "h2_pd") => "alkene",
            ("primary_bromide", "nacn") => "nitrile",
            ("primary_alcohol", "pcc") => "aldehyde",
            ("primary_alcohol", "kmno4") => "carboxylic_acid",
            ("secondary_alcohol", "pcc") | ("secondary_alcohol", "kmno4") => "ketone",
            ("aldehyde", "nabh4") => "primary_alcohol",
            ("aldehyde", "kmno4") => "carboxylic_acid",
            ("ketone", "nabh4") => "secondary_alcohol",
            ("carboxylic_acid", "socl2") => "acyl_chloride",
            ("carboxylic_acid", "meoh_h+") => "ester",
            ("acyl_chloride", "nh3") => "amide",
            ("acyl_chloride", "meoh_h+") => "ester",
            _ => {
                return Err(ChemError::InvalidStoichiometry(
                    "unsupported reagent step in synthesis chain",
                ));
            }
        };
    }
    Ok(cur)
}

/// Exact 2-orbital variational secular energies with overlap integral `S` (`|S| < 1`):
/// `E_bond = (alpha + beta) / (1 + S)`, `E_antibond = (alpha - beta) / (1 - S)`.
pub fn secular_2orbital_energies(
    alpha: &ExactRat,
    beta: &ExactRat,
    overlap_s: &ExactRat,
    budget: &mut Budget,
) -> Result<(ExactRat, ExactRat), ChemError> {
    if *overlap_s <= ExactRat::from_i64(-1) || *overlap_s >= ExactRat::one() {
        return Err(ChemError::InvalidStoichiometry(
            "overlap integral S must satisfy -1 < S < 1",
        ));
    }
    let e_b = alpha
        .add(beta, budget)?
        .div(&ExactRat::one().add(overlap_s, budget)?, budget)?;
    let e_ab = alpha
        .sub(beta, budget)?
        .div(&ExactRat::one().sub(overlap_s, budget)?, budget)?;
    Ok((e_b, e_ab))
}

/// Counts expected 2D NMR signals: `(cosy_cross_peaks, hsqc_peaks)`.
pub fn nmr_2d_counts(coupled_pairs: usize, protonated_carbons: usize) -> (usize, usize) {
    (2 * coupled_pairs, protonated_carbons)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qedx_core::ExactInt;

    #[test]
    fn organomet_woodward_eas_synthesis_and_secular() {
        // Ferrocene Fe(Cp)2: group 8, charge 0, 2 Cp -> VE=18, OS=2, d6
        let fc = organometallic_electron_count(8, 0, 0, 0, 2).unwrap();
        assert_eq!(fc.valence_electrons, 18);
        assert_eq!(fc.oxidation_state, 2);
        assert_eq!(fc.d_electrons, 6);
        assert_eq!(fc.status, "18e_saturated");

        // (eta6-C6H6)Cr(CO)3: group 6, 3 L, 1 arene -> VE=18, OS=0, d6
        let bzc = organometallic_electron_count_ext(6, 0, 0, 3, 0, 0, 1, 0).unwrap();
        assert_eq!((bzc.valence_electrons, bzc.oxidation_state, bzc.d_electrons), (18, 0, 6));
        // Mn2(CO)10 per Mn: group 7, 5 L, 1 M-M -> VE=18, OS=0, d7
        let mn = organometallic_electron_count_ext(7, 0, 0, 5, 0, 0, 0, 1).unwrap();
        assert_eq!((mn.valence_electrons, mn.oxidation_state, mn.d_electrons), (18, 0, 7));
        // (eta3-allyl)Mn(CO)4: group 7, 4 L, 1 allyl -> VE=18, OS=1, d6
        let ally = organometallic_electron_count_ext(7, 0, 0, 4, 1, 0, 0, 0).unwrap();
        assert_eq!((ally.valence_electrons, ally.oxidation_state, ally.d_electrons), (18, 1, 6));

        assert_eq!(catalytic_step_delta("oxidative_addition").unwrap(), (2, 2, 2));
        assert_eq!(catalytic_step_delta("migratory_insertion").unwrap(), (-2, 0, -1));

        assert_eq!(woodward_hoffmann_electrocyclic(4, "thermal").unwrap(), "conrotatory");
        assert_eq!(woodward_hoffmann_electrocyclic(6, "thermal").unwrap(), "disrotatory");
        assert_eq!(woodward_hoffmann_electrocyclic(6, "hv").unwrap(), "conrotatory");
        assert_eq!(woodward_hoffmann_cycloaddition(4, 2, "thermal").unwrap(), "allowed_supra_supra");
        assert_eq!(woodward_hoffmann_cycloaddition(2, 2, "thermal").unwrap(), "forbidden_supra_supra");
        assert_eq!(woodward_hoffmann_cycloaddition(2, 2, "hv").unwrap(), "allowed_supra_supra");

        let no2 = eas_directing_effect("NO2").unwrap();
        assert_eq!(no2.activation, "deactivating");
        assert_eq!(no2.directing, "meta");
        assert_eq!(synthesis_chain_product("alkene", &["HBr_ROOR", "NaCN"]).unwrap(), "nitrile");
        assert_eq!(
            synthesis_chain_product("primary_alcohol", &["KMnO4", "SOCl2", "NH3"]).unwrap(),
            "amide"
        );

        let mut b = Budget::default_native();
        let alpha = ExactRat::from_i64(-10);
        let beta = ExactRat::from_i64(-2);
        let s = ExactRat::new(ExactInt::from_i64(1), ExactInt::from_i64(5), &mut b).unwrap();
        let (eb, eab) = secular_2orbital_energies(&alpha, &beta, &s, &mut b).unwrap();
        assert_eq!(eb, ExactRat::from_i64(-10));
        assert_eq!(eab, ExactRat::from_i64(-10));
        assert_eq!(nmr_2d_counts(3, 5), (6, 5));
    }
}
