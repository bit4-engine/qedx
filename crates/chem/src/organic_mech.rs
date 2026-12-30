use qedx_core::{Budget, ExactRat};

use crate::formula::ChemError;

/// Predicted organic substitution/elimination reaction pathway.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MechOutcome {
    pub pathway: &'static str,
    pub rate_law: &'static str,
    pub stereochemistry: &'static str,
}

/// Deterministic SN1/SN2/E1/E2 competition classifier for alkyl halides.
pub fn classify_sub_elim(
    substrate: &str,
    reagent: &str,
    solvent: &str,
) -> Result<MechOutcome, ChemError> {
    let sub = substrate.trim().to_ascii_lowercase();
    let reg = reagent.trim().to_ascii_lowercase();
    let sol = solvent.trim().to_ascii_lowercase();

    let sol_ok = matches!(sol.as_str(), "polar_aprotic" | "polar_protic");
    if !sol_ok {
        return Err(ChemError::InvalidStoichiometry(
            "solvent must be polar_aprotic or polar_protic",
        ));
    }
    let is_aprotic = sol == "polar_aprotic";

    let outcome = match (sub.as_str(), reg.as_str()) {
        ("methyl", "strong_nu_weak_base" | "strong_nu_strong_base" | "bulky_base") => MechOutcome {
            pathway: "SN2",
            rate_law: "k[R-X][Nu]",
            stereochemistry: "inversion",
        },
        ("methyl", "weak_nu_weak_base") => MechOutcome {
            pathway: "NoReaction",
            rate_law: "0",
            stereochemistry: "none",
        },
        ("primary", "strong_nu_weak_base" | "strong_nu_strong_base") => MechOutcome {
            pathway: "SN2",
            rate_law: "k[R-X][Nu]",
            stereochemistry: "inversion",
        },
        ("primary", "bulky_base") => MechOutcome {
            pathway: "E2",
            rate_law: "k[R-X][B]",
            stereochemistry: "anti-periplanar",
        },
        ("primary", "weak_nu_weak_base") => MechOutcome {
            pathway: "NoReaction",
            rate_law: "0",
            stereochemistry: "none",
        },
        ("secondary", "strong_nu_weak_base") => {
            if is_aprotic {
                MechOutcome {
                    pathway: "SN2",
                    rate_law: "k[R-X][Nu]",
                    stereochemistry: "inversion",
                }
            } else {
                MechOutcome {
                    pathway: "SN1",
                    rate_law: "k[R-X]",
                    stereochemistry: "racemic",
                }
            }
        }
        ("secondary", "strong_nu_strong_base" | "bulky_base") => MechOutcome {
            pathway: "E2",
            rate_law: "k[R-X][B]",
            stereochemistry: "anti-periplanar",
        },
        ("secondary", "weak_nu_weak_base") => MechOutcome {
            pathway: "SN1",
            rate_law: "k[R-X]",
            stereochemistry: "racemic",
        },
        ("tertiary", "strong_nu_weak_base") => MechOutcome {
            pathway: "SN1",
            rate_law: "k[R-X]",
            stereochemistry: "racemic",
        },
        ("tertiary", "strong_nu_strong_base" | "bulky_base") => MechOutcome {
            pathway: "E2",
            rate_law: "k[R-X][B]",
            stereochemistry: "anti-periplanar",
        },
        ("tertiary", "weak_nu_weak_base") => MechOutcome {
            pathway: "SN1",
            rate_law: "k[R-X]",
            stereochemistry: "racemic",
        },
        _ => {
            return Err(ChemError::InvalidStoichiometry(
                "invalid substrate or reagent class",
            ));
        }
    };
    Ok(outcome)
}

/// VSEPR hybridization and 3D molecular geometry classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VseprResult {
    pub steric_number: u8,
    pub hybridization: &'static str,
    pub electron_geometry: &'static str,
    pub molecular_geometry: &'static str,
    pub ideal_angle: &'static str,
}

pub fn vsepr_geometry(bp: u8, lp: u8) -> Result<VseprResult, ChemError> {
    let sn = bp.saturating_add(lp);
    let (hyb, egeom, mgeom, angle) = match (bp, lp) {
        (2, 0) => ("sp", "linear", "linear", "180 deg"),
        (3, 0) => ("sp2", "trigonal_planar", "trigonal_planar", "120 deg"),
        (2, 1) => ("sp2", "trigonal_planar", "bent", "<120 deg"),
        (4, 0) => ("sp3", "tetrahedral", "tetrahedral", "109.5 deg"),
        (3, 1) => ("sp3", "tetrahedral", "trigonal_pyramidal", "<109.5 deg"),
        (2, 2) => ("sp3", "tetrahedral", "bent", "<109.5 deg"),
        (5, 0) => ("sp3d", "trigonal_bipyramidal", "trigonal_bipyramidal", "90/120 deg"),
        (4, 1) => ("sp3d", "trigonal_bipyramidal", "seesaw", "<90/<120 deg"),
        (3, 2) => ("sp3d", "trigonal_bipyramidal", "t_shaped", "<90 deg"),
        (2, 3) => ("sp3d", "trigonal_bipyramidal", "linear", "180 deg"),
        (6, 0) => ("sp3d2", "octahedral", "octahedral", "90 deg"),
        (5, 1) => ("sp3d2", "octahedral", "square_pyramidal", "<90 deg"),
        (4, 2) => ("sp3d2", "octahedral", "square_planar", "90 deg"),
        _ => {
            return Err(ChemError::InvalidStoichiometry(
                "unsupported VSEPR (bonding_pairs, lone_pairs) count",
            ));
        }
    };
    Ok(VseprResult {
        steric_number: sn,
        hybridization: hyb,
        electron_geometry: egeom,
        molecular_geometry: mgeom,
        ideal_angle: angle,
    })
}

/// Exact rational colligative boiling-point elevation or freezing-point depression:
/// `Delta T = i * K * m`.
pub fn colligative_delta_t(
    van_hoff_i: i64,
    k_const: &ExactRat,
    molality: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, ChemError> {
    if van_hoff_i < 1 {
        return Err(ChemError::InvalidStoichiometry("van't Hoff factor i must be >= 1"));
    }
    if k_const.is_zero() || k_const.is_neg() || molality.is_zero() || molality.is_neg() {
        return Err(ChemError::InvalidStoichiometry("K and molality m must be > 0"));
    }
    Ok(ExactRat::from_i64(van_hoff_i)
        .mul(k_const, budget)?
        .mul(molality, budget)?)
}

/// 1H NMR first-order `n + 1` spin-spin splitting multiplicity and Pascal ratio.
pub fn nmr_multiplicity(n_neighbors: u8) -> Result<(&'static str, &'static str), ChemError> {
    match n_neighbors {
        0 => Ok(("singlet", "1")),
        1 => Ok(("doublet", "1:1")),
        2 => Ok(("triplet", "1:2:1")),
        3 => Ok(("quartet", "1:3:3:1")),
        4 => Ok(("quintet", "1:4:6:4:1")),
        5 => Ok(("sextet", "1:5:10:10:5:1")),
        6 => Ok(("septet", "1:6:15:20:15:6:1")),
        _ => Err(ChemError::InvalidStoichiometry(
            "NMR neighbor count must be in 0..=6",
        )),
    }
}

/// Characteristic IR stretching band assignment (`cm^-1`).
pub fn ir_band_group(wavenumber_cm1: u32, broad: bool) -> &'static str {
    match (wavenumber_cm1, broad) {
        (3200..=3600, true) => "O-H_alcohol_or_acid",
        (3250..=3500, false) => "N-H_amine_or_amide",
        (2850..=3150, _) => "C-H_stretch",
        (2100..=2260, _) => "C#C_or_C#N_triple",
        (1650..=1760, _) => "C=O_carbonyl",
        (1600..=1680, _) => "C=C_alkene",
        _ => "fingerprint_or_other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mech_vsepr_colligative_and_nmr() {
        let mut b = Budget::default_native();
        let sn2 = classify_sub_elim("primary", "strong_nu_weak_base", "polar_aprotic").unwrap();
        assert_eq!(sn2.pathway, "SN2");
        assert_eq!(sn2.stereochemistry, "inversion");

        let e2 = classify_sub_elim("tertiary", "bulky_base", "polar_protic").unwrap();
        assert_eq!(e2.pathway, "E2");

        let v = vsepr_geometry(4, 2).unwrap();
        assert_eq!(v.hybridization, "sp3d2");
        assert_eq!(v.molecular_geometry, "square_planar");

        let dt = colligative_delta_t(2, &ExactRat::from_i64(2), &ExactRat::from_i64(3), &mut b).unwrap();
        assert_eq!(dt, ExactRat::from_i64(12));

        assert_eq!(nmr_multiplicity(3).unwrap(), ("quartet", "1:3:3:1"));
        assert_eq!(ir_band_group(1715, false), "C=O_carbonyl");
    }
}
