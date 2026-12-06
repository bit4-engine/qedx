use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use qedx_core::{Budget, ExactRat};

use crate::balance::BalancedReaction;
use crate::formula::{ChemError, molar_mass};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmountInput {
    pub species_index: usize,
    pub amount: ExactRat,
    /// `true` for grams (`g`), `false` for moles (`mol`).
    pub is_grams: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoichReport {
    pub limiting_indices: Vec<usize>,
    pub reaction_extent_mol: ExactRat,
    pub product_moles: Vec<(String, ExactRat)>,
    pub product_grams: Vec<(String, ExactRat)>,
    pub excess_moles: Vec<(String, ExactRat)>,
    pub excess_grams: Vec<(String, ExactRat)>,
}

/// Solve exact limiting-reagent stoichiometry for a balanced reaction,
/// verifying exact mass conservation (`consumed_reactant_grams == product_grams`).
pub fn solve_stoichiometry(
    balanced: &BalancedReaction,
    reactant_inputs: &[AmountInput],
    budget: &mut Budget,
) -> Result<StoichReport, ChemError> {
    let n_r = balanced.reactants.len();
    if n_r == 0 {
        return Err(ChemError::InvalidStoichiometry("no reactants in reaction"));
    }

    let mut moles_given: Vec<Option<ExactRat>> = vec![None; n_r];
    for inp in reactant_inputs {
        if inp.species_index >= n_r {
            return Err(ChemError::InvalidStoichiometry(
                "reactant species_index out of bounds",
            ));
        }
        if inp.amount.is_neg() {
            return Err(ChemError::InvalidStoichiometry(
                "reactant amount cannot be negative",
            ));
        }
        if moles_given[inp.species_index].is_some() {
            return Err(ChemError::InvalidStoichiometry(
                "duplicate reactant species_index",
            ));
        }

        let mol = if inp.is_grams {
            let mm = molar_mass(&balanced.reactants[inp.species_index].1, budget)?;
            if mm.is_zero() {
                return Err(ChemError::InvalidStoichiometry(
                    "cannot convert grams to moles for zero-mass species",
                ));
            }
            inp.amount.div(&mm, budget)?
        } else {
            inp.amount.clone()
        };
        moles_given[inp.species_index] = Some(mol);
    }

    let mut input_moles = Vec::with_capacity(n_r);
    for m in moles_given {
        input_moles.push(m.ok_or(ChemError::InvalidStoichiometry(
            "missing input amount for reactant",
        ))?);
    }

    // Compute exact extent = moles_i / coeff_i for each reactant
    let mut extents = Vec::with_capacity(n_r);
    for (i, (coeff, _)) in balanced.reactants.iter().enumerate() {
        let coeff_rat = ExactRat::from_int(coeff.clone());
        extents.push(input_moles[i].div(&coeff_rat, budget)?);
    }

    let min_extent = extents
        .iter()
        .min()
        .cloned()
        .ok_or(ChemError::InvalidStoichiometry("empty reactant list"))?;

    let mut limiting_indices = Vec::new();
    for (i, ext) in extents.iter().enumerate() {
        if *ext == min_extent {
            limiting_indices.push(i);
        }
    }

    let mut consumed_grams = ExactRat::zero();
    let mut excess_moles = Vec::with_capacity(n_r);
    let mut excess_grams = Vec::with_capacity(n_r);
    for (i, (coeff, sp)) in balanced.reactants.iter().enumerate() {
        let coeff_rat = ExactRat::from_int(coeff.clone());
        let used_mol = min_extent.mul(&coeff_rat, budget)?;
        let left_mol = input_moles[i].sub(&used_mol, budget)?;
        let mm = molar_mass(sp, budget)?;
        consumed_grams = consumed_grams.add(&used_mol.mul(&mm, budget)?, budget)?;
        let left_g = left_mol.mul(&mm, budget)?;
        excess_moles.push((sp.raw.clone(), left_mol));
        excess_grams.push((sp.raw.clone(), left_g));
    }

    let mut produced_grams_total = ExactRat::zero();
    let mut product_moles = Vec::with_capacity(balanced.products.len());
    let mut product_grams = Vec::with_capacity(balanced.products.len());
    for (coeff, sp) in &balanced.products {
        let coeff_rat = ExactRat::from_int(coeff.clone());
        let prod_mol = min_extent.mul(&coeff_rat, budget)?;
        let mm = molar_mass(sp, budget)?;
        let prod_g = prod_mol.mul(&mm, budget)?;
        produced_grams_total = produced_grams_total.add(&prod_g, budget)?;
        product_moles.push((sp.raw.clone(), prod_mol));
        product_grams.push((sp.raw.clone(), prod_g));
    }

    // Exact mass conservation check (only if no zero-mass species like e^- is present)
    let has_massless = balanced
        .reactants
        .iter()
        .chain(balanced.products.iter())
        .any(|(_, sp)| sp.atoms.is_empty());
    if !has_massless && consumed_grams != produced_grams_total {
        return Err(ChemError::InvalidStoichiometry(
            "exact mass conservation check failed",
        ));
    }

    Ok(StoichReport {
        limiting_indices,
        reaction_extent_mol: min_extent,
        product_moles,
        product_grams,
        excess_moles,
        excess_grams,
    })
}
