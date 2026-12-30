#![no_std]
#![warn(clippy::all)]

//! Chemistry layer (`qedx-chem`, v0.1 + v0.2):
//! - Static 118-element periodic table (`periodic`)
//! - Molecular, hydrate, and polyatomic ion parser (`formula`)
//! - Exact rational RREF/nullspace reaction & redox balancer (`balance`)
//! - Limiting reagent stoichiometry & exact mass conservation (`stoich`)
//! - Acid-base pH/buffers, Ksp solubility, equilibrium shifts (`equilibrium`)
//! - Hess's Law, Gibbs free energy, Nernst equation, kinetics (`thermochem`)

extern crate alloc;

pub mod balance;
pub mod equilibrium;
pub mod formula;
pub mod grad;
pub mod inorg_electro_stereo;
pub mod mol_graph;
pub mod organic_mech;
pub mod periodic;
pub mod research_chem;
pub mod stoich;
pub mod thermochem;
pub mod v06;

pub use balance::{
    BalancedReaction, Reaction, balance_parsed_reaction, balance_reaction, parse_reaction,
    verify_conservation,
};
pub use equilibrium::{
    EquilibriumShift, PhResult, buffer_ph, molar_solubility_ksp, ph_strong_acid, ph_strong_base,
    ph_weak_acid, predict_shift,
};
pub use formula::{ChemError, Species, molar_mass, parse_species};
pub use grad::{
    H_PLANCK_JS, HuckelResult, K_BOLTZMANN_JK, eyring_rate_ball, huckel_mo, lindemann_k_uni,
    michaelis_menten_rate, point_group_reduce,
};
pub use inorg_electro_stereo::{
    alkene_addition_regio, formal_charge, gibbs_from_cell_kj, huckel_aromaticity,
    octahedral_cfse_dq, standard_cell_potential,
};
pub use organic_mech::{
    MechOutcome, VseprResult, classify_sub_elim, colligative_delta_t, ir_band_group,
    nmr_multiplicity, vsepr_geometry,
};
pub use periodic::{ELEMENTS, Element, element_by_symbol, element_by_z};
pub use mol_graph::{
    BondDir, ChiralTag, MolAtom, MolBond, MolGraph, SmilesReactionResult, apply_smiles_reaction,
    cip_ez_alkenes, cip_rs_centers,
};
pub use research_chem::{
    EasEffect, OrganometReport, catalytic_step_delta, eas_directing_effect, nmr_2d_counts,
    organometallic_electron_count, organometallic_electron_count_ext, secular_2orbital_energies,
    synthesis_chain_product, woodward_hoffmann_cycloaddition, woodward_hoffmann_electrocyclic,
};
pub use stoich::{AmountInput, StoichReport, solve_stoichiometry};
pub use thermochem::{
    GibbsResult, HessResult, HessStep, Spontaneity, gibbs_free_energy, kinetics_conc,
    kinetics_half_life, nernst_potential, solve_hess_law,
};
pub use v06::{
    DiproticPhResult, FARADAY_C_MOL, FaradayResult, IceResult4, R_KJ_MOL_K, SmilesAnalysis,
    arrhenius_rate_ratio, clausius_clapeyron_p2, diprotic_weak_acid_ph, faraday_electrolysis,
    parse_smiles_formula, solve_ice_ab_to_cd,
};
