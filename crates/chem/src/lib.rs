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
pub mod periodic;
pub mod stoich;
pub mod thermochem;

pub use balance::{
    BalancedReaction, Reaction, balance_parsed_reaction, balance_reaction, parse_reaction,
    verify_conservation,
};
pub use equilibrium::{
    EquilibriumShift, PhResult, buffer_ph, molar_solubility_ksp, ph_strong_acid, ph_strong_base,
    ph_weak_acid, predict_shift,
};
pub use formula::{ChemError, Species, molar_mass, parse_species};
pub use periodic::{ELEMENTS, Element, element_by_symbol, element_by_z};
pub use stoich::{AmountInput, StoichReport, solve_stoichiometry};
pub use thermochem::{
    GibbsResult, HessResult, HessStep, Spontaneity, gibbs_free_energy, kinetics_conc,
    kinetics_half_life, nernst_potential, solve_hess_law,
};
