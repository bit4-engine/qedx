use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use qedx_core::{Budget, ExactInt, ExactMatrix, ExactRat};

use crate::formula::{ChemError, Species, parse_species};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reaction {
    pub reactants: Vec<Species>,
    pub products: Vec<Species>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BalancedReaction {
    pub reactants: Vec<(ExactInt, Species)>,
    pub products: Vec<(ExactInt, Species)>,
    pub rref_steps: usize,
}

impl fmt::Display for BalancedReaction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_side(f, &self.reactants)?;
        write!(f, " -> ")?;
        write_side(f, &self.products)
    }
}

fn write_side(f: &mut fmt::Formatter<'_>, side: &[(ExactInt, Species)]) -> fmt::Result {
    for (i, (coeff, sp)) in side.iter().enumerate() {
        if i > 0 {
            write!(f, " + ")?;
        }
        if coeff.is_one() {
            write!(f, "{}", sp.raw)?;
        } else {
            write!(f, "{coeff} {}", sp.raw)?;
        }
    }
    Ok(())
}

/// Parse a reaction string such as `"MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O"`.
/// Accepts `->`, `=>`, `→`, or `=` as the reaction arrow, and safely ignores `+`
/// inside ion charges (`Fe^2+`, `H^+`).
pub fn parse_reaction(input: &str) -> Result<Reaction, ChemError> {
    let (lhs_str, rhs_str) = split_arrow(input)?;
    let lhs_parts = split_species_list(lhs_str);
    let rhs_parts = split_species_list(rhs_str);

    if lhs_parts.is_empty() || rhs_parts.is_empty() {
        return Err(ChemError::ParseError(String::from(
            "reaction must have both reactants and products",
        )));
    }

    let mut reactants = Vec::with_capacity(lhs_parts.len());
    for part in lhs_parts {
        reactants.push(parse_species(part)?);
    }

    let mut products = Vec::with_capacity(rhs_parts.len());
    for part in rhs_parts {
        products.push(parse_species(part)?);
    }

    Ok(Reaction {
        reactants,
        products,
    })
}

fn split_arrow(input: &str) -> Result<(&str, &str), ChemError> {
    for arrow in ["->", "=>", "→", "="] {
        if let Some(idx) = input.find(arrow) {
            let lhs = &input[..idx];
            let rhs = &input[idx + arrow.len()..];
            if rhs.contains("->") || rhs.contains("=>") || rhs.contains('→') {
                return Err(ChemError::ParseError(String::from(
                    "multiple reaction arrows",
                )));
            }
            return Ok((lhs, rhs));
        }
    }
    Err(ChemError::ParseError(String::from(
        "missing reaction arrow ('->')",
    )))
}

fn split_species_list(side: &str) -> Vec<&str> {
    #[derive(Clone, Copy)]
    enum CaretState {
        Normal,
        AfterCaret,
        AfterCaretSign,
    }

    let bytes = side.as_bytes();
    let mut state = CaretState::Normal;
    let mut parts = Vec::new();
    let mut start = 0usize;

    for (i, &b) in bytes.iter().enumerate() {
        match state {
            CaretState::Normal => {
                if b == b'^' {
                    state = CaretState::AfterCaret;
                } else if b == b'+' {
                    let seg = side[start..i].trim();
                    if !seg.is_empty() {
                        parts.push(seg);
                    }
                    start = i + 1;
                }
            }
            CaretState::AfterCaret => {
                if b.is_ascii_digit() {
                    // still inside charge magnitude like `^2+`
                } else if b == b'+' || b == b'-' {
                    state = CaretState::AfterCaretSign;
                } else {
                    state = CaretState::Normal;
                }
            }
            CaretState::AfterCaretSign => {
                if b.is_ascii_digit() {
                    // still inside `^+2`
                } else {
                    state = CaretState::Normal;
                    if b == b'+' {
                        let seg = side[start..i].trim();
                        if !seg.is_empty() {
                            parts.push(seg);
                        }
                        start = i + 1;
                    }
                }
            }
        }
    }

    let tail = side[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// Balance a chemical or redox equation via exact rational RREF/nullspace,
/// returning the smallest positive integer stoichiometric coefficients and
/// independently verifying atom and charge conservation.
pub fn balance_reaction(input: &str, budget: &mut Budget) -> Result<BalancedReaction, ChemError> {
    let rxn = parse_reaction(input)?;
    balance_parsed_reaction(&rxn, budget)
}

pub fn balance_parsed_reaction(
    rxn: &Reaction,
    budget: &mut Budget,
) -> Result<BalancedReaction, ChemError> {
    let mut elements: Vec<u8> = Vec::new();
    for sp in rxn.reactants.iter().chain(rxn.products.iter()) {
        for &(z, _) in &sp.atoms {
            if !elements.contains(&z) {
                elements.push(z);
            }
        }
    }
    elements.sort_unstable();

    let n_r = rxn.reactants.len();
    let n_p = rxn.products.len();
    let n_cols = n_r + n_p;
    let n_rows = elements.len() + 1; // +1 for total charge conservation

    let mut mat = ExactMatrix::zeros(n_rows, n_cols);
    for (col, sp) in rxn.reactants.iter().enumerate() {
        for (row, &z) in elements.iter().enumerate() {
            let count = sp.atom_count(z);
            if count != 0 {
                mat.set(row, col, ExactRat::from_i64(i64::from(count)));
            }
        }
        if sp.charge != 0 {
            mat.set(elements.len(), col, ExactRat::from_i32(sp.charge));
        }
    }

    for (idx, sp) in rxn.products.iter().enumerate() {
        let col = n_r + idx;
        for (row, &z) in elements.iter().enumerate() {
            let count = sp.atom_count(z);
            if count != 0 {
                mat.set(row, col, ExactRat::from_i64(-i64::from(count)));
            }
        }
        if sp.charge != 0 {
            mat.set(elements.len(), col, ExactRat::from_i32(-sp.charge));
        }
    }

    let rref_steps = mat.rref(budget)?.ops.len();
    let basis = mat.nullspace_integer_basis(budget)?;

    if basis.is_empty() {
        return Err(ChemError::Unbalanceable(
            "no non-trivial atom/charge conservation solution",
        ));
    }
    if basis.len() > 1 {
        return Err(ChemError::AmbiguousReaction {
            nullspace_dim: basis.len(),
        });
    }

    let coeffs = &basis[0];
    if coeffs.iter().any(|c| c.is_zero() || c.is_neg()) {
        return Err(ChemError::Unbalanceable(
            "reaction requires zero or negative stoichiometric coefficient",
        ));
    }

    let reactants = rxn
        .reactants
        .iter()
        .enumerate()
        .map(|(i, sp)| (coeffs[i].clone(), sp.clone()))
        .collect();
    let products = rxn
        .products
        .iter()
        .enumerate()
        .map(|(i, sp)| (coeffs[n_r + i].clone(), sp.clone()))
        .collect();

    let balanced = BalancedReaction {
        reactants,
        products,
        rref_steps,
    };
    verify_conservation(&balanced, budget)?;
    Ok(balanced)
}

/// Independently verify exact atom-by-atom and net-charge conservation.
pub fn verify_conservation(
    rxn: &BalancedReaction,
    budget: &mut Budget,
) -> Result<(), ChemError> {
    let mut elements: Vec<u8> = Vec::new();
    for (_, sp) in rxn.reactants.iter().chain(rxn.products.iter()) {
        for &(z, _) in &sp.atoms {
            if !elements.contains(&z) {
                elements.push(z);
            }
        }
    }

    for z in elements {
        let mut lhs = ExactInt::zero();
        for (c, sp) in &rxn.reactants {
            let term = c.mul(&ExactInt::from_u64(u64::from(sp.atom_count(z))), budget)?;
            lhs = lhs.add(&term, budget)?;
        }
        let mut rhs = ExactInt::zero();
        for (c, sp) in &rxn.products {
            let term = c.mul(&ExactInt::from_u64(u64::from(sp.atom_count(z))), budget)?;
            rhs = rhs.add(&term, budget)?;
        }
        if lhs != rhs {
            return Err(ChemError::ParseError(format!(
                "atom conservation failed for Z={z}: {lhs} != {rhs}"
            )));
        }
    }

    let mut lhs_q = ExactInt::zero();
    for (c, sp) in &rxn.reactants {
        let term = c.mul(&ExactInt::from_i64(i64::from(sp.charge)), budget)?;
        lhs_q = lhs_q.add(&term, budget)?;
    }
    let mut rhs_q = ExactInt::zero();
    for (c, sp) in &rxn.products {
        let term = c.mul(&ExactInt::from_i64(i64::from(sp.charge)), budget)?;
        rhs_q = rhs_q.add(&term, budget)?;
    }
    if lhs_q != rhs_q {
        return Err(ChemError::ParseError(format!(
            "charge conservation failed: {lhs_q} != {rhs_q}"
        )));
    }

    Ok(())
}
