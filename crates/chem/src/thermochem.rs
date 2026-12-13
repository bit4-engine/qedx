use alloc::string::String;
use alloc::vec::Vec;

use qedx_core::{Budget, ExactInt, ExactMatrix, ExactRat, LinearSolution, solve_linear_system};

use crate::equilibrium::ln_f64;
use crate::formula::{ChemError, Species, parse_species};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HessStep {
    pub reaction: String,
    pub delta_h_kj: ExactRat,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HessResult {
    pub multipliers: Vec<ExactRat>,
    pub target_delta_h_kj: ExactRat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spontaneity {
    Spontaneous,
    NonSpontaneous,
    AtEquilibrium,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GibbsResult {
    pub delta_g_j_mol: ExactRat,
    pub spontaneity: Spontaneity,
    pub crossover_temp_k: Option<ExactRat>,
    pub spontaneous_regime: &'static str,
}

/// Derive target reaction enthalpy via Hess's Law using exact rational linear algebra.
/// Supports fractional stoichiometric coefficients (e.g. `"CO + 1/2 O2 -> CO2"`).
pub fn solve_hess_law(
    basis: &[HessStep],
    target_rxn: &str,
    budget: &mut Budget,
) -> Result<HessResult, ChemError> {
    if basis.is_empty() {
        return Err(ChemError::InvalidStoichiometry("basis reactions cannot be empty"));
    }

    let mut basis_vecs = Vec::with_capacity(basis.len());
    let mut all_species: Vec<(Vec<(u8, u32)>, i32)> = Vec::new();

    for step in basis {
        let parsed = parse_hess_reaction(&step.reaction, budget)?;
        for (sp, _) in &parsed {
            let key = (sp.atoms.clone(), sp.charge);
            if !all_species.contains(&key) {
                all_species.push(key);
            }
        }
        basis_vecs.push(parsed);
    }

    let target_vec = parse_hess_reaction(target_rxn, budget)?;
    for (sp, _) in &target_vec {
        let key = (sp.atoms.clone(), sp.charge);
        if !all_species.contains(&key) {
            all_species.push(key);
        }
    }

    let n_rows = all_species.len();
    let n_cols = basis.len();
    let mut mat = ExactMatrix::zeros(n_rows, n_cols);
    for (col, rxn_terms) in basis_vecs.iter().enumerate() {
        for (sp, coeff) in rxn_terms {
            let row = all_species
                .iter()
                .position(|k| k.0 == sp.atoms && k.1 == sp.charge)
                .expect("species collected above");
            let prev = mat.get(row, col).clone();
            mat.set(row, col, prev.add(coeff, budget)?);
        }
    }

    let mut rhs = alloc::vec![ExactRat::zero(); n_rows];
    for (sp, coeff) in &target_vec {
        let row = all_species
            .iter()
            .position(|k| k.0 == sp.atoms && k.1 == sp.charge)
            .expect("species collected above");
        rhs[row] = rhs[row].add(coeff, budget)?;
    }

    let multipliers = match solve_linear_system(&mat, &rhs, budget)? {
        LinearSolution::Unique(xs) => xs,
        LinearSolution::Infinite { particular, .. } => particular,
        LinearSolution::NoSolution => {
            return Err(ChemError::Unbalanceable(
                "target reaction is not a linear combination of basis steps",
            ));
        }
    };

    let mut total_dh = ExactRat::zero();
    for (mult, step) in multipliers.iter().zip(basis.iter()) {
        total_dh = total_dh.add(&mult.mul(&step.delta_h_kj, budget)?, budget)?;
    }

    Ok(HessResult {
        multipliers,
        target_delta_h_kj: total_dh,
    })
}

/// Exact Gibbs free energy `ΔG = ΔH - T * ΔS` (with `ΔH` in J/mol, `ΔS` in J/(mol·K), `T` in K).
pub fn gibbs_free_energy(
    delta_h_j_mol: &ExactRat,
    delta_s_j_mol_k: &ExactRat,
    temp_k: &ExactRat,
    budget: &mut Budget,
) -> Result<GibbsResult, ChemError> {
    if temp_k.is_neg() || temp_k.is_zero() {
        return Err(ChemError::InvalidStoichiometry(
            "temperature must be > 0 K",
        ));
    }
    let dg = delta_h_j_mol.sub(&temp_k.mul(delta_s_j_mol_k, budget)?, budget)?;
    let spontaneity = if dg.is_neg() {
        Spontaneity::Spontaneous
    } else if dg.is_zero() {
        Spontaneity::AtEquilibrium
    } else {
        Spontaneity::NonSpontaneous
    };

    let (crossover, regime) = match (
        sign_class(delta_h_j_mol),
        sign_class(delta_s_j_mol_k),
    ) {
        (-1, 1) | (-1, 0) | (0, 1) => (None, "spontaneous at all T"),
        (1, -1) | (1, 0) | (0, -1) => (None, "non-spontaneous at all T"),
        (1, 1) => {
            let t_star = delta_h_j_mol.div(delta_s_j_mol_k, budget)?;
            (Some(t_star), "spontaneous at high T (T > T*)")
        }
        (-1, -1) => {
            let t_star = delta_h_j_mol.div(delta_s_j_mol_k, budget)?;
            (Some(t_star), "spontaneous at low T (T < T*)")
        }
        (0, 0) => (None, "always at equilibrium (ΔH = 0, ΔS = 0)"),
        _ => (None, "mixed regime"),
    };

    Ok(GibbsResult {
        delta_g_j_mol: dg,
        spontaneity,
        crossover_temp_k: crossover,
        spontaneous_regime: regime,
    })
}

/// Nernst equation `E = E° - (R * T / (n * F)) * ln(Q)`.
pub fn nernst_potential(
    e0_v: f64,
    n_electrons: u32,
    q: f64,
    temp_k: f64,
) -> Result<f64, ChemError> {
    if n_electrons == 0 || !q.is_finite() || q <= 0.0 || !temp_k.is_finite() || temp_k <= 0.0 {
        return Err(ChemError::InvalidStoichiometry(
            "Nernst requires n >= 1, Q > 0, T > 0 K",
        ));
    }
    const R_GAS: f64 = 8.314_462_618_153_24;
    const FARADAY: f64 = 96_485.332_123_310_01;
    let ln_q = ln_f64(q)?;
    Ok(e0_v - (R_GAS * temp_k / (f64::from(n_electrons) * FARADAY)) * ln_q)
}

/// Integrated rate law concentration `[A]_t` for reaction order `0`, `1`, or `2`.
pub fn kinetics_conc(order: u8, c0: f64, k: f64, t: f64) -> Result<f64, ChemError> {
    if c0 <= 0.0 || k < 0.0 || t < 0.0 {
        return Err(ChemError::InvalidStoichiometry("invalid kinetics parameters"));
    }
    match order {
        0 => Ok((c0 - k * t).max(0.0)),
        1 => Ok(c0 * crate::equilibrium::exp_f64(-k * t)?),
        2 => Ok(1.0 / ((1.0 / c0) + k * t)),
        _ => Err(ChemError::InvalidStoichiometry(
            "supported reaction orders are 0, 1, or 2",
        )),
    }
}

/// Half-life `t_{1/2}` for reaction order `0`, `1`, or `2`.
pub fn kinetics_half_life(order: u8, c0: f64, k: f64) -> Result<f64, ChemError> {
    if c0 <= 0.0 || k <= 0.0 {
        return Err(ChemError::InvalidStoichiometry("c0 > 0 and k > 0 required"));
    }
    match order {
        0 => Ok(c0 / (2.0 * k)),
        1 => Ok(core::f64::consts::LN_2 / k),
        2 => Ok(1.0 / (k * c0)),
        _ => Err(ChemError::InvalidStoichiometry(
            "supported reaction orders are 0, 1, or 2",
        )),
    }
}

fn sign_class(r: &ExactRat) -> i8 {
    if r.is_zero() {
        0
    } else if r.is_neg() {
        -1
    } else {
        1
    }
}

fn split_reaction_terms(side: &str) -> Vec<&str> {
    let bytes = side.as_bytes();
    let mut terms = Vec::new();
    let mut start = 0usize;
    let mut in_caret_charge = false;
    for i in 0..bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            in_caret_charge = false;
        } else if b == b'^' {
            in_caret_charge = true;
        } else if b == b'+' {
            let next_is_non_alnum = bytes
                .get(i + 1)
                .is_none_or(|nb| !nb.is_ascii_alphabetic() && !nb.is_ascii_digit());
            if in_caret_charge && next_is_non_alnum {
                in_caret_charge = false;
            } else {
                let piece = side[start..i].trim();
                if !piece.is_empty() {
                    terms.push(piece);
                }
                start = i + 1;
                in_caret_charge = false;
            }
        }
    }
    let tail = side[start..].trim();
    if !tail.is_empty() {
        terms.push(tail);
    }
    terms
}

fn parse_hess_reaction(rxn: &str, budget: &mut Budget) -> Result<Vec<(Species, ExactRat)>, ChemError> {
    let (lhs, rhs) = rxn
        .split_once("->")
        .or_else(|| rxn.split_once("=>"))
        .or_else(|| rxn.split_once('='))
        .ok_or_else(|| ChemError::ParseError(String::from("missing reaction arrow")))?;

    let mut out = Vec::new();
    for term in split_reaction_terms(lhs) {
        let (c, sp) = parse_coeff_and_species(term, budget)?;
        out.push((sp, c.neg(budget)?));
    }
    for term in split_reaction_terms(rhs) {
        let (c, sp) = parse_coeff_and_species(term, budget)?;
        out.push((sp, c));
    }
    Ok(out)
}

fn parse_coeff_and_species(term: &str, budget: &mut Budget) -> Result<(ExactRat, Species), ChemError> {
    let t = term.trim();
    if let Some((lead, rest)) = t.split_once(char::is_whitespace) {
        let lead_t = lead.trim();
        let rest_t = rest.trim();
        if let Some((n_s, d_s)) = lead_t.split_once('/') {
            if let (Ok(n), Ok(d)) = (
                ExactInt::from_str_radix10(n_s, budget),
                ExactInt::from_str_radix10(d_s, budget),
            ) {
                return Ok((ExactRat::new(n, d, budget)?, parse_species(rest_t)?));
            }
        } else if let Ok(r) = ExactRat::from_decimal_str(lead_t, budget) {
            return Ok((r, parse_species(rest_t)?));
        }
    }
    Ok((ExactRat::one(), parse_species(t)?))
}
