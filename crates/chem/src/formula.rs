use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use qedx_core::{Budget, ExactRat, QedxError};
use qedx_units::UnitError;

use crate::periodic::{element_by_symbol, element_by_z};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChemError {
    ParseError(String),
    UnknownElement(String),
    Unbalanceable(&'static str),
    AmbiguousReaction { nullspace_dim: usize },
    InvalidStoichiometry(&'static str),
    Core(QedxError),
    Unit(UnitError),
}

impl From<QedxError> for ChemError {
    fn from(e: QedxError) -> Self {
        Self::Core(e)
    }
}

impl From<UnitError> for ChemError {
    fn from(e: UnitError) -> Self {
        Self::Unit(e)
    }
}

impl fmt::Display for ChemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ParseError(msg) => write!(f, "ChemParseError: {msg}"),
            Self::UnknownElement(sym) => write!(f, "UnknownElement: '{sym}'"),
            Self::Unbalanceable(msg) => write!(f, "Unbalanceable: {msg}"),
            Self::AmbiguousReaction { nullspace_dim } => {
                write!(f, "AmbiguousReaction: nullspace dimension {nullspace_dim} > 1")
            }
            Self::InvalidStoichiometry(msg) => write!(f, "InvalidStoichiometry: {msg}"),
            Self::Core(e) => write!(f, "{e}"),
            Self::Unit(e) => write!(f, "{e}"),
        }
    }
}

/// Parsed chemical species (neutral molecule, hydrate, polyatomic ion, or electron `e^-`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Species {
    pub raw: String,
    /// Sorted list of `(atomic_number, count)` pairs. Empty for free electron `e^-`.
    pub atoms: Vec<(u8, u32)>,
    pub charge: i32,
}

impl Species {
    pub fn atom_count(&self, z: u8) -> u32 {
        self.atoms
            .iter()
            .find(|(az, _)| *az == z)
            .map_or(0, |(_, c)| *c)
    }
}

/// Parse a chemical species string such as `Ca3(PO4)2`, `K4[Fe(CN)6]`,
/// `CuSO4·5H2O`, `MnO4^-`, `Cr2O7^2-`, `Fe^2+`, or `e^-`.
pub fn parse_species(input: &str) -> Result<Species, ChemError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(ChemError::ParseError(String::from("empty species")));
    }

    // Separate trailing charge (`^...`) if present
    let (formula_part, charge) = match trimmed.rfind('^') {
        Some(caret) => {
            let (left, right) = trimmed.split_at(caret);
            let ch = parse_charge(&right[1..])?;
            (left.trim(), ch)
        }
        None => (trimmed, 0),
    };

    if formula_part == "e" && charge == -1 {
        return Ok(Species {
            raw: trimmed.to_string(),
            atoms: Vec::new(),
            charge: -1,
        });
    }

    if formula_part.is_empty() {
        return Err(ChemError::ParseError(format!(
            "missing formula before charge in '{trimmed}'"
        )));
    }

    // Split hydrates on middle dot `·` or `*`
    let normalized = formula_part.replace('·', "*");
    let mut totals: Vec<(u8, u32)> = Vec::new();
    for segment in normalized.split('*') {
        let seg = segment.trim();
        if seg.is_empty() {
            return Err(ChemError::ParseError(format!(
                "empty hydrate segment in '{trimmed}'"
            )));
        }
        let (mult, body) = split_leading_multiplier(seg)?;
        let seg_atoms = parse_group_body(body)?;
        for (z, count) in seg_atoms {
            let scaled = count
                .checked_mul(mult)
                .ok_or_else(|| ChemError::ParseError(String::from("atom count overflow")))?;
            add_atom_count(&mut totals, z, scaled)?;
        }
    }

    totals.sort_by_key(|(z, _)| *z);

    Ok(Species {
        raw: trimmed.to_string(),
        atoms: totals,
        charge,
    })
}

/// Exact rational molar mass in `g/mol`.
pub fn molar_mass(species: &Species, budget: &mut Budget) -> Result<ExactRat, ChemError> {
    let mut total = ExactRat::zero();
    for &(z, count) in &species.atoms {
        let el = element_by_z(z)
            .ok_or_else(|| ChemError::UnknownElement(format!("Z={z}")))?;
        let el_mass = el.molar_mass_rat(budget)?;
        let mult = ExactRat::from_i64(i64::from(count));
        let term = el_mass.mul(&mult, budget)?;
        total = total.add(&term, budget)?;
    }
    Ok(total)
}

fn parse_charge(s: &str) -> Result<i32, ChemError> {
    let s = s.trim();
    match s {
        "+" => Ok(1),
        "-" => Ok(-1),
        _ => {
            if let Some(num_str) = s.strip_suffix('+') {
                let n: i32 = num_str
                    .parse()
                    .map_err(|_| ChemError::ParseError(format!("invalid ion charge '^{s}'")))?;
                Ok(n)
            } else if let Some(num_str) = s.strip_suffix('-') {
                let n: i32 = num_str
                    .parse()
                    .map_err(|_| ChemError::ParseError(format!("invalid ion charge '^{s}'")))?;
                Ok(-n)
            } else if let Some(num_str) = s.strip_prefix('+') {
                let n: i32 = num_str
                    .parse()
                    .map_err(|_| ChemError::ParseError(format!("invalid ion charge '^{s}'")))?;
                Ok(n)
            } else if let Some(num_str) = s.strip_prefix('-') {
                let n: i32 = num_str
                    .parse()
                    .map_err(|_| ChemError::ParseError(format!("invalid ion charge '^{s}'")))?;
                Ok(-n)
            } else {
                Err(ChemError::ParseError(format!("invalid ion charge '^{s}'")))
            }
        }
    }
}

fn split_leading_multiplier(s: &str) -> Result<(u32, &str), ChemError> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 {
        return Ok((1, s));
    }
    let mult: u32 = s[..i]
        .parse()
        .map_err(|_| ChemError::ParseError(format!("invalid hydrate multiplier in '{s}'")))?;
    let body = &s[i..];
    if body.is_empty() {
        return Err(ChemError::ParseError(format!(
            "missing formula after multiplier in '{s}'"
        )));
    }
    Ok((mult, body))
}

type GroupFrame = (Vec<(u8, u32)>, Option<u8>);

fn parse_group_body(s: &str) -> Result<Vec<(u8, u32)>, ChemError> {
    let bytes = s.as_bytes();
    let mut stack: Vec<GroupFrame> = Vec::new();
    stack.push((Vec::new(), None));
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'(' | b'[' => {
                let close = if b == b'(' { b')' } else { b']' };
                stack.push((Vec::new(), Some(close)));
                i += 1;
            }
            b')' | b']' => {
                let Some((group, expected_close)) = stack.pop() else {
                    return Err(ChemError::ParseError(format!("unmatched '{}'", b as char)));
                };
                if expected_close != Some(b) {
                    return Err(ChemError::ParseError(format!(
                        "mismatched delimiter '{}' in '{s}'",
                        b as char
                    )));
                }
                i += 1;
                let mult = read_count(bytes, &mut i)?;
                let top = stack
                    .last_mut()
                    .ok_or_else(|| ChemError::ParseError(String::from("internal stack error")))?;
                for (z, c) in group {
                    let scaled = c
                        .checked_mul(mult)
                        .ok_or_else(|| ChemError::ParseError(String::from("atom count overflow")))?;
                    add_atom_count(&mut top.0, z, scaled)?;
                }
            }
            b'A'..=b'Z' => {
                let start = i;
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_lowercase() {
                    i += 1;
                }
                let sym = &s[start..i];
                let el = element_by_symbol(sym)
                    .ok_or_else(|| ChemError::UnknownElement(sym.to_string()))?;
                let count = read_count(bytes, &mut i)?;
                let top = stack
                    .last_mut()
                    .ok_or_else(|| ChemError::ParseError(String::from("internal stack error")))?;
                add_atom_count(&mut top.0, el.z, count)?;
            }
            _ => {
                return Err(ChemError::ParseError(format!(
                    "unexpected character '{}' in formula '{s}'",
                    s[i..].chars().next().unwrap_or('?')
                )));
            }
        }
    }

    if stack.len() != 1 {
        return Err(ChemError::ParseError(format!(
            "unclosed parenthesis or bracket in '{s}'"
        )));
    }
    Ok(stack.pop().expect("len == 1").0)
}

fn read_count(bytes: &[u8], i: &mut usize) -> Result<u32, ChemError> {
    let start = *i;
    while *i < bytes.len() && bytes[*i].is_ascii_digit() {
        *i += 1;
    }
    if *i == start {
        return Ok(1);
    }
    let s = core::str::from_utf8(&bytes[start..*i])
        .map_err(|_| ChemError::ParseError(String::from("invalid UTF-8 digit")))?;
    s.parse::<u32>()
        .map_err(|_| ChemError::ParseError(format!("invalid subscript '{s}'")))
}

fn add_atom_count(atoms: &mut Vec<(u8, u32)>, z: u8, add: u32) -> Result<(), ChemError> {
    if add == 0 {
        return Ok(());
    }
    if let Some(entry) = atoms.iter_mut().find(|(az, _)| *az == z) {
        entry.1 = entry
            .1
            .checked_add(add)
            .ok_or_else(|| ChemError::ParseError(String::from("atom count overflow")))?;
    } else {
        atoms.push((z, add));
    }
    Ok(())
}
