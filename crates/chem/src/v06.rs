use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use qedx_core::float_math::{exp_f64, ln_f64, sqrt_f64};
use qedx_core::{Budget, ExactInt, ExactRat};

use crate::formula::ChemError;
use crate::periodic::element_by_z;

/// Molar gas constant in `kJ/(mol*K)` from exact CODATA `8.31446261815324 J/(mol*K)`.
pub const R_KJ_MOL_K: f64 = 8.314_462_618_153_24e-3;
/// CODATA 2019 exact Faraday constant `F = N_A * e` in `C/mol`.
pub const FARADAY_C_MOL: f64 = 96_485.332_123_310_01;

#[derive(Debug, Clone, PartialEq)]
pub struct IceResult4 {
    pub x: f64,
    pub eq_a: f64,
    pub eq_b: f64,
    pub eq_c: f64,
    pub eq_d: f64,
}

/// Solve equilibrium `A + B <-> C + D` with `Kc = ([C][D]) / ([A][B])` and initial
/// concentrations `(c0_a, c0_b, c0_c, c0_d)`.
pub fn solve_ice_ab_to_cd(
    c0_a: f64,
    c0_b: f64,
    c0_c: f64,
    c0_d: f64,
    kc: f64,
) -> Result<IceResult4, ChemError> {
    if !c0_a.is_finite()
        || !c0_b.is_finite()
        || !c0_c.is_finite()
        || !c0_d.is_finite()
        || !kc.is_finite()
        || c0_a < 0.0
        || c0_b < 0.0
        || c0_c < 0.0
        || c0_d < 0.0
        || kc <= 0.0
    {
        return Err(ChemError::InvalidStoichiometry(
            "ICE requires non-negative concentrations and Kc > 0",
        ));
    }

    // (c0_c + x)(c0_d + x) = kc * (c0_a - x)(c0_b - x)
    // => (1 - kc)*x^2 + (c0_c + c0_d + kc*(c0_a + c0_b))*x + (c0_c*c0_d - kc*c0_a*c0_b) = 0
    let a = 1.0 - kc;
    let b = c0_c + c0_d + kc * (c0_a + c0_b);
    let c = c0_c * c0_d - kc * c0_a * c0_b;

    let min_x = -c0_c.min(c0_d);
    let max_x = c0_a.min(c0_b);
    let mut candidates = Vec::new();
    if a.abs() < 1e-12 {
        if b.abs() > 1e-15 {
            candidates.push(-c / b);
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc < -1e-12 {
            return Err(ChemError::InvalidStoichiometry("no real ICE equilibrium root"));
        }
        let sq = sqrt_f64(disc.max(0.0));
        candidates.push((-b + sq) / (2.0 * a));
        candidates.push((-b - sq) / (2.0 * a));
    }

    for x in candidates {
        if x >= min_x - 1e-12 && x <= max_x + 1e-12 {
            let ea = (c0_a - x).max(0.0);
            let eb = (c0_b - x).max(0.0);
            let ec = (c0_c + x).max(0.0);
            let ed = (c0_d + x).max(0.0);
            if ea > 0.0 && eb > 0.0 {
                return Ok(IceResult4 {
                    x,
                    eq_a: ea,
                    eq_b: eb,
                    eq_c: ec,
                    eq_d: ed,
                });
            }
        }
    }
    Err(ChemError::InvalidStoichiometry(
        "ICE equilibrium yields non-physical concentration",
    ))
}

/// Arrhenius rate ratio `k2 / k1 = exp((Ea / R) * (1/T1 - 1/T2))`, `Ea` in `kJ/mol`, `T` in `K`.
pub fn arrhenius_rate_ratio(
    ea_kj_mol: f64,
    t1_k: f64,
    t2_k: f64,
) -> Result<f64, ChemError> {
    if !ea_kj_mol.is_finite()
        || !t1_k.is_finite()
        || !t2_k.is_finite()
        || ea_kj_mol < 0.0
        || t1_k <= 0.0
        || t2_k <= 0.0
    {
        return Err(ChemError::InvalidStoichiometry(
            "Arrhenius requires Ea >= 0 and T1, T2 > 0 K",
        ));
    }
    let arg = (ea_kj_mol / R_KJ_MOL_K) * (1.0 / t1_k - 1.0 / t2_k);
    exp_f64(arg).ok_or(ChemError::InvalidStoichiometry(
        "Arrhenius rate ratio overflowed f64 range",
    ))
}

/// Clausius–Clapeyron vapor pressure `P2 = P1 * exp((dH_vap / R) * (1/T1 - 1/T2))`.
pub fn clausius_clapeyron_p2(
    p1: f64,
    dh_vap_kj_mol: f64,
    t1_k: f64,
    t2_k: f64,
) -> Result<f64, ChemError> {
    if !p1.is_finite() || p1 <= 0.0 {
        return Err(ChemError::InvalidStoichiometry("P1 must be positive"));
    }
    let ratio = arrhenius_rate_ratio(dh_vap_kj_mol, t1_k, t2_k)?;
    Ok(p1 * ratio)
}

#[derive(Debug, Clone, PartialEq)]
pub struct FaradayResult {
    pub charge_c: f64,
    pub moles_e: f64,
    pub moles_deposited: f64,
    pub mass_deposited_g: f64,
}

/// Faraday electrolysis law: `m = (I * t / F) * (M / n)`.
pub fn faraday_electrolysis(
    current_a: f64,
    time_s: f64,
    n_electrons: u32,
    molar_mass_g_mol: f64,
) -> Result<FaradayResult, ChemError> {
    if !current_a.is_finite()
        || !time_s.is_finite()
        || !molar_mass_g_mol.is_finite()
        || current_a < 0.0
        || time_s < 0.0
        || n_electrons == 0
        || molar_mass_g_mol <= 0.0
    {
        return Err(ChemError::InvalidStoichiometry(
            "Faraday law requires I >= 0, t >= 0, n >= 1, M > 0",
        ));
    }
    let charge_c = current_a * time_s;
    let moles_e = charge_c / FARADAY_C_MOL;
    let moles_deposited = moles_e / f64::from(n_electrons);
    let mass_deposited_g = moles_deposited * molar_mass_g_mol;
    Ok(FaradayResult {
        charge_c,
        moles_e,
        moles_deposited,
        mass_deposited_g,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct DiproticPhResult {
    pub ph: f64,
    pub h_plus_m: f64,
    pub ha_minus_m: f64,
    pub a2_minus_m: f64,
}

/// Diprotic weak acid `H2A` pH solving `[H+]^2 + Ka1*[H+] - Ka1*C = 0` for the first step
/// plus second ionization `HA- <-> H+ + A^2-` (`Ka2`).
pub fn diprotic_weak_acid_ph(
    conc_m: f64,
    ka1: f64,
    ka2: f64,
) -> Result<DiproticPhResult, ChemError> {
    if !conc_m.is_finite()
        || !ka1.is_finite()
        || !ka2.is_finite()
        || conc_m <= 0.0
        || ka1 <= 0.0
        || ka2 <= 0.0
    {
        return Err(ChemError::InvalidStoichiometry(
            "diprotic acid requires C, Ka1, Ka2 > 0",
        ));
    }
    let x1 = 0.5 * (-ka1 + sqrt_f64(ka1 * ka1 + 4.0 * ka1 * conc_m));
    let ha_init = x1;
    // Exact quadratic for 2nd step: (x1 + y)*y / (ha_init - y) = Ka2
    let b = x1 + ka2;
    let c = -ka2 * ha_init;
    let y = 0.5 * (-b + sqrt_f64(b * b - 4.0 * c));
    let h_plus_m = x1 + y;
    let ha_minus_m = (ha_init - y).max(0.0);
    let a2_minus_m = y.max(0.0);
    let ph = -(ln_f64(h_plus_m).ok_or(ChemError::InvalidStoichiometry("invalid [H+]"))?
        / core::f64::consts::LN_10);
    Ok(DiproticPhResult {
        ph,
        h_plus_m,
        ha_minus_m,
        a2_minus_m,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmilesAnalysis {
    pub hill_formula: String,
    pub atoms: Vec<(u8, u32)>,
    pub charge: i32,
    pub molar_mass_g_mol: ExactRat,
    pub ring_count: u32,
    pub ihd: ExactRat,
}

#[derive(Debug, Clone)]
struct SmilesAtom {
    z: u8,
    aromatic: bool,
    explicit_h: Option<u32>,
    charge: i32,
    bond_half_sum: u32,
    bracketed: bool,
}

fn atom_z_from_sym(sym: &str) -> Option<(u8, bool)> {
    match sym {
        "b" => Some((5, true)),
        "c" => Some((6, true)),
        "n" => Some((7, true)),
        "o" => Some((8, true)),
        "p" => Some((15, true)),
        "s" => Some((16, true)),
        "H" => Some((1, false)),
        "B" => Some((5, false)),
        "C" => Some((6, false)),
        "N" => Some((7, false)),
        "O" => Some((8, false)),
        "F" => Some((9, false)),
        "P" => Some((15, false)),
        "S" => Some((16, false)),
        "Cl" => Some((17, false)),
        "Br" => Some((35, false)),
        "I" => Some((53, false)),
        _ => crate::periodic::element_by_symbol(sym).map(|e| (e.z, false)),
    }
}

fn implicit_h_for_atom(z: u8, aromatic: bool, bond_half_sum: u32, bracketed: bool, explicit_h: Option<u32>) -> u32 {
    if bracketed {
        return explicit_h.unwrap_or(0);
    }
    let val_halfs: &[u32] = match z {
        5 => &[6],           // B: 3
        6 => &[8],           // C: 4
        7 => &[6],           // N: 3 (aromatic n with 2 arom bonds = 6 half -> 0 H)
        8 => &[4],           // O: 2
        15 => &[6, 10],      // P: 3, 5
        16 => &[4, 8, 12],   // S: 2, 4, 6
        9 | 17 | 35 | 53 => &[2], // F, Cl, Br, I: 1
        _ => return 0,
    };
    let _ = aromatic;
    let target_half = val_halfs
        .iter()
        .copied()
        .find(|&v| v >= bond_half_sum)
        .unwrap_or(*val_halfs.last().unwrap_or(&0));
    target_half.saturating_sub(bond_half_sum) / 2
}

/// Parse an organic SMILES string into its canonical Hill molecular formula, exact molar mass
/// (`ExactRat`), ring count, and Index of Hydrogen Deficiency (`IHD`).
pub fn parse_smiles_formula(smiles: &str, budget: &mut Budget) -> Result<SmilesAnalysis, ChemError> {
    let bytes = smiles.trim().as_bytes();
    if bytes.is_empty() {
        return Err(ChemError::ParseError(String::from("empty SMILES string")));
    }

    let mut atoms: Vec<SmilesAtom> = Vec::new();
    let mut stack: Vec<Option<usize>> = Vec::new();
    let mut prev_atom: Option<usize> = None;
    let mut pending_bond: Option<u32> = None; // half-order units: 2=single, 4=double, 6=triple, 3=aromatic
    let mut rings: Vec<(u16, usize, Option<u32>)> = Vec::new();
    let mut ring_count: u32 = 0;

    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'-' | b'/' | b'\\' => {
                pending_bond = Some(2);
                i += 1;
            }
            b'=' => {
                pending_bond = Some(4);
                i += 1;
            }
            b'#' => {
                pending_bond = Some(6);
                i += 1;
            }
            b':' => {
                pending_bond = Some(3);
                i += 1;
            }
            b'.' => {
                prev_atom = None;
                pending_bond = None;
                i += 1;
            }
            b'(' => {
                stack.push(prev_atom);
                i += 1;
            }
            b')' => {
                prev_atom = stack.pop().ok_or_else(|| ChemError::ParseError(String::from("unmatched ')'")))?;
                pending_bond = None;
                i += 1;
            }
            b'%' | b'0'..=b'9' => {
                let cur = prev_atom.ok_or_else(|| ChemError::ParseError(String::from("ring digit without preceding atom")))?;
                let ring_num: u16 = if b == b'%' {
                    if i + 2 >= bytes.len() || !bytes[i + 1].is_ascii_digit() || !bytes[i + 2].is_ascii_digit() {
                        return Err(ChemError::ParseError(String::from("invalid %dd ring closure")));
                    }
                    let v = u16::from(bytes[i + 1] - b'0') * 10 + u16::from(bytes[i + 2] - b'0');
                    i += 3;
                    v
                } else {
                    let v = u16::from(b - b'0');
                    i += 1;
                    v
                };
                if let Some(pos) = rings.iter().position(|&(rn, _, _)| rn == ring_num) {
                    let (_, open_idx, open_bond) = rings.remove(pos);
                    let default_bo = if atoms[cur].aromatic && atoms[open_idx].aromatic {
                        3
                    } else {
                        2
                    };
                    let bo = pending_bond.or(open_bond).unwrap_or(default_bo);
                    atoms[cur].bond_half_sum += bo;
                    atoms[open_idx].bond_half_sum += bo;
                    pending_bond = None;
                    ring_count += 1;
                } else {
                    rings.push((ring_num, cur, pending_bond));
                    pending_bond = None;
                }
            }
            b'[' => {
                i += 1;
                let close = bytes[i..]
                    .iter()
                    .position(|&c| c == b']')
                    .ok_or_else(|| ChemError::ParseError(String::from("unclosed '[' in SMILES")))?;
                let inside = core::str::from_utf8(&bytes[i..i + close])
                    .map_err(|_| ChemError::ParseError(String::from("invalid UTF-8 inside bracket")))?;
                i += close + 1;
                let atom = parse_bracket_atom(inside)?;
                let idx = atoms.len();
                let cur_arom = atom.aromatic;
                atoms.push(atom);
                if let Some(p) = prev_atom {
                    let bo = pending_bond.unwrap_or(if cur_arom && atoms[p].aromatic { 3 } else { 2 });
                    atoms[p].bond_half_sum += bo;
                    atoms[idx].bond_half_sum += bo;
                }
                pending_bond = None;
                prev_atom = Some(idx);
            }
            _ => {
                // Organic subset atom (`Cl`, `Br`, or 1-char `B,C,N,O,P,S,F,I,b,c,n,o,p,s`)
                let two_char = if i + 1 < bytes.len() {
                    match &bytes[i..i + 2] {
                        b"Cl" => Some(("Cl", 2)),
                        b"Br" => Some(("Br", 2)),
                        _ => None,
                    }
                } else {
                    None
                };
                let (sym, step) = if let Some((s, len)) = two_char {
                    (s, len)
                } else {
                    let s = core::str::from_utf8(&bytes[i..i + 1])
                        .map_err(|_| ChemError::ParseError(String::from("invalid SMILES char")))?;
                    (s, 1)
                };
                i += step;
                let (z, arom) = atom_z_from_sym(sym).ok_or_else(|| {
                    ChemError::UnknownElement(String::from(sym))
                })?;
                let idx = atoms.len();
                atoms.push(SmilesAtom {
                    z,
                    aromatic: arom,
                    explicit_h: None,
                    charge: 0,
                    bond_half_sum: 0,
                    bracketed: false,
                });
                if let Some(p) = prev_atom {
                    let bo = pending_bond.unwrap_or(if arom && atoms[p].aromatic { 3 } else { 2 });
                    atoms[p].bond_half_sum += bo;
                    atoms[idx].bond_half_sum += bo;
                }
                pending_bond = None;
                prev_atom = Some(idx);
            }
        }
    }

    if !stack.is_empty() {
        return Err(ChemError::ParseError(String::from("unclosed branch '('")));
    }
    if !rings.is_empty() {
        return Err(ChemError::ParseError(String::from("unclosed ring closure digit")));
    }

    let mut counts: BTreeMap<u8, u32> = BTreeMap::new();
    let mut total_charge = 0i32;
    for a in &atoms {
        check_atom_valence(a.z, a.charge, a.bond_half_sum, a.explicit_h, a.bracketed)?;
        *counts.entry(a.z).or_insert(0) += 1;
        let h_cnt = implicit_h_for_atom(a.z, a.aromatic, a.bond_half_sum, a.bracketed, a.explicit_h);
        if h_cnt > 0 {
            *counts.entry(1).or_insert(0) += h_cnt;
        }
        total_charge += a.charge;
    }

    // Build canonical Hill formula (C first, then H, then alphabetical element symbols)
    let mut atom_list: Vec<(u8, u32)> = counts.iter().map(|(&z, &c)| (z, c)).collect();
    atom_list.sort_by(|(za, _), (zb, _)| hill_ord(*za).cmp(&hill_ord(*zb)));

    let mut hill = String::new();
    for &(z, cnt) in &atom_list {
        let sym = element_by_z(z).map_or("?", |e| e.symbol);
        hill.push_str(sym);
        if cnt > 1 {
            hill.push_str(&format!("{cnt}"));
        }
    }
    if total_charge != 0 {
        if total_charge == 1 {
            hill.push_str("^+");
        } else if total_charge == -1 {
            hill.push_str("^-");
        } else if total_charge > 1 {
            hill.push_str(&format!("^{total_charge}+"));
        } else {
            hill.push_str(&format!("^{}-", -total_charge));
        }
    }

    let mut mass = ExactRat::zero();
    for &(z, cnt) in &atom_list {
        let el = element_by_z(z).ok_or_else(|| ChemError::UnknownElement(format!("Z={z}")))?;
        let em = el.molar_mass_rat(budget)?;
        mass = mass.add(&em.mul(&ExactRat::from_i64(i64::from(cnt)), budget)?, budget)?;
    }

    // IHD = (2*C + 2 + N + P - H - (F + Cl + Br + I)) / 2
    let c_cnt = i64::from(counts.get(&6).copied().unwrap_or(0));
    let h_cnt = i64::from(counts.get(&1).copied().unwrap_or(0));
    let n_cnt = i64::from(counts.get(&7).copied().unwrap_or(0) + counts.get(&15).copied().unwrap_or(0));
    let x_cnt = i64::from(
        counts.get(&9).copied().unwrap_or(0)
            + counts.get(&17).copied().unwrap_or(0)
            + counts.get(&35).copied().unwrap_or(0)
            + counts.get(&53).copied().unwrap_or(0),
    );
    let ihd_num = 2 * c_cnt + 2 + n_cnt - h_cnt - x_cnt;
    let ihd = ExactRat::new(ExactInt::from_i64(ihd_num), ExactInt::from_i64(2), budget)?;

    Ok(SmilesAnalysis {
        hill_formula: hill,
        atoms: atom_list,
        charge: total_charge,
        molar_mass_g_mol: mass,
        ring_count,
        ihd,
    })
}

fn hill_ord(z: u8) -> (u8, &'static str) {
    match z {
        6 => (0, "C"),
        1 => (1, "H"),
        other => (2, element_by_z(other).map_or("~", |e| e.symbol)),
    }
}

fn parse_bracket_atom(inside: &str) -> Result<SmilesAtom, ChemError> {
    let bytes = inside.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1; // optional isotope prefix
    }
    if i >= bytes.len() {
        return Err(ChemError::ParseError(format!("missing atom in [{inside}]")));
    }
    let sym_start = i;
    i += 1;
    if i < bytes.len() && bytes[i].is_ascii_lowercase() && !matches!(&bytes[sym_start..=i], b"nH" | b"cH") {
        // Two-letter element like Fe, Cl, Br, Al, Na, Rh, Th, Bh, Nh; avoid swallowing `H` in `[nH]`
        if element_by_symbol_ascii(&bytes[sym_start..=i]) {
            i += 1;
        }
    }
    let sym = core::str::from_utf8(&bytes[sym_start..i])
        .map_err(|_| ChemError::ParseError(String::from("invalid symbol in bracket")))?;
    let (z, aromatic) = atom_z_from_sym(sym).ok_or_else(|| ChemError::UnknownElement(String::from(sym)))?;

    while i < bytes.len() && bytes[i] == b'@' {
        i += 1;
    }

    let mut explicit_h = None;
    if i < bytes.len() && bytes[i] == b'H' {
        i += 1;
        let h_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let h_val = if i > h_start {
            core::str::from_utf8(&bytes[h_start..i])
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1)
        } else {
            1
        };
        explicit_h = Some(h_val);
    }

    let mut charge = 0i32;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        let sign = if bytes[i] == b'+' { 1 } else { -1 };
        i += 1;
        if i < bytes.len() && bytes[i].is_ascii_digit() {
            let c_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let mag = core::str::from_utf8(&bytes[c_start..i])
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(1);
            charge = sign * mag;
        } else {
            let mut cnt = 1i32;
            while i < bytes.len() && bytes[i] == if sign > 0 { b'+' } else { b'-' } {
                cnt += 1;
                i += 1;
            }
            charge = sign * cnt;
        }
    }

    Ok(SmilesAtom {
        z,
        aromatic,
        explicit_h,
        charge,
        bond_half_sum: 0,
        bracketed: true,
    })
}

fn element_by_symbol_ascii(pair: &[u8]) -> bool {
    core::str::from_utf8(pair)
        .ok()
        .is_some_and(|s| crate::periodic::element_by_symbol(s).is_some())
}

/// Reject chemically impossible hypervalent atoms (e.g., pentavalent C, trivalent neutral O,
/// divalent neutral F, divalent H). Bond sum is in half-bond units (single=2, aromatic=3,
/// double=4, triple=6).
pub(crate) fn check_atom_valence(
    z: u8,
    charge: i32,
    bond_half_sum: u32,
    explicit_h: Option<u32>,
    bracketed: bool,
) -> Result<(), ChemError> {
    let total_half = bond_half_sum.saturating_add(2 * explicit_h.unwrap_or(0));
    // RDKit-aligned odd valence rule for neutral unbracketed halogens Cl, Br, I: {1, 3, 5, 7}
    if matches!(z, 17 | 35 | 53) && charge == 0 && !bracketed {
        if total_half > 14 || (total_half > 0 && total_half % 4 != 2) {
            return Err(ChemError::InvalidStoichiometry(
                "impossible halogen valence (neutral Cl/Br/I must have odd valence 1, 3, 5, or 7)",
            ));
        }
        return Ok(());
    }
    let max_half: Option<u32> = match z {
        1 => Some(2),
        5 => Some(if charge == 0 && !bracketed { 6 } else { 8 }),
        6 => Some(8),
        7 => Some(if charge > 0 {
            8
        } else if charge < 0 {
            6
        } else {
            10
        }),
        8 => Some(if charge > 0 { 6 } else { 4 }),
        9 => Some(2),
        14 => Some(8),
        15 => Some(if charge < 0 { 12 } else { 10 }),
        16 => Some(12),
        _ => None,
    };
    if let Some(limit) = max_half
        && total_half > limit
    {
        return Err(ChemError::InvalidStoichiometry(
            "impossible atomic valence (bond order exceeds physical limit)",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod valence_tests {
    use super::*;

    #[test]
    fn smiles_formula_rejects_impossible_hypervalence() {
        let mut budget = Budget::default_native();
        for bad in ["C(C)(C)(C)(C)C", "C=O=C", "CFC", "CClC"] {
            assert!(parse_smiles_formula(bad, &mut budget).is_err(), "expected err for {bad}");
        }
        for ok_s in [
            "CCO",
            "Cc1ccccc1",
            "N[C@@H](C)C(=O)O",
            "[NH4+]",
            "[O-]C(=O)C",
            "C[N+](=O)[O-]",
            "[CH3+]",
            "[CH3-]",
            "[OH3+]",
            "[BH4-]",
            "O=S(=O)(O)O",
            "O=P(O)(O)O",
            "F[P-](F)(F)(F)F",
            "FS(F)(F)(F)F",
            "c1cc[nH]c1",
            "c1ccncc1",
            "C#[O+]",
            "[C-]#[N+]",
            "C=[N+]=[N-]",
            "O=Cl(=O)(=O)[O-]",
            "[O-][Cl+3]([O-])([O-])[O-]",
            "B(O)(O)O",
        ] {
            assert!(parse_smiles_formula(ok_s, &mut budget).is_ok(), "expected ok for {ok_s}");
        }
    }
}
