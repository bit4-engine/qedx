use alloc::vec::Vec;

use qedx_core::float_math::cos_f64;
use qedx_core::{Ball64, Budget, ExactInt, ExactRat};

use crate::formula::ChemError;
use crate::v06::R_KJ_MOL_K;

const PI: f64 = core::f64::consts::PI;

/// Boltzmann constant `k_B = 1.380649e-23 J/K` (exact SI 2019).
pub const K_BOLTZMANN_JK: f64 = 1.380_649e-23;
/// Planck constant `h = 6.62607015e-34 J*s` (exact SI 2019).
pub const H_PLANCK_JS: f64 = 6.626_070_15e-34;

#[derive(Debug, Clone, PartialEq)]
pub struct HuckelResult {
    pub n_atoms: usize,
    pub cyclic: bool,
    /// Dimensionless orbital energies `(E_k - alpha) / beta` sorted descending (most bonding first).
    pub x_levels: Vec<f64>,
    /// Total pi energy coefficient `(E_pi - N*alpha) / beta`.
    pub total_pi_beta: f64,
    /// Delocalization (resonance) energy coefficient in units of `beta`.
    pub deloc_energy_beta: f64,
    pub aromatic_class: &'static str,
}

/// Exact closed-form Hückel Molecular Orbital (HMO) eigenvalues and Hückel `4n+2` / `4n`
/// aromaticity classification for neutral linear polyenes and cyclic `[n]`-annulenes.
pub fn huckel_mo(n_atoms: usize, cyclic: bool) -> Result<HuckelResult, ChemError> {
    if !(2..=30).contains(&n_atoms) || (cyclic && n_atoms < 3) {
        return Err(ChemError::InvalidStoichiometry(
            "Huckel MO requires n_atoms in 2..=30 (cyclic requires >= 3)",
        ));
    }

    let mut x_levels = Vec::with_capacity(n_atoms);
    if cyclic {
        for k in 0..n_atoms {
            let angle = (2.0 * PI * (k as f64)) / (n_atoms as f64);
            let mut val = 2.0 * cos_f64(angle);
            if val.abs() < 1e-13 {
                val = 0.0;
            }
            x_levels.push(val);
        }
    } else {
        for k in 1..=n_atoms {
            let angle = (PI * (k as f64)) / ((n_atoms + 1) as f64);
            let mut val = 2.0 * cos_f64(angle);
            if val.abs() < 1e-13 {
                val = 0.0;
            }
            x_levels.push(val);
        }
    }
    x_levels.sort_by(|a, b| b.partial_cmp(a).unwrap_or(core::cmp::Ordering::Equal));

    // Fill `n_atoms` pi electrons (2 per orbital from lowest energy / highest x_k)
    let mut rem_e = n_atoms;
    let mut total_pi_beta = 0.0_f64;
    for &xk in &x_levels {
        if rem_e == 0 {
            break;
        }
        let occ = rem_e.min(2) as f64;
        total_pi_beta += occ * xk;
        rem_e -= occ as usize;
    }

    let localized_ref = if n_atoms.is_multiple_of(2) {
        n_atoms as f64
    } else {
        (n_atoms - 1) as f64
    };
    let mut deloc_energy_beta = total_pi_beta - localized_ref;
    if deloc_energy_beta.abs() < 1e-12 {
        deloc_energy_beta = 0.0;
    }

    let aromatic_class = if !cyclic {
        "non-aromatic"
    } else if n_atoms % 4 == 2 {
        "aromatic"
    } else if n_atoms.is_multiple_of(4) {
        "anti-aromatic"
    } else {
        "radical/non-aromatic"
    };

    Ok(HuckelResult {
        n_atoms,
        cyclic,
        x_levels,
        total_pi_beta,
        deloc_energy_beta,
        aromatic_class,
    })
}

struct CharTable {
    order: i64,
    class_sizes: &'static [i64],
    irreps: &'static [(&'static str, &'static [i64])],
}

const C2V_TABLE: CharTable = CharTable {
    order: 4,
    class_sizes: &[1, 1, 1, 1],
    irreps: &[
        ("A1", &[1, 1, 1, 1]),
        ("A2", &[1, 1, -1, -1]),
        ("B1", &[1, -1, 1, -1]),
        ("B2", &[1, -1, -1, 1]),
    ],
};

const C3V_TABLE: CharTable = CharTable {
    order: 6,
    class_sizes: &[1, 2, 3],
    irreps: &[
        ("A1", &[1, 1, 1]),
        ("A2", &[1, 1, -1]),
        ("E", &[2, -1, 0]),
    ],
};

const D2H_TABLE: CharTable = CharTable {
    order: 8,
    class_sizes: &[1, 1, 1, 1, 1, 1, 1, 1],
    irreps: &[
        ("Ag", &[1, 1, 1, 1, 1, 1, 1, 1]),
        ("B1g", &[1, 1, -1, -1, 1, 1, -1, -1]),
        ("B2g", &[1, -1, 1, -1, 1, -1, 1, -1]),
        ("B3g", &[1, -1, -1, 1, 1, -1, -1, 1]),
        ("Au", &[1, 1, 1, 1, -1, -1, -1, -1]),
        ("B1u", &[1, 1, -1, -1, -1, -1, 1, 1]),
        ("B2u", &[1, -1, 1, -1, -1, 1, -1, 1]),
        ("B3u", &[1, -1, -1, 1, -1, 1, 1, -1]),
    ],
};

const D3H_TABLE: CharTable = CharTable {
    order: 12,
    class_sizes: &[1, 2, 3, 1, 2, 3],
    irreps: &[
        ("A1'", &[1, 1, 1, 1, 1, 1]),
        ("A2'", &[1, 1, -1, 1, 1, -1]),
        ("E'", &[2, -1, 0, 2, -1, 0]),
        ("A1''", &[1, 1, 1, -1, -1, -1]),
        ("A2''", &[1, 1, -1, -1, -1, 1]),
        ("E''", &[2, -1, 0, -2, 1, 0]),
    ],
};

const TD_TABLE: CharTable = CharTable {
    order: 24,
    class_sizes: &[1, 8, 3, 6, 6],
    irreps: &[
        ("A1", &[1, 1, 1, 1, 1]),
        ("A2", &[1, 1, 1, -1, -1]),
        ("E", &[2, -1, 2, 0, 0]),
        ("T1", &[3, 0, -1, 1, -1]),
        ("T2", &[3, 0, -1, -1, 1]),
    ],
};

// Classes: E(1), 8C3(8), 6C2(6), 6C4(6), 3C2'(3), i(1), 6S4(6), 8S6(8), 3sh(3), 6sd(6)
const OH_TABLE: CharTable = CharTable {
    order: 48,
    class_sizes: &[1, 8, 6, 6, 3, 1, 6, 8, 3, 6],
    irreps: &[
        ("A1g", &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        ("A2g", &[1, 1, -1, -1, 1, 1, -1, 1, 1, -1]),
        ("Eg", &[2, -1, 0, 0, 2, 2, 0, -1, 2, 0]),
        ("T1g", &[3, 0, -1, 1, -1, 3, 1, 0, -1, -1]),
        ("T2g", &[3, 0, 1, -1, -1, 3, -1, 0, -1, 1]),
        ("A1u", &[1, 1, 1, 1, 1, -1, -1, -1, -1, -1]),
        ("A2u", &[1, 1, -1, -1, 1, -1, 1, -1, -1, 1]),
        ("Eu", &[2, -1, 0, 0, 2, -2, 0, 1, -2, 0]),
        ("T1u", &[3, 0, -1, 1, -1, -3, -1, 0, 1, 1]),
        ("T2u", &[3, 0, 1, -1, -1, -3, 1, 0, 1, -1]),
    ],
};

/// Exact Great Orthogonality Theorem reduction of a reducible representation `Gamma`
/// onto irreducible representations of point group `C2v`, `C3v`, `D2h`, `D3h`, `Td`, or `Oh`.
pub fn point_group_reduce(
    group: &str,
    reducible_chars: &[i64],
) -> Result<Vec<(&'static str, ExactRat)>, ChemError> {
    let table = match group.trim().to_ascii_lowercase().as_str() {
        "c2v" => &C2V_TABLE,
        "c3v" => &C3V_TABLE,
        "d2h" => &D2H_TABLE,
        "d3h" => &D3H_TABLE,
        "td" => &TD_TABLE,
        "oh" => &OH_TABLE,
        _ => {
            return Err(ChemError::ParseError(alloc::format!(
                "unsupported point group '{group}' (expected C2v, C3v, D2h, D3h, Td, Oh)"
            )));
        }
    };
    if reducible_chars.len() != table.class_sizes.len() {
        return Err(ChemError::InvalidStoichiometry(
            "reducible character vector length does not match conjugacy classes",
        ));
    }
    let mut budget = Budget::default_native();
    let order_int = ExactInt::from_i64(table.order);
    let mut out = Vec::with_capacity(table.irreps.len());
    for &(label, chars) in table.irreps {
        let mut dot = 0i128;
        for i in 0..table.class_sizes.len() {
            dot += i128::from(table.class_sizes[i])
                * i128::from(reducible_chars[i])
                * i128::from(chars[i]);
        }
        if dot % i128::from(table.order) != 0 || dot < 0 {
            return Err(ChemError::InvalidStoichiometry(
                "invalid reducible characters (non-integer or negative irrep multiplicity)",
            ));
        }
        let mult = ExactRat::new(
            ExactInt::from_i64(dot as i64),
            order_int.clone(),
            &mut budget,
        )?;
        if !mult.is_zero() {
            out.push((label, mult));
        }
    }
    Ok(out)
}

/// Rigorous `Ball64` Eyring transition-state rate constant `k = (k_B * T / h) * exp(-ΔG‡ / (R * T))` (`s^-1`).
pub fn eyring_rate_ball(temp_k: f64, delta_g_dagger_kj: f64) -> Result<Ball64, ChemError> {
    if !temp_k.is_finite() || temp_k <= 0.0 || !delta_g_dagger_kj.is_finite() {
        return Err(ChemError::InvalidStoichiometry(
            "Eyring equation requires finite T > 0 and finite delta_G_dagger",
        ));
    }
    let kb = Ball64::from_f64(K_BOLTZMANN_JK)?;
    let h = Ball64::from_f64(H_PLANCK_JS)?;
    let t = Ball64::from_f64(temp_k)?;
    let r_gas = Ball64::from_f64(R_KJ_MOL_K * 1000.0)?;
    let dg_j = Ball64::from_f64(delta_g_dagger_kj)?.mul(Ball64::from_f64(1000.0)?)?;
    let pre = kb.mul(t)?.div(h)?;
    let arg = (dg_j.div(r_gas.mul(t)?)?).neg();
    Ok(pre.mul(arg.exp()?)?)
}

/// Exact rational Michaelis-Menten initial velocity `v = Vmax * [S] / (Km + [S])`.
pub fn michaelis_menten_rate(
    vmax: &ExactRat,
    km: &ExactRat,
    substrate: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, ChemError> {
    if vmax.is_neg() || km.is_neg() || km.is_zero() || substrate.is_neg() {
        return Err(ChemError::InvalidStoichiometry(
            "Michaelis-Menten requires Vmax >= 0, Km > 0, [S] >= 0",
        ));
    }
    let num = vmax.mul(substrate, budget)?;
    let den = km.add(substrate, budget)?;
    Ok(num.div(&den, budget)?)
}

/// Exact rational Lindemann-Hinshelwood unimolecular effective rate constant:
/// `k_uni = (k1 * k2 * [M]) / (k_{-1} * [M] + k2)`.
pub fn lindemann_k_uni(
    k1: &ExactRat,
    k_m1: &ExactRat,
    k2: &ExactRat,
    m_conc: &ExactRat,
    budget: &mut Budget,
) -> Result<ExactRat, ChemError> {
    if k1.is_neg() || k_m1.is_neg() || k2.is_neg() || m_conc.is_neg() {
        return Err(ChemError::InvalidStoichiometry(
            "Lindemann rate constants and [M] must be non-negative",
        ));
    }
    let num = k1.mul(k2, budget)?.mul(m_conc, budget)?;
    let den = k_m1.mul(m_conc, budget)?.add(k2, budget)?;
    if den.is_zero() {
        return Err(ChemError::InvalidStoichiometry("Lindemann denominator is zero"));
    }
    Ok(num.div(&den, budget)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn huckel_benzene_and_cyclobutadiene() {
        let benz = huckel_mo(6, true).unwrap();
        assert_eq!(benz.aromatic_class, "aromatic");
        assert!((benz.total_pi_beta - 8.0).abs() < 1e-10);
        assert!((benz.deloc_energy_beta - 2.0).abs() < 1e-10);

        let cbd = huckel_mo(4, true).unwrap();
        assert_eq!(cbd.aromatic_class, "anti-aromatic");
        assert!((cbd.deloc_energy_beta - 0.0).abs() < 1e-10);

        let buta = huckel_mo(4, false).unwrap();
        assert_eq!(buta.aromatic_class, "non-aromatic");
        assert!((buta.total_pi_beta - 4.47213595499958).abs() < 1e-9);
    }

    #[test]
    fn point_group_and_kinetics_exact() {
        // H2O total 3N=9 coordinates in C2v: Gamma = [9, -1, 1, 3] = 3 A1 + 1 A2 + 2 B1 + 3 B2
        let red = point_group_reduce("C2v", &[9, -1, 1, 3]).unwrap();
        assert_eq!(
            red,
            vec![
                ("A1", ExactRat::from_i64(3)),
                ("A2", ExactRat::from_i64(1)),
                ("B1", ExactRat::from_i64(2)),
                ("B2", ExactRat::from_i64(3)),
            ]
        );

        let mut budget = Budget::default_native();
        let v = michaelis_menten_rate(
            &ExactRat::from_i64(10),
            &ExactRat::from_i64(4),
            &ExactRat::from_i64(6),
            &mut budget,
        )
        .unwrap();
        assert_eq!(v, ExactRat::from_i64(6));

        let k_eyr = eyring_rate_ball(298.15, 75.0).unwrap();
        assert!(k_eyr.mid > 0.4 && k_eyr.mid < 0.5);
    }

    #[test]
    fn all_six_point_group_tables_satisfy_great_orthogonality() {
        let all_tables = [
            ("C2v", &C2V_TABLE),
            ("C3v", &C3V_TABLE),
            ("D2h", &D2H_TABLE),
            ("D3h", &D3H_TABLE),
            ("Td", &TD_TABLE),
            ("Oh", &OH_TABLE),
        ];
        for (name, tbl) in all_tables {
            let class_sum: i64 = tbl.class_sizes.iter().sum();
            assert_eq!(class_sum, tbl.order, "{name} class sizes sum mismatch");
            for (i, (li, ci)) in tbl.irreps.iter().enumerate() {
                for (j, (lj, cj)) in tbl.irreps.iter().enumerate() {
                    let dot: i64 = tbl
                        .class_sizes
                        .iter()
                        .zip(ci.iter().zip(cj.iter()))
                        .map(|(&g, (&a, &b))| g * a * b)
                        .sum();
                    let expected = if i == j { tbl.order } else { 0 };
                    assert_eq!(dot, expected, "{name}: <{li}, {lj}> = {dot} != {expected}");
                }
            }
        }
        // Oh octahedral 6-sigma representation -> A1g + Eg + T1u
        let oh = point_group_reduce("Oh", &[6, 0, 0, 2, 2, 0, 0, 0, 4, 2]).unwrap();
        assert_eq!(
            oh,
            vec![
                ("A1g", ExactRat::one()),
                ("Eg", ExactRat::one()),
                ("T1u", ExactRat::one()),
            ]
        );
    }
}
