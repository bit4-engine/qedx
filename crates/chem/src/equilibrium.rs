use alloc::string::String;

use qedx_core::ExactRat;

use crate::formula::ChemError;

#[derive(Debug, Clone, PartialEq)]
pub struct PhResult {
    pub h_plus_m: f64,
    pub ph: f64,
    pub poh: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EquilibriumShift {
    Forward,
    Reverse,
    AtEquilibrium,
}

pub fn ph_strong_acid(conc_m: f64) -> Result<PhResult, ChemError> {
    if !conc_m.is_finite() || conc_m <= 0.0 {
        return Err(ChemError::InvalidStoichiometry(
            "concentration must be strictly positive",
        ));
    }
    // Exact charge balance with water autoionization for dilute regimes (C < 1e-4 M);
    // at C >= 1e-4 M preserve textbook stoichiometry without 1e-9 pH drift.
    let kw = 1e-14_f64;
    let h_plus = if conc_m >= 1e-4 {
        conc_m
    } else {
        0.5 * (conc_m + sqrt_f64(conc_m * conc_m + 4.0 * kw))
    };
    let ph = -log10_f64(h_plus)?;
    Ok(PhResult {
        h_plus_m: h_plus,
        ph,
        poh: 14.0 - ph,
    })
}

pub fn ph_strong_base(conc_m: f64) -> Result<PhResult, ChemError> {
    if !conc_m.is_finite() || conc_m <= 0.0 {
        return Err(ChemError::InvalidStoichiometry(
            "concentration must be strictly positive",
        ));
    }
    let kw = 1e-14_f64;
    let oh_minus = if conc_m >= 1e-4 {
        conc_m
    } else {
        0.5 * (conc_m + sqrt_f64(conc_m * conc_m + 4.0 * kw))
    };
    let poh = -log10_f64(oh_minus)?;
    let ph = 14.0 - poh;
    let h_plus = kw / oh_minus;
    Ok(PhResult {
        h_plus_m: h_plus,
        ph,
        poh,
    })
}

/// Exact quadratic monoprotic weak-acid equilibrium `x^2 + Ka*x - Ka*C = 0`
/// (valid even for dilute or moderately strong weak acids).
pub fn ph_weak_acid(conc_m: f64, ka: f64) -> Result<PhResult, ChemError> {
    if !conc_m.is_finite() || conc_m <= 0.0 || !ka.is_finite() || ka <= 0.0 {
        return Err(ChemError::InvalidStoichiometry(
            "weak acid concentration and Ka must be strictly positive",
        ));
    }
    let disc = ka * ka + 4.0 * ka * conc_m;
    let h_plus = 0.5 * (-ka + sqrt_f64(disc));
    let ph = -log10_f64(h_plus)?;
    Ok(PhResult {
        h_plus_m: h_plus,
        ph,
        poh: 14.0 - ph,
    })
}

/// Henderson-Hasselbalch buffer equation: `pH = pKa + log10([A-] / [HA])`.
pub fn buffer_ph(pka: f64, acid_m: f64, base_m: f64) -> Result<f64, ChemError> {
    if !pka.is_finite() || acid_m <= 0.0 || base_m <= 0.0 {
        return Err(ChemError::InvalidStoichiometry(
            "buffer concentrations must be strictly positive",
        ));
    }
    Ok(pka + log10_f64(base_m / acid_m)?)
}

/// Molar solubility `s` (in mol/L) of `M_m A_n(s) <-> m M^{n+} + n A^{m-}`:
/// `K_sp = m^m * n^n * s^(m+n)`.
pub fn molar_solubility_ksp(ksp: f64, m: u32, n: u32) -> Result<f64, ChemError> {
    if !ksp.is_finite() || ksp <= 0.0 || m == 0 || n == 0 {
        return Err(ChemError::InvalidStoichiometry(
            "Ksp > 0 and stoichiometric coefficients m, n >= 1 required",
        ));
    }
    let mut coeff = 1.0_f64;
    for _ in 0..m {
        coeff *= f64::from(m);
    }
    for _ in 0..n {
        coeff *= f64::from(n);
    }
    let total_pow = f64::from(m + n);
    let base = ksp / coeff;
    let ln_s = ln_f64(base)? / total_pow;
    exp_f64(ln_s)
}

pub fn predict_shift(q: &ExactRat, k: &ExactRat) -> Result<EquilibriumShift, ChemError> {
    if q.is_neg() || k.is_neg() || k.is_zero() {
        return Err(ChemError::InvalidStoichiometry(
            "reaction quotient Q >= 0 and equilibrium constant K > 0 required",
        ));
    }
    if q < k {
        Ok(EquilibriumShift::Forward)
    } else if q > k {
        Ok(EquilibriumShift::Reverse)
    } else {
        Ok(EquilibriumShift::AtEquilibrium)
    }
}

pub(crate) fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut g = if x >= 1.0 { x * 0.5 } else { 1.0 };
    for _ in 0..64 {
        let next = 0.5 * (g + x / g);
        if (next - g).abs() <= 1e-15 * next.abs().max(1.0) {
            return next;
        }
        g = next;
    }
    g
}

pub(crate) fn ln_f64(mut x: f64) -> Result<f64, ChemError> {
    if !x.is_finite() || x <= 0.0 {
        return Err(ChemError::ParseError(String::from("ln of non-positive float")));
    }
    let mut k = 0_i32;
    while x > 1.5 {
        x *= 0.5;
        k += 1;
    }
    while x < 0.5 {
        x *= 2.0;
        k -= 1;
    }
    let u = (x - 1.0) / (x + 1.0);
    let u2 = u * u;
    let mut term = u;
    let mut sum = u;
    for n in 1..=18 {
        term *= u2;
        sum += term / f64::from(2 * n + 1);
    }
    Ok(2.0 * sum + f64::from(k) * core::f64::consts::LN_2)
}

pub(crate) fn log10_f64(x: f64) -> Result<f64, ChemError> {
    Ok(ln_f64(x)? / core::f64::consts::LN_10)
}

pub(crate) fn exp_f64(x: f64) -> Result<f64, ChemError> {
    if !x.is_finite() || x.abs() > 700.0 {
        return Err(ChemError::ParseError(String::from("exp overflow")));
    }
    let ln2 = core::f64::consts::LN_2;
    let k_f = if x / ln2 >= 0.0 {
        ((x / ln2 + 0.5) as i32) as f64
    } else {
        ((x / ln2 - 0.5) as i32) as f64
    };
    let k = k_f as i32;
    let r = x - k_f * ln2;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for n in 1..=20 {
        term *= r / f64::from(n);
        sum += term;
    }
    let mut scale = 1.0_f64;
    if k >= 0 {
        for _ in 0..k {
            scale *= 2.0;
        }
    } else {
        for _ in 0..(-k) {
            scale *= 0.5;
        }
    }
    Ok(sum * scale)
}
