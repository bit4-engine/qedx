#![no_std]
#![warn(clippy::all)]

extern crate alloc;

use alloc::format;
use alloc::string::{String, ToString};
use core::fmt;

use qedx_core::{Budget, ExactRat, ExprId, QedxError};

/// 7-component SI dimensional exponent vector `[M, L, T, I, Θ, N, J]`:
/// Mass (kg), Length (m), Time (s), Electric Current (A), Temperature (K),
/// Amount of substance (mol), Luminous intensity (cd).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DimVec(pub [i8; 7]);

impl DimVec {
    pub const DIMENSIONLESS: Self = Self([0, 0, 0, 0, 0, 0, 0]);
    pub const MASS: Self = Self([1, 0, 0, 0, 0, 0, 0]);
    pub const LENGTH: Self = Self([0, 1, 0, 0, 0, 0, 0]);
    pub const TIME: Self = Self([0, 0, 1, 0, 0, 0, 0]);
    pub const CURRENT: Self = Self([0, 0, 0, 1, 0, 0, 0]);
    pub const TEMP: Self = Self([0, 0, 0, 0, 1, 0, 0]);
    pub const AMOUNT: Self = Self([0, 0, 0, 0, 0, 1, 0]);
    pub const LUMINOSITY: Self = Self([0, 0, 0, 0, 0, 0, 1]);

    pub const VELOCITY: Self = Self([0, 1, -1, 0, 0, 0, 0]);
    pub const ACCEL: Self = Self([0, 1, -2, 0, 0, 0, 0]);
    pub const AREA: Self = Self([0, 2, 0, 0, 0, 0, 0]);
    pub const VOLUME: Self = Self([0, 3, 0, 0, 0, 0, 0]);
    pub const FORCE: Self = Self([1, 1, -2, 0, 0, 0, 0]);
    pub const ENERGY: Self = Self([1, 2, -2, 0, 0, 0, 0]);
    pub const POWER: Self = Self([1, 2, -3, 0, 0, 0, 0]);
    pub const PRESSURE: Self = Self([1, -1, -2, 0, 0, 0, 0]);
    pub const CHARGE: Self = Self([0, 0, 1, 1, 0, 0, 0]);
    pub const VOLTAGE: Self = Self([1, 2, -3, -1, 0, 0, 0]);
    pub const RESISTANCE: Self = Self([1, 2, -3, -2, 0, 0, 0]);
    pub const FREQUENCY: Self = Self([0, 0, -1, 0, 0, 0, 0]);
    pub const MOLAR_MASS: Self = Self([1, 0, 0, 0, 0, -1, 0]);
    pub const CONCENTRATION: Self = Self([0, -3, 0, 0, 0, 1, 0]);
    pub const MOMENTUM: Self = Self([1, 1, -1, 0, 0, 0, 0]);

    pub fn checked_mul(self, rhs: Self) -> Result<Self, UnitError> {
        let mut out = [0i8; 7];
        for (dst, (&a, &b)) in out.iter_mut().zip(self.0.iter().zip(rhs.0.iter())) {
            *dst = a.checked_add(b).ok_or(UnitError::ExponentOverflow)?;
        }
        Ok(Self(out))
    }

    pub fn checked_div(self, rhs: Self) -> Result<Self, UnitError> {
        let mut out = [0i8; 7];
        for (dst, (&a, &b)) in out.iter_mut().zip(self.0.iter().zip(rhs.0.iter())) {
            *dst = a.checked_sub(b).ok_or(UnitError::ExponentOverflow)?;
        }
        Ok(Self(out))
    }

    pub fn checked_pow(self, exp: i8) -> Result<Self, UnitError> {
        let mut out = [0i8; 7];
        for (dst, &a) in out.iter_mut().zip(self.0.iter()) {
            *dst = a.checked_mul(exp).ok_or(UnitError::ExponentOverflow)?;
        }
        Ok(Self(out))
    }

    pub fn checked_div_scalar(self, d: i8) -> Result<Self, UnitError> {
        if d == 0 {
            return Err(UnitError::ExponentOverflow);
        }
        let mut out = [0i8; 7];
        for (dst, &a) in out.iter_mut().zip(self.0.iter()) {
            if a % d != 0 {
                return Err(UnitError::ExponentOverflow);
            }
            *dst = a / d;
        }
        Ok(Self(out))
    }

    #[inline]
    pub const fn is_dimensionless(self) -> bool {
        matches!(self.0, [0, 0, 0, 0, 0, 0, 0])
    }
}

impl fmt::Display for DimVec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const LABELS: [&str; 7] = ["M", "L", "T", "I", "Θ", "N", "J"];
        let mut first = true;
        for (i, &exp) in self.0.iter().enumerate() {
            if exp == 0 {
                continue;
            }
            if !first {
                write!(f, "·")?;
            }
            first = false;
            if exp == 1 {
                write!(f, "{}", LABELS[i])?;
            } else {
                write!(f, "{}^{}", LABELS[i], exp)?;
            }
        }
        if first {
            write!(f, "1")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnitError {
    Mismatch { expected: DimVec, found: DimVec },
    ExponentOverflow,
    AffineUnitArithmetic(String),
    UnknownUnit(String),
    Core(QedxError),
}

impl From<QedxError> for UnitError {
    fn from(e: QedxError) -> Self {
        Self::Core(e)
    }
}

impl fmt::Display for UnitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mismatch { expected, found } => {
                write!(f, "UnitMismatch: expected dimension {expected}, found {found}")
            }
            Self::ExponentOverflow => write!(f, "ExponentOverflow"),
            Self::AffineUnitArithmetic(sym) => {
                write!(f, "cannot combine affine-offset unit '{sym}' in compound expression")
            }
            Self::UnknownUnit(sym) => write!(f, "UnknownUnit: '{sym}'"),
            Self::Core(e) => write!(f, "{e}"),
        }
    }
}

/// Physical/chemical unit defined relative to coherent SI via `si_val = scale * val + offset`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit {
    pub symbol: String,
    pub dim: DimVec,
    pub scale: ExactRat,
    pub offset: ExactRat,
}

impl Unit {
    pub fn dimensionless() -> Self {
        Self {
            symbol: String::new(),
            dim: DimVec::DIMENSIONLESS,
            scale: ExactRat::one(),
            offset: ExactRat::zero(),
        }
    }

    pub fn is_affine(&self) -> bool {
        !self.offset.is_zero()
    }
}

/// Symbolic/exact expression tagged with a physical unit and optional sig-fig precision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quantity {
    pub value: ExprId,
    pub unit: Unit,
    pub sig_figs: Option<u8>,
}

/// Look up or parse a compound unit string such as `"m"`, `"km/h"`, `"m/s^2"`,
/// `"kg*m/s^2"`, `"N*m"`, `"°C"`, `"atm"`, `"eV"`, or `"g/mol"`.
pub fn lookup_unit(symbol: &str, budget: &mut Budget) -> Result<Unit, UnitError> {
    let mut trimmed = symbol.trim();
    while trimmed.starts_with('(')
        && trimmed.ends_with(')')
        && has_wrapping_parens(trimmed)
    {
        trimmed = trimmed[1..trimmed.len() - 1].trim();
    }
    if trimmed.is_empty() || trimmed == "1" {
        return Ok(Unit::dimensionless());
    }

    if let Some(u) = lookup_atomic(trimmed, budget)? {
        return Ok(u);
    }

    // Parse compound `num / den` or `a * b` (accepting `*` or `·`)
    if let Some((num_str, den_str)) = split_top_div(trimmed) {
        let num_u = lookup_unit(num_str, budget)?;
        let den_u = lookup_unit(den_str, budget)?;
        let mut combined = unit_div(&num_u, &den_u, budget)?;
        combined.symbol = trimmed.to_string();
        return Ok(combined);
    }

    lookup_product(trimmed, budget)
}

fn has_wrapping_parens(s: &str) -> bool {
    if !s.starts_with('(') || !s.ends_with(')') || s.len() < 2 {
        return false;
    }
    let mut depth = 0i32;
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 && idx + 1 < s.len() {
                    return false;
                }
                if depth < 0 {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}

fn split_top_div(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut last_top_slash = None;
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b'/' if depth == 0 => last_top_slash = Some(idx),
            _ => {}
        }
    }
    let idx = last_top_slash?;
    let (left, right) = s.split_at(idx);
    Some((left.trim(), right[1..].trim()))
}

fn lookup_product(s: &str, budget: &mut Budget) -> Result<Unit, UnitError> {
    let mut inner = s.trim();
    while inner.starts_with('(') && inner.ends_with(')') && inner.len() >= 2 {
        inner = inner[1..inner.len() - 1].trim();
    }
    if inner.is_empty() || inner == "1" {
        return Ok(Unit::dimensionless());
    }
    let normalized = inner.replace('·', "*");
    let parts: alloc::vec::Vec<&str> = normalized.split('*').map(str::trim).collect();
    if parts.len() == 1 {
        return lookup_factor(parts[0], budget);
    }
    let mut acc = lookup_factor(parts[0], budget)?;
    for &part in &parts[1..] {
        let u = lookup_factor(part, budget)?;
        acc = unit_mul(&acc, &u, budget)?;
    }
    acc.symbol = s.trim().to_string();
    Ok(acc)
}

fn lookup_factor(s: &str, budget: &mut Budget) -> Result<Unit, UnitError> {
    if let Some(idx) = s.find('^') {
        let (base_str, exp_str) = s.split_at(idx);
        let exp: i8 = exp_str[1..]
            .trim()
            .parse()
            .map_err(|_| UnitError::UnknownUnit(s.to_string()))?;
        let base = lookup_atomic(base_str.trim(), budget)?
            .ok_or_else(|| UnitError::UnknownUnit(base_str.trim().to_string()))?;
        let mut powered = unit_pow(&base, exp, budget)?;
        powered.symbol = s.trim().to_string();
        return Ok(powered);
    }
    lookup_atomic(s, budget)?.ok_or_else(|| UnitError::UnknownUnit(s.to_string()))
}

fn lookup_atomic(sym: &str, budget: &mut Budget) -> Result<Option<Unit>, UnitError> {
    // Exact temperature & special units first
    match sym {
        "K" => {
            return Ok(Some(unit_lin(sym, DimVec::TEMP, ExactRat::one())));
        }
        "C" | "°C" | "degC" => {
            // T(K) = 1 * T(°C) + 273.15 (= 5463/20)
            let offset = ExactRat::new(27315.into_exact(), 100.into_exact(), budget)?;
            return Ok(Some(Unit {
                symbol: sym.to_string(),
                dim: DimVec::TEMP,
                scale: ExactRat::one(),
                offset,
            }));
        }
        "F" | "°F" | "degF" => {
            // T(K) = (5/9) * T(°F) + 459.67 * 5/9 = (5/9) * T(°F) + 45967/180
            let scale = ExactRat::Small(5, 9);
            let offset = ExactRat::new(45967.into_exact(), 180.into_exact(), budget)?;
            return Ok(Some(Unit {
                symbol: sym.to_string(),
                dim: DimVec::TEMP,
                scale,
                offset,
            }));
        }
        "min" => return Ok(Some(unit_lin(sym, DimVec::TIME, ExactRat::from_i32(60)))),
        "h" | "hr" => return Ok(Some(unit_lin(sym, DimVec::TIME, ExactRat::from_i32(3600)))),
        "day" => return Ok(Some(unit_lin(sym, DimVec::TIME, ExactRat::from_i32(86400)))),
        "atm" => {
            return Ok(Some(unit_lin(
                sym,
                DimVec::PRESSURE,
                ExactRat::from_i32(101_325),
            )));
        }
        "bar" => {
            return Ok(Some(unit_lin(
                sym,
                DimVec::PRESSURE,
                ExactRat::from_i32(100_000),
            )));
        }
        "cal" => {
            // Thermochemical calorie = 4.184 J = 523/125 J
            let scale = ExactRat::new(4184.into_exact(), 1000.into_exact(), budget)?;
            return Ok(Some(unit_lin(sym, DimVec::ENERGY, scale)));
        }
        "kcal" => {
            let scale = ExactRat::from_i32(4184);
            return Ok(Some(unit_lin(sym, DimVec::ENERGY, scale)));
        }
        "eV" => {
            // Exact SI 2019 definition: 1 eV = 1.602176634e-19 J
            let scale = ExactRat::from_decimal_str("1.602176634e-19", budget)?;
            return Ok(Some(unit_lin(sym, DimVec::ENERGY, scale)));
        }
        "L" | "l" => {
            return Ok(Some(unit_lin(
                sym,
                DimVec::VOLUME,
                ExactRat::Small(1, 1000),
            )));
        }
        "mL" | "ml" => {
            return Ok(Some(unit_lin(
                sym,
                DimVec::VOLUME,
                ExactRat::Small(1, 1_000_000),
            )));
        }
        "g" => {
            return Ok(Some(unit_lin(
                sym,
                DimVec::MASS,
                ExactRat::Small(1, 1000),
            )));
        }
        "kg" => return Ok(Some(unit_lin(sym, DimVec::MASS, ExactRat::one()))),
        "mg" => {
            return Ok(Some(unit_lin(
                sym,
                DimVec::MASS,
                ExactRat::Small(1, 1_000_000),
            )));
        }
        "t" => return Ok(Some(unit_lin(sym, DimVec::MASS, ExactRat::from_i32(1000)))),
        _ => {}
    }

    // Try base units with optional SI prefix (note: mass uses g as gram-base handled above for mg/g/kg)
    if let Some((dim, base_scale)) = base_unit_info(sym) {
        return Ok(Some(unit_lin(sym, dim, base_scale)));
    }

    if let Some((prefix_scale, rest)) = strip_si_prefix(sym, budget)? {
        if let Some((dim, base_scale)) = base_unit_info(rest) {
            let scale = prefix_scale.mul(&base_scale, budget)?;
            return Ok(Some(unit_lin(sym, dim, scale)));
        }
        if rest == "L" || rest == "l" {
            let scale = prefix_scale.mul(&ExactRat::Small(1, 1000), budget)?;
            return Ok(Some(unit_lin(sym, DimVec::VOLUME, scale)));
        }
        if rest == "g" {
            let scale = prefix_scale.mul(&ExactRat::Small(1, 1000), budget)?;
            return Ok(Some(unit_lin(sym, DimVec::MASS, scale)));
        }
        if rest == "t" {
            let scale = prefix_scale.mul(&ExactRat::from_i32(1000), budget)?;
            return Ok(Some(unit_lin(sym, DimVec::MASS, scale)));
        }
    }

    Ok(None)
}

fn base_unit_info(sym: &str) -> Option<(DimVec, ExactRat)> {
    match sym {
        "m" => Some((DimVec::LENGTH, ExactRat::one())),
        "s" => Some((DimVec::TIME, ExactRat::one())),
        "A" => Some((DimVec::CURRENT, ExactRat::one())),
        "mol" => Some((DimVec::AMOUNT, ExactRat::one())),
        "cd" => Some((DimVec::LUMINOSITY, ExactRat::one())),
        "N" => Some((DimVec::FORCE, ExactRat::one())),
        "J" => Some((DimVec::ENERGY, ExactRat::one())),
        "W" => Some((DimVec::POWER, ExactRat::one())),
        "Pa" => Some((DimVec::PRESSURE, ExactRat::one())),
        "C" | "Coul" => Some((DimVec::CHARGE, ExactRat::one())),
        "V" => Some((DimVec::VOLTAGE, ExactRat::one())),
        "Ohm" | "ohm" | "Ohms" | "ohms" | "Ω" => Some((DimVec::RESISTANCE, ExactRat::one())),
        "Hz" | "hz" => Some((DimVec::FREQUENCY, ExactRat::one())),
        _ => None,
    }
}

fn strip_si_prefix<'a>(sym: &'a str, budget: &mut Budget) -> Result<Option<(ExactRat, &'a str)>, UnitError> {
    if let Some(rest) = sym.strip_prefix("f") && !rest.is_empty() {
        return Ok(Some((ExactRat::from_decimal_str("1e-15", budget)?, rest)));
    }
    if let Some(rest) = sym.strip_prefix("p") && !rest.is_empty() {
        return Ok(Some((ExactRat::from_decimal_str("1e-12", budget)?, rest)));
    }
    let prefixes: [(&str, ExactRat); 12] = [
        ("da", ExactRat::from_i32(10)),
        ("n", ExactRat::Small(1, 1_000_000_000)),
        ("u", ExactRat::Small(1, 1_000_000)),
        ("µ", ExactRat::Small(1, 1_000_000)),
        ("m", ExactRat::Small(1, 1_000)),
        ("c", ExactRat::Small(1, 100)),
        ("d", ExactRat::Small(1, 10)),
        ("h", ExactRat::from_i32(100)),
        ("k", ExactRat::from_i32(1_000)),
        ("M", ExactRat::from_i32(1_000_000)),
        ("G", ExactRat::from_i32(1_000_000_000)),
        ("T", ExactRat::from_i64(1_000_000_000_000)),
    ];
    for (p, scale) in prefixes {
        if let Some(rest) = sym.strip_prefix(p)
            && !rest.is_empty()
        {
            return Ok(Some((scale, rest)));
        }
    }
    Ok(None)
}

fn unit_lin(sym: &str, dim: DimVec, scale: ExactRat) -> Unit {
    Unit {
        symbol: sym.to_string(),
        dim,
        scale,
        offset: ExactRat::zero(),
    }
}

/// Convert an exact rational value from `from` unit into `to` unit.
pub fn convert_rat(
    val: &ExactRat,
    from: &Unit,
    to: &Unit,
    budget: &mut Budget,
) -> Result<ExactRat, UnitError> {
    if from.dim != to.dim {
        return Err(UnitError::Mismatch {
            expected: to.dim,
            found: from.dim,
        });
    }
    // si_val = from.scale * val + from.offset
    let scaled = val.mul(&from.scale, budget)?;
    let si_val = scaled.add(&from.offset, budget)?;
    // to_val = (si_val - to.offset) / to.scale
    let shifted = si_val.sub(&to.offset, budget)?;
    Ok(shifted.div(&to.scale, budget)?)
}

pub fn unit_mul(a: &Unit, b: &Unit, budget: &mut Budget) -> Result<Unit, UnitError> {
    if a.is_affine() {
        return Err(UnitError::AffineUnitArithmetic(a.symbol.clone()));
    }
    if b.is_affine() {
        return Err(UnitError::AffineUnitArithmetic(b.symbol.clone()));
    }
    let dim = a.dim.checked_mul(b.dim)?;
    let scale = a.scale.mul(&b.scale, budget)?;
    let symbol = if a.symbol.is_empty() {
        b.symbol.clone()
    } else if b.symbol.is_empty() {
        a.symbol.clone()
    } else {
        format!("{}*{}", a.symbol, b.symbol)
    };
    Ok(Unit {
        symbol,
        dim,
        scale,
        offset: ExactRat::zero(),
    })
}

pub fn unit_div(a: &Unit, b: &Unit, budget: &mut Budget) -> Result<Unit, UnitError> {
    if a.is_affine() {
        return Err(UnitError::AffineUnitArithmetic(a.symbol.clone()));
    }
    if b.is_affine() {
        return Err(UnitError::AffineUnitArithmetic(b.symbol.clone()));
    }
    let dim = a.dim.checked_div(b.dim)?;
    let scale = a.scale.div(&b.scale, budget)?;
    let symbol = if b.symbol.is_empty() {
        a.symbol.clone()
    } else if a.symbol.is_empty() {
        format!("1/{}", b.symbol)
    } else {
        format!("{}/{}", a.symbol, b.symbol)
    };
    Ok(Unit {
        symbol,
        dim,
        scale,
        offset: ExactRat::zero(),
    })
}

pub fn unit_pow(a: &Unit, exp: i8, budget: &mut Budget) -> Result<Unit, UnitError> {
    if a.is_affine() {
        return Err(UnitError::AffineUnitArithmetic(a.symbol.clone()));
    }
    let dim = a.dim.checked_pow(exp)?;
    let scale = a.scale.pow_i32(i32::from(exp), budget)?;
    let symbol = if exp == 1 {
        a.symbol.clone()
    } else {
        format!("{}^{}", a.symbol, exp)
    };
    Ok(Unit {
        symbol,
        dim,
        scale,
        offset: ExactRat::zero(),
    })
}

trait IntoExact {
    fn into_exact(self) -> qedx_core::ExactInt;
}

impl IntoExact for i64 {
    fn into_exact(self) -> qedx_core::ExactInt {
        qedx_core::ExactInt::from_i64(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_lookup_case_aliases_ohm_kohm_and_hz() {
        let mut budget = Budget::default_native();
        let ohm = lookup_unit("ohm", &mut budget).unwrap();
        assert_eq!(ohm.dim, DimVec::RESISTANCE);
        assert_eq!(ohm.scale, ExactRat::one());

        let kohm = lookup_unit("kohm", &mut budget).unwrap();
        assert_eq!(kohm.dim, DimVec::RESISTANCE);
        assert_eq!(kohm.scale, ExactRat::from_i32(1000));

        let hz = lookup_unit("hz", &mut budget).unwrap();
        assert_eq!(hz.dim, DimVec::FREQUENCY);
        assert_eq!(hz.scale, ExactRat::one());
    }
}
