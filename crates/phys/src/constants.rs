use qedx_core::{Budget, ExactRat};
use qedx_units::{Unit, UnitError, lookup_unit};

/// Exact CODATA physical constants as `(ExactRat, Unit)` in coherent SI units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalConstant {
    pub symbol: &'static str,
    pub name: &'static str,
    pub value: ExactRat,
    pub unit: Unit,
}

pub fn speed_of_light(budget: &mut Budget) -> Result<PhysicalConstant, UnitError> {
    Ok(PhysicalConstant {
        symbol: "c",
        name: "speed of light in vacuum",
        value: ExactRat::from_i64(299_792_458),
        unit: lookup_unit("m/s", budget)?,
    })
}

pub fn planck(budget: &mut Budget) -> Result<PhysicalConstant, UnitError> {
    Ok(PhysicalConstant {
        symbol: "h",
        name: "Planck constant",
        value: ExactRat::from_decimal_str("6.62607015e-34", budget)?,
        unit: lookup_unit("J*s", budget)?,
    })
}

pub fn elementary_charge(budget: &mut Budget) -> Result<PhysicalConstant, UnitError> {
    Ok(PhysicalConstant {
        symbol: "e",
        name: "elementary charge",
        value: ExactRat::from_decimal_str("1.602176634e-19", budget)?,
        unit: lookup_unit("Coul", budget)?,
    })
}

pub fn boltzmann(budget: &mut Budget) -> Result<PhysicalConstant, UnitError> {
    Ok(PhysicalConstant {
        symbol: "k_B",
        name: "Boltzmann constant",
        value: ExactRat::from_decimal_str("1.380649e-23", budget)?,
        unit: lookup_unit("J/K", budget)?,
    })
}

pub fn avogadro(budget: &mut Budget) -> Result<PhysicalConstant, UnitError> {
    Ok(PhysicalConstant {
        symbol: "N_A",
        name: "Avogadro constant",
        value: ExactRat::from_decimal_str("6.02214076e23", budget)?,
        unit: lookup_unit("1/mol", budget)?,
    })
}

pub fn standard_gravity(budget: &mut Budget) -> Result<PhysicalConstant, UnitError> {
    Ok(PhysicalConstant {
        symbol: "g",
        name: "standard acceleration of gravity",
        value: ExactRat::from_decimal_str("9.80665", budget)?,
        unit: lookup_unit("m/s^2", budget)?,
    })
}

/// Exact molar gas constant `R = N_A * k_B` in `J/(mol*K)`.
pub fn gas_constant(budget: &mut Budget) -> Result<PhysicalConstant, UnitError> {
    let na = avogadro(budget)?;
    let kb = boltzmann(budget)?;
    let val = na.value.mul(&kb.value, budget)?;
    Ok(PhysicalConstant {
        symbol: "R",
        name: "molar gas constant",
        value: val,
        unit: lookup_unit("J/(mol*K)", budget)?,
    })
}

pub fn gravitational_const(budget: &mut Budget) -> Result<PhysicalConstant, UnitError> {
    Ok(PhysicalConstant {
        symbol: "G",
        name: "Newtonian constant of gravitation",
        value: ExactRat::from_decimal_str("6.67430e-11", budget)?,
        unit: lookup_unit("m^3/(kg*s^2)", budget)?,
    })
}
