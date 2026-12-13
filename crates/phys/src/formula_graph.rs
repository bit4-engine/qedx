use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use qedx_core::{
    Budget, EquationSolution, ExactRat, ExprArena, ExprId, ExprNode, QedxError, QuadMethod,
    UnaryOp, simplify, simplify_identities, solve_equation,
};
use qedx_units::{DimVec, Unit, UnitError, convert_rat, lookup_unit};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum PhysVar {
    V = 0,
    V0 = 1,
    A = 2,
    T = 3,
    Dx = 4,
    M = 5,
    F = 6,
    W = 7,
    K = 8,
    Ug = 9,
    H = 10,
    G = 11,
    Momentum = 12,
    Power = 13,
    Volt = 14,
    Curr = 15,
    Res = 16,
    Charge = 17,
}

const NUM_VARS: usize = 18;

impl PhysVar {
    pub const ALL: [Self; NUM_VARS] = [
        Self::V,
        Self::V0,
        Self::A,
        Self::T,
        Self::Dx,
        Self::M,
        Self::F,
        Self::W,
        Self::K,
        Self::Ug,
        Self::H,
        Self::G,
        Self::Momentum,
        Self::Power,
        Self::Volt,
        Self::Curr,
        Self::Res,
        Self::Charge,
    ];

    pub const fn symbol(self) -> &'static str {
        match self {
            Self::V => "v",
            Self::V0 => "v0",
            Self::A => "a",
            Self::T => "t",
            Self::Dx => "dx",
            Self::M => "m",
            Self::F => "F",
            Self::W => "W",
            Self::K => "K",
            Self::Ug => "Ug",
            Self::H => "h",
            Self::G => "g",
            Self::Momentum => "p",
            Self::Power => "P",
            Self::Volt => "V",
            Self::Curr => "I",
            Self::Res => "R",
            Self::Charge => "Q",
        }
    }

    pub const fn dim(self) -> DimVec {
        match self {
            Self::V | Self::V0 => DimVec::VELOCITY,
            Self::A | Self::G => DimVec::ACCEL,
            Self::T => DimVec::TIME,
            Self::Dx | Self::H => DimVec::LENGTH,
            Self::M => DimVec::MASS,
            Self::F => DimVec::FORCE,
            Self::W | Self::K | Self::Ug => DimVec::ENERGY,
            Self::Momentum => DimVec::MOMENTUM,
            Self::Power => DimVec::POWER,
            Self::Volt => DimVec::VOLTAGE,
            Self::Curr => DimVec::CURRENT,
            Self::Res => DimVec::RESISTANCE,
            Self::Charge => DimVec::CHARGE,
        }
    }

    pub const fn si_unit_str(self) -> &'static str {
        match self {
            Self::V | Self::V0 => "m/s",
            Self::A | Self::G => "m/s^2",
            Self::T => "s",
            Self::Dx | Self::H => "m",
            Self::M => "kg",
            Self::F => "N",
            Self::W | Self::K | Self::Ug => "J",
            Self::Momentum => "kg*m/s",
            Self::Power => "W",
            Self::Volt => "V",
            Self::Curr => "A",
            Self::Res => "Ohm",
            Self::Charge => "Coul",
        }
    }

    pub fn from_symbol(s: &str) -> Option<Self> {
        match s.trim() {
            "v" => Some(Self::V),
            "v0" => Some(Self::V0),
            "a" => Some(Self::A),
            "t" => Some(Self::T),
            "dx" | "x" => Some(Self::Dx),
            "m" => Some(Self::M),
            "F" => Some(Self::F),
            "W" => Some(Self::W),
            "K" | "KE" => Some(Self::K),
            "Ug" | "PE" => Some(Self::Ug),
            "h" => Some(Self::H),
            "g" => Some(Self::G),
            "p" => Some(Self::Momentum),
            "P" => Some(Self::Power),
            "V" => Some(Self::Volt),
            "I" => Some(Self::Curr),
            "R" => Some(Self::Res),
            "Q" => Some(Self::Charge),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LawId {
    KinematicsVelocityTime,
    KinematicsDisplacementTime,
    KinematicsTorricelli,
    KinematicsAverageVelocity,
    NewtonSecondLaw,
    MomentumDef,
    WorkConstantForce,
    KineticEnergy,
    WorkEnergyTheorem,
    GravitationalPotential,
    PowerWorkTime,
    PowerForceVelocity,
    KineticMomentum,
    OhmsLaw,
    ElectricPowerVI,
    ElectricPowerI2R,
    ElectricPowerV2R,
    ChargeCurrentTime,
}

impl LawId {
    pub const fn formula_str(self) -> &'static str {
        match self {
            Self::KinematicsVelocityTime => "v = v0 + a*t",
            Self::KinematicsDisplacementTime => "dx = v0*t + (1/2)*a*t^2",
            Self::KinematicsTorricelli => "v^2 = v0^2 + 2*a*dx",
            Self::KinematicsAverageVelocity => "dx = ((v0 + v)/2)*t",
            Self::NewtonSecondLaw => "F = m*a",
            Self::MomentumDef => "p = m*v",
            Self::WorkConstantForce => "W = F*dx",
            Self::KineticEnergy => "K = (1/2)*m*v^2",
            Self::WorkEnergyTheorem => "W = (1/2)*m*(v^2 - v0^2)",
            Self::GravitationalPotential => "Ug = m*g*h",
            Self::PowerWorkTime => "P = W/t",
            Self::PowerForceVelocity => "P = F*v",
            Self::KineticMomentum => "K = p^2/(2*m)",
            Self::OhmsLaw => "V = I*R",
            Self::ElectricPowerVI => "P = V*I",
            Self::ElectricPowerI2R => "P = I^2*R",
            Self::ElectricPowerV2R => "P = V^2/R",
            Self::ChargeCurrentTime => "Q = I*t",
        }
    }

    const fn vars(self) -> &'static [PhysVar] {
        match self {
            Self::KinematicsVelocityTime => &[PhysVar::V, PhysVar::V0, PhysVar::A, PhysVar::T],
            Self::KinematicsDisplacementTime => {
                &[PhysVar::Dx, PhysVar::V0, PhysVar::A, PhysVar::T]
            }
            Self::KinematicsTorricelli => &[PhysVar::V, PhysVar::V0, PhysVar::A, PhysVar::Dx],
            Self::KinematicsAverageVelocity => {
                &[PhysVar::Dx, PhysVar::V0, PhysVar::V, PhysVar::T]
            }
            Self::NewtonSecondLaw => &[PhysVar::F, PhysVar::M, PhysVar::A],
            Self::MomentumDef => &[PhysVar::Momentum, PhysVar::M, PhysVar::V],
            Self::WorkConstantForce => &[PhysVar::W, PhysVar::F, PhysVar::Dx],
            Self::KineticEnergy => &[PhysVar::K, PhysVar::M, PhysVar::V],
            Self::WorkEnergyTheorem => &[PhysVar::W, PhysVar::M, PhysVar::V, PhysVar::V0],
            Self::GravitationalPotential => &[PhysVar::Ug, PhysVar::M, PhysVar::G, PhysVar::H],
            Self::PowerWorkTime => &[PhysVar::Power, PhysVar::W, PhysVar::T],
            Self::PowerForceVelocity => &[PhysVar::Power, PhysVar::F, PhysVar::V],
            Self::KineticMomentum => &[PhysVar::K, PhysVar::Momentum, PhysVar::M],
            Self::OhmsLaw => &[PhysVar::Volt, PhysVar::Curr, PhysVar::Res],
            Self::ElectricPowerVI => &[PhysVar::Power, PhysVar::Volt, PhysVar::Curr],
            Self::ElectricPowerI2R => &[PhysVar::Power, PhysVar::Curr, PhysVar::Res],
            Self::ElectricPowerV2R => &[PhysVar::Power, PhysVar::Volt, PhysVar::Res],
            Self::ChargeCurrentTime => &[PhysVar::Charge, PhysVar::Curr, PhysVar::T],
        }
    }
}

const ALL_LAWS: [LawId; 18] = [
    LawId::KinematicsVelocityTime,
    LawId::KinematicsDisplacementTime,
    LawId::KinematicsTorricelli,
    LawId::KinematicsAverageVelocity,
    LawId::NewtonSecondLaw,
    LawId::MomentumDef,
    LawId::WorkConstantForce,
    LawId::KineticEnergy,
    LawId::WorkEnergyTheorem,
    LawId::GravitationalPotential,
    LawId::PowerWorkTime,
    LawId::PowerForceVelocity,
    LawId::KineticMomentum,
    LawId::OhmsLaw,
    LawId::ElectricPowerVI,
    LawId::ElectricPowerI2R,
    LawId::ElectricPowerV2R,
    LawId::ChargeCurrentTime,
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhysError {
    NoPathFound(PhysVar),
    InvalidPhysicalDomain(String),
    Unit(UnitError),
    Core(QedxError),
}

impl From<UnitError> for PhysError {
    fn from(e: UnitError) -> Self {
        Self::Unit(e)
    }
}

impl From<QedxError> for PhysError {
    fn from(e: QedxError) -> Self {
        Self::Core(e)
    }
}

impl fmt::Display for PhysError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoPathFound(v) => {
                write!(f, "NoPathFound: cannot derive '{}' from given inputs", v.symbol())
            }
            Self::InvalidPhysicalDomain(msg) => write!(f, "InvalidPhysicalDomain: {msg}"),
            Self::Unit(e) => write!(f, "{e}"),
            Self::Core(e) => write!(f, "{e}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysStep {
    pub law: LawId,
    pub inputs: Vec<PhysVar>,
    pub solved_var: PhysVar,
    pub value_expr: ExprId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysDerivation {
    pub steps: Vec<PhysStep>,
    pub final_expr: ExprId,
    pub si_unit: Unit,
    pub pruned_notes: Vec<String>,
}

/// Exact value stored for a known variable (either exact rational or simplified radical expression).
#[derive(Debug, Clone)]
struct KnownVal {
    expr: ExprId,
    rat: Option<ExactRat>,
}

#[derive(Debug, Clone)]
struct SearchState {
    known: [Option<KnownVal>; NUM_VARS],
    steps: Vec<PhysStep>,
    pruned_notes: Vec<String>,
}

/// Solve for `target` in coherent SI units from `givens`, returning up to `max_paths`
/// distinct law-chain derivations (enabling Multi-Path physics training data).
pub fn solve_physics(
    arena: &mut ExprArena,
    givens: &[(PhysVar, ExactRat, Unit)],
    target: PhysVar,
    max_paths: usize,
    budget: &mut Budget,
) -> Result<Vec<PhysDerivation>, PhysError> {
    let mut init_known: [Option<KnownVal>; NUM_VARS] = [const { None }; NUM_VARS];

    for (var, val, unit) in givens {
        let si_target_unit = lookup_unit(var.si_unit_str(), budget)?;
        let si_val = convert_rat(val, unit, &si_target_unit, budget)?;
        check_physical_domain(*var, &si_val)?;
        let expr = arena.rat(si_val.clone(), budget)?;
        init_known[*var as usize] = Some(KnownVal {
            expr,
            rat: Some(si_val),
        });
    }

    let target_unit = lookup_unit(target.si_unit_str(), budget)?;
    if let Some(existing) = &init_known[target as usize] {
        return Ok(vec![PhysDerivation {
            steps: Vec::new(),
            final_expr: existing.expr,
            si_unit: target_unit,
            pruned_notes: Vec::new(),
        }]);
    }

    let mut queue = Vec::new();
    queue.push(SearchState {
        known: init_known,
        steps: Vec::new(),
        pruned_notes: Vec::new(),
    });

    let mut derivations: Vec<PhysDerivation> = Vec::new();
    let mut seen_signatures: Vec<Vec<(LawId, PhysVar)>> = Vec::new();
    let mut head = 0usize;
    const MAX_DEPTH: usize = 4;

    while head < queue.len() && derivations.len() < max_paths.max(1) && queue.len() < 128 {
        budget.consume(1)?;
        let cur = queue[head].clone();
        head += 1;

        if cur.steps.len() >= MAX_DEPTH {
            continue;
        }

        for &law in &ALL_LAWS {
            if cur.steps.iter().any(|s| s.law == law) {
                continue;
            }
            let vars = law.vars();
            let missing: Vec<PhysVar> = vars
                .iter()
                .copied()
                .filter(|v| cur.known[*v as usize].is_none())
                .collect();
            if missing.len() != 1 {
                continue;
            }
            let unknown = missing[0];

            let mut input_rats: Vec<(PhysVar, ExactRat)> = Vec::with_capacity(vars.len() - 1);
            let mut input_exprs: Vec<(PhysVar, ExprId)> = Vec::with_capacity(vars.len() - 1);
            let mut all_rational = true;
            for &v in vars {
                if v == unknown {
                    continue;
                }
                let kv = cur.known[v as usize].as_ref().expect("present");
                input_exprs.push((v, kv.expr));
                match kv.rat.as_ref() {
                    Some(r) => input_rats.push((v, r.clone())),
                    None => all_rational = false,
                }
            }

            let Ok(solved) = (if all_rational {
                solve_law(arena, law, unknown, &input_rats, budget)
            } else {
                solve_law_symbolic(arena, law, unknown, &input_exprs, budget)
            }) else {
                continue;
            };

            let step_inputs: Vec<PhysVar> = vars.iter().copied().filter(|&v| v != unknown).collect();
            let mut next_steps = cur.steps.clone();
            next_steps.push(PhysStep {
                law,
                inputs: step_inputs,
                solved_var: unknown,
                value_expr: solved.val.expr,
            });
            let mut next_notes = cur.pruned_notes.clone();
            next_notes.extend(solved.notes);

            if unknown == target {
                let sliced = backward_slice(&next_steps, target);
                let sig: Vec<(LawId, PhysVar)> =
                    sliced.iter().map(|s| (s.law, s.solved_var)).collect();
                if !seen_signatures.contains(&sig) {
                    seen_signatures.push(sig);
                    derivations.push(PhysDerivation {
                        steps: sliced,
                        final_expr: solved.val.expr,
                        si_unit: target_unit.clone(),
                        pruned_notes: next_notes,
                    });
                    if derivations.len() >= max_paths.max(1) {
                        break;
                    }
                }
            } else {
                let mut next_known = cur.known.clone();
                next_known[unknown as usize] = Some(solved.val);
                queue.push(SearchState {
                    known: next_known,
                    steps: next_steps,
                    pruned_notes: next_notes,
                });
            }
        }
    }

    if derivations.is_empty() {
        Err(PhysError::NoPathFound(target))
    } else {
        Ok(derivations)
    }
}

fn backward_slice(steps: &[PhysStep], target: PhysVar) -> Vec<PhysStep> {
    let mut needed = [false; NUM_VARS];
    needed[target as usize] = true;
    let mut keep = vec![false; steps.len()];
    for i in (0..steps.len()).rev() {
        if needed[steps[i].solved_var as usize] {
            keep[i] = true;
            for &inp in &steps[i].inputs {
                needed[inp as usize] = true;
            }
        }
    }
    steps
        .iter()
        .enumerate()
        .filter(|&(i, _)| keep[i])
        .map(|(_, s)| s.clone())
        .collect()
}

fn check_physical_domain(var: PhysVar, val: &ExactRat) -> Result<(), PhysError> {
    match var {
        PhysVar::M | PhysVar::Res if val.is_neg() || val.is_zero() => {
            return Err(PhysError::InvalidPhysicalDomain(format!(
                "'{}' must be strictly positive, got {val}",
                var.symbol()
            )));
        }
        PhysVar::T | PhysVar::K if val.is_neg() => {
            return Err(PhysError::InvalidPhysicalDomain(format!(
                "'{}' cannot be negative, got {val}",
                var.symbol()
            )));
        }
        _ => {}
    }
    Ok(())
}

struct LawSolved {
    val: KnownVal,
    notes: Vec<String>,
}

fn get_in(inputs: &[(PhysVar, ExactRat)], v: PhysVar) -> ExactRat {
    inputs
        .iter()
        .find(|(pv, _)| *pv == v)
        .map(|(_, r)| r.clone())
        .expect("all other law variables verified present")
}

fn solve_law(
    arena: &mut ExprArena,
    law: LawId,
    unknown: PhysVar,
    inputs: &[(PhysVar, ExactRat)],
    budget: &mut Budget,
) -> Result<LawSolved, PhysError> {
    let two = ExactRat::from_i32(2);
    let half = ExactRat::Small(1, 2);
    let mut notes = Vec::new();

    match (law, unknown) {
        // v = v0 + a*t
        (LawId::KinematicsVelocityTime, PhysVar::V) => {
            let r = get_in(inputs, PhysVar::V0)
                .add(&get_in(inputs, PhysVar::A).mul(&get_in(inputs, PhysVar::T), budget)?, budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KinematicsVelocityTime, PhysVar::V0) => {
            let r = get_in(inputs, PhysVar::V)
                .sub(&get_in(inputs, PhysVar::A).mul(&get_in(inputs, PhysVar::T), budget)?, budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KinematicsVelocityTime, PhysVar::A) => {
            let t = get_in(inputs, PhysVar::T);
            let r = get_in(inputs, PhysVar::V)
                .sub(&get_in(inputs, PhysVar::V0), budget)?
                .div(&t, budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KinematicsVelocityTime, PhysVar::T) => {
            let a = get_in(inputs, PhysVar::A);
            let r = get_in(inputs, PhysVar::V)
                .sub(&get_in(inputs, PhysVar::V0), budget)?
                .div(&a, budget)?;
            check_physical_domain(PhysVar::T, &r)?;
            rat_solved(arena, r, notes, budget)
        }

        // dx = v0*t + (1/2)*a*t^2
        (LawId::KinematicsDisplacementTime, PhysVar::Dx) => {
            let v0 = get_in(inputs, PhysVar::V0);
            let a = get_in(inputs, PhysVar::A);
            let t = get_in(inputs, PhysVar::T);
            let t2 = t.mul(&t, budget)?;
            let r = v0.mul(&t, budget)?.add(&half.mul(&a, budget)?.mul(&t2, budget)?, budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KinematicsDisplacementTime, PhysVar::V0) => {
            let dx = get_in(inputs, PhysVar::Dx);
            let a = get_in(inputs, PhysVar::A);
            let t = get_in(inputs, PhysVar::T);
            let t2 = t.mul(&t, budget)?;
            let r = dx
                .sub(&half.mul(&a, budget)?.mul(&t2, budget)?, budget)?
                .div(&t, budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KinematicsDisplacementTime, PhysVar::A) => {
            let dx = get_in(inputs, PhysVar::Dx);
            let v0 = get_in(inputs, PhysVar::V0);
            let t = get_in(inputs, PhysVar::T);
            let t2 = t.mul(&t, budget)?;
            let r = two
                .mul(&dx.sub(&v0.mul(&t, budget)?, budget)?, budget)?
                .div(&t2, budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KinematicsDisplacementTime, PhysVar::T) => {
            // (1/2)*a*t^2 + v0*t - dx = 0 solved via exact quadratic solver + t >= 0 pruning
            let a = get_in(inputs, PhysVar::A);
            let v0 = get_in(inputs, PhysVar::V0);
            let dx = get_in(inputs, PhysVar::Dx);
            let t_sym = arena.intern_sym("t");
            let t_var = arena.sym_var(t_sym, budget)?;
            let c2 = arena.rat(half.mul(&a, budget)?, budget)?;
            let two_e = arena.int(2, budget)?;
            let t_sq = arena.pow(t_var, two_e, budget)?;
            let term2 = arena.mul(vec![c2, t_sq], budget)?;
            let c1 = arena.rat(v0, budget)?;
            let term1 = arena.mul(vec![c1, t_var], budget)?;
            let neg_dx = arena.rat(dx.neg(budget)?, budget)?;
            let lhs = arena.add(vec![term2, term1, neg_dx], budget)?;
            let zero = arena.int(0, budget)?;
            let res = solve_equation(arena, lhs, zero, t_sym, QuadMethod::QuadraticFormula, budget)?;
            pick_non_negative_root(arena, res.solution, "t", &mut notes, budget)
        }

        // v^2 = v0^2 + 2*a*dx
        (LawId::KinematicsTorricelli, PhysVar::V) => {
            let v0 = get_in(inputs, PhysVar::V0);
            let a = get_in(inputs, PhysVar::A);
            let dx = get_in(inputs, PhysVar::Dx);
            let v_sq = v0.mul(&v0, budget)?.add(&two.mul(&a, budget)?.mul(&dx, budget)?, budget)?;
            solve_principal_sqrt(arena, &v_sq, "v", &mut notes, budget)
        }
        (LawId::KinematicsTorricelli, PhysVar::V0) => {
            let v = get_in(inputs, PhysVar::V);
            let a = get_in(inputs, PhysVar::A);
            let dx = get_in(inputs, PhysVar::Dx);
            let v0_sq = v.mul(&v, budget)?.sub(&two.mul(&a, budget)?.mul(&dx, budget)?, budget)?;
            solve_principal_sqrt(arena, &v0_sq, "v0", &mut notes, budget)
        }
        (LawId::KinematicsTorricelli, PhysVar::A) => {
            let v = get_in(inputs, PhysVar::V);
            let v0 = get_in(inputs, PhysVar::V0);
            let dx = get_in(inputs, PhysVar::Dx);
            let r = v
                .mul(&v, budget)?
                .sub(&v0.mul(&v0, budget)?, budget)?
                .div(&two.mul(&dx, budget)?, budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KinematicsTorricelli, PhysVar::Dx) => {
            let v = get_in(inputs, PhysVar::V);
            let v0 = get_in(inputs, PhysVar::V0);
            let a = get_in(inputs, PhysVar::A);
            let r = v
                .mul(&v, budget)?
                .sub(&v0.mul(&v0, budget)?, budget)?
                .div(&two.mul(&a, budget)?, budget)?;
            rat_solved(arena, r, notes, budget)
        }

        // dx = ((v0 + v)/2) * t
        (LawId::KinematicsAverageVelocity, PhysVar::Dx) => {
            let r = get_in(inputs, PhysVar::V0)
                .add(&get_in(inputs, PhysVar::V), budget)?
                .mul(&half, budget)?
                .mul(&get_in(inputs, PhysVar::T), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KinematicsAverageVelocity, PhysVar::T) => {
            let avg_v = get_in(inputs, PhysVar::V0)
                .add(&get_in(inputs, PhysVar::V), budget)?
                .mul(&half, budget)?;
            let r = get_in(inputs, PhysVar::Dx).div(&avg_v, budget)?;
            check_physical_domain(PhysVar::T, &r)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KinematicsAverageVelocity, PhysVar::V) => {
            let r = two
                .mul(&get_in(inputs, PhysVar::Dx), budget)?
                .div(&get_in(inputs, PhysVar::T), budget)?
                .sub(&get_in(inputs, PhysVar::V0), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KinematicsAverageVelocity, PhysVar::V0) => {
            let r = two
                .mul(&get_in(inputs, PhysVar::Dx), budget)?
                .div(&get_in(inputs, PhysVar::T), budget)?
                .sub(&get_in(inputs, PhysVar::V), budget)?;
            rat_solved(arena, r, notes, budget)
        }

        // F = m*a
        (LawId::NewtonSecondLaw, PhysVar::F) => {
            let r = get_in(inputs, PhysVar::M).mul(&get_in(inputs, PhysVar::A), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::NewtonSecondLaw, PhysVar::A) => {
            let r = get_in(inputs, PhysVar::F).div(&get_in(inputs, PhysVar::M), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::NewtonSecondLaw, PhysVar::M) => {
            let r = get_in(inputs, PhysVar::F).div(&get_in(inputs, PhysVar::A), budget)?;
            check_physical_domain(PhysVar::M, &r)?;
            rat_solved(arena, r, notes, budget)
        }

        // p = m*v
        (LawId::MomentumDef, PhysVar::Momentum) => {
            let r = get_in(inputs, PhysVar::M).mul(&get_in(inputs, PhysVar::V), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::MomentumDef, PhysVar::V) => {
            let r = get_in(inputs, PhysVar::Momentum).div(&get_in(inputs, PhysVar::M), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::MomentumDef, PhysVar::M) => {
            let r = get_in(inputs, PhysVar::Momentum).div(&get_in(inputs, PhysVar::V), budget)?;
            check_physical_domain(PhysVar::M, &r)?;
            rat_solved(arena, r, notes, budget)
        }

        // W = F*dx
        (LawId::WorkConstantForce, PhysVar::W) => {
            let r = get_in(inputs, PhysVar::F).mul(&get_in(inputs, PhysVar::Dx), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::WorkConstantForce, PhysVar::F) => {
            let r = get_in(inputs, PhysVar::W).div(&get_in(inputs, PhysVar::Dx), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::WorkConstantForce, PhysVar::Dx) => {
            let r = get_in(inputs, PhysVar::W).div(&get_in(inputs, PhysVar::F), budget)?;
            rat_solved(arena, r, notes, budget)
        }

        // K = (1/2)*m*v^2
        (LawId::KineticEnergy, PhysVar::K) => {
            let v = get_in(inputs, PhysVar::V);
            let r = half
                .mul(&get_in(inputs, PhysVar::M), budget)?
                .mul(&v.mul(&v, budget)?, budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KineticEnergy, PhysVar::M) => {
            let v = get_in(inputs, PhysVar::V);
            let r = two
                .mul(&get_in(inputs, PhysVar::K), budget)?
                .div(&v.mul(&v, budget)?, budget)?;
            check_physical_domain(PhysVar::M, &r)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KineticEnergy, PhysVar::V) => {
            let v_sq = two
                .mul(&get_in(inputs, PhysVar::K), budget)?
                .div(&get_in(inputs, PhysVar::M), budget)?;
            solve_principal_sqrt(arena, &v_sq, "v", &mut notes, budget)
        }

        // W = (1/2)*m*(v^2 - v0^2)
        (LawId::WorkEnergyTheorem, PhysVar::W) => {
            let v = get_in(inputs, PhysVar::V);
            let v0 = get_in(inputs, PhysVar::V0);
            let r = half
                .mul(&get_in(inputs, PhysVar::M), budget)?
                .mul(&v.mul(&v, budget)?.sub(&v0.mul(&v0, budget)?, budget)?, budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::WorkEnergyTheorem, PhysVar::V) => {
            let w = get_in(inputs, PhysVar::W);
            let m = get_in(inputs, PhysVar::M);
            let v0 = get_in(inputs, PhysVar::V0);
            let v_sq = v0
                .mul(&v0, budget)?
                .add(&two.mul(&w, budget)?.div(&m, budget)?, budget)?;
            solve_principal_sqrt(arena, &v_sq, "v", &mut notes, budget)
        }
        (LawId::WorkEnergyTheorem, PhysVar::V0) => {
            let w = get_in(inputs, PhysVar::W);
            let m = get_in(inputs, PhysVar::M);
            let v = get_in(inputs, PhysVar::V);
            let v0_sq = v
                .mul(&v, budget)?
                .sub(&two.mul(&w, budget)?.div(&m, budget)?, budget)?;
            solve_principal_sqrt(arena, &v0_sq, "v0", &mut notes, budget)
        }
        (LawId::WorkEnergyTheorem, PhysVar::M) => {
            let w = get_in(inputs, PhysVar::W);
            let v = get_in(inputs, PhysVar::V);
            let v0 = get_in(inputs, PhysVar::V0);
            let dv2 = v.mul(&v, budget)?.sub(&v0.mul(&v0, budget)?, budget)?;
            let r = two.mul(&w, budget)?.div(&dv2, budget)?;
            check_physical_domain(PhysVar::M, &r)?;
            rat_solved(arena, r, notes, budget)
        }

        // Ug = m*g*h
        (LawId::GravitationalPotential, PhysVar::Ug) => {
            let r = get_in(inputs, PhysVar::M)
                .mul(&get_in(inputs, PhysVar::G), budget)?
                .mul(&get_in(inputs, PhysVar::H), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::GravitationalPotential, PhysVar::H) => {
            let r = get_in(inputs, PhysVar::Ug)
                .div(&get_in(inputs, PhysVar::M).mul(&get_in(inputs, PhysVar::G), budget)?, budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::GravitationalPotential, PhysVar::M) => {
            let r = get_in(inputs, PhysVar::Ug)
                .div(&get_in(inputs, PhysVar::G).mul(&get_in(inputs, PhysVar::H), budget)?, budget)?;
            check_physical_domain(PhysVar::M, &r)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::GravitationalPotential, PhysVar::G) => {
            let r = get_in(inputs, PhysVar::Ug)
                .div(&get_in(inputs, PhysVar::M).mul(&get_in(inputs, PhysVar::H), budget)?, budget)?;
            rat_solved(arena, r, notes, budget)
        }

        // P = W/t
        (LawId::PowerWorkTime, PhysVar::Power) => {
            let r = get_in(inputs, PhysVar::W).div(&get_in(inputs, PhysVar::T), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::PowerWorkTime, PhysVar::W) => {
            let r = get_in(inputs, PhysVar::Power).mul(&get_in(inputs, PhysVar::T), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::PowerWorkTime, PhysVar::T) => {
            let r = get_in(inputs, PhysVar::W).div(&get_in(inputs, PhysVar::Power), budget)?;
            check_physical_domain(PhysVar::T, &r)?;
            rat_solved(arena, r, notes, budget)
        }

        // P = F*v
        (LawId::PowerForceVelocity, PhysVar::Power) => {
            let r = get_in(inputs, PhysVar::F).mul(&get_in(inputs, PhysVar::V), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::PowerForceVelocity, PhysVar::F) => {
            let r = get_in(inputs, PhysVar::Power).div(&get_in(inputs, PhysVar::V), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::PowerForceVelocity, PhysVar::V) => {
            let r = get_in(inputs, PhysVar::Power).div(&get_in(inputs, PhysVar::F), budget)?;
            rat_solved(arena, r, notes, budget)
        }

        // K = p^2 / (2*m)
        (LawId::KineticMomentum, PhysVar::K) => {
            let p = get_in(inputs, PhysVar::Momentum);
            let r = p
                .mul(&p, budget)?
                .div(&two.mul(&get_in(inputs, PhysVar::M), budget)?, budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KineticMomentum, PhysVar::M) => {
            let p = get_in(inputs, PhysVar::Momentum);
            let r = p
                .mul(&p, budget)?
                .div(&two.mul(&get_in(inputs, PhysVar::K), budget)?, budget)?;
            check_physical_domain(PhysVar::M, &r)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::KineticMomentum, PhysVar::Momentum) => {
            let p_sq = two
                .mul(&get_in(inputs, PhysVar::M), budget)?
                .mul(&get_in(inputs, PhysVar::K), budget)?;
            solve_principal_sqrt(arena, &p_sq, "p", &mut notes, budget)
        }

        // V = I*R
        (LawId::OhmsLaw, PhysVar::Volt) => {
            let r = get_in(inputs, PhysVar::Curr).mul(&get_in(inputs, PhysVar::Res), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::OhmsLaw, PhysVar::Curr) => {
            let r = get_in(inputs, PhysVar::Volt).div(&get_in(inputs, PhysVar::Res), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::OhmsLaw, PhysVar::Res) => {
            let r = get_in(inputs, PhysVar::Volt).div(&get_in(inputs, PhysVar::Curr), budget)?;
            check_physical_domain(PhysVar::Res, &r)?;
            rat_solved(arena, r, notes, budget)
        }

        // P = V*I
        (LawId::ElectricPowerVI, PhysVar::Power) => {
            let r = get_in(inputs, PhysVar::Volt).mul(&get_in(inputs, PhysVar::Curr), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::ElectricPowerVI, PhysVar::Volt) => {
            let r = get_in(inputs, PhysVar::Power).div(&get_in(inputs, PhysVar::Curr), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::ElectricPowerVI, PhysVar::Curr) => {
            let r = get_in(inputs, PhysVar::Power).div(&get_in(inputs, PhysVar::Volt), budget)?;
            rat_solved(arena, r, notes, budget)
        }

        // P = I^2*R
        (LawId::ElectricPowerI2R, PhysVar::Power) => {
            let i = get_in(inputs, PhysVar::Curr);
            let r = i.mul(&i, budget)?.mul(&get_in(inputs, PhysVar::Res), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::ElectricPowerI2R, PhysVar::Res) => {
            let i = get_in(inputs, PhysVar::Curr);
            let r = get_in(inputs, PhysVar::Power).div(&i.mul(&i, budget)?, budget)?;
            check_physical_domain(PhysVar::Res, &r)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::ElectricPowerI2R, PhysVar::Curr) => {
            let i_sq = get_in(inputs, PhysVar::Power).div(&get_in(inputs, PhysVar::Res), budget)?;
            solve_principal_sqrt(arena, &i_sq, "I", &mut notes, budget)
        }

        // P = V^2/R
        (LawId::ElectricPowerV2R, PhysVar::Power) => {
            let v = get_in(inputs, PhysVar::Volt);
            let r = v.mul(&v, budget)?.div(&get_in(inputs, PhysVar::Res), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::ElectricPowerV2R, PhysVar::Res) => {
            let v = get_in(inputs, PhysVar::Volt);
            let r = v.mul(&v, budget)?.div(&get_in(inputs, PhysVar::Power), budget)?;
            check_physical_domain(PhysVar::Res, &r)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::ElectricPowerV2R, PhysVar::Volt) => {
            let v_sq = get_in(inputs, PhysVar::Power).mul(&get_in(inputs, PhysVar::Res), budget)?;
            solve_principal_sqrt(arena, &v_sq, "V", &mut notes, budget)
        }

        // Q = I*t
        (LawId::ChargeCurrentTime, PhysVar::Charge) => {
            let r = get_in(inputs, PhysVar::Curr).mul(&get_in(inputs, PhysVar::T), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::ChargeCurrentTime, PhysVar::Curr) => {
            let r = get_in(inputs, PhysVar::Charge).div(&get_in(inputs, PhysVar::T), budget)?;
            rat_solved(arena, r, notes, budget)
        }
        (LawId::ChargeCurrentTime, PhysVar::T) => {
            let r = get_in(inputs, PhysVar::Charge).div(&get_in(inputs, PhysVar::Curr), budget)?;
            check_physical_domain(PhysVar::T, &r)?;
            rat_solved(arena, r, notes, budget)
        }

        _ => Err(PhysError::InvalidPhysicalDomain(String::from(
            "unsupported law variable pair",
        ))),
    }
}

fn rat_solved(
    arena: &mut ExprArena,
    r: ExactRat,
    notes: Vec<String>,
    budget: &mut Budget,
) -> Result<LawSolved, PhysError> {
    let expr = arena.rat(r.clone(), budget)?;
    Ok(LawSolved {
        val: KnownVal {
            expr,
            rat: Some(r),
        },
        notes,
    })
}

fn solve_principal_sqrt(
    arena: &mut ExprArena,
    sq_val: &ExactRat,
    var_name: &str,
    notes: &mut Vec<String>,
    budget: &mut Budget,
) -> Result<LawSolved, PhysError> {
    if sq_val.is_neg() {
        return Err(PhysError::InvalidPhysicalDomain(format!(
            "negative radicand {sq_val} when solving for {var_name}"
        )));
    }
    let rad_e = arena.rat(sq_val.clone(), budget)?;
    let sqrt_e = arena.unary(UnaryOp::Sqrt, rad_e, budget)?;
    let g = simplify(arena, sqrt_e, budget)?;
    if !sq_val.is_zero() {
        notes.push(format!("selected non-negative principal root for {var_name} >= 0"));
    }
    let rat = match arena.node(g.final_expr) {
        ExprNode::Rat(r) => Some(r.clone()),
        _ => None,
    };
    Ok(LawSolved {
        val: KnownVal {
            expr: g.final_expr,
            rat,
        },
        notes: core::mem::take(notes),
    })
}

fn pick_non_negative_root(
    arena: &ExprArena,
    sol: EquationSolution,
    var_name: &str,
    notes: &mut Vec<String>,
    _budget: &mut Budget,
) -> Result<LawSolved, PhysError> {
    let EquationSolution::Roots(roots) = sol else {
        return Err(PhysError::InvalidPhysicalDomain(format!(
            "no real solution for {var_name}"
        )));
    };

    let mut non_neg: Vec<(ExprId, Option<ExactRat>)> = Vec::new();
    let mut pruned_count = 0usize;
    for r_id in roots {
        match arena.node(r_id) {
            ExprNode::Rat(r) => {
                if r.is_neg() {
                    pruned_count += 1;
                } else {
                    non_neg.push((r_id, Some(r.clone())));
                }
            }
            _ => {
                // Evaluate radical approximate sign via exact ExprNode or accept non-negative branch
                if is_approx_non_neg(arena, r_id) {
                    non_neg.push((r_id, None));
                } else {
                    pruned_count += 1;
                }
            }
        }
    }

    if pruned_count > 0 {
        notes.push(format!(
            "pruned {pruned_count} non-physical negative root(s) for {var_name} < 0"
        ));
    }

    let Some((expr, rat)) = non_neg.into_iter().next() else {
        return Err(PhysError::InvalidPhysicalDomain(format!(
            "all roots for {var_name} violate {var_name} >= 0"
        )));
    };

    Ok(LawSolved {
        val: KnownVal { expr, rat },
        notes: core::mem::take(notes),
    })
}

fn is_approx_non_neg(arena: &ExprArena, id: ExprId) -> bool {
    if let ExprNode::Rat(r) = arena.node(id) {
        return !r.is_neg();
    }
    eval_f64_simple(arena, id).is_some_and(|v| v >= -1e-15)
}

fn get_sym(inputs: &[(PhysVar, ExprId)], v: PhysVar) -> ExprId {
    inputs
        .iter()
        .find(|(pv, _)| *pv == v)
        .map(|(_, e)| *e)
        .expect("all other law variables verified present")
}

fn check_expr_domain(arena: &ExprArena, var: PhysVar, expr: ExprId) -> Result<(), PhysError> {
    if let ExprNode::Rat(r) = arena.node(expr) {
        return check_physical_domain(var, r);
    }
    if matches!(var, PhysVar::M | PhysVar::Res)
        && eval_f64_simple(arena, expr).is_some_and(|v| v <= 0.0)
    {
        return Err(PhysError::InvalidPhysicalDomain(format!(
            "'{}' must be strictly positive",
            var.symbol()
        )));
    }
    if matches!(var, PhysVar::T | PhysVar::K)
        && eval_f64_simple(arena, expr).is_some_and(|v| v < -1e-15)
    {
        return Err(PhysError::InvalidPhysicalDomain(format!(
            "'{}' cannot be negative",
            var.symbol()
        )));
    }
    Ok(())
}

fn expr_solved(
    arena: &mut ExprArena,
    raw: ExprId,
    target: PhysVar,
    notes: Vec<String>,
    budget: &mut Budget,
) -> Result<LawSolved, PhysError> {
    let g = simplify_identities(arena, raw, budget)?;
    let expr = g.final_expr;
    check_expr_domain(arena, target, expr)?;
    let rat = match arena.node(expr) {
        ExprNode::Rat(r) => Some(r.clone()),
        _ => None,
    };
    Ok(LawSolved {
        val: KnownVal { expr, rat },
        notes,
    })
}

fn expr_sqrt_solved(
    arena: &mut ExprArena,
    radicand_raw: ExprId,
    var: PhysVar,
    mut notes: Vec<String>,
    budget: &mut Budget,
) -> Result<LawSolved, PhysError> {
    let rad = simplify_identities(arena, radicand_raw, budget)?.final_expr;
    if !is_approx_non_neg(arena, rad) {
        return Err(PhysError::InvalidPhysicalDomain(format!(
            "negative radicand when solving for {}",
            var.symbol()
        )));
    }
    let sqrt_e = arena.unary(UnaryOp::Sqrt, rad, budget)?;
    let expr = simplify_identities(arena, sqrt_e, budget)?.final_expr;
    if !matches!(arena.node(rad), ExprNode::Rat(r) if r.is_zero()) {
        notes.push(format!(
            "selected non-negative principal root for {} >= 0",
            var.symbol()
        ));
    }
    let rat = match arena.node(expr) {
        ExprNode::Rat(r) => Some(r.clone()),
        _ => None,
    };
    Ok(LawSolved {
        val: KnownVal { expr, rat },
        notes,
    })
}

fn solve_law_symbolic(
    arena: &mut ExprArena,
    law: LawId,
    unknown: PhysVar,
    inputs: &[(PhysVar, ExprId)],
    budget: &mut Budget,
) -> Result<LawSolved, PhysError> {
    let half = arena.rat(ExactRat::Small(1, 2), budget)?;
    let two = arena.int(2, budget)?;
    let notes = Vec::new();
    let sq = |ar: &mut ExprArena, v: ExprId, b: &mut Budget| -> Result<ExprId, PhysError> {
        let e2 = ar.int(2, b)?;
        Ok(ar.pow(v, e2, b)?)
    };

    match (law, unknown) {
        (LawId::KinematicsVelocityTime, PhysVar::V) => {
            let at = arena.mul(vec![get_sym(inputs, PhysVar::A), get_sym(inputs, PhysVar::T)], budget)?;
            let r = arena.add(vec![get_sym(inputs, PhysVar::V0), at], budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KinematicsVelocityTime, PhysVar::V0) => {
            let at = arena.mul(vec![get_sym(inputs, PhysVar::A), get_sym(inputs, PhysVar::T)], budget)?;
            let r = arena.sub(get_sym(inputs, PhysVar::V), at, budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KinematicsVelocityTime, PhysVar::A | PhysVar::T) => {
            let num = arena.sub(get_sym(inputs, PhysVar::V), get_sym(inputs, PhysVar::V0), budget)?;
            let den = get_sym(inputs, if unknown == PhysVar::A { PhysVar::T } else { PhysVar::A });
            let r = arena.div(num, den, budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KinematicsTorricelli, PhysVar::V) => {
            let v0_2 = sq(arena, get_sym(inputs, PhysVar::V0), budget)?;
            let adx = arena.mul(vec![two, get_sym(inputs, PhysVar::A), get_sym(inputs, PhysVar::Dx)], budget)?;
            let sum = arena.add(vec![v0_2, adx], budget)?;
            expr_sqrt_solved(arena, sum, unknown, notes, budget)
        }
        (LawId::KinematicsTorricelli, PhysVar::V0) => {
            let v2 = sq(arena, get_sym(inputs, PhysVar::V), budget)?;
            let adx = arena.mul(vec![two, get_sym(inputs, PhysVar::A), get_sym(inputs, PhysVar::Dx)], budget)?;
            let diff = arena.sub(v2, adx, budget)?;
            expr_sqrt_solved(arena, diff, unknown, notes, budget)
        }
        (LawId::KinematicsTorricelli, PhysVar::A | PhysVar::Dx) => {
            let v2 = sq(arena, get_sym(inputs, PhysVar::V), budget)?;
            let v0_2 = sq(arena, get_sym(inputs, PhysVar::V0), budget)?;
            let num = arena.sub(v2, v0_2, budget)?;
            let den_v = get_sym(inputs, if unknown == PhysVar::A { PhysVar::Dx } else { PhysVar::A });
            let den = arena.mul(vec![two, den_v], budget)?;
            let r = arena.div(num, den, budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KinematicsAverageVelocity, PhysVar::Dx) => {
            let sum = arena.add(vec![get_sym(inputs, PhysVar::V0), get_sym(inputs, PhysVar::V)], budget)?;
            let r = arena.mul(vec![sum, half, get_sym(inputs, PhysVar::T)], budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KinematicsAverageVelocity, PhysVar::T) => {
            let sum = arena.add(vec![get_sym(inputs, PhysVar::V0), get_sym(inputs, PhysVar::V)], budget)?;
            let avg = arena.mul(vec![sum, half], budget)?;
            let r = arena.div(get_sym(inputs, PhysVar::Dx), avg, budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KinematicsAverageVelocity, PhysVar::V | PhysVar::V0) => {
            let other = if unknown == PhysVar::V { PhysVar::V0 } else { PhysVar::V };
            let num = arena.mul(vec![two, get_sym(inputs, PhysVar::Dx)], budget)?;
            let q = arena.div(num, get_sym(inputs, PhysVar::T), budget)?;
            let r = arena.sub(q, get_sym(inputs, other), budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::NewtonSecondLaw, PhysVar::F)
        | (LawId::WorkConstantForce, PhysVar::W)
        | (LawId::MomentumDef, PhysVar::Momentum)
        | (LawId::PowerForceVelocity, PhysVar::Power)
        | (LawId::OhmsLaw, PhysVar::Volt)
        | (LawId::ElectricPowerVI, PhysVar::Power)
        | (LawId::ChargeCurrentTime, PhysVar::Charge) => {
            let prod_vars = match law {
                LawId::NewtonSecondLaw => (PhysVar::M, PhysVar::A),
                LawId::WorkConstantForce => (PhysVar::F, PhysVar::Dx),
                LawId::MomentumDef => (PhysVar::M, PhysVar::V),
                LawId::PowerForceVelocity => (PhysVar::F, PhysVar::V),
                LawId::OhmsLaw => (PhysVar::Curr, PhysVar::Res),
                LawId::ElectricPowerVI => (PhysVar::Volt, PhysVar::Curr),
                LawId::ChargeCurrentTime => (PhysVar::Curr, PhysVar::T),
                _ => unreachable!(),
            };
            let r = arena.mul(vec![get_sym(inputs, prod_vars.0), get_sym(inputs, prod_vars.1)], budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::NewtonSecondLaw, PhysVar::M | PhysVar::A)
        | (LawId::MomentumDef, PhysVar::M | PhysVar::V)
        | (LawId::WorkConstantForce, PhysVar::F | PhysVar::Dx)
        | (LawId::PowerWorkTime, PhysVar::T)
        | (LawId::PowerForceVelocity, PhysVar::F | PhysVar::V)
        | (LawId::OhmsLaw, PhysVar::Curr | PhysVar::Res)
        | (LawId::ElectricPowerVI, PhysVar::Volt | PhysVar::Curr)
        | (LawId::ChargeCurrentTime, PhysVar::Curr | PhysVar::T) => {
            let (num_v, a_v, b_v) = match law {
                LawId::NewtonSecondLaw => (PhysVar::F, PhysVar::M, PhysVar::A),
                LawId::MomentumDef => (PhysVar::Momentum, PhysVar::M, PhysVar::V),
                LawId::WorkConstantForce => (PhysVar::W, PhysVar::F, PhysVar::Dx),
                LawId::PowerWorkTime => (PhysVar::W, PhysVar::Power, PhysVar::T),
                LawId::PowerForceVelocity => (PhysVar::Power, PhysVar::F, PhysVar::V),
                LawId::OhmsLaw => (PhysVar::Volt, PhysVar::Curr, PhysVar::Res),
                LawId::ElectricPowerVI => (PhysVar::Power, PhysVar::Volt, PhysVar::Curr),
                LawId::ChargeCurrentTime => (PhysVar::Charge, PhysVar::Curr, PhysVar::T),
                _ => unreachable!(),
            };
            let den_v = if unknown == a_v { b_v } else { a_v };
            let r = arena.div(get_sym(inputs, num_v), get_sym(inputs, den_v), budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::PowerWorkTime, PhysVar::Power) => {
            let r = arena.div(get_sym(inputs, PhysVar::W), get_sym(inputs, PhysVar::T), budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::PowerWorkTime, PhysVar::W) => {
            let r = arena.mul(vec![get_sym(inputs, PhysVar::Power), get_sym(inputs, PhysVar::T)], budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KineticEnergy, PhysVar::K) => {
            let v2 = sq(arena, get_sym(inputs, PhysVar::V), budget)?;
            let r = arena.mul(vec![half, get_sym(inputs, PhysVar::M), v2], budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KineticEnergy, PhysVar::M) => {
            let v2 = sq(arena, get_sym(inputs, PhysVar::V), budget)?;
            let num = arena.mul(vec![two, get_sym(inputs, PhysVar::K)], budget)?;
            let r = arena.div(num, v2, budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KineticEnergy, PhysVar::V) => {
            let num = arena.mul(vec![two, get_sym(inputs, PhysVar::K)], budget)?;
            let rad = arena.div(num, get_sym(inputs, PhysVar::M), budget)?;
            expr_sqrt_solved(arena, rad, unknown, notes, budget)
        }
        (LawId::WorkEnergyTheorem, PhysVar::W) => {
            let v2 = sq(arena, get_sym(inputs, PhysVar::V), budget)?;
            let v0_2 = sq(arena, get_sym(inputs, PhysVar::V0), budget)?;
            let dv2 = arena.sub(v2, v0_2, budget)?;
            let r = arena.mul(vec![half, get_sym(inputs, PhysVar::M), dv2], budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::WorkEnergyTheorem, PhysVar::V) => {
            let v0_2 = sq(arena, get_sym(inputs, PhysVar::V0), budget)?;
            let tw = arena.mul(vec![two, get_sym(inputs, PhysVar::W)], budget)?;
            let dw = arena.div(tw, get_sym(inputs, PhysVar::M), budget)?;
            let rad = arena.add(vec![v0_2, dw], budget)?;
            expr_sqrt_solved(arena, rad, unknown, notes, budget)
        }
        (LawId::WorkEnergyTheorem, PhysVar::V0) => {
            let v2 = sq(arena, get_sym(inputs, PhysVar::V), budget)?;
            let tw = arena.mul(vec![two, get_sym(inputs, PhysVar::W)], budget)?;
            let dw = arena.div(tw, get_sym(inputs, PhysVar::M), budget)?;
            let rad = arena.sub(v2, dw, budget)?;
            expr_sqrt_solved(arena, rad, unknown, notes, budget)
        }
        (LawId::WorkEnergyTheorem, PhysVar::M) => {
            let v2 = sq(arena, get_sym(inputs, PhysVar::V), budget)?;
            let v0_2 = sq(arena, get_sym(inputs, PhysVar::V0), budget)?;
            let dv2 = arena.sub(v2, v0_2, budget)?;
            let num = arena.mul(vec![two, get_sym(inputs, PhysVar::W)], budget)?;
            let r = arena.div(num, dv2, budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::GravitationalPotential, PhysVar::Ug) => {
            let r = arena.mul(
                vec![
                    get_sym(inputs, PhysVar::M),
                    get_sym(inputs, PhysVar::G),
                    get_sym(inputs, PhysVar::H),
                ],
                budget,
            )?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::GravitationalPotential, PhysVar::M | PhysVar::G | PhysVar::H) => {
            let (a_v, b_v) = match unknown {
                PhysVar::M => (PhysVar::G, PhysVar::H),
                PhysVar::G => (PhysVar::M, PhysVar::H),
                _ => (PhysVar::M, PhysVar::G),
            };
            let den = arena.mul(vec![get_sym(inputs, a_v), get_sym(inputs, b_v)], budget)?;
            let r = arena.div(get_sym(inputs, PhysVar::Ug), den, budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KineticMomentum, PhysVar::K) => {
            let p2 = sq(arena, get_sym(inputs, PhysVar::Momentum), budget)?;
            let den = arena.mul(vec![two, get_sym(inputs, PhysVar::M)], budget)?;
            let r = arena.div(p2, den, budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KineticMomentum, PhysVar::M) => {
            let p2 = sq(arena, get_sym(inputs, PhysVar::Momentum), budget)?;
            let den = arena.mul(vec![two, get_sym(inputs, PhysVar::K)], budget)?;
            let r = arena.div(p2, den, budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::KineticMomentum, PhysVar::Momentum) => {
            let rad = arena.mul(
                vec![two, get_sym(inputs, PhysVar::M), get_sym(inputs, PhysVar::K)],
                budget,
            )?;
            expr_sqrt_solved(arena, rad, unknown, notes, budget)
        }
        (LawId::ElectricPowerI2R, PhysVar::Power) => {
            let i2 = sq(arena, get_sym(inputs, PhysVar::Curr), budget)?;
            let r = arena.mul(vec![i2, get_sym(inputs, PhysVar::Res)], budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::ElectricPowerI2R, PhysVar::Res) => {
            let i2 = sq(arena, get_sym(inputs, PhysVar::Curr), budget)?;
            let r = arena.div(get_sym(inputs, PhysVar::Power), i2, budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::ElectricPowerI2R, PhysVar::Curr) => {
            let rad = arena.div(get_sym(inputs, PhysVar::Power), get_sym(inputs, PhysVar::Res), budget)?;
            expr_sqrt_solved(arena, rad, unknown, notes, budget)
        }
        (LawId::ElectricPowerV2R, PhysVar::Power) => {
            let v2 = sq(arena, get_sym(inputs, PhysVar::Volt), budget)?;
            let r = arena.div(v2, get_sym(inputs, PhysVar::Res), budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::ElectricPowerV2R, PhysVar::Res) => {
            let v2 = sq(arena, get_sym(inputs, PhysVar::Volt), budget)?;
            let r = arena.div(v2, get_sym(inputs, PhysVar::Power), budget)?;
            expr_solved(arena, r, unknown, notes, budget)
        }
        (LawId::ElectricPowerV2R, PhysVar::Volt) => {
            let rad = arena.mul(vec![get_sym(inputs, PhysVar::Power), get_sym(inputs, PhysVar::Res)], budget)?;
            expr_sqrt_solved(arena, rad, unknown, notes, budget)
        }
        _ => Err(PhysError::InvalidPhysicalDomain(String::from(
            "symbolic law variable unsupported",
        ))),
    }
}

fn eval_f64_simple(arena: &ExprArena, id: ExprId) -> Option<f64> {
    match arena.node(id) {
        ExprNode::Rat(r) => Some(r.to_f64_approx()),
        ExprNode::Add(xs) => {
            let mut s = 0.0;
            for &x in xs {
                s += eval_f64_simple(arena, x)?;
            }
            Some(s)
        }
        ExprNode::Mul(xs) => {
            let mut p = 1.0;
            for &x in xs {
                p *= eval_f64_simple(arena, x)?;
            }
            Some(p)
        }
        ExprNode::Unary(UnaryOp::Neg, x) => eval_f64_simple(arena, *x).map(|v| -v),
        ExprNode::Unary(UnaryOp::Sqrt, x) => eval_f64_simple(arena, *x).map(sqrt_f64),
        _ => None,
    }
}

fn sqrt_f64(x: f64) -> f64 {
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
