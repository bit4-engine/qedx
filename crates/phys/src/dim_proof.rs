use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use qedx_core::{ExprArena, ExprId, ExprNode, RelOp, UnaryOp};
use qedx_units::DimVec;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimProofResult {
    pub valid: bool,
    pub lhs_dim: Option<DimVec>,
    pub rhs_dim: Option<DimVec>,
    pub steps: Vec<String>,
    pub reason: Option<String>,
}

/// Infer the SI dimensional vector of `expr` given variable dimensions `(name, DimVec)`.
pub fn infer_dim(
    arena: &ExprArena,
    expr: ExprId,
    var_dims: &[(String, DimVec)],
) -> Result<DimVec, String> {
    match arena.node(expr) {
        ExprNode::Rat(_) | ExprNode::Const(_) => Ok(DimVec::DIMENSIONLESS),
        ExprNode::Var(sym) => {
            let name = arena.sym_name(*sym);
            var_dims
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, d)| *d)
                .ok_or_else(|| format!("unknown dimension for variable '{name}'"))
        }
        ExprNode::Add(terms) => {
            let Some(&first) = terms.first() else {
                return Ok(DimVec::DIMENSIONLESS);
            };
            let first_dim = infer_dim(arena, first, var_dims)?;
            for &t in &terms[1..] {
                let d = infer_dim(arena, t, var_dims)?;
                if d != first_dim {
                    return Err(format!(
                        "dimensional mismatch in addition: {first_dim} vs {d}"
                    ));
                }
            }
            Ok(first_dim)
        }
        ExprNode::Mul(factors) => {
            let mut acc = DimVec::DIMENSIONLESS;
            for &f in factors {
                let fd = infer_dim(arena, f, var_dims)?;
                acc = acc
                    .checked_mul(fd)
                    .map_err(|e| format!("exponent overflow in product: {e}"))?;
            }
            Ok(acc)
        }
        ExprNode::Pow(base, exp) => {
            let b_dim = infer_dim(arena, *base, var_dims)?;
            if b_dim.is_dimensionless() {
                return Ok(DimVec::DIMENSIONLESS);
            }
            let ExprNode::Rat(er) = arena.node(*exp) else {
                return Err(String::from(
                    "exponent of dimensional quantity must be a rational constant",
                ));
            };
            let Some(p) = er.num().to_i64().and_then(|v| i8::try_from(v).ok()) else {
                return Err(String::from("dimensional exponent numerator out of range"));
            };
            let Some(q) = er.den().to_i64().and_then(|v| i8::try_from(v).ok()) else {
                return Err(String::from("dimensional exponent denominator out of range"));
            };
            let powered = b_dim
                .checked_pow(p)
                .map_err(|e| format!("exponent overflow in power: {e}"))?;
            powered
                .checked_div_scalar(q)
                .map_err(|_| format!("fractional power {p}/{q} invalid for dimension {b_dim}"))
        }
        ExprNode::Unary(op, arg) => {
            let d = infer_dim(arena, *arg, var_dims)?;
            match op {
                UnaryOp::Neg | UnaryOp::Abs => Ok(d),
                UnaryOp::Sqrt => d
                    .checked_div_scalar(2)
                    .map_err(|_| format!("square root invalid for dimension {d}")),
                UnaryOp::Factorial
                | UnaryOp::Sin
                | UnaryOp::Cos
                | UnaryOp::Tan
                | UnaryOp::Sec
                | UnaryOp::Csc
                | UnaryOp::Cot
                | UnaryOp::Asin
                | UnaryOp::Acos
                | UnaryOp::Atan
                | UnaryOp::Sinh
                | UnaryOp::Cosh
                | UnaryOp::Tanh
                | UnaryOp::Asinh
                | UnaryOp::Acosh
                | UnaryOp::Atanh
                | UnaryOp::Ln
                | UnaryOp::Log10
                | UnaryOp::Log2
                | UnaryOp::Exp
                | UnaryOp::Floor
                | UnaryOp::Ceil
                | UnaryOp::Round
                | UnaryOp::Sign => {
                    if !d.is_dimensionless() {
                        return Err(format!(
                            "transcendental function requires dimensionless argument, found {d}"
                        ));
                    }
                    Ok(DimVec::DIMENSIONLESS)
                }
            }
        }
        ExprNode::Rel(_, _, _) => Err(String::from("nested relation inside expression")),
    }
}

/// Prove or refute dimensional consistency of a physical relation `lhs = rhs` (or `<, <=, >, >=`).
pub fn prove_dimensional_consistency(
    arena: &ExprArena,
    rel_expr: ExprId,
    var_dims: &[(String, DimVec)],
) -> DimProofResult {
    let mut steps = Vec::new();
    let ExprNode::Rel(op, lhs, rhs) = arena.node(rel_expr) else {
        return DimProofResult {
            valid: false,
            lhs_dim: None,
            rhs_dim: None,
            steps,
            reason: Some(String::from("expected a relation such as 'F = m * a'")),
        };
    };
    let _ = op;

    let lhs_dim = match infer_dim(arena, *lhs, var_dims) {
        Ok(d) => {
            steps.push(format!("[LHS] = {d}"));
            d
        }
        Err(err) => {
            return DimProofResult {
                valid: false,
                lhs_dim: None,
                rhs_dim: None,
                steps,
                reason: Some(err),
            };
        }
    };

    let rhs_dim = match infer_dim(arena, *rhs, var_dims) {
        Ok(d) => {
            steps.push(format!("[RHS] = {d}"));
            d
        }
        Err(err) => {
            return DimProofResult {
                valid: false,
                lhs_dim: Some(lhs_dim),
                rhs_dim: None,
                steps,
                reason: Some(err),
            };
        }
    };

    if lhs_dim == rhs_dim {
        steps.push(format!("dimensionally consistent: {lhs_dim} == {rhs_dim}"));
        DimProofResult {
            valid: true,
            lhs_dim: Some(lhs_dim),
            rhs_dim: Some(rhs_dim),
            steps,
            reason: None,
        }
    } else {
        let msg = format!("dimensional mismatch: LHS has {lhs_dim}, RHS has {rhs_dim}");
        steps.push(msg.clone());
        DimProofResult {
            valid: false,
            lhs_dim: Some(lhs_dim),
            rhs_dim: Some(rhs_dim),
            steps,
            reason: Some(msg),
        }
    }
}

/// Convenience parser for dimension names used in CLI/tests.
pub fn parse_dim_name(name: &str) -> Option<DimVec> {
    match name.trim().to_ascii_lowercase().as_str() {
        "1" | "dimless" | "dimensionless" => Some(DimVec::DIMENSIONLESS),
        "m" | "mass" => Some(DimVec::MASS),
        "l" | "length" | "distance" => Some(DimVec::LENGTH),
        "t" | "time" | "period" => Some(DimVec::TIME),
        "i" | "current" => Some(DimVec::CURRENT),
        "temp" | "temperature" => Some(DimVec::TEMP),
        "n" | "amount" => Some(DimVec::AMOUNT),
        "v" | "velocity" | "speed" => Some(DimVec::VELOCITY),
        "a" | "accel" | "acceleration" | "g" | "gravity" => Some(DimVec::ACCEL),
        "area" => Some(DimVec::AREA),
        "volume" => Some(DimVec::VOLUME),
        "f" | "force" => Some(DimVec::FORCE),
        "e" | "energy" | "work" => Some(DimVec::ENERGY),
        "p" | "power" => Some(DimVec::POWER),
        "pressure" => Some(DimVec::PRESSURE),
        "q" | "charge" => Some(DimVec::CHARGE),
        "volt" | "voltage" => Some(DimVec::VOLTAGE),
        "r" | "resistance" => Some(DimVec::RESISTANCE),
        "freq" | "frequency" => Some(DimVec::FREQUENCY),
        "momentum" => Some(DimVec::MOMENTUM),
        _ => None,
    }
}

pub fn check_relation_op(op: RelOp) -> bool {
    matches!(op, RelOp::Eq | RelOp::Lt | RelOp::Le | RelOp::Gt | RelOp::Ge)
}
