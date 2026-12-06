use core::fmt;

/// Unified error type returned by `qedx-core` operations.
///
/// Core operations never panic on resource exhaustion or invalid mathematical domains;
/// instead they return a deterministic `QedxError`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QedxError {
    FuelExhausted,
    NodeLimitExceeded,
    BitLimitExceeded,
    DivisionByZero,
    DomainError(&'static str),
    InvalidExpression(&'static str),
    ProofVerificationFailed {
        step_id: u32,
        reason: &'static str,
    },
}

pub type QedxResult<T> = Result<T, QedxError>;

impl fmt::Display for QedxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FuelExhausted => write!(f, "FuelExhausted"),
            Self::NodeLimitExceeded => write!(f, "NodeLimitExceeded"),
            Self::BitLimitExceeded => write!(f, "BitLimitExceeded"),
            Self::DivisionByZero => write!(f, "DivisionByZero"),
            Self::DomainError(msg) => write!(f, "DomainError: {msg}"),
            Self::InvalidExpression(msg) => write!(f, "InvalidExpression: {msg}"),
            Self::ProofVerificationFailed { step_id, reason } => {
                write!(f, "ProofVerificationFailed(step {step_id}): {reason}")
            }
        }
    }
}
