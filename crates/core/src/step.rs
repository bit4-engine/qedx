use alloc::string::String;
use alloc::vec::Vec;

use crate::ast::ExprId;
use crate::constraint::{Constraint, ConstraintSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StepId(pub u32);

/// Logical relationship between `before` and `after` in a [`Step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StepRelation {
    Equiv,
    Implies,
    Refutes,
    Definition,
    Check,
}

/// Detail level when rendering a [`StepGraph`] for Bit4 or human inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Verbosity {
    Compact,
    Standard,
    Pedagogic,
}

/// Closed set of rewrite/inference rules recorded in `StepGraph` and verified by `ProofKernel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuleId {
    ConstantFold,
    AddIdentity,
    MulIdentity,
    MulZero,
    FlattenAssoc,
    SortCanonical,
    CombineLikeTerms,
    CombinePowers,
    NegateSimplify,
    PowZero,
    PowOne,
    SqrtSimplify,
    DivRewrite,
    TrigIdentity,
    LogExpIdentity,
}

impl RuleId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConstantFold => "ConstantFold",
            Self::AddIdentity => "AddIdentity",
            Self::MulIdentity => "MulIdentity",
            Self::MulZero => "MulZero",
            Self::FlattenAssoc => "FlattenAssoc",
            Self::SortCanonical => "SortCanonical",
            Self::CombineLikeTerms => "CombineLikeTerms",
            Self::CombinePowers => "CombinePowers",
            Self::NegateSimplify => "NegateSimplify",
            Self::PowZero => "PowZero",
            Self::PowOne => "PowOne",
            Self::SqrtSimplify => "SqrtSimplify",
            Self::DivRewrite => "DivRewrite",
            Self::TrigIdentity => "TrigIdentity",
            Self::LogExpIdentity => "LogExpIdentity",
        }
    }

    /// Minimum verbosity tier at which this micro-step is displayed.
    pub const fn min_verbosity(self) -> Verbosity {
        match self {
            Self::FlattenAssoc | Self::SortCanonical => Verbosity::Pedagogic,
            Self::AddIdentity | Self::MulIdentity | Self::PowOne | Self::NegateSimplify => {
                Verbosity::Standard
            }
            Self::ConstantFold
            | Self::MulZero
            | Self::CombineLikeTerms
            | Self::CombinePowers
            | Self::PowZero
            | Self::SqrtSimplify
            | Self::DivRewrite
            | Self::TrigIdentity
            | Self::LogExpIdentity => Verbosity::Compact,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    pub id: StepId,
    pub parents: Vec<StepId>,
    pub rule_id: RuleId,
    pub relation: StepRelation,
    pub before: ExprId,
    pub after: ExprId,
    pub added_conditions: Vec<Constraint>,
    pub cost: u16,
    pub note: String,
}

/// Structured proof-carrying trace of a computation or derivation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepGraph {
    pub root: ExprId,
    pub final_expr: ExprId,
    pub steps: Vec<Step>,
    pub constraints: ConstraintSet,
}

impl StepGraph {
    pub fn steps_for_verbosity(&self, verbosity: Verbosity) -> Vec<&Step> {
        let rank = verbosity_rank(verbosity);
        self.steps
            .iter()
            .filter(|s| {
                verbosity == Verbosity::Pedagogic
                    || (s.cost > 0 && verbosity_rank(s.rule_id.min_verbosity()) <= rank)
            })
            .collect()
    }
}

#[inline]
const fn verbosity_rank(v: Verbosity) -> u8 {
    match v {
        Verbosity::Compact => 0,
        Verbosity::Standard => 1,
        Verbosity::Pedagogic => 2,
    }
}
