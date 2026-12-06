use alloc::vec::Vec;

use crate::ast::{ExprId, SymId};

/// Side-condition introduced during algebraic transformation or domain checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Constraint {
    NonZero(ExprId),
    NonNegative(ExprId),
    Positive(ExprId),
    Integer(SymId),
}

/// Deduplicated collection of side-conditions associated with a [`crate::step::StepGraph`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConstraintSet {
    pub items: Vec<Constraint>,
}

impl ConstraintSet {
    pub const fn new() -> Self {
        Self { items: Vec::new() }
    }

    pub fn insert(&mut self, c: Constraint) {
        if !self.items.contains(&c) {
            self.items.push(c);
        }
    }

    pub fn extend(&mut self, slice: &[Constraint]) {
        for &c in slice {
            self.insert(c);
        }
    }

    pub fn contains(&self, c: &Constraint) -> bool {
        self.items.contains(c)
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}
