use crate::error::{QedxError, QedxResult};

/// Deterministic resource budget preventing runaway allocations, fuel loops,
/// and explosive intermediate expression/integer growth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub fuel: u32,
    pub max_nodes: u32,
    pub max_bits: u32,
}

impl Budget {
    /// Conservative budget suited for in-browser WASM TIR execution.
    pub const fn default_wasm() -> Self {
        Self {
            fuel: 50_000,
            max_nodes: 16_384,
            max_bits: 4_096,
        }
    }

    /// Larger budget suited for native verification and synthetic data generation.
    pub const fn default_native() -> Self {
        Self {
            fuel: 500_000,
            max_nodes: 262_144,
            max_bits: 16_384,
        }
    }

    /// Construct a custom budget.
    pub const fn custom(fuel: u32, max_nodes: u32, max_bits: u32) -> Self {
        Self {
            fuel,
            max_nodes,
            max_bits,
        }
    }

    /// Consume `cost` units of fuel, failing with `FuelExhausted` when insufficient.
    #[inline]
    pub fn consume(&mut self, cost: u32) -> QedxResult<()> {
        if self.fuel < cost {
            self.fuel = 0;
            return Err(QedxError::FuelExhausted);
        }
        self.fuel -= cost;
        Ok(())
    }

    /// Verify that inserting into an arena up to `next_len` nodes stays within `max_nodes`.
    #[inline]
    pub fn check_nodes(&self, next_len: usize) -> QedxResult<()> {
        if next_len > self.max_nodes as usize {
            return Err(QedxError::NodeLimitExceeded);
        }
        Ok(())
    }

    /// Verify that an integer bit-width stays within `max_bits`.
    #[inline]
    pub fn check_bits(&self, bits: u32) -> QedxResult<()> {
        if bits > self.max_bits {
            return Err(QedxError::BitLimitExceeded);
        }
        Ok(())
    }
}

impl Default for Budget {
    fn default() -> Self {
        Self::default_native()
    }
}
