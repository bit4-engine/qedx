#![warn(clippy::all)]

//! Synthetic STEM data factory (`qedx-gen`, v0.1c):
//! - Parallel deterministic Rayon backward synthesis across Math, Physics, and Chemistry
//! - Multi-Path, Backtrack, TIR, Tool-Error-Recovery, Proof/Refutation, and Unsolvable traces
//! - Online Hard-Example Mining driven by RLVR failure telemetry

pub mod config;
pub mod factory;
pub mod generators;
pub mod rng;

pub use config::{
    DifficultyVec, Domain, FailureTelemetry, GenConfig, SyntheticSample, TraceStyle,
};
pub use factory::{generate_batch, mine_hard_examples};
pub use qedx_core::StepGraph;
