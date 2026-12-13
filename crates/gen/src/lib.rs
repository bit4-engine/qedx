#![warn(clippy::all)]

//! Synthetic STEM data factory (`qedx-gen` v2):
//! - Parallel deterministic Rayon Dense-Step synthesis across Math, Equivalence, Physics, Chemistry,
//!   Cross-Domain chains, Distractor traps, Unsolvable/Mismatch, and Backtrack traces
//! - `(family, difficulty_tier, template_id)` quota control + bounded-RAM `O(1)` `.jsonl.zst` streaming
//! - Layer-B verification & PRM filter pipeline (`filter_dataset`) for external datasets

pub mod config;
pub mod dialogue;
pub mod didactic;
pub mod drill;
pub mod factory;
pub mod families;
pub mod filter;
pub mod format_helpers;
pub mod quota;
pub mod rng;
pub mod streaming;

pub use config::{
    AnswerStyle, Compression, CurriculumProfile, DifficultyVec, Domain, FailureTelemetry,
    GenConfig, OutputFormat, StreamGenConfig, SyntheticSample, TraceMode, TraceStyle,
    estimate_tokens,
};
pub use dialogue::{
    DialogueArc, DialogueGenConfig, DialogueLevel, DialogueMessage, DialogueSample,
    DialogueTurnSpec, generate_dialogues, generate_level_exam, generate_level_exam_multiturn,
    normalized_math_signature,
};
pub use didactic::{
    ALL_ACTIVE_FAMILIES, DidacticCategory, DidacticConfig, DidacticDoc, DidacticStreamManifest,
    compute_derivation_ngram_dup_rate, concept_card_for_family, generate_didactic_batch,
    generate_didactic_stream, is_pure_cot_computable,
};
pub use drill::{generate_drill, generate_drill_for_families};
pub use factory::{
    generate_batch, generate_batch_for_families, generate_batch_with, mine_hard_examples,
    mine_hard_examples_for_families, mine_hard_examples_with,
};
pub use filter::{FilterConfig, FilterReport, ProseStepsMode, extract_math_from_step, filter_dataset};
pub use qedx_core::StepGraph;
pub use quota::prompt_fingerprint;
pub use streaming::{StreamManifest, generate_stream};
