#![no_std]
#![warn(clippy::all)]

//! RLVR & PRM Verifier (`qedx-verify`, v0.1c):
//! - Canonical symbolic + bounded expansion + sign-aware Schwartz-Zippel equivalence
//!   (`is_equiv_expr`, `is_equiv_str`, `is_equiv_qty_str`)
//! - 3-axis Process Reward Verifier (`score_math_steps`, `score_chem_reaction_step`)

extern crate alloc;

pub mod coach;
pub mod dialogue;
pub mod equiv;
pub mod eval;
pub mod prm;
pub mod proof_prm;
pub mod prose;

pub use coach::{CoachInput, CoachReport, check_answer_leak, diagnose_and_coach};
pub use dialogue::{
    DialogueTurnInput, DialogueVerifyReport, TurnCheckSpec, TurnKind, TurnVerifyResult,
    count_valid_tir_blocks, extract_tir_pairs, verify_assistant_prose_steps, verify_dialogue,
    verify_dialogue_with_tir,
};
pub use equiv::{
    EquivMode, EquivResult, EquivStatus, QtyTolerance, is_equiv_expr, is_equiv_expr_with_options,
    is_equiv_qty_str, is_equiv_str, is_equiv_str_with_options,
};
pub use eval::{eval_exact_rat, eval_f64_strict, expand_bounded};
pub use prm::{
    PrmErrorKind, PrmReport, StepScore, TirExecutor, score_chem_reaction_step, score_math_steps,
    score_math_steps_grounded, score_math_steps_grounded_with_tir,
};
pub use proof_prm::{TcbProofScore, score_proof_chain_tcb};
pub use prose::{
    check_user_invariants_preserved, extract_all_math_from_step, extract_math_from_step,
    extract_user_invariants, is_true_if_constant_eq,
};
pub use qedx_core::{StepGraph, verify_graph};
