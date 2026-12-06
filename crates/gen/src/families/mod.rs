pub mod adversarial;
pub mod chemistry;
pub mod cross_domain;
pub mod math_algebra;
pub mod math_calculus;
pub mod math_competition;
pub mod math_equiv_arith;
pub mod math_linalg_nt;
pub mod math_v07;
pub mod physics;

use crate::config::{CurriculumProfile, DifficultyVec, Domain, SyntheticSample, TraceMode};
use crate::rng::SplitMix64;

/// Pick a `(difficulty_tier, family_bucket)` according to requested domain and curriculum profile.
pub fn pick_tier(profile: CurriculumProfile, rng: &mut SplitMix64) -> u8 {
    match profile {
        CurriculumProfile::Pretrain => match rng.next_u64() % 100 {
            0..=29 => 1,
            30..=64 => 2,
            65..=84 => 3,
            85..=94 => 4,
            _ => 5,
        },
        CurriculumProfile::Balanced => match rng.next_u64() % 100 {
            0..=14 => 1,
            15..=44 => 2,
            45..=74 => 3,
            75..=89 => 4,
            _ => 5,
        },
        CurriculumProfile::Hard => match rng.next_u64() % 100 {
            0..=4 => 1,
            5..=19 => 2,
            20..=49 => 3,
            50..=79 => 4,
            _ => 5,
        },
    }
}

pub fn generate_one_v2(
    id: u64,
    domain: Domain,
    diff: &DifficultyVec,
    trace_mode: TraceMode,
    curriculum: CurriculumProfile,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let tier = pick_tier(curriculum, rng);

    match domain {
        Domain::Math => match rng.next_u64() % 100 {
            0..=23 => math_equiv_arith::gen_math_equiv_arith(id, tier, diff, trace_mode, rng),
            24..=47 => math_algebra::gen_math_algebra(id, tier, diff, trace_mode, rng),
            48..=63 => math_calculus::gen_math_calculus(id, tier, diff, trace_mode, rng),
            64..=73 => math_linalg_nt::gen_math_linalg_nt(id, tier, diff, trace_mode, rng),
            74..=85 => math_competition::gen_math_competition(id, tier, diff, trace_mode, rng),
            86..=94 => math_v07::gen_math_v07(id, tier, diff, trace_mode, rng),
            _ => adversarial::gen_adversarial(id, tier, diff, trace_mode, rng),
        },
        Domain::Physics => match rng.next_u64() % 100 {
            0..=79 => physics::gen_physics(id, tier, diff, trace_mode, rng),
            80..=89 => cross_domain::gen_cross_domain(id, tier, rng),
            _ => adversarial::gen_adversarial(id, tier, diff, trace_mode, rng),
        },
        Domain::Chemistry => match rng.next_u64() % 100 {
            0..=82 => chemistry::gen_chemistry(id, tier, diff, trace_mode, rng),
            83..=91 => cross_domain::gen_cross_domain(id, tier, rng),
            _ => adversarial::gen_adversarial(id, tier, diff, trace_mode, rng),
        },
        Domain::Mixed => match rng.next_u64() % 100 {
            0..=13 => math_equiv_arith::gen_math_equiv_arith(id, tier, diff, trace_mode, rng),
            14..=27 => math_algebra::gen_math_algebra(id, tier, diff, trace_mode, rng),
            28..=37 => math_calculus::gen_math_calculus(id, tier, diff, trace_mode, rng),
            38..=47 => math_linalg_nt::gen_math_linalg_nt(id, tier, diff, trace_mode, rng),
            48..=56 => math_competition::gen_math_competition(id, tier, diff, trace_mode, rng),
            57..=63 => math_v07::gen_math_v07(id, tier, diff, trace_mode, rng),
            64..=77 => physics::gen_physics(id, tier, diff, trace_mode, rng),
            78..=89 => chemistry::gen_chemistry(id, tier, diff, trace_mode, rng),
            90..=94 => cross_domain::gen_cross_domain(id, tier, rng),
            _ => adversarial::gen_adversarial(id, tier, diff, trace_mode, rng),
        },
    }
}

pub fn generate_for_tag_v2(
    id: u64,
    tag: &str,
    diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let tier = diff.depth.clamp(1, 5);
    match tag {
        "equiv" | "simplify" | "fraction" | "prime_cancel" => {
            math_equiv_arith::gen_math_equiv_arith(id, tier, diff, trace_mode, rng)
        }
        "quadratic" | "multi_path" | "factoring" | "partial_fractions" | "expand" => {
            math_algebra::gen_math_algebra(id, tier, diff, trace_mode, rng)
        }
        "cubic" => math_algebra::gen_linear_quadratic_cubic(id, 4, diff, trace_mode, rng),
        "inequality" => math_algebra::gen_inequality_interval(id, tier, rng),
        "number_theory" | "crt" | "diophantine" | "linalg" | "rref" => {
            math_linalg_nt::gen_math_linalg_nt(id, tier, diff, trace_mode, rng)
        }
        "calculus" | "diff" | "integrate" | "taylor" | "limit" => {
            math_calculus::gen_math_calculus(id, tier, diff, trace_mode, rng)
        }
        "physics" | "kinematics" | "work_energy" | "ode" | "rlc" | "rc" | "units" | "dimcheck" => {
            physics::gen_physics(id, tier, diff, trace_mode, rng)
        }
        "relativity" | "quantum" | "bohr" | "lorentz" | "rotation" | "circuits"
        | "photoelectric" => physics::gen_phys_modern_vec(id, tier, trace_mode, rng),
        "redox" | "balance" | "stoich" | "chem_eq" | "gibbs" | "ph" | "chemistry" => {
            chemistry::gen_chemistry(id, tier, diff, trace_mode, rng)
        }
        "smiles" | "ice" | "arrhenius" | "faraday" => {
            chemistry::gen_chem_advanced_v06(id, tier, trace_mode, rng)
        }
        "vieta" | "telescoping" | "am_gm" | "cauchy_schwarz" | "mod_pow" | "ode2" | "grad"
        | "sys2" | "deg4" | "competition" => {
            math_competition::gen_math_competition(id, tier, diff, trace_mode, rng)
        }
        "combinatorics" | "stats" | "linreg" | "critical2d" | "radical" | "v07" => {
            math_v07::gen_math_v07(id, tier, diff, trace_mode, rng)
        }
        "cross_domain" => cross_domain::gen_cross_domain(id, tier, rng),
        "counterexample" | "unsolvable" | "backtrack" | "distractor" | "tir_error_recovery" => {
            adversarial::gen_adversarial(id, tier, diff, trace_mode, rng)
        }
        _ => generate_one_v2(id, Domain::Mixed, diff, trace_mode, CurriculumProfile::Balanced, rng),
    }
}
