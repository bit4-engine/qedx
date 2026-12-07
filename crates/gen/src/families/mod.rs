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

/// Generate a sample strictly matching an exact family identifier or diagnostic error/rule tag
/// at the requested `difficulty_tier`.
pub fn generate_for_family_exact(
    id: u64,
    family_or_rule: &str,
    difficulty_tier: u8,
    diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let tier = difficulty_tier.clamp(1, 5);
    match family_or_rule.trim() {
        // Exact math_equiv_arith families
        "equiv_frac_decimal" => math_equiv_arith::gen_equiv_frac_decimal(id, tier, trace_mode, rng),
        "prime_cancel_ratio" => math_equiv_arith::gen_prime_cancel_ratio(id, tier, rng),
        "distributive_mental" => math_equiv_arith::gen_distributive_mental(id, tier, rng),
        "radical_exponent_norm" => math_equiv_arith::gen_radical_exponent_norm(id, tier, rng),
        "algebraic_equiv_judge" => math_equiv_arith::gen_algebraic_equiv_judge(id, tier, trace_mode, rng),
        "stepgraph_simplify" => math_equiv_arith::gen_stepgraph_simplify(id, tier, rng),
        "exact_frac_chain" => math_equiv_arith::gen_exact_frac_chain(id, tier, rng),

        // Exact math_algebra families
        "poly_expand_factor" => math_algebra::gen_poly_expand_factor(id, tier, rng),
        "partial_fractions" => math_algebra::gen_partial_fractions(id, tier, trace_mode, rng),
        "factor_cancel_rational" => math_algebra::gen_factor_cancel_rational(id, tier, rng),
        "linear_quadratic_cubic" => {
            math_algebra::gen_linear_quadratic_cubic(id, tier, diff, trace_mode, rng)
        }
        "complex_quadratic" => math_algebra::gen_complex_quadratic(id, tier, trace_mode, rng),
        "nonlinear_elementary" => math_algebra::gen_nonlinear_elementary(id, tier, rng),
        "inequality_interval" => math_algebra::gen_inequality_interval(id, tier, rng),

        // Exact math_calculus families
        "diff_dense" => math_calculus::gen_diff_dense(id, tier, diff, trace_mode, rng),
        "integrate_dense" => math_calculus::gen_integrate_dense(id, tier, diff, trace_mode, rng),
        "definite_integral" => math_calculus::gen_definite_integral_dense(id, tier, rng),
        "limit_lhopital" => math_calculus::gen_limit_lhopital_dense(id, tier, rng),
        "taylor_dense" => math_calculus::gen_taylor_dense(id, tier, rng),
        "numeric_simpson_roots" => math_calculus::gen_numeric_quad_roots(id, tier, rng),

        // Exact math_linalg_nt families
        "matrix_rref_solve" => math_linalg_nt::gen_matrix_rref_solve(id, tier, trace_mode, rng),
        "matrix_det_inv" => math_linalg_nt::gen_matrix_det_inv(id, tier, rng),
        "matrix_eig_matmul" => math_linalg_nt::gen_matrix_eig_matmul(id, tier, rng),
        "nt_crt_xgcd_dioph" => math_linalg_nt::gen_nt_crt_xgcd_dioph(id, tier, trace_mode, rng),
        "combinatorics_prob" => math_linalg_nt::gen_combinatorics_prob(id, tier, rng),
        "formal_proofs" => math_linalg_nt::gen_formal_proof(id, tier, rng),

        // Exact math_competition families
        "comp_vieta_symmetric" => math_competition::gen_comp_vieta_symmetric(id, tier, rng),
        "comp_telescoping_sum" => math_competition::gen_comp_telescoping_sum(id, tier, rng),
        "comp_ineq_amgm_cs" => math_competition::gen_comp_ineq_amgm_cs(id, tier, rng),
        "comp_mod_chain" => math_competition::gen_comp_mod_chain(id, tier, rng),
        "comp_deg4_sys2_ode2" => math_competition::gen_comp_deg4_sys2_ode2(id, tier, trace_mode, rng),

        // Exact math_v07 families
        "v07_combinatorics" => math_v07::gen_v07_combinatorics(id, tier, trace_mode, rng),
        "v07_rational_gcd_radical" => {
            math_v07::gen_v07_rational_gcd_radical(id, tier, trace_mode, rng)
        }
        "v07_stats_linreg" => math_v07::gen_v07_stats_linreg(id, tier, trace_mode, rng),
        "v07_limits_critical2d" => math_v07::gen_v07_limits_critical2d(id, tier, trace_mode, rng),

        // Exact physics families
        "phys_kinematics_energy" => physics::gen_phys_kinematics_energy(id, tier, rng),
        "phys_thermo" => physics::gen_phys_thermo(id, tier, rng),
        "phys_waves_optics" => physics::gen_phys_waves_optics(id, tier, rng),
        "phys_fluids_em" => physics::gen_phys_fluids_em(id, tier, rng),
        "phys_ode" => physics::gen_phys_ode(id, tier, rng),
        "phys_modern_vec" => physics::gen_phys_modern_vec(id, tier, trace_mode, rng),
        "phys_units_dense" => physics::gen_phys_units_dense(id, tier, diff, trace_mode, rng),
        "phys_dimcheck" => physics::gen_phys_dimcheck(id, tier, rng),

        // Exact chemistry families
        "chem_balance_dense" => chemistry::gen_chem_balance_dense(id, tier, trace_mode, rng),
        "chem_stoich_dense" => chemistry::gen_chem_stoich_dense(id, tier, rng),
        "chem_ph_buffer_ksp" => chemistry::gen_chem_ph_buffer_ksp(id, tier, rng),
        "chem_thermo_kinetics" => chemistry::gen_chem_thermo_kinetics(id, tier, rng),
        "chem_advanced_v06" => chemistry::gen_chem_advanced_v06(id, tier, trace_mode, rng),

        // Cross-domain & adversarial families
        "cross_chem_to_gas"
        | "cross_chem_to_thermo"
        | "cross_phys_to_complex"
        | "cross_unit_phys_calc" => cross_domain::gen_cross_domain(id, tier, rng),
        "adv_distractor" => adversarial::gen_adv_distractor(id, tier, rng),
        "adv_unsolvable_mismatch" => adversarial::gen_adv_unsolvable_mismatch(id, tier, rng),
        "adv_backtrack" => adversarial::gen_adv_backtrack(id, tier, rng),

        // Diagnostic Coach error kinds -> corresponding remedial practice generators
        "SignError" | "AlgebraicMismatch" | "NoProgress" | "ParseFailure" => {
            if rng.chance(50) {
                math_algebra::gen_linear_quadratic_cubic(id, tier, diff, trace_mode, rng)
            } else {
                math_algebra::gen_poly_expand_factor(id, tier, rng)
            }
        }
        "DerivativeRuleError" => math_calculus::gen_diff_dense(id, tier, diff, trace_mode, rng),
        "IntegralRuleError" => {
            if rng.chance(60) {
                math_calculus::gen_integrate_dense(id, tier, diff, trace_mode, rng)
            } else {
                math_calculus::gen_definite_integral_dense(id, tier, rng)
            }
        }
        "LimitRuleError" => {
            if rng.chance(50) {
                math_v07::gen_v07_limits_critical2d(id, tier, trace_mode, rng)
            } else {
                math_calculus::gen_limit_lhopital_dense(id, tier, rng)
            }
        }
        "UnitMismatch" => physics::gen_phys_units_dense(id, tier, diff, trace_mode, rng),
        "ConservationViolation" => chemistry::gen_chem_balance_dense(id, tier, trace_mode, rng),
        "DomainDropped" => math_algebra::gen_factor_cancel_rational(id, tier, rng),
        "ExtraneousRoot" => math_v07::gen_v07_rational_gcd_radical(id, tier, trace_mode, rng),
        "CombinatoricsStatsError" => {
            if rng.chance(50) {
                math_v07::gen_v07_combinatorics(id, tier, trace_mode, rng)
            } else {
                math_v07::gen_v07_stats_linreg(id, tier, trace_mode, rng)
            }
        }

        // General rule tags fallback
        other => {
            let mut d = *diff;
            d.depth = tier;
            generate_for_tag_v2(id, other, &d, trace_mode, rng)
        }
    }
}
