pub mod adversarial;
pub mod chemistry;
pub mod cross_domain;
pub mod grad;
pub mod math_algebra;
pub mod math_calculus;
pub mod math_competition;
pub mod math_equiv_arith;
pub mod math_linalg_nt;
pub mod math_v07;
pub mod phd_research;
pub mod physics;
pub mod stem_expanded;
pub mod stem_expanded_v2;

use crate::config::{CurriculumProfile, DifficultyVec, Domain, SyntheticSample, TraceMode};
use crate::format_helpers::sample_matches_trace_mode;
use crate::rng::SplitMix64;

pub(crate) fn fmt_compact_f64(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    if v.abs() < 1e-12 {
        return String::from("0");
    }
    let av = v.abs();
    if !(1e-4..1e6).contains(&av) {
        let s = format!("{v:.6e}");
        if let Some((mant, exp)) = s.split_once('e') {
            let m_trim = if mant.contains('.') {
                mant.trim_end_matches('0').trim_end_matches('.')
            } else {
                mant
            };
            return format!("{m_trim}e{exp}");
        }
        return s;
    }
    let s = format!("{v:.6}");
    if s.contains('.') {
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" {
            String::from("0")
        } else {
            trimmed.to_string()
        }
    } else {
        s
    }
}

/// Pick a `(difficulty_tier, family_bucket)` according to requested domain and curriculum profile.
pub fn pick_tier(profile: CurriculumProfile, rng: &mut SplitMix64) -> u8 {
    match profile {
        CurriculumProfile::Easy => match rng.next_u64() % 100 {
            0..=54 => 1,
            55..=89 => 2,
            _ => 3,
        },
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
        CurriculumProfile::Grad => match rng.next_u64() % 100 {
            0..=39 => 6,
            40..=79 => 7,
            _ => 8,
        },
    }
}

fn generate_one_easy_v2(
    id: u64,
    domain: Domain,
    tier: u8,
    diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    if trace_mode == TraceMode::Tir {
        return match domain {
            Domain::Math => match rng.next_u64() % 6 {
                0 | 1 => math_algebra::gen_linear_quadratic_cubic(id, tier.min(2), diff, trace_mode, rng),
                2 => math_calculus::gen_diff_dense(id, tier.min(2), diff, trace_mode, rng),
                3 => math_v07::gen_v07_combinatorics(id, tier.min(2), trace_mode, rng),
                4 => math_v07::gen_v07_stats_linreg(id, tier.min(2), trace_mode, rng),
                _ => math_equiv_arith::gen_math_equiv_arith(id, tier.min(2), diff, trace_mode, rng),
            },
            Domain::Physics => physics::gen_phys_units_dense(id, tier.min(2), diff, trace_mode, rng),
            Domain::Chemistry => chemistry::gen_chem_balance_dense(id, tier.min(2), trace_mode, rng),
            Domain::Mixed => match rng.next_u64() % 10 {
                0..=2 => math_algebra::gen_linear_quadratic_cubic(id, tier.min(2), diff, trace_mode, rng),
                3 | 4 => math_calculus::gen_diff_dense(id, tier.min(2), diff, trace_mode, rng),
                5 => math_v07::gen_v07_combinatorics(id, tier.min(2), trace_mode, rng),
                6 => math_v07::gen_v07_stats_linreg(id, tier.min(2), trace_mode, rng),
                7 => physics::gen_phys_units_dense(id, tier.min(2), diff, trace_mode, rng),
                8 => chemistry::gen_chem_balance_dense(id, tier.min(2), trace_mode, rng),
                _ => math_algebra::gen_complex_quadratic(id, tier.min(2), trace_mode, rng),
            },
        };
    }

    match domain {
        Domain::Math => match rng.next_u64() % 10 {
            0..=2 => math_equiv_arith::gen_math_equiv_arith(id, tier.min(2), diff, trace_mode, rng),
            3 | 4 => math_algebra::gen_poly_expand_factor(id, tier.min(2), rng),
            5 | 6 => math_algebra::gen_linear_quadratic_cubic(id, tier.min(2), diff, trace_mode, rng),
            7 => math_calculus::gen_diff_dense(id, tier.min(2), diff, trace_mode, rng),
            8 => math_v07::gen_v07_combinatorics(id, tier.min(2), trace_mode, rng),
            _ => math_v07::gen_v07_stats_linreg(id, tier.min(2), trace_mode, rng),
        },
        Domain::Physics => match rng.next_u64() % 2 {
            0 => physics::gen_phys_units_dense(id, tier.min(2), diff, trace_mode, rng),
            _ => physics::gen_phys_kinematics_energy(id, tier.min(2), rng),
        },
        Domain::Chemistry => match rng.next_u64() % 2 {
            0 => chemistry::gen_chem_balance_dense(id, tier.min(2), trace_mode, rng),
            _ => chemistry::gen_chem_stoich_dense(id, tier.min(2), rng),
        },
        Domain::Mixed => match rng.next_u64() % 10 {
            0 | 1 => math_equiv_arith::gen_math_equiv_arith(id, tier.min(2), diff, trace_mode, rng),
            2 => math_algebra::gen_poly_expand_factor(id, tier.min(2), rng),
            3 => math_algebra::gen_linear_quadratic_cubic(id, tier.min(2), diff, trace_mode, rng),
            4 => math_calculus::gen_diff_dense(id, tier.min(2), diff, trace_mode, rng),
            5 => math_v07::gen_v07_combinatorics(id, tier.min(2), trace_mode, rng),
            6 => math_v07::gen_v07_stats_linreg(id, tier.min(2), trace_mode, rng),
            7 => physics::gen_phys_units_dense(id, tier.min(2), diff, trace_mode, rng),
            8 => physics::gen_phys_kinematics_energy(id, tier.min(2), rng),
            _ => chemistry::gen_chem_balance_dense(id, tier.min(2), trace_mode, rng),
        },
    }
}

fn generate_one_tir_v2(
    id: u64,
    domain: Domain,
    tier: u8,
    diff: &DifficultyVec,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let tm = TraceMode::Tir;
    match domain {
        Domain::Math => match rng.next_u64() % 100 {
            0..=14 => math_algebra::gen_partial_fractions(id, tier, tm, rng),
            15..=29 => math_algebra::gen_linear_quadratic_cubic(id, tier, diff, tm, rng),
            30..=39 => math_algebra::gen_complex_quadratic(id, tier, tm, rng),
            40..=54 => math_calculus::gen_diff_dense(id, tier, diff, tm, rng),
            55..=64 => math_calculus::gen_integrate_dense(id, tier, diff, tm, rng),
            65..=74 => math_linalg_nt::gen_math_linalg_nt(id, tier, diff, tm, rng),
            75..=84 => math_v07::gen_math_v07(id, tier, diff, tm, rng),
            85..=90 => math_competition::gen_comp_deg4_sys2_ode2(id, tier, tm, rng),
            91..=93 => stem_expanded::gen_math_geometry_analytic(id, tier, tm, rng),
            94..=96 => stem_expanded::gen_math_prob_stochastic(id, tier, tm, rng),
            97 => stem_expanded_v2::gen_math_trig_conics(id, tier, tm, rng),
            98 => stem_expanded_v2::gen_math_discrete_graph_la(id, tier, tm, rng),
            99 => stem_expanded_v2::gen_math_distributions_stats(id, tier, tm, rng),
            _ => math_equiv_arith::gen_math_equiv_arith(id, tier, diff, tm, rng),
        },
        Domain::Physics => match rng.next_u64() % 12 {
            0..=3 => physics::gen_phys_modern_vec(id, tier, tm, rng),
            4..=6 => physics::gen_phys_units_dense(id, tier, diff, tm, rng),
            7..=8 => stem_expanded::gen_phys_rotational_maxwell(id, tier, tm, rng),
            9..=10 => stem_expanded_v2::gen_phys_circuits_orbit_nuclear(id, tier, tm, rng),
            _ => adversarial::gen_adv_tir_recovery(id, tier, rng),
        },
        Domain::Chemistry => match rng.next_u64() % 12 {
            0..=3 => chemistry::gen_chem_balance_dense(id, tier, tm, rng),
            4..=7 => chemistry::gen_chem_advanced_v06(id, tier, tm, rng),
            8..=9 => stem_expanded::gen_chem_organic_mechanisms(id, tier, tm, rng),
            _ => stem_expanded_v2::gen_chem_inorg_electro_stereo(id, tier, tm, rng),
        },
        Domain::Mixed => match rng.next_u64() % 100 {
            0..=7 => math_algebra::gen_partial_fractions(id, tier, tm, rng),
            8..=15 => math_algebra::gen_linear_quadratic_cubic(id, tier, diff, tm, rng),
            16..=21 => math_algebra::gen_complex_quadratic(id, tier, tm, rng),
            22..=29 => math_calculus::gen_diff_dense(id, tier, diff, tm, rng),
            30..=35 => math_calculus::gen_integrate_dense(id, tier, diff, tm, rng),
            36..=40 => math_linalg_nt::gen_math_linalg_nt(id, tier, diff, tm, rng),
            41..=46 => math_v07::gen_math_v07(id, tier, diff, tm, rng),
            47..=51 => math_competition::gen_comp_deg4_sys2_ode2(id, tier, tm, rng),
            52..=54 => stem_expanded::gen_math_geometry_analytic(id, tier, tm, rng),
            55..=57 => stem_expanded::gen_math_prob_stochastic(id, tier, tm, rng),
            58..=59 => stem_expanded_v2::gen_math_trig_conics(id, tier, tm, rng),
            60..=61 => stem_expanded_v2::gen_math_discrete_graph_la(id, tier, tm, rng),
            62..=63 => stem_expanded_v2::gen_math_distributions_stats(id, tier, tm, rng),
            64..=71 => physics::gen_phys_modern_vec(id, tier, tm, rng),
            72..=76 => physics::gen_phys_units_dense(id, tier, diff, tm, rng),
            77..=79 => stem_expanded::gen_phys_rotational_maxwell(id, tier, tm, rng),
            80..=82 => stem_expanded_v2::gen_phys_circuits_orbit_nuclear(id, tier, tm, rng),
            83..=86 => chemistry::gen_chem_balance_dense(id, tier, tm, rng),
            87..=90 => chemistry::gen_chem_advanced_v06(id, tier, tm, rng),
            91..=93 => stem_expanded::gen_chem_organic_mechanisms(id, tier, tm, rng),
            94..=96 => stem_expanded_v2::gen_chem_inorg_electro_stereo(id, tier, tm, rng),
            _ => adversarial::gen_adv_tir_recovery(id, tier, rng),
        },
    }
}

pub fn sample_matches_domain(sample: &SyntheticSample, domain: Domain) -> bool {
    match domain {
        Domain::Mixed => true,
        Domain::Math => sample.domain == "math",
        Domain::Physics => sample.domain == "physics",
        Domain::Chemistry => sample.domain == "chemistry",
    }
}

pub fn fallback_sample(
    id: u64,
    domain: Domain,
    diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let eff_diff = DifficultyVec {
        include_tir: !matches!(trace_mode, TraceMode::PureCoT),
        ..*diff
    };
    match domain {
        Domain::Physics => {
            for attempt in 0..64 {
                let s = if attempt % 2 == 0 {
                    physics::gen_phys_units_dense(id, 1, &eff_diff, trace_mode, rng)
                } else {
                    physics::gen_phys_modern_vec(id, 2, trace_mode, rng)
                };
                if let Some(sample) = s
                    && sample.verified
                    && sample_matches_trace_mode(&sample, trace_mode)
                    && sample.domain == "physics"
                {
                    return sample;
                }
            }
            physics::gen_phys_units_dense(id, 1, &eff_diff, trace_mode, rng)
                .expect("physics fallback succeeds")
        }
        Domain::Chemistry => {
            for _ in 0..64 {
                if let Some(sample) = chemistry::gen_chem_balance_dense(id, 1, trace_mode, rng)
                    && sample.verified
                    && sample_matches_trace_mode(&sample, trace_mode)
                    && sample.domain == "chemistry"
                {
                    return sample;
                }
            }
            chemistry::gen_chem_balance_dense(id, 1, trace_mode, rng)
                .expect("chemistry fallback succeeds")
        }
        Domain::Math | Domain::Mixed => {
            if trace_mode == TraceMode::Tir {
                generate_for_family_exact(
                    id,
                    "diff_dense",
                    eff_diff.depth,
                    &eff_diff,
                    TraceMode::Tir,
                    rng,
                )
                .expect("diff_dense TIR fallback succeeds")
            } else {
                generate_for_tag_v2(id, "quadratic", &eff_diff, trace_mode, rng)
                    .expect("quadratic fallback always succeeds")
            }
        }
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

    let candidate = if curriculum == CurriculumProfile::Easy {
        generate_one_easy_v2(id, domain, tier, diff, trace_mode, rng)
    } else if curriculum == CurriculumProfile::Grad {
        grad::generate_one_grad(id, domain, tier, trace_mode, rng)
    } else if trace_mode == TraceMode::Tir {
        generate_one_tir_v2(id, domain, tier, diff, rng)
    } else {
        match domain {
            Domain::Math => match rng.next_u64() % 100 {
                0..=19 => math_equiv_arith::gen_math_equiv_arith(id, tier, diff, trace_mode, rng),
                20..=39 => math_algebra::gen_math_algebra(id, tier, diff, trace_mode, rng),
                40..=52 => math_calculus::gen_math_calculus(id, tier, diff, trace_mode, rng),
                53..=60 => math_linalg_nt::gen_math_linalg_nt(id, tier, diff, trace_mode, rng),
                61..=69 => math_competition::gen_math_competition(id, tier, diff, trace_mode, rng),
                70..=76 => math_v07::gen_math_v07(id, tier, diff, trace_mode, rng),
                77..=80 => stem_expanded::gen_math_geometry_analytic(id, tier, trace_mode, rng),
                81..=84 => stem_expanded::gen_math_prob_stochastic(id, tier, trace_mode, rng),
                85..=88 => stem_expanded_v2::gen_math_trig_conics(id, tier, trace_mode, rng),
                89..=91 => stem_expanded_v2::gen_math_discrete_graph_la(id, tier, trace_mode, rng),
                92..=94 => stem_expanded_v2::gen_math_distributions_stats(id, tier, trace_mode, rng),
                _ => adversarial::gen_adversarial(id, tier, diff, trace_mode, rng),
            },
            Domain::Physics => match rng.next_u64() % 100 {
                0..=61 => physics::gen_physics(id, tier, diff, trace_mode, rng),
                62..=72 => stem_expanded::gen_phys_rotational_maxwell(id, tier, trace_mode, rng),
                73..=83 => stem_expanded_v2::gen_phys_circuits_orbit_nuclear(id, tier, trace_mode, rng),
                84..=91 => cross_domain::gen_cross_domain(id, tier, rng),
                _ => adversarial::gen_adversarial(id, tier, diff, trace_mode, rng),
            },
            Domain::Chemistry => match rng.next_u64() % 100 {
                0..=63 => chemistry::gen_chemistry(id, tier, diff, trace_mode, rng),
                64..=74 => stem_expanded::gen_chem_organic_mechanisms(id, tier, trace_mode, rng),
                75..=85 => stem_expanded_v2::gen_chem_inorg_electro_stereo(id, tier, trace_mode, rng),
                86..=92 => cross_domain::gen_cross_domain(id, tier, rng),
                _ => adversarial::gen_adversarial(id, tier, diff, trace_mode, rng),
            },
            Domain::Mixed => match rng.next_u64() % 100 {
                0..=10 => math_equiv_arith::gen_math_equiv_arith(id, tier, diff, trace_mode, rng),
                11..=21 => math_algebra::gen_math_algebra(id, tier, diff, trace_mode, rng),
                22..=29 => math_calculus::gen_math_calculus(id, tier, diff, trace_mode, rng),
                30..=37 => math_linalg_nt::gen_math_linalg_nt(id, tier, diff, trace_mode, rng),
                38..=44 => math_competition::gen_math_competition(id, tier, diff, trace_mode, rng),
                45..=50 => math_v07::gen_math_v07(id, tier, diff, trace_mode, rng),
                51..=53 => stem_expanded::gen_math_geometry_analytic(id, tier, trace_mode, rng),
                54..=55 => stem_expanded::gen_math_prob_stochastic(id, tier, trace_mode, rng),
                56..=57 => stem_expanded_v2::gen_math_trig_conics(id, tier, trace_mode, rng),
                58..=59 => stem_expanded_v2::gen_math_discrete_graph_la(id, tier, trace_mode, rng),
                60..=61 => stem_expanded_v2::gen_math_distributions_stats(id, tier, trace_mode, rng),
                62..=70 => physics::gen_physics(id, tier, diff, trace_mode, rng),
                71..=73 => stem_expanded::gen_phys_rotational_maxwell(id, tier, trace_mode, rng),
                74..=76 => stem_expanded_v2::gen_phys_circuits_orbit_nuclear(id, tier, trace_mode, rng),
                77..=83 => chemistry::gen_chemistry(id, tier, diff, trace_mode, rng),
                84..=86 => stem_expanded::gen_chem_organic_mechanisms(id, tier, trace_mode, rng),
                87..=89 => stem_expanded_v2::gen_chem_inorg_electro_stereo(id, tier, trace_mode, rng),
                90..=94 => cross_domain::gen_cross_domain(id, tier, rng),
                _ => adversarial::gen_adversarial(id, tier, diff, trace_mode, rng),
            },
        }
    };

    candidate.filter(|s| sample_matches_trace_mode(s, trace_mode) && sample_matches_domain(s, domain))
}

pub fn generate_for_tag_v2(
    id: u64,
    tag: &str,
    diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let raw_tier = diff.depth.clamp(1, 8);
    let tier = raw_tier.min(5);
    let grad_tier = raw_tier.clamp(6, 8);
    match tag {
        "grad_multivar_vec" | "curl" | "laplacian" | "lagrange_multipliers" | "multivar" => {
            grad::gen_grad_multivar_vec(id, grad_tier, trace_mode, rng)
        }
        "grad_transforms_pde" | "laplace" | "pde" | "matrix_exp" => {
            grad::gen_grad_transforms_pde(id, grad_tier, trace_mode, rng)
        }
        "grad_pure_math" | "complex_residue" | "contour_integral" | "sylow_theorems"
        | "jordan_normal_form" | "groebner_basis" | "asymptotic_analysis"
        | "series_convergence" => grad::gen_grad_pure_math(id, grad_tier, trace_mode, rng),
        "grad_phys_theoretical" | "euler_lagrange" | "hamiltonian" | "poisson_bracket"
        | "commutator" | "minkowski_inner_product" | "canonical_partition" => {
            grad::gen_grad_phys_theoretical(id, grad_tier, trace_mode, rng)
        }
        "grad_chem_quantum" | "huckel_mo" | "point_group" | "eyring_equation" => {
            grad::gen_grad_chem_quantum(id, grad_tier, trace_mode, rng)
        }
        "phd_diffgeom_lie" | "ricci" | "lie_algebra" | "casimir" | "betti" => {
            phd_research::gen_phd_diffgeom_lie(id, grad_tier, trace_mode, rng)
        }
        "phd_func_analysis_ito" | "l2_inner" | "ito_sde" | "hilbert" => {
            phd_research::gen_phd_func_analysis_ito(id, grad_tier, trace_mode, rng)
        }
        "phd_qft_second_quant" | "dirac_trace" | "fock_ladder" | "mandelstam" => {
            phd_research::gen_phd_qft_second_quant(id, grad_tier, trace_mode, rng)
        }
        "phd_gr_statmech_rg" | "schwarzschild" | "curvature" => {
            phd_research::gen_phd_gr_statmech_rg(id, grad_tier, trace_mode, rng)
        }
        "phd_organomet_pericyclic" | "organometallic" | "pericyclic" | "woodward_hoffmann" => {
            phd_research::gen_phd_organomet_pericyclic(id, grad_tier, trace_mode, rng)
        }
        "phd_retrosynth_quantchem" | "secular" | "eas" | "retrosynthesis" | "nmr_2d" => {
            phd_research::gen_phd_retrosynth_quantchem(id, grad_tier, trace_mode, rng)
        }
        "grad" => grad::generate_one_grad(id, Domain::Mixed, grad_tier, trace_mode, rng),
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
        "vieta" | "telescoping" | "am_gm" | "cauchy_schwarz" | "mod_pow" | "ode2" | "gradient"
        | "sys2" | "deg4" | "competition" => {
            math_competition::gen_math_competition(id, tier, diff, trace_mode, rng)
        }
        "combinatorics" | "stats" | "linreg" | "critical2d" | "radical" | "v07" => {
            math_v07::gen_math_v07(id, tier, diff, trace_mode, rng)
        }
        "geometry" | "shoelace" | "line_distance" | "solid_volume" => {
            stem_expanded::gen_math_geometry_analytic(id, tier, trace_mode, rng)
        }
        "bayes" | "markov" | "stochastic" | "moments" => {
            stem_expanded::gen_math_prob_stochastic(id, tier, trace_mode, rng)
        }
        "rotational" | "inertia" | "rolling" | "maxwell" | "faraday_emf" | "double_slit" => {
            stem_expanded::gen_phys_rotational_maxwell(id, tier, trace_mode, rng)
        }
        "vsepr" | "organic_mech" | "colligative" | "nmr" | "spectroscopy" => {
            stem_expanded::gen_chem_organic_mechanisms(id, tier, trace_mode, rng)
        }
        "conics" | "law_of_cosines" | "plane_distance" | "circle_chords" => {
            stem_expanded_v2::gen_math_trig_conics(id, tier, trace_mode, rng)
        }
        "discrete" | "graph" | "dijkstra" | "mst" | "recurrence" | "gram_schmidt" => {
            stem_expanded_v2::gen_math_discrete_graph_la(id, tier, trace_mode, rng)
        }
        "binomial" | "geometric_dist" | "hypergeometric" | "z_score" => {
            stem_expanded_v2::gen_math_distributions_stats(id, tier, trace_mode, rng)
        }
        "kirchhoff" | "kepler" | "orbit" | "half_life" | "doppler" => {
            stem_expanded_v2::gen_phys_circuits_orbit_nuclear(id, tier, trace_mode, rng)
        }
        "electrochem" | "cfse" | "aromaticity" | "formal_charge" | "regioselectivity" => {
            stem_expanded_v2::gen_chem_inorg_electro_stereo(id, tier, trace_mode, rng)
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

        // Expanded STEM families (61 -> 65)
        "math_geometry_analytic" => {
            stem_expanded::gen_math_geometry_analytic(id, tier, trace_mode, rng)
        }
        "math_prob_stochastic" => {
            stem_expanded::gen_math_prob_stochastic(id, tier, trace_mode, rng)
        }
        "phys_rotational_maxwell" => {
            stem_expanded::gen_phys_rotational_maxwell(id, tier, trace_mode, rng)
        }
        "chem_organic_mechanisms" => {
            stem_expanded::gen_chem_organic_mechanisms(id, tier, trace_mode, rng)
        }
        "math_trig_conics" => {
            stem_expanded_v2::gen_math_trig_conics(id, tier, trace_mode, rng)
        }
        "math_discrete_graph_la" => {
            stem_expanded_v2::gen_math_discrete_graph_la(id, tier, trace_mode, rng)
        }
        "math_distributions_stats" => {
            stem_expanded_v2::gen_math_distributions_stats(id, tier, trace_mode, rng)
        }
        "phys_circuits_orbit_nuclear" => {
            stem_expanded_v2::gen_phys_circuits_orbit_nuclear(id, tier, trace_mode, rng)
        }
        "chem_inorg_electro_stereo" => {
            stem_expanded_v2::gen_chem_inorg_electro_stereo(id, tier, trace_mode, rng)
        }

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
        "cross_chem_to_gas" => cross_domain::gen_cross_chem_to_gas(id, tier, rng),
        "cross_chem_to_thermo" => cross_domain::gen_cross_chem_to_thermo(id, tier, rng),
        "cross_phys_to_complex" => cross_domain::gen_cross_phys_to_complex(id, tier, rng),
        "cross_unit_phys_calc" => cross_domain::gen_cross_unit_phys_calc(id, tier, rng),
        "adv_distractor" => adversarial::gen_adv_distractor(id, tier, rng),
        "adv_unsolvable_mismatch" => adversarial::gen_adv_unsolvable_mismatch(id, tier, rng),
        "adv_backtrack" => adversarial::gen_adv_backtrack(id, tier, rng),
        "adv_tir_recovery" => adversarial::gen_adv_tir_recovery(id, tier, rng),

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

        // Graduate Tier 6-8 families (v0.8.5)
        "grad_multivar_vec" => grad::gen_grad_multivar_vec(id, difficulty_tier.clamp(6, 8), trace_mode, rng),
        "grad_transforms_pde" => grad::gen_grad_transforms_pde(id, difficulty_tier.clamp(6, 8), trace_mode, rng),
        "grad_pure_math" => grad::gen_grad_pure_math(id, difficulty_tier.clamp(6, 8), trace_mode, rng),
        "grad_phys_theoretical" => grad::gen_grad_phys_theoretical(id, difficulty_tier.clamp(6, 8), trace_mode, rng),
        "grad_chem_quantum" => grad::gen_grad_chem_quantum(id, difficulty_tier.clamp(6, 8), trace_mode, rng),
        "phd_diffgeom_lie" => phd_research::gen_phd_diffgeom_lie(id, difficulty_tier.clamp(6, 8), trace_mode, rng),
        "phd_func_analysis_ito" => phd_research::gen_phd_func_analysis_ito(id, difficulty_tier.clamp(6, 8), trace_mode, rng),
        "phd_qft_second_quant" => phd_research::gen_phd_qft_second_quant(id, difficulty_tier.clamp(6, 8), trace_mode, rng),
        "phd_gr_statmech_rg" => phd_research::gen_phd_gr_statmech_rg(id, difficulty_tier.clamp(6, 8), trace_mode, rng),
        "phd_organomet_pericyclic" => phd_research::gen_phd_organomet_pericyclic(id, difficulty_tier.clamp(6, 8), trace_mode, rng),
        "phd_retrosynth_quantchem" => phd_research::gen_phd_retrosynth_quantchem(id, difficulty_tier.clamp(6, 8), trace_mode, rng),

        // General rule tags fallback
        other => {
            let mut d = *diff;
            d.depth = difficulty_tier.clamp(1, 8);
            generate_for_tag_v2(id, other, &d, trace_mode, rng)
        }
    }
}
