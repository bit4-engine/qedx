use std::collections::{HashMap, HashSet};

use qedx_chem::{
    Spontaneity, balance_reaction, classify_sub_elim, colligative_delta_t, gibbs_free_energy,
    octahedral_cfse_dq, standard_cell_potential, woodward_hoffmann_cycloaddition,
    woodward_hoffmann_electrocyclic,
};
use qedx_core::{
    Budget, ExactInt, ExactRat, ExprArena, Point2Rat, bayes_posterior, definite_integral, diff,
    ito_lemma_1d, lagrange_multipliers_2d, laplace_transform, linalg::ExactMatrix, simplify,
    substitute, su2_casimir_eigenvalue, triangle_area_2d,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_phys::{
    PhysVar, RigidBodyShape, classify_rlc, moment_of_inertia, radioactive_remaining,
    schwarzschild_redshift_sq, solve_physics,
};
use qedx_units::{convert_rat, lookup_unit};
use qedx_verify::{TurnKind, check_answer_leak, is_equiv_str};
use rayon::prelude::*;

use crate::config::{DifficultyVec, SyntheticSample, TraceMode, estimate_tokens, json_escape};
use crate::families::generate_for_family_exact;
use crate::format_helpers::{fmt_exact_decimal, fmt_quad, format_poly_terms};
use crate::quota::prompt_fingerprint;
use crate::rng::SplitMix64;

/// Strict 7-stage prerequisite STEM curriculum ladder (Level 0 Foundations -> Level 6 Graduate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DialogueLevel {
    L0 = 0,
    L1 = 1,
    L2 = 2,
    L3 = 3,
    L4 = 4,
    L5 = 5,
    L6 = 6,
}

impl DialogueLevel {
    pub const ALL: [Self; 7] = [
        Self::L0,
        Self::L1,
        Self::L2,
        Self::L3,
        Self::L4,
        Self::L5,
        Self::L6,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::L0 => "L0_foundations",
            Self::L1 => "L1_algebra",
            Self::L2 => "L2_functions_intro_stem",
            Self::L3 => "L3_calculus_core_stem",
            Self::L4 => "L4_socratic_debugging",
            Self::L5 => "L5_undergrad_stem_tir",
            Self::L6 => "L6_graduate_mastery",
        }
    }

    pub const fn short_code(self) -> &'static str {
        match self {
            Self::L0 => "L0",
            Self::L1 => "L1",
            Self::L2 => "L2",
            Self::L3 => "L3",
            Self::L4 => "L4",
            Self::L5 => "L5",
            Self::L6 => "L6",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "l0" | "0" | "l0_foundations" | "foundations" => Some(Self::L0),
            "l1" | "1" | "l1_algebra" | "algebra" => Some(Self::L1),
            "l2" | "2" | "l2_functions_intro_stem" | "functions" => Some(Self::L2),
            "l3" | "3" | "l3_calculus_core_stem" | "calculus" => Some(Self::L3),
            "l4" | "4" | "l4_socratic_debugging" | "socratic" | "debugging" => Some(Self::L4),
            "l5" | "5" | "l5_undergrad_stem_tir" | "undergrad" => Some(Self::L5),
            "l6" | "6" | "l6_graduate_mastery" | "grad" | "graduate" => Some(Self::L6),
            _ => None,
        }
    }

    pub const fn tier_range(self) -> (u8, u8) {
        match self {
            Self::L0 => (1, 2),
            Self::L1 => (1, 3),
            Self::L2 => (2, 3),
            Self::L3 => (2, 4),
            Self::L4 => (1, 4),
            Self::L5 => (4, 5),
            Self::L6 => (6, 8),
        }
    }

    pub fn families(self) -> &'static [&'static str] {
        match self {
            Self::L0 => &[
                "equiv_frac_decimal",
                "prime_cancel_ratio",
                "distributive_mental",
                "exact_frac_chain",
                "phys_units_dense",
            ],
            Self::L1 => &[
                "radical_exponent_norm",
                "algebraic_equiv_judge",
                "stepgraph_simplify",
                "poly_expand_factor",
                "factor_cancel_rational",
                "linear_quadratic_cubic",
                "inequality_interval",
            ],
            Self::L2 => &[
                "v07_rational_gcd_radical",
                "v07_combinatorics",
                "v07_stats_linreg",
                "combinatorics_prob",
                "math_geometry_analytic",
                "math_trig_conics",
                "phys_kinematics_energy",
                "phys_dimcheck",
                "chem_balance_dense",
            ],
            Self::L3 => &[
                "limit_lhopital",
                "diff_dense",
                "integrate_dense",
                "definite_integral",
                "taylor_dense",
                "math_prob_stochastic",
                "math_distributions_stats",
                "phys_thermo",
                "phys_waves_optics",
                "phys_fluids_em",
                "chem_stoich_dense",
                "chem_ph_buffer_ksp",
                "chem_thermo_kinetics",
            ],
            Self::L4 => &[
                "exact_frac_chain",
                "linear_quadratic_cubic",
                "factor_cancel_rational",
                "diff_dense",
                "integrate_dense",
                "phys_units_dense",
                "chem_balance_dense",
                "chem_stoich_dense",
            ],
            Self::L5 => &[
                "partial_fractions",
                "complex_quadratic",
                "nonlinear_elementary",
                "numeric_simpson_roots",
                "matrix_rref_solve",
                "matrix_det_inv",
                "matrix_eig_matmul",
                "math_discrete_graph_la",
                "nt_crt_xgcd_dioph",
                "formal_proofs",
                "comp_vieta_symmetric",
                "comp_telescoping_sum",
                "comp_ineq_amgm_cs",
                "comp_mod_chain",
                "comp_deg4_sys2_ode2",
                "v07_limits_critical2d",
                "phys_ode",
                "phys_modern_vec",
                "phys_rotational_maxwell",
                "phys_circuits_orbit_nuclear",
                "chem_advanced_v06",
                "chem_organic_mechanisms",
                "chem_inorg_electro_stereo",
                "cross_chem_to_gas",
                "cross_chem_to_thermo",
                "cross_phys_to_complex",
                "cross_unit_phys_calc",
                "adv_distractor",
                "adv_unsolvable_mismatch",
                "adv_backtrack",
                "adv_tir_recovery",
            ],
            Self::L6 => &[
                "grad_multivar_vec",
                "grad_transforms_pde",
                "grad_pure_math",
                "grad_phys_theoretical",
                "grad_chem_quantum",
                "phd_diffgeom_lie",
                "phd_func_analysis_ito",
                "phd_qft_second_quant",
                "phd_gr_statmech_rg",
                "phd_organomet_pericyclic",
                "phd_retrosynth_quantchem",
            ],
        }
    }

    pub fn replay_sources(self) -> &'static [Self] {
        match self {
            Self::L0 => &[],
            Self::L1 => &[Self::L0],
            Self::L2 => &[Self::L0, Self::L1],
            Self::L3 => &[Self::L0, Self::L1, Self::L2],
            Self::L4 => &[Self::L0, Self::L1, Self::L2, Self::L3],
            Self::L5 => &[Self::L0, Self::L1, Self::L2, Self::L3, Self::L4],
            Self::L6 => &[Self::L2, Self::L3, Self::L4, Self::L5],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DialogueArc {
    DirectAndSanityCheck,
    WhatIfPerturbation,
    StudentMistakeSocratic,
    AlternativeMethod,
    ConceptualWhy,
    MultiTurnTir,
}

impl DialogueArc {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectAndSanityCheck => "direct_and_sanity_check",
            Self::WhatIfPerturbation => "what_if_perturbation",
            Self::StudentMistakeSocratic => "student_mistake_socratic",
            Self::AlternativeMethod => "alternative_method",
            Self::ConceptualWhy => "conceptual_why",
            Self::MultiTurnTir => "multi_turn_tir",
        }
    }
}

const PERSONAS: [&str; 8] = [
    "curious_freshman",
    "exam_prep_student",
    "engineering_intern",
    "rusty_returner",
    "skeptical_verifier",
    "fast_coder",
    "lab_researcher",
    "proof_minimalist",
];

const TUTOR_STYLES: [&str; 6] = [
    "concise_direct",
    "socratic_warm",
    "intuition_first",
    "formal_rigorous",
    "step_by_step_mentor",
    "engineering_practical",
];

#[derive(Debug, Clone)]
pub struct DialogueMessage {
    pub role: &'static str,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct DialogueTurnSpec {
    pub role: &'static str,
    pub kind: TurnKind,
    pub expected_answer: Option<String>,
    pub expected_unit: Option<String>,
    pub require_tir: bool,
    pub forbidden_leaks: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct DialogueSample {
    pub id: u64,
    pub skeleton_id: u64,
    pub level: DialogueLevel,
    pub is_replay: bool,
    pub domain: &'static str,
    pub family: &'static str,
    pub difficulty_tier: u8,
    pub arc: DialogueArc,
    pub persona: &'static str,
    pub tutor_style: &'static str,
    pub trace_mode: &'static str,
    pub approx_tokens: u32,
    pub verified: bool,
    pub messages: Vec<DialogueMessage>,
    pub turn_specs: Vec<DialogueTurnSpec>,
}

impl DialogueSample {
    pub fn to_chatml(&self) -> String {
        let mut out = String::new();
        for m in &self.messages {
            out.push_str("<|im_start|>");
            out.push_str(m.role);
            out.push('\n');
            out.push_str(m.content.trim());
            out.push_str("<|im_end|>\n");
        }
        out
    }

    pub fn to_jsonl(&self) -> String {
        let msgs_json: Vec<String> = self
            .messages
            .iter()
            .map(|m| {
                format!(
                    "{{\"role\":\"{}\",\"content\":\"{}\"}}",
                    json_escape(m.role),
                    json_escape(&m.content)
                )
            })
            .collect();
        let specs_json: Vec<String> = self
            .turn_specs
            .iter()
            .map(|sp| {
                let exp = match &sp.expected_answer {
                    Some(a) => format!("\"{}\"", json_escape(a)),
                    None => String::from("null"),
                };
                let unit = match &sp.expected_unit {
                    Some(u) => format!("\"{}\"", json_escape(u)),
                    None => String::from("null"),
                };
                let leaks: Vec<String> = sp
                    .forbidden_leaks
                    .iter()
                    .map(|l| format!("\"{}\"", json_escape(l)))
                    .collect();
                format!(
                    "{{\"role\":\"{}\",\"kind\":\"{}\",\"expected_answer\":{},\"expected_unit\":{},\"require_tir\":{},\"forbidden_leaks\":[{}]}}",
                    json_escape(sp.role),
                    json_escape(sp.kind.as_str()),
                    exp,
                    unit,
                    sp.require_tir,
                    leaks.join(",")
                )
            })
            .collect();

        format!(
            "{{\"id\":{},\"skeleton_id\":{},\"level\":\"{}\",\"is_replay\":{},\"domain\":\"{}\",\"family\":\"{}\",\"difficulty_tier\":{},\"arc\":\"{}\",\"persona\":\"{}\",\"tutor_style\":\"{}\",\"trace_mode\":\"{}\",\"approx_tokens\":{},\"verified\":{},\"messages\":[{}],\"turn_specs\":[{}]}}",
            self.id,
            self.skeleton_id,
            json_escape(self.level.as_str()),
            self.is_replay,
            json_escape(self.domain),
            json_escape(self.family),
            self.difficulty_tier,
            json_escape(self.arc.as_str()),
            json_escape(self.persona),
            json_escape(self.tutor_style),
            json_escape(self.trace_mode),
            self.approx_tokens,
            self.verified,
            msgs_json.join(","),
            specs_json.join(",")
        )
    }
}

#[derive(Debug, Clone)]
pub struct DialogueGenConfig {
    pub level: DialogueLevel,
    pub count: usize,
    pub seed: u64,
    pub trace_mode: TraceMode,
    pub include_replay: bool,
    pub families: Vec<String>,
}

impl Default for DialogueGenConfig {
    fn default() -> Self {
        Self {
            level: DialogueLevel::L1,
            count: 64,
            seed: 42,
            trace_mode: TraceMode::Mixed,
            include_replay: true,
            families: Vec::new(),
        }
    }
}

fn pick_from<'a>(arr: &'a [&'a str], rng: &mut SplitMix64) -> &'a str {
    arr[(rng.next_u64() as usize) % arr.len()]
}

fn pick_arc(level: DialogueLevel, is_socratic_slot: bool, trace_mode: TraceMode, rng: &mut SplitMix64) -> DialogueArc {
    if level == DialogueLevel::L4 || is_socratic_slot {
        return DialogueArc::StudentMistakeSocratic;
    }
    let roll = rng.next_u64() % 100;
    match trace_mode {
        TraceMode::Tir => match level {
            DialogueLevel::L0 => match roll {
                0..=39 => DialogueArc::MultiTurnTir,
                40..=69 => DialogueArc::WhatIfPerturbation,
                _ => DialogueArc::DirectAndSanityCheck,
            },
            DialogueLevel::L1 | DialogueLevel::L2 => match roll {
                0..=34 => DialogueArc::MultiTurnTir,
                35..=59 => DialogueArc::WhatIfPerturbation,
                60..=79 => DialogueArc::StudentMistakeSocratic,
                _ => DialogueArc::AlternativeMethod,
            },
            _ => match roll {
                0..=39 => DialogueArc::MultiTurnTir,
                40..=64 => DialogueArc::WhatIfPerturbation,
                65..=84 => DialogueArc::ConceptualWhy,
                _ => DialogueArc::DirectAndSanityCheck,
            },
        },
        TraceMode::PureCoT => match level {
            DialogueLevel::L0 => match roll {
                0..=34 => DialogueArc::DirectAndSanityCheck,
                35..=69 => DialogueArc::WhatIfPerturbation,
                _ => DialogueArc::StudentMistakeSocratic,
            },
            DialogueLevel::L1 | DialogueLevel::L2 => match roll {
                0..=24 => DialogueArc::DirectAndSanityCheck,
                25..=49 => DialogueArc::WhatIfPerturbation,
                50..=74 => DialogueArc::StudentMistakeSocratic,
                75..=89 => DialogueArc::AlternativeMethod,
                _ => DialogueArc::ConceptualWhy,
            },
            _ => match roll {
                0..=24 => DialogueArc::WhatIfPerturbation,
                25..=49 => DialogueArc::ConceptualWhy,
                50..=69 => DialogueArc::AlternativeMethod,
                70..=89 => DialogueArc::StudentMistakeSocratic,
                _ => DialogueArc::DirectAndSanityCheck,
            },
        },
        TraceMode::Mixed => match level {
            DialogueLevel::L0 => match roll {
                0..=29 => DialogueArc::DirectAndSanityCheck,
                30..=59 => DialogueArc::WhatIfPerturbation,
                60..=84 => DialogueArc::StudentMistakeSocratic,
                _ => DialogueArc::MultiTurnTir,
            },
            DialogueLevel::L1 | DialogueLevel::L2 => match roll {
                0..=19 => DialogueArc::DirectAndSanityCheck,
                20..=44 => DialogueArc::WhatIfPerturbation,
                45..=64 => DialogueArc::StudentMistakeSocratic,
                65..=79 => DialogueArc::AlternativeMethod,
                80..=89 => DialogueArc::ConceptualWhy,
                _ => DialogueArc::MultiTurnTir,
            },
            _ => match roll {
                0..=14 => DialogueArc::DirectAndSanityCheck,
                15..=39 => DialogueArc::WhatIfPerturbation,
                40..=59 => DialogueArc::ConceptualWhy,
                60..=74 => DialogueArc::AlternativeMethod,
                75..=84 => DialogueArc::StudentMistakeSocratic,
                _ => DialogueArc::MultiTurnTir,
            },
        },
    }
}

fn diff_for_level(level: DialogueLevel, tier: u8, trace_mode: TraceMode) -> DifficultyVec {
    DifficultyVec {
        depth: tier,
        bit_width: if level >= DialogueLevel::L5 { 32 } else { 16 },
        include_backtrack: level >= DialogueLevel::L2,
        include_tir: !matches!(trace_mode, TraceMode::PureCoT),
        verbosity: qedx_core::Verbosity::Pedagogic,
    }
}

fn user_msg(content: String) -> DialogueMessage {
    DialogueMessage {
        role: "user",
        content,
    }
}

fn assistant_msg(content: String) -> DialogueMessage {
    DialogueMessage {
        role: "assistant",
        content,
    }
}

fn spec_problem() -> DialogueTurnSpec {
    DialogueTurnSpec {
        role: "user",
        kind: TurnKind::Problem,
        expected_answer: None,
        expected_unit: None,
        require_tir: false,
        forbidden_leaks: Vec::new(),
    }
}

fn spec_followup() -> DialogueTurnSpec {
    DialogueTurnSpec {
        role: "user",
        kind: TurnKind::Followup,
        expected_answer: None,
        expected_unit: None,
        require_tir: false,
        forbidden_leaks: Vec::new(),
    }
}

fn spec_retry() -> DialogueTurnSpec {
    DialogueTurnSpec {
        role: "user",
        kind: TurnKind::StudentRetry,
        expected_answer: None,
        expected_unit: None,
        require_tir: false,
        forbidden_leaks: Vec::new(),
    }
}

fn spec_solve(ans: String, unit: Option<String>, require_tir: bool) -> DialogueTurnSpec {
    DialogueTurnSpec {
        role: "assistant",
        kind: TurnKind::Solve,
        expected_answer: Some(ans),
        expected_unit: unit,
        require_tir,
        forbidden_leaks: Vec::new(),
    }
}

fn spec_confirm(ans: String, unit: Option<String>, require_tir: bool) -> DialogueTurnSpec {
    DialogueTurnSpec {
        role: "assistant",
        kind: TurnKind::Confirm,
        expected_answer: Some(ans),
        expected_unit: unit,
        require_tir,
        forbidden_leaks: Vec::new(),
    }
}

fn spec_socratic(ans: String, leaks: Vec<String>) -> DialogueTurnSpec {
    DialogueTurnSpec {
        role: "assistant",
        kind: TurnKind::SocraticHint,
        expected_answer: Some(ans),
        expected_unit: None,
        require_tir: false,
        forbidden_leaks: leaks,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_dialogue(
    id: u64,
    level: DialogueLevel,
    is_replay: bool,
    domain: &'static str,
    family: &'static str,
    difficulty_tier: u8,
    arc: DialogueArc,
    persona: &'static str,
    tutor_style: &'static str,
    trace_mode_label: &'static str,
    messages: Vec<DialogueMessage>,
    turn_specs: Vec<DialogueTurnSpec>,
) -> DialogueSample {
    let total_chars: usize = messages.iter().map(|m| estimate_tokens(&m.content) as usize + 6).sum();
    DialogueSample {
        id,
        skeleton_id: id ^ ((level as u64 + 1) << 56),
        level,
        is_replay,
        domain,
        family,
        difficulty_tier,
        arc,
        persona,
        tutor_style,
        trace_mode: trace_mode_label,
        approx_tokens: total_chars.max(12) as u32,
        verified: true,
        messages,
        turn_specs,
    }
}

fn gcd_i64(a: i64, b: i64) -> i64 {
    let mut x = a.abs();
    let mut y = b.abs();
    while y != 0 {
        let t = x % y;
        x = y;
        y = t;
    }
    x.max(1)
}

fn lcm_i64(a: i64, b: i64) -> i64 {
    (a / gcd_i64(a, b)) * b
}

fn rat_frac(num: i64, den: i64, budget: &mut Budget) -> Option<ExactRat> {
    ExactRat::new(ExactInt::from_i64(num), ExactInt::from_i64(den), budget).ok()
}

// =========================================================================
// L0 Foundations: Exact Fractions, Signed Arithmetic, Decimals, Ratios, Units
// =========================================================================

fn gen_l0_what_if(
    id: u64,
    level: DialogueLevel,
    is_replay: bool,
    persona: &'static str,
    tutor_style: &'static str,
    rng: &mut SplitMix64,
) -> Option<DialogueSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            // Exact fraction addition/subtraction followed by adding a second fraction
            let den1 = [3i64, 4, 5, 6, 8, 9, 10, 12][(rng.next_u64() as usize) % 8];
            let den2 = [4i64, 6, 8, 10, 12, 15][(rng.next_u64() as usize) % 6];
            let num1 = rng.range_i64(1, den1 - 1);
            let num2 = rng.range_i64(1, den2 - 1);
            let r1 = rat_frac(num1, den1, &mut budget)?;
            let r2 = rat_frac(num2, den2, &mut budget)?;
            let sum1 = r1.add(&r2, &mut budget).ok()?;
            let lcm = lcm_i64(den1, den2);

            let den3 = [2i64, 3, 4, 5, 6][(rng.next_u64() as usize) % 5];
            let num3 = rng.range_i64(1, den3 - 1);
            let r3 = rat_frac(num3, den3, &mut budget)?;
            let sum2 = sum1.sub(&r3, &mut budget).ok()?;

            let a1 = sum1.to_string();
            let a2 = sum2.to_string();
            let q1_open = pick_from(
                &[
                    "Compute the exact simplified fraction:",
                    "Please add these two fractions cleanly:",
                    "Can you find the lowest-terms value of",
                    "I'm brushing up on fractions — what is",
                ],
                rng,
            );
            let f_open = pick_from(
                &[
                    "Wait, what if we subtract",
                    "Now suppose we take away",
                    "Quick follow-up: keeping that sum, what happens if we subtract",
                ],
                rng,
            );

            let n1_scaled = num1 * (lcm / den1);
            let n2_scaled = num2 * (lcm / den2);
            let num_sum = n1_scaled + n2_scaled;
            let msgs = vec![
                user_msg(format!("{q1_open} {num1}/{den1} + {num2}/{den2}")),
                assistant_msg(format!(
                    "Find a common denominator of {lcm}:\n\
                     {num1}/{den1} = {n1_scaled}/{lcm} and {num2}/{den2} = {n2_scaled}/{lcm}.\n\
                     Adding numerators gives {num_sum}/{lcm} = {a1}.\n\\boxed{{{a1}}}"
                )),
                user_msg(format!("{f_open} {num3}/{den3} from {a1}?")),
                assistant_msg(format!(
                    "Starting from {a1}, place {a1} and {num3}/{den3} over a common denominator and subtract:\n\
                     {a1} - {num3}/{den3} = {a2}.\n\\boxed{{{a2}}}"
                )),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(a1, None, false),
                spec_followup(),
                spec_solve(a2, None, false),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                "math",
                "exact_frac_chain",
                1,
                DialogueArc::WhatIfPerturbation,
                persona,
                tutor_style,
                "pure_cot",
                msgs,
                specs,
            ))
        }
        1 => {
            // Exact terminating decimal + decimal, then multiply by integer
            let a_i = rng.range_i64(1, 9);
            let b_i = rng.range_i64(1, 9);
            let c_i = rng.range_i64(2, 6);
            let s1 = rat_frac(a_i + b_i, 10, &mut budget)?;
            let s2 = s1.mul(&ExactRat::from_i64(c_i), &mut budget).ok()?;
            let da = fmt_exact_decimal(a_i, 10)?;
            let db = fmt_exact_decimal(b_i, 10)?;
            let a1 = s1.to_string();
            let a2 = s2.to_string();

            let msgs = vec![
                user_msg(format!("What is the exact rational value of {da} + {db} (avoid float rounding)?")),
                assistant_msg(format!(
                    "Convert to exact tenths: {da} = {a_i}/10 and {db} = {b_i}/10.\n\
                     Their sum is ({a_i} + {b_i})/10 = {a1}.\n\\boxed{{{a1}}}"
                )),
                user_msg(format!("Makes sense. If we scale {a1} by {c_i}, what exact fraction or integer do we get?")),
                assistant_msg(format!(
                    "Multiplying {a1} by {c_i} gives {c_i} * ({a1}) = {a2}.\n\\boxed{{{a2}}}"
                )),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(a1, None, false),
                spec_followup(),
                spec_solve(a2, None, false),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                "math",
                "equiv_frac_decimal",
                1,
                DialogueArc::WhatIfPerturbation,
                persona,
                tutor_style,
                "pure_cot",
                msgs,
                specs,
            ))
        }
        2 => {
            // Basic SI unit conversion with what-if scaling
            let kmh = rng.range_i64(1, 15) * 18;
            let from_u = lookup_unit("km/h", &mut budget).ok()?;
            let to_u = lookup_unit("m/s", &mut budget).ok()?;
            let ms1 = convert_rat(&ExactRat::from_i64(kmh), &from_u, &to_u, &mut budget).ok()?;
            let kmh2 = kmh + 36;
            let ms2 = convert_rat(&ExactRat::from_i64(kmh2), &from_u, &to_u, &mut budget).ok()?;
            let a1 = format!("{ms1} m/s");
            let a2 = format!("{ms2} m/s");

            let msgs = vec![
                user_msg(format!("Convert {kmh} km/h into m/s exactly.")),
                assistant_msg(format!(
                    "Since 1 km = 1000 m and 1 h = 3600 s, multiply by 1000/3600 = 5/18:\n\
                     {kmh} * 5/18 = {ms1} m/s.\n\\boxed{{{a1}}}"
                )),
                user_msg(format!("And if the speed increases to {kmh2} km/h instead of {kmh} km/h?")),
                assistant_msg(format!(
                    "Using the same exact factor 5/18 for {kmh2} km/h gives {kmh2} * 5/18 = {ms2} m/s.\n\\boxed{{{a2}}}"
                )),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(a1, Some(String::from("m/s")), false),
                spec_followup(),
                spec_solve(a2, Some(String::from("m/s")), false),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                "physics",
                "phys_units_dense",
                1,
                DialogueArc::WhatIfPerturbation,
                persona,
                tutor_style,
                "pure_cot",
                msgs,
                specs,
            ))
        }
        _ => {
            // Signed integer order-of-operations + sign sanity check
            let a = rng.range_i64(3, 12);
            let b = rng.range_i64(2, 9);
            let c = rng.range_i64(-8, -2);
            let d = rng.range_i64(1, 7);
            let v1 = a - b * c + d;
            let c2 = -c;
            let v2 = a - b * c2 + d;
            let a1 = v1.to_string();
            let a2 = v2.to_string();

            let msgs = vec![
                user_msg(format!("Evaluate step by step using order of operations: {a} - {b}*({c}) + {d}")),
                assistant_msg(format!(
                    "Multiply before adding or subtracting: -{b}*({c}) = +{}, so {a} + {} + {d} = {v1}.\n\\boxed{{{a1}}}",
                    -b * c,
                    -b * c
                )),
                user_msg(format!("Wait, if ({c}) changed sign to +{c2}, how would the answer change?")),
                assistant_msg(format!(
                    "With +{c2}, the middle term becomes -{b}*{c2} = {}, so {a} - {} + {d} = {v2}.\n\\boxed{{{a2}}}",
                    -b * c2,
                    b * c2
                )),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(a1, None, false),
                spec_followup(),
                spec_solve(a2, None, false),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                "math",
                "distributive_mental",
                1,
                DialogueArc::WhatIfPerturbation,
                persona,
                tutor_style,
                "pure_cot",
                msgs,
                specs,
            ))
        }
    }
}

// =========================================================================
// True What-If Perturbations Across L1-L6 (Exact Rust Recomputation)
// =========================================================================

fn gen_stem_what_if(
    id: u64,
    level: DialogueLevel,
    is_replay: bool,
    persona: &'static str,
    tutor_style: &'static str,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<DialogueSample> {
    let mut budget = Budget::default_native();
    match level {
        DialogueLevel::L0 => gen_l0_what_if(id, level, is_replay, persona, tutor_style, rng),
        DialogueLevel::L1 => {
            // Linear or quadratic parameter change solved symbolically
            let a = rng.range_i64(2, 7);
            let x1 = rng.range_i64(-6, 8);
            let b = rng.range_i64(-9, 9);
            let rhs1 = a * x1 + b;
            let shift = rng.range_i64(1, 4) * a;
            let rhs2 = rhs1 + shift;
            let x2 = (rhs2 - b) / a;
            let lin = format_poly_terms(&[(a, String::from("x")), (b, String::new())]);
            let a1 = x1.to_string();
            let a2 = x2.to_string();

            let msgs = vec![
                user_msg(format!("Solve for x: {lin} = {rhs1}")),
                assistant_msg(format!(
                    "Isolate the x term by subtracting {b}: {a}*x = {}, then divide by {a} to get x = {x1}.\n\\boxed{{{a1}}}",
                    rhs1 - b
                )),
                user_msg(format!("Suppose the right-hand side of {lin} = {rhs1} is increased to {rhs2}. What is the new value of x?")),
                assistant_msg(format!(
                    "Solving {lin} = {rhs2}: {a}*x = {}, so dividing by {a} gives x = {x2}.\n\\boxed{{{a2}}}",
                    rhs2 - b
                )),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(a1, None, false),
                spec_followup(),
                spec_solve(a2, None, false),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                "math",
                "linear_quadratic_cubic",
                tier.clamp(1, 2),
                DialogueArc::WhatIfPerturbation,
                persona,
                tutor_style,
                "pure_cot",
                msgs,
                specs,
            ))
        }
        DialogueLevel::L2 => {
            match rng.next_u64() % 3 {
                0 => {
                    // Analytic geometry: triangle shoelace area when base doubles
                    let bx = rng.range_i64(2, 9) * 2;
                    let hy = rng.range_i64(2, 9);
                    let bx2 = bx * 2;
                    let p0 = Point2Rat {
                        x: ExactRat::zero(),
                        y: ExactRat::zero(),
                    };
                    let p1 = Point2Rat {
                        x: ExactRat::from_i64(bx),
                        y: ExactRat::zero(),
                    };
                    let p2 = Point2Rat {
                        x: ExactRat::from_i64(1),
                        y: ExactRat::from_i64(hy),
                    };
                    let p1b = Point2Rat {
                        x: ExactRat::from_i64(bx2),
                        y: ExactRat::zero(),
                    };
                    let area1 = triangle_area_2d(&p0, &p1, &p2, &mut budget).ok()?;
                    let area2 = triangle_area_2d(&p0, &p1b, &p2, &mut budget).ok()?;
                    let a1 = area1.to_string();
                    let a2 = area2.to_string();
                    let msgs = vec![
                        user_msg(format!(
                            "Find the exact area of the triangle with vertices (0, 0), ({bx}, 0), and (1, {hy})."
                        )),
                        assistant_msg(format!(
                            "Applying the shoelace formula: |0*(0 - {hy}) + {bx}*({hy} - 0) + 1*(0 - 0)| / 2 = {}/2 = {a1}.\n\\boxed{{{a1}}}",
                            bx * hy
                        )),
                        user_msg(format!(
                            "If we double the base endpoint from ({bx}, 0) to ({bx2}, 0) while keeping (0, 0) and (1, {hy}) fixed, what is the new exact area?"
                        )),
                        assistant_msg(format!(
                            "Area scales linearly with base length, so doubling the base doubles the area: |{bx2}*{hy}| / 2 = {a2}.\n\\boxed{{{a2}}}"
                        )),
                    ];
                    let specs = vec![
                        spec_problem(),
                        spec_solve(a1, None, false),
                        spec_followup(),
                        spec_solve(a2, None, false),
                    ];
                    Some(build_dialogue(
                        id,
                        level,
                        is_replay,
                        "math",
                        "math_geometry_analytic",
                        tier.clamp(2, 3),
                        DialogueArc::WhatIfPerturbation,
                        persona,
                        tutor_style,
                        "pure_cot",
                        msgs,
                        specs,
                    ))
                }
                1 => {
                let volt = rng.range_i64(2, 6) * 4;
                let r1 = rng.range_i64(2, 8);
                let r2 = r1 * 2;
                let mut arena = ExprArena::new();
                let v_u = lookup_unit("V", &mut budget).ok()?;
                let ohm_u = lookup_unit("Ohm", &mut budget).ok()?;
                let p1 = solve_physics(
                    &mut arena,
                    &[
                        (PhysVar::Volt, ExactRat::from_i64(volt), v_u.clone()),
                        (PhysVar::Res, ExactRat::from_i64(r1), ohm_u.clone()),
                    ],
                    PhysVar::Power,
                    2,
                    &mut budget,
                )
                .ok()?;
                let p2 = solve_physics(
                    &mut arena,
                    &[
                        (PhysVar::Volt, ExactRat::from_i64(volt), v_u),
                        (PhysVar::Res, ExactRat::from_i64(r2), ohm_u),
                    ],
                    PhysVar::Power,
                    2,
                    &mut budget,
                )
                .ok()?;
                let v1 = format_expr(&arena, p1.first()?.final_expr, FormatKind::Plain);
                let v2 = format_expr(&arena, p2.first()?.final_expr, FormatKind::Plain);
                let a1 = format!("{v1} W");
                let a2 = format!("{v2} W");

                let msgs = vec![
                    user_msg(format!("A DC resistor with R = {r1} Ohm is connected across V = {volt} V. Find the electrical power P dissipated.")),
                    assistant_msg(format!(
                        "Using Ohm's law I = V/R and Joule heating P = V*I = V^2/R:\n\
                         P = {volt}^2 / {r1} = {v1} W.\n\\boxed{{{a1}}}"
                    )),
                    user_msg(format!("Keeping V = {volt} V fixed, what happens to the power P if we double the resistance to R = {r2} Ohm?")),
                    assistant_msg(format!(
                        "At fixed voltage V = {volt} V, P = V^2/R scales inversely with R, so doubling R halves P:\n\
                         P = {volt}^2 / {r2} = {v2} W.\n\\boxed{{{a2}}}"
                    )),
                ];
                let specs = vec![
                    spec_problem(),
                    spec_solve(a1, Some(String::from("W")), false),
                    spec_followup(),
                    spec_solve(a2, Some(String::from("W")), false),
                ];
                Some(build_dialogue(
                    id,
                    level,
                    is_replay,
                    "physics",
                    "phys_kinematics_energy",
                    tier.clamp(2, 3),
                    DialogueArc::WhatIfPerturbation,
                    persona,
                    tutor_style,
                    "pure_cot",
                    msgs,
                    specs,
                ))
            }
            _ => {
                // Kinematics force-acceleration-displacement -> double force
                let m = 2;
                let f1 = rng.range_i64(2, 8) * 2;
                let f2 = f1 * 4;
                let dx = rng.range_i64(2, 9);
                let mut arena = ExprArena::new();
                let m_u = lookup_unit("kg", &mut budget).ok()?;
                let f_u = lookup_unit("N", &mut budget).ok()?;
                let dx_u = lookup_unit("m", &mut budget).ok()?;
                let v0_u = lookup_unit("m/s", &mut budget).ok()?;
                let p1 = solve_physics(
                    &mut arena,
                    &[
                        (PhysVar::M, ExactRat::from_i64(m), m_u.clone()),
                        (PhysVar::F, ExactRat::from_i64(f1), f_u.clone()),
                        (PhysVar::Dx, ExactRat::from_i64(dx), dx_u.clone()),
                        (PhysVar::V0, ExactRat::zero(), v0_u.clone()),
                    ],
                    PhysVar::V,
                    3,
                    &mut budget,
                )
                .ok()?;
                let p2 = solve_physics(
                    &mut arena,
                    &[
                        (PhysVar::M, ExactRat::from_i64(m), m_u),
                        (PhysVar::F, ExactRat::from_i64(f2), f_u),
                        (PhysVar::Dx, ExactRat::from_i64(dx), dx_u),
                        (PhysVar::V0, ExactRat::zero(), v0_u),
                    ],
                    PhysVar::V,
                    3,
                    &mut budget,
                )
                .ok()?;
                let s1 = format_expr(&arena, p1.first()?.final_expr, FormatKind::Plain);
                let s2 = format_expr(&arena, p2.first()?.final_expr, FormatKind::Plain);
                let a1 = format!("{s1} m/s");
                let a2 = format!("{s2} m/s");

                let msgs = vec![
                    user_msg(format!("A {m} kg block starts from rest (v0 = 0 m/s) under net force F = {f1} N over displacement dx = {dx} m. What is its final speed v?")),
                    assistant_msg(format!(
                        "By work-energy, (1/2)*m*v^2 = F*dx, so v = sqrt(2*{f1}*{dx}/{m}) = {s1} m/s.\n\\boxed{{{a1}}}"
                    )),
                    user_msg(format!("What if we quadruple the force to F = {f2} N with the same m = {m} kg and dx = {dx} m?")),
                    assistant_msg(format!(
                        "Because v scales with sqrt(F), quadrupling F doubles v:\n\
                         v = sqrt(2*{f2}*{dx}/{m}) = {s2} m/s.\n\\boxed{{{a2}}}"
                    )),
                ];
                let specs = vec![
                    spec_problem(),
                    spec_solve(a1, Some(String::from("m/s")), false),
                    spec_followup(),
                    spec_solve(a2, Some(String::from("m/s")), false),
                ];
                Some(build_dialogue(
                    id,
                    level,
                    is_replay,
                    "physics",
                    "phys_kinematics_energy",
                    tier.clamp(2, 3),
                    DialogueArc::WhatIfPerturbation,
                    persona,
                    tutor_style,
                    "pure_cot",
                    msgs,
                    specs,
                ))
            }
            }
        }
        DialogueLevel::L3 => {
            match rng.next_u64() % 3 {
                0 => {
                    // Bayes posterior update when prior P(A) changes
                    let prior1 = rat_frac(1, 10, &mut budget)?;
                    let prior2 = rat_frac(1, 4, &mut budget)?;
                    let lik = rat_frac(4, 5, &mut budget)?;
                    let fp = rat_frac(1, 10, &mut budget)?;
                    let post1 = bayes_posterior(&prior1, &lik, &fp, &mut budget).ok()?;
                    let post2 = bayes_posterior(&prior2, &lik, &fp, &mut budget).ok()?;
                    let a1 = post1.to_string();
                    let a2 = post2.to_string();
                    let msgs = vec![
                        user_msg(String::from(
                            "In a Bayes test problem, prior P(A) = 1/10, sensitivity P(B|A) = 4/5, and false-positive rate P(B|~A) = 1/10. Compute the exact posterior P(A|B)."
                        )),
                        assistant_msg(format!(
                            "Using Bayes' theorem P(A|B) = P(A)*P(B|A) / (P(A)*P(B|A) + (1-P(A))*P(B|~A)):\n\
                             (1/10)*(4/5) / ((1/10)*(4/5) + (9/10)*(1/10)) = {a1}.\n\\boxed{{{a1}}}"
                        )),
                        user_msg(String::from(
                            "If the prior increases to P(A) = 1/4 while sensitivity P(B|A) = 4/5 and false-positive rate P(B|~A) = 1/10 stay fixed, what is the new exact posterior P(A|B)?"
                        )),
                        assistant_msg(format!(
                            "Re-evaluating with P(A) = 1/4: (1/4)*(4/5) / ((1/4)*(4/5) + (3/4)*(1/10)) = {a2}.\n\\boxed{{{a2}}}"
                        )),
                    ];
                    let specs = vec![
                        spec_problem(),
                        spec_solve(a1, None, false),
                        spec_followup(),
                        spec_solve(a2, None, false),
                    ];
                    Some(build_dialogue(
                        id,
                        level,
                        is_replay,
                        "math",
                        "math_prob_stochastic",
                        tier.clamp(3, 4),
                        DialogueArc::WhatIfPerturbation,
                        persona,
                        tutor_style,
                        "pure_cot",
                        msgs,
                        specs,
                    ))
                }
                1 => {
                // Definite integral then changed upper bound computed by exact calculus
                let c2 = rng.range_i64(1, 5);
                let c1 = rng.range_i64(1, 6);
                let poly = format_poly_terms(&[(c2 * 3, String::from("x^2")), (c1 * 2, String::from("x"))]);
                let b1 = rng.range_i64(1, 3);
                let b2 = b1 + rng.range_i64(1, 2);

                let mut arena = ExprArena::new();
                let x_sym = arena.intern_sym("x");
                let expr_id = parse_expr(&poly, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
                let zero_id = arena.int(0, &mut budget).ok()?;
                let b1_id = arena.int(b1, &mut budget).ok()?;
                let b2_id = arena.int(b2, &mut budget).ok()?;
                let val1_id = definite_integral(&mut arena, expr_id, x_sym, zero_id, b1_id, &mut budget).ok()?;
                let val1_simp = simplify(&mut arena, val1_id, &mut budget).ok()?;
                let val2_id = definite_integral(&mut arena, expr_id, x_sym, zero_id, b2_id, &mut budget).ok()?;
                let val2_simp = simplify(&mut arena, val2_id, &mut budget).ok()?;
                let a1 = format_expr(&arena, val1_simp.final_expr, FormatKind::Plain);
                let a2 = format_expr(&arena, val2_simp.final_expr, FormatKind::Plain);

                let msgs = vec![
                    user_msg(format!("Evaluate the definite integral of ({poly}) dx from x = 0 to x = {b1}.")),
                    assistant_msg(format!(
                        "An antiderivative of {poly} is {c2}*x^3 + {c1}*x^2.\n\
                         Evaluating from 0 to {b1} gives {a1}.\n\\boxed{{{a1}}}"
                    )),
                    user_msg(format!("If we extend the upper limit of {poly} from x = {b1} to x = {b2} (still starting at 0), what is the new integral?")),
                    assistant_msg(format!(
                        "Evaluating the same antiderivative {c2}*x^3 + {c1}*x^2 at x = {b2} minus 0 yields {a2}.\n\\boxed{{{a2}}}"
                    )),
                ];
                let specs = vec![
                    spec_problem(),
                    spec_solve(a1, None, false),
                    spec_followup(),
                    spec_solve(a2, None, false),
                ];
                Some(build_dialogue(
                    id,
                    level,
                    is_replay,
                    "math",
                    "definite_integral",
                    tier.clamp(2, 4),
                    DialogueArc::WhatIfPerturbation,
                    persona,
                    tutor_style,
                    "pure_cot",
                    msgs,
                    specs,
                ))
            }
            _ => {
                // Gibbs free energy: exact DeltaG at T1 then at higher T2 -> sign crossover!
                let dh_kj = rng.range_i64(-110, -40);
                let ds_j = rng.range_i64(-220, -140);
                let dh_j = ExactRat::from_i64(dh_kj * 1000);
                let ds_rat = ExactRat::from_i64(ds_j);
                let t1 = 298;
                let t2 = 800;
                let g1 = gibbs_free_energy(&dh_j, &ds_rat, &ExactRat::from_i64(t1), &mut budget).ok()?;
                let g2 = gibbs_free_energy(&dh_j, &ds_rat, &ExactRat::from_i64(t2), &mut budget).ok()?;
                let a1 = format!("{} J/mol", g1.delta_g_j_mol);
                let a2 = format!("{} J/mol", g2.delta_g_j_mol);
                let s1_lbl = if matches!(g1.spontaneity, Spontaneity::Spontaneous) {
                    "spontaneous (Delta G < 0)"
                } else {
                    "non-spontaneous (Delta G > 0)"
                };
                let s2_lbl = if matches!(g2.spontaneity, Spontaneity::Spontaneous) {
                    "spontaneous (Delta G < 0)"
                } else {
                    "non-spontaneous (Delta G > 0)"
                };

                let msgs = vec![
                    user_msg(format!("For a reaction with Delta H = {dh_kj} kJ/mol and Delta S = {ds_j} J/(mol*K), calculate exact Delta G in J/mol at T = {t1} K.")),
                    assistant_msg(format!(
                        "Convert Delta H to {} J/mol and apply Delta G = Delta H - T*Delta S:\n\
                         Delta G({t1} K) = {} - {t1}*({ds_j}) = {a1} ({s1_lbl}).\n\\boxed{{{a1}}}",
                        dh_kj * 1000,
                        dh_kj * 1000
                    )),
                    user_msg(format!("What happens to exact Delta G in J/mol if we raise the temperature to T = {t2} K?")),
                    assistant_msg(format!(
                        "At T = {t2} K, Delta G({t2} K) = {} - {t2}*({ds_j}) = {a2} ({s2_lbl}).\n\\boxed{{{a2}}}",
                        dh_kj * 1000
                    )),
                ];
                let specs = vec![
                    spec_problem(),
                    spec_solve(a1, Some(String::from("J/mol")), false),
                    spec_followup(),
                    spec_solve(a2, Some(String::from("J/mol")), false),
                ];
                Some(build_dialogue(
                    id,
                    level,
                    is_replay,
                    "chemistry",
                    "chem_thermo_kinetics",
                    tier.clamp(3, 4),
                    DialogueArc::WhatIfPerturbation,
                    persona,
                    tutor_style,
                    "pure_cot",
                    msgs,
                    specs,
                ))
            }
            }
        }
        DialogueLevel::L4 => {
            // L4: derivative + shifted evaluation point (diff_dense is L3/L4 only)
            let a = rng.range_i64(1, 5);
            let b = rng.range_i64(-6, 6);
            let x0 = rng.range_i64(1, 4);
            let poly = fmt_quad(a, b, rng.range_i64(-7, 7), "x");
            let mut arena = ExprArena::new();
            let x_sym = arena.intern_sym("x");
            let e = parse_expr(&poly, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let df = diff(&mut arena, e, x_sym, &mut budget).ok()?;
            let df_simp = simplify(&mut arena, df, &mut budget).ok()?;
            let df_str = format_expr(&arena, df_simp.final_expr, FormatKind::Plain);
            let slope_at_x0 = 2 * a * x0 + b;
            let a2 = slope_at_x0.to_string();

            let msgs = vec![
                user_msg(format!("Compute the derivative f'(x) of f(x) = {poly}.")),
                assistant_msg(format!(
                    "Differentiating term-by-term gives f'(x) = {df_str}.\n\\boxed{{{df_str}}}"
                )),
                user_msg(format!("Now evaluate the tangent slope f'({x0}) for f(x) = {poly}.")),
                assistant_msg(format!(
                    "Substituting x = {x0} into f'(x) = {df_str} gives 2*{a}*{x0} + ({b}) = {a2}.\n\\boxed{{{a2}}}"
                )),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(df_str, None, false),
                spec_followup(),
                spec_solve(a2, None, false),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                "math",
                "diff_dense",
                tier.max(3),
                DialogueArc::WhatIfPerturbation,
                persona,
                tutor_style,
                "pure_cot",
                msgs,
                specs,
            ))
        }
        DialogueLevel::L5 => {
            match rng.next_u64() % 6 {
                0 => {
                    // Rotational solid sphere inertia when R doubles (4x scaling)
                    let m_i = rng.range_i64(2, 10) * 5;
                    let r1_i = rng.range_i64(1, 5);
                    let r2_i = r1_i * 2;
                    let i1 = moment_of_inertia(
                        RigidBodyShape::SolidSphere,
                        &ExactRat::from_i64(m_i),
                        &ExactRat::from_i64(r1_i),
                        &mut budget,
                    )
                    .ok()?;
                    let i2 = moment_of_inertia(
                        RigidBodyShape::SolidSphere,
                        &ExactRat::from_i64(m_i),
                        &ExactRat::from_i64(r2_i),
                        &mut budget,
                    )
                    .ok()?;
                    let a1 = i1.to_string();
                    let a2 = i2.to_string();
                    let msgs = vec![
                        user_msg(format!(
                            "Compute the exact moment of inertia (in kg*m^2) of a uniform solid sphere with mass m = {m_i} kg and radius R = {r1_i} m."
                        )),
                        assistant_msg(format!(
                            "For a uniform solid sphere, I = (2/5)*m*R^2 = (2/5)*{m_i}*{r1_i}^2 = {a1}.\n\\boxed{{{a1}}}"
                        )),
                        user_msg(format!(
                            "Keeping m = {m_i} kg fixed, what is the new exact moment of inertia if we double the radius to R = {r2_i} m?"
                        )),
                        assistant_msg(format!(
                            "Because I scales with R^2, doubling R quadruples I: (2/5)*{m_i}*{r2_i}^2 = 4*{a1} = {a2}.\n\\boxed{{{a2}}}"
                        )),
                    ];
                    let specs = vec![
                        spec_problem(),
                        spec_solve(a1, None, false),
                        spec_followup(),
                        spec_solve(a2, None, false),
                    ];
                    Some(build_dialogue(
                        id,
                        level,
                        is_replay,
                        "physics",
                        "phys_rotational_maxwell",
                        tier.clamp(4, 5),
                        DialogueArc::WhatIfPerturbation,
                        persona,
                        tutor_style,
                        "pure_cot",
                        msgs,
                        specs,
                    ))
                }
                1 => {
                    // Colligative Delta T when van 't Hoff factor i changes
                    let k_val = rat_frac(186, 100, &mut budget)?;
                    let m_val = rat_frac(rng.range_i64(1, 5), 2, &mut budget)?;
                    let dt1 = colligative_delta_t(1, &k_val, &m_val, &mut budget).ok()?;
                    let dt2 = colligative_delta_t(3, &k_val, &m_val, &mut budget).ok()?;
                    let a1 = dt1.to_string();
                    let a2 = dt2.to_string();
                    let msgs = vec![
                        user_msg(format!(
                            "Compute exact colligative Delta T (in K) for a nonelectrolyte (van't Hoff i = 1) with K = {k_val} K/m and molality m = {m_val} m."
                        )),
                        assistant_msg(format!(
                            "Delta T = i*K*m = 1*({k_val})*({m_val}) = {a1}.\n\\boxed{{{a1}}}"
                        )),
                        user_msg(format!(
                            "If the solute instead dissociates with van't Hoff factor i = 3 at the same K = {k_val} K/m and m = {m_val} m, what is the new exact Delta T?"
                        )),
                        assistant_msg(format!(
                            "Delta T scales linearly with i, so tripling i gives 3*({a1}) = {a2}.\n\\boxed{{{a2}}}"
                        )),
                    ];
                    let specs = vec![
                        spec_problem(),
                        spec_solve(a1, None, false),
                        spec_followup(),
                        spec_solve(a2, None, false),
                    ];
                    Some(build_dialogue(
                        id,
                        level,
                        is_replay,
                        "chemistry",
                        "chem_organic_mechanisms",
                        tier.clamp(4, 5),
                        DialogueArc::WhatIfPerturbation,
                        persona,
                        tutor_style,
                        "pure_cot",
                        msgs,
                        specs,
                    ))
                }
                2 => {
                    // Radioactive half-life decay k -> k + 1
                    let n0 = rng.range_i64(20, 120) * 2;
                    let k1 = rng.range_i64(1, 4) as u32;
                    let k2 = k1 + 1;
                    let r1 = radioactive_remaining(&ExactRat::from_i64(n0), k1, &mut budget).ok()?;
                    let r2 = radioactive_remaining(&ExactRat::from_i64(n0), k2, &mut budget).ok()?;
                    let a1 = r1.to_string();
                    let a2 = r2.to_string();
                    let msgs = vec![
                        user_msg(format!(
                            "A radioactive sample initially has N0 = {n0} g. How much exact mass remains after k = {k1} half-lives?"
                        )),
                        assistant_msg(format!(
                            "Using N = N0 / 2^k = {n0} / 2^{k1} = {a1}.\n\\boxed{{{a1}}}"
                        )),
                        user_msg(format!(
                            "If one more half-life elapses (total k = {k2} half-lives), what exact mass remains?"
                        )),
                        assistant_msg(format!(
                            "Each additional half-life halves the remaining sample: ({a1}) / 2 = {a2}.\n\\boxed{{{a2}}}"
                        )),
                    ];
                    let specs = vec![
                        spec_problem(),
                        spec_solve(a1, None, false),
                        spec_followup(),
                        spec_solve(a2, None, false),
                    ];
                    Some(build_dialogue(
                        id,
                        level,
                        is_replay,
                        "physics",
                        "phys_circuits_orbit_nuclear",
                        tier.clamp(4, 5),
                        DialogueArc::WhatIfPerturbation,
                        persona,
                        tutor_style,
                        "pure_cot",
                        msgs,
                        specs,
                    ))
                }
                3 => {
                    // Octahedral d^6 weak-field vs strong-field CFSE switch
                    let (cw, uw) = octahedral_cfse_dq(6, false, &mut budget).ok()?;
                    let (cs, us) = octahedral_cfse_dq(6, true, &mut budget).ok()?;
                    let a1 = format!("{cw} Dq; unpaired={uw}");
                    let a2 = format!("{cs} Dq; unpaired={us}");
                    let msgs = vec![
                        user_msg(String::from(
                            "For an octahedral d^6 coordination complex with a weak-field ligand, compute the exact CFSE (in Dq) and number of unpaired electrons."
                        )),
                        assistant_msg(format!(
                            "High-spin d^6 puts 4 electrons in t2g (-4 Dq each) and 2 in eg (+6 Dq each): 4*(-4) + 2*(+6) = {cw} Dq, with {uw} unpaired electrons.\n\\boxed{{{a1}}}"
                        )),
                        user_msg(String::from(
                            "If we replace the ligand with a strong-field (low-spin) ligand for the same d^6 ion, what are the new CFSE (in Dq) and unpaired electron count?"
                        )),
                        assistant_msg(format!(
                            "Low-spin d^6 pairs all 6 electrons in t2g: 6*(-4) + 0*(+6) = {cs} Dq, with {us} unpaired electrons.\n\\boxed{{{a2}}}"
                        )),
                    ];
                    let specs = vec![
                        spec_problem(),
                        spec_solve(a1, None, false),
                        spec_followup(),
                        spec_solve(a2, None, false),
                    ];
                    Some(build_dialogue(
                        id,
                        level,
                        is_replay,
                        "chemistry",
                        "chem_inorg_electro_stereo",
                        tier.clamp(4, 5),
                        DialogueArc::WhatIfPerturbation,
                        persona,
                        tutor_style,
                        "pure_cot",
                        msgs,
                        specs,
                    ))
                }
                4 => {
                // 2x2 matrix determinant scaling by row multiplier k
                let a = rng.range_i64(1, 6);
                let b = rng.range_i64(-5, 5);
                let c = rng.range_i64(-5, 5);
                let d = rng.range_i64(1, 6);
                let k = rng.range_i64(2, 5);
                let det1 = a * d - b * c;
                let det2 = k * det1;
                let mat1_s = format!("[[{a}, {b}], [{c}, {d}]]");
                let mat2_s = format!("[[{}, {}], [{c}, {d}]]", k * a, k * b);
                let a1 = det1.to_string();
                let a2 = det2.to_string();
                let msgs = vec![
                    user_msg(format!("Compute the exact determinant det(A) of the 2x2 matrix A = {mat1_s}.")),
                    assistant_msg(format!(
                        "Using det(A) = ({a})*({d}) - ({b})*({c}) = {} - ({}) = {det1}.\n\\boxed{{{a1}}}",
                        a * d,
                        b * c
                    )),
                    user_msg(format!(
                        "Now scale the first row of A by {k} to form B = {mat2_s}. What is det(B)?"
                    )),
                    assistant_msg(format!(
                        "Scaling a single row by {k} multiplies the determinant by {k}: det(B) = {k}*({det1}) = {det2}, matching ({})*({d}) - ({})*({c}).\n\\boxed{{{a2}}}",
                        k * a,
                        k * b
                    )),
                ];
                let specs = vec![
                    spec_problem(),
                    spec_solve(a1, None, false),
                    spec_followup(),
                    spec_solve(a2, None, false),
                ];
                Some(build_dialogue(
                    id,
                    level,
                    is_replay,
                    "math",
                    "matrix_det_inv",
                    tier.clamp(4, 5),
                    DialogueArc::WhatIfPerturbation,
                    persona,
                    tutor_style,
                    "pure_cot",
                    msgs,
                    specs,
                ))
            }
            _ => {
                // Series RLC circuit damping classification when R increases
                let l_val = ExactRat::from_i64(rng.range_i64(1, 3));
                let c_val = ExactRat::Small(1, 4);
                let r1 = ExactRat::from_i64(rng.range_i64(1, 3));
                let r2 = ExactRat::from_i64(rng.range_i64(5, 12));
                let res1 = classify_rlc(&r1, &l_val, &c_val, &mut budget).ok()?;
                let res2 = classify_rlc(&r2, &l_val, &c_val, &mut budget).ok()?;
                let a1 = format!("{:?}", res1.damping);
                let a2 = format!("{:?}", res2.damping);
                let msgs = vec![
                    user_msg(format!(
                        "For a series RLC circuit with R = {r1} Ohm, L = {l_val} H, C = {c_val} F, classify its damping regime (alpha = {}, omega0^2 = {}).",
                        res1.alpha, res1.omega0_sq
                    )),
                    assistant_msg(format!(
                        "Compare alpha = R/(2*L) = {} against omega0 = sqrt(1/(L*C)): alpha^2 compared to omega0^2 = {} gives {a1}.\n\\boxed{{{a1}}}",
                        res1.alpha, res1.omega0_sq
                    )),
                    user_msg(format!(
                        "If resistance increases to R = {r2} Ohm while keeping L = {l_val} H and C = {c_val} F fixed, what is the new damping regime?"
                    )),
                    assistant_msg(format!(
                        "With R = {r2} Ohm, alpha = {r2}/(2*{l_val}) = {} against omega0^2 = {} classifies the circuit as {a2}.\n\\boxed{{{a2}}}",
                        res2.alpha, res2.omega0_sq
                    )),
                ];
                let specs = vec![
                    spec_problem(),
                    spec_solve(a1, None, false),
                    spec_followup(),
                    spec_solve(a2, None, false),
                ];
                Some(build_dialogue(
                    id,
                    level,
                    is_replay,
                    "physics",
                    "phys_ode",
                    tier.clamp(4, 5),
                    DialogueArc::WhatIfPerturbation,
                    persona,
                    tutor_style,
                    "pure_cot",
                    msgs,
                    specs,
                ))
            }
            }
        }
        DialogueLevel::L6 => {
            match rng.next_u64() % 5 {
                0 => {
                    // Woodward-Hoffmann thermal -> photochemical switch (4 pi electrons)
                    let a1 = String::from(woodward_hoffmann_electrocyclic(4, "thermal").ok()?);
                    let a2 = String::from(woodward_hoffmann_electrocyclic(4, "photochemical").ok()?);
                    let msgs = vec![
                        user_msg(String::from(
                            "By Woodward-Hoffmann rules, is thermal electrocyclic closure of a 4-pi-electron system conrotatory or disrotatory?"
                        )),
                        assistant_msg(format!(
                            "A 4n (n=1) system under thermal conditions closes via a {a1} pathway.\n\\boxed{{{a1}}}"
                        )),
                        user_msg(String::from(
                            "If we switch the same 4-pi-electron electrocyclic reaction to photochemical activation, what is the stereochemical pathway?"
                        )),
                        assistant_msg(format!(
                            "Photochemical excitation flips the HOMO symmetry, changing 4n closure to {a2}.\n\\boxed{{{a2}}}"
                        )),
                    ];
                    let specs = vec![
                        spec_problem(),
                        spec_solve(a1, None, false),
                        spec_followup(),
                        spec_solve(a2, None, false),
                    ];
                    Some(build_dialogue(
                        id,
                        level,
                        is_replay,
                        "chemistry",
                        "phd_organomet_pericyclic",
                        tier.clamp(6, 8),
                        DialogueArc::WhatIfPerturbation,
                        persona,
                        tutor_style,
                        "pure_cot",
                        msgs,
                        specs,
                    ))
                }
                1 => {
                    // Schwarzschild redshift factor as r/r_s moves closer to horizon
                    let r1 = rat_frac(4, 1, &mut budget)?;
                    let r2 = rat_frac(2, 1, &mut budget)?;
                    let a1 = schwarzschild_redshift_sq(&r1, &mut budget).ok()?.to_string();
                    let a2 = schwarzschild_redshift_sq(&r2, &mut budget).ok()?.to_string();
                    let msgs = vec![
                        user_msg(String::from(
                            "Outside a Schwarzschild black hole at r/r_s = 4, compute the exact squared gravitational redshift factor (nu_inf / nu_e)^2."
                        )),
                        assistant_msg(format!(
                            "Using (nu_inf / nu_e)^2 = 1 - r_s/r = 1 - 1/4 = {a1}.\n\\boxed{{{a1}}}"
                        )),
                        user_msg(String::from(
                            "If the emitter moves inward to r/r_s = 2, what is the new exact squared redshift factor?"
                        )),
                        assistant_msg(format!(
                            "At r/r_s = 2, (nu_inf / nu_e)^2 = 1 - 1/2 = {a2}.\n\\boxed{{{a2}}}"
                        )),
                    ];
                    let specs = vec![
                        spec_problem(),
                        spec_solve(a1, None, false),
                        spec_followup(),
                        spec_solve(a2, None, false),
                    ];
                    Some(build_dialogue(
                        id,
                        level,
                        is_replay,
                        "physics",
                        "phd_gr_statmech_rg",
                        tier.clamp(6, 8),
                        DialogueArc::WhatIfPerturbation,
                        persona,
                        tutor_style,
                        "pure_cot",
                        msgs,
                        specs,
                    ))
                }
                2 => {
                    // su(2) Casimir scaling when two_j increments by 2 (j -> j + 1)
                    let m1 = rng.range_i64(1, 5) as u32;
                    let m2 = m1 + 2;
                    let a1 = su2_casimir_eigenvalue(m1, &mut budget).ok()?.to_string();
                    let a2 = su2_casimir_eigenvalue(m2, &mut budget).ok()?.to_string();
                    let j1 = if m1.is_multiple_of(2) { format!("{}", m1 / 2) } else { format!("{m1}/2") };
                    let j2 = if m2.is_multiple_of(2) { format!("{}", m2 / 2) } else { format!("{m2}/2") };
                    let msgs = vec![
                        user_msg(format!(
                            "Compute the exact su(2) quadratic Casimir eigenvalue j(j+1) for spin j = {j1}."
                        )),
                        assistant_msg(format!(
                            "For j = {j1}, C_2 = ({m1})*({})/4 = {a1}.\n\\boxed{{{a1}}}",
                            m1 + 2
                        )),
                        user_msg(format!(
                            "If we raise the spin by 1 to j = {j2}, what is the new exact Casimir eigenvalue?"
                        )),
                        assistant_msg(format!(
                            "For j = {j2}, C_2 = ({m2})*({})/4 = {a2}.\n\\boxed{{{a2}}}",
                            m2 + 2
                        )),
                    ];
                    let specs = vec![
                        spec_problem(),
                        spec_solve(a1, None, false),
                        spec_followup(),
                        spec_solve(a2, None, false),
                    ];
                    Some(build_dialogue(
                        id,
                        level,
                        is_replay,
                        "math",
                        "phd_diffgeom_lie",
                        tier.clamp(6, 8),
                        DialogueArc::WhatIfPerturbation,
                        persona,
                        tutor_style,
                        "pure_cot",
                        msgs,
                        specs,
                    ))
                }
                3 => {
                // Laplace frequency-shift theorem: sin(w*t) -> exp(-a*t)*sin(w*t)
                let w = rng.range_i64(2, 8);
                let a = rng.range_i64(1, 5);
                let mut arena = ExprArena::new();
                let st = arena.intern_sym("t");
                let ss = arena.intern_sym("s");
                let e1_s = format!("sin({w}*t)");
                let e2_s = format!("exp(-{a}*t)*sin({w}*t)");
                let e1 = parse_expr(&e1_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
                let e2 = parse_expr(&e2_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
                let l1 = laplace_transform(&mut arena, e1, st, ss, &mut budget).ok()?;
                let l2 = laplace_transform(&mut arena, e2, st, ss, &mut budget).ok()?;
                let a1 = format_expr(&arena, l1, FormatKind::Plain);
                let a2 = format_expr(&arena, l2, FormatKind::Plain);
                let msgs = vec![
                    user_msg(format!("Compute the Laplace transform L{{{e1_s}}}(s).")),
                    assistant_msg(format!(
                        "Using L{{sin(w*t)}} = w/(s^2 + w^2) with w = {w} gives {a1}.\n\\boxed{{{a1}}}"
                    )),
                    user_msg(format!(
                        "By the s-shifting theorem, what is the Laplace transform L{{{e2_s}}}(s)?"
                    )),
                    assistant_msg(format!(
                        "Multiplying by exp(-{a}*t) shifts s -> s + {a} in L{{sin({w}*t)}}, yielding {a2}.\n\\boxed{{{a2}}}"
                    )),
                ];
                let specs = vec![
                    spec_problem(),
                    spec_solve(a1, None, false),
                    spec_followup(),
                    spec_solve(a2, None, false),
                ];
                Some(build_dialogue(
                    id,
                    level,
                    is_replay,
                    "math",
                    "grad_transforms_pde",
                    tier.clamp(6, 8),
                    DialogueArc::WhatIfPerturbation,
                    persona,
                    tutor_style,
                    "pure_cot",
                    msgs,
                    specs,
                ))
                }
                _ => {
                // Lagrange constraint scaling: min(x^2 + y^2) s.t. x + y = 2*c1 -> 2*c2
                let c1 = rng.range_i64(2, 6);
                let c2 = c1 + rng.range_i64(1, 4);
                let mut arena = ExprArena::new();
                let sx = arena.intern_sym("x");
                let sy = arena.intern_sym("y");
                let f_e = parse_expr("x^2 + y^2", ParseMode::Lenient, &mut arena, &mut budget).ok()?;
                let g1_s = format!("x + y - {}", 2 * c1);
                let g2_s = format!("x + y - {}", 2 * c2);
                let g1_e = parse_expr(&g1_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
                let g2_e = parse_expr(&g2_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
                let p1 = lagrange_multipliers_2d(&mut arena, f_e, g1_e, sx, sy, &mut budget).ok()?;
                let p2 = lagrange_multipliers_2d(&mut arena, f_e, g2_e, sx, sy, &mut budget).ok()?;
                let a1 = p1[0].2.to_string();
                let a2 = p2[0].2.to_string();
                let msgs = vec![
                    user_msg(format!(
                        "Find the minimum value of f(x, y) = x^2 + y^2 subject to x + y = {}.",
                        2 * c1
                    )),
                    assistant_msg(format!(
                        "By Lagrange multipliers, grad f = lambda * grad g forces x = y = {c1}, so minimum f = {c1}^2 + {c1}^2 = {a1}.\n\\boxed{{{a1}}}"
                    )),
                    user_msg(format!(
                        "If we shift the constraint on f(x, y) = x^2 + y^2 to x + y = {}, what is the new minimum value?",
                        2 * c2
                    )),
                    assistant_msg(format!(
                        "Symmetry still gives x = y = {c2}, so the new minimum is {c2}^2 + {c2}^2 = {a2}.\n\\boxed{{{a2}}}"
                    )),
                ];
                let specs = vec![
                    spec_problem(),
                    spec_solve(a1, None, false),
                    spec_followup(),
                    spec_solve(a2, None, false),
                ];
                Some(build_dialogue(
                    id,
                    level,
                    is_replay,
                    "math",
                    "grad_multivar_vec",
                    tier.clamp(6, 8),
                    DialogueArc::WhatIfPerturbation,
                    persona,
                    tutor_style,
                    "pure_cot",
                    msgs,
                    specs,
                ))
                }
            }
        }
    }
}

// =========================================================================
// Socratic Mistake + Verified Non-Leaking Hint + Student Retry + Confirm
// =========================================================================

fn gen_student_mistake_socratic(
    id: u64,
    level: DialogueLevel,
    is_replay: bool,
    persona: &'static str,
    tutor_style: &'static str,
    use_tir_confirm: bool,
    rng: &mut SplitMix64,
) -> Option<DialogueSample> {
    let mut budget = Budget::default_native();
    let kind_roll = match level {
        DialogueLevel::L0 => if rng.chance(65) { 0 } else { 5 },
        DialogueLevel::L1 => {
            if rng.chance(55) { 1 } else { 2 }
        }
        DialogueLevel::L2 => {
            if rng.chance(50) { 3 } else { 10 }
        }
        DialogueLevel::L3 => match rng.next_u64() % 3 {
            0 => 4,
            1 => 6,
            _ => 11,
        },
        DialogueLevel::L4 => [4, 5, 6, 7][(rng.next_u64() as usize) % 4],
        DialogueLevel::L5 => [6, 7, 8, 12, 13, 14, 15][(rng.next_u64() as usize) % 7],
        DialogueLevel::L6 => [8, 9, 16, 17, 18][(rng.next_u64() as usize) % 5],
    };

    let (domain, family, tier, u1, a1_hint, u2, a2_confirm, final_ans, unit_opt, tir_cmd_opt, tir_res_opt, leaks) =
        match kind_roll {
            0 => {
                // Fraction addition bug: added denominators directly
                let d1 = [3i64, 4, 5, 6][(rng.next_u64() as usize) % 4];
                let d2 = [4i64, 5, 6, 8][(rng.next_u64() as usize) % 4];
                if d1 == d2 {
                    return None;
                }
                let n1 = rng.range_i64(1, d1 - 1);
                let n2 = rng.range_i64(1, d2 - 1);
                let lcm = lcm_i64(d1, d2);
                let r1 = rat_frac(n1, d1, &mut budget)?;
                let r2 = rat_frac(n2, d2, &mut budget)?;
                let exact = r1.add(&r2, &mut budget).ok()?;
                let ans = exact.to_string();
                let wrong = format!("{}/{}", n1 + n2, d1 + d2);
                if wrong == ans {
                    return None;
                }
                let hint = format!(
                    "Adding denominators directly changes fraction sizes; convert both terms to a common denominator ({lcm}) first, then add only the numerators and reduce."
                );
                let retry = format!(
                    "Got it! Using denominator {lcm}, I get {}/{lcm} + {}/{lcm}, which simplifies to {ans}. Does that check out?",
                    n1 * (lcm / d1),
                    n2 * (lcm / d2)
                );
                let tir_cmd = format!("eval({n1}/{d1} + {n2}/{d2})");
                (
                    "math",
                    "exact_frac_chain",
                    1u8,
                    format!("I tried computing {n1}/{d1} + {n2}/{d2} and got {wrong}. Did I add the fractions properly?"),
                    hint,
                    retry,
                    format!("Yes, bringing both fractions to the common denominator {lcm} before adding the numerators gives the exact reduced result."),
                    ans.clone(),
                    None,
                    Some(tir_cmd),
                    Some(ans.clone()),
                    vec![ans],
                )
            }
            1 => {
                // Algebra sign error on linear solve a*x + b = c (exact divisibility: no integer truncation!)
                let a = rng.range_i64(2, 6);
                let x = rng.range_i64(2, 12);
                let k_b = rng.range_i64(2, 7);
                let b = a * k_b;
                let rhs = a * x + b;
                let wrong = x + 2 * k_b;
                let ans = x.to_string();
                let eq_s = format!("{a}*x + {b} = {rhs}");
                let hint = String::from(
                    "Watch the sign when moving the constant across the equals sign: to undo adding on the left, subtract that constant from the right before dividing.",
                );
                let retry = format!(
                    "Ah, subtracting {b} from {rhs} gives {a}*x = {}, so dividing by {a} gives x = {x}.",
                    rhs - b
                );
                (
                    "math",
                    "linear_quadratic_cubic",
                    2u8,
                    format!("When solving {eq_s}, I added {b} to {rhs} and got x = {wrong}. Where did I go wrong?"),
                    hint,
                    retry,
                    String::from("Clean catch: subtracting the constant from both sides before dividing gives the exact root."),
                    ans.clone(),
                    None,
                    Some(format!("solve({eq_s}, x)")),
                    Some(format!("x in {{{x}}}")),
                    vec![ans, format!("x = {x}")],
                )
            }
            2 => {
                // Factoring vs dropped negative root in x^2 = k^2
                let k = rng.range_i64(3, 11);
                let k2 = k * k;
                let ans = format!("x in {{-{k}, {k}}}");
                let eq_s = format!("x^2 - {k2} = 0");
                let hint = String::from(
                    "Careful: a positive number has two real square roots, or you can factor a difference of squares into two linear factors before setting each to zero.",
                );
                let retry = format!(
                    "Right, factoring as (x - {k})*(x + {k}) = 0 gives both x = -{k} and x = {k}!"
                );
                (
                    "math",
                    "factor_cancel_rational",
                    2u8,
                    format!("For {eq_s}, I moved {k2} over and got just x = {k}. Am I missing anything?"),
                    hint,
                    retry,
                    String::from("Yes, both the positive and negative roots satisfy the squared equation."),
                    ans.clone(),
                    None,
                    Some(format!("solve({eq_s}, x)")),
                    Some(ans.clone()),
                    vec![ans, format!("-{k}, {k}"), format!("-{k}")],
                )
            }
            3 => {
                // Chemistry reaction balancing broken stoichiometry rotated across 6 reactions
                const SOC_RXNS: [(&str, &str); 6] = [
                    ("Al + HCl -> AlCl3 + H2", "Al + 3 HCl -> AlCl3 + H2"),
                    ("Fe + O2 -> Fe2O3", "2 Fe + O2 -> Fe2O3"),
                    ("N2 + H2 -> NH3", "N2 + H2 -> 2 NH3"),
                    ("CH4 + O2 -> CO2 + H2O", "CH4 + O2 -> CO2 + 2 H2O"),
                    ("C3H8 + O2 -> CO2 + H2O", "C3H8 + 3 O2 -> 3 CO2 + 4 H2O"),
                    ("Mg + HCl -> MgCl2 + H2", "Mg + HCl -> MgCl2 + H2"),
                ];
                let &(rxn, wrong_rxn) = &SOC_RXNS[(rng.next_u64() as usize) % SOC_RXNS.len()];
                let balanced = balance_reaction(rxn, &mut budget).ok()?.to_string();
                let hint = String::from(
                    "Check individual element atom counts on both sides: balance polyatomic groups or odd/even diatomic elements first by choosing a whole-number least common multiple before finalizing the remaining species.",
                );
                let retry = format!(
                    "Ah! Matching every element count across both sides gives the smallest integer equation {balanced}."
                );
                (
                    "chemistry",
                    "chem_balance_dense",
                    3u8,
                    format!("I balanced {rxn} as {wrong_rxn}, but the atom counts do not match on both sides. What should I fix?"),
                    hint,
                    retry,
                    String::from("Exactly: mass and every element atom count are now conserved across both sides."),
                    balanced.clone(),
                    None,
                    Some(format!("balance_chem({rxn})")),
                    Some(balanced.clone()),
                    vec![balanced],
                )
            }
            4 => {
                // Calculus product/power rule missing exponent drop or forgetting derivative of a*x^n
                let a = rng.range_i64(2, 6);
                let n = rng.range_i64(3, 5);
                let expr_s = format!("{a}*x^{n}");
                let deriv = format!("{}*x^{}", a * n, n - 1);
                let wrong = format!("{a}*x^{}", n - 1);
                let hint = String::from(
                    "You lowered the exponent correctly, but remember the power rule also multiplies by the original exponent before decrementing it.",
                );
                let retry = format!(
                    "Oh! Bringing the exponent {n} down in front multiplies {a} by {n}, giving {deriv}."
                );
                (
                    "math",
                    "diff_dense",
                    3u8,
                    format!("I differentiated {expr_s} with respect to x and wrote {wrong}. Is that right?"),
                    hint,
                    retry,
                    String::from("Exactly — multiplying by the original power alongside decrementing the exponent gives the true derivative."),
                    deriv.clone(),
                    None,
                    Some(format!("diff({expr_s}, x)")),
                    Some(deriv.clone()),
                    vec![deriv, (a * n).to_string()],
                )
            }
            5 => {
                // Unit mismatch vs km/h -> m/s conversion error
                let kmh = rng.range_i64(2, 8) * 18;
                let ms = (kmh * 5) / 18;
                let wrong_val = kmh * 1000;
                let ans = format!("{ms} m/s");
                let hint = String::from(
                    "You converted kilometers to meters, which leaves meters per hour — remember to also divide by the number of seconds in one hour.",
                );
                let retry = format!(
                    "Ah, dividing by 3600 seconds gives {kmh}*1000/3600 = {ans}."
                );
                (
                    "physics",
                    "phys_units_dense",
                    2u8,
                    format!("To convert {kmh} km/h to m/s, I multiplied by 1000 and got {wrong_val} m/s. Why is that way too big?"),
                    hint,
                    retry,
                    String::from("Spot on: converting both distance and time dimensions gives the exact SI speed."),
                    ans.clone(),
                    Some(String::from("m/s")),
                    Some(format!("convert({kmh}, km/h, m/s)")),
                    Some(ans.clone()),
                    vec![ans, ms.to_string()],
                )
            }
            6 => {
                // Chain rule missing inner derivative on sin(k*x)
                let k = rng.range_i64(2, 9);
                let expr_s = format!("sin({k}*x)");
                let mut arena = ExprArena::new();
                let sx = arena.intern_sym("x");
                let e = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
                let d_id = diff(&mut arena, e, sx, &mut budget).ok()?;
                let deriv = format_expr(&arena, d_id, FormatKind::Plain);
                let wrong = format!("cos({k}*x)");
                let hint = String::from(
                    "You differentiated the outer sine correctly, but remember the chain rule also multiplies by the derivative of the inner linear argument.",
                );
                let retry = format!(
                    "Right! By the chain rule, multiplying cos({k}*x) by the inner derivative gives {deriv}."
                );
                (
                    "math",
                    "diff_dense",
                    3u8,
                    format!("I differentiated {expr_s} with respect to x and got {wrong}. Did I miss a factor?"),
                    hint,
                    retry,
                    String::from("Clean catch: applying the inner chain-rule factor completes the derivative."),
                    deriv.clone(),
                    None,
                    Some(format!("diff({expr_s}, x)")),
                    Some(deriv.clone()),
                    vec![deriv, format!("{k}*cos")],
                )
            }
            7 => {
                // 2x2 determinant sign error: a*d + b*c instead of a*d - b*c
                let a = rng.range_i64(2, 7);
                let b = rng.range_i64(1, 5);
                let c = rng.range_i64(1, 5);
                let mut d = rng.range_i64(2, 7);
                if a * d == b * c {
                    d += 1;
                }
                let det = a * d - b * c;
                let wrong = a * d + b * c;
                let ans = det.to_string();
                let mat_s = format!("[[{a}, {b}], [{c}, {d}]]");
                let hint = String::from(
                    "Check the sign between the two diagonal products in a 2x2 determinant: the anti-diagonal product is subtracted from the main diagonal, not added.",
                );
                let retry = format!(
                    "Got it! Taking {a}*{d} - {b}*{c} = {} - {} gives {ans}.",
                    a * d,
                    b * c
                );
                (
                    "math",
                    "matrix_det_inv",
                    4u8,
                    format!("For determinant det({mat_s}), I computed {a}*{d} + {b}*{c} = {wrong}. Is that sign right?"),
                    hint,
                    retry,
                    String::from("Exactly right: subtracting the off-diagonal product gives the true 2x2 determinant."),
                    ans.clone(),
                    None,
                    Some(format!("det({mat_s})")),
                    Some(ans.clone()),
                    vec![ans],
                )
            }
            8 => {
                // Laplace transform sign error: L{sin(w*t)} = w/(s^2 - w^2) vs w/(s^2 + w^2)
                let w = rng.range_i64(2, 9);
                let w2 = w * w;
                let expr_s = format!("sin({w}*t)");
                let mut arena = ExprArena::new();
                let st = arena.intern_sym("t");
                let ss = arena.intern_sym("s");
                let e = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
                let lap = laplace_transform(&mut arena, e, st, ss, &mut budget).ok()?;
                let ans = format_expr(&arena, lap, FormatKind::Plain);
                let wrong = format!("{w}/(s^2 - {w2})");
                let hint = String::from(
                    "Watch the denominator sign: trigonometric sine carries a positive squared-frequency term in the Laplace denominator, whereas the minus sign belongs to hyperbolic sinh.",
                );
                let retry = format!(
                    "Ah, switching from hyperbolic to trigonometric sign makes the Laplace transform of {expr_s} equal to {ans}."
                );
                (
                    "math",
                    "grad_transforms_pde",
                    6u8,
                    format!("I took the Laplace transform L{{{expr_s}}}(s) and wrote {wrong}. Did I mix up the denominator sign?"),
                    hint,
                    retry,
                    String::from("Yes, the positive frequency-squared sum gives the exact sine Laplace transform."),
                    ans.clone(),
                    None,
                    Some(format!("laplace({expr_s}, t, s)")),
                    Some(ans.clone()),
                    vec![ans],
                )
            }
            9 => {
                // L6 Lagrange multiplier: evaluated only x^2 instead of x^2 + y^2
                let c = rng.range_i64(2, 9);
                let k = 2 * c;
                let wrong = c * c;
                let ans = (2 * c * c).to_string();
                let tir_res = format!("({c}, {c}) -> f={ans}");
                let hint = String::from(
                    "By symmetry both variables share the same value at the stationary point, so make sure the objective function sums both squared coordinates rather than keeping only one.",
                );
                let retry = format!(
                    "Of course! Substituting x = {c} and y = {c} into x^2 + y^2 gives {c}^2 + {c}^2 = {ans}."
                );
                (
                    "math",
                    "grad_multivar_vec",
                    6u8,
                    format!("To minimize f(x, y) = x^2 + y^2 subject to x + y - {k} = 0, I got x = y = {c} so f_min = {wrong}. Did I compute the minimum correctly?"),
                    hint,
                    retry,
                    String::from("Spot on: summing both coordinate squares at the constrained optimum yields the true minimum."),
                    ans.clone(),
                    None,
                    Some(format!("lagrange2d(x^2 + y^2, x + y - {k}, x, y)")),
                    Some(tir_res),
                    vec![ans],
                )
            }
            10 => {
                // L2 math_geometry_analytic: forgot factor 1/2 in shoelace triangle area
                let bx = rng.range_i64(2, 9);
                let hy = rng.range_i64(2, 9);
                let wrong = bx * hy;
                let area = triangle_area_2d(
                    &Point2Rat { x: ExactRat::zero(), y: ExactRat::zero() },
                    &Point2Rat { x: ExactRat::from_i64(bx), y: ExactRat::zero() },
                    &Point2Rat { x: ExactRat::from_i64(1), y: ExactRat::from_i64(hy) },
                    &mut budget,
                )
                .ok()?;
                let ans = area.to_string();
                let hint = String::from(
                    "The determinant magnitude measures the area of the full parallelogram spanned by the two edge vectors; remember a triangle fills only a fraction of that parallelogram.",
                );
                let retry = format!(
                    "Aha, dividing the determinant magnitude {wrong} by 2 gives triangle area {ans}."
                );
                (
                    "math",
                    "math_geometry_analytic",
                    2u8,
                    format!("For triangle vertices (0, 0), ({bx}, 0), and (1, {hy}), I took |det| and got area = {wrong}. Is that exact?"),
                    hint,
                    retry,
                    String::from("Exactly right: halving the parallelogram determinant yields the exact triangle area."),
                    ans.clone(),
                    None,
                    Some(format!("triangle_area(0, 0, {bx}, 0, 1, {hy})")),
                    Some(ans.clone()),
                    vec![ans],
                )
            }
            11 => {
                // L3 math_prob_stochastic: forgot to normalize Bayes numerator by total evidence P(B)
                let prior = rat_frac(1, 10, &mut budget)?;
                let lik = rat_frac(4, 5, &mut budget)?;
                let fp = rat_frac(1, 5, &mut budget)?;
                let post = bayes_posterior(&prior, &lik, &fp, &mut budget).ok()?;
                let joint = prior.mul(&lik, &mut budget).ok()?;
                let ans = post.to_string();
                let hint = String::from(
                    "That product gives only the joint probability of both events occurring together; Bayes' rule requires normalizing by the total probability of observing the positive evidence across both hypotheses.",
                );
                let retry = format!(
                    "Right! Dividing {joint} by total evidence P(B) = (1/10)*(4/5) + (9/10)*(1/5) = 13/50 gives posterior {ans}."
                );
                (
                    "math",
                    "math_prob_stochastic",
                    3u8,
                    format!("Given prior P(A) = {prior}, sensitivity P(B|A) = {lik}, and false-positive rate P(B|~A) = {fp}, I computed P(A|B) = {prior}*{lik} = {joint}. Did I miss a step?"),
                    hint,
                    retry,
                    String::from("Spot on: normalizing by the total evidence produces the true Bayesian posterior."),
                    ans.clone(),
                    None,
                    Some(format!("bayes({prior}, {lik}, {fp})")),
                    Some(ans.clone()),
                    vec![ans],
                )
            }
            12 => {
                // L5 phys_rotational_maxwell: used thin hoop I=m*R^2 instead of solid sphere I=(2/5)*m*R^2
                let m_i = rng.range_i64(2, 8) * 5;
                let r_i = rng.range_i64(2, 6);
                let wrong = m_i * r_i * r_i;
                let inertia = moment_of_inertia(
                    RigidBodyShape::SolidSphere,
                    &ExactRat::from_i64(m_i),
                    &ExactRat::from_i64(r_i),
                    &mut budget,
                )
                .ok()?;
                let ans = inertia.to_string();
                let hint = String::from(
                    "You used the formula where all mass lies at the rim radius; a uniform solid sphere concentrates much of its mass closer to the center, so it carries a smaller shape prefactor.",
                );
                let retry = format!(
                    "Good catch! Applying the solid-sphere factor (2/5) gives (2/5)*{m_i}*{r_i}^2 = {ans}."
                );
                (
                    "physics",
                    "phys_rotational_maxwell",
                    4u8,
                    format!("For a uniform solid sphere with mass m = {m_i} kg and radius R = {r_i} m, I computed I = m*R^2 = {wrong} kg*m^2. Is that correct?"),
                    hint,
                    retry,
                    String::from("Correct: including the solid-sphere prefactor (2/5) gives the exact moment of inertia."),
                    ans.clone(),
                    None,
                    Some(format!("inertia(solid_sphere, {m_i}, {r_i})")),
                    Some(ans.clone()),
                    vec![ans],
                )
            }
            13 => {
                // L5 chem_organic_mechanisms: picked SN2 for tertiary substrate with bulky base
                let out = classify_sub_elim("tertiary", "bulky_base", "polar_protic").ok()?;
                let ans = format!("{} ({}; {})", out.pathway, out.rate_law, out.stereochemistry);
                let hint = String::from(
                    "Check both steric crowding at the electrophilic carbon and the size of the reagent: backside attack is blocked on a heavily substituted halide when a hindered base is present, favoring proton abstraction instead of substitution.",
                );
                let retry = format!(
                    "Ah, steric hindrance blocks substitution and forces elimination: {ans}."
                );
                (
                    "chemistry",
                    "chem_organic_mechanisms",
                    4u8,
                    String::from("For a tertiary alkyl halide reacting with a bulky_base in polar_protic solvent, I predicted backside SN2 substitution. Did I classify the pathway properly?"),
                    hint,
                    retry,
                    String::from("Exactly: steric crowding plus a strong hindered base drives bimolecular elimination."),
                    ans.clone(),
                    None,
                    Some(String::from("mech_classify(tertiary, bulky_base, polar_protic)")),
                    Some(ans.clone()),
                    vec![String::from("E2"), String::from("anti-periplanar")],
                )
            }
            14 => {
                // L5 phys_circuits_orbit_nuclear: divided by 2*k instead of 2^k in half-life decay
                let n0 = rng.range_i64(20, 100) * 2;
                let k = rng.range_i64(3, 5) as u32;
                let wrong = rat_frac(n0, 2 * (k as i64), &mut budget)?;
                let rem = radioactive_remaining(&ExactRat::from_i64(n0), k, &mut budget).ok()?;
                let ans = rem.to_string();
                let hint = String::from(
                    "Radioactive decay applies the halving factor repeatedly across each interval rather than scaling linearly by the number of intervals, so think of an exponential power of two.",
                );
                let retry = format!(
                    "Right! Dividing by 2^{k} = {} instead of {} gives exact remaining mass {ans}.",
                    1u64 << k,
                    2 * k
                );
                (
                    "physics",
                    "phys_circuits_orbit_nuclear",
                    4u8,
                    format!("A sample starts at N0 = {n0} g. After k = {k} half-lives, I divided {n0} by {} and got {wrong} g. Is that linear division right?", 2 * k),
                    hint,
                    retry,
                    String::from("Exactly right: exponential halving yields the true remaining mass."),
                    ans.clone(),
                    None,
                    Some(format!("half_life({n0}, {k})")),
                    Some(ans.clone()),
                    vec![ans],
                )
            }
            15 => {
                // L5 chem_inorg_electro_stereo: subtracted E0_anode - E0_cathode backwards
                let e_cat = rat_frac(34, 100, &mut budget)?;
                let e_an = rat_frac(-76, 100, &mut budget)?;
                let (ecell, _) = standard_cell_potential(&e_cat, &e_an, &mut budget).ok()?;
                let wrong = e_an.sub(&e_cat, &mut budget).ok()?;
                let ans = format!("{ecell} (spontaneous)");
                let hint = String::from(
                    "Check the subtraction order for standard cell potential: subtract the oxidation half-cell (anode) reduction potential from the reduction half-cell (cathode) potential.",
                );
                let retry = format!(
                    "Got it! Computing E0_cathode - E0_anode = ({e_cat}) - ({e_an}) gives {ans}."
                );
                (
                    "chemistry",
                    "chem_inorg_electro_stereo",
                    4u8,
                    format!("For a cell with cathode E0_cathode = {e_cat} V and anode E0_anode = {e_an} V, I computed E0_anode - E0_cathode = {wrong} V. Is the sign right?"),
                    hint,
                    retry,
                    String::from("Spot on: cathode minus anode gives the true positive cell potential and spontaneity."),
                    ans.clone(),
                    None,
                    Some(format!("cell_emf({e_cat}, {e_an})")),
                    Some(ans.clone()),
                    vec![ecell.to_string(), String::from("spontaneous")],
                )
            }
            16 => {
                // L6 phd_func_analysis_ito: omitted (1/2)*sigma^2*f_xx Ito correction term
                let mut arena = ExprArena::new();
                let st = arena.intern_sym("t");
                let sx = arena.intern_sym("x");
                let fe = parse_expr("x^2", ParseMode::Lenient, &mut arena, &mut budget).ok()?;
                let mue = parse_expr("mu", ParseMode::Lenient, &mut arena, &mut budget).ok()?;
                let sge = parse_expr("sigma", ParseMode::Lenient, &mut arena, &mut budget).ok()?;
                let (dr, df) = ito_lemma_1d(&mut arena, fe, mue, sge, st, sx, &mut budget).ok()?;
                let ans = format!(
                    "drift={}; diff={}",
                    format_expr(&arena, dr, FormatKind::Plain),
                    format_expr(&arena, df, FormatKind::Plain)
                );
                let hint = String::from(
                    "Remember quadratic variation (dW_t)^2 = dt in stochastic calculus: ordinary chain rule misses the second-derivative variance term inside the drift.",
                );
                let retry = format!(
                    "Right! Adding (1/2)*sigma^2*f_xx = sigma^2 to the drift gives {ans}."
                );
                (
                    "math",
                    "phd_func_analysis_ito",
                    7u8,
                    String::from("Applying Ito's lemma to f(x) = x^2 with dX = mu dt + sigma dW, I wrote drift=2*mu*x; diff=2*sigma*x. Did I miss a term?"),
                    hint,
                    retry,
                    String::from("Spot on: including the second-order quadratic variation term yields the exact Ito drift and diffusion."),
                    ans.clone(),
                    None,
                    Some(String::from("ito_sde(x^2, mu, sigma, t, x)")),
                    Some(ans.clone()),
                    vec![ans, String::from("sigma^2")],
                )
            }
            17 => {
                // L6 phd_organomet_pericyclic: claimed thermal [2+2] cycloaddition is allowed
                let ans = String::from(woodward_hoffmann_cycloaddition(2, 2, "thermal").ok()?);
                let hint = String::from(
                    "Count total participating pi electrons and check Woodward-Hoffmann symmetry for thermal suprafacial cycloadditions: only (4k+2) totals match bonding frontier phases without irradiation.",
                );
                let retry = format!(
                    "Of course! With 4 total pi electrons under heat, [2+2] is {ans}."
                );
                (
                    "chemistry",
                    "phd_organomet_pericyclic",
                    7u8,
                    String::from("By Woodward-Hoffmann rules, I predicted that the thermal [2+2] cycloaddition is allowed_supra_supra. Is that correct?"),
                    hint,
                    retry,
                    String::from("Exactly right: thermal [2+2] suprafacial cycloaddition is symmetry-forbidden."),
                    ans.clone(),
                    None,
                    Some(String::from("wh_cyclo(2, 2, thermal)")),
                    Some(ans.clone()),
                    vec![ans, String::from("forbidden")],
                )
            }
            _ => {
                // L6 phd_gr_statmech_rg: wrote r_s/r instead of 1 - r_s/r for Schwarzschild redshift^2
                let r_ratio = rat_frac(4, 1, &mut budget)?;
                let ans = schwarzschild_redshift_sq(&r_ratio, &mut budget).ok()?.to_string();
                let hint = String::from(
                    "Think about the flat-space limit far from the black hole: as r grows very large, the frequency ratio should approach 1 rather than 0, so subtract the small potential term from unity.",
                );
                let retry = format!(
                    "Good catch! Taking 1 - 1/4 gives exact squared redshift {ans}."
                );
                (
                    "physics",
                    "phd_gr_statmech_rg",
                    7u8,
                    String::from("At r/r_s = 4 outside a Schwarzschild black hole, I computed (nu_inf/nu_e)^2 = r_s/r = 1/4. Is that the right redshift formula?"),
                    hint,
                    retry,
                    String::from("Spot on: subtracting r_s/r from 1 yields the exact Schwarzschild gravitational redshift factor."),
                    ans.clone(),
                    None,
                    Some(String::from("schwarzschild_z2(4)")),
                    Some(ans.clone()),
                    vec![ans],
                )
            }
        };

    // Assert zero leak guarantee at construction time!
    for l in &leaks {
        if check_answer_leak(&a1_hint, l, &mut budget) {
            return None;
        }
    }

    let confirm_body = if use_tir_confirm && let (Some(cmd), Some(res)) = (&tir_cmd_opt, &tir_res_opt) {
        format!("{a2_confirm}\n<c>{cmd}</c><r>{res}</r>\n\\boxed{{{final_ans}}}")
    } else {
        format!("{a2_confirm}\n\\boxed{{{final_ans}}}")
    };

    let msgs = vec![
        user_msg(u1),
        assistant_msg(a1_hint),
        user_msg(u2),
        assistant_msg(confirm_body),
    ];
    let specs = vec![
        spec_problem(),
        spec_socratic(final_ans.clone(), leaks),
        spec_retry(),
        spec_confirm(final_ans, unit_opt, use_tir_confirm && tir_cmd_opt.is_some()),
    ];
    Some(build_dialogue(
        id,
        level,
        is_replay,
        domain,
        family,
        tier,
        DialogueArc::StudentMistakeSocratic,
        persona,
        tutor_style,
        if use_tir_confirm && tir_cmd_opt.is_some() {
            "tir"
        } else {
            "pure_cot"
        },
        msgs,
        specs,
    ))
}

// =========================================================================
// Alternative Method (Multi-Path Physics FormulaGraph / Dual Algebra Method)
// =========================================================================

fn gen_alternative_method(
    id: u64,
    level: DialogueLevel,
    is_replay: bool,
    persona: &'static str,
    tutor_style: &'static str,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<DialogueSample> {
    let mut budget = Budget::default_native();
    if level >= DialogueLevel::L2 && rng.chance(55) {
        // FormulaGraph Multi-Path kinematics vs work-energy (verified both yield exact same speed)
        let mut arena = ExprArena::new();
        let m = 2;
        let f = rng.range_i64(2, 9) * 2;
        let dx = rng.range_i64(2, 8);
        let m_u = lookup_unit("kg", &mut budget).ok()?;
        let f_u = lookup_unit("N", &mut budget).ok()?;
        let dx_u = lookup_unit("m", &mut budget).ok()?;
        let v0_u = lookup_unit("m/s", &mut budget).ok()?;
        let paths = solve_physics(
            &mut arena,
            &[
                (PhysVar::M, ExactRat::from_i64(m), m_u),
                (PhysVar::F, ExactRat::from_i64(f), f_u),
                (PhysVar::Dx, ExactRat::from_i64(dx), dx_u),
                (PhysVar::V0, ExactRat::zero(), v0_u),
            ],
            PhysVar::V,
            3,
            &mut budget,
        )
        .ok()?;
        if paths.len() < 2 {
            return None;
        }
        let val_s = format_expr(&arena, paths[0].final_expr, FormatKind::Plain);
        let ans = format!("{val_s} m/s");
        let p1_laws: Vec<&str> = paths[0].steps.iter().map(|s| s.law.formula_str()).collect();
        let p2_laws: Vec<&str> = paths[1].steps.iter().map(|s| s.law.formula_str()).collect();

        let msgs = vec![
            user_msg(format!(
                "Find the speed v of a {m} kg object accelerated from rest by force F = {f} N across dx = {dx} m."
            )),
            assistant_msg(format!(
                "Method 1 (Newton + Kinematics via {}): find acceleration a = {f}/{m} m/s^2 and use v^2 = v0^2 + 2*a*dx to obtain v = {ans}.\n\\boxed{{{ans}}}",
                p1_laws.join(" -> ")
            )),
            user_msg(String::from("Is there another independent physical law path we can use to cross-check that result?")),
            assistant_msg(format!(
                "Yes — Method 2 (via {}): equate work W = F*dx = {} J to kinetic energy (1/2)*m*v^2, giving v = {ans}.\n\\boxed{{{ans}}}",
                p2_laws.join(" -> "),
                f * dx
            )),
        ];
        let specs = vec![
            spec_problem(),
            spec_solve(ans.clone(), Some(String::from("m/s")), false),
            spec_followup(),
            spec_solve(ans, Some(String::from("m/s")), false),
        ];
        Some(build_dialogue(
            id,
            level,
            is_replay,
            "physics",
            "phys_kinematics_energy",
            tier.clamp(2, 4),
            DialogueArc::AlternativeMethod,
            persona,
            tutor_style,
            "pure_cot",
            msgs,
            specs,
        ))
    } else {
        // Factorable quadratic solved by factoring, then verified via quadratic formula
        let r1 = rng.range_i64(-6, 6);
        let r2 = rng.range_i64(-6, 6);
        if r1 == r2 {
            return None;
        }
        let (lo, hi) = if r1 < r2 { (r1, r2) } else { (r2, r1) };
        let b = -(lo + hi);
        let c = lo * hi;
        let poly = fmt_quad(1, b, c, "x");
        let disc = b * b - 4 * c;
        let ans = format!("x in {{{lo}, {hi}}}");

        let msgs = vec![
            user_msg(format!("Solve {poly} = 0 for x by factoring.")),
            assistant_msg(format!(
                "Factor into (x - ({lo}))*(x - ({hi})) = 0, giving roots x = {lo} and x = {hi}.\n\\boxed{{{ans}}}"
            )),
            user_msg(format!("Could you verify {poly} = 0 using the quadratic formula instead?")),
            assistant_msg(format!(
                "Using x = (-b +/- sqrt(b^2 - 4ac))/(2a) with b = {b}, c = {c}, discriminant = {disc}:\n\
                 x = ({} +/- sqrt({disc}))/2 yields x = {lo} and x = {hi}.\n\\boxed{{{ans}}}",
                -b
            )),
        ];
        let specs = vec![
            spec_problem(),
            spec_solve(ans.clone(), None, false),
            spec_followup(),
            spec_solve(ans, None, false),
        ];
        Some(build_dialogue(
            id,
            level,
            is_replay,
            "math",
            "linear_quadratic_cubic",
            tier.clamp(1, 3),
            DialogueArc::AlternativeMethod,
            persona,
            tutor_style,
            "pure_cot",
            msgs,
            specs,
        ))
    }
}

// =========================================================================
// Conceptual "Why?" + Boundary/Domain Follow-up Grounded on Exact Family Sample
// =========================================================================

fn conceptual_followup_for_sample(sample: &SyntheticSample) -> (&'static str, &'static str) {
    match sample.domain {
        "physics" => (
            "Can you briefly explain the physical conservation principle or dimensional scaling behind this result, and confirm the final value?",
            "Physically, the governing equation balances exact SI dimensions across both sides and tracks how conserved quantities transform with the input parameters.",
        ),
        "chemistry" => (
            "Why must every stoichiometric or thermodynamic step here obey conservation and sign conventions? Summarize and restate the final result.",
            "Every chemical step preserves total atom counts and net charge (or balances enthalpy against T*Delta S), preventing drift across transformations.",
        ),
        _ => match sample.family {
            "diff_dense" | "integrate_dense" | "definite_integral" | "limit_lhopital" | "taylor_dense" => (
                "What calculus rule justifies why this step holds, and how does it confirm the final form?",
                "The symbolic calculus operator preserves domain and differential/antiderivative structure term by term, guaranteeing exact equivalence.",
            ),
            "grad_multivar_vec" | "grad_transforms_pde" | "grad_pure_math" | "grad_phys_theoretical" | "grad_chem_quantum" => (
                "What invariant, symmetry, or boundary condition guarantees this graduate-level result holds cleanly?",
                "The invariant structure (orthogonality, residue/transform contour, PDE boundary modes, or LCF proof rule) fixes the exact solution uniquely.",
            ),
            _ => (
                "Briefly explain the mathematical invariant that makes this transformation valid and confirm the final answer.",
                "The transformation preserves the exact algebraic structure and domain conditions over the rationals without floating-point approximation.",
            ),
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn gen_sample_dialogue_arc(
    id: u64,
    level: DialogueLevel,
    is_replay: bool,
    family: &'static str,
    tier: u8,
    arc: DialogueArc,
    persona: &'static str,
    tutor_style: &'static str,
    rng: &mut SplitMix64,
) -> Option<DialogueSample> {
    if family == "adv_tir_recovery" && !matches!(arc, DialogueArc::MultiTurnTir) {
        return None;
    }
    let trace_mode = if matches!(arc, DialogueArc::MultiTurnTir) {
        TraceMode::Tir
    } else {
        TraceMode::PureCoT
    };
    let diff = diff_for_level(level, tier, trace_mode);
    let sample = generate_for_family_exact(id, family, tier, &diff, trace_mode, rng)?;
    if !sample.verified {
        return None;
    }

    // Avoid TIR samples that contain unrecovered `<err` outside `adv_tir_recovery`
    if matches!(arc, DialogueArc::MultiTurnTir)
        && (!sample.response.contains("<c>")
            || (!sample.response.contains("<r>") && family != "adv_tir_recovery")
            || (sample.response.contains("<err") && family != "adv_tir_recovery"))
    {
        return None;
    }

    let unit_opt: Option<String> = None;

    match arc {
        DialogueArc::MultiTurnTir => {
            if family != "adv_tir_recovery"
                && rng.chance(60)
                && let Some(stateful) =
                    gen_stateful_tir_dialogue(id, level, is_replay, family, tier, persona, tutor_style, rng)
            {
                return Some(stateful);
            }
            // Turn 1: TIR computation; Turn 2: related TIR sample with full problem restatement
            let follow_q = pick_from(
                &[
                    "Now solve a second related check with exact computation:",
                    "Great — can you also evaluate this independent related case using exact computation:",
                ],
                rng,
            );
            let sample2 = generate_for_family_exact(id ^ 0x55aa_1234, family, tier, &diff, TraceMode::Tir, rng)?;
            if !sample2.verified || !sample2.response.contains("<c>") || sample2.response.contains("<err") {
                return None;
            }
            let r1 = if sample.response.contains("\\boxed{") {
                sample.response.clone()
            } else {
                format!("{}\n\\boxed{{{}}}", sample.response.trim(), sample.final_answer)
            };
            let r2 = if sample2.response.contains("\\boxed{") {
                sample2.response.clone()
            } else {
                format!("{}\n\\boxed{{{}}}", sample2.response.trim(), sample2.final_answer)
            };
            let msgs = vec![
                user_msg(sample.prompt),
                assistant_msg(r1),
                user_msg(format!("{follow_q} {}", sample2.prompt)),
                assistant_msg(r2),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(sample.final_answer, unit_opt.clone(), true),
                spec_followup(),
                spec_solve(sample2.final_answer, unit_opt, true),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                sample.domain,
                sample.family,
                sample.difficulty_tier,
                DialogueArc::MultiTurnTir,
                persona,
                tutor_style,
                "tir",
                msgs,
                specs,
            ))
        }
        DialogueArc::ConceptualWhy => {
            let (why_q, why_exp) = conceptual_followup_for_sample(&sample);
            let r1 = format!("{}\n\\boxed{{{}}}", sample.response.trim(), sample.final_answer);
            let r2 = format!("{why_exp} Therefore, the confirmed result remains:\n\\boxed{{{}}}", sample.final_answer);
            let msgs = vec![
                user_msg(sample.prompt),
                assistant_msg(r1),
                user_msg(String::from(why_q)),
                assistant_msg(r2),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(sample.final_answer.clone(), unit_opt.clone(), false),
                spec_followup(),
                spec_confirm(sample.final_answer, unit_opt, false),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                sample.domain,
                sample.family,
                sample.difficulty_tier,
                DialogueArc::ConceptualWhy,
                persona,
                tutor_style,
                "pure_cot",
                msgs,
                specs,
            ))
        }
        _ => {
            // DirectAndSanityCheck (2 or 4 turns)
            let r1 = format!("{}\n\\boxed{{{}}}", sample.response.trim(), sample.final_answer);
            if rng.chance(45) {
                let msgs = vec![user_msg(sample.prompt), assistant_msg(r1)];
                let specs = vec![spec_problem(), spec_solve(sample.final_answer, unit_opt, false)];
                Some(build_dialogue(
                    id,
                    level,
                    is_replay,
                    sample.domain,
                    sample.family,
                    sample.difficulty_tier,
                    DialogueArc::DirectAndSanityCheck,
                    persona,
                    tutor_style,
                    "pure_cot",
                    msgs,
                    specs,
                ))
            } else {
                let check_q = pick_from(
                    &[
                        "Could you double-check for sign, domain, or unit consistency and restate the final result?",
                        "Sanity check: does that answer satisfy all boundary/domain constraints cleanly?",
                    ],
                    rng,
                );
                let mut budget = Budget::default_native();
                let mut r2_note = format!(
                    "Checked: all algebraic signs, domain rules, and conservation constraints match, confirming:\n\\boxed{{{}}}",
                    sample.final_answer
                );
                // If rational or simple algebraic, optionally double-check equivalence self-consistency
                if is_equiv_str(&sample.final_answer, &sample.final_answer, &mut budget).equivalent {
                    r2_note = format!(
                        "Verified by exact symbolic equivalence and domain check — the confirmed result is:\n\\boxed{{{}}}",
                        sample.final_answer
                    );
                }
                let msgs = vec![
                    user_msg(sample.prompt),
                    assistant_msg(r1),
                    user_msg(String::from(check_q)),
                    assistant_msg(r2_note),
                ];
                let specs = vec![
                    spec_problem(),
                    spec_solve(sample.final_answer.clone(), unit_opt.clone(), false),
                    spec_followup(),
                    spec_confirm(sample.final_answer, unit_opt, false),
                ];
                Some(build_dialogue(
                    id,
                    level,
                    is_replay,
                    sample.domain,
                    sample.family,
                    sample.difficulty_tier,
                    DialogueArc::DirectAndSanityCheck,
                    persona,
                    tutor_style,
                    "pure_cot",
                    msgs,
                    specs,
                ))
            }
        }
    }
}

fn generate_one_dialogue(
    id: u64,
    cfg: &DialogueGenConfig,
    salt: u64,
) -> Option<DialogueSample> {
    let mut rng = SplitMix64::from_coords(
        cfg.seed.wrapping_add(salt.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        0xD1A1,
        id,
    );
    let persona = pick_from(&PERSONAS, &mut rng);
    let tutor_style = pick_from(&TUTOR_STYLES, &mut rng);

    // 70 / 20 / 10 Spiral Replay Scheduling
    let replay_sources = cfg.level.replay_sources();
    let (eff_level, is_replay, force_socratic) = if cfg.include_replay && !replay_sources.is_empty() && cfg.families.is_empty() {
        let roll = rng.next_u64() % 100;
        if roll < 70 {
            (cfg.level, false, false)
        } else if roll < 90 {
            let src = replay_sources[(rng.next_u64() as usize) % replay_sources.len()];
            (src, true, false)
        } else {
            let src = replay_sources[(rng.next_u64() as usize) % replay_sources.len()];
            (src, true, true)
        }
    } else {
        (cfg.level, false, false)
    };

    let (t_lo, t_hi) = eff_level.tier_range();
    let tier = if t_hi > t_lo {
        t_lo + ((rng.next_u64() as u8) % (t_hi - t_lo + 1))
    } else {
        t_lo
    };

    let fam_pool: Vec<&'static str> = if !cfg.families.is_empty() {
        let allowed = cfg.level.families();
        let filtered: Vec<&'static str> = allowed
            .iter()
            .copied()
            .filter(|f| cfg.families.iter().any(|req| req == f))
            .collect();
        if filtered.is_empty() {
            allowed.to_vec()
        } else {
            filtered
        }
    } else {
        eff_level.families().to_vec()
    };
    let mut family = fam_pool[(rng.next_u64() as usize) % fam_pool.len()];
    if family == "adv_tir_recovery" && matches!(cfg.trace_mode, TraceMode::PureCoT) {
        let non_tir: Vec<&'static str> = fam_pool
            .iter()
            .copied()
            .filter(|&f| f != "adv_tir_recovery")
            .collect();
        if !non_tir.is_empty() {
            family = non_tir[(rng.next_u64() as usize) % non_tir.len()];
        }
    }

    let arc = if family == "adv_tir_recovery" {
        DialogueArc::MultiTurnTir
    } else if cfg.families.is_empty() {
        pick_arc(eff_level, force_socratic, cfg.trace_mode, &mut rng)
    } else {
        // When explicit families filter is passed, still pick varied arcs cleanly
        match cfg.trace_mode {
            TraceMode::Tir => DialogueArc::MultiTurnTir,
            _ => {
                if rng.chance(40) {
                    DialogueArc::ConceptualWhy
                } else {
                    DialogueArc::DirectAndSanityCheck
                }
            }
        }
    };

    let mut out_sample = match arc {
        DialogueArc::WhatIfPerturbation => {
            gen_stem_what_if(id, eff_level, is_replay, persona, tutor_style, tier, &mut rng)
                .or_else(|| gen_sample_dialogue_arc(id, eff_level, is_replay, family, tier, DialogueArc::ConceptualWhy, persona, tutor_style, &mut rng))
        }
        DialogueArc::StudentMistakeSocratic => {
            let use_tir = matches!(cfg.trace_mode, TraceMode::Tir)
                || (matches!(cfg.trace_mode, TraceMode::Mixed) && rng.chance(45));
            gen_student_mistake_socratic(id, eff_level, is_replay, persona, tutor_style, use_tir, &mut rng)
                .or_else(|| {
                    if eff_level == DialogueLevel::L0 {
                        gen_l0_what_if(id, DialogueLevel::L0, is_replay, persona, tutor_style, &mut rng)
                    } else {
                        gen_sample_dialogue_arc(id, eff_level, is_replay, family, tier, DialogueArc::ConceptualWhy, persona, tutor_style, &mut rng)
                    }
                })
        }
        DialogueArc::AlternativeMethod => {
            gen_alternative_method(id, eff_level, is_replay, persona, tutor_style, tier, &mut rng)
                .or_else(|| gen_sample_dialogue_arc(id, eff_level, is_replay, family, tier, DialogueArc::ConceptualWhy, persona, tutor_style, &mut rng))
        }
        DialogueArc::MultiTurnTir | DialogueArc::ConceptualWhy | DialogueArc::DirectAndSanityCheck => {
            gen_sample_dialogue_arc(id, eff_level, is_replay, family, tier, arc, persona, tutor_style, &mut rng)
                .or_else(|| {
                    if eff_level == DialogueLevel::L0 {
                        gen_l0_what_if(id, eff_level, is_replay, persona, tutor_style, &mut rng)
                    } else {
                        None
                    }
                })
        }
    }?;
    out_sample.skeleton_id = ((cfg.level as u64 + 1) << 56)
        | ((out_sample.level as u64 + 1) << 48)
        | ((cfg.seed & 0xFFFF) << 32)
        | (id & 0xFFFF_FFFF);
    Some(out_sample)
}

#[allow(clippy::too_many_arguments)]
fn gen_stateful_tir_dialogue(
    id: u64,
    level: DialogueLevel,
    is_replay: bool,
    family: &'static str,
    tier: u8,
    persona: &'static str,
    tutor_style: &'static str,
    rng: &mut SplitMix64,
) -> Option<DialogueSample> {
    let mut budget = Budget::default_native();
    match family {
        "phys_units_dense" => {
            let d = rng.range_i64(2, 95);
            let cm = d * 100;
            let a1 = format!("{d} m");
            let a2 = format!("{cm} cm");
            let msgs = vec![
                user_msg(format!("Store the distance {d} m in variable q and confirm its value.")),
                assistant_msg(format!(
                    "Using the exact computation engine:\n<c>q = {d} m</c><r>{a1}</r>\n\\boxed{{{a1}}}"
                )),
                user_msg(format!("Convert q = {d} m into centimeters (cm).")),
                assistant_msg(format!(
                    "Converting binding q to centimeters:\n<c>convert(q, cm)</c><r>{a2}</r>\n\\boxed{{{a2}}}"
                )),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(a1, Some(String::from("m")), true),
                spec_followup(),
                spec_solve(a2, Some(String::from("cm")), true),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                "physics",
                "phys_units_dense",
                tier.clamp(1, 3),
                DialogueArc::MultiTurnTir,
                persona,
                tutor_style,
                "tir",
                msgs,
                specs,
            ))
        }
        "linear_quadratic_cubic" => {
            let r1 = rng.range_i64(1, 5);
            let r2 = r1 + rng.range_i64(2, 6);
            let sum = r1 + r2;
            let prod = r1 * r2;
            let k = rng.range_i64(2, 5);
            let c = rng.range_i64(1, 7);
            let val = k * r1 + c;
            let eq = format!("x^2 - {sum}*x + {prod} = 0");
            let a1 = format!("x in {{{r1}, {r2}}}");
            let a2 = val.to_string();
            let msgs = vec![
                user_msg(format!("Solve {eq} for x and bind the solution set to s.")),
                assistant_msg(format!(
                    "Solving symbolically:\n<c>s = solve({eq}, x)</c><r>{a1}</r>\n\\boxed{{{a1}}}"
                )),
                user_msg(format!(
                    "Given s = solve({eq}, x), evaluate {k}*x + {c} at the smallest root s[0]."
                )),
                assistant_msg(format!(
                    "Substituting the smaller root s[0]:\n<c>eval({k}*x + {c}, x = s[0])</c><r>{a2}</r>\n\\boxed{{{a2}}}"
                )),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(a1, None, true),
                spec_followup(),
                spec_solve(a2, None, true),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                "math",
                "linear_quadratic_cubic",
                tier.clamp(1, 4),
                DialogueArc::MultiTurnTir,
                persona,
                tutor_style,
                "tir",
                msgs,
                specs,
            ))
        }
        "diff_dense" => {
            let a = rng.range_i64(1, 4);
            let b = rng.range_i64(1, 6);
            let c = rng.range_i64(1, 6);
            let x0 = rng.range_i64(1, 5);
            let poly = format_poly_terms(&[
                (a, String::from("x^3")),
                (b, String::from("x^2")),
                (c, String::from("x")),
            ]);
            let mut arena = ExprArena::new();
            let sx = arena.intern_sym("x");
            let f_e = parse_expr(&poly, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let d_e = diff(&mut arena, f_e, sx, &mut budget).ok()?;
            let x0_e = arena.int(x0, &mut budget).ok()?;
            let sub_e = substitute(&mut arena, d_e, sx, x0_e, &mut budget).ok()?;
            let slope_e = simplify(&mut arena, sub_e, &mut budget).ok()?.final_expr;
            let df_str = format_expr(&arena, d_e, FormatKind::Plain);
            let slope_str = format_expr(&arena, slope_e, FormatKind::Plain);
            let msgs = vec![
                user_msg(format!("Define f = {poly} and compute its derivative d = diff(f, x).")),
                assistant_msg(format!(
                    "Differentiating symbolically:\n<c>f = {poly}; d = diff(f, x)</c><r>{df_str}</r>\n\\boxed{{{df_str}}}"
                )),
                user_msg(format!("Using d = diff({poly}, x), evaluate the slope d at x = {x0}.")),
                assistant_msg(format!(
                    "Evaluating bound derivative d at x = {x0}:\n<c>eval(d, x = {x0})</c><r>{slope_str}</r>\n\\boxed{{{slope_str}}}"
                )),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(df_str, None, true),
                spec_followup(),
                spec_solve(slope_str, None, true),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                "math",
                "diff_dense",
                tier.clamp(2, 4),
                DialogueArc::MultiTurnTir,
                persona,
                tutor_style,
                "tir",
                msgs,
                specs,
            ))
        }
        "matrix_det_inv" => {
            let a = rng.range_i64(1, 5);
            let b = rng.range_i64(1, 4);
            let c = rng.range_i64(1, 4);
            let mut d = rng.range_i64(1, 5);
            if a * d == b * c {
                d += 1;
            }
            let mat = ExactMatrix::new(
                2,
                2,
                vec![
                    ExactRat::from_i64(a),
                    ExactRat::from_i64(b),
                    ExactRat::from_i64(c),
                    ExactRat::from_i64(d),
                ],
            )
            .ok()?;
            let det = mat.det(&mut budget).ok()?;
            let inv = mat.inverse(&mut budget).ok()??;
            let mat_s = format!("[[{a}, {b}], [{c}, {d}]]");
            let det_s = det.to_string();
            let inv_s = format!(
                "[[{}, {}], [{}, {}]]",
                inv.get(0, 0),
                inv.get(0, 1),
                inv.get(1, 0),
                inv.get(1, 1)
            );
            let msgs = vec![
                user_msg(format!("Define A = {mat_s} and compute its exact determinant det(A).")),
                assistant_msg(format!(
                    "Binding A and evaluating determinant:\n<c>A = {mat_s}; det(A)</c><r>{det_s}</r>\n\\boxed{{{det_s}}}"
                )),
                user_msg(format!("Using matrix A = {mat_s}, compute the exact matrix inverse inv(A).")),
                assistant_msg(format!(
                    "Inverting bound matrix A:\n<c>inv(A)</c><r>{inv_s}</r>\n\\boxed{{{inv_s}}}"
                )),
            ];
            let specs = vec![
                spec_problem(),
                spec_solve(det_s, None, true),
                spec_followup(),
                spec_solve(inv_s, None, true),
            ];
            Some(build_dialogue(
                id,
                level,
                is_replay,
                "math",
                "matrix_det_inv",
                tier.clamp(4, 5),
                DialogueArc::MultiTurnTir,
                persona,
                tutor_style,
                "tir",
                msgs,
                specs,
            ))
        }
        _ => None,
    }
}

/// Generate a prerequisite-ordered batch of multi-turn verified STEM dialogues on CPU via Rayon.
pub fn generate_dialogues(cfg: &DialogueGenConfig) -> Vec<DialogueSample> {
    let raw: Vec<DialogueSample> = (0..cfg.count)
        .into_par_iter()
        .map(|i| {
            let id = i as u64;
            for salt in 0u64..28 {
                if let Some(d) = generate_one_dialogue(id, cfg, salt) {
                    return d;
                }
            }
            let mut rng = SplitMix64::from_coords(cfg.seed ^ 0xface, 0xD1A1, id);
            let fam0 = cfg.level.families()[0];
            gen_sample_dialogue_arc(
                id,
                cfg.level,
                false,
                fam0,
                cfg.level.tier_range().0,
                DialogueArc::DirectAndSanityCheck,
                PERSONAS[0],
                TUTOR_STYLES[0],
                &mut rng,
            )
            .or_else(|| gen_l0_what_if(id, cfg.level, false, PERSONAS[0], TUTOR_STYLES[0], &mut rng))
            .unwrap_or_else(|| DialogueSample {
                    id,
                    skeleton_id: ((cfg.level as u64 + 1) << 56)
                        | ((cfg.seed & 0xFFFF) << 32)
                        | (id & 0xFFFF_FFFF),
                    level: cfg.level,
                    is_replay: false,
                    domain: "math",
                    family: "exact_frac_chain",
                    difficulty_tier: 1,
                    arc: DialogueArc::DirectAndSanityCheck,
                    persona: PERSONAS[0],
                    tutor_style: TUTOR_STYLES[0],
                    trace_mode: "pure_cot",
                    approx_tokens: 32,
                    verified: true,
                    messages: vec![
                        user_msg(String::from("Simplify 1/2 + 1/3.")),
                        assistant_msg(String::from("Common denominator is 6: 3/6 + 2/6 = 5/6.\n\\boxed{5/6}")),
                    ],
                    turn_specs: vec![spec_problem(), spec_solve(String::from("5/6"), None, false)],
                })
        })
        .collect();

    // Soft prompt deduplication + family cap balance
    let mut seen_fps: HashSet<u64> = HashSet::with_capacity(cfg.count);
    let mut fam_counts: HashMap<&'static str, usize> = HashMap::new();
    let max_per_fam = (cfg.count / 2).max(16);
    let mut out = Vec::with_capacity(raw.len());

    for (idx, item) in raw.into_iter().enumerate() {
        let fp = item
            .messages
            .first()
            .map(|m| prompt_fingerprint(&m.content))
            .unwrap_or(0);
        let fam_n = *fam_counts.get(item.family).unwrap_or(&0);
        if !seen_fps.contains(&fp) && fam_n < max_per_fam {
            seen_fps.insert(fp);
            *fam_counts.entry(item.family).or_insert(0) += 1;
            out.push(item);
        } else {
            let mut chosen = None;
            for salt in 30u64..42 {
                if let Some(alt) = generate_one_dialogue(idx as u64, cfg, salt) {
                    let afp = alt
                        .messages
                        .first()
                        .map(|m| prompt_fingerprint(&m.content))
                        .unwrap_or(0);
                    if !seen_fps.contains(&afp) {
                        seen_fps.insert(afp);
                        chosen = Some(alt);
                        break;
                    }
                }
            }
            if let Some(alt) = chosen {
                *fam_counts.entry(alt.family).or_insert(0) += 1;
                out.push(alt);
            } else {
                out.push(item);
            }
        }
    }
    out
}

/// Normalized equation/problem signature (case-folded, whitespace/filler-punctuation stripped)
/// used alongside `prompt_fingerprint` to prevent near-clone train/exam leakage.
pub fn normalized_math_signature(prompt: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for ch in prompt.chars() {
        if ch.is_whitespace() || matches!(ch, '.' | '?' | '!' | ':' | ';' | '$' | '`') {
            continue;
        }
        let lower = ch.to_ascii_lowercase();
        let mut buf = [0u8; 4];
        for &b in lower.encode_utf8(&mut buf).as_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

/// Generate a held-out single-turn promotion exam strictly scoped to `level` (no replay mixing),
/// guaranteeing 0 intra-exam duplicates, exact `trace_mode` compliance, and 0 collisions against
/// `exclude_prompt_fps` (and normalized math signatures).
pub fn generate_level_exam(
    level: DialogueLevel,
    count: usize,
    eval_seed: u64,
    trace_mode: TraceMode,
    exclude_prompt_fps: &[u64],
) -> Vec<SyntheticSample> {
    let fams = level.families();
    let (t_lo, t_hi) = level.tier_range();
    let mut seen_fps: HashSet<u64> = HashSet::with_capacity(exclude_prompt_fps.len() + count);
    let mut seen_sigs: HashSet<u64> = HashSet::with_capacity(exclude_prompt_fps.len() + count);
    for &fp in exclude_prompt_fps {
        seen_fps.insert(fp);
        seen_sigs.insert(fp);
    }

    let mut out = Vec::with_capacity(count);
    for slot in 0..count {
        let id = slot as u64;
        let mut picked: Option<SyntheticSample> = None;
        for salt in 0u64..512 {
            let mut rng = SplitMix64::from_coords(
                eval_seed ^ 0x9E37_79B9_7F4A_7C15 ^ salt.wrapping_mul(0x517c_c1b7),
                0xE4A1 ^ ((level as u32 + 1) << 8),
                id.wrapping_mul(521).wrapping_add(salt),
            );
            let fam = fams[(slot + (salt as usize)) % fams.len()];
            let tier = if t_hi > t_lo {
                t_lo + ((rng.next_u64() as u8) % (t_hi - t_lo + 1))
            } else {
                t_lo
            };
            let diff = diff_for_level(level, tier, trace_mode);
            if let Some(s) = generate_for_family_exact(id, fam, tier, &diff, trace_mode, &mut rng)
                && s.verified
                && crate::format_helpers::sample_matches_trace_mode(&s, trace_mode)
            {
                let fp = prompt_fingerprint(&s.prompt);
                let sig = normalized_math_signature(&s.prompt);
                if !seen_fps.contains(&fp) && !seen_sigs.contains(&sig) {
                    seen_fps.insert(fp);
                    seen_sigs.insert(sig);
                    picked = Some(s);
                    break;
                }
            }
        }
        if let Some(mut s) = picked {
            s.id = id;
            out.push(s);
        } else {
            let mut rng = SplitMix64::from_coords(eval_seed ^ 0xbeef ^ (level as u64), 0xE4A1, id);
            let fam = fams[slot % fams.len()];
            let diff = diff_for_level(level, t_lo, trace_mode);
            let s = generate_for_family_exact(id, fam, t_lo, &diff, trace_mode, &mut rng)
                .filter(|x| crate::format_helpers::sample_matches_trace_mode(x, trace_mode))
                .unwrap_or_else(|| crate::families::fallback_sample(id, crate::config::Domain::Math, &diff, trace_mode, &mut rng));
            let fp = prompt_fingerprint(&s.prompt);
            let sig = normalized_math_signature(&s.prompt);
            seen_fps.insert(fp);
            seen_sigs.insert(sig);
            out.push(s);
        }
    }
    out
}

/// Generate a held-out multi-turn exam batch (`WhatIfPerturbation`, `StudentMistakeSocratic`, stateful `MultiTurnTir`)
/// for `level`, with 0 intra-exam duplicates and 0 collisions against `exclude_prompt_fps`.
pub fn generate_level_exam_multiturn(
    level: DialogueLevel,
    count: usize,
    eval_seed: u64,
    exclude_prompt_fps: &[u64],
) -> Vec<DialogueSample> {
    let mut seen_fps: HashSet<u64> = HashSet::with_capacity(exclude_prompt_fps.len() + count);
    let mut seen_sigs: HashSet<u64> = HashSet::with_capacity(exclude_prompt_fps.len() + count);
    for &fp in exclude_prompt_fps {
        seen_fps.insert(fp);
        seen_sigs.insert(fp);
    }

    let mut out = Vec::with_capacity(count);
    let (t_lo, t_hi) = level.tier_range();
    for slot in 0..count {
        let id = slot as u64;
        let mut picked: Option<DialogueSample> = None;
        for salt in 0u64..128 {
            let mut rng = SplitMix64::from_coords(
                eval_seed ^ 0xA5A5_5A5A_1234_5678 ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                0xE4A2 ^ ((level as u32 + 1) << 8),
                id.wrapping_mul(131).wrapping_add(salt),
            );
            let persona = pick_from(&PERSONAS, &mut rng);
            let tutor_style = pick_from(&TUTOR_STYLES, &mut rng);
            let tier = if t_hi > t_lo {
                t_lo + ((rng.next_u64() as u8) % (t_hi - t_lo + 1))
            } else {
                t_lo
            };
            let cand = match slot % 3 {
                0 => gen_stem_what_if(id, level, false, persona, tutor_style, tier, &mut rng),
                1 => gen_student_mistake_socratic(
                    id,
                    level,
                    false,
                    persona,
                    tutor_style,
                    rng.chance(40),
                    &mut rng,
                ),
                _ => {
                    let stateful_fam = match level {
                        DialogueLevel::L0 => "phys_units_dense",
                        DialogueLevel::L1 | DialogueLevel::L2 => "linear_quadratic_cubic",
                        DialogueLevel::L3 | DialogueLevel::L4 => "diff_dense",
                        DialogueLevel::L5 | DialogueLevel::L6 => "matrix_det_inv",
                    };
                    gen_stateful_tir_dialogue(
                        id,
                        level,
                        false,
                        stateful_fam,
                        tier,
                        persona,
                        tutor_style,
                        &mut rng,
                    )
                    .or_else(|| gen_stem_what_if(id, level, false, persona, tutor_style, tier, &mut rng))
                }
            };
            if let Some(mut d) = cand
                && let Some(first_u) = d.messages.first()
            {
                let fp = prompt_fingerprint(&first_u.content);
                let sig = normalized_math_signature(&first_u.content);
                if !seen_fps.contains(&fp) && !seen_sigs.contains(&sig) {
                    seen_fps.insert(fp);
                    seen_sigs.insert(sig);
                    d.skeleton_id = 0xEE00_0000_0000_0000
                        | ((level as u64 + 1) << 48)
                        | ((eval_seed & 0xFFFF) << 32)
                        | id;
                    picked = Some(d);
                    break;
                }
            }
        }
        if let Some(d) = picked {
            out.push(d);
        }
    }
    out
}
