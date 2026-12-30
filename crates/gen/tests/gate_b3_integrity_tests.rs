use std::collections::HashSet;

use qedx_core::Budget;
use qedx_gen::config::{DifficultyVec, TraceMode};
use qedx_gen::families::generate_for_family_exact;
use qedx_gen::rng::SplitMix64;
use qedx_gen::{
    DialogueArc, DialogueGenConfig, DialogueLevel, generate_dialogues, generate_drill,
    generate_level_exam, generate_level_exam_multiturn, normalized_math_signature,
    prompt_fingerprint,
};
use qedx_verify::{DialogueTurnInput, TurnCheckSpec, verify_dialogue};

fn verify_dialogue_item(d: &qedx_gen::DialogueSample) {
    let mut budget = Budget::default_native();
    let turns: Vec<DialogueTurnInput<'_>> = d
        .messages
        .iter()
        .map(|m| DialogueTurnInput {
            role: m.role,
            content: &m.content,
        })
        .collect();
    let leak_refs: Vec<Vec<&str>> = d
        .turn_specs
        .iter()
        .map(|sp| sp.forbidden_leaks.iter().map(String::as_str).collect())
        .collect();
    let specs: Vec<TurnCheckSpec<'_>> = d
        .turn_specs
        .iter()
        .enumerate()
        .map(|(idx, sp)| TurnCheckSpec {
            role: sp.role,
            kind: sp.kind,
            expected_answer: sp.expected_answer.as_deref(),
            expected_unit: sp.expected_unit.as_deref(),
            require_tir: sp.require_tir,
            forbidden_leaks: &leak_refs[idx],
        })
        .collect();
    let rep = verify_dialogue(&turns, &specs, &mut budget);
    assert!(
        rep.verified,
        "dialogue id={} level={} arc={} fam={} failed verify_dialogue: {}",
        d.id,
        d.level.as_str(),
        d.arc.as_str(),
        d.family,
        rep.to_json()
    );
}

#[test]
fn gate_b3_exam_zero_duplicates_across_1400_items_and_zero_train_collisions() {
    let mut all_train_fps = HashSet::new();
    let mut cum_exclude: Vec<u64> = Vec::new();
    let mut all_skeleton_ids = HashSet::new();
    let mut all_exam_fps = HashSet::new();
    let mut total_exam_items = 0usize;

    for &lvl in &DialogueLevel::ALL {
        let train = generate_dialogues(&DialogueGenConfig {
            level: lvl,
            count: 150,
            seed: 9001 + (lvl as u64),
            trace_mode: TraceMode::Mixed,
            include_replay: true,
            families: Vec::new(),
        });
        assert_eq!(train.len(), 150);

        for d in &train {
            verify_dialogue_item(d);
            assert!(
                all_skeleton_ids.insert(d.skeleton_id),
                "cross-stage skeleton_id collision on {:?} id={}: {}",
                lvl,
                d.id,
                d.skeleton_id
            );
            for m in &d.messages {
                let fp = prompt_fingerprint(&m.content);
                let sig = normalized_math_signature(&m.content);
                all_train_fps.insert(fp);
                all_train_fps.insert(sig);
                cum_exclude.push(fp);
                cum_exclude.push(sig);
            }
        }

        let trace = if lvl == DialogueLevel::L5 {
            TraceMode::Tir
        } else {
            TraceMode::PureCoT
        };
        let exam = generate_level_exam(lvl, 200, 7777 + (lvl as u64), trace, &cum_exclude);
        assert_eq!(exam.len(), 200);
        let mut local_exam_fps = HashSet::new();
        for s in &exam {
            let fp = prompt_fingerprint(&s.prompt);
            let sig = normalized_math_signature(&s.prompt);
            assert!(
                local_exam_fps.insert(fp),
                "intra-exam duplicate prompt on {:?}: {}",
                lvl,
                s.prompt
            );
            assert!(
                all_exam_fps.insert(fp),
                "cross-exam duplicate prompt on {:?}: {}",
                lvl,
                s.prompt
            );
            assert!(
                !all_train_fps.contains(&fp) && !all_train_fps.contains(&sig),
                "train-to-exam collision on {:?}: {}",
                lvl,
                s.prompt
            );
            cum_exclude.push(fp);
            cum_exclude.push(sig);
            total_exam_items += 1;
        }
    }
    assert_eq!(total_exam_items, 1400);
}

#[test]
fn gate_b3_socratic_no_truncation_l5_l6_arcs_stateful_tir_and_61_families() {
    // 1. Verify zero integer truncation in linear_quadratic_cubic Socratic dialogues
    let l1_dialogues = generate_dialogues(&DialogueGenConfig {
        level: DialogueLevel::L1,
        count: 300,
        seed: 5150,
        trace_mode: TraceMode::PureCoT,
        include_replay: false,
        families: Vec::new(),
    });
    for d in &l1_dialogues {
        if d.arc == DialogueArc::StudentMistakeSocratic && d.family == "linear_quadratic_cubic" {
            let p = &d.messages[0].content;
            if let Some(after_solving) = p.split("When solving ").nth(1)
                && let Some((eq_s, rest)) = after_solving.split_once(',')
                && let Some((lhs, rhs_s)) = eq_s.split_once('=')
                && let Some((a_s, b_s)) = lhs.trim().split_once("*x + ")
                && let Some(wrong_s) = rest.split("x = ").nth(1).and_then(|s| s.split('.').next())
            {
                let a: i64 = a_s.trim().parse().unwrap();
                let b: i64 = b_s.trim().parse().unwrap();
                let rhs: i64 = rhs_s.trim().parse().unwrap();
                let wrong: i64 = wrong_s.trim().parse().unwrap();
                assert_eq!(
                    (rhs + b) % a,
                    0,
                    "integer truncation detected in prompt: {p}"
                );
                assert_eq!((rhs + b) / a, wrong, "wrong value mismatch in prompt: {p}");
            }
        }
    }

    // 2. Verify all 61/61 families wired across L0..L6 + cross_unit_phys_calc & adv_tir_recovery work
    let mut wired: HashSet<&str> = HashSet::new();
    for lvl in DialogueLevel::ALL {
        for &f in lvl.families() {
            wired.insert(f);
        }
    }
    assert!(
        wired.len() >= 76,
        "expected >= 76 distinct wired families across L0..L6, got {}",
        wired.len()
    );
    assert!(wired.contains("cross_unit_phys_calc"));
    assert!(wired.contains("adv_tir_recovery"));
    assert!(wired.contains("math_geometry_analytic"));
    assert!(wired.contains("math_prob_stochastic"));
    assert!(wired.contains("phys_rotational_maxwell"));
    assert!(wired.contains("chem_organic_mechanisms"));
    assert!(wired.contains("math_trig_conics"));
    assert!(wired.contains("math_discrete_graph_la"));
    assert!(wired.contains("math_distributions_stats"));
    assert!(wired.contains("phys_circuits_orbit_nuclear"));
    assert!(wired.contains("chem_inorg_electro_stereo"));
    assert!(wired.contains("phd_diffgeom_lie"));
    assert!(wired.contains("phd_func_analysis_ito"));
    assert!(wired.contains("phd_qft_second_quant"));
    assert!(wired.contains("phd_gr_statmech_rg"));
    assert!(wired.contains("phd_organomet_pericyclic"));
    assert!(wired.contains("phd_retrosynth_quantchem"));

    let mut diff_p = DifficultyVec::default();
    for &fam in &["cross_unit_phys_calc", "adv_tir_recovery"] {
        diff_p.include_tir = fam == "adv_tir_recovery";
        let mut rng = SplitMix64::from_coords(42, 0, 0);
        let s = generate_for_family_exact(
            0,
            fam,
            5,
            &diff_p,
            if fam == "adv_tir_recovery" {
                TraceMode::Tir
            } else {
                TraceMode::PureCoT
            },
            &mut rng,
        )
        .unwrap_or_else(|| panic!("failed to generate {fam}"));
        assert!(s.verified, "{fam} not verified");
        assert_eq!(s.family, fam);
    }

    // 3. Preserve tier 6..=8 in generate_drill
    let grad_drill = generate_drill("grad_multivar_vec", 7, 6, 123, &[]);
    assert_eq!(grad_drill.len(), 6);
    for s in &grad_drill {
        assert_eq!(s.difficulty_tier, 7, "expected tier 7 preserved, got {}", s.difficulty_tier);
        assert!(s.verified);
    }

    // 4. L5 & L6 WhatIfPerturbation + Stateful MultiTurnTir + Held-Out Multiturn Exam
    for &lvl in &[DialogueLevel::L5, DialogueLevel::L6] {
        let mt_exam = generate_level_exam_multiturn(lvl, 24, 8888 + (lvl as u64), &[]);
        assert_eq!(mt_exam.len(), 24);
        let mut seen = HashSet::new();
        let mut has_whatif = false;
        let mut has_stateful_tir = false;
        let mut has_socratic = false;
        for d in &mt_exam {
            verify_dialogue_item(d);
            assert!(seen.insert(prompt_fingerprint(&d.messages[0].content)));
            match d.arc {
                DialogueArc::WhatIfPerturbation => has_whatif = true,
                DialogueArc::StudentMistakeSocratic => has_socratic = true,
                DialogueArc::MultiTurnTir => {
                    let body = format!("{}\n{}", d.messages[1].content, d.messages[3].content);
                    if body.contains(" = ") {
                        has_stateful_tir = true;
                    }
                }
                _ => {}
            }
        }
        assert!(has_whatif, "missing WhatIfPerturbation on {:?}", lvl);
        assert!(has_socratic, "missing StudentMistakeSocratic on {:?}", lvl);
        assert!(has_stateful_tir, "missing stateful binding TIR on {:?}", lvl);
    }
}
