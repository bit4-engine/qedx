use std::collections::HashSet;

use qedx_core::Budget;
use qedx_gen::{
    DialogueArc, DialogueGenConfig, DialogueLevel, TraceMode, generate_dialogues,
    generate_level_exam, prompt_fingerprint,
};
use qedx_verify::{DialogueTurnInput, TurnCheckSpec, verify_dialogue};

fn verify_dialogue_sample(d: &qedx_gen::DialogueSample, budget: &mut Budget) {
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

    let rep = verify_dialogue(&turns, &specs, budget);
    assert!(
        rep.verified,
        "dialogue id={} level={} arc={} family={} failed verify_dialogue: {}\nJSON: {}",
        d.id,
        d.level.as_str(),
        d.arc.as_str(),
        d.family,
        rep.to_json(),
        d.to_jsonl()
    );
}

#[test]
fn all_seven_levels_respect_prerequisites_replay_and_verify() {
    let mut budget = Budget::default_native();
    let l0_allowed: HashSet<&str> = DialogueLevel::L0.families().iter().copied().collect();
    let l1_allowed: HashSet<&str> = DialogueLevel::L1.families().iter().copied().collect();

    for &lvl in &DialogueLevel::ALL {
        let batch = generate_dialogues(&DialogueGenConfig {
            level: lvl,
            count: 80,
            seed: 2026 + (lvl as u64),
            trace_mode: TraceMode::Mixed,
            include_replay: true,
            families: Vec::new(),
        });
        assert_eq!(batch.len(), 80);

        let mut replay_count = 0usize;
        let mut arcs_seen = HashSet::new();
        for d in &batch {
            verify_dialogue_sample(d, &mut budget);
            if d.is_replay {
                replay_count += 1;
                assert!(d.level < lvl, "replay item level {:?} must be < {:?}", d.level, lvl);
            } else if lvl == DialogueLevel::L0 {
                assert!(
                    l0_allowed.contains(d.family),
                    "L0 leaked advanced family {}",
                    d.family
                );
            } else if lvl == DialogueLevel::L1 {
                assert!(
                    l1_allowed.contains(d.family),
                    "L1 leaked family {}",
                    d.family
                );
            }
            arcs_seen.insert(d.arc);

            let chatml = d.to_chatml();
            assert!(chatml.contains("<|im_start|>user\n"));
            assert!(chatml.contains("<|im_start|>assistant\n"));
        }

        if lvl == DialogueLevel::L0 {
            assert_eq!(replay_count, 0, "L0 cannot have replay items");
        } else {
            assert!(
                replay_count > 5 && replay_count < 45,
                "expected ~30% spiral replay + socratic mix on {:?}, got {}/80",
                lvl,
                replay_count
            );
        }

        if lvl == DialogueLevel::L4 {
            assert!(arcs_seen.contains(&DialogueArc::StudentMistakeSocratic));
        } else {
            assert!(
                arcs_seen.len() >= 3,
                "expected >= 3 distinct dialogue arcs on {:?}, got {:?}",
                lvl,
                arcs_seen
            );
        }
    }
}

#[test]
fn held_out_level_exam_stays_disjoint_from_training_prompts() {
    for &lvl in &DialogueLevel::ALL {
        let train = generate_dialogues(&DialogueGenConfig {
            level: lvl,
            count: 60,
            seed: 42,
            trace_mode: TraceMode::Mixed,
            include_replay: false,
            families: Vec::new(),
        });
        let train_fps_vec: Vec<u64> = train
            .iter()
            .filter_map(|d| d.messages.first().map(|m| prompt_fingerprint(&m.content)))
            .collect();
        let exam = generate_level_exam(lvl, 40, 42, TraceMode::Mixed, &train_fps_vec);
        assert_eq!(exam.len(), 40);

        let train_fps: HashSet<u64> = train_fps_vec.into_iter().collect();
        let exam_fps: HashSet<u64> = exam.iter().map(|s| prompt_fingerprint(&s.prompt)).collect();
        let overlap = train_fps.intersection(&exam_fps).count();
        assert_eq!(overlap, 0, "exam leaked training prompt on {:?}", lvl);
    }
}
