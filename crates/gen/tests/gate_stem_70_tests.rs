use std::collections::BTreeSet;

use qedx_core::Budget;
use qedx_gen::config::{DifficultyVec, TraceMode};
use qedx_gen::families::generate_for_family_exact;
use qedx_gen::rng::SplitMix64;
use qedx_gen::{DialogueArc, DialogueGenConfig, DialogueLevel, generate_dialogues};
use qedx_verify::{
    DialogueTurnInput, TirExecutor, TurnCheckSpec, score_math_steps_grounded_with_tir,
    verify_dialogue,
};
use qedx_wasm::TirSession;

struct LiveTirAdapter(TirSession);

impl TirExecutor for LiveTirAdapter {
    fn exec_tir(&mut self, cmd: &str) -> String {
        self.0.exec(cmd)
    }
}

const EXPANDED_V2_FAMILIES: [&str; 5] = [
    "math_trig_conics",
    "math_discrete_graph_la",
    "math_distributions_stats",
    "phys_circuits_orbit_nuclear",
    "chem_inorg_electro_stereo",
];

#[test]
fn gate_stem_70_pure_cot_and_tir_live_prm_roundtrip() {
    let mut diff = DifficultyVec::default();
    for &fam in &EXPANDED_V2_FAMILIES {
        diff.include_tir = false;
        let mut cot_ok = 0usize;
        for i in 0..50u64 {
            let mut rng = SplitMix64::from_coords(10101, 0, i);
            if let Some(s) = generate_for_family_exact(i, fam, 4, &diff, TraceMode::PureCoT, &mut rng)
            {
                assert!(s.verified, "{fam} PureCoT id={i} not verified");
                assert_eq!(s.family, fam);
                assert!(!s.response.contains("<c>"), "{fam} PureCoT emitted <c>");
                cot_ok += 1;
            }
        }
        assert!(cot_ok >= 15, "{fam} PureCoT produced only {cot_ok} samples");

        diff.include_tir = true;
        let mut tir_ok = 0usize;
        for i in 0..80u64 {
            let mut rng = SplitMix64::from_coords(20202, 1, i);
            if let Some(s) = generate_for_family_exact(i, fam, 4, &diff, TraceMode::Tir, &mut rng) {
                assert!(s.verified, "{fam} TIR id={i} not verified");
                assert_eq!(s.family, fam);
                assert!(s.response.contains("<c>") && s.response.contains("<r>"));
                assert!(!s.response.contains("<err"));

                let mut session = TirSession::new();
                let mut rest = s.response.as_str();
                while let Some(c_start) = rest.find("<c>") {
                    let after_c = &rest[c_start + 3..];
                    let c_end = after_c.find("</c>").expect("closing </c>");
                    let cmd = &after_c[..c_end];
                    let after_end = &after_c[c_end + 4..];
                    let r_start = after_end.find("<r>").expect("opening <r>");
                    let after_r = &after_end[r_start + 3..];
                    let r_end = after_r.find("</r>").expect("closing </r>");
                    let expected_r = &after_r[..r_end];
                    let live_r = session.exec(cmd);
                    let live_inner = live_r
                        .trim()
                        .strip_prefix("<r>")
                        .and_then(|t| t.strip_suffix("</r>"))
                        .unwrap_or(live_r.trim());
                    assert_eq!(
                        live_inner,
                        expected_r.trim(),
                        "{fam} live TIR parity mismatch for `{cmd}`: got `{live_r}`, expected `{expected_r}`"
                    );
                    rest = &after_r[r_end + 4..];
                }

                let lines: Vec<&str> = s
                    .response
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect();
                let mut adapter = LiveTirAdapter(TirSession::new());
                let mut budget = Budget::default_native();
                let report = score_math_steps_grounded_with_tir(
                    &lines,
                    Some(&s.prompt),
                    Some(&s.final_answer),
                    Some(&mut adapter),
                    &mut budget,
                );
                assert!(
                    report.overall_score > 0.5,
                    "{fam} id={i} TIR PRM {} <= 0.5 prompt={:?} resp={:?} rep={:?}",
                    report.overall_score,
                    s.prompt,
                    s.response,
                    report
                );
                tir_ok += 1;
            }
        }
        assert!(tir_ok >= 10, "{fam} TIR produced only {tir_ok} samples");
    }
}

#[test]
fn gate_stem_70_dedicated_whatif_and_socratic_arcs_verify_zero_leak() {
    let target_fams = [
        "math_geometry_analytic",
        "math_prob_stochastic",
        "phys_rotational_maxwell",
        "chem_organic_mechanisms",
        "phys_circuits_orbit_nuclear",
        "chem_inorg_electro_stereo",
    ];
    let mut seen_whatif = BTreeSet::new();
    let mut seen_socratic = BTreeSet::new();

    for lvl in [DialogueLevel::L2, DialogueLevel::L3, DialogueLevel::L5] {
        let dialogues = generate_dialogues(&DialogueGenConfig {
            level: lvl,
            count: 260,
            seed: 5500 + (lvl as u64),
            trace_mode: TraceMode::Mixed,
            include_replay: false,
            families: Vec::new(),
        });
        for d in &dialogues {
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
                "dialogue id={} lvl={} arc={} fam={} failed: {}",
                d.id,
                d.level.as_str(),
                d.arc.as_str(),
                d.family,
                rep.to_json()
            );
            assert!(!rep.answer_leaked, "answer leaked in {} {}", d.family, d.arc.as_str());
            if target_fams.contains(&d.family) {
                match d.arc {
                    DialogueArc::WhatIfPerturbation => {
                        seen_whatif.insert(d.family);
                    }
                    DialogueArc::StudentMistakeSocratic => {
                        seen_socratic.insert(d.family);
                    }
                    _ => {}
                }
            }
        }
    }
    for fam in target_fams {
        assert!(seen_whatif.contains(fam), "missing dedicated WhatIfPerturbation for {fam}");
        assert!(seen_socratic.contains(fam), "missing dedicated StudentMistakeSocratic for {fam}");
    }
}
