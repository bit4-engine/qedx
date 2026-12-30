use qedx_core::Budget;
use qedx_gen::config::{DifficultyVec, TraceMode};
use qedx_gen::families::generate_for_family_exact;
use qedx_gen::rng::SplitMix64;
use qedx_gen::{DialogueGenConfig, DialogueLevel, generate_dialogues};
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

const NEW_FAMILIES: [&str; 4] = [
    "math_geometry_analytic",
    "math_prob_stochastic",
    "phys_rotational_maxwell",
    "chem_organic_mechanisms",
];

#[test]
fn gate_stem_65_pure_cot_and_tir_live_prm_roundtrip() {
    let mut diff = DifficultyVec::default();
    for &fam in &NEW_FAMILIES {
        // PureCoT check
        diff.include_tir = false;
        let mut cot_ok = 0usize;
        for i in 0..40u64 {
            let mut rng = SplitMix64::from_coords(4242, 0, i);
            if let Some(s) = generate_for_family_exact(i, fam, 4, &diff, TraceMode::PureCoT, &mut rng)
            {
                assert!(s.verified, "{fam} PureCoT id={i} not verified");
                assert_eq!(s.family, fam);
                assert!(
                    !s.response.contains("<c>"),
                    "{fam} PureCoT unexpectedly emitted <c>: {}",
                    s.response
                );
                cot_ok += 1;
            }
        }
        assert!(cot_ok >= 15, "{fam} PureCoT produced only {cot_ok} samples");

        // TIR check with live TirSession + grounded PRM (> 0.5)
        diff.include_tir = true;
        let mut tir_ok = 0usize;
        for i in 0..60u64 {
            let mut rng = SplitMix64::from_coords(7373, 1, i);
            if let Some(s) = generate_for_family_exact(i, fam, 4, &diff, TraceMode::Tir, &mut rng) {
                assert!(s.verified, "{fam} TIR id={i} not verified");
                assert_eq!(s.family, fam);
                assert!(
                    s.response.contains("<c>") && s.response.contains("<r>"),
                    "{fam} TIR missing tags: {}",
                    s.response
                );
                assert!(
                    !s.response.contains("<err"),
                    "{fam} TIR emitted error tag: {}",
                    s.response
                );

                // Execute every <c>...</c> live and verify exact <r> parity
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
                        .and_then(|s| s.strip_suffix("</r>"))
                        .unwrap_or(live_r.trim());
                    assert_eq!(
                        live_inner,
                        expected_r.trim(),
                        "{fam} live TIR parity mismatch for cmd={cmd}: got {live_r}, expected {expected_r}"
                    );
                    rest = &after_r[r_end + 4..];
                }

                // Score with live TIR PRM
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
                    "{fam} id={i} TIR PRM score {} <= 0.5 for prompt={:?} response={:?} report={:?}",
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
fn gate_stem_65_dialogues_verify_across_l2_l3_l5() {
    let cases = [
        (DialogueLevel::L2, vec![String::from("math_geometry_analytic")]),
        (DialogueLevel::L3, vec![String::from("math_prob_stochastic")]),
        (
            DialogueLevel::L5,
            vec![
                String::from("phys_rotational_maxwell"),
                String::from("chem_organic_mechanisms"),
            ],
        ),
    ];
    for (lvl, fams) in cases {
        let dialogues = generate_dialogues(&DialogueGenConfig {
            level: lvl,
            count: 24,
            seed: 9900 + (lvl as u64),
            trace_mode: TraceMode::Mixed,
            include_replay: false,
            families: fams.clone(),
        });
        assert_eq!(dialogues.len(), 24, "expected 24 dialogues for {:?}", fams);
        for d in &dialogues {
            assert!(
                fams.iter().any(|f| f.as_str() == d.family),
                "unexpected family {} for filter {:?}",
                d.family,
                fams
            );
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
                "dialogue id={} level={} fam={} failed verify_dialogue: {}",
                d.id,
                d.level.as_str(),
                d.family,
                rep.to_json()
            );
        }
    }
}
