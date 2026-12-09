use qedx_core::Budget;
use qedx_verify::{DialogueTurnInput, TurnCheckSpec, TurnKind, verify_dialogue};

#[test]
fn verify_dialogue_accepts_valid_what_if_socratic_and_tir_traces() {
    let mut budget = Budget::default_native();

    // 1. Valid What-If dialogue with fraction/unit equivalence
    let turns = [
        DialogueTurnInput {
            role: "user",
            content: "Compute 1/6 + 3/8 in lowest terms.",
        },
        DialogueTurnInput {
            role: "assistant",
            content: "Common denominator is 24: 4/24 + 9/24 = 13/24.\n\\boxed{13/24}",
        },
        DialogueTurnInput {
            role: "user",
            content: "What if we subtract 1/12 from that result?",
        },
        DialogueTurnInput {
            role: "assistant",
            content: "Convert 1/12 = 2/24, then 13/24 - 2/24 = 11/24.\n\\boxed{11/24}",
        },
    ];
    let specs = [
        TurnCheckSpec {
            role: "user",
            kind: TurnKind::Problem,
            expected_answer: None,
            expected_unit: None,
            require_tir: false,
            forbidden_leaks: &[],
        },
        TurnCheckSpec {
            role: "assistant",
            kind: TurnKind::Solve,
            expected_answer: Some("13/24"),
            expected_unit: None,
            require_tir: false,
            forbidden_leaks: &[],
        },
        TurnCheckSpec {
            role: "user",
            kind: TurnKind::Followup,
            expected_answer: None,
            expected_unit: None,
            require_tir: false,
            forbidden_leaks: &[],
        },
        TurnCheckSpec {
            role: "assistant",
            kind: TurnKind::Solve,
            expected_answer: Some("11/24"),
            expected_unit: None,
            require_tir: false,
            forbidden_leaks: &[],
        },
    ];
    let rep = verify_dialogue(&turns, &specs, &mut budget);
    assert!(rep.verified, "expected verified, got {}", rep.to_json());
    assert!(!rep.answer_leaked);

    // 2. Valid Socratic tutoring dialogue with clean hint & TIR retry
    let socratic_turns = [
        DialogueTurnInput {
            role: "user",
            content: "I tried solving 2*x + 6 = 14 and got x = 10. Where did I slip?",
        },
        DialogueTurnInput {
            role: "assistant",
            content: "Instead of adding 6 to 14, subtract 6 from both sides first and then divide by 2.",
        },
        DialogueTurnInput {
            role: "user",
            content: "Got it: 2*x = 8, so x = 4.",
        },
        DialogueTurnInput {
            role: "assistant",
            content: "Exact! Let's check with the computation engine:\n<c>solve(2*x + 6 = 14, x)</c><r>x in {4}</r>\n\\boxed{4}",
        },
    ];
    let socratic_specs = [
        TurnCheckSpec {
            role: "user",
            kind: TurnKind::Problem,
            expected_answer: None,
            expected_unit: None,
            require_tir: false,
            forbidden_leaks: &[],
        },
        TurnCheckSpec {
            role: "assistant",
            kind: TurnKind::SocraticHint,
            expected_answer: Some("4"),
            expected_unit: None,
            require_tir: false,
            forbidden_leaks: &["4", "x = 4"],
        },
        TurnCheckSpec {
            role: "user",
            kind: TurnKind::StudentRetry,
            expected_answer: None,
            expected_unit: None,
            require_tir: false,
            forbidden_leaks: &[],
        },
        TurnCheckSpec {
            role: "assistant",
            kind: TurnKind::Confirm,
            expected_answer: Some("4"),
            expected_unit: None,
            require_tir: true,
            forbidden_leaks: &[],
        },
    ];
    let rep2 = verify_dialogue(&socratic_turns, &socratic_specs, &mut budget);
    assert!(rep2.verified, "expected socratic verified, got {}", rep2.to_json());
    assert_eq!(rep2.tir_blocks_total, 1);
}

#[test]
fn verify_dialogue_rejects_drift_leak_think_loop_and_bad_tir() {
    let mut budget = Budget::default_native();

    // 1. Drifted answer in Turn 2
    let drift = verify_dialogue(
        &[
            DialogueTurnInput { role: "user", content: "Double 1/4" },
            DialogueTurnInput { role: "assistant", content: "Twice 1/4 is 1/2.\n\\boxed{1/2}" },
            DialogueTurnInput { role: "user", content: "Now add 1/4" },
            DialogueTurnInput { role: "assistant", content: "1/2 + 1/4 = 5/4.\n\\boxed{5/4}" },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("1/2"), expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "user", kind: TurnKind::Followup, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("3/4"), expected_unit: None, require_tir: false, forbidden_leaks: &[] },
        ],
        &mut budget,
    );
    assert!(!drift.verified);
    assert_eq!(drift.reject_reason, Some("DriftAnswer"));
    assert_eq!(drift.failed_turn, Some(3));

    // 2. Socratic leak
    let leak = verify_dialogue(
        &[
            DialogueTurnInput { role: "user", content: "I got 10 for 2*x + 6 = 14." },
            DialogueTurnInput { role: "assistant", content: "You should get 4 by subtracting 6 first." },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::SocraticHint, expected_answer: Some("4"), expected_unit: None, require_tir: false, forbidden_leaks: &["4"] },
        ],
        &mut budget,
    );
    assert!(!leak.verified);
    assert!(leak.answer_leaked);
    assert_eq!(leak.reject_reason, Some("LeakedHint"));

    // 3. <think> leak
    let think = verify_dialogue(
        &[
            DialogueTurnInput { role: "user", content: "1 + 1?" },
            DialogueTurnInput { role: "assistant", content: "<think>hidden</think>\\boxed{2}" },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("2"), expected_unit: None, require_tir: false, forbidden_leaks: &[] },
        ],
        &mut budget,
    );
    assert!(!think.verified);
    assert_eq!(think.reject_reason, Some("ThinkingTagLeak"));

    // 4. BadTir (err tag / missing TIR)
    let bad_tir = verify_dialogue(
        &[
            DialogueTurnInput { role: "user", content: "Diff x^2" },
            DialogueTurnInput { role: "assistant", content: "<c>diff(x^2, x)</c><r><err code=\"Bad\">oops</err></r>\n\\boxed{2*x}" },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("2*x"), expected_unit: None, require_tir: true, forbidden_leaks: &[] },
        ],
        &mut budget,
    );
    assert!(!bad_tir.verified);
    assert_eq!(bad_tir.reject_reason, Some("BadTir"));

    // 5. RepetitionLoop
    let loop_rep = verify_dialogue(
        &[
            DialogueTurnInput { role: "user", content: "Compute 2+2" },
            DialogueTurnInput { role: "assistant", content: "projects projects projects projects projects projects \\boxed{4}" },
        ],
        &[
            TurnCheckSpec { role: "user", kind: TurnKind::Problem, expected_answer: None, expected_unit: None, require_tir: false, forbidden_leaks: &[] },
            TurnCheckSpec { role: "assistant", kind: TurnKind::Solve, expected_answer: Some("4"), expected_unit: None, require_tir: false, forbidden_leaks: &[] },
        ],
        &mut budget,
    );
    assert!(!loop_rep.verified);
    assert_eq!(loop_rep.reject_reason, Some("RepetitionLoop"));
}
