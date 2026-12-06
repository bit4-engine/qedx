use qedx_gen::{
    DifficultyVec, Domain, FailureTelemetry, GenConfig, generate_batch, mine_hard_examples,
};

#[test]
fn rayon_factory_is_deterministic_and_zero_poisoned_data() {
    let cfg = GenConfig {
        seed: 2026,
        shard_id: 3,
        count: 150,
        domain: Domain::Mixed,
        difficulty: DifficultyVec::default(),
    };

    let b1 = generate_batch(&cfg);
    let b2 = generate_batch(&cfg);
    assert_eq!(b1.len(), 150);
    assert_eq!(b1, b2);

    assert!(b1.iter().all(|s| s.verified));
    assert!(b1.iter().any(|s| s.domain == "math"));
    assert!(b1.iter().any(|s| s.domain == "physics"));
    assert!(b1.iter().any(|s| s.domain == "chemistry"));

    assert!(b1.iter().any(|s| s.style == "multi_path"));
    assert!(b1.iter().any(|s| s.style == "backtrack" || s.style == "tir_error_recovery"));
    assert!(b1.iter().any(|s| s.style == "unsolvable" || s.style == "proof_and_refutation"));

    // ChatML and JSONL smoke check
    let chatml = b1[0].to_chatml();
    assert!(chatml.contains("<|im_start|>user"));
    assert!(chatml.contains("<|im_end|>"));
    let jsonl = b1[0].to_jsonl();
    assert!(jsonl.contains("\"verified\":true"));
}

#[test]
fn online_hard_example_mining_targets_failed_rules() {
    let telemetry = FailureTelemetry {
        failed_rules: vec![(String::from("redox"), 10)],
        failed_domains: vec![(String::from("chemistry"), 10)],
    };
    let base = GenConfig {
        seed: 77,
        shard_id: 0,
        count: 40,
        domain: Domain::Mixed,
        difficulty: DifficultyVec::default(),
    };
    let mined = mine_hard_examples(&telemetry, &base);
    assert_eq!(mined.len(), 40);
    assert!(mined.iter().all(|s| s.verified));
    let chem_count = mined.iter().filter(|s| s.domain == "chemistry").count();
    assert!(chem_count >= 20, "expected >= 20 chemistry samples, got {chem_count}");
}
