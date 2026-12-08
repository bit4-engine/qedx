use std::fs;
use std::io::{BufRead, BufReader};

use qedx_gen::{
    Compression, CurriculumProfile, DifficultyVec, Domain, FilterConfig, GenConfig, OutputFormat,
    ProseStepsMode, StreamGenConfig, TraceMode, filter_dataset, generate_batch_with, generate_stream,
};

#[test]
fn answer_style_distribution_and_pure_cot_textbook_formats() {
    let cfg = GenConfig {
        seed: 2027,
        shard_id: 1,
        count: 800,
        domain: Domain::Mixed,
        difficulty: DifficultyVec {
            include_tir: false,
            ..DifficultyVec::default()
        },
    };
    let batch = generate_batch_with(&cfg, TraceMode::PureCoT, CurriculumProfile::Balanced);
    assert_eq!(batch.len(), 800);

    let mut boxed = 0usize;
    let mut natural = 0usize;
    let mut labeled = 0usize;

    for s in &batch {
        assert!(s.verified);
        // PureCoT rule: never emit tool tags
        assert!(!s.response.contains("<c>"), "unexpected <c> tag in PureCoT: {}", s.response);
        assert!(!s.response.contains("<r>"), "unexpected <r> tag in PureCoT: {}", s.response);
        assert!(!s.response.contains("<err"), "unexpected <err tag in PureCoT: {}", s.response);

        let tb = s.to_textbook();
        assert!(!tb.contains("<|im_start|>"), "textbook format must omit ChatML tags");

        match s.answer_style {
            "boxed" => boxed += 1,
            "natural" => natural += 1,
            "labeled" => labeled += 1,
            other => panic!("unexpected answer_style {other}"),
        }
    }

    assert!((95..=195).contains(&boxed), "boxed={boxed} out of 800 (target ~18%)");
    assert!((240..=390).contains(&natural), "natural={natural} out of 800 (target ~40%)");
    assert!((240..=390).contains(&labeled), "labeled={labeled} out of 800 (target ~40%)");
}

#[test]
fn v2_equivalence_cross_domain_and_adversarial_families_coverage() {
    let cfg = GenConfig {
        seed: 99,
        shard_id: 0,
        count: 1200,
        domain: Domain::Mixed,
        difficulty: DifficultyVec {
            include_tir: false,
            ..DifficultyVec::default()
        },
    };
    let batch = generate_batch_with(&cfg, TraceMode::PureCoT, CurriculumProfile::Balanced);
    let families: std::collections::HashSet<&str> = batch.iter().map(|s| s.family).collect();

    for req in [
        "equiv_frac_decimal",
        "prime_cancel_ratio",
        "algebraic_equiv_judge",
        "comp_vieta_symmetric",
        "comp_telescoping_sum",
        "comp_ineq_amgm_cs",
        "comp_mod_chain",
        "comp_deg4_sys2_ode2",
        "phys_modern_vec",
        "chem_advanced_v06",
        "adv_distractor",
        "adv_unsolvable_mismatch",
        "adv_backtrack",
    ] {
        assert!(
            families.contains(req),
            "expected family '{req}' in mixed batch; got: {families:?}"
        );
    }

    assert!(
        batch.iter().any(|s| s.rule_tags.iter().any(|t| t == "cross_domain")),
        "expected cross_domain chains"
    );
}

#[test]
fn streaming_zstd_shard_and_manifest_roundtrip() {
    let tmp = std::env::temp_dir().join(format!("qedx_stream_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);

    let cfg = StreamGenConfig {
        out_dir: tmp.to_string_lossy().to_string(),
        seed: 555,
        start_shard_id: 0,
        target_tokens: 30_000,
        shard_tokens: 20_000,
        chunk_size: 256,
        domain: Domain::Mixed,
        format: OutputFormat::Jsonl,
        trace_mode: TraceMode::PureCoT,
        curriculum: CurriculumProfile::Pretrain,
        compression: Compression::Zstd,
        max_samples: Some(300),
    };

    let manifest = generate_stream(&cfg).expect("stream generation succeeds");
    assert!(manifest.total_samples >= 200);
    assert!(manifest.total_approx_tokens > 0);
    assert!(!manifest.shards.is_empty());
    assert!(tmp.join("manifest.json").exists());

    // Decompress first zst shard and validate JSONL lines
    let shard_path = tmp.join(&manifest.shards[0]);
    assert!(shard_path.exists());
    let f = fs::File::open(shard_path).unwrap();
    let dec = zstd::stream::read::Decoder::new(BufReader::new(f)).unwrap();
    let lines: Vec<String> = BufReader::new(dec).lines().map(|l| l.unwrap()).collect();
    assert!(!lines.is_empty());
    assert!(lines.iter().all(|l| l.contains("\"verified\":true") && !l.contains("<c>")));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn layer_b_filter_gates_pass_and_reject_reasons() {
    let tmp = std::env::temp_dir().join(format!("qedx_filter_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let in_path = tmp.join("input.jsonl");
    let pass_path = tmp.join("pass.jsonl.zst");
    let rej_path = tmp.join("reject.jsonl");

    let input_data = concat!(
        "{\"prompt\":\"Expand (x+1)^2\",\"steps\":[\"(x + 1)^2\",\"x^2 + 2*x + 1\"],\"final_answer\":\"x^2 + 2*x + 1\",\"reference\":\"x^2 + 2*x + 1\"}\n",
        "{\"prompt\":\"Bad algebra\",\"steps\":[\"(x + 1)^2\",\"x^2 + 2*x + 2\"],\"final_answer\":\"x^2 + 2*x + 2\"}\n",
        "{\"prompt\":\"Balance\",\"domain\":\"chemistry\",\"final_answer\":\"2 H2 + O2 -> 2 H2O\"}\n",
        "{\"prompt\":\"Bad balance\",\"domain\":\"chemistry\",\"final_answer\":\"H2 + O2 -> H2O\"}\n",
        "{\"prompt\":\"Wrong answer\",\"final_answer\":\"5\",\"reference\":\"6\"}\n"
    );
    fs::write(&in_path, input_data).unwrap();

    let rep = filter_dataset(&FilterConfig {
        input_path: in_path.to_string_lossy().to_string(),
        out_pass: pass_path.to_string_lossy().to_string(),
        out_reject: Some(rej_path.to_string_lossy().to_string()),
        min_prm: 0.80,
        reject_first_error: true,
        max_records: None,
        prose_steps_mode: ProseStepsMode::Strict,
    })
    .unwrap();

    assert_eq!(rep.total_records, 5);
    assert_eq!(rep.passed_records, 2, "reasons: {:?}", rep.reject_reasons);
    assert_eq!(rep.rejected_records, 3);
    assert_eq!(rep.reject_reasons.get("AlgebraicMismatch").copied(), Some(1));
    assert_eq!(rep.reject_reasons.get("ConservationViolation").copied(), Some(1));
    assert_eq!(rep.reject_reasons.get("AnswerMismatch").copied(), Some(1));

    let f = fs::File::open(&pass_path).unwrap();
    let dec = zstd::stream::read::Decoder::new(BufReader::new(f)).unwrap();
    let passed_lines: Vec<String> = BufReader::new(dec).lines().map(|l| l.unwrap()).collect();
    assert_eq!(passed_lines.len(), 2);
    assert!(passed_lines[0].contains("qedx_prm_score"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn layer_b_filter_extracts_math_from_prose_steps() {
    let tmp = std::env::temp_dir().join(format!("qedx_filter_prose_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let in_path = tmp.join("prose_input.jsonl");
    let pass_path = tmp.join("prose_pass.jsonl");
    let rej_path = tmp.join("prose_rej.jsonl");

    let input_data = concat!(
        "{\"prompt\":\"Solve linear\",\"steps\":[\"Start with 2*x + 4 = 10.\",\"Subtract 4 from both sides to get 2*x = 6.\",\"Divide by 2: x = 3.\"],\"final_answer\":\"3\",\"reference\":\"3\"}\n",
        "{\"prompt\":\"Prose algebra bug\",\"steps\":[\"Start with 2*x + 4 = 10.\",\"Subtract 4 to get 2*x = 14.\"],\"final_answer\":\"7\"}\n",
        "{\"prompt\":\"Pure prose\",\"steps\":[\"First count the apples carefully.\",\"Then sum both baskets together.\"],\"final_answer\":\"12\",\"reference\":\"12\"}\n"
    );
    fs::write(&in_path, input_data).unwrap();

    let rep = filter_dataset(&FilterConfig {
        input_path: in_path.to_string_lossy().to_string(),
        out_pass: pass_path.to_string_lossy().to_string(),
        out_reject: Some(rej_path.to_string_lossy().to_string()),
        min_prm: 0.70,
        reject_first_error: true,
        max_records: None,
        prose_steps_mode: ProseStepsMode::Extract,
    })
    .unwrap();

    assert_eq!(rep.total_records, 3);
    assert_eq!(rep.passed_records, 2, "reasons: {:?}", rep.reject_reasons);
    assert_eq!(rep.rejected_records, 1);
    assert_eq!(rep.prose_steps_skipped, 1);
    assert_eq!(rep.reject_reasons.get("AlgebraicMismatch").copied(), Some(1));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn layer_b_filter_handles_gsm8k_markdown_and_chained_eq() {
    let tmp = std::env::temp_dir().join(format!("qedx_filter_gsm8k_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let in_path = tmp.join("gsm8k_input.jsonl");
    let pass_path = tmp.join("gsm8k_pass.jsonl");
    let rej_path = tmp.join("gsm8k_rej.jsonl");

    let input_data = concat!(
        "{\"prompt\":\"Chained solve\",\"steps\":[\"**Step 1:** 2*x + 4 = 10 => 2*x = 6 => x = 3\"],\"final_answer\":\"3\",\"reference\":\"3\"}\n",
        "{\"prompt\":\"GSM8K ok\",\"steps\":[\"Natalia sold <<48/2=24>> clips in May.\",\"Altogether <<48+24=72>> clips.\"],\"final_answer\":\"72\",\"reference\":\"72\"}\n",
        "{\"prompt\":\"GSM8K arithmetic bug\",\"steps\":[\"Natalia sold <<48/2=25>> clips in May.\",\"Altogether <<48+25=73>> clips.\"],\"final_answer\":\"73\"}\n"
    );
    fs::write(&in_path, input_data).unwrap();

    let rep = filter_dataset(&FilterConfig {
        input_path: in_path.to_string_lossy().to_string(),
        out_pass: pass_path.to_string_lossy().to_string(),
        out_reject: Some(rej_path.to_string_lossy().to_string()),
        min_prm: 0.70,
        reject_first_error: true,
        max_records: None,
        prose_steps_mode: ProseStepsMode::Extract,
    })
    .unwrap();

    assert_eq!(rep.total_records, 3);
    assert_eq!(rep.passed_records, 2, "reasons: {:?}", rep.reject_reasons);
    assert_eq!(rep.rejected_records, 1);
    assert_eq!(rep.reject_reasons.get("AlgebraicMismatch").copied(), Some(1));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn v07_families_coverage_and_pure_cot_safety() {
    let cfg = GenConfig {
        seed: 707,
        shard_id: 0,
        count: 600,
        domain: Domain::Math,
        difficulty: DifficultyVec {
            include_tir: false,
            ..DifficultyVec::default()
        },
    };
    let batch = generate_batch_with(&cfg, TraceMode::PureCoT, CurriculumProfile::Balanced);
    assert_eq!(batch.len(), 600);

    let families: std::collections::HashSet<&str> = batch.iter().map(|s| s.family).collect();
    for req in [
        "v07_combinatorics",
        "v07_rational_gcd_radical",
        "v07_stats_linreg",
        "v07_limits_critical2d",
    ] {
        assert!(
            families.contains(req),
            "expected v0.7 family '{req}' in math batch; got: {families:?}"
        );
    }

    for s in &batch {
        assert!(s.verified);
        assert!(!s.response.contains("<c>"), "unexpected <c> in PureCoT");
        assert!(!s.response.contains("<r>"), "unexpected <r> in PureCoT");
        assert!(!s.response.contains("<err"), "unexpected <err in PureCoT");
    }
}

#[test]
fn v07_high_entropy_no_early_dedup_ceiling() {
    use qedx_gen::families::math_v07::{
        gen_v07_combinatorics, gen_v07_limits_critical2d, gen_v07_rational_gcd_radical,
        gen_v07_stats_linreg,
    };
    use qedx_gen::rng::SplitMix64;

    let check_family = |name: &str,
                        f: fn(u64, u8, TraceMode, &mut SplitMix64) -> Option<qedx_gen::SyntheticSample>,
                        seed: u64| {
        let mut rng = SplitMix64::from_coords(seed, 0, 0);
        let mut unique = std::collections::HashSet::with_capacity(2000);
        let mut produced = 0usize;
        let mut attempts = 0usize;
        while produced < 2000 && attempts < 6000 {
            if let Some(s) = f(attempts as u64, 3, TraceMode::PureCoT, &mut rng) {
                assert!(s.verified);
                assert!(!s.response.contains("<c>"), "unexpected <c> in PureCoT for {name}");
                assert!(!s.response.contains("<r>"), "unexpected <r> in PureCoT for {name}");
                unique.insert(s.prompt);
                produced += 1;
            }
            attempts += 1;
        }
        assert_eq!(produced, 2000, "{name}: only produced {produced}/2000 in {attempts} attempts");
        assert!(
            unique.len() >= 1900,
            "{name}: uniqueness {}/2000 below 1900 threshold",
            unique.len()
        );
    };

    check_family("v07_combinatorics", gen_v07_combinatorics, 1001);
    check_family("v07_limits_critical2d", gen_v07_limits_critical2d, 1002);
    check_family("v07_stats_linreg", gen_v07_stats_linreg, 1003);
    check_family("v07_rational_gcd_radical", gen_v07_rational_gcd_radical, 1004);
}

#[test]
fn generate_drill_zero_copy_and_family_consistency() {
    use qedx_gen::{generate_drill, prompt_fingerprint};

    for (family, tier, k) in [
        ("partial_fractions", 3u8, 6usize),
        ("v07_combinatorics", 3, 10),
        ("v07_limits_critical2d", 4, 6),
        ("diff_dense", 2, 6),
        ("phys_units_dense", 2, 6),
        ("chem_balance_dense", 3, 6),
    ] {
        let wave1 = generate_drill(family, tier, k, 4242, &[]);
        assert_eq!(wave1.len(), k, "{family}: unexpected wave1 count");

        let mut wave1_fps = Vec::with_capacity(k);
        for s in &wave1 {
            assert!(s.verified);
            assert_eq!(s.family, family, "drill drifted out of family {family}");
            assert!(!s.response.contains("<c>"));
            assert!(!s.response.contains("<r>"));
            let fp = prompt_fingerprint(&s.prompt);
            assert!(!wave1_fps.contains(&fp), "duplicate inside wave1 for {family}");
            wave1_fps.push(fp);
        }

        let wave2 = generate_drill(family, tier, k, 4242, &wave1_fps);
        assert_eq!(wave2.len(), k, "{family}: unexpected wave2 count");
        for s in &wave2 {
            assert!(s.verified);
            assert_eq!(s.family, family);
            let fp = prompt_fingerprint(&s.prompt);
            assert!(!wave1_fps.contains(&fp), "wave2 repeated excluded prompt in {family}");
        }
    }
}

#[test]
fn tir_mode_is_100_percent_tool_calls_and_easy_curriculum_excludes_competition() {
    let cfg = GenConfig {
        seed: 42,
        shard_id: 0,
        count: 200,
        domain: Domain::Mixed,
        difficulty: DifficultyVec {
            depth: 4,
            include_tir: true,
            ..DifficultyVec::default()
        },
    };

    // BUG Q1: TraceMode::Tir MUST emit <c>...</c> on 100% of samples across Mixed/Hard
    let tir_batch = generate_batch_with(&cfg, TraceMode::Tir, CurriculumProfile::Hard);
    assert_eq!(tir_batch.len(), 200);
    let with_c = tir_batch.iter().filter(|s| s.response.contains("<c>")).count();
    assert_eq!(with_c, 200, "expected 200/200 TIR samples with <c>, got {with_c}");

    // PureCoT emits 0% <c>
    let pure_batch = generate_batch_with(&cfg, TraceMode::PureCoT, CurriculumProfile::Balanced);
    assert_eq!(
        pure_batch.iter().filter(|s| s.response.contains("<c>")).count(),
        0
    );

    // Mixed emits both TIR and non-TIR traces
    let mixed_batch = generate_batch_with(&cfg, TraceMode::Mixed, CurriculumProfile::Balanced);
    let mixed_c = mixed_batch.iter().filter(|s| s.response.contains("<c>")).count();
    assert!(
        mixed_c > 10 && mixed_c < 180,
        "expected balanced mixed TIR ratio, got {mixed_c}/200"
    );

    // BUG Q3: Easy curriculum excludes competition and Tier 4-5 problems
    let easy_batch = generate_batch_with(&cfg, TraceMode::Tir, CurriculumProfile::Easy);
    assert_eq!(easy_batch.len(), 200);
    assert_eq!(
        easy_batch.iter().filter(|s| s.response.contains("<c>")).count(),
        200,
        "Easy + Tir should also emit 100% <c>"
    );
    for s in &easy_batch {
        assert!(!s.family.starts_with("comp_"), "Easy emitted competition family {}", s.family);
        assert_ne!(s.family, "chem_ph_buffer_ksp");
        assert!(s.difficulty_tier <= 3, "Easy emitted high tier {}", s.difficulty_tier);
    }

    // BUG Q12 & Q13: strict single-domain isolation & exact cross-domain drill dispatch
    for (dom, expected) in [
        (Domain::Math, "math"),
        (Domain::Physics, "physics"),
        (Domain::Chemistry, "chemistry"),
    ] {
        for tm in [TraceMode::PureCoT, TraceMode::Tir, TraceMode::Mixed] {
            let dcfg = GenConfig {
                seed: 77,
                shard_id: 0,
                count: 60,
                domain: dom,
                difficulty: DifficultyVec {
                    depth: 2,
                    include_tir: tm != TraceMode::PureCoT,
                    ..DifficultyVec::default()
                },
            };
            let batch = generate_batch_with(&dcfg, tm, CurriculumProfile::Balanced);
            assert_eq!(batch.len(), 60);
            for s in &batch {
                assert_eq!(s.domain, expected, "domain leak for {expected} ({tm:?}): got {}", s.family);
            }
        }
    }

    let c1 = qedx_gen::generate_drill("cross_chem_to_thermo", 2, 5, 55, &[]);
    assert_eq!(c1.len(), 5);
    assert!(c1.iter().all(|s| s.family == "cross_chem_to_thermo"));
    let c2 = qedx_gen::generate_drill("cross_phys_to_complex", 2, 5, 55, &[]);
    assert_eq!(c2.len(), 5);
    assert!(c2.iter().all(|s| s.family == "cross_phys_to_complex"));

    // v0.7.1: families=[...] filter across generate, mine_hard, and drill + clean </r>\n\boxed{...}
    let fams = vec![
        String::from("phys_modern_vec"),
        String::from("chem_balance_dense"),
        String::from("diff_dense"),
        String::from("adv_tir_recovery"),
    ];
    let fcfg = GenConfig {
        seed: 77,
        shard_id: 0,
        count: 80,
        domain: Domain::Mixed,
        difficulty: DifficultyVec {
            depth: 2,
            include_tir: true,
            ..DifficultyVec::default()
        },
    };
    let fbatch = qedx_gen::generate_batch_for_families(&fcfg, TraceMode::Tir, CurriculumProfile::Balanced, &fams);
    assert_eq!(fbatch.len(), 80);
    for s in &fbatch {
        assert!(fams.iter().any(|f| f == s.family), "unexpected family {}", s.family);
        assert!(s.response.contains("<c>"), "missing <c> in {}", s.family);
        assert!(!s.response.contains("</r>;"), "trailing </r>; found in {}", s.response);
        assert!(s.response.contains("</r>\n\\boxed{") && s.response.ends_with('}'), "bad TIR closing: {}", s.response);
    }

    let mined_fams = qedx_gen::mine_hard_examples_for_families(
        &qedx_gen::FailureTelemetry::default(),
        &fcfg,
        TraceMode::Tir,
        CurriculumProfile::Balanced,
        &fams[..2],
    );
    assert_eq!(mined_fams.len(), 80);
    assert!(mined_fams.iter().all(|s| s.family == "phys_modern_vec" || s.family == "chem_balance_dense"));

    let drill_fams = qedx_gen::generate_drill_for_families("chem_balance_dense", 2, 6, 99, &[], &fams[..2]);
    assert_eq!(drill_fams.len(), 6);
    assert!(drill_fams.iter().all(|s| s.family == "phys_modern_vec" || s.family == "chem_balance_dense"));
}
