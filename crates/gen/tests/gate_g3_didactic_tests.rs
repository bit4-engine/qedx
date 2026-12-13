use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::PathBuf;

use qedx_gen::{
    ALL_ACTIVE_FAMILIES, Compression, DialogueLevel, DidacticConfig,
    compute_derivation_ngram_dup_rate, concept_card_for_family, generate_didactic_batch,
    generate_didactic_stream,
};

#[test]
fn gate_g3_all_61_concept_cards_present_in_rust_and_jsonl() {
    let mut ladder_fams = BTreeSet::new();
    for lv in DialogueLevel::ALL {
        for &f in lv.families() {
            ladder_fams.insert(f);
        }
    }
    assert_eq!(ladder_fams.len(), 61, "expected 61 unique families in L0..L6");

    let static_fams: BTreeSet<&str> = ALL_ACTIVE_FAMILIES.iter().copied().collect();
    assert_eq!(static_fams, ladder_fams);

    let fallback = concept_card_for_family("__nonexistent_family__");
    for &fam in &ALL_ACTIVE_FAMILIES {
        let card = concept_card_for_family(fam);
        assert_ne!(card, fallback, "missing dedicated Rust concept card for {fam}");
        assert!(card.len() >= 40, "concept card too short for {fam}");
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cards_path = manifest_dir.join("../../scripts/concept_cards_default.jsonl");
    let raw = fs::read_to_string(&cards_path).expect("read concept_cards_default.jsonl");
    let mut jsonl_fams = BTreeSet::new();
    for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some(rest) = line.strip_prefix("{\"family\":\"")
            && let Some((fam, _)) = rest.split_once('"')
        {
            jsonl_fams.insert(fam.to_string());
        }
    }
    for &fam in &ALL_ACTIVE_FAMILIES {
        assert!(
            jsonl_fams.contains(fam),
            "scripts/concept_cards_default.jsonl missing active family {fam}"
        );
    }
}

#[test]
fn gate_g3_didactic_2000_docs_purity_computability_tokens_and_8gram_entropy() {
    let cfg = DidacticConfig {
        seed: 202603,
        count: 2000,
        families: Vec::new(),
        check_prm: true,
    };
    let docs = generate_didactic_batch(&cfg);
    assert_eq!(docs.len(), 2000, "expected 2000 Stage 1A didactic docs");

    let mut fps = HashSet::with_capacity(docs.len());
    let mut total_tokens: u64 = 0;
    let deferred = [
        "numeric_simpson_roots",
        "adv_tir_recovery",
        "chem_advanced_v06",
        "chem_ph_buffer_ksp",
        "comp_mod_chain",
        "v07_stats_linreg",
    ];
    let mut styles = BTreeSet::new();
    let mut distinct_fams = BTreeSet::new();
    for doc in &docs {
        assert!(doc.verified, "doc {} failed verify", doc.id);
        assert!(
            !doc.text.contains("<c>") && !doc.text.contains("<r>") && !doc.text.contains("<err"),
            "Stage 1A doc {} must contain zero TIR tags",
            doc.id
        );
        assert!(
            !deferred.contains(&doc.family.as_str()),
            "Stage 1A doc {} used deferred float-grinding family {}",
            doc.id,
            doc.family
        );
        assert!(doc.text.contains("[Concept]"));
        assert!(doc.text.contains("[Example]"));
        assert!(doc.text.contains("[Check]"));
        assert!(doc.text.contains("[Equiv]"));
        assert!(
            fps.insert(doc.prompt_fp),
            "duplicate prompt fingerprint {} in Stage 1A batch",
            doc.prompt_fp
        );
        total_tokens += u64::from(doc.approx_tokens);
        styles.insert(doc.answer_style.as_str());
        distinct_fams.insert(doc.family.as_str());
    }

    assert_eq!(styles.len(), 3, "expected all 3 answer styles (natural/labeled/boxed)");
    assert!(
        distinct_fams.len() >= 45,
        "expected >= 45 distinct Stage 1A computable families across 2000 docs, got {}",
        distinct_fams.len()
    );

    let mean_tokens = (total_tokens as f64) / (docs.len() as f64);
    assert!(
        (60.0..=280.0).contains(&mean_tokens),
        "expected mean approx_tokens in 60..=280, got {mean_tokens:.1}"
    );

    let dup8 = compute_derivation_ngram_dup_rate(&docs, 8);
    assert!(
        dup8 < 0.01,
        "expected derivation 8-gram dup rate < 0.01 across 2000 docs, got {dup8:.5}"
    );
}

#[test]
fn gate_g3_didactic_stream_zstd_writes_valid_manifest() {
    let tmp = std::env::temp_dir().join("qedx_gate_g3_didactic_stream");
    if tmp.exists() {
        let _ = fs::remove_dir_all(&tmp);
    }
    let m = generate_didactic_stream(
        tmp.to_str().unwrap(),
        99,
        120,
        60,
        false,
        Compression::Zstd,
        &[],
    )
    .expect("generate_didactic_stream");
    assert_eq!(m.total_docs, 120);
    assert_eq!(m.shards.len(), 2);
    assert!(m.derivation_8gram_dup_rate < 0.01, "dup8={}", m.derivation_8gram_dup_rate);
    for sh in &m.shards {
        assert!(tmp.join(sh).exists());
    }
    let _ = fs::remove_dir_all(&tmp);
}
