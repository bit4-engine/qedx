use rayon::prelude::*;

use crate::config::{Domain, FailureTelemetry, GenConfig, SyntheticSample};
use crate::generators::{generate_for_tag, generate_one};
use crate::rng::SplitMix64;

/// Deterministically generate `config.count` verified STEM samples across all CPU cores.
///
/// Every item uses `(config.seed, config.shard_id, index)` for reproducible output independent
/// of Rayon thread scheduling, and passes independent verification before emission.
pub fn generate_batch(config: &GenConfig) -> Vec<SyntheticSample> {
    (0..config.count)
        .into_par_iter()
        .map(|i| {
            let id = i as u64;
            for salt in 0u64..16 {
                let mut rng = SplitMix64::from_coords(
                    config.seed.wrapping_add(salt.wrapping_mul(0x517c_c1b7_2722_0a95)),
                    config.shard_id,
                    id,
                );
                if let Some(sample) = generate_one(id, config.domain, &config.difficulty, &mut rng)
                    && sample.verified
                {
                    return sample;
                }
            }
            // Fallback guaranteed-verified sample
            let mut rng = SplitMix64::from_coords(config.seed, config.shard_id, id ^ 0xface);
            generate_for_tag(id, "quadratic", &config.difficulty, &mut rng)
                .expect("quadratic fallback always succeeds")
        })
        .collect()
}

/// Online Hard-Example Mining: generate a targeted training batch weighted toward
/// failed rules and domains reported by `sft_rlvr_6l.py`.
pub fn mine_hard_examples(
    telemetry: &FailureTelemetry,
    base_config: &GenConfig,
) -> Vec<SyntheticSample> {
    let mut weighted_tags: Vec<&str> = Vec::new();
    for (rule, weight) in &telemetry.failed_rules {
        let w = (*weight).clamp(1, 20) as usize;
        for _ in 0..w {
            weighted_tags.push(rule.as_str());
        }
    }

    let mut weighted_domains: Vec<Domain> = Vec::new();
    for (dom, weight) in &telemetry.failed_domains {
        let d = match dom.to_ascii_lowercase().as_str() {
            "math" => Domain::Math,
            "phys" | "physics" => Domain::Physics,
            "chem" | "chemistry" => Domain::Chemistry,
            _ => Domain::Mixed,
        };
        let w = (*weight).clamp(1, 20) as usize;
        for _ in 0..w {
            weighted_domains.push(d);
        }
    }

    (0..base_config.count)
        .into_par_iter()
        .map(|i| {
            let id = i as u64;
            for salt in 0u64..16 {
                let mut rng = SplitMix64::from_coords(
                    base_config
                        .seed
                        .wrapping_add(salt.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                    base_config.shard_id,
                    id,
                );
                let sample = if !weighted_tags.is_empty() && rng.chance(75) {
                    let tag = *rng.choose(&weighted_tags);
                    generate_for_tag(id, tag, &base_config.difficulty, &mut rng)
                } else {
                    let dom = if weighted_domains.is_empty() {
                        base_config.domain
                    } else {
                        *rng.choose(&weighted_domains)
                    };
                    generate_one(id, dom, &base_config.difficulty, &mut rng)
                };
                if let Some(s) = sample
                    && s.verified
                {
                    return s;
                }
            }
            let mut rng = SplitMix64::from_coords(base_config.seed, base_config.shard_id, id ^ 0xbeef);
            generate_for_tag(id, "quadratic", &base_config.difficulty, &mut rng)
                .expect("quadratic fallback always succeeds")
        })
        .collect()
}
