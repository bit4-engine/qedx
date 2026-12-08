use rayon::prelude::*;

use crate::config::{
    CurriculumProfile, Domain, FailureTelemetry, GenConfig, SyntheticSample, TraceMode,
};
use crate::families::{
    fallback_sample, generate_for_family_exact, generate_for_tag_v2, generate_one_v2, pick_tier,
    sample_matches_domain,
};
use crate::format_helpers::sample_matches_trace_mode;
use crate::quota::QuotaTracker;
use crate::rng::SplitMix64;

/// Deterministically generate `config.count` verified STEM samples across all CPU cores.
pub fn generate_batch(config: &GenConfig) -> Vec<SyntheticSample> {
    let trace_mode = if config.difficulty.include_tir {
        TraceMode::Mixed
    } else {
        TraceMode::PureCoT
    };
    generate_batch_with(config, trace_mode, CurriculumProfile::Balanced)
}

/// Generate a verified batch with explicit trace mode (`PureCoT`/`Tir`/`Mixed`) and curriculum profile.
pub fn generate_batch_with(
    config: &GenConfig,
    trace_mode: TraceMode,
    curriculum: CurriculumProfile,
) -> Vec<SyntheticSample> {
    let raw: Vec<SyntheticSample> = (0..config.count)
        .into_par_iter()
        .map(|i| {
            let id = i as u64;
            for salt in 0u64..24 {
                let mut rng = SplitMix64::from_coords(
                    config.seed.wrapping_add(salt.wrapping_mul(0x517c_c1b7_2722_0a95)),
                    config.shard_id,
                    id,
                );
                if let Some(sample) = generate_one_v2(
                    id,
                    config.domain,
                    &config.difficulty,
                    trace_mode,
                    curriculum,
                    &mut rng,
                ) && sample.verified
                    && sample_matches_trace_mode(&sample, trace_mode)
                {
                    return sample;
                }
            }
            let mut rng = SplitMix64::from_coords(config.seed, config.shard_id, id ^ 0xface);
            fallback_sample(id, config.domain, &config.difficulty, trace_mode, &mut rng)
        })
        .collect();

    // Soft-enforce quota/dedup while always preserving requested batch length cleanly
    let mut tracker = QuotaTracker::new(((config.count / 12) as u64).max(8), config.count.max(1024));
    let mut out = Vec::with_capacity(raw.len());
    for (idx, item) in raw.into_iter().enumerate() {
        if tracker.try_accept(&item) {
            out.push(item);
        } else {
            // Re-roll once to maximize diversity on quota/dedup collision
            let mut rng = SplitMix64::from_coords(config.seed ^ 0x9999, config.shard_id, idx as u64);
            if let Some(alt) = generate_one_v2(
                idx as u64,
                config.domain,
                &config.difficulty,
                trace_mode,
                curriculum,
                &mut rng,
            ) && alt.verified
                && sample_matches_trace_mode(&alt, trace_mode)
                && sample_matches_domain(&alt, config.domain)
            {
                let _ = tracker.try_accept(&alt);
                out.push(alt);
            } else {
                out.push(item);
            }
        }
    }
    out
}

/// Online Hard-Example Mining: generate a targeted training batch weighted toward
/// failed rules and domains reported by `sft_rlvr_6l.py`.
pub fn mine_hard_examples(
    telemetry: &FailureTelemetry,
    base_config: &GenConfig,
) -> Vec<SyntheticSample> {
    let trace_mode = if base_config.difficulty.include_tir {
        TraceMode::Mixed
    } else {
        TraceMode::PureCoT
    };
    mine_hard_examples_with(telemetry, base_config, trace_mode, CurriculumProfile::Hard)
}

/// Online Hard-Example Mining with explicit trace mode and curriculum filtering.
pub fn mine_hard_examples_with(
    telemetry: &FailureTelemetry,
    base_config: &GenConfig,
    trace_mode: TraceMode,
    curriculum: CurriculumProfile,
) -> Vec<SyntheticSample> {
    let mut eff_diff = base_config.difficulty;
    eff_diff.include_tir = !matches!(trace_mode, TraceMode::PureCoT);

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
            for salt in 0u64..24 {
                let mut rng = SplitMix64::from_coords(
                    base_config
                        .seed
                        .wrapping_add(salt.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                    base_config.shard_id,
                    id,
                );
                let sample = if !weighted_tags.is_empty() && rng.chance(75) {
                    let tag = *rng.choose(&weighted_tags);
                    generate_for_tag_v2(id, tag, &eff_diff, trace_mode, &mut rng)
                } else {
                    let dom = if weighted_domains.is_empty() {
                        base_config.domain
                    } else {
                        *rng.choose(&weighted_domains)
                    };
                    generate_one_v2(
                        id,
                        dom,
                        &eff_diff,
                        trace_mode,
                        curriculum,
                        &mut rng,
                    )
                };
                if let Some(s) = sample
                    && s.verified
                    && sample_matches_trace_mode(&s, trace_mode)
                    && (!weighted_tags.is_empty()
                        || !weighted_domains.is_empty()
                        || sample_matches_domain(&s, base_config.domain))
                {
                    return s;
                }
            }
            let mut rng = SplitMix64::from_coords(base_config.seed, base_config.shard_id, id ^ 0xbeef);
            let fb_dom = if !weighted_domains.is_empty() {
                *rng.choose(&weighted_domains)
            } else {
                base_config.domain
            };
            fallback_sample(id, fb_dom, &eff_diff, trace_mode, &mut rng)
        })
        .collect()
}

/// Generate a verified batch strictly restricted to the requested `families` list
/// (preserving `trace_mode` and `curriculum`). When `families` is empty, delegates to
/// `generate_batch_with`.
pub fn generate_batch_for_families(
    config: &GenConfig,
    trace_mode: TraceMode,
    curriculum: CurriculumProfile,
    families: &[String],
) -> Vec<SyntheticSample> {
    if families.is_empty() {
        return generate_batch_with(config, trace_mode, curriculum);
    }
    let eff_diff = crate::config::DifficultyVec {
        include_tir: !matches!(trace_mode, TraceMode::PureCoT),
        ..config.difficulty
    };
    (0..config.count)
        .into_par_iter()
        .map(|i| {
            let id = i as u64;
            let primary_fam = &families[i % families.len()];
            for salt in 0u64..48 {
                let mut rng = SplitMix64::from_coords(
                    config
                        .seed
                        .wrapping_add(salt.wrapping_mul(0x517c_c1b7_2722_0a95)),
                    config.shard_id,
                    id,
                );
                let tier = pick_tier(curriculum, &mut rng);
                let fam = if salt < 32 {
                    primary_fam.as_str()
                } else {
                    families[(i + salt as usize) % families.len()].as_str()
                };
                if let Some(sample) =
                    generate_for_family_exact(id, fam, tier, &eff_diff, trace_mode, &mut rng)
                    && sample.verified
                    && sample_matches_trace_mode(&sample, trace_mode)
                {
                    return sample;
                }
            }
            let mut rng = SplitMix64::from_coords(config.seed, config.shard_id, id ^ 0xface);
            for offset in 0..families.len() {
                let fam = families[(i + offset) % families.len()].as_str();
                if let Some(sample) =
                    generate_for_family_exact(id, fam, 2, &eff_diff, trace_mode, &mut rng)
                    && sample.verified
                    && sample_matches_trace_mode(&sample, trace_mode)
                {
                    return sample;
                }
            }
            fallback_sample(id, config.domain, &eff_diff, trace_mode, &mut rng)
        })
        .collect()
}

/// Online Hard-Example Mining restricted to explicit `families` (plus telemetry weights
/// for matching families). When `families` is empty, delegates to `mine_hard_examples_with`.
pub fn mine_hard_examples_for_families(
    telemetry: &FailureTelemetry,
    base_config: &GenConfig,
    trace_mode: TraceMode,
    curriculum: CurriculumProfile,
    families: &[String],
) -> Vec<SyntheticSample> {
    if families.is_empty() {
        return mine_hard_examples_with(telemetry, base_config, trace_mode, curriculum);
    }
    let eff_diff = crate::config::DifficultyVec {
        include_tir: !matches!(trace_mode, TraceMode::PureCoT),
        ..base_config.difficulty
    };
    let mut weighted: Vec<&str> = Vec::new();
    for fam in families {
        let w = telemetry
            .failed_rules
            .iter()
            .find(|(r, _)| r == fam)
            .map_or(1, |(_, wt)| (*wt).clamp(1, 20) as usize);
        for _ in 0..w {
            weighted.push(fam.as_str());
        }
    }

    (0..base_config.count)
        .into_par_iter()
        .map(|i| {
            let id = i as u64;
            for salt in 0u64..48 {
                let mut rng = SplitMix64::from_coords(
                    base_config
                        .seed
                        .wrapping_add(salt.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                    base_config.shard_id,
                    id,
                );
                let fam = if salt == 0 {
                    families[i % families.len()].as_str()
                } else {
                    *rng.choose(&weighted)
                };
                let tier = pick_tier(curriculum, &mut rng);
                if let Some(sample) =
                    generate_for_family_exact(id, fam, tier, &eff_diff, trace_mode, &mut rng)
                    && sample.verified
                    && sample_matches_trace_mode(&sample, trace_mode)
                {
                    return sample;
                }
            }
            let mut rng = SplitMix64::from_coords(base_config.seed, base_config.shard_id, id ^ 0xbeef);
            for offset in 0..families.len() {
                let fam = families[(i + offset) % families.len()].as_str();
                if let Some(sample) =
                    generate_for_family_exact(id, fam, 2, &eff_diff, trace_mode, &mut rng)
                    && sample.verified
                    && sample_matches_trace_mode(&sample, trace_mode)
                {
                    return sample;
                }
            }
            fallback_sample(id, base_config.domain, &eff_diff, trace_mode, &mut rng)
        })
        .collect()
}
