use std::collections::HashSet;

use crate::config::{DifficultyVec, SyntheticSample, TraceMode};
use crate::families::generate_for_family_exact;
use crate::quota::prompt_fingerprint;
use crate::rng::SplitMix64;

/// Generate `count` (clamped to `5..=10`, or `6` if `count == 0`) zero-copy,
/// 100%-verified untutored (`PureCoT`) drill problems targeting `(family_or_rule, difficulty_tier)`.
/// Excludes every prompt whose 64-bit FNV-1a fingerprint appears in `exclude_prompt_fps`
/// and guarantees intra-batch uniqueness.
pub fn generate_drill(
    family_or_rule: &str,
    difficulty_tier: u8,
    count: usize,
    seed: u64,
    exclude_prompt_fps: &[u64],
) -> Vec<SyntheticSample> {
    let target = if count == 0 { 6 } else { count.clamp(5, 10) };
    let tier = difficulty_tier.clamp(1, 5);
    let diff = DifficultyVec {
        depth: tier,
        include_backtrack: false,
        include_tir: false,
        ..DifficultyVec::default()
    };

    let mut seen: HashSet<u64> = HashSet::with_capacity(exclude_prompt_fps.len() + target);
    for &fp in exclude_prompt_fps {
        seen.insert(fp);
    }

    let mut out = Vec::with_capacity(target);
    let max_attempts = (target as u64) * 120;
    for attempt in 0..max_attempts {
        if out.len() >= target {
            break;
        }
        let mut rng = SplitMix64::from_coords(
            seed.wrapping_add(attempt.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            0xD111,
            attempt,
        );
        if let Some(mut sample) = generate_for_family_exact(
            out.len() as u64,
            family_or_rule,
            tier,
            &diff,
            TraceMode::PureCoT,
            &mut rng,
        ) && sample.verified
            && !sample.response.contains("<c>")
            && !sample.response.contains("<r>")
        {
            let fp = prompt_fingerprint(&sample.prompt);
            if seen.insert(fp) {
                sample.id = out.len() as u64;
                out.push(sample);
            }
        }
    }

    // Fallback with wider tag variations only if an ultra-narrow seed ran short
    let mut fallback_idx = 0u64;
    while out.len() < target && fallback_idx < 200 {
        fallback_idx += 1;
        let mut rng = SplitMix64::from_coords(seed ^ 0x55AA_1234, 0xD222, fallback_idx);
        if let Some(mut sample) = generate_for_family_exact(
            out.len() as u64,
            "AlgebraicMismatch",
            tier,
            &diff,
            TraceMode::PureCoT,
            &mut rng,
        ) && sample.verified
            && !sample.response.contains("<c>")
        {
            let fp = prompt_fingerprint(&sample.prompt);
            if seen.insert(fp) {
                sample.id = out.len() as u64;
                out.push(sample);
            }
        }
    }

    out
}

/// Variant of `generate_drill` that rotates across an explicit `families` allow-list.
/// When `families` is empty, behaves identically to `generate_drill`.
pub fn generate_drill_for_families(
    family_or_rule: &str,
    difficulty_tier: u8,
    count: usize,
    seed: u64,
    exclude_prompt_fps: &[u64],
    families: &[String],
) -> Vec<SyntheticSample> {
    if families.is_empty() {
        return generate_drill(family_or_rule, difficulty_tier, count, seed, exclude_prompt_fps);
    }
    let target = if count == 0 { 6 } else { count.clamp(5, 10) };
    let tier = difficulty_tier.clamp(1, 5);
    let diff = DifficultyVec {
        depth: tier,
        include_backtrack: false,
        include_tir: false,
        ..DifficultyVec::default()
    };

    let mut seen: HashSet<u64> = HashSet::with_capacity(exclude_prompt_fps.len() + target);
    for &fp in exclude_prompt_fps {
        seen.insert(fp);
    }

    let mut out = Vec::with_capacity(target);
    let max_attempts = (target as u64) * 160;
    for attempt in 0..max_attempts {
        if out.len() >= target {
            break;
        }
        let fam = families[(attempt as usize) % families.len()].as_str();
        let mut rng = SplitMix64::from_coords(
            seed.wrapping_add(attempt.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            0xD111,
            attempt,
        );
        if let Some(mut sample) = generate_for_family_exact(
            out.len() as u64,
            fam,
            tier,
            &diff,
            TraceMode::PureCoT,
            &mut rng,
        ) && sample.verified
            && !sample.response.contains("<c>")
            && !sample.response.contains("<r>")
        {
            let fp = prompt_fingerprint(&sample.prompt);
            if seen.insert(fp) {
                sample.id = out.len() as u64;
                out.push(sample);
            }
        }
    }
    out
}
