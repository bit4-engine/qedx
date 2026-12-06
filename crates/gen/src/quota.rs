use std::collections::{BTreeMap, HashMap, HashSet};

use crate::config::SyntheticSample;

/// Bounded-memory 2-generation sliding-window deduplication & `(family, difficulty_tier, template_id)` quota controller.
#[derive(Debug)]
pub struct QuotaTracker {
    pub max_per_bucket: u64,
    pub half_window: usize,
    bucket_counts: HashMap<(&'static str, u8, u16), u64>,
    family_caps: HashMap<&'static str, u64>,
    cur_hashes: HashSet<u64>,
    prev_hashes: HashSet<u64>,
    pub total_seen: u64,
    pub total_accepted: u64,
    pub total_tokens: u64,
    pub dedup_rejects: u64,
    pub quota_rejects: u64,
    pub dedup_rejects_by_family: BTreeMap<&'static str, u64>,
    pub by_domain: BTreeMap<&'static str, u64>,
    pub by_family: BTreeMap<&'static str, u64>,
    pub by_tier: BTreeMap<u8, u64>,
    pub by_answer_style: BTreeMap<&'static str, u64>,
    pub by_style: BTreeMap<&'static str, u64>,
}

impl QuotaTracker {
    pub fn new(max_per_bucket: u64, max_seen_window: usize) -> Self {
        Self {
            max_per_bucket: max_per_bucket.max(1),
            half_window: (max_seen_window / 2).max(512),
            bucket_counts: HashMap::new(),
            family_caps: HashMap::new(),
            cur_hashes: HashSet::new(),
            prev_hashes: HashSet::new(),
            total_seen: 0,
            total_accepted: 0,
            total_tokens: 0,
            dedup_rejects: 0,
            quota_rejects: 0,
            dedup_rejects_by_family: BTreeMap::new(),
            by_domain: BTreeMap::new(),
            by_family: BTreeMap::new(),
            by_tier: BTreeMap::new(),
            by_answer_style: BTreeMap::new(),
            by_style: BTreeMap::new(),
        }
    }

    pub fn set_family_cap(&mut self, family: &'static str, max_count: u64) {
        self.family_caps.insert(family, max_count);
    }

    /// Decide whether `sample` passes verification, exact prompt dedup, family cap, and `(family, tier, template)` quota.
    pub fn try_accept(&mut self, sample: &SyntheticSample) -> bool {
        self.total_seen += 1;
        if !sample.verified {
            return false;
        }

        if let Some(&cap) = self.family_caps.get(sample.family) {
            let fam_cnt = self.by_family.get(sample.family).copied().unwrap_or(0);
            if fam_cnt >= cap {
                self.quota_rejects += 1;
                return false;
            }
        }

        let fp = prompt_fingerprint(&sample.prompt);
        if self.cur_hashes.contains(&fp) || self.prev_hashes.contains(&fp) {
            self.dedup_rejects += 1;
            *self
                .dedup_rejects_by_family
                .entry(sample.family)
                .or_insert(0) += 1;
            return false;
        }

        let key = (sample.family, sample.difficulty_tier, sample.template_id);
        let bucket = self.bucket_counts.entry(key).or_insert(0);
        if *bucket >= self.max_per_bucket {
            self.quota_rejects += 1;
            return false;
        }
        *bucket += 1;

        if self.cur_hashes.len() >= self.half_window {
            self.prev_hashes = std::mem::take(&mut self.cur_hashes);
        }
        self.cur_hashes.insert(fp);

        self.total_accepted += 1;
        self.total_tokens += u64::from(sample.approx_tokens);
        *self.by_domain.entry(sample.domain).or_insert(0) += 1;
        *self.by_family.entry(sample.family).or_insert(0) += 1;
        *self.by_tier.entry(sample.difficulty_tier).or_insert(0) += 1;
        *self.by_answer_style.entry(sample.answer_style).or_insert(0) += 1;
        *self.by_style.entry(sample.style).or_insert(0) += 1;
        true
    }
}

/// Canonical 64-bit FNV-1a fingerprint ignoring redundant outer ASCII whitespace.
pub fn prompt_fingerprint(prompt: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut prev_space = true;
    for b in prompt.trim().bytes() {
        let is_ws = b.is_ascii_whitespace();
        if is_ws {
            if prev_space {
                continue;
            }
            prev_space = true;
            h ^= u64::from(b' ');
            h = h.wrapping_mul(0x0100_0000_01b3);
        } else {
            prev_space = false;
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}
