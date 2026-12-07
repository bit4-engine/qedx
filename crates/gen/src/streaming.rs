use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use rayon::prelude::*;

use crate::config::{
    Compression, DifficultyVec, OutputFormat, StreamGenConfig, SyntheticSample, TraceMode,
    json_escape,
};
use crate::families::{generate_for_family_exact, generate_for_tag_v2, generate_one_v2};
use crate::format_helpers::sample_matches_trace_mode;
use crate::quota::QuotaTracker;
use crate::rng::SplitMix64;

#[derive(Debug, Clone)]
pub struct StreamManifest {
    pub out_dir: String,
    pub total_samples: u64,
    pub total_approx_tokens: u64,
    pub shards: Vec<String>,
    pub elapsed_secs: f64,
    pub tokens_per_sec: f64,
    pub dedup_rejects: u64,
    pub quota_rejects: u64,
    pub dedup_rejects_by_family: BTreeMap<String, u64>,
    pub by_domain: BTreeMap<String, u64>,
    pub by_family: BTreeMap<String, u64>,
    pub by_tier: BTreeMap<u8, u64>,
    pub by_answer_style: BTreeMap<String, u64>,
    pub by_style: BTreeMap<String, u64>,
}

enum ShardSink {
    Plain(BufWriter<File>),
    Zstd(zstd::stream::write::Encoder<'static, BufWriter<File>>),
}

impl ShardSink {
    fn open(path: &PathBuf, comp: Compression) -> io::Result<Self> {
        let f = File::create(path)?;
        let bw = BufWriter::with_capacity(256 * 1024, f);
        match comp {
            Compression::Zstd => {
                let enc = zstd::stream::write::Encoder::new(bw, 3)?;
                Ok(Self::Zstd(enc))
            }
            Compression::None => Ok(Self::Plain(bw)),
        }
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        match self {
            Self::Plain(w) => w.write_all(bytes),
            Self::Zstd(w) => w.write_all(bytes),
        }
    }

    fn finish(self) -> io::Result<()> {
        match self {
            Self::Plain(mut w) => w.flush(),
            Self::Zstd(w) => {
                let mut inner = w.finish()?;
                inner.flush()
            }
        }
    }
}

fn shard_filename(shard_id: u32, fmt: OutputFormat, comp: Compression) -> String {
    let base = match fmt {
        OutputFormat::Textbook => format!("shard_{shard_id:05}.txt"),
        OutputFormat::ChatMl => format!("shard_{shard_id:05}.chatml"),
        OutputFormat::Jsonl => format!("shard_{shard_id:05}.jsonl"),
    };
    match comp {
        Compression::Zstd => format!("{base}.zst"),
        Compression::None => base,
    }
}

/// Stream verified high-entropy STEM data directly to zstd-compressed (or plain) shards with `O(1)` RAM.
pub fn generate_stream(cfg: &StreamGenConfig) -> io::Result<StreamManifest> {
    let t0 = Instant::now();
    fs::create_dir_all(&cfg.out_dir)?;

    let est_samples = (cfg.target_tokens / 110).max(1_000);
    let max_per_bucket = (est_samples / 45).max(1_000);
    let mut tracker = QuotaTracker::new(max_per_bucket, 4_000_000);
    if est_samples > 10_000 {
        tracker.set_family_cap("chem_balance_dense", 450);
        tracker.set_family_cap("phys_dimcheck", 300);
    }

    let chunk_size = cfg.chunk_size.clamp(64, 65_536);
    let diff = DifficultyVec {
        include_tir: cfg.trace_mode != TraceMode::PureCoT,
        ..DifficultyVec::default()
    };

    let mut cur_shard = cfg.start_shard_id;
    let mut cur_shard_tokens: u64 = 0;
    let mut shards_written: Vec<String> = Vec::new();

    let first_name = shard_filename(cur_shard, cfg.format, cfg.compression);
    let mut sink = Some(ShardSink::open(
        &PathBuf::from(&cfg.out_dir).join(&first_name),
        cfg.compression,
    )?);
    shards_written.push(first_name);

    let mut global_idx: u64 = 0;
    let max_iterations = est_samples.saturating_mul(8) / (chunk_size as u64) + 64;
    let mut iter_count = 0u64;

    while tracker.total_tokens < cfg.target_tokens {
        if let Some(max_s) = cfg.max_samples
            && tracker.total_accepted >= max_s
        {
            break;
        }
        if iter_count >= max_iterations {
            break;
        }
        iter_count += 1;

        let base_idx = global_idx;
        global_idx += chunk_size as u64;

        let chunk: Vec<SyntheticSample> = (0..chunk_size)
            .into_par_iter()
            .map(|offset| {
                let id = base_idx + (offset as u64);
                for salt in 0u64..24 {
                    let mut rng = SplitMix64::from_coords(
                        cfg.seed.wrapping_add(salt.wrapping_mul(0x517c_c1b7_2722_0a95)),
                        cur_shard,
                        id,
                    );
                    if let Some(s) =
                        generate_one_v2(id, cfg.domain, &diff, cfg.trace_mode, cfg.curriculum, &mut rng)
                        && s.verified
                        && sample_matches_trace_mode(&s, cfg.trace_mode)
                    {
                        return s;
                    }
                }
                let mut rng = SplitMix64::from_coords(cfg.seed, cur_shard, id ^ 0xface);
                if cfg.trace_mode == TraceMode::Tir {
                    generate_for_family_exact(id, "diff_dense", diff.depth, &diff, TraceMode::Tir, &mut rng)
                        .expect("diff_dense TIR fallback succeeds")
                } else {
                    generate_for_tag_v2(id, "quadratic", &diff, cfg.trace_mode, &mut rng)
                        .expect("quadratic fallback always succeeds")
                }
            })
            .collect();

        for sample in chunk {
            if !tracker.try_accept(&sample) {
                continue;
            }
            if cur_shard_tokens >= cfg.shard_tokens {
                if let Some(old) = sink.take() {
                    old.finish()?;
                }
                cur_shard = cur_shard.wrapping_add(1);
                cur_shard_tokens = 0;
                let next_name = shard_filename(cur_shard, cfg.format, cfg.compression);
                sink = Some(ShardSink::open(
                    &PathBuf::from(&cfg.out_dir).join(&next_name),
                    cfg.compression,
                )?);
                shards_written.push(next_name);
            }

            let rendered = sample.render(cfg.format);
            if let Some(w) = sink.as_mut() {
                w.write_all(rendered.as_bytes())?;
                match cfg.format {
                    OutputFormat::Textbook | OutputFormat::ChatMl => w.write_all(b"\n\n")?,
                    OutputFormat::Jsonl => w.write_all(b"\n")?,
                }
            }
            cur_shard_tokens += u64::from(sample.approx_tokens);

            if tracker.total_tokens >= cfg.target_tokens {
                break;
            }
            if let Some(max_s) = cfg.max_samples
                && tracker.total_accepted >= max_s
            {
                break;
            }
        }
    }

    if let Some(last) = sink.take() {
        last.finish()?;
    }

    let elapsed_secs = t0.elapsed().as_secs_f64().max(1e-6);
    let tokens_per_sec = (tracker.total_tokens as f64) / elapsed_secs;

    let manifest = StreamManifest {
        out_dir: cfg.out_dir.clone(),
        total_samples: tracker.total_accepted,
        total_approx_tokens: tracker.total_tokens,
        shards: shards_written,
        elapsed_secs,
        tokens_per_sec,
        dedup_rejects: tracker.dedup_rejects,
        quota_rejects: tracker.quota_rejects,
        dedup_rejects_by_family: tracker
            .dedup_rejects_by_family
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
        by_domain: tracker.by_domain.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        by_family: tracker.by_family.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        by_tier: tracker.by_tier,
        by_answer_style: tracker
            .by_answer_style
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
        by_style: tracker.by_style.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
    };

    write_manifest_json(&PathBuf::from(&cfg.out_dir).join("manifest.json"), &manifest)?;
    Ok(manifest)
}

fn fmt_map_str(m: &BTreeMap<String, u64>) -> String {
    let items: Vec<String> = m
        .iter()
        .map(|(k, v)| format!("\"{}\":{v}", json_escape(k)))
        .collect();
    format!("{{{}}}", items.join(","))
}

fn fmt_map_u8(m: &BTreeMap<u8, u64>) -> String {
    let items: Vec<String> = m
        .iter()
        .map(|(k, v)| format!("\"tier_{k}\":{v}"))
        .collect();
    format!("{{{}}}", items.join(","))
}

fn write_manifest_json(path: &PathBuf, m: &StreamManifest) -> io::Result<()> {
    let shards_json: Vec<String> = m
        .shards
        .iter()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .collect();
    let body = format!(
        "{{\n  \"total_samples\": {},\n  \"total_approx_tokens\": {},\n  \"elapsed_secs\": {:.3},\n  \"tokens_per_sec\": {:.1},\n  \"dedup_rejects\": {},\n  \"quota_rejects\": {},\n  \"dedup_rejects_by_family\": {},\n  \"shards\": [{}],\n  \"by_domain\": {},\n  \"by_tier\": {},\n  \"by_answer_style\": {},\n  \"by_style\": {},\n  \"by_family\": {}\n}}\n",
        m.total_samples,
        m.total_approx_tokens,
        m.elapsed_secs,
        m.tokens_per_sec,
        m.dedup_rejects,
        m.quota_rejects,
        fmt_map_str(&m.dedup_rejects_by_family),
        shards_json.join(", "),
        fmt_map_str(&m.by_domain),
        fmt_map_u8(&m.by_tier),
        fmt_map_str(&m.by_answer_style),
        fmt_map_str(&m.by_style),
        fmt_map_str(&m.by_family),
    );
    fs::write(path, body)
}
