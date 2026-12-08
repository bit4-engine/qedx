use qedx_core::Verbosity;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    Math,
    Physics,
    Chemistry,
    Mixed,
}

impl Domain {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Math => "math",
            Self::Physics => "physics",
            Self::Chemistry => "chemistry",
            Self::Mixed => "mixed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceStyle {
    DirectCoT,
    MultiPath,
    Backtrack,
    Tir,
    TirErrorRecovery,
    ProofAndRefutation,
    Unsolvable,
}

impl TraceStyle {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectCoT => "direct_cot",
            Self::MultiPath => "multi_path",
            Self::Backtrack => "backtrack",
            Self::Tir => "tir",
            Self::TirErrorRecovery => "tir_error_recovery",
            Self::ProofAndRefutation => "proof_and_refutation",
            Self::Unsolvable => "unsolvable",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Textbook,
    ChatMl,
    Jsonl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceMode {
    PureCoT,
    Tir,
    Mixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurriculumProfile {
    Easy,
    Pretrain,
    Balanced,
    Hard,
    Grad,
}

impl CurriculumProfile {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Easy => "easy",
            Self::Pretrain => "pretrain",
            Self::Balanced => "balanced",
            Self::Hard => "hard",
            Self::Grad => "grad",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnswerStyle {
    Natural,
    Labeled,
    Boxed,
}

impl AnswerStyle {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Natural => "natural",
            Self::Labeled => "labeled",
            Self::Boxed => "boxed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    Zstd,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DifficultyVec {
    pub depth: u8,
    pub bit_width: u8,
    pub include_backtrack: bool,
    pub include_tir: bool,
    pub verbosity: Verbosity,
}

impl Default for DifficultyVec {
    fn default() -> Self {
        Self {
            depth: 2,
            bit_width: 16,
            include_backtrack: true,
            include_tir: true,
            verbosity: Verbosity::Pedagogic,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenConfig {
    pub seed: u64,
    pub shard_id: u32,
    pub count: usize,
    pub domain: Domain,
    pub difficulty: DifficultyVec,
}

impl Default for GenConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            shard_id: 0,
            count: 32,
            domain: Domain::Mixed,
            difficulty: DifficultyVec::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct StreamGenConfig {
    pub out_dir: String,
    pub seed: u64,
    pub start_shard_id: u32,
    pub target_tokens: u64,
    pub shard_tokens: u64,
    pub chunk_size: usize,
    pub domain: Domain,
    pub format: OutputFormat,
    pub trace_mode: TraceMode,
    pub curriculum: CurriculumProfile,
    pub compression: Compression,
    pub max_samples: Option<u64>,
}

impl Default for StreamGenConfig {
    fn default() -> Self {
        Self {
            out_dir: String::from("./qedx_stream_out"),
            seed: 42,
            start_shard_id: 0,
            target_tokens: 10_000_000,
            shard_tokens: 5_000_000,
            chunk_size: 16_384,
            domain: Domain::Mixed,
            format: OutputFormat::Textbook,
            trace_mode: TraceMode::PureCoT,
            curriculum: CurriculumProfile::Balanced,
            compression: Compression::Zstd,
            max_samples: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticSample {
    pub id: u64,
    pub domain: &'static str,
    pub family: &'static str,
    pub difficulty_tier: u8,
    pub style: &'static str,
    pub template_id: u16,
    pub answer_style: &'static str,
    pub approx_tokens: u32,
    pub rule_tags: Vec<String>,
    pub prompt: String,
    pub response: String,
    pub final_answer: String,
    pub verified: bool,
}

impl SyntheticSample {
    pub fn to_chatml(&self) -> String {
        format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{}<|im_end|>",
            self.prompt, self.response
        )
    }

    pub fn to_textbook(&self) -> String {
        let (q_hdr, a_hdr) = match self.id % 4 {
            0 => ("Problem:", "Solution:"),
            1 => ("Example.", "Derivation:"),
            2 => ("Exercise:", "Steps:"),
            _ => ("Task:", "Work:"),
        };
        format!("{q_hdr} {}\n{a_hdr}\n{}", self.prompt, self.response)
    }

    pub fn to_jsonl(&self) -> String {
        let tags_json: Vec<String> = self
            .rule_tags
            .iter()
            .map(|t| format!("\"{}\"", json_escape(t)))
            .collect();
        format!(
            "{{\"id\":{},\"domain\":\"{}\",\"family\":\"{}\",\"difficulty_tier\":{},\"style\":\"{}\",\"template_id\":{},\"answer_style\":\"{}\",\"approx_tokens\":{},\"rule_tags\":[{}],\"prompt\":\"{}\",\"response\":\"{}\",\"final_answer\":\"{}\",\"verified\":{}}}",
            self.id,
            json_escape(self.domain),
            json_escape(self.family),
            self.difficulty_tier,
            json_escape(self.style),
            self.template_id,
            json_escape(self.answer_style),
            self.approx_tokens,
            tags_json.join(","),
            json_escape(&self.prompt),
            json_escape(&self.response),
            json_escape(&self.final_answer),
            self.verified
        )
    }

    pub fn render(&self, format: OutputFormat) -> String {
        match format {
            OutputFormat::Textbook => self.to_textbook(),
            OutputFormat::ChatMl => self.to_chatml(),
            OutputFormat::Jsonl => self.to_jsonl(),
        }
    }
}

/// Failure telemetry fed back from RLVR/PRM loops for Online Hard-Example Mining.
#[derive(Debug, Clone, Default)]
pub struct FailureTelemetry {
    pub failed_rules: Vec<(String, u32)>,
    pub failed_domains: Vec<(String, u32)>,
}

/// Calibrated STEM/math BPE token count approximation for streaming budget tracking.
pub fn estimate_tokens(text: &str) -> u32 {
    let base = (text.len() as f64 / 3.6).ceil() as u32;
    let ops = text
        .bytes()
        .filter(|b| matches!(b, b'+' | b'-' | b'*' | b'/' | b'^' | b'=' | b'{' | b'}' | b'\\'))
        .count() as u32;
    (base + ops / 4).max(1)
}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use core::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}
