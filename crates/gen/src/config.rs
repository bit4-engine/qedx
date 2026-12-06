use qedx_core::Verbosity;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    Math,
    Physics,
    Chemistry,
    Mixed,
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
            verbosity: Verbosity::Compact,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticSample {
    pub id: u64,
    pub domain: &'static str,
    pub style: &'static str,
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

    pub fn to_jsonl(&self) -> String {
        let tags_json: Vec<String> = self
            .rule_tags
            .iter()
            .map(|t| format!("\"{}\"", json_escape(t)))
            .collect();
        format!(
            "{{\"id\":{},\"domain\":\"{}\",\"style\":\"{}\",\"rule_tags\":[{}],\"prompt\":\"{}\",\"response\":\"{}\",\"final_answer\":\"{}\",\"verified\":{}}}",
            self.id,
            json_escape(self.domain),
            json_escape(self.style),
            tags_json.join(","),
            json_escape(&self.prompt),
            json_escape(&self.response),
            json_escape(&self.final_answer),
            self.verified
        )
    }
}

/// Failure telemetry fed back from RLVR/PRM loops for Online Hard-Example Mining.
#[derive(Debug, Clone, Default)]
pub struct FailureTelemetry {
    pub failed_rules: Vec<(String, u32)>,
    pub failed_domains: Vec<(String, u32)>,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}
