use qedx_core::{ExactRat, ExprArena, ExprId};
use qedx_parse::{FormatKind, format_expr};

use crate::config::{AnswerStyle, SyntheticSample, TraceMode, TraceStyle, estimate_tokens};
use crate::rng::SplitMix64;

#[inline]
pub fn should_emit_tir(trace_mode: TraceMode, mixed_pct: u8, rng: &mut SplitMix64) -> bool {
    match trace_mode {
        TraceMode::Tir => true,
        TraceMode::Mixed => rng.chance(mixed_pct),
        TraceMode::PureCoT => false,
    }
}

#[inline]
pub fn sample_matches_trace_mode(sample: &SyntheticSample, trace_mode: TraceMode) -> bool {
    match trace_mode {
        TraceMode::Tir => {
            sample.response.contains("<c>")
                && (sample.response.contains("</c><r>") || sample.response.contains("</c><err"))
        }
        TraceMode::PureCoT => {
            !sample.response.contains("<c>")
                && !sample.response.contains("<r>")
                && !sample.response.contains("<err")
        }
        TraceMode::Mixed => true,
    }
}

/// Answer closing distribution locked to 41% Natural / 41% Labeled / 18% Boxed.
pub fn pick_answer_style(rng: &mut SplitMix64) -> AnswerStyle {
    match rng.next_u64() % 100 {
        0..=40 => AnswerStyle::Natural,
        41..=81 => AnswerStyle::Labeled,
        _ => AnswerStyle::Boxed,
    }
}

fn is_verdict_answer(answer: &str) -> bool {
    let prefixes = [
        "Valid",
        "Invalid",
        "Equivalent",
        "Not equivalent",
        "Equal ",
        "False",
        "True",
        "NoRealSolution",
        "NoSolution",
        "Singular",
        "UnitMismatch",
        "Unbalanceable",
    ];
    prefixes.iter().any(|p| answer.starts_with(p))
        || answer.contains("non-negative")
        || answer.contains("Underdamped")
        || answer.contains("Overdamped")
        || answer.contains("CriticallyDamped")
}

pub fn format_conclusion(answer: &str, style: AnswerStyle, rng: &mut SplitMix64) -> String {
    match style {
        AnswerStyle::Natural => {
            if is_verdict_answer(answer) {
                match rng.next_u64() % 3 {
                    0 => format!("Conclusion: {answer}."),
                    1 => format!("Therefore, {answer}."),
                    _ => format!("Hence, {answer}."),
                }
            } else {
                match rng.next_u64() % 4 {
                    0 => format!("Therefore, {answer}."),
                    1 => format!("Hence, the result is {answer}."),
                    2 => format!("So we obtain {answer}."),
                    _ => format!("Thus the answer is {answer}."),
                }
            }
        }
        AnswerStyle::Labeled => match rng.next_u64() % 3 {
            0 => format!("Answer: {answer}"),
            1 => format!("Final answer: {answer}"),
            _ => format!("Result: {answer}"),
        },
        AnswerStyle::Boxed => format!("\\boxed{{{answer}}}"),
    }
}

pub fn pick_var(rng: &mut SplitMix64) -> &'static str {
    const VARS: [&str; 8] = ["x", "t", "u", "n", "k", "y", "s", "w"];
    VARS[(rng.next_u64() as usize) % VARS.len()]
}

pub fn maybe_latex_expr(arena: &ExprArena, id: ExprId, rng: &mut SplitMix64) -> String {
    if rng.chance(35) {
        format!("${}$", format_expr(arena, id, FormatKind::LaTeX))
    } else {
        format_expr(arena, id, FormatKind::Plain)
    }
}

/// Format `(v - r)` cleanly without double signs or `- (-3)`.
pub fn fmt_shift(v: &str, r: i64) -> String {
    if r == 0 {
        v.to_string()
    } else if r > 0 {
        format!("{v} - {r}")
    } else {
        format!("{v} + {}", -r)
    }
}

/// Cleanly format polynomial terms from highest degree to constant.
pub fn format_poly_terms(terms: &[(i64, String)]) -> String {
    let mut out = String::new();
    for (coeff, var_part) in terms {
        if *coeff == 0 {
            continue;
        }
        let abs_c = coeff.unsigned_abs();
        let neg = *coeff < 0;
        let term_body = if var_part.is_empty() {
            abs_c.to_string()
        } else if abs_c == 1 {
            var_part.clone()
        } else {
            format!("{abs_c}*{var_part}")
        };
        if out.is_empty() {
            if neg {
                out.push('-');
            }
            out.push_str(&term_body);
        } else if neg {
            out.push_str(" - ");
            out.push_str(&term_body);
        } else {
            out.push_str(" + ");
            out.push_str(&term_body);
        }
    }
    if out.is_empty() {
        String::from("0")
    } else {
        out
    }
}

/// Format `a*v + b` cleanly (e.g. `n + 4`, `-x - 3`, `5*w`).
pub fn fmt_linear(a: i64, b: i64, v: &str) -> String {
    format_poly_terms(&[(a, v.to_string()), (b, String::new())])
}

/// Format `a*v^2 + b*v + c` cleanly (e.g. `w^2 + 6*w + 13`, `x^2 - 11*x + 24`).
pub fn fmt_quad(a: i64, b: i64, c: i64, v: &str) -> String {
    format_poly_terms(&[
        (a, format!("{v}^2")),
        (b, v.to_string()),
        (c, String::new()),
    ])
}

/// Format `v^3 + c2*v^2 + c1*v + c0` cleanly.
pub fn fmt_cubic(c2: i64, c1: i64, c0: i64, v: &str) -> String {
    format_poly_terms(&[
        (1, format!("{v}^3")),
        (c2, format!("{v}^2")),
        (c1, v.to_string()),
        (c0, String::new()),
    ])
}

/// Exact terminating decimal representation for `p / q` when `q = 2^a * 5^b` (`a <= 9, b <= 6`).
pub fn fmt_exact_decimal(p: i64, q: i64) -> Option<String> {
    if q <= 0 {
        return None;
    }
    let mut rem = q;
    let mut c2 = 0u32;
    let mut c5 = 0u32;
    while rem % 2 == 0 {
        rem /= 2;
        c2 += 1;
    }
    while rem % 5 == 0 {
        rem /= 5;
        c5 += 1;
    }
    if rem != 1 || c2 > 9 || c5 > 6 {
        return None;
    }
    let digits = c2.max(c5);
    if digits == 0 {
        return Some(p.to_string());
    }
    let mul = 2_i128.pow(digits - c2) * 5_i128.pow(digits - c5);
    let scaled = i128::from(p).abs() * mul;
    let scale10 = 10_i128.pow(digits);
    let int_part = scaled / scale10;
    let frac_part = scaled % scale10;
    let sign = if p < 0 && scaled > 0 { "-" } else { "" };
    if frac_part == 0 {
        return Some(format!("{sign}{int_part}"));
    }
    let frac_raw = format!("{frac_part:0width$}", width = digits as usize);
    let frac_trimmed = frac_raw.trim_end_matches('0');
    Some(format!("{sign}{int_part}.{frac_trimmed}"))
}

/// Format exact rational with terminating decimal equivalent when non-integer (e.g. `6519/100 (= 65.19)`).
pub fn fmt_rat_with_decimal(r: &ExactRat) -> String {
    let s = r.to_string();
    if let Some((n_s, d_s)) = s.split_once('/')
        && let (Ok(n), Ok(d)) = (n_s.parse::<i64>(), d_s.parse::<i64>())
        && let Some(dec) = fmt_exact_decimal(n, d)
    {
        return format!("{s} (= {dec})");
    }
    s
}

#[allow(clippy::too_many_arguments)]
pub fn build_sample(
    id: u64,
    domain: &'static str,
    family: &'static str,
    difficulty_tier: u8,
    style: TraceStyle,
    template_id: u16,
    rule_tags: Vec<String>,
    prompt: String,
    body_steps: String,
    final_answer: String,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let ans_style = if matches!(style, TraceStyle::Tir | TraceStyle::TirErrorRecovery) {
        AnswerStyle::Boxed
    } else {
        pick_answer_style(rng)
    };
    let closing = format_conclusion(&final_answer, ans_style, rng);
    let cleaned_body = if matches!(style, TraceStyle::Tir | TraceStyle::TirErrorRecovery) {
        body_steps.trim_end().trim_end_matches(';').trim_end()
    } else {
        body_steps.trim_end()
    };
    let response = if cleaned_body.is_empty() {
        closing
    } else {
        format!("{cleaned_body}\n{closing}")
    };
    let approx_tokens = estimate_tokens(&prompt) + estimate_tokens(&response) + 6;
    SyntheticSample {
        id,
        domain,
        family,
        difficulty_tier,
        style: style.as_str(),
        template_id,
        answer_style: ans_style.as_str(),
        approx_tokens,
        rule_tags,
        prompt,
        response,
        final_answer,
        verified: true,
    }
}
