use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use qedx_core::{Budget, ExprArena, ExprNode, RelOp, simplify_identities};
use qedx_parse::{ParseMode, parse_expr};

use crate::equiv::{is_equiv_expr, is_equiv_str};
use crate::eval::eval_f64_strict;

pub fn clean_candidate(s: &str) -> &str {
    let mut t = s.trim();
    t = t.trim_matches('$').trim();
    while let Some(stripped) = t
        .strip_suffix('.')
        .or_else(|| t.strip_suffix(','))
        .or_else(|| t.strip_suffix(';'))
    {
        t = stripped.trim();
    }
    t
}

pub fn is_known_math_word(w: &str) -> bool {
    matches!(
        w.to_ascii_lowercase().as_str(),
        "sin"
            | "cos"
            | "tan"
            | "cot"
            | "sec"
            | "csc"
            | "asin"
            | "acos"
            | "atan"
            | "sinh"
            | "cosh"
            | "tanh"
            | "sqrt"
            | "abs"
            | "exp"
            | "ln"
            | "log"
            | "pi"
            | "inf"
            | "alpha"
            | "beta"
            | "gamma"
            | "delta"
            | "theta"
            | "lambda"
            | "sigma"
            | "omega"
            | "phi"
            | "psi"
            | "frac"
            | "dfrac"
            | "tfrac"
            | "boxed"
            | "cdot"
            | "times"
            | "left"
            | "right"
            | "mod"
            | "in"
    )
}

pub fn is_plausible_math_candidate(s: &str, budget: &mut Budget) -> bool {
    let t = clean_candidate(s);
    if t.is_empty() {
        return false;
    }
    let has_signal = t.bytes().any(|b| {
        b.is_ascii_digit() || matches!(b, b'=' | b'+' | b'-' | b'*' | b'/' | b'^' | b'<' | b'>' | b'\\' | b'(')
    });
    if !has_signal && t.len() > 1 {
        return false;
    }

    // Reject English prose words that Lenient mode would join as implicit multiplication.
    let mut cur = String::new();
    for ch in t.chars() {
        if ch.is_ascii_alphabetic() {
            cur.push(ch);
        } else {
            if cur.len() >= 2 && !is_known_math_word(&cur) {
                return false;
            }
            cur.clear();
        }
    }
    if cur.len() >= 2 && !is_known_math_word(&cur) {
        return false;
    }

    let parse_target = if t.contains('%') {
        let Some(norm) = normalize_inline_percent(t) else {
            return false;
        };
        norm
    } else {
        t.to_string()
    };
    let mut arena = ExprArena::new();
    parse_expr(&parse_target, ParseMode::Lenient, &mut arena, budget).is_ok()
}

fn normalize_inline_percent(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + 8);
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'%' {
                out.push('(');
                out.push_str(&s[start..i]);
                out.push_str("/100)");
                i += 1;
            } else {
                out.push_str(&s[start..i]);
            }
        } else if bytes[i] == b'%' {
            return None;
        } else {
            let ch = s[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Some(out)
}

pub fn extract_delimited_spans(s: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    for (open, close) in [("$$", "$$"), ("\\(", "\\)"), ("\\[", "\\]"), ("$", "$")] {
        let mut rest = s;
        while let Some(start) = rest.find(open) {
            let after_open = &rest[start + open.len()..];
            if let Some(end) = after_open.find(close) {
                let inner = after_open[..end].trim();
                if !inner.is_empty() {
                    spans.push(inner);
                }
                rest = &after_open[end + close.len()..];
            } else {
                break;
            }
        }
    }
    spans
}

pub fn extract_embedded_equation(s: &str) -> Option<&str> {
    let eq_pos = s.rfind('=')?;
    extract_equation_at(s, eq_pos)
}

fn extract_equation_at(s: &str, eq_pos: usize) -> Option<&str> {
    if eq_pos == 0 || eq_pos + 1 >= s.len() {
        return None;
    }
    let bytes = s.as_bytes();
    let is_math_byte = |b: u8| -> bool {
        b.is_ascii_alphanumeric()
            || matches!(
                b,
                b' ' | b'+'
                    | b'-'
                    | b'*'
                    | b'/'
                    | b'^'
                    | b'('
                    | b')'
                    | b'{'
                    | b'}'
                    | b'.'
                    | b'\\'
                    | b'%'
                    | b'_'
                    | b'\''
            )
    };
    let mut l = eq_pos;
    while l > 0 && is_math_byte(bytes[l - 1]) {
        l -= 1;
    }
    let mut r = eq_pos + 1;
    let mut rhs_paren = 0i32;
    while r < bytes.len() && is_math_byte(bytes[r]) {
        if bytes[r] == b'(' {
            rhs_paren += 1;
        } else if bytes[r] == b')' {
            rhs_paren -= 1;
            if rhs_paren < 0 {
                break;
            }
        } else if bytes[r].is_ascii_alphabetic()
            && (r == eq_pos + 1
                || (!bytes[r - 1].is_ascii_alphanumeric() && bytes[r - 1] != b'_'))
        {
            let word_start = r;
            let mut word_end = r;
            while word_end < bytes.len() && bytes[word_end].is_ascii_alphabetic() {
                word_end += 1;
            }
            let word = &s[word_start..word_end];
            let followed_by_paren = bytes.get(word_end).copied() == Some(b'(');
            // Stop before English prose words (`and`, `or`, `so`, `with`, `where`, ...) on RHS
            // unless preceded tightly by a digit/operator/subscript inside e.g. `4ac`, `f(x)`, `R_eq`
            let preceded_tightly = word_start > eq_pos + 1
                && (bytes[word_start - 1].is_ascii_digit()
                    || matches!(bytes[word_start - 1], b'*' | b'/' | b'^' | b')' | b'_' | b'\''));
            if word.len() >= 2
                && !is_known_math_word(word)
                && !followed_by_paren
                && !preceded_tightly
            {
                r = word_start;
                break;
            }
        }
        r += 1;
    }
    if s[r..].trim_start().starts_with("(mod ")
        || s[r..].trim_start().starts_with('°')
        || s[..l].trim_end().ends_with('°')
    {
        return None;
    }
    let raw_slice = &s[l..r];
    if raw_slice.contains(" mod ")
        || raw_slice.contains("\\pmod")
        || raw_slice.contains("0b")
        || raw_slice.contains("0x")
    {
        return None;
    }
    if let Some((lhs_raw, rhs_raw)) = raw_slice.split_once('=') {
        let lhs_tokens: Vec<&str> = lhs_raw.split_whitespace().collect();
        let mut keep_from = lhs_tokens.len();
        for (idx, tok) in lhs_tokens.iter().enumerate().rev() {
            let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            if !tok.contains('_')
                && !tok.contains('\'')
                && clean.len() >= 2
                && clean.chars().all(|c| c.is_ascii_alphabetic())
                && !is_known_math_word(clean)
            {
                break;
            }
            keep_from = idx;
        }
        if keep_from < lhs_tokens.len() {
            let lhs_clean = lhs_tokens[keep_from..].join(" ");
            let rhs_clean = clean_candidate(rhs_raw);
            if !lhs_clean.is_empty() && !rhs_clean.is_empty() {
                let mut tok_idx = 0usize;
                let mut tok_off = None;
                let mut in_tok = false;
                for (b_idx, ch) in lhs_raw.char_indices() {
                    if ch.is_whitespace() {
                        if in_tok {
                            tok_idx += 1;
                            in_tok = false;
                        }
                    } else if !in_tok {
                        if tok_idx == keep_from {
                            tok_off = Some(b_idx);
                            break;
                        }
                        in_tok = true;
                    }
                }
                if let Some(off) = tok_off {
                    let start = l + off;
                    // Handle single-var multi-root list `"x = -13, 10"` cleanly without dropping `, 10`
                    let mut end_pos = r;
                    if lhs_tokens[keep_from..].len() == 1
                        && lhs_clean.len() <= 3
                        && lhs_clean.bytes().all(|b| b.is_ascii_alphabetic())
                        && bytes.get(end_pos).copied() == Some(b',')
                    {
                        let mut probe_r = end_pos;
                        while bytes.get(probe_r).copied() == Some(b',') {
                            let mut item_start = probe_r + 1;
                            while item_start < bytes.len() && bytes[item_start] == b' ' {
                                item_start += 1;
                            }
                            let mut item_end = item_start;
                            while item_end < bytes.len()
                                && (bytes[item_end].is_ascii_digit()
                                    || matches!(bytes[item_end], b'+' | b'-' | b'/' | b'*' | b'.')
                                    || (bytes[item_end] == b'i'
                                        && !bytes
                                            .get(item_end + 1)
                                            .is_some_and(u8::is_ascii_alphabetic)))
                            {
                                item_end += 1;
                            }
                            let next_tok = &s[item_start..item_end];
                            let after_is_delim = item_end >= bytes.len()
                                || matches!(bytes[item_end], b',' | b'\n' | b'\r' | b'.' | b';' | b' ');
                            if !next_tok.is_empty()
                                && after_is_delim
                                && (next_tok.bytes().any(|b| b.is_ascii_digit())
                                    || matches!(next_tok, "i" | "+i" | "-i"))
                                && !s[item_start..].starts_with(" mod ")
                            {
                                probe_r = item_end;
                                end_pos = item_end;
                            } else {
                                break;
                            }
                        }
                    }
                    let cand = clean_candidate(&s[start..end_pos]);
                    if parens_balanced(cand) {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}

fn parens_balanced(s: &str) -> bool {
    let mut depth = 0i32;
    for b in s.bytes() {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}

fn extract_all_embedded_equations(s: &str, budget: &mut Budget) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'='
            && !s[..i].ends_with('<')
            && !s[..i].ends_with('>')
            && !s[..i].ends_with('!')
            && !s[i + 1..].starts_with('>')
            && !s[i + 1..].starts_with('=')
        {
            // Bound search within the current clause around `=` so multiple `=` on a line don't merge.
            if let Some(cand) = extract_equation_at(s, i)
                && is_plausible_math_candidate(cand, budget)
            {
                let cand_str = cand.to_string();
                if !out.contains(&cand_str) {
                    out.push(cand_str);
                }
            }
        }
        i += 1;
    }
    out
}

pub fn strip_markdown_step_prefix(s: &str) -> &str {
    let mut t = s.trim();
    for bullet in ["- ", "* ", "• "] {
        if let Some(rest) = t.strip_prefix(bullet) {
            t = rest.trim();
        }
    }
    t = t.trim_start_matches('*').trim();
    let lower = t.to_ascii_lowercase();
    if lower.starts_with("step ")
        && let Some(colon) = t.find(':')
        && colon <= 14
    {
        t = t[colon + 1..].trim().trim_start_matches('*').trim();
    } else if let Some(dot) = t.find('.')
        && dot > 0
        && dot <= 3
        && t[..dot].bytes().all(|b| b.is_ascii_digit())
        && t.as_bytes().get(dot + 1).is_some_and(|b| b.is_ascii_whitespace())
    {
        t = t[dot + 1..].trim();
    }
    t
}

/// Extract a parseable algebraic expression or equation from a prose+math reasoning step.
pub fn extract_math_from_step(raw: &str, budget: &mut Budget) -> Option<String> {
    let raw = strip_markdown_step_prefix(raw);
    let cleaned = clean_candidate(raw);
    if is_plausible_math_candidate(cleaned, budget) {
        return Some(cleaned.to_string());
    }
    if let Some((lhs_eq, rhs_eq)) = cleaned.split_once('=')
        && !cleaned.contains("==")
        && lhs_eq.trim().len() <= 3
        && lhs_eq.trim().bytes().all(|b| b.is_ascii_alphabetic())
        && rhs_eq.contains(',')
    {
        let items: Vec<&str> = rhs_eq.split(',').map(str::trim).collect();
        if items.len() >= 2 && items.iter().all(|it| is_plausible_math_candidate(it, budget)) {
            let joined: Vec<String> = items
                .iter()
                .map(|it| format!("{} = {it}", lhs_eq.trim()))
                .collect();
            return Some(joined.join(" or "));
        }
    }

    for span in extract_delimited_spans(raw).into_iter().rev() {
        let cand = clean_candidate(span);
        if is_plausible_math_candidate(cand, budget) {
            return Some(cand.to_string());
        }
    }

    let lower = raw.to_ascii_lowercase();
    for conn in ["to get", "gives", "yields", "therefore", "thus", "hence", "=>", "->", ":"] {
        if let Some(pos) = lower.rfind(conn) {
            let tail = clean_candidate(&raw[pos + conn.len()..]);
            if is_plausible_math_candidate(tail, budget) {
                return Some(tail.to_string());
            }
        }
    }

    if let Some(eq_cand) = extract_embedded_equation(raw)
        && is_plausible_math_candidate(eq_cand, budget)
    {
        return Some(eq_cand.to_string());
    }

    None
}

/// Extract one or more mathematical statements from a prose/GSM8K/markdown/multi-line/chained step.
pub fn extract_all_math_from_step(raw: &str, budget: &mut Budget) -> Vec<String> {
    if raw.contains('\n') {
        let mut combined = Vec::new();
        for line in raw.lines() {
            let lt = line.trim();
            if lt.is_empty() {
                continue;
            }
            for item in extract_all_math_from_step(lt, budget) {
                if !combined.contains(&item) {
                    combined.push(item);
                }
            }
        }
        if !combined.is_empty() {
            return combined;
        }
    }

    let trimmed = strip_markdown_step_prefix(raw);

    // 1. Check for GSM8K calculator annotations `<<expr=val>>`
    let mut gsm8k_found = Vec::new();
    let mut rest = trimmed;
    while let Some(start) = rest.find("<<") {
        let after = &rest[start + 2..];
        if let Some(end) = after.find(">>") {
            let cand = clean_candidate(&after[..end]);
            if is_plausible_math_candidate(cand, budget) {
                gsm8k_found.push(cand.to_string());
            }
            rest = &after[end + 2..];
        } else {
            break;
        }
    }
    if !gsm8k_found.is_empty() {
        return gsm8k_found;
    }

    // 2. Check for single-line chained `=>` derivations (e.g. "2*x + 4 = 10 => 2*x = 6 => x = 3")
    if trimmed.contains("=>") {
        let chained: Vec<String> = trimmed
            .split("=>")
            .filter_map(|seg| extract_math_from_step(seg, budget))
            .collect();
        if chained.len() >= 2 {
            return chained;
        }
    }

    // 3. Multiple delimited spans or embedded equations within a single prose paragraph/line
    let eqs = extract_all_embedded_equations(trimmed, budget);
    if eqs.len() >= 2 {
        return eqs;
    }
    let spans: Vec<String> = extract_delimited_spans(trimmed)
        .into_iter()
        .map(clean_candidate)
        .filter(|c| is_plausible_math_candidate(c, budget))
        .map(ToString::to_string)
        .collect();
    if spans.len() >= 2 {
        return spans;
    }

    extract_math_from_step(trimmed, budget)
        .into_iter()
        .collect()
}

/// Return `false` if `expr_s` is a closed constant `lhs = rhs` equality whose sides are NOT equivalent.
pub fn is_true_if_constant_eq(expr_s: &str, budget: &mut Budget) -> bool {
    if !expr_s.contains("==")
        && let Some((lhs, rhs)) = expr_s.split_once('=')
    {
        let lt = lhs.trim();
        let rt = rhs.trim();
        // Dummy variable/stoichiometric/index integer assignments like `e = 6` or `i = 1`
        // parse `e`/`i` as Euler's `e`/imaginary `i` in `qedx_parse`; do not reject those as `2.718 != 6`.
        let is_dummy_ei_assign = (lt == "e" || lt == "i")
            && !rt.is_empty()
            && rt
                .strip_prefix('-')
                .unwrap_or(rt)
                .bytes()
                .all(|b| b.is_ascii_digit() || b == b'/');
        if is_dummy_ei_assign {
            return true;
        }
    }
    if expr_s.contains('%')
        && !expr_s.contains("==")
        && let Some((lhs, rhs)) = expr_s.split_once('=')
    {
        let lt = lhs.trim();
        let rt = rhs.trim();
        if !lt.is_empty() && !rt.is_empty() {
            return is_equiv_str(lt, rt, budget).equivalent;
        }
    }
    let mut arena = ExprArena::new();
    let Ok(id) = parse_expr(expr_s, ParseMode::Lenient, &mut arena, budget) else {
        return true;
    };
    if let ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(id).clone()
        && arena.free_vars(lhs).is_empty()
        && arena.free_vars(rhs).is_empty()
    {
        if simplify_identities(&mut arena, id, budget)
            .is_ok_and(|g| matches!(arena.node(g.final_expr), ExprNode::Rat(r) if !r.is_zero()))
            || is_equiv_expr(&mut arena, lhs, rhs, budget).equivalent
        {
            return true;
        }
        // When an intermediate prose equality includes a decimal/scientific approximation
        // (e.g. `2766 / 7 = 395.1429` or `sqrt(395.1429) = 19.8782`), verify within its rounding quantum.
        if let Some((min_dec, has_sci)) = decimal_precision_info(expr_s)
            && let (Some(va), Some(vb)) = (eval_f64_strict(&arena, lhs, &[]), eval_f64_strict(&arena, rhs, &[]))
        {
            let mag = va.abs().max(vb.abs());
            let mut dec_scale = 1.0_f64;
            for _ in 0..min_dec.min(6) {
                dec_scale *= 0.1;
            }
            let quantum = if min_dec > 0 { 0.6 * dec_scale } else { 0.0 };
            let rel_cap = if has_sci { 5e-3 * mag.max(1e-12) } else { 1e-4 * mag };
            let bound = (quantum + rel_cap).min(1e-2 * mag.max(1.0));
            return (va - vb).abs() <= bound;
        }
        return false;
    }
    true
}

fn decimal_precision_info(s: &str) -> Option<(u32, bool)> {
    let bytes = s.as_bytes();
    let mut min_dec: Option<u32> = None;
    let mut has_sci = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                let frac_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let d = (i - frac_start) as u32;
                min_dec = Some(min_dec.map_or(d, |prev| prev.min(d)));
            }
            if i + 1 < bytes.len()
                && matches!(bytes[i], b'e' | b'E')
                && (bytes[i + 1].is_ascii_digit() || matches!(bytes[i + 1], b'+' | b'-'))
            {
                has_sci = true;
            }
        } else {
            i += 1;
        }
    }
    if min_dec.is_some() || has_sci {
        Some((min_dec.unwrap_or(0), has_sci))
    } else {
        None
    }
}

/// Extract mandatory mathematical invariants (nontrivial numbers, fractions, decimals,
/// equations, chemical formulas) from a skeleton user turn.
pub fn extract_user_invariants(text: &str) -> Vec<String> {
    let mut invariants = Vec::new();
    let mut push_uniq = |tok: String| {
        if !tok.is_empty() && !invariants.contains(&tok) {
            invariants.push(tok);
        }
    };

    // Strip trivial leading number prefixes like "Step 1:" / "Task 2:" false hits
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_digit() {
            let start = i;
            let mut has_dot_or_slash = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c.is_ascii_digit() {
                    i += 1;
                } else if (c == b'.' || c == b'/')
                    && i + 1 < bytes.len()
                    && bytes[i + 1].is_ascii_digit()
                {
                    has_dot_or_slash = true;
                    i += 1;
                } else {
                    break;
                }
            }
            let num_str = &text[start..i];
            // Skip tiny exponent digits immediately after `^` ONLY when base+exp is captured separately;
            // keeping all numbers >= 2 or decimals/fractions preserves every coefficient & operand.
            let is_exponent = start > 0 && bytes[start - 1] == b'^';
            if !is_exponent && (has_dot_or_slash || num_str != "1" && num_str != "0") {
                push_uniq(num_str.to_string());
            }
        } else if text[i..].starts_with("->") {
            push_uniq(String::from("->"));
            i += 2;
        } else {
            i += text[i..].chars().next().map_or(1, char::len_utf8);
        }
    }

    // Preserve chemical formulas (uppercase + digit like H2O, AlCl3, CO2)
    for tok in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.len() >= 2
            && tok.bytes().any(|b| b.is_ascii_uppercase())
            && tok.bytes().any(|b| b.is_ascii_digit())
            && !tok.bytes().all(|b| b.is_ascii_digit())
        {
            push_uniq(tok.to_string());
        }
    }

    invariants
}

fn compact_math_norm(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if !ch.is_whitespace() && ch != '*' {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

fn small_digit_word_aliases(num: &str) -> &'static [&'static str] {
    match num {
        "2" => &["two", "twice", "double", "doubled", "half", "halved", "squared"],
        "3" => &["three", "triple", "tripled", "third", "cubed"],
        "4" => &["four", "quadruple", "quarter"],
        "5" => &["five", "fifth"],
        "6" => &["six", "sixth"],
        "7" => &["seven"],
        "8" => &["eight"],
        "9" => &["nine"],
        _ => &[],
    }
}

/// Check that a verbalized user turn preserves key mathematical numbers/reactions from its source skeleton.
/// Blocks omitted equations (e.g. `18/25 = A/575 = 324/B` dropped) and 0-KV Turn-2 anaphora drops
/// (`"that result"` / `"the same equation"` dropping target quantities).
pub fn check_user_invariants_preserved(source: &str, candidate: &str) -> bool {
    let invariants = extract_user_invariants(source);
    if invariants.is_empty() {
        return true;
    }

    let cand_compact = compact_math_norm(candidate);
    let cand_lower = candidate.to_ascii_lowercase();
    let cand_words: Vec<&str> = cand_lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();

    for inv in &invariants {
        if inv == "->" {
            if !candidate.contains("->")
                && !cand_lower.contains("yield")
                && !cand_lower.contains("produce")
                && !cand_lower.contains("form")
            {
                return false;
            }
            continue;
        }

        let inv_compact = compact_math_norm(inv);
        if cand_compact.contains(&inv_compact) {
            continue;
        }

        // Allow "3.5" vs "7/2" or "1/2" vs "0.5" only if exact fraction or number word alias matches
        let aliases = small_digit_word_aliases(inv.as_str());
        if !aliases.is_empty() && aliases.iter().any(|w| cand_words.contains(w)) {
            continue;
        }

        // Allow negative/positive spacing or LaTeX `\frac{a}{b}` form for fractions `a/b`
        if let Some((num, den)) = inv.split_once('/') {
            let latex_frac = format!("\\frac{{{num}}}{{{den}}}");
            let latex_dfrac = format!("\\dfrac{{{num}}}{{{den}}}");
            if cand_compact.contains(&latex_frac.to_ascii_lowercase())
                || cand_compact.contains(&latex_dfrac.to_ascii_lowercase())
            {
                continue;
            }
        }

        return false;
    }

    true
}
