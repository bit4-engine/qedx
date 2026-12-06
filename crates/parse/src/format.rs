use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use qedx_core::{
    ConstKind, ExactRat, ExprArena, ExprId, ExprNode, RelOp, StepGraph, UnaryOp, Verbosity,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatKind {
    Plain,
    LaTeX,
    Json,
    ChatMl,
}

pub fn format_expr(arena: &ExprArena, id: ExprId, kind: FormatKind) -> String {
    match kind {
        FormatKind::Plain | FormatKind::Json => format_plain(arena, id),
        FormatKind::LaTeX | FormatKind::ChatMl => format_latex(arena, id),
    }
}

pub fn format_step_graph(
    arena: &ExprArena,
    graph: &StepGraph,
    verbosity: Verbosity,
    kind: FormatKind,
) -> String {
    let steps = graph.steps_for_verbosity(verbosity);
    match kind {
        FormatKind::Plain => {
            let mut out = format!("root: {}\n", format_plain(arena, graph.root));
            for s in &steps {
                out.push_str(&format!(
                    "  [{}] {} -> {}  ({})\n",
                    s.rule_id.as_str(),
                    format_plain(arena, s.before),
                    format_plain(arena, s.after),
                    s.note
                ));
            }
            out.push_str(&format!("final: {}", format_plain(arena, graph.final_expr)));
            out
        }
        FormatKind::LaTeX => {
            let mut out = format!("$$\\begin{{aligned}}\n& {}", format_latex(arena, graph.root));
            for s in &steps {
                out.push_str(&format!(
                    " \\\\\n=\\;& {} && \\text{{[{}]}}",
                    format_latex(arena, s.after),
                    s.rule_id.as_str()
                ));
            }
            if steps.is_empty() {
                out.push_str(&format!(" = {}", format_latex(arena, graph.final_expr)));
            }
            out.push_str("\n\\end{aligned}$$");
            out
        }
        FormatKind::Json => {
            let mut out = String::from("{");
            out.push_str(&format!(
                "\"root\":\"{}\",\"final\":\"{}\",\"steps\":[",
                json_escape(&format_plain(arena, graph.root)),
                json_escape(&format_plain(arena, graph.final_expr)),
            ));
            for (i, s) in steps.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&format!(
                    "{{\"step_id\":{},\"rule_id\":\"{}\",\"before\":\"{}\",\"after\":\"{}\",\"note\":\"{}\",\"cost\":{}}}",
                    s.id.0,
                    s.rule_id.as_str(),
                    json_escape(&format_plain(arena, s.before)),
                    json_escape(&format_plain(arena, s.after)),
                    json_escape(&s.note),
                    s.cost,
                ));
            }
            out.push_str("]}");
            out
        }
        FormatKind::ChatMl => {
            let mut out = String::from("<|im_start|>assistant\n");
            for s in &steps {
                out.push_str(&format!(
                    "- [{}] {} -> {}\n",
                    s.rule_id.as_str(),
                    format_latex(arena, s.before),
                    format_latex(arena, s.after)
                ));
            }
            out.push_str(&format!(
                "\\boxed{{{}}}\n<|im_end|>",
                format_latex(arena, graph.final_expr)
            ));
            out
        }
    }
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

fn format_plain(arena: &ExprArena, id: ExprId) -> String {
    match arena.node(id) {
        ExprNode::Rat(r) => format!("{r}"),
        ExprNode::Const(c) => match c {
            ConstKind::Pi => String::from("pi"),
            ConstKind::E => String::from("e"),
            ConstKind::ImagI => String::from("i"),
        },
        ExprNode::Var(s) => String::from(arena.sym_name(*s)),
        ExprNode::Add(terms) => format_add_plain(arena, terms),
        ExprNode::Mul(factors) => format_mul_plain(arena, factors),
        ExprNode::Pow(b, e) => {
            let bs = wrap_if_compound_plain(arena, *b);
            let es = wrap_if_compound_plain(arena, *e);
            format!("{bs}^{es}")
        }
        ExprNode::Unary(op, x) => match op {
            UnaryOp::Neg => format!("-{}", wrap_if_compound_plain(arena, *x)),
            UnaryOp::Abs => format!("abs({})", format_plain(arena, *x)),
            UnaryOp::Sqrt => format!("sqrt({})", format_plain(arena, *x)),
            UnaryOp::Sin => format!("sin({})", format_plain(arena, *x)),
            UnaryOp::Cos => format!("cos({})", format_plain(arena, *x)),
            UnaryOp::Tan => format!("tan({})", format_plain(arena, *x)),
            UnaryOp::Ln => format!("ln({})", format_plain(arena, *x)),
            UnaryOp::Exp => format!("exp({})", format_plain(arena, *x)),
        },
        ExprNode::Rel(op, l, r) => {
            format!(
                "{} {} {}",
                format_plain(arena, *l),
                rel_plain(*op),
                format_plain(arena, *r)
            )
        }
    }
}

fn format_add_plain(arena: &ExprArena, terms: &[ExprId]) -> String {
    let ordered = sort_add_terms_for_display(arena, terms);
    let mut out = String::new();
    for (idx, &t) in ordered.iter().enumerate() {
        let rendered = format_plain(arena, t);
        if idx == 0 {
            out.push_str(&rendered);
        } else if let Some(stripped) = rendered.strip_prefix('-') {
            out.push_str(" - ");
            out.push_str(stripped);
        } else {
            out.push_str(" + ");
            out.push_str(&rendered);
        }
    }
    out
}

fn format_mul_plain(arena: &ExprArena, factors: &[ExprId]) -> String {
    if factors.is_empty() {
        return String::from("1");
    }
    let mut out = String::new();
    let mut start = 0usize;
    if let ExprNode::Rat(r) = arena.node(factors[0])
        && *r == ExactRat::from_i32(-1) && factors.len() > 1 {
            out.push('-');
            start = 1;
        }
    let mut first = true;
    for &f in &factors[start..] {
        if !first {
            out.push('*');
        }
        first = false;
        let part = match arena.node(f) {
            ExprNode::Add(_) | ExprNode::Rel(_, _, _) => format!("({})", format_plain(arena, f)),
            _ => format_plain(arena, f),
        };
        out.push_str(&part);
    }
    out
}

fn wrap_if_compound_plain(arena: &ExprArena, id: ExprId) -> String {
    match arena.node(id) {
        ExprNode::Add(_)
        | ExprNode::Mul(_)
        | ExprNode::Pow(_, _)
        | ExprNode::Rel(_, _, _) => format!("({})", format_plain(arena, id)),
        ExprNode::Rat(r) if r.is_neg() || !r.is_int() => format!("({r})"),
        ExprNode::Unary(UnaryOp::Neg, _) => format!("({})", format_plain(arena, id)),
        _ => format_plain(arena, id),
    }
}

fn rel_plain(op: RelOp) -> &'static str {
    match op {
        RelOp::Eq => "=",
        RelOp::Ne => "!=",
        RelOp::Lt => "<",
        RelOp::Le => "<=",
        RelOp::Gt => ">",
        RelOp::Ge => ">=",
    }
}

fn format_latex(arena: &ExprArena, id: ExprId) -> String {
    match arena.node(id) {
        ExprNode::Rat(r) => format_rat_latex(r),
        ExprNode::Const(c) => match c {
            ConstKind::Pi => String::from("\\pi"),
            ConstKind::E => String::from("e"),
            ConstKind::ImagI => String::from("i"),
        },
        ExprNode::Var(s) => String::from(arena.sym_name(*s)),
        ExprNode::Add(terms) => format_add_latex(arena, terms),
        ExprNode::Mul(factors) => format_mul_latex(arena, factors),
        ExprNode::Pow(b, e) => {
            let bs = match arena.node(*b) {
                ExprNode::Add(_)
                | ExprNode::Mul(_)
                | ExprNode::Pow(_, _)
                | ExprNode::Rel(_, _, _) => format!("\\left({}\\right)", format_latex(arena, *b)),
                ExprNode::Rat(r) if r.is_neg() || !r.is_int() => {
                    format!("\\left({}\\right)", format_rat_latex(r))
                }
                _ => format_latex(arena, *b),
            };
            format!("{bs}^{{{}}}", format_latex(arena, *e))
        }
        ExprNode::Unary(op, x) => match op {
            UnaryOp::Neg => {
                let inner = match arena.node(*x) {
                    ExprNode::Add(_) | ExprNode::Rel(_, _, _) => {
                        format!("\\left({}\\right)", format_latex(arena, *x))
                    }
                    _ => format_latex(arena, *x),
                };
                format!("-{inner}")
            }
            UnaryOp::Abs => format!("\\left|{}\\right|", format_latex(arena, *x)),
            UnaryOp::Sqrt => format!("\\sqrt{{{}}}", format_latex(arena, *x)),
            UnaryOp::Sin => format!("\\sin\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Cos => format!("\\cos\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Tan => format!("\\tan\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Ln => format!("\\ln\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Exp => format!("\\exp\\left({}\\right)", format_latex(arena, *x)),
        },
        ExprNode::Rel(op, l, r) => {
            let op_s = match op {
                RelOp::Eq => "=",
                RelOp::Ne => "\\neq",
                RelOp::Lt => "<",
                RelOp::Le => "\\le",
                RelOp::Gt => ">",
                RelOp::Ge => "\\ge",
            };
            format!(
                "{} {op_s} {}",
                format_latex(arena, *l),
                format_latex(arena, *r)
            )
        }
    }
}

fn format_rat_latex(r: &ExactRat) -> String {
    if r.is_int() {
        return format!("{r}");
    }
    let num = r.num();
    let den = r.den();
    if r.is_neg() {
        let abs_num = match num.to_i64() {
            Some(v) => format!("{}", v.unsigned_abs()),
            None => format!("{}", num).trim_start_matches('-').into(),
        };
        format!("-\\frac{{{abs_num}}}{{{den}}}")
    } else {
        format!("\\frac{{{num}}}{{{den}}}")
    }
}

fn format_add_latex(arena: &ExprArena, terms: &[ExprId]) -> String {
    let ordered = sort_add_terms_for_display(arena, terms);
    let mut out = String::new();
    for (idx, &t) in ordered.iter().enumerate() {
        let rendered = format_latex(arena, t);
        if idx == 0 {
            out.push_str(&rendered);
        } else if let Some(stripped) = rendered.strip_prefix('-') {
            out.push_str(" - ");
            out.push_str(stripped);
        } else {
            out.push_str(" + ");
            out.push_str(&rendered);
        }
    }
    out
}

fn sort_add_terms_for_display(arena: &ExprArena, terms: &[ExprId]) -> Vec<ExprId> {
    let mut keyed: Vec<(bool, i64, String, usize, ExprId)> = terms
        .iter()
        .enumerate()
        .map(|(idx, &id)| {
            let (has_var, deg, primary_sym) = term_display_key(arena, id);
            (has_var, deg, primary_sym, idx, id)
        })
        .collect();
    keyed.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    keyed.into_iter().map(|(_, _, _, _, id)| id).collect()
}

fn term_display_key(arena: &ExprArena, id: ExprId) -> (bool, i64, String) {
    match arena.node(id) {
        ExprNode::Rat(_) | ExprNode::Const(_) => (false, 0, String::new()),
        ExprNode::Var(sym) => (true, 1, String::from(arena.sym_name(*sym))),
        ExprNode::Pow(b, e) => {
            if let ExprNode::Var(sym) = arena.node(*b) {
                let deg = match arena.node(*e) {
                    ExprNode::Rat(r) if r.is_int() => r.num().to_i64().unwrap_or(1),
                    _ => 1,
                };
                return (true, deg, String::from(arena.sym_name(*sym)));
            }
            let vars = arena.free_vars(id);
            if vars.is_empty() {
                (false, 0, String::new())
            } else {
                (true, 1, String::from(arena.sym_name(vars[0])))
            }
        }
        ExprNode::Mul(factors) => {
            let mut has_var = false;
            let mut total_deg = 0i64;
            let mut primary = String::new();
            for &f in factors {
                let (fv, fd, fs) = term_display_key(arena, f);
                if fv {
                    has_var = true;
                    total_deg = total_deg.saturating_add(fd);
                    if primary.is_empty() || (!fs.is_empty() && fs < primary) {
                        primary = fs;
                    }
                }
            }
            (has_var, total_deg, primary)
        }
        ExprNode::Unary(_, inner) => {
            let (iv, id_deg, sym) = term_display_key(arena, *inner);
            if iv {
                (true, id_deg.max(1), sym)
            } else {
                (false, 0, String::new())
            }
        }
        _ => {
            let vars = arena.free_vars(id);
            if vars.is_empty() {
                (false, 0, String::new())
            } else {
                (true, 1, String::from(arena.sym_name(vars[0])))
            }
        }
    }
}

fn format_mul_latex(arena: &ExprArena, factors: &[ExprId]) -> String {
    if factors.is_empty() {
        return String::from("1");
    }
    let mut parts: Vec<String> = Vec::new();
    let mut neg_prefix = false;
    let mut start = 0usize;
    if let ExprNode::Rat(r) = arena.node(factors[0])
        && *r == ExactRat::from_i32(-1) && factors.len() > 1 {
            neg_prefix = true;
            start = 1;
        }
    for &f in &factors[start..] {
        let s = match arena.node(f) {
            ExprNode::Add(_) | ExprNode::Rel(_, _, _) => {
                format!("\\left({}\\right)", format_latex(arena, f))
            }
            _ => format_latex(arena, f),
        };
        parts.push(s);
    }

    let mut out = if neg_prefix {
        String::from("-")
    } else {
        String::new()
    };
    for (i, p) in parts.iter().enumerate() {
        if i > 0 {
            // Insert space or \cdot between adjacent factors
            let prev_last = parts[i - 1].chars().last().unwrap_or(' ');
            let cur_first = p.chars().next().unwrap_or(' ');
            if prev_last.is_ascii_digit() && (cur_first.is_ascii_digit() || p.starts_with("\\frac")) {
                out.push_str(" \\cdot ");
            } else if parts[i - 1].starts_with('\\') && cur_first.is_ascii_alphanumeric() {
                out.push(' ');
            }
        }
        out.push_str(p);
    }
    out
}
