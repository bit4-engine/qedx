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
    let steps: Vec<_> = graph
        .steps_for_verbosity(verbosity)
        .into_iter()
        .filter(|s| {
            verbosity == Verbosity::Pedagogic
                || format_plain(arena, s.before) != format_plain(arena, s.after)
        })
        .collect();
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
            UnaryOp::Neg => {
                let inner_s = wrap_if_compound_plain(arena, *x);
                if inner_s.starts_with('-') {
                    format!("-({inner_s})")
                } else {
                    format!("-{inner_s}")
                }
            }
            UnaryOp::Abs => format!("abs({})", format_plain(arena, *x)),
            UnaryOp::Sqrt => format!("sqrt({})", format_plain(arena, *x)),
            UnaryOp::Factorial => match arena.node(*x) {
                ExprNode::Var(_) | ExprNode::Const(_) => format!("{}!", format_plain(arena, *x)),
                ExprNode::Rat(r) if r.is_int() && !r.is_neg() => {
                    format!("{}!", format_plain(arena, *x))
                }
                _ => format!("({})!", format_plain(arena, *x)),
            },
            UnaryOp::Sin => format!("sin({})", format_plain(arena, *x)),
            UnaryOp::Cos => format!("cos({})", format_plain(arena, *x)),
            UnaryOp::Tan => format!("tan({})", format_plain(arena, *x)),
            UnaryOp::Sec => format!("sec({})", format_plain(arena, *x)),
            UnaryOp::Csc => format!("csc({})", format_plain(arena, *x)),
            UnaryOp::Cot => format!("cot({})", format_plain(arena, *x)),
            UnaryOp::Asin => format!("asin({})", format_plain(arena, *x)),
            UnaryOp::Acos => format!("acos({})", format_plain(arena, *x)),
            UnaryOp::Atan => format!("atan({})", format_plain(arena, *x)),
            UnaryOp::Sinh => format!("sinh({})", format_plain(arena, *x)),
            UnaryOp::Cosh => format!("cosh({})", format_plain(arena, *x)),
            UnaryOp::Tanh => format!("tanh({})", format_plain(arena, *x)),
            UnaryOp::Asinh => format!("asinh({})", format_plain(arena, *x)),
            UnaryOp::Acosh => format!("acosh({})", format_plain(arena, *x)),
            UnaryOp::Atanh => format!("atanh({})", format_plain(arena, *x)),
            UnaryOp::Ln => format!("ln({})", format_plain(arena, *x)),
            UnaryOp::Log10 => format!("log10({})", format_plain(arena, *x)),
            UnaryOp::Log2 => format!("log2({})", format_plain(arena, *x)),
            UnaryOp::Exp => format!("exp({})", format_plain(arena, *x)),
            UnaryOp::Floor => format!("floor({})", format_plain(arena, *x)),
            UnaryOp::Ceil => format!("ceil({})", format_plain(arena, *x)),
            UnaryOp::Round => format!("round({})", format_plain(arena, *x)),
            UnaryOp::Sign => format!("sign({})", format_plain(arena, *x)),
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
    let split = split_mul_fraction(arena, factors);
    if !split.has_sym_denom {
        let mut out = String::new();
        let mut start = 0usize;
        if let ExprNode::Rat(r) = arena.node(factors[0])
            && *r == ExactRat::from_i32(-1)
            && factors.len() > 1
        {
            out.push('-');
            start = 1;
        }
        let mut first = true;
        for &f in &factors[start..] {
            if !first {
                out.push('*');
            }
            first = false;
            let raw = match arena.node(f) {
                ExprNode::Add(_) | ExprNode::Rel(_, _, _) => format!("({})", format_plain(arena, f)),
                _ => format_plain(arena, f),
            };
            let part = if (start == 1 || !out.is_empty() && out.ends_with('*'))
                && raw.starts_with('-')
                && !raw.starts_with('(')
            {
                format!("({raw})")
            } else {
                raw
            };
            out.push_str(&part);
        }
        return out;
    }

    let mut num_parts: Vec<String> = Vec::new();
    if split.coeff_num_gt_one || split.sym_nums.is_empty() {
        num_parts.push(split.abs_coeff_num);
    }
    for &f in &split.sym_nums {
        let part = match arena.node(f) {
            ExprNode::Add(_) | ExprNode::Rel(_, _, _) => format!("({})", format_plain(arena, f)),
            _ => format_plain(arena, f),
        };
        num_parts.push(part);
    }

    let mut den_parts: Vec<String> = Vec::new();
    if let Some(d_int) = split.abs_coeff_den {
        den_parts.push(d_int);
    }
    for (base, exp_mag) in &split.sym_denoms {
        let b_s = if *exp_mag == 1 {
            match arena.node(*base) {
                ExprNode::Add(_)
                | ExprNode::Mul(_)
                | ExprNode::Pow(_, _)
                | ExprNode::Rel(_, _, _)
                | ExprNode::Unary(UnaryOp::Neg, _) => {
                    format!("({})", format_plain(arena, *base))
                }
                ExprNode::Rat(r) if r.is_neg() || !r.is_int() => {
                    format!("({})", format_plain(arena, *base))
                }
                _ => format_plain(arena, *base),
            }
        } else {
            format!("{}^{exp_mag}", wrap_if_compound_plain(arena, *base))
        };
        den_parts.push(b_s);
    }

    let num_str = if num_parts.len() > 1 && split.has_sym_denom {
        // Parenthesize multi-factor numerator only when single non-Add factors could be unambiguous:
        // keep standard `a*b/c` or `(a + b)/c` clean without redundant outer parens on products unless needed
        num_parts.join("*")
    } else {
        num_parts.join("*")
    };
    let den_str = if den_parts.len() > 1 {
        format!("({})", den_parts.join("*"))
    } else {
        den_parts.into_iter().next().unwrap_or_else(|| String::from("1"))
    };
    let prefix = if split.negative { "-" } else { "" };
    format!("{prefix}{num_str}/{den_str}")
}

struct MulFractionParts {
    negative: bool,
    abs_coeff_num: String,
    coeff_num_gt_one: bool,
    abs_coeff_den: Option<String>,
    sym_nums: Vec<ExprId>,
    sym_denoms: Vec<(ExprId, u32)>,
    has_sym_denom: bool,
}

fn split_mul_fraction(arena: &ExprArena, factors: &[ExprId]) -> MulFractionParts {
    let mut negative = false;
    let mut abs_coeff_num = String::from("1");
    let mut coeff_num_gt_one = false;
    let mut abs_coeff_den: Option<String> = None;
    let mut start = 0usize;

    if let ExprNode::Rat(r) = arena.node(factors[0]) {
        start = 1;
        negative = r.is_neg();
        let num_int = r.num();
        let num_str = format!("{num_int}");
        let abs_n = String::from(num_str.trim_start_matches('-'));
        coeff_num_gt_one = abs_n != "1";
        abs_coeff_num = abs_n;
        if !r.is_int() {
            abs_coeff_den = Some(format!("{}", r.den()));
        }
    }

    let mut sym_nums = Vec::new();
    let mut sym_denoms = Vec::new();
    for &f in &factors[start..] {
        if let ExprNode::Pow(base, exp) = arena.node(f)
            && let ExprNode::Rat(er) = arena.node(*exp)
            && er.is_int()
            && er.is_neg()
            && let Some(ei) = er.num().to_i64()
        {
            let mag = ei.unsigned_abs().min(u64::from(u32::MAX)) as u32;
            sym_denoms.push((*base, mag));
            continue;
        }
        sym_nums.push(f);
    }
    let has_sym_denom = !sym_denoms.is_empty();
    MulFractionParts {
        negative,
        abs_coeff_num,
        coeff_num_gt_one,
        abs_coeff_den,
        sym_nums,
        sym_denoms,
        has_sym_denom,
    }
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
                    ExprNode::Add(_) | ExprNode::Rel(_, _, _) | ExprNode::Unary(UnaryOp::Neg, _) => {
                        format!("\\left({}\\right)", format_latex(arena, *x))
                    }
                    ExprNode::Rat(r) if r.is_neg() => {
                        format!("\\left({}\\right)", format_latex(arena, *x))
                    }
                    ExprNode::Mul(fs)
                        if !fs.is_empty()
                            && matches!(arena.node(fs[0]), ExprNode::Rat(r) if r.is_neg()) =>
                    {
                        format!("\\left({}\\right)", format_latex(arena, *x))
                    }
                    _ => format_latex(arena, *x),
                };
                format!("-{inner}")
            }
            UnaryOp::Abs => format!("\\left|{}\\right|", format_latex(arena, *x)),
            UnaryOp::Sqrt => format!("\\sqrt{{{}}}", format_latex(arena, *x)),
            UnaryOp::Factorial => match arena.node(*x) {
                ExprNode::Var(_) | ExprNode::Const(_) => format!("{}!", format_latex(arena, *x)),
                ExprNode::Rat(r) if r.is_int() && !r.is_neg() => {
                    format!("{}!", format_latex(arena, *x))
                }
                _ => format!("\\left({}\\right)!", format_latex(arena, *x)),
            },
            UnaryOp::Sin => format!("\\sin\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Cos => format!("\\cos\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Tan => format!("\\tan\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Sec => format!("\\sec\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Csc => format!("\\csc\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Cot => format!("\\cot\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Asin => format!("\\arcsin\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Acos => format!("\\arccos\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Atan => format!("\\arctan\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Sinh => format!("\\sinh\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Cosh => format!("\\cosh\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Tanh => format!("\\tanh\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Asinh => {
                format!("\\operatorname{{asinh}}\\left({}\\right)", format_latex(arena, *x))
            }
            UnaryOp::Acosh => {
                format!("\\operatorname{{acosh}}\\left({}\\right)", format_latex(arena, *x))
            }
            UnaryOp::Atanh => {
                format!("\\operatorname{{atanh}}\\left({}\\right)", format_latex(arena, *x))
            }
            UnaryOp::Ln => format!("\\ln\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Log10 => format!("\\log_{{10}}\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Log2 => format!("\\log_{{2}}\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Exp => format!("\\exp\\left({}\\right)", format_latex(arena, *x)),
            UnaryOp::Floor => format!("\\left\\lfloor {}\\right\\rfloor", format_latex(arena, *x)),
            UnaryOp::Ceil => format!("\\left\\lceil {}\\right\\rceil", format_latex(arena, *x)),
            UnaryOp::Round => {
                format!("\\operatorname{{round}}\\left({}\\right)", format_latex(arena, *x))
            }
            UnaryOp::Sign => {
                format!("\\operatorname{{sgn}}\\left({}\\right)", format_latex(arena, *x))
            }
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
    let split = split_mul_fraction(arena, factors);
    if split.has_sym_denom {
        let mut num_parts: Vec<String> = Vec::new();
        if split.coeff_num_gt_one || split.sym_nums.is_empty() {
            num_parts.push(split.abs_coeff_num);
        }
        for &f in &split.sym_nums {
            let s = match arena.node(f) {
                ExprNode::Add(_) | ExprNode::Rel(_, _, _) if split.sym_nums.len() > 1 || split.coeff_num_gt_one => {
                    format!("\\left({}\\right)", format_latex(arena, f))
                }
                _ => format_latex(arena, f),
            };
            num_parts.push(s);
        }

        let mut den_parts: Vec<String> = Vec::new();
        if let Some(d_int) = split.abs_coeff_den {
            den_parts.push(d_int);
        }
        for (base, exp_mag) in &split.sym_denoms {
            if *exp_mag == 1 {
                let s = match arena.node(*base) {
                    ExprNode::Add(_) | ExprNode::Rel(_, _, _) if split.sym_denoms.len() > 1 || den_parts.iter().any(|x| !x.is_empty()) => {
                        format!("\\left({}\\right)", format_latex(arena, *base))
                    }
                    _ => format_latex(arena, *base),
                };
                den_parts.push(s);
            } else {
                let bs = match arena.node(*base) {
                    ExprNode::Add(_) | ExprNode::Mul(_) | ExprNode::Pow(_, _) | ExprNode::Rel(_, _, _) => {
                        format!("\\left({}\\right)", format_latex(arena, *base))
                    }
                    ExprNode::Rat(r) if r.is_neg() || !r.is_int() => {
                        format!("\\left({}\\right)", format_rat_latex(r))
                    }
                    _ => format_latex(arena, *base),
                };
                den_parts.push(format!("{bs}^{{{exp_mag}}}"));
            }
        }

        let num_tex = join_latex_factors(&num_parts);
        let den_tex = join_latex_factors(&den_parts);
        let prefix = if split.negative { "-" } else { "" };
        return format!("{prefix}\\frac{{{num_tex}}}{{{den_tex}}}");
    }

    let mut parts: Vec<String> = Vec::new();
    let mut neg_prefix = false;
    let mut start = 0usize;
    if let ExprNode::Rat(r) = arena.node(factors[0])
        && *r == ExactRat::from_i32(-1)
        && factors.len() > 1
    {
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

    let prefix = if neg_prefix { "-" } else { "" };
    format!("{prefix}{}", join_latex_factors(&parts))
}

fn join_latex_factors(parts: &[String]) -> String {
    let mut out = String::new();
    for (i, p) in parts.iter().enumerate() {
        if i > 0 {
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
