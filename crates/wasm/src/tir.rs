use qedx_core::{
    Bound, Budget, EquationSolution, ExactInt, ExactRat, ExprArena, ExprNode, LimitPoint,
    LimitValue, QedxError, QuadMethod, RelOp, UniPoly, diff, integrate, limit, simplify,
    solve_equation, solve_inequality, taylor_series, verify_graph,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_units::{UnitError, convert_rat, lookup_unit};
use qedx_verify::is_equiv_str;

#[cfg(feature = "chem")]
use qedx_chem::{ChemError, balance_reaction};
#[cfg(feature = "phys")]
use qedx_phys::{parse_dim_name, prove_dimensional_consistency};

/// Stateful Tool-Integrated Reasoning (TIR) session for Bit4 live browser inference.
///
/// Supports `<c>...</c>` tool calls, session-local bindings (`e1 = ...`), and
/// zero-panic structured `<r>...</r>` / `<err code="...">...</err>` responses.
#[derive(Debug, Clone)]
pub struct TirSession {
    bindings: Vec<(String, String)>,
    budget_template: Budget,
}

impl Default for TirSession {
    fn default() -> Self {
        Self::new()
    }
}

impl TirSession {
    pub fn new() -> Self {
        Self {
            bindings: Vec::new(),
            budget_template: Budget::default_wasm(),
        }
    }

    pub fn with_budget(budget: Budget) -> Self {
        Self {
            bindings: Vec::new(),
            budget_template: budget,
        }
    }

    pub fn reset(&mut self) {
        self.bindings.clear();
    }

    pub fn bindings(&self) -> &[(String, String)] {
        &self.bindings
    }

    /// Execute a single `<c>...</c>` command (or bare command string) and return
    /// `<r>...</r>` or `<err code="...">...</err>`.
    pub fn exec(&mut self, raw_cmd: &str) -> String {
        let cmd = strip_calc_tags(raw_cmd).trim();
        if cmd.is_empty() {
            return err_tag("EmptyCommand", "empty tool command");
        }

        // Handle assignment `var = rhs` when `var` is a simple identifier and rhs is not an equation equality
        if let Some((lhs, rhs)) = split_assignment(cmd) {
            let result = self.exec_inner(rhs);
            if let Some(val) = strip_result_tag(&result) {
                if let Some(existing) = self.bindings.iter_mut().find(|(k, _)| k == lhs) {
                    existing.1 = val.to_string();
                } else {
                    self.bindings.push((lhs.to_string(), val.to_string()));
                }
            }
            return result;
        }

        self.exec_inner(cmd)
    }

    fn exec_inner(&self, cmd: &str) -> String {
        let resolved = substitute_bindings(cmd.trim(), &self.bindings);
        let mut budget = self.budget_template;

        if let Some(inner) = strip_call(&resolved, "eval") {
            return exec_eval(inner, &mut budget);
        }
        if let Some(inner) = strip_call(&resolved, "solve") {
            return exec_solve(inner, &mut budget);
        }
        if let Some(inner) = strip_call(&resolved, "convert") {
            return exec_convert(inner, &mut budget);
        }
        if let Some(inner) = strip_call(&resolved, "equiv") {
            return exec_equiv(inner, &mut budget);
        }
        if let Some(inner) = strip_call(&resolved, "diff") {
            return exec_diff(inner, &mut budget);
        }
        if let Some(inner) = strip_call(&resolved, "integrate") {
            return exec_integrate(inner, &mut budget);
        }
        if let Some(inner) = strip_call(&resolved, "limit") {
            return exec_limit(inner, &mut budget);
        }
        if let Some(inner) = strip_call(&resolved, "taylor") {
            return exec_taylor(inner, &mut budget);
        }
        if let Some(inner) = strip_call(&resolved, "factor") {
            return exec_factor(inner, &mut budget);
        }

        #[cfg(feature = "chem")]
        if let Some(inner) = strip_call(&resolved, "balance") {
            return exec_balance(inner, &mut budget);
        }

        #[cfg(feature = "phys")]
        if let Some(inner) = strip_call(&resolved, "dimcheck") {
            return exec_dimcheck(inner, &mut budget);
        }

        exec_eval(&resolved, &mut budget)
    }
}

fn exec_eval(expr_str: &str, budget: &mut Budget) -> String {
    let mut arena = ExprArena::new();
    let root = match parse_expr(expr_str, ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return err_tag("ParseError", &err.to_string()),
    };
    let graph = match simplify(&mut arena, root, budget) {
        Ok(g) => g,
        Err(err) => return err_from_qedx(&err),
    };
    if let Err(err) = verify_graph(&arena, &graph, budget) {
        return err_from_qedx(&err);
    }
    ok_tag(&format_expr(&arena, graph.final_expr, FormatKind::Plain))
}

fn exec_solve(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.is_empty() || args.len() > 2 {
        return err_tag("InvalidArgs", "solve expects solve(<eq_or_ineq>[, <var>])");
    }
    let eq_str = args[0].trim();
    let var_name = args.get(1).map_or("x", |s| s.trim());

    let mut arena = ExprArena::new();
    let parsed = match parse_expr(eq_str, ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return err_tag("ParseError", &err.to_string()),
    };
    let sym = arena.intern_sym(var_name);
    let (op, lhs, rhs) = match arena.node(parsed).clone() {
        ExprNode::Rel(op, l, r) => (op, l, r),
        _ => match arena.int(0, budget) {
            Ok(z) => (RelOp::Eq, parsed, z),
            Err(err) => return err_from_qedx(&err),
        },
    };

    if op == RelOp::Eq {
        match solve_equation(&mut arena, lhs, rhs, sym, QuadMethod::QuadraticFormula, budget) {
            Ok(res) => match res.solution {
                EquationSolution::AllReals => ok_tag(&format!("{var_name} in (-inf, +inf)")),
                EquationSolution::NoRealSolution => ok_tag("NoRealSolution"),
                EquationSolution::Roots(roots) => {
                    let rendered: Vec<String> = roots
                        .iter()
                        .map(|&r| format_expr(&arena, r, FormatKind::Plain))
                        .collect();
                    ok_tag(&format!("{var_name} in {{{}}}", rendered.join(", ")))
                }
            },
            Err(err) => err_from_qedx(&err),
        }
    } else {
        match solve_inequality(&mut arena, op, lhs, rhs, sym, budget) {
            Ok(iset) => {
                if iset.0.is_empty() {
                    return ok_tag("Empty");
                }
                let parts: Vec<String> = iset
                    .0
                    .iter()
                    .map(|iv| {
                        let (lb, ls) = match iv.low {
                            Bound::NegInf => ('(', String::from("-inf")),
                            Bound::PosInf => ('(', String::from("+inf")),
                            Bound::Open(e) => ('(', format_expr(&arena, e, FormatKind::Plain)),
                            Bound::Closed(e) => ('[', format_expr(&arena, e, FormatKind::Plain)),
                        };
                        let (rb, rs) = match iv.high {
                            Bound::NegInf => (')', String::from("-inf")),
                            Bound::PosInf => (')', String::from("+inf")),
                            Bound::Open(e) => (')', format_expr(&arena, e, FormatKind::Plain)),
                            Bound::Closed(e) => (']', format_expr(&arena, e, FormatKind::Plain)),
                        };
                        format!("{lb}{ls}, {rs}{rb}")
                    })
                    .collect();
                ok_tag(&format!("{var_name} in {}", parts.join(" U ")))
            }
            Err(err) => err_from_qedx(&err),
        }
    }
}

fn exec_convert(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "convert expects convert(<val>, <from_unit>, <to_unit>)");
    }
    let val = match parse_rat_or_decimal(args[0].trim(), budget) {
        Ok(v) => v,
        Err(err) => return err_from_qedx(&err),
    };
    let from = match lookup_unit(args[1].trim(), budget) {
        Ok(u) => u,
        Err(err) => return err_from_unit(&err),
    };
    let to = match lookup_unit(args[2].trim(), budget) {
        Ok(u) => u,
        Err(err) => return err_from_unit(&err),
    };
    match convert_rat(&val, &from, &to, budget) {
        Ok(out) => ok_tag(&format!("{out} {}", to.symbol)),
        Err(err) => err_from_unit(&err),
    }
}

fn exec_equiv(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "equiv expects equiv(<lhs>, <rhs>)");
    }
    let res = is_equiv_str(args[0].trim(), args[1].trim(), budget);
    ok_tag(if res.equivalent { "true" } else { "false" })
}

fn exec_diff(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.is_empty() || args.len() > 2 {
        return err_tag("InvalidArgs", "diff expects diff(<expr>[, <var>])");
    }
    let var_name = args.get(1).map_or("x", |s| s.trim());
    let mut arena = ExprArena::new();
    let expr = match parse_expr(args[0].trim(), ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return err_tag("ParseError", &err.to_string()),
    };
    let var = arena.intern_sym(var_name);
    match diff(&mut arena, expr, var, budget) {
        Ok(d) => ok_tag(&format_expr(&arena, d, FormatKind::Plain)),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_integrate(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.is_empty() || args.len() > 2 {
        return err_tag("InvalidArgs", "integrate expects integrate(<expr>[, <var>])");
    }
    let var_name = args.get(1).map_or("x", |s| s.trim());
    let mut arena = ExprArena::new();
    let expr = match parse_expr(args[0].trim(), ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return err_tag("ParseError", &err.to_string()),
    };
    let var = arena.intern_sym(var_name);
    match integrate(&mut arena, expr, var, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res.antiderivative, FormatKind::Plain)),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_limit(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "limit expects limit(<expr>, <var>, <point>)");
    }
    let var_name = args[1].trim();
    let pt_str = args[2].trim();
    let point = match pt_str {
        "inf" | "+inf" | "oo" => LimitPoint::PosInf,
        "-inf" | "-oo" => LimitPoint::NegInf,
        _ => match parse_rat_or_decimal(pt_str, budget) {
            Ok(r) => LimitPoint::Finite(r),
            Err(err) => return err_from_qedx(&err),
        },
    };
    let mut arena = ExprArena::new();
    let expr = match parse_expr(args[0].trim(), ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return err_tag("ParseError", &err.to_string()),
    };
    let var = arena.intern_sym(var_name);
    match limit(&mut arena, expr, var, point, budget) {
        Ok(LimitValue::Finite(id)) => ok_tag(&format_expr(&arena, id, FormatKind::Plain)),
        Ok(LimitValue::PosInf) => ok_tag("+inf"),
        Ok(LimitValue::NegInf) => ok_tag("-inf"),
        Ok(LimitValue::Indeterminate) => ok_tag("indeterminate"),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_taylor(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag("InvalidArgs", "taylor expects taylor(<expr>, <var>, <center>, <order>)");
    }
    let center = match parse_rat_or_decimal(args[2].trim(), budget) {
        Ok(r) => r,
        Err(err) => return err_from_qedx(&err),
    };
    let Ok(order) = args[3].trim().parse::<u32>() else {
        return err_tag("InvalidArgs", "taylor order must be a non-negative integer");
    };
    if order > 12 {
        return err_tag("InvalidArgs", "taylor order capped at 12");
    }
    let mut arena = ExprArena::new();
    let expr = match parse_expr(args[0].trim(), ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return err_tag("ParseError", &err.to_string()),
    };
    let var = arena.intern_sym(args[1].trim());
    match taylor_series(&mut arena, expr, var, &center, order, budget) {
        Ok(poly) => ok_tag(&format_expr(&arena, poly, FormatKind::Plain)),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_factor(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.is_empty() || args.len() > 2 {
        return err_tag("InvalidArgs", "factor expects factor(<poly>[, <var>])");
    }
    let var_name = args.get(1).map_or("x", |s| s.trim());
    let mut arena = ExprArena::new();
    let expr = match parse_expr(args[0].trim(), ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return err_tag("ParseError", &err.to_string()),
    };
    let sym = arena.intern_sym(var_name);
    let poly = match UniPoly::from_expr(&arena, expr, sym, budget) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return err_tag(
                "InvalidArgs",
                "expression is not a univariate rational polynomial",
            );
        }
        Err(err) => return err_from_qedx(&err),
    };
    match poly.factor_over_q(budget) {
        Ok(fact) => ok_tag(&fact.format_plain(var_name)),
        Err(err) => err_from_qedx(&err),
    }
}

#[cfg(feature = "chem")]
fn exec_balance(inner: &str, budget: &mut Budget) -> String {
    match balance_reaction(inner.trim(), budget) {
        Ok(b) => ok_tag(&b.to_string()),
        Err(err) => {
            let code = match err {
                ChemError::Unbalanceable(_) => "Unbalanceable",
                ChemError::AmbiguousReaction { .. } => "AmbiguousReaction",
                ChemError::UnknownElement(_) => "UnknownElement",
                ChemError::ParseError(_) => "ParseError",
                ChemError::InvalidStoichiometry(_) => "InvalidStoichiometry",
                ChemError::Core(_) => "CoreError",
                ChemError::Unit(_) => "UnitError",
            };
            err_tag(code, &err.to_string())
        }
    }
}

#[cfg(feature = "phys")]
fn exec_dimcheck(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "dimcheck expects dimcheck(<rel>, <var=dim;...>)");
    }
    let mut var_dims = Vec::new();
    for pair in args[1].split([';', ',']).filter(|s| !s.trim().is_empty()) {
        let Some((v, d)) = pair.split_once('=') else {
            return err_tag("InvalidArgs", "invalid dim specification");
        };
        let Some(dv) = parse_dim_name(d) else {
            return err_tag("UnknownDimension", d.trim());
        };
        var_dims.push((v.trim().to_string(), dv));
    }

    let mut arena = ExprArena::new();
    let rel = match parse_expr(args[0].trim(), ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return err_tag("ParseError", &err.to_string()),
    };
    let res = prove_dimensional_consistency(&arena, rel, &var_dims);
    if res.valid {
        ok_tag("valid")
    } else {
        err_tag(
            "UnitMismatch",
            res.reason.as_deref().unwrap_or("dimensional mismatch"),
        )
    }
}

fn ok_tag(s: &str) -> String {
    format!("<r>{s}</r>")
}

fn err_tag(code: &str, msg: &str) -> String {
    format!("<err code=\"{code}\">{msg}</err>")
}

fn err_from_qedx(err: &QedxError) -> String {
    let code = match err {
        QedxError::FuelExhausted => "FuelExhausted",
        QedxError::NodeLimitExceeded => "NodeLimitExceeded",
        QedxError::BitLimitExceeded => "BitLimitExceeded",
        QedxError::DivisionByZero => "DivisionByZero",
        QedxError::DomainError(_) => "DomainError",
        QedxError::InvalidExpression(_) => "InvalidExpression",
        QedxError::ProofVerificationFailed { .. } => "ProofVerificationFailed",
    };
    err_tag(code, &err.to_string())
}

fn err_from_unit(err: &UnitError) -> String {
    let code = match err {
        UnitError::Mismatch { .. } => "UnitMismatch",
        UnitError::ExponentOverflow => "ExponentOverflow",
        UnitError::AffineUnitArithmetic(_) => "AffineUnitArithmetic",
        UnitError::UnknownUnit(_) => "UnknownUnit",
        UnitError::Core(e) => return err_from_qedx(e),
    };
    err_tag(code, &err.to_string())
}

fn strip_calc_tags(s: &str) -> &str {
    let s = s.trim();
    for (open, close) in [("<c>", "</c>"), ("<calc>", "</calc>")] {
        if let Some(rest) = s.strip_prefix(open)
            && let Some(inner) = rest.strip_suffix(close)
        {
            return inner;
        }
    }
    s
}

fn strip_result_tag(s: &str) -> Option<&str> {
    s.strip_prefix("<r>").and_then(|r| r.strip_suffix("</r>"))
}

fn split_assignment(s: &str) -> Option<(&str, &str)> {
    let eq_idx = s.find('=')?;
    // Ignore <=, >=, !=, ==
    if eq_idx > 0 && matches!(s.as_bytes()[eq_idx - 1], b'<' | b'>' | b'!') {
        return None;
    }
    if s.as_bytes().get(eq_idx + 1) == Some(&b'=') {
        return None;
    }
    let lhs = s[..eq_idx].trim();
    let rhs = s[eq_idx + 1..].trim();
    if lhs.is_empty() || rhs.is_empty() {
        return None;
    }
    let valid_ident = lhs
        .bytes()
        .enumerate()
        .all(|(i, b)| (b.is_ascii_alphabetic() || b == b'_') || (i > 0 && b.is_ascii_digit()));
    if !valid_ident || is_reserved_cmd(lhs) {
        return None;
    }
    Some((lhs, rhs))
}

fn is_reserved_cmd(s: &str) -> bool {
    matches!(
        s,
        "eval"
            | "solve"
            | "convert"
            | "equiv"
            | "balance"
            | "dimcheck"
            | "diff"
            | "integrate"
            | "limit"
            | "taylor"
            | "factor"
    )
}

fn strip_call<'a>(s: &'a str, name: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(name)?.trim_start();
    let inner = rest.strip_prefix('(')?.strip_suffix(')')?;
    Some(inner)
}

fn split_top_args(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'(' | b'{' | b'[' => depth += 1,
            b')' | b'}' | b']' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn substitute_bindings(cmd: &str, bindings: &[(String, String)]) -> String {
    if bindings.is_empty() {
        return cmd.to_string();
    }
    let mut out = String::with_capacity(cmd.len());
    let bytes = cmd.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &cmd[start..i];
            let followed_by_paren = bytes.get(i) == Some(&b'(');
            if !followed_by_paren
                && let Some((_, val)) = bindings.iter().find(|(k, _)| k == ident)
            {
                out.push('(');
                out.push_str(val);
                out.push(')');
                continue;
            }
            out.push_str(ident);
        } else {
            let ch = cmd[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn parse_rat_or_decimal(s: &str, budget: &mut Budget) -> Result<ExactRat, QedxError> {
    if let Some((n_str, d_str)) = s.split_once('/') {
        let num = ExactInt::from_str_radix10(n_str.trim(), budget)?;
        let den = ExactInt::from_str_radix10(d_str.trim(), budget)?;
        ExactRat::new(num, den, budget)
    } else {
        ExactRat::from_decimal_str(s, budget)
    }
}
