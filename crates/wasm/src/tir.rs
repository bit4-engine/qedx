use qedx_core::{
    Bound, Budget, CriticalPointKind, EquationSolution, ExactInt, ExactRat, ExprArena, ExprId,
    ExprNode, LimitPoint, LimitValue, OdeForcing, QedxError, QuadMethod, RelOp, UnaryOp, UniPoly,
    catalan, classify_critical_2d, combinations, diff, erf_f64, expand_expr, extended_gcd,
    factorial, fft_1d, gradient, hessian, integrate, is_prime, least_squares_qr, limit,
    linear_regression, lu_decompose, mod_euclid, nintegrate_simpson, normal_cdf, nroots_interval,
    partial_fractions, permutations, prime_factorize, qr_decompose, simplify, simplify_identities,
    solve_crt, solve_equation, solve_equation_complex, solve_inequality, solve_ode2_const_coeff,
    solve_system_2x2, substitute, summarize, svd_decompose, taylor_series, verify_graph,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_units::{Unit, UnitError, convert_rat, lookup_unit};
use qedx_verify::is_equiv_str;

use crate::matrix_api::{format_matrix_plain, parse_exact_matrix, parse_rat_vector};

#[cfg(feature = "chem")]
use qedx_chem::{
    ChemError, balance_reaction, faraday_electrolysis, gibbs_free_energy, parse_smiles_formula,
    ph_weak_acid,
};
#[cfg(feature = "phys")]
use qedx_phys::{
    PhysError, PhysVar, Vec3Rat, bohr_hydrogen_transition, classify_rlc, lorentz_force,
    parse_dim_name, photoelectric_max_ke_ev, prove_dimensional_consistency, relativistic_kinematics,
    resistors_parallel, resistors_series, solve_harmonic_oscillator, solve_physics,
    solve_rc_charging, solve_rotation_const_alpha,
};

/// Stateful Tool-Integrated Reasoning (TIR) session for Bit4 live browser inference.
///
/// Supports `<c>...</c>` tool calls, AST-scoped session-local bindings (`e1 = ...`),
/// and zero-panic structured `<r>...</r>` / `<err code="...">...</err>` responses.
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

        match classify_assignment(cmd) {
            AssignmentKind::Reserved(ident) => {
                return err_tag(
                    "ReservedIdentifier",
                    &format!("cannot assign to reserved identifier '{ident}'"),
                );
            }
            AssignmentKind::Assign(lhs, rhs) => {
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
            AssignmentKind::None => {}
        }

        self.exec_inner(cmd)
    }

    fn exec_inner(&self, cmd: &str) -> String {
        let trimmed = cmd.trim();
        let mut budget = self.budget_template;

        if let Some(inner) = strip_call(trimmed, "eval") {
            return exec_eval(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "solve") {
            return exec_solve(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "convert") {
            return exec_convert(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "add") {
            return exec_add_qty(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "equiv") {
            return exec_equiv(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "diff") {
            return exec_diff(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "grad") {
            return exec_grad(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "sys2") {
            return exec_sys2(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "ode2") {
            return exec_ode2(inner, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "integrate") {
            return exec_integrate(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "limit") {
            return exec_limit(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "taylor") {
            return exec_taylor(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "factor") {
            return exec_factor(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "expand") {
            return exec_expand(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "partial_fractions") {
            return exec_partial_fractions(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "solve_complex") {
            return exec_solve_complex(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "nintegrate") {
            return exec_nintegrate(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "nroots") {
            return exec_nroots(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "rref") {
            return exec_matrix_unary(inner, "rref", &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "det") {
            return exec_matrix_unary(inner, "det", &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "inv") {
            return exec_matrix_unary(inner, "inv", &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "eig") {
            return exec_matrix_unary(inner, "eig", &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "lu") {
            return exec_matrix_unary(inner, "lu", &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "qr") {
            return exec_matrix_unary(inner, "qr", &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "fft") {
            return exec_fft(inner, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "factor_int") {
            return exec_factor_int(inner, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "is_prime") {
            return exec_is_prime(inner, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "gcd") {
            return exec_gcd(inner, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "crt") {
            return exec_crt(inner, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "factorial") {
            return exec_factorial(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "comb") {
            return exec_comb(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "perm") {
            return exec_perm(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "catalan") {
            return exec_catalan(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "mod") {
            return exec_mod(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "sum") {
            return exec_sum_or_prod(inner, &self.bindings, false, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "prod") {
            return exec_sum_or_prod(inner, &self.bindings, true, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "svd") {
            return exec_svd(inner, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "lstsq") {
            return exec_lstsq(inner, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "stats") {
            return exec_stats(inner);
        }
        if let Some(inner) = strip_call(trimmed, "linreg") {
            return exec_linreg(inner);
        }
        if let Some(inner) = strip_call(trimmed, "erf") {
            return exec_erf(inner);
        }
        if let Some(inner) = strip_call(trimmed, "normal_cdf") {
            return exec_normal_cdf(inner);
        }
        if let Some(inner) = strip_call(trimmed, "hessian") {
            return exec_hessian(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "critical2d") {
            return exec_critical2d(inner, &self.bindings, &mut budget);
        }

        #[cfg(feature = "chem")]
        if let Some(inner) = strip_call(trimmed, "balance_chem").or_else(|| strip_call(trimmed, "balance")) {
            return exec_balance(inner, &mut budget);
        }
        #[cfg(feature = "chem")]
        if let Some(inner) = strip_call(trimmed, "ph_weak") {
            return exec_ph_weak(inner);
        }
        #[cfg(feature = "chem")]
        if let Some(inner) = strip_call(trimmed, "gibbs") {
            return exec_gibbs(inner, &mut budget);
        }
        #[cfg(feature = "chem")]
        if let Some(inner) = strip_call(trimmed, "smiles") {
            return exec_smiles(inner, &mut budget);
        }
        #[cfg(feature = "chem")]
        if let Some(inner) = strip_call(trimmed, "faraday") {
            return exec_faraday(inner);
        }

        #[cfg(feature = "phys")]
        if let Some(inner) = strip_call(trimmed, "dimcheck") {
            return exec_dimcheck(inner, &mut budget);
        }
        #[cfg(feature = "phys")]
        if let Some(inner) = strip_call(trimmed, "phys") {
            return exec_phys(inner, &mut budget);
        }
        #[cfg(feature = "phys")]
        if let Some(inner) = strip_call(trimmed, "ode") {
            return exec_ode(inner, &mut budget);
        }
        #[cfg(feature = "phys")]
        if let Some(inner) = strip_call(trimmed, "cross") {
            return exec_cross(inner, &mut budget);
        }
        #[cfg(feature = "phys")]
        if let Some(inner) = strip_call(trimmed, "relativity") {
            return exec_relativity(inner);
        }
        #[cfg(feature = "phys")]
        if let Some(inner) = strip_call(trimmed, "lorentz") {
            return exec_lorentz(inner, &mut budget);
        }
        #[cfg(feature = "phys")]
        if let Some(inner) = strip_call(trimmed, "rotation") {
            return exec_rotation(inner, &mut budget);
        }
        #[cfg(feature = "phys")]
        if let Some(inner) = strip_call(trimmed, "resistors") {
            return exec_resistors(inner, &mut budget);
        }
        #[cfg(feature = "phys")]
        if let Some(inner) = strip_call(trimmed, "photoelectric") {
            return exec_photoelectric(inner);
        }
        #[cfg(feature = "phys")]
        if let Some(inner) = strip_call(trimmed, "bohr") {
            return exec_bohr(inner);
        }

        // Graduate v0.8.5 & TCB/Ball single-call TIR verbs
        if let Some(paren_idx) = trimmed.find('(')
            && trimmed.ends_with(')')
        {
            let fn_name = trimmed[..paren_idx].trim();
            let inner = trimmed[paren_idx + 1..trimmed.len() - 1].trim();
            if let Some(res) = crate::grad_tir::try_exec_grad(fn_name, inner, &self.bindings, &mut budget) {
                return res;
            }
        }

        exec_eval(trimmed, &self.bindings, &mut budget)
    }
}

/// Parse `expr_str` and substitute only free occurrences of session bindings
/// that are not shadowed by `bound_vars`.
pub(crate) fn parse_with_bindings(
    expr_str: &str,
    bindings: &[(String, String)],
    bound_vars: &[&str],
    arena: &mut ExprArena,
    budget: &mut Budget,
) -> Result<ExprId, String> {
    let mut root = match parse_expr(expr_str, ParseMode::Lenient, arena, budget) {
        Ok(id) => id,
        Err(err) => return Err(err_tag("ParseError", &err.to_string())),
    };
    if bindings.is_empty() {
        return Ok(root);
    }

    let free = arena.free_vars(root);
    for (name, val_str) in bindings {
        if bound_vars.contains(&name.as_str()) {
            continue;
        }
        let sym = arena.intern_sym(name);
        if !free.contains(&sym) {
            continue;
        }
        let val_id = match parse_expr(val_str, ParseMode::Lenient, arena, budget) {
            Ok(id) => id,
            Err(_) => continue,
        };
        root = substitute(arena, root, sym, val_id, budget).map_err(|e| err_from_qedx(&e))?;
    }
    Ok(root)
}

fn exec_eval(expr_str: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let expanded = match expand_inline_combinatorics(expr_str, bindings, budget, 0) {
        Ok(s) => s,
        Err(err_xml) => return err_xml,
    };
    let mut arena = ExprArena::new();
    let root = match parse_with_bindings(&expanded, bindings, &[], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let graph = match simplify_identities(&mut arena, root, budget) {
        Ok(g) => g,
        Err(err) => return err_from_qedx(&err),
    };
    if let Err(err) = verify_graph(&arena, &graph, budget) {
        return err_from_qedx(&err);
    }
    ok_tag(&format_expr(&arena, graph.final_expr, FormatKind::Plain))
}

fn expand_inline_combinatorics(
    expr_str: &str,
    bindings: &[(String, String)],
    budget: &mut Budget,
    depth: usize,
) -> Result<String, String> {
    if depth > 8 {
        return Ok(expr_str.to_string());
    }
    const FUNCS: [&str; 4] = ["comb", "perm", "catalan", "factorial"];
    let bytes = expr_str.as_bytes();
    let mut out = String::with_capacity(expr_str.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let mut matched: Option<&str> = None;
        let is_ident_boundary = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if is_ident_boundary {
            for &fn_name in &FUNCS {
                if expr_str[i..].starts_with(fn_name) {
                    let after_name = &expr_str[i + fn_name.len()..];
                    let trimmed_ws = after_name.len() - after_name.trim_start().len();
                    if after_name[trimmed_ws..].starts_with('(') {
                        matched = Some(fn_name);
                        break;
                    }
                }
            }
        }
        if let Some(fn_name) = matched {
            let after_name_idx = i + fn_name.len();
            let ws_len = expr_str[after_name_idx..]
                .len()
                .saturating_sub(expr_str[after_name_idx..].trim_start().len());
            let open_idx = after_name_idx + ws_len;
            let mut p_depth = 0i32;
            let mut close_idx = None;
            for (rel, ch) in expr_str[open_idx..].char_indices() {
                match ch {
                    '(' => p_depth += 1,
                    ')' => {
                        p_depth -= 1;
                        if p_depth == 0 {
                            close_idx = Some(open_idx + rel);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(end_idx) = close_idx {
                let raw_inner = &expr_str[open_idx + 1..end_idx];
                let inner = expand_inline_combinatorics(raw_inner, bindings, budget, depth + 1)?;
                let res_xml = match fn_name {
                    "comb" => exec_comb(&inner, bindings, budget),
                    "perm" => exec_perm(&inner, bindings, budget),
                    "catalan" => exec_catalan(&inner, bindings, budget),
                    "factorial" => exec_factorial(&inner, bindings, budget),
                    _ => unreachable!(),
                };
                if let Some(val) = res_xml
                    .strip_prefix("<r>")
                    .and_then(|r| r.strip_suffix("</r>"))
                {
                    out.push('(');
                    out.push_str(val.trim());
                    out.push(')');
                    i = end_idx + 1;
                    continue;
                }
                return Err(res_xml);
            }
        }
        let ch = expr_str[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

fn exec_solve(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.is_empty() || args.len() > 2 {
        return err_tag("InvalidArgs", "solve expects solve(<eq_or_ineq>[, <var>])");
    }
    let eq_str = args[0].trim();
    let var_name = args.get(1).map_or("x", |s| s.trim());

    let mut arena = ExprArena::new();
    let parsed = match parse_with_bindings(eq_str, bindings, &[var_name], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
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
        match solve_equation(
            &mut arena,
            lhs,
            rhs,
            sym,
            QuadMethod::QuadraticFormula,
            budget,
        ) {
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

fn exec_convert(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag(
            "InvalidArgs",
            "convert expects convert(<val>, <from_unit>, <to_unit>)",
        );
    }
    let val_raw = args[0].trim();
    let val_resolved = bindings
        .iter()
        .find(|(k, _)| k == val_raw)
        .map_or(val_raw, |(_, v)| v.as_str());

    let val = match parse_rat_or_decimal(val_resolved, budget) {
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

fn split_qty_arg(arg: &str) -> Option<(&str, &str)> {
    let trimmed = arg.trim();
    let (val_s, unit_s) = trimmed.rsplit_once(char::is_whitespace)?;
    let val_t = val_s.trim();
    let unit_t = unit_s.trim();
    if val_t.is_empty() || unit_t.is_empty() {
        return None;
    }
    Some((val_t, unit_t))
}

fn exec_add_qty(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag(
            "InvalidArgs",
            "add expects add(<val1> <unit1>, <val2> <unit2>)",
        );
    }
    let Some((v1_raw, u1_raw)) = split_qty_arg(args[0]) else {
        return err_tag("InvalidArgs", "add first argument must be '<value> <unit>'");
    };
    let Some((v2_raw, u2_raw)) = split_qty_arg(args[1]) else {
        return err_tag("InvalidArgs", "add second argument must be '<value> <unit>'");
    };

    let v1_s = bindings
        .iter()
        .find(|(k, _)| k == v1_raw)
        .map_or(v1_raw, |(_, v)| v.as_str());
    let v2_s = bindings
        .iter()
        .find(|(k, _)| k == v2_raw)
        .map_or(v2_raw, |(_, v)| v.as_str());

    let v1 = match parse_rat_or_decimal(v1_s, budget) {
        Ok(v) => v,
        Err(err) => return err_from_qedx(&err),
    };
    let v2 = match parse_rat_or_decimal(v2_s, budget) {
        Ok(v) => v,
        Err(err) => return err_from_qedx(&err),
    };
    let u1 = match lookup_unit(u1_raw, budget) {
        Ok(u) => u,
        Err(err) => return err_from_unit(&err),
    };
    let u2 = match lookup_unit(u2_raw, budget) {
        Ok(u) => u,
        Err(err) => return err_from_unit(&err),
    };
    if u1.dim != u2.dim {
        return err_tag(
            "UnitMismatch",
            &format!("cannot combine {} with {}", u1.dim, u2.dim),
        );
    }
    let v2_conv = match convert_rat(&v2, &u2, &u1, budget) {
        Ok(v) => v,
        Err(err) => return err_from_unit(&err),
    };
    match v1.add(&v2_conv, budget) {
        Ok(sum) => ok_tag(&format!("{sum} {}", u1.symbol)),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_equiv(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "equiv expects equiv(<lhs>, <rhs>)");
    }
    if bindings.is_empty() {
        let res = is_equiv_str(args[0].trim(), args[1].trim(), budget);
        return ok_tag(if res.equivalent { "true" } else { "false" });
    }
    let mut arena = ExprArena::new();
    let ea = match parse_with_bindings(args[0].trim(), bindings, &[], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let eb = match parse_with_bindings(args[1].trim(), bindings, &[], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let res = qedx_verify::is_equiv_expr(&mut arena, ea, eb, budget);
    ok_tag(if res.equivalent { "true" } else { "false" })
}

fn exec_diff(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.is_empty() || args.len() > 2 {
        return err_tag("InvalidArgs", "diff expects diff(<expr>[, <var>])");
    }
    let var_name = args.get(1).map_or("x", |s| s.trim());
    let mut arena = ExprArena::new();
    let expr =
        match parse_with_bindings(args[0].trim(), bindings, &[var_name], &mut arena, budget) {
            Ok(id) => id,
            Err(err_xml) => return err_xml,
        };
    let var = arena.intern_sym(var_name);
    match diff(&mut arena, expr, var, budget) {
        Ok(d) => ok_tag(&format_expr(&arena, d, FormatKind::Plain)),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_integrate(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.is_empty() || args.len() > 2 {
        return err_tag(
            "InvalidArgs",
            "integrate expects integrate(<expr>[, <var>])",
        );
    }
    let var_name = args.get(1).map_or("x", |s| s.trim());
    let mut arena = ExprArena::new();
    let expr =
        match parse_with_bindings(args[0].trim(), bindings, &[var_name], &mut arena, budget) {
            Ok(id) => id,
            Err(err_xml) => return err_xml,
        };
    let var = arena.intern_sym(var_name);
    match integrate(&mut arena, expr, var, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res.antiderivative, FormatKind::Plain)),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_limit(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "limit expects limit(<expr>, <var>, <point>)");
    }
    let var_name = args[1].trim();
    let pt_str = args[2].trim();
    let point = match pt_str {
        "inf" | "+inf" | "oo" => LimitPoint::PosInf,
        "-inf" | "-oo" => LimitPoint::NegInf,
        _ if pt_str.ends_with('+') => {
            let core = pt_str.strip_suffix('+').unwrap_or(pt_str).trim();
            match parse_rat_or_decimal(core, budget) {
                Ok(r) => LimitPoint::FromRight(r),
                Err(err) => return err_from_qedx(&err),
            }
        }
        _ if pt_str.ends_with('-') => {
            let core = pt_str.strip_suffix('-').unwrap_or(pt_str).trim();
            match parse_rat_or_decimal(core, budget) {
                Ok(r) => LimitPoint::FromLeft(r),
                Err(err) => return err_from_qedx(&err),
            }
        }
        _ => match parse_rat_or_decimal(pt_str, budget) {
            Ok(r) => LimitPoint::Finite(r),
            Err(err) => return err_from_qedx(&err),
        },
    };
    let mut arena = ExprArena::new();
    let expr =
        match parse_with_bindings(args[0].trim(), bindings, &[var_name], &mut arena, budget) {
            Ok(id) => id,
            Err(err_xml) => return err_xml,
        };
    let var = arena.intern_sym(var_name);
    match limit(&mut arena, expr, var, point, budget) {
        Ok(LimitValue::Finite(id)) => ok_tag(&format_expr(&arena, id, FormatKind::Plain)),
        Ok(LimitValue::PosInf) => ok_tag("+inf"),
        Ok(LimitValue::NegInf) => ok_tag("-inf"),
        Ok(LimitValue::DoesNotExist) => ok_tag("DNE"),
        Ok(LimitValue::Indeterminate) => ok_tag("indeterminate"),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_taylor(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag(
            "InvalidArgs",
            "taylor expects taylor(<expr>, <var>, <center>, <order>)",
        );
    }
    let var_name = args[1].trim();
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
    let expr =
        match parse_with_bindings(args[0].trim(), bindings, &[var_name], &mut arena, budget) {
            Ok(id) => id,
            Err(err_xml) => return err_xml,
        };
    let var = arena.intern_sym(var_name);
    match taylor_series(&mut arena, expr, var, &center, order, budget) {
        Ok(poly) => ok_tag(&format_expr(&arena, poly, FormatKind::Plain)),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_factor(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.is_empty() || args.len() > 2 {
        return err_tag("InvalidArgs", "factor expects factor(<poly>[, <var>])");
    }
    let var_name = args.get(1).map_or("x", |s| s.trim());
    let mut arena = ExprArena::new();
    let expr =
        match parse_with_bindings(args[0].trim(), bindings, &[var_name], &mut arena, budget) {
            Ok(id) => id,
            Err(err_xml) => return err_xml,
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
        Err(err) => err_from_chem(&err),
    }
}

#[cfg(feature = "chem")]
fn exec_ph_weak(inner: &str) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "ph_weak expects ph_weak(<C>, <Ka>)");
    }
    let Ok(c) = args[0].trim().parse::<f64>() else {
        return err_tag("InvalidArgs", "invalid concentration C");
    };
    let Ok(ka) = args[1].trim().parse::<f64>() else {
        return err_tag("InvalidArgs", "invalid Ka");
    };
    match ph_weak_acid(c, ka) {
        Ok(res) => ok_tag(&format!(
            "pH={:.4}, pOH={:.4}, [H+]={:.6e} M",
            res.ph, res.poh, res.h_plus_m
        )),
        Err(err) => err_from_chem(&err),
    }
}

#[cfg(feature = "chem")]
fn exec_gibbs(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "gibbs expects gibbs(<dH_kJ>, <dS_J_K>, <T_K>)");
    }
    let dh_kj = match parse_rat_or_decimal(args[0].trim(), budget) {
        Ok(v) => v,
        Err(err) => return err_from_qedx(&err),
    };
    let dh_j = match dh_kj.mul(&ExactRat::from_i32(1000), budget) {
        Ok(v) => v,
        Err(err) => return err_from_qedx(&err),
    };
    let ds_j = match parse_rat_or_decimal(args[1].trim(), budget) {
        Ok(v) => v,
        Err(err) => return err_from_qedx(&err),
    };
    let t_k = match parse_rat_or_decimal(args[2].trim(), budget) {
        Ok(v) => v,
        Err(err) => return err_from_qedx(&err),
    };
    match gibbs_free_energy(&dh_j, &ds_j, &t_k, budget) {
        Ok(res) => ok_tag(&format!(
            "dG = {} J/mol ({:?})",
            res.delta_g_j_mol, res.spontaneity
        )),
        Err(err) => err_from_chem(&err),
    }
}

#[cfg(feature = "chem")]
pub(crate) fn err_from_chem(err: &ChemError) -> String {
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

#[cfg(feature = "phys")]
fn exec_phys(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "phys expects phys(<target>, <k1=v1 u1; ...>)");
    }
    let Some(target) = PhysVar::from_symbol(args[0].trim()) else {
        return err_tag("InvalidArgs", &format!("unknown physics var '{}'", args[0].trim()));
    };
    let givens = match parse_phys_givens(args[1], budget) {
        Ok(g) => g,
        Err(err_xml) => return err_xml,
    };
    let mut arena = ExprArena::new();
    match solve_physics(&mut arena, &givens, target, 1, budget) {
        Ok(paths) if !paths.is_empty() => ok_tag(&format!(
            "{} = {} {}",
            target.symbol(),
            format_expr(&arena, paths[0].final_expr, FormatKind::Plain),
            paths[0].si_unit.symbol
        )),
        Ok(_) => err_tag("Unsolvable", "no derivation path found"),
        Err(err) => err_tag("PhysError", &err.to_string()),
    }
}

#[cfg(feature = "phys")]
fn exec_ode(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() < 4 {
        return err_tag("InvalidArgs", "ode expects ode(rlc|rc|sho, params...)");
    }
    let mut arena = ExprArena::new();
    let t_sym = arena.intern_sym("t");
    match args[0].trim().to_ascii_lowercase().as_str() {
        "rlc" if args.len() == 4 => {
            let Ok(r) = parse_rat_or_decimal(args[1].trim(), budget) else {
                return err_tag("InvalidArgs", "invalid R");
            };
            let Ok(l) = parse_rat_or_decimal(args[2].trim(), budget) else {
                return err_tag("InvalidArgs", "invalid L");
            };
            let Ok(c) = parse_rat_or_decimal(args[3].trim(), budget) else {
                return err_tag("InvalidArgs", "invalid C");
            };
            match classify_rlc(&r, &l, &c, budget) {
                Ok(res) => ok_tag(&format!(
                    "{:?} (alpha={}, omega0^2={})",
                    res.damping, res.alpha, res.omega0_sq
                )),
                Err(err) => err_tag("OdeError", &err.to_string()),
            }
        }
        "rc" if args.len() == 4 => {
            let Ok(r) = parse_rat_or_decimal(args[1].trim(), budget) else {
                return err_tag("InvalidArgs", "invalid R");
            };
            let Ok(c) = parse_rat_or_decimal(args[2].trim(), budget) else {
                return err_tag("InvalidArgs", "invalid C");
            };
            let Ok(v0) = parse_rat_or_decimal(args[3].trim(), budget) else {
                return err_tag("InvalidArgs", "invalid V0");
            };
            match solve_rc_charging(&mut arena, &r, &c, &v0, t_sym, budget) {
                Ok(sol) => ok_tag(&format!(
                    "tau={} s, V(t)={}",
                    sol.tau_s,
                    format_expr(&arena, sol.voltage_expr, FormatKind::Plain)
                )),
                Err(err) => err_tag("OdeError", &err.to_string()),
            }
        }
        "sho" if args.len() == 5 => {
            let Ok(m) = parse_rat_or_decimal(args[1].trim(), budget) else {
                return err_tag("InvalidArgs", "invalid m");
            };
            let Ok(k) = parse_rat_or_decimal(args[2].trim(), budget) else {
                return err_tag("InvalidArgs", "invalid k");
            };
            let Ok(x0) = parse_rat_or_decimal(args[3].trim(), budget) else {
                return err_tag("InvalidArgs", "invalid x0");
            };
            let Ok(v0) = parse_rat_or_decimal(args[4].trim(), budget) else {
                return err_tag("InvalidArgs", "invalid v0");
            };
            match solve_harmonic_oscillator(&mut arena, &m, &k, &x0, &v0, t_sym, budget) {
                Ok(sol) => ok_tag(&format!(
                    "x(t)={}",
                    format_expr(&arena, sol.position_expr, FormatKind::Plain)
                )),
                Err(err) => err_tag("OdeError", &err.to_string()),
            }
        }
        _ => err_tag("InvalidArgs", "unsupported ode specification"),
    }
}

#[cfg(feature = "phys")]
pub(crate) fn parse_phys_givens(
    givens_str: &str,
    budget: &mut Budget,
) -> Result<Vec<(PhysVar, ExactRat, Unit)>, String> {
    let mut givens = Vec::new();
    for item in givens_str.split([';', ',']).map(str::trim).filter(|s| !s.is_empty()) {
        let Some((lhs, rhs)) = item.split_once('=') else {
            return Err(err_tag("InvalidArgs", &format!("invalid given '{item}'")));
        };
        let Some(pv) = PhysVar::from_symbol(lhs.trim()) else {
            return Err(err_tag(
                "InvalidArgs",
                &format!("unknown physics var '{}'", lhs.trim()),
            ));
        };
        let mut parts = rhs.split_whitespace();
        let Some(val_s) = parts.next() else {
            return Err(err_tag("InvalidArgs", &format!("missing value in '{item}'")));
        };
        let unit_s = parts.next().unwrap_or("1");
        let val = parse_rat_or_decimal(val_s, budget).map_err(|e| err_from_qedx(&e))?;
        let unit = lookup_unit(unit_s, budget).map_err(|e| err_from_unit(&e))?;
        givens.push((pv, val, unit));
    }
    Ok(givens)
}

pub(crate) fn ok_tag(s: &str) -> String {
    format!("<r>{s}</r>")
}

pub(crate) fn err_tag(code: &str, msg: &str) -> String {
    format!("<err code=\"{code}\">{msg}</err>")
}

pub(crate) fn err_from_qedx(err: &QedxError) -> String {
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

fn exec_expand(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 1 {
        return err_tag("InvalidArgs", "expand expects 1 expression argument");
    }
    let mut arena = ExprArena::new();
    let expr = match parse_with_bindings(args[0], bindings, &[], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    match expand_expr(&mut arena, expr, budget) {
        Ok(id) => ok_tag(&format_expr(&arena, id, FormatKind::Plain)),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_partial_fractions(
    inner: &str,
    bindings: &[(String, String)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() < 2 || args.len() > 3 {
        return err_tag(
            "InvalidArgs",
            "partial_fractions expects partial_fractions(numer, denom [, var])",
        );
    }
    let var_name = if args.len() == 3 { args[2].trim() } else { "x" };
    let mut arena = ExprArena::new();
    let n_id = match parse_with_bindings(args[0], bindings, &[var_name], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let d_id = match parse_with_bindings(args[1], bindings, &[var_name], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let sym = arena.intern_sym(var_name);
    let numer = match UniPoly::from_expr(&arena, n_id, sym, budget) {
        Ok(Some(p)) => p,
        Ok(None) => return err_tag("InvalidArgs", "numerator must be univariate polynomial"),
        Err(err) => return err_from_qedx(&err),
    };
    let denom = match UniPoly::from_expr(&arena, d_id, sym, budget) {
        Ok(Some(p)) => p,
        Ok(None) => return err_tag("InvalidArgs", "denominator must be univariate polynomial"),
        Err(err) => return err_from_qedx(&err),
    };
    match partial_fractions(&numer, &denom, budget) {
        Ok((quot, terms)) => {
            let mut parts: Vec<String> = Vec::new();
            if !quot.is_zero()
                && let Ok(q_id) = quot.to_expr(&mut arena, sym, budget)
            {
                parts.push(format_expr(&arena, q_id, FormatKind::Plain));
            }
            for t in &terms {
                if let (Ok(tn_id), Ok(td_id)) = (
                    t.numer.to_expr(&mut arena, sym, budget),
                    t.denom.to_expr(&mut arena, sym, budget),
                ) {
                    let np = format_expr(&arena, tn_id, FormatKind::Plain);
                    let dp = format_expr(&arena, td_id, FormatKind::Plain);
                    if t.power == 1 {
                        parts.push(format!("({np})/({dp})"));
                    } else {
                        parts.push(format!("({np})/({dp})^{}", t.power));
                    }
                }
            }
            if parts.is_empty() {
                ok_tag("0")
            } else {
                ok_tag(&parts.join(" + "))
            }
        }
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_solve_complex(
    inner: &str,
    bindings: &[(String, String)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.is_empty() || args.len() > 2 {
        return err_tag(
            "InvalidArgs",
            "solve_complex expects solve_complex(eq [, var])",
        );
    }
    let var_name = if args.len() == 2 { args[1].trim() } else { "x" };
    let mut arena = ExprArena::new();
    let parsed = match parse_with_bindings(args[0], bindings, &[var_name], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let sym = arena.intern_sym(var_name);
    let (lhs, rhs) = match arena.node(parsed).clone() {
        ExprNode::Rel(RelOp::Eq, l, r) => (l, r),
        _ => match arena.int(0, budget) {
            Ok(z) => (parsed, z),
            Err(err) => return err_from_qedx(&err),
        },
    };
    match solve_equation_complex(&mut arena, lhs, rhs, sym, QuadMethod::QuadraticFormula, budget) {
        Ok(res) => match res.solution {
            EquationSolution::AllReals => ok_tag(&format!("{var_name} in (-inf, +inf)")),
            EquationSolution::NoRealSolution => ok_tag(&format!("{var_name} in {{}}")),
            EquationSolution::Roots(roots) => {
                let s: Vec<String> = roots
                    .iter()
                    .map(|&r| format_expr(&arena, r, FormatKind::Plain))
                    .collect();
                ok_tag(&format!("{var_name} in {{{}}}", s.join(", ")))
            }
        },
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_nintegrate(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    let (expr_s, var_name, a_s, b_s) = match args.as_slice() {
        [e, a, b] => (*e, "x", *a, *b),
        [e, v, a, b] => (*e, v.trim(), *a, *b),
        _ => {
            return err_tag(
                "InvalidArgs",
                "nintegrate expects nintegrate(expr [, var], a, b)",
            );
        }
    };
    let mut arena = ExprArena::new();
    let expr = match parse_with_bindings(expr_s, bindings, &[var_name], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let var = arena.intern_sym(var_name);
    let (Ok(a), Ok(b)) = (a_s.trim().parse::<f64>(), b_s.trim().parse::<f64>()) else {
        return err_tag("InvalidArgs", "invalid integration bounds");
    };
    match nintegrate_simpson(&arena, expr, var, a, b, 1e-7, budget) {
        Ok(val) => ok_tag(&format!("{val}")),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_nroots(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    let (expr_s, var_name, a_s, b_s) = match args.as_slice() {
        [e, a, b] => (*e, "x", *a, *b),
        [e, v, a, b] => (*e, v.trim(), *a, *b),
        _ => {
            return err_tag("InvalidArgs", "nroots expects nroots(expr [, var], a, b)");
        }
    };
    let mut arena = ExprArena::new();
    let expr = match parse_with_bindings(expr_s, bindings, &[var_name], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let var = arena.intern_sym(var_name);
    let (Ok(a), Ok(b)) = (a_s.trim().parse::<f64>(), b_s.trim().parse::<f64>()) else {
        return err_tag("InvalidArgs", "invalid root interval bounds");
    };
    match nroots_interval(&arena, expr, var, a, b, 400, budget) {
        Ok(roots) => {
            let s: Vec<String> = roots.iter().map(|r| format!("{r}")).collect();
            ok_tag(&format!("{var_name} in {{{}}}", s.join(", ")))
        }
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_matrix_unary(inner: &str, op: &str, budget: &mut Budget) -> String {
    let m = match parse_exact_matrix(inner, budget) {
        Ok(mat) => mat,
        Err(err) => return err_from_qedx(&err),
    };
    match op {
        "rref" => match m.rref(budget) {
            Ok(res) => ok_tag(&format_matrix_plain(&res.matrix)),
            Err(err) => err_from_qedx(&err),
        },
        "det" => match m.det(budget) {
            Ok(d) => ok_tag(&d.to_string()),
            Err(err) => err_from_qedx(&err),
        },
        "inv" => match m.inverse(budget) {
            Ok(Some(inv)) => ok_tag(&format_matrix_plain(&inv)),
            Ok(None) => ok_tag("singular"),
            Err(err) => err_from_qedx(&err),
        },
        "eig" => {
            let mut arena = ExprArena::new();
            match m.eigenvalues(&mut arena, budget) {
                Ok(EquationSolution::Roots(roots)) => {
                    let s: Vec<String> = roots
                        .iter()
                        .map(|&r| format_expr(&arena, r, FormatKind::Plain))
                        .collect();
                    ok_tag(&format!("lambda in {{{}}}", s.join(", ")))
                }
                Ok(EquationSolution::NoRealSolution) => ok_tag("NoRealSolution"),
                Ok(EquationSolution::AllReals) => ok_tag("lambda in (-inf, +inf)"),
                Err(err) => err_from_qedx(&err),
            }
        }
        "lu" => {
            let mf: Vec<Vec<f64>> = (0..m.rows)
                .map(|r| (0..m.cols).map(|c| m.get(r, c).to_f64_approx()).collect())
                .collect();
            match lu_decompose(&mf, budget) {
                Ok(lu) => ok_tag(&format!("P={:?}, det={:.4}", lu.p, lu.det_approx)),
                Err(err) => err_from_qedx(&err),
            }
        }
        "qr" => {
            let mf: Vec<Vec<f64>> = (0..m.rows)
                .map(|r| (0..m.cols).map(|c| m.get(r, c).to_f64_approx()).collect())
                .collect();
            match qr_decompose(&mf, budget) {
                Ok(qr) => ok_tag(&format!("Q={}x{}, R={}x{}", qr.q.len(), qr.q[0].len(), qr.r.len(), qr.r[0].len())),
                Err(err) => err_from_qedx(&err),
            }
        }
        _ => err_tag("InvalidArgs", "unknown matrix op"),
    }
}

fn exec_fft(inner: &str, budget: &mut Budget) -> String {
    let trimmed = inner.trim().trim_start_matches('[').trim_end_matches(']');
    let toks: Vec<&str> = if trimmed.contains(',') || trimmed.contains(';') {
        trimmed
            .split([',', ';'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        trimmed.split_whitespace().collect()
    };
    let mut vals = Vec::with_capacity(toks.len());
    for t in toks {
        let Ok(v) = t.parse::<f64>() else {
            return err_tag("InvalidArgs", "fft expects comma-separated numeric floats");
        };
        vals.push(v);
    }
    match fft_1d(&vals, budget) {
        Ok(bins) => {
            let mags: Vec<String> = bins.iter().map(|b| format!("{:.4}", b.magnitude)).collect();
            ok_tag(&format!("mags=[{}]", mags.join(", ")))
        }
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_factor_int(inner: &str, budget: &mut Budget) -> String {
    let Ok(n) = ExactInt::from_str_radix10(inner.trim(), budget) else {
        return err_tag("InvalidArgs", "factor_int expects a positive integer");
    };
    match prime_factorize(&n, budget) {
        Ok(factors) => {
            if factors.is_empty() {
                return ok_tag("1");
            }
            let parts: Vec<String> = factors
                .iter()
                .map(|(p, e)| {
                    if *e == 1 {
                        p.to_string()
                    } else {
                        format!("{p}^{e}")
                    }
                })
                .collect();
            ok_tag(&parts.join(" * "))
        }
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_is_prime(inner: &str, budget: &mut Budget) -> String {
    let Ok(n) = ExactInt::from_str_radix10(inner.trim(), budget) else {
        return err_tag("InvalidArgs", "is_prime expects an integer");
    };
    match is_prime(&n, budget) {
        Ok(ans) => ok_tag(if ans { "true" } else { "false" }),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_gcd(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "gcd expects gcd(a, b)");
    }
    let (Ok(a), Ok(b)) = (
        ExactInt::from_str_radix10(args[0].trim(), budget),
        ExactInt::from_str_radix10(args[1].trim(), budget),
    ) else {
        return err_tag("InvalidArgs", "gcd arguments must be integers");
    };
    match extended_gcd(&a, &b, budget) {
        Ok(eg) => ok_tag(&format!("{}", eg.g)),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_crt(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    let mut congs: Vec<(ExactInt, ExactInt)> = Vec::new();
    if inner.contains(';') || inner.contains("mod") {
        for part in inner.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let Some((a_s, m_s)) = part.split_once("mod") else {
                return err_tag("InvalidArgs", "crt expects 'a1 mod m1; a2 mod m2' or crt(a1,m1,a2,m2)");
            };
            let (Ok(a), Ok(m)) = (
                ExactInt::from_str_radix10(a_s.trim(), budget),
                ExactInt::from_str_radix10(m_s.trim(), budget),
            ) else {
                return err_tag("InvalidArgs", "invalid integer in crt");
            };
            congs.push((a, m));
        }
    } else if args.len() >= 2 && args.len().is_multiple_of(2) {
        let (pairs, _) = args.as_chunks::<2>();
        for pair in pairs {
            let (Ok(a), Ok(m)) = (
                ExactInt::from_str_radix10(pair[0].trim(), budget),
                ExactInt::from_str_radix10(pair[1].trim(), budget),
            ) else {
                return err_tag("InvalidArgs", "invalid integer in crt");
            };
            congs.push((a, m));
        }
    } else {
        return err_tag(
            "InvalidArgs",
            "crt expects pairs crt(a1, m1, a2, m2) or 'a1 mod m1; a2 mod m2'",
        );
    }
    match solve_crt(&congs, budget) {
        Ok(Some(sol)) => ok_tag(&format!("{} mod {}", sol.remainder, sol.modulus)),
        Ok(None) => ok_tag("NoSolution"),
        Err(err) => err_from_qedx(&err),
    }
}

fn strip_result_tag(s: &str) -> Option<&str> {
    s.strip_prefix("<r>").and_then(|r| r.strip_suffix("</r>"))
}

enum AssignmentKind<'a> {
    None,
    Reserved(&'a str),
    Assign(&'a str, &'a str),
}

fn classify_assignment(s: &str) -> AssignmentKind<'_> {
    let Some(eq_idx) = s.find('=') else {
        return AssignmentKind::None;
    };
    // Ignore <=, >=, !=, ==
    if eq_idx > 0 && matches!(s.as_bytes()[eq_idx - 1], b'<' | b'>' | b'!') {
        return AssignmentKind::None;
    }
    if s.as_bytes().get(eq_idx + 1) == Some(&b'=') {
        return AssignmentKind::None;
    }
    let lhs = s[..eq_idx].trim();
    let rhs = s[eq_idx + 1..].trim();
    if lhs.is_empty() || rhs.is_empty() {
        return AssignmentKind::None;
    }
    let valid_ident = lhs
        .bytes()
        .enumerate()
        .all(|(i, b)| (b.is_ascii_alphabetic() || b == b'_') || (i > 0 && b.is_ascii_digit()));
    if !valid_ident {
        return AssignmentKind::None;
    }
    if is_reserved_ident(lhs) {
        return AssignmentKind::Reserved(lhs);
    }
    AssignmentKind::Assign(lhs, rhs)
}

fn is_reserved_ident(s: &str) -> bool {
    matches!(
        s,
        "pi" | "e"
            | "i"
            | "eval"
            | "solve"
            | "solve_complex"
            | "convert"
            | "equiv"
            | "balance"
            | "dimcheck"
            | "diff"
            | "grad"
            | "sys2"
            | "ode2"
            | "integrate"
            | "nintegrate"
            | "nroots"
            | "limit"
            | "taylor"
            | "factor"
            | "expand"
            | "partial_fractions"
            | "rref"
            | "det"
            | "inv"
            | "eig"
            | "lu"
            | "qr"
            | "fft"
            | "factor_int"
            | "is_prime"
            | "gcd"
            | "crt"
            | "factorial"
            | "comb"
            | "perm"
            | "catalan"
            | "mod"
            | "sum"
            | "prod"
            | "svd"
            | "lstsq"
            | "stats"
            | "linreg"
            | "erf"
            | "normal_cdf"
            | "hessian"
            | "critical2d"
            | "phys"
            | "ode"
            | "cross"
            | "relativity"
            | "bohr"
            | "ph_weak"
            | "gibbs"
            | "smiles"
            | "faraday"
    )
}

fn strip_call<'a>(s: &'a str, name: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(name)?.trim_start();
    if !rest.starts_with('(') {
        return None;
    }
    let mut depth = 0i32;
    let mut end_idx = None;
    for (idx, ch) in rest.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end_idx = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let end = end_idx?;
    if end + 1 != rest.len() {
        return None;
    }
    Some(&rest[1..end])
}

pub(crate) fn split_top_args(s: &str) -> Vec<&str> {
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

pub fn parse_rat_or_decimal(s: &str, budget: &mut Budget) -> Result<ExactRat, QedxError> {
    if let Some((n_str, d_str)) = s.split_once('/') {
        let num = ExactInt::from_str_radix10(n_str.trim(), budget)?;
        let den = ExactInt::from_str_radix10(d_str.trim(), budget)?;
        ExactRat::new(num, den, budget)
    } else {
        ExactRat::from_decimal_str(s, budget)
    }
}

fn exec_grad(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.is_empty() {
        return err_tag("InvalidArgs", "grad expects grad(expr, v1, v2, ...)");
    }
    let var_names: Vec<&str> = if args.len() == 1 {
        vec!["x", "y"]
    } else {
        args[1..].iter().map(|s| s.trim()).collect()
    };
    let mut arena = ExprArena::new();
    let expr = match parse_with_bindings(args[0], bindings, &var_names, &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let syms: Vec<_> = var_names.iter().map(|v| arena.intern_sym(v)).collect();
    match gradient(&mut arena, expr, &syms, budget) {
        Ok(parts) => {
            let rendered: Vec<String> = parts
                .iter()
                .map(|&p| format_expr(&arena, p, FormatKind::Plain))
                .collect();
            ok_tag(&format!("[{}]", rendered.join(", ")))
        }
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_sys2(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 && args.len() != 4 {
        return err_tag("InvalidArgs", "sys2 expects sys2(eq1, eq2 [, x, y])");
    }
    let vx = if args.len() == 4 { args[2].trim() } else { "x" };
    let vy = if args.len() == 4 { args[3].trim() } else { "y" };
    let mut arena = ExprArena::new();
    let e1 = match parse_with_bindings(args[0], bindings, &[vx, vy], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let e2 = match parse_with_bindings(args[1], bindings, &[vx, vy], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let sx = arena.intern_sym(vx);
    let sy = arena.intern_sym(vy);
    match solve_system_2x2(&mut arena, e1, e2, sx, sy, budget) {
        Ok(pairs) => {
            if pairs.is_empty() {
                return ok_tag("no real solutions");
            }
            let rendered: Vec<String> = pairs
                .iter()
                .map(|&(px, py)| {
                    format!(
                        "({}, {})",
                        format_expr(&arena, px, FormatKind::Plain),
                        format_expr(&arena, py, FormatKind::Plain)
                    )
                })
                .collect();
            ok_tag(&rendered.join(", "))
        }
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_ode2(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 5 && args.len() != 6 {
        return err_tag("InvalidArgs", "ode2 expects ode2(a, b, c, y0, dy0 [, const_k])");
    }
    let mut vals = Vec::with_capacity(args.len());
    for a in &args {
        match parse_rat_or_decimal(a, budget) {
            Ok(r) => vals.push(r),
            Err(err) => return err_from_qedx(&err),
        }
    }
    let forcing = if vals.len() == 6 {
        OdeForcing::Constant(vals[5].clone())
    } else {
        OdeForcing::Zero
    };
    let mut arena = ExprArena::new();
    let t_sym = arena.intern_sym("t");
    match solve_ode2_const_coeff(
        &mut arena,
        &vals[0],
        &vals[1],
        &vals[2],
        &vals[3],
        &vals[4],
        t_sym,
        &forcing,
        budget,
    ) {
        Ok(sol) => ok_tag(&format_expr(&arena, sol.y_expr, FormatKind::Plain)),
        Err(err) => err_from_qedx(&err),
    }
}

#[cfg(feature = "chem")]
fn exec_smiles(inner: &str, budget: &mut Budget) -> String {
    let smi = inner.trim().trim_matches('"').trim_matches('\'');
    match parse_smiles_formula(smi, budget) {
        Ok(a) => ok_tag(&format!(
            "{} (M={:.4} g/mol, IHD={})",
            a.hill_formula,
            a.molar_mass_g_mol.to_f64_approx(),
            a.ihd
        )),
        Err(err) => err_from_chem(&err),
    }
}

#[cfg(feature = "chem")]
fn exec_faraday(inner: &str) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag("InvalidArgs", "faraday expects faraday(I_A, t_s, n_e, M_g_mol)");
    }
    let (Ok(cur), Ok(t), Ok(n), Ok(m)) = (
        args[0].parse::<f64>(),
        args[1].parse::<f64>(),
        args[2].parse::<u32>(),
        args[3].parse::<f64>(),
    ) else {
        return err_tag("InvalidArgs", "invalid numeric arguments for faraday");
    };
    match faraday_electrolysis(cur, t, n, m) {
        Ok(res) => ok_tag(&format!(
            "m={:.4} g ({:.4} mol)",
            res.mass_deposited_g, res.moles_deposited
        )),
        Err(err) => err_from_chem(&err),
    }
}

#[cfg(feature = "phys")]
pub(crate) fn err_from_phys(err: &PhysError) -> String {
    let code = match err {
        PhysError::NoPathFound(_) => "NoPathFound",
        PhysError::InvalidPhysicalDomain(_) => "InvalidPhysicalDomain",
        PhysError::Unit(_) => "UnitError",
        PhysError::Core(_) => "CoreError",
    };
    err_tag(code, &err.to_string())
}

#[cfg(feature = "phys")]
fn exec_cross(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 6 {
        return err_tag("InvalidArgs", "cross expects cross(ax, ay, az, bx, by, bz)");
    }
    let mut nums = Vec::with_capacity(6);
    for s in args {
        match parse_rat_or_decimal(s, budget) {
            Ok(r) => nums.push(r),
            Err(err) => return err_from_qedx(&err),
        }
    }
    let va = Vec3Rat::new(nums[0].clone(), nums[1].clone(), nums[2].clone());
    let vb = Vec3Rat::new(nums[3].clone(), nums[4].clone(), nums[5].clone());
    match va.cross(&vb, budget) {
        Ok(c) => ok_tag(&format!("[{}, {}, {}]", c.x, c.y, c.z)),
        Err(err) => err_from_phys(&err),
    }
}

#[cfg(feature = "phys")]
fn exec_relativity(inner: &str) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "relativity expects relativity(mass_kg, beta)");
    }
    let (Ok(m), Ok(beta)) = (args[0].parse::<f64>(), args[1].parse::<f64>()) else {
        return err_tag("InvalidArgs", "invalid floats for relativity");
    };
    match relativistic_kinematics(m, beta) {
        Ok(r) => ok_tag(&format!(
            "gamma={:.6}, E={:.4e} J, K={:.4e} J",
            r.gamma, r.total_energy_j, r.kinetic_energy_j
        )),
        Err(err) => err_from_phys(&err),
    }
}

#[cfg(feature = "phys")]
fn exec_bohr(inner: &str) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "bohr expects bohr(n_init, n_final)");
    }
    let (Ok(n1), Ok(n2)) = (args[0].parse::<u32>(), args[1].parse::<u32>()) else {
        return err_tag("InvalidArgs", "bohr levels must be positive integers");
    };
    match bohr_hydrogen_transition(n1, n2) {
        Ok(b) => ok_tag(&format!(
            "dE={:.4} eV, lambda={:.2} nm",
            b.delta_e_ev, b.wavelength_nm
        )),
        Err(err) => err_from_phys(&err),
    }
}

#[cfg(feature = "phys")]
fn exec_lorentz(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 10 {
        return err_tag(
            "InvalidArgs",
            "lorentz expects lorentz(q, ex, ey, ez, vx, vy, vz, bx, by, bz)",
        );
    }
    let mut vals = Vec::with_capacity(10);
    for a in args {
        match parse_rat_or_decimal(a, budget) {
            Ok(v) => vals.push(v),
            Err(err) => return err_from_qedx(&err),
        }
    }
    let e_vec = Vec3Rat::new(vals[1].clone(), vals[2].clone(), vals[3].clone());
    let v_vec = Vec3Rat::new(vals[4].clone(), vals[5].clone(), vals[6].clone());
    let b_vec = Vec3Rat::new(vals[7].clone(), vals[8].clone(), vals[9].clone());
    match lorentz_force(&vals[0], &e_vec, &v_vec, &b_vec, budget) {
        Ok(f) => ok_tag(&format!("[{}, {}, {}] N", f.x, f.y, f.z)),
        Err(err) => err_from_phys(&err),
    }
}

#[cfg(feature = "phys")]
fn exec_rotation(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 && args.len() != 5 {
        return err_tag(
            "InvalidArgs",
            "rotation expects rotation(I, tau, omega0, t[, ke|theta])",
        );
    }
    let mut vals = Vec::with_capacity(4);
    for a in &args[..4] {
        match parse_rat_or_decimal(a, budget) {
            Ok(v) => vals.push(v),
            Err(err) => return err_from_qedx(&err),
        }
    }
    let mode = args
        .get(4)
        .map_or("ke", |s| s.trim())
        .to_ascii_lowercase();
    let res = match solve_rotation_const_alpha(&vals[0], &vals[1], &vals[2], &vals[3], budget) {
        Ok(r) => r,
        Err(err) => return err_from_phys(&err),
    };
    match mode.as_str() {
        "ke" | "k_rot" => ok_tag(&format!("{} J", res.ke_rot_j)),
        "theta" | "delta_theta" => ok_tag(&format!("{} rad", res.delta_theta)),
        _ => err_tag("InvalidArgs", "rotation mode must be 'ke' or 'theta'"),
    }
}

#[cfg(feature = "phys")]
fn exec_resistors(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "resistors expects resistors(r1, r2, r3)");
    }
    let mut vals = Vec::with_capacity(3);
    for a in args {
        match parse_rat_or_decimal(a, budget) {
            Ok(v) => vals.push(v),
            Err(err) => return err_from_qedx(&err),
        }
    }
    let r_par = match resistors_parallel(&[vals[0].clone(), vals[1].clone()], budget) {
        Ok(v) => v,
        Err(err) => return err_from_phys(&err),
    };
    match resistors_series(&[r_par, vals[2].clone()], budget) {
        Ok(r_tot) => ok_tag(&format!("{r_tot} Ohm")),
        Err(err) => err_from_phys(&err),
    }
}

#[cfg(feature = "phys")]
fn exec_photoelectric(inner: &str) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag(
            "InvalidArgs",
            "photoelectric expects photoelectric(lambda_nm, phi_ev)",
        );
    }
    let (Ok(lambda_nm), Ok(phi_ev)) = (args[0].trim().parse::<f64>(), args[1].trim().parse::<f64>())
    else {
        return err_tag("InvalidArgs", "invalid floats for photoelectric");
    };
    match photoelectric_max_ke_ev(lambda_nm, phi_ev) {
        Ok(res) if res.ejected => ok_tag(&format!("{:.3} eV", res.max_ke_ev)),
        Ok(_) => ok_tag("0 eV (no photoelectrons ejected)"),
        Err(err) => err_from_phys(&err),
    }
}

fn eval_bound_i64(
    s: &str,
    bindings: &[(String, String)],
    budget: &mut Budget,
) -> Result<i64, String> {
    let mut arena = ExprArena::new();
    let id = parse_with_bindings(s, bindings, &[], &mut arena, budget)?;
    let sim = simplify_identities(&mut arena, id, budget).map_err(|e| err_from_qedx(&e))?;
    match arena.node(sim.final_expr) {
        ExprNode::Rat(r) if r.is_int() => r
            .num()
            .to_i64()
            .ok_or_else(|| err_tag("InvalidArgs", "integer bound out of i64 range")),
        _ => Err(err_tag("InvalidArgs", "bound must evaluate to an integer")),
    }
}

fn exec_factorial(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 1 {
        return err_tag("InvalidArgs", "factorial expects factorial(n)");
    }
    let mut arena = ExprArena::new();
    let arg_id = match parse_with_bindings(args[0], bindings, &[], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let arg_s = match simplify_identities(&mut arena, arg_id, budget) {
        Ok(g) => g.final_expr,
        Err(err) => return err_from_qedx(&err),
    };
    if let ExprNode::Rat(r) = arena.node(arg_s) {
        if !r.is_int() || r.is_neg() {
            return err_tag("DomainError", "factorial requires non-negative integer");
        }
        let Some(n) = r.num().to_i64().and_then(|v| u32::try_from(v).ok()) else {
            return err_tag("InvalidArgs", "factorial argument out of u32 range");
        };
        if n > 5000 {
            return err_tag("BudgetExceeded", "factorial(n) limit is n <= 5000 in TIR");
        }
        return match factorial(n, budget) {
            Ok(v) => ok_tag(&format!("{v}")),
            Err(err) => err_from_qedx(&err),
        };
    }
    match arena.unary(UnaryOp::Factorial, arg_s, budget) {
        Ok(node) => ok_tag(&format_expr(&arena, node, FormatKind::Plain)),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_comb(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "comb expects comb(n, k)");
    }
    let Ok(n) = eval_bound_i64(args[0], bindings, budget) else {
        let mut arena = ExprArena::new();
        let src = format!("comb({}, {})", args[0], args[1]);
        return match parse_with_bindings(&src, bindings, &[], &mut arena, budget) {
            Ok(id) => match simplify_identities(&mut arena, id, budget) {
                Ok(g) => ok_tag(&format_expr(&arena, g.final_expr, FormatKind::Plain)),
                Err(e) => err_from_qedx(&e),
            },
            Err(e) => e,
        };
    };
    let Ok(k) = eval_bound_i64(args[1], bindings, budget) else {
        return err_tag("InvalidArgs", "comb second argument must be an integer");
    };
    if n < 0 || k < 0 {
        return err_tag("DomainError", "comb(n, k) requires non-negative integers");
    }
    let (Ok(nu), Ok(ku)) = (u32::try_from(n), u32::try_from(k)) else {
        return err_tag("InvalidArgs", "comb arguments out of range");
    };
    match combinations(nu, ku, budget) {
        Ok(v) => ok_tag(&format!("{v}")),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_perm(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "perm expects perm(n, k)");
    }
    let n = match eval_bound_i64(args[0], bindings, budget) {
        Ok(v) => v,
        Err(err_xml) => return err_xml,
    };
    let k = match eval_bound_i64(args[1], bindings, budget) {
        Ok(v) => v,
        Err(err_xml) => return err_xml,
    };
    if n < 0 || k < 0 {
        return err_tag("DomainError", "perm(n, k) requires non-negative integers");
    }
    let (Ok(nu), Ok(ku)) = (u32::try_from(n), u32::try_from(k)) else {
        return err_tag("InvalidArgs", "perm arguments out of range");
    };
    match permutations(nu, ku, budget) {
        Ok(v) => ok_tag(&format!("{v}")),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_catalan(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 1 {
        return err_tag("InvalidArgs", "catalan expects catalan(n)");
    }
    let n = match eval_bound_i64(args[0], bindings, budget) {
        Ok(v) => v,
        Err(err_xml) => return err_xml,
    };
    if n < 0 {
        return err_tag("DomainError", "catalan(n) requires non-negative integer");
    }
    let Ok(nu) = u32::try_from(n) else {
        return err_tag("InvalidArgs", "catalan argument out of range");
    };
    match catalan(nu, budget) {
        Ok(v) => ok_tag(&format!("{v}")),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_mod(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "mod expects mod(a, m)");
    }
    let a = match eval_bound_i64(args[0], bindings, budget) {
        Ok(v) => v,
        Err(err_xml) => return err_xml,
    };
    let m = match eval_bound_i64(args[1], bindings, budget) {
        Ok(v) => v,
        Err(err_xml) => return err_xml,
    };
    let ai = ExactInt::from_i64(a);
    let mi = ExactInt::from_i64(m);
    match mod_euclid(&ai, &mi, budget) {
        Ok(v) => ok_tag(&format!("{v}")),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_sum_or_prod(
    inner: &str,
    bindings: &[(String, String)],
    is_prod: bool,
    budget: &mut Budget,
) -> String {
    let fn_name = if is_prod { "prod" } else { "sum" };
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag(
            "InvalidArgs",
            &format!("{fn_name} expects {fn_name}(expr, var, lo, hi)"),
        );
    }
    let var_name = args[1].trim();
    if var_name.is_empty() {
        return err_tag("InvalidArgs", "loop variable cannot be empty");
    }
    let lo = match eval_bound_i64(args[2], bindings, budget) {
        Ok(v) => v,
        Err(err_xml) => return err_xml,
    };
    let hi = match eval_bound_i64(args[3], bindings, budget) {
        Ok(v) => v,
        Err(err_xml) => return err_xml,
    };
    let count = hi.saturating_sub(lo).saturating_add(1);
    if count > 10_000 {
        return err_tag(
            "BudgetExceeded",
            &format!("{fn_name} supports at most 10000 iterations"),
        );
    }
    let mut arena = ExprArena::new();
    let body = match parse_with_bindings(args[0], bindings, &[var_name], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let var_sym = arena.intern_sym(var_name);
    let mut acc = match arena.int(if is_prod { 1 } else { 0 }, budget) {
        Ok(id) => id,
        Err(err) => return err_from_qedx(&err),
    };
    if lo <= hi {
        for k in lo..=hi {
            let k_val = match arena.int(k, budget) {
                Ok(id) => id,
                Err(err) => return err_from_qedx(&err),
            };
            let inst = match substitute(&mut arena, body, var_sym, k_val, budget) {
                Ok(id) => id,
                Err(err) => return err_from_qedx(&err),
            };
            let inst_s = match simplify_identities(&mut arena, inst, budget) {
                Ok(g) => g.final_expr,
                Err(err) => return err_from_qedx(&err),
            };
            let comb = if is_prod {
                arena.mul(vec![acc, inst_s], budget)
            } else {
                arena.add(vec![acc, inst_s], budget)
            };
            let raw = match comb {
                Ok(id) => id,
                Err(err) => return err_from_qedx(&err),
            };
            acc = match simplify(&mut arena, raw, budget) {
                Ok(g) => g.final_expr,
                Err(err) => return err_from_qedx(&err),
            };
        }
    }
    ok_tag(&format_expr(&arena, acc, FormatKind::Plain))
}

fn parse_f64_vec(s: &str) -> Result<Vec<f64>, String> {
    let t = s.trim().trim_start_matches('[').trim_end_matches(']');
    let toks: Vec<&str> = if t.contains(',') || t.contains(';') {
        t.split([',', ';']).map(str::trim).filter(|x| !x.is_empty()).collect()
    } else {
        t.split_whitespace().collect()
    };
    if toks.is_empty() {
        return Err(err_tag("InvalidArgs", "numeric vector cannot be empty"));
    }
    let mut out = Vec::with_capacity(toks.len());
    for tok in toks {
        let Ok(v) = tok.parse::<f64>() else {
            return Err(err_tag("InvalidArgs", &format!("invalid float '{tok}'")));
        };
        out.push(v);
    }
    Ok(out)
}

fn exec_svd(inner: &str, budget: &mut Budget) -> String {
    let mat = match parse_exact_matrix(inner, budget) {
        Ok(m) => m,
        Err(err) => return err_from_qedx(&err),
    };
    let mf: Vec<Vec<f64>> = (0..mat.rows)
        .map(|r| (0..mat.cols).map(|c| mat.get(r, c).to_f64_approx()).collect())
        .collect();
    match svd_decompose(&mf, budget) {
        Ok(svd) => {
            let s_str: Vec<String> = svd.s.iter().map(|v| format!("{v:.4}")).collect();
            ok_tag(&format!(
                "S=[{}], U={}x{}, Vt={}x{}",
                s_str.join(", "),
                svd.u.len(),
                svd.u.first().map_or(0, Vec::len),
                svd.vt.len(),
                svd.vt.first().map_or(0, Vec::len)
            ))
        }
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_lstsq(inner: &str, budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "lstsq expects lstsq(A, b)");
    }
    let a = match parse_exact_matrix(args[0], budget) {
        Ok(m) => m,
        Err(err) => return err_from_qedx(&err),
    };
    let b_rats = match parse_rat_vector(args[1], budget) {
        Ok(v) => v,
        Err(err) => return err_from_qedx(&err),
    };
    let af: Vec<Vec<f64>> = (0..a.rows)
        .map(|r| (0..a.cols).map(|c| a.get(r, c).to_f64_approx()).collect())
        .collect();
    let bf: Vec<f64> = b_rats.iter().map(ExactRat::to_f64_approx).collect();
    match least_squares_qr(&af, &bf, budget) {
        Ok(ls) => {
            let xs: Vec<String> = ls.x.iter().map(|v| format!("{v:.4}")).collect();
            ok_tag(&format!(
                "x=[{}], residual={:.4}, rank={}",
                xs.join(", "),
                ls.residual_norm,
                ls.rank
            ))
        }
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_stats(inner: &str) -> String {
    let vals = match parse_f64_vec(inner) {
        Ok(v) => v,
        Err(err_xml) => return err_xml,
    };
    match summarize(&vals) {
        Ok(s) => ok_tag(&format!(
            "mean={:.4}, median={:.4}, std={:.4}, var={:.4}, min={:.4}, max={:.4}",
            s.mean, s.median, s.std_sample, s.variance_sample, s.min, s.max
        )),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_linreg(inner: &str) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "linreg expects linreg([x1, ...], [y1, ...])");
    }
    let xs = match parse_f64_vec(args[0]) {
        Ok(v) => v,
        Err(err_xml) => return err_xml,
    };
    let ys = match parse_f64_vec(args[1]) {
        Ok(v) => v,
        Err(err_xml) => return err_xml,
    };
    match linear_regression(&xs, &ys) {
        Ok(lr) => ok_tag(&format!(
            "y = {:.4}*x + {:.4} (R^2={:.4}, r={:.4})",
            lr.slope, lr.intercept, lr.r_squared, lr.r
        )),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_erf(inner: &str) -> String {
    let Ok(x) = inner.trim().parse::<f64>() else {
        return err_tag("InvalidArgs", "erf expects a single finite number");
    };
    if !x.is_finite() {
        return err_tag("InvalidArgs", "erf expects a finite number");
    }
    ok_tag(&format!("{:.6}", erf_f64(x)))
}

fn exec_normal_cdf(inner: &str) -> String {
    let args = split_top_args(inner);
    let (x, mu, sigma) = match args.as_slice() {
        [xs] => match xs.parse::<f64>() {
            Ok(v) => (v, 0.0, 1.0),
            Err(_) => return err_tag("InvalidArgs", "normal_cdf expects numeric x"),
        },
        [xs, mus, sigs] => match (xs.parse::<f64>(), mus.parse::<f64>(), sigs.parse::<f64>()) {
            (Ok(xv), Ok(mv), Ok(sv)) => (xv, mv, sv),
            _ => return err_tag("InvalidArgs", "normal_cdf expects numeric (x, mu, sigma)"),
        },
        _ => return err_tag("InvalidArgs", "normal_cdf expects normal_cdf(x [, mu, sigma])"),
    };
    match normal_cdf(x, mu, sigma) {
        Ok(v) => ok_tag(&format!("{v:.6}")),
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_hessian(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    let (expr_s, v1_s, v2_s) = match args.as_slice() {
        [e] => (*e, "x", "y"),
        [e, v1, v2] => (*e, v1.trim(), v2.trim()),
        _ => return err_tag("InvalidArgs", "hessian expects hessian(expr [, var1, var2])"),
    };
    let mut arena = ExprArena::new();
    let expr = match parse_with_bindings(expr_s, bindings, &[v1_s, v2_s], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let syms = [arena.intern_sym(v1_s), arena.intern_sym(v2_s)];
    match hessian(&mut arena, expr, &syms, budget) {
        Ok(h) => {
            let rows: Vec<String> = h
                .iter()
                .map(|row| {
                    let cols: Vec<String> = row
                        .iter()
                        .map(|&e| format_expr(&arena, e, FormatKind::Plain))
                        .collect();
                    format!("[{}]", cols.join(", "))
                })
                .collect();
            ok_tag(&format!("[{}]", rows.join(", ")))
        }
        Err(err) => err_from_qedx(&err),
    }
}

fn exec_critical2d(inner: &str, bindings: &[(String, String)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    let (expr_s, v1_s, v2_s) = match args.as_slice() {
        [e] => (*e, "x", "y"),
        [e, v1, v2] => (*e, v1.trim(), v2.trim()),
        _ => return err_tag("InvalidArgs", "critical2d expects critical2d(expr [, x, y])"),
    };
    let mut arena = ExprArena::new();
    let expr = match parse_with_bindings(expr_s, bindings, &[v1_s, v2_s], &mut arena, budget) {
        Ok(id) => id,
        Err(err_xml) => return err_xml,
    };
    let vx = arena.intern_sym(v1_s);
    let vy = arena.intern_sym(v2_s);
    match classify_critical_2d(&mut arena, expr, vx, vy, budget) {
        Ok(pts) => {
            if pts.is_empty() {
                return ok_tag("none");
            }
            let rendered: Vec<String> = pts
                .iter()
                .map(|cp| {
                    let kind_s = match cp.kind {
                        CriticalPointKind::LocalMin => "local_min",
                        CriticalPointKind::LocalMax => "local_max",
                        CriticalPointKind::Saddle => "saddle",
                        CriticalPointKind::Degenerate => "degenerate",
                    };
                    format!(
                        "({}, {}): {kind_s}",
                        format_expr(&arena, cp.x, FormatKind::Plain),
                        format_expr(&arena, cp.y, FormatKind::Plain)
                    )
                })
                .collect();
            ok_tag(&rendered.join("; "))
        }
        Err(err) => err_from_qedx(&err),
    }
}

#[cfg(test)]
mod grad_tests {
    use super::*;

    #[test]
    fn graduate_tir_verbs_all_return_r_without_err() {
        let mut sess = TirSession::new();
        let cases = [
            "tcb_poly_eq((x + 1)^2, x^2 + 2*x + 1)",
            "tcb_deriv(sin(x^2), x, 2*x*cos(x^2))",
            "tcb_antideriv(2*x, x, x^2)",
            "tcb_sos(2*x^2 - 4*x + 5, 2, x - 1, 3, 1)",
            "eval_ball(sin(1)^2 + cos(1)^2 - 1)",
            "curl(-y, x, 0, x, y, z)",
            "laplacian(x^2 + y^2 + z^2, x, y, z)",
            "lagrange2d(x^2 + y^2, x + y - 4, x, y)",
            "laplace(sin(3*t), t, s)",
            "inv_laplace(3/(s^2 + 9), s, t)",
            "expm2(0, 1, -1, 0, t)",
            "pde_mode(heat, 2, 1, 3)",
            "groebner(x^2 + y^2 - 4; x - y, x, y)",
            "residue(sin(z)/z^4, z, 0)",
            "contour_int(1, x^2 + 9, x)",
            "asymptotic((3*x^3)/(x^2 + 1), x)",
            "series_test(1/n^2, n)",
            "sylow(12)",
            "jordan([[2, 1], [0, 2]])",
            "euler_lagrange((1/2)*m*dq^2 - (1/2)*k*q^2, q, dq)",
            "hamiltonian((1/2)*m*dq^2 - (1/2)*k*q^2, dq, p)",
            "poisson(q, p, q, p)",
            "commutator([[0, 1], [1, 0]], [[1, 0], [0, -1]])",
            "minkowski(5, 3, 4, 0, 5, 3, 4, 0)",
            "partition_z(0, 1, 1, 1, 1.0)",
            "huckel(cyclic, 6)",
            "point_group(C2v, 9, -1, 1, 3)",
            "eyring(298.15, 75.0)",
        ];
        for cmd in cases {
            let out = sess.exec(cmd);
            assert!(
                out.starts_with("<r>") && out.ends_with("</r>"),
                "failed graduate TIR cmd `{cmd}` -> `{out}`"
            );
        }
        assert!(sess.exec("tcb_poly_eq(sqrt(x^2), x)").starts_with("<err"));
    }
}
