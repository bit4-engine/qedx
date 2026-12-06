use qedx_core::{
    Bound, Budget, EquationSolution, ExactInt, ExactRat, ExprArena, ExprId, ExprNode, LimitPoint,
    LimitValue, QedxError, QuadMethod, RelOp, UniPoly, diff, integrate, limit,
    simplify_identities, solve_equation, solve_inequality, substitute, taylor_series, verify_graph,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_units::{Unit, UnitError, convert_rat, lookup_unit};
use qedx_verify::is_equiv_str;

#[cfg(feature = "chem")]
use qedx_chem::{ChemError, balance_reaction, gibbs_free_energy, ph_weak_acid};
#[cfg(feature = "phys")]
use qedx_phys::{
    PhysVar, classify_rlc, parse_dim_name, prove_dimensional_consistency,
    solve_harmonic_oscillator, solve_physics, solve_rc_charging,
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
        if let Some(inner) = strip_call(trimmed, "equiv") {
            return exec_equiv(inner, &self.bindings, &mut budget);
        }
        if let Some(inner) = strip_call(trimmed, "diff") {
            return exec_diff(inner, &self.bindings, &mut budget);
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

        #[cfg(feature = "chem")]
        if let Some(inner) = strip_call(trimmed, "balance") {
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

        exec_eval(trimmed, &self.bindings, &mut budget)
    }
}

/// Parse `expr_str` and substitute only free occurrences of session bindings
/// that are not shadowed by `bound_vars`.
fn parse_with_bindings(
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
    let mut arena = ExprArena::new();
    let root = match parse_with_bindings(expr_str, bindings, &[], &mut arena, budget) {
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
fn err_from_chem(err: &ChemError) -> String {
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
            | "convert"
            | "equiv"
            | "balance"
            | "dimcheck"
            | "diff"
            | "integrate"
            | "limit"
            | "taylor"
            | "factor"
            | "phys"
            | "ode"
            | "ph_weak"
            | "gibbs"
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

pub(crate) fn parse_rat_or_decimal(s: &str, budget: &mut Budget) -> Result<ExactRat, QedxError> {
    if let Some((n_str, d_str)) = s.split_once('/') {
        let num = ExactInt::from_str_radix10(n_str.trim(), budget)?;
        let den = ExactInt::from_str_radix10(d_str.trim(), budget)?;
        ExactRat::new(num, den, budget)
    } else {
        ExactRat::from_decimal_str(s, budget)
    }
}
