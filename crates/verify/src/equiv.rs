use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use qedx_core::{
    Budget, ConstKind, ExactRat, ExprArena, ExprId, ExprNode, QedxError, SymId, UniPoly,
    simplify, simplify_identities,
};
use qedx_parse::{ParseMode, parse_expr};
use qedx_units::{convert_rat, lookup_unit};

use crate::eval::{
    ExactEvalVal, PROBE_VALUES, eval_complex_strict, eval_exact_rat, eval_f64_strict,
    expand_bounded, generate_seeded_probes,
};

/// Domain-checking strictness for equivalence queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EquivMode {
    /// Rejects expressions that differ on removable singularities / domain holes
    /// (e.g. `(x^2 - 1)/(x - 1)` vs `x + 1` at `x = 1`, or `sqrt(x^2)` vs `x`).
    StrictDomain,
    /// Treats removable rational denominator holes as generically equivalent
    /// while still catching branch-cut mismatches (`sqrt(x^2)` vs `x`).
    AlgebraicGeneric,
}

const PRIME_STRIDES: [usize; 8] = [1, 5, 7, 11, 13, 17, 19, 23];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EquivStatus {
    Equivalent,
    NotEquivalent(String),
    Indeterminate(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EquivResult {
    pub equivalent: bool,
    pub method: &'static str,
    pub status: EquivStatus,
}

impl EquivResult {
    pub fn ok(method: &'static str) -> Self {
        Self {
            equivalent: true,
            method,
            status: EquivStatus::Equivalent,
        }
    }

    pub fn no(method: &'static str, reason: String) -> Self {
        Self {
            equivalent: false,
            method,
            status: EquivStatus::NotEquivalent(reason),
        }
    }

    pub fn indet(method: &'static str, reason: String) -> Self {
        Self {
            equivalent: false,
            method,
            status: EquivStatus::Indeterminate(reason),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QtyTolerance {
    pub rel_tol: f64,
    pub abs_tol: f64,
    pub check_sig_figs: bool,
}

impl QtyTolerance {
    pub const fn exact() -> Self {
        Self {
            rel_tol: 0.0,
            abs_tol: 0.0,
            check_sig_figs: false,
        }
    }

    pub const fn stem_default() -> Self {
        Self {
            rel_tol: 1e-3,
            abs_tol: 1e-9,
            check_sig_figs: false,
        }
    }
}

/// Multi-stage equivalence check on parsed AST expressions inside `arena`
/// using strict domain semantics (`EquivMode::StrictDomain`).
pub fn is_equiv_expr(
    arena: &mut ExprArena,
    a: ExprId,
    b: ExprId,
    budget: &mut Budget,
) -> EquivResult {
    is_equiv_expr_with_options(arena, a, b, EquivMode::StrictDomain, 0, budget)
}

/// Multi-stage equivalence check with configurable domain strictness and seeded probes.
pub fn is_equiv_expr_with_options(
    arena: &mut ExprArena,
    a: ExprId,
    b: ExprId,
    mode: EquivMode,
    seed: u64,
    budget: &mut Budget,
) -> EquivResult {
    if a == b {
        return EquivResult::ok("hash_consed_eq");
    }

    if mode == EquivMode::StrictDomain
        && let Some(pole_err) = check_denominator_poles(arena, a, b, budget)
    {
        return pole_err;
    }

    // Stage 1: Canonical symbolic + transcendental identity simplification
    if let (Ok(ga), Ok(gb)) = (
        simplify_identities(arena, a, budget),
        simplify_identities(arena, b, budget),
    ) {
        if ga.final_expr == gb.final_expr {
            return EquivResult::ok("canonical_symbolic");
        }
        if let Ok(diff) = arena.sub(ga.final_expr, gb.final_expr, budget)
            && let Ok(gd) = simplify_identities(arena, diff, budget)
            && matches!(arena.node(gd.final_expr), ExprNode::Rat(r) if r.is_zero())
        {
            return EquivResult::ok("canonical_symbolic");
        }
    }

    // Stage 2: Bounded distributive expansion + simplification
    if let (Ok(ea), Ok(eb)) = (expand_bounded(arena, a, budget), expand_bounded(arena, b, budget)) {
        if ea == eb {
            return EquivResult::ok("expanded_symbolic");
        }
        if let Ok(diff) = arena.sub(ea, eb, budget)
            && let Ok(gd) = simplify_identities(arena, diff, budget)
            && matches!(arena.node(gd.final_expr), ExprNode::Rat(r) if r.is_zero())
        {
            return EquivResult::ok("expanded_symbolic");
        }
    }

    // Stage 3: Sign-aware multi-point Schwartz-Zippel (with complex support)
    let mut vars = arena.free_vars(a);
    for v in arena.free_vars(b) {
        if !vars.contains(&v) {
            vars.push(v);
        }
    }

    let has_complex = contains_imag_i(arena, a) || contains_imag_i(arena, b);
    let probes: Vec<ExactRat> = if seed == 0 {
        PROBE_VALUES
            .iter()
            .map(|&(n, d)| ExactRat::Small(n, d))
            .collect()
    } else {
        generate_seeded_probes(seed, 12)
    };
    let trials = if vars.is_empty() { 1 } else { probes.len() };
    let mut agree_count = 0usize;

    for trial in 0..trials {
        let env: Vec<(SymId, ExactRat)> = vars
            .iter()
            .enumerate()
            .map(|(vi, &sym)| {
                let stride = PRIME_STRIDES[vi % PRIME_STRIDES.len()];
                let idx = (trial * stride + vi * 3) % probes.len();
                (sym, probes[idx].clone())
            })
            .collect();

        if has_complex {
            match (
                eval_complex_strict(arena, a, &env),
                eval_complex_strict(arena, b, &env),
            ) {
                (Some(ca), Some(cb)) => {
                    let scale = ca.abs().max(cb.abs()).max(1.0);
                    if (ca - cb).abs() > 1e-9 * scale {
                        return EquivResult::no(
                            "schwartz_zippel_complex",
                            format!(
                                "complex mismatch at test point: ({:.6}+{:.6}i) != ({:.6}+{:.6}i)",
                                ca.re, ca.im, cb.re, cb.im
                            ),
                        );
                    }
                    agree_count += 1;
                }
                (Some(_), None) | (None, Some(_)) => {
                    return EquivResult::no(
                        "schwartz_zippel_complex",
                        String::from("complex domain mismatch at test point"),
                    );
                }
                (None, None) => {}
            }
            continue;
        }

        let ra = eval_exact_rat(arena, a, &env, budget);
        let rb = eval_exact_rat(arena, b, &env, budget);
        match (ra, rb) {
            (Ok(ExactEvalVal::Rat(va)), Ok(ExactEvalVal::Rat(vb))) => {
                if va != vb {
                    return EquivResult::no(
                        "schwartz_zippel",
                        format!("exact mismatch at test point: {va} != {vb}"),
                    );
                }
                agree_count += 1;
                continue;
            }
            (Err(QedxError::FuelExhausted | QedxError::NodeLimitExceeded | QedxError::BitLimitExceeded), _)
            | (_, Err(QedxError::FuelExhausted | QedxError::NodeLimitExceeded | QedxError::BitLimitExceeded)) => {
                return EquivResult::indet("schwartz_zippel", String::from("budget exhausted"));
            }
            _ => {}
        }

        match (
            eval_f64_strict(arena, a, &env),
            eval_f64_strict(arena, b, &env),
        ) {
            (Some(va), Some(vb)) => {
                let scale = va.abs().max(vb.abs()).max(1.0);
                if (va - vb).abs() > 1e-9 * scale {
                    return EquivResult::no(
                        "schwartz_zippel",
                        format!("numerical mismatch at test point: {va} != {vb}"),
                    );
                }
                agree_count += 1;
            }
            (Some(_), None) | (None, Some(_)) => {
                return EquivResult::no(
                    "schwartz_zippel",
                    String::from("domain mismatch at sign-diverse test point"),
                );
            }
            (None, None) => {}
        }
    }

    let needed = if vars.is_empty() { 1 } else { 4 };
    if agree_count >= needed {
        EquivResult::ok(if has_complex {
            "schwartz_zippel_complex"
        } else {
            "schwartz_zippel"
        })
    } else {
        EquivResult::indet(
            "schwartz_zippel",
            format!("insufficient agreeing domain points ({agree_count}/{needed})"),
        )
    }
}

/// String-level equivalence check (`EquivMode::StrictDomain`) for RLVR `\boxed{...}` outputs.
pub fn is_equiv_str(lhs: &str, rhs: &str, budget: &mut Budget) -> EquivResult {
    is_equiv_str_with_options(lhs, rhs, EquivMode::StrictDomain, 0, budget)
}

/// Configurable string-level equivalence check supporting `StrictDomain` vs `AlgebraicGeneric`
/// and seeded Schwartz-Zippel probing.
pub fn is_equiv_str_with_options(
    lhs: &str,
    rhs: &str,
    mode: EquivMode,
    seed: u64,
    budget: &mut Budget,
) -> EquivResult {
    let a_clean = strip_answer_wrappers(lhs);
    let b_clean = strip_answer_wrappers(rhs);

    if let (Some(a_set), Some(b_set)) = (split_solution_set(a_clean), split_solution_set(b_clean)) {
        return compare_solution_sets(&a_set, &b_set, budget);
    }

    let mut arena = ExprArena::new();
    let ea = match parse_expr(a_clean, ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return EquivResult::no("parse", format!("LHS parse error: {err}")),
    };
    let eb = match parse_expr(b_clean, ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return EquivResult::no("parse", format!("RHS parse error: {err}")),
    };

    is_equiv_expr_with_options(&mut arena, ea, eb, mode, seed, budget)
}

fn contains_imag_i(arena: &ExprArena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Const(ConstKind::ImagI) => true,
        ExprNode::Add(xs) | ExprNode::Mul(xs) => xs.iter().any(|&x| contains_imag_i(arena, x)),
        ExprNode::Pow(b, e) | ExprNode::Rel(_, b, e) => {
            contains_imag_i(arena, *b) || contains_imag_i(arena, *e)
        }
        ExprNode::Unary(_, x) => contains_imag_i(arena, *x),
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => false,
    }
}

fn check_denominator_poles(
    arena: &ExprArena,
    a: ExprId,
    b: ExprId,
    budget: &mut Budget,
) -> Option<EquivResult> {
    let mut denoms = Vec::new();
    collect_denominators(arena, a, &mut denoms);
    collect_denominators(arena, b, &mut denoms);
    if denoms.is_empty() {
        return None;
    }

    let mut all_vars = arena.free_vars(a);
    for v in arena.free_vars(b) {
        if !all_vars.contains(&v) {
            all_vars.push(v);
        }
    }

    for denom in denoms {
        let vars = arena.free_vars(denom);
        if vars.len() != 1 {
            continue;
        }
        let var = vars[0];
        let Ok(Some(poly)) = UniPoly::from_expr(arena, denom, var, budget) else {
            continue;
        };
        let Ok(fact) = poly.factor_over_q(budget) else {
            continue;
        };
        for (factor, _) in fact.factors {
            if factor.degree() == 1 {
                let c0 = &factor.coeffs[0];
                let c1 = &factor.coeffs[1];
                if !c1.is_zero()
                    && let Ok(neg_c0) = c0.neg(budget)
                    && let Ok(root) = neg_c0.div(c1, budget)
                {
                    let env: Vec<(SymId, ExactRat)> = all_vars
                        .iter()
                        .map(|&v| {
                            if v == var {
                                (v, root.clone())
                            } else {
                                (v, ExactRat::Small(11, 3))
                            }
                        })
                        .collect();
                    let def_a = is_defined_at(arena, a, &env, budget);
                    let def_b = is_defined_at(arena, b, &env, budget);
                    if def_a != def_b {
                        return Some(EquivResult::no(
                            "domain_pole",
                            format!("domain mismatch at pole {} = {}", arena.sym_name(var), root),
                        ));
                    }
                }
            }
        }
    }
    None
}

fn collect_denominators(arena: &ExprArena, id: ExprId, out: &mut Vec<ExprId>) {
    match arena.node(id) {
        ExprNode::Pow(base, exp) => {
            if let ExprNode::Rat(r) = arena.node(*exp)
                && r.is_neg()
                && !out.contains(base)
            {
                out.push(*base);
            }
            collect_denominators(arena, *base, out);
            collect_denominators(arena, *exp, out);
        }
        ExprNode::Add(xs) | ExprNode::Mul(xs) => {
            for &x in xs {
                collect_denominators(arena, x, out);
            }
        }
        ExprNode::Unary(_, x) => collect_denominators(arena, *x, out),
        ExprNode::Rel(_, l, r) => {
            collect_denominators(arena, *l, out);
            collect_denominators(arena, *r, out);
        }
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => {}
    }
}

fn is_defined_at(
    arena: &ExprArena,
    id: ExprId,
    env: &[(SymId, ExactRat)],
    budget: &mut Budget,
) -> bool {
    match eval_exact_rat(arena, id, env, budget) {
        Ok(ExactEvalVal::Rat(_)) => true,
        Ok(ExactEvalVal::Irrational) => eval_f64_strict(arena, id, env).is_some(),
        Err(_) => false,
    }
}

/// Unit- and tolerance-aware STEM equivalence check (e.g. `"1000 m"` vs `"1 km"`, `"25 °C"` vs `"298.15 K"`).
pub fn is_equiv_qty_str(
    lhs: &str,
    rhs: &str,
    tol: QtyTolerance,
    budget: &mut Budget,
) -> EquivResult {
    let (a_val_s, a_unit_s) = split_value_and_unit(strip_answer_wrappers(lhs));
    let (b_val_s, b_unit_s) = split_value_and_unit(strip_answer_wrappers(rhs));

    let ua = match lookup_unit(a_unit_s, budget) {
        Ok(u) => u,
        Err(err) => return EquivResult::no("units", format!("LHS unit error: {err}")),
    };
    let ub = match lookup_unit(b_unit_s, budget) {
        Ok(u) => u,
        Err(err) => return EquivResult::no("units", format!("RHS unit error: {err}")),
    };

    if ua.dim != ub.dim {
        return EquivResult::no(
            "units",
            format!("UnitMismatch: {} vs {}", ua.dim, ub.dim),
        );
    }

    if tol.check_sig_figs {
        let sa = count_sig_figs(a_val_s);
        let sb = count_sig_figs(b_val_s);
        if sa != sb {
            return EquivResult::no(
                "sig_figs",
                format!("significant figure mismatch: {sa:?} vs {sb:?}"),
            );
        }
    }

    let mut arena = ExprArena::new();
    let ea = match parse_expr(a_val_s, ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return EquivResult::no("parse", format!("LHS value parse error: {err}")),
    };
    let eb = match parse_expr(b_val_s, ParseMode::Lenient, &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return EquivResult::no("parse", format!("RHS value parse error: {err}")),
    };

    let si_unit = match lookup_unit("1", budget) {
        Ok(mut u) => {
            u.dim = ua.dim;
            u
        }
        Err(_) => unreachable!(),
    };

    // Exact rational SI comparison when both simplify to exact rationals
    if let (Ok(ga), Ok(gb)) = (simplify(&mut arena, ea, budget), simplify(&mut arena, eb, budget))
        && let (ExprNode::Rat(ra), ExprNode::Rat(rb)) =
            (arena.node(ga.final_expr), arena.node(gb.final_expr))
    {
        let Ok(si_a) = convert_rat(ra, &ua, &si_unit, budget) else {
            return EquivResult::no("units", String::from("failed SI conversion for LHS"));
        };
        let Ok(si_b) = convert_rat(rb, &ub, &si_unit, budget) else {
            return EquivResult::no("units", String::from("failed SI conversion for RHS"));
        };

        if tol.rel_tol == 0.0 && tol.abs_tol == 0.0 {
            return if si_a == si_b {
                EquivResult::ok("exact_si_quantity")
            } else {
                EquivResult::no("exact_si_quantity", format!("{si_a} != {si_b} (SI)"))
            };
        }

        let fa = si_a.to_f64_approx();
        let fb = si_b.to_f64_approx();
        let bound = tol.abs_tol.max(tol.rel_tol * fa.abs().max(fb.abs()));
        return if (fa - fb).abs() <= bound {
            EquivResult::ok("tolerant_si_quantity")
        } else {
            EquivResult::no("tolerant_si_quantity", format!("{fa} != {fb} (tol {bound})"))
        };
    }

    // Float fallback for irrational quantities (e.g. `5*sqrt(2) m/s` vs `7.071 m/s`)
    let Some(va) = eval_f64_strict(&arena, ea, &[]) else {
        return EquivResult::indet("quantity", String::from("non-constant LHS quantity"));
    };
    let Some(vb) = eval_f64_strict(&arena, eb, &[]) else {
        return EquivResult::indet("quantity", String::from("non-constant RHS quantity"));
    };

    let si_a = ua.scale.to_f64_approx() * va + ua.offset.to_f64_approx();
    let si_b = ub.scale.to_f64_approx() * vb + ub.offset.to_f64_approx();
    let bound = if tol.rel_tol == 0.0 && tol.abs_tol == 0.0 {
        1e-9 * si_a.abs().max(si_b.abs()).max(1.0)
    } else {
        tol.abs_tol.max(tol.rel_tol * si_a.abs().max(si_b.abs()))
    };
    if (si_a - si_b).abs() <= bound {
        EquivResult::ok("numerical_si_quantity")
    } else {
        EquivResult::no("numerical_si_quantity", format!("{si_a} != {si_b} (SI)"))
    }
}

pub(crate) fn strip_answer_wrappers(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        if let Some(rest) = cur.strip_prefix('$').and_then(|r| r.strip_suffix('$')) {
            cur = rest.trim();
            continue;
        }
        if let Some(rest) = cur.strip_prefix("\\boxed{")
            && let Some(inner) = rest.strip_suffix('}')
        {
            cur = inner.trim();
            continue;
        }
        break;
    }
    cur
}

fn split_solution_set(s: &str) -> Option<Vec<&str>> {
    let mut inner = s.trim();
    if let Some(idx) = inner.find("\\in") {
        inner = inner[idx + 3..].trim();
    } else if let Some(idx) = inner.find(" in ") {
        inner = inner[idx + 4..].trim();
    } else if let Some((lhs, rhs)) = inner.split_once('=') {
        let lhs_t = lhs.trim();
        if !lhs_t.is_empty() && lhs_t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            inner = rhs.trim();
        }
    }

    if let Some(r) = inner.strip_prefix("\\{").and_then(|x| x.strip_suffix("\\}")) {
        inner = r.trim();
    } else if let Some(r) = inner.strip_prefix('{').and_then(|x| x.strip_suffix('}')) {
        inner = r.trim();
    }

    if inner.contains(',') {
        let items: Vec<&str> = inner.split(',').map(str::trim).filter(|x| !x.is_empty()).collect();
        if items.len() > 1 {
            return Some(items);
        }
    }
    None
}

fn compare_solution_sets(a: &[&str], b: &[&str], budget: &mut Budget) -> EquivResult {
    let mut arena = ExprArena::new();
    let mut a_ids = Vec::with_capacity(a.len());
    let mut b_ids = Vec::with_capacity(b.len());

    for item in a {
        match parse_expr(item, ParseMode::Lenient, &mut arena, budget) {
            Ok(id) => a_ids.push(id),
            Err(err) => return EquivResult::no("parse", format!("set item parse error: {err}")),
        }
    }
    for item in b {
        match parse_expr(item, ParseMode::Lenient, &mut arena, budget) {
            Ok(id) => b_ids.push(id),
            Err(err) => return EquivResult::no("parse", format!("set item parse error: {err}")),
        }
    }

    let all_a_in_b = a_ids.iter().all(|&ai| {
        b_ids
            .iter()
            .any(|&bi| is_equiv_expr(&mut arena, ai, bi, budget).equivalent)
    });
    let all_b_in_a = b_ids.iter().all(|&bi| {
        a_ids
            .iter()
            .any(|&ai| is_equiv_expr(&mut arena, ai, bi, budget).equivalent)
    });

    if all_a_in_b && all_b_in_a {
        EquivResult::ok("solution_set")
    } else {
        EquivResult::no("solution_set", String::from("solution sets do not match"))
    }
}

fn split_value_and_unit(s: &str) -> (&str, &str) {
    let s = s.trim();
    if let Some(idx) = s.rfind(char::is_whitespace) {
        let val = s[..idx].trim();
        let unit = s[idx..].trim();
        if !val.is_empty() && !unit.is_empty() {
            return (val, unit);
        }
    }
    for suffix in ["°C", "°F"] {
        if let Some(val) = s.strip_suffix(suffix) {
            return (val.trim(), suffix);
        }
    }
    (s, "1")
}

fn count_sig_figs(s: &str) -> Option<usize> {
    let s = s.trim().trim_start_matches(['+', '-']);
    let mantissa = s.split(['e', 'E']).next()?;
    let mut digits: Vec<u8> = Vec::new();
    let has_dot = mantissa.contains('.');
    for b in mantissa.bytes() {
        if b.is_ascii_digit() {
            digits.push(b);
        } else if b != b'.' {
            return None;
        }
    }
    let first_nz = digits.iter().position(|&d| d != b'0')?;
    if has_dot {
        Some(digits.len() - first_nz)
    } else {
        let last_nz = digits.iter().rposition(|&d| d != b'0')?;
        Some(last_nz - first_nz + 1)
    }
}
