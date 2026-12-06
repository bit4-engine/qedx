use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use qedx_core::{
    Budget, ExactRat, ExprArena, ExprId, ExprNode, QedxError, SymId, simplify,
};
use qedx_parse::{ParseMode, parse_expr};
use qedx_units::{convert_rat, lookup_unit};

use crate::eval::{ExactEvalVal, PROBE_VALUES, eval_exact_rat, eval_f64_strict, expand_bounded};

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

/// Multi-stage equivalence check on parsed AST expressions inside `arena`.
pub fn is_equiv_expr(
    arena: &mut ExprArena,
    a: ExprId,
    b: ExprId,
    budget: &mut Budget,
) -> EquivResult {
    if a == b {
        return EquivResult::ok("hash_consed_eq");
    }

    // Stage 1: Canonical symbolic simplification + difference zero check
    if let (Ok(ga), Ok(gb)) = (simplify(arena, a, budget), simplify(arena, b, budget)) {
        if ga.final_expr == gb.final_expr {
            return EquivResult::ok("canonical_symbolic");
        }
        if let Ok(diff) = arena.sub(ga.final_expr, gb.final_expr, budget)
            && let Ok(gd) = simplify(arena, diff, budget)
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
            && let Ok(gd) = simplify(arena, diff, budget)
            && matches!(arena.node(gd.final_expr), ExprNode::Rat(r) if r.is_zero())
        {
            return EquivResult::ok("expanded_symbolic");
        }
    }

    // Stage 3: Sign-aware multi-point Schwartz-Zippel verification
    let mut vars = arena.free_vars(a);
    for v in arena.free_vars(b) {
        if !vars.contains(&v) {
            vars.push(v);
        }
    }

    let trials = if vars.is_empty() { 1 } else { PROBE_VALUES.len() };
    let mut agree_count = 0usize;

    for trial in 0..trials {
        let env: Vec<(SymId, ExactRat)> = vars
            .iter()
            .enumerate()
            .map(|(vi, &sym)| {
                let (n, d) = PROBE_VALUES[(trial + vi) % PROBE_VALUES.len()];
                (sym, ExactRat::Small(n, d))
            })
            .collect();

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

    let needed = if vars.is_empty() { 1 } else { 3 };
    if agree_count >= needed {
        EquivResult::ok("schwartz_zippel")
    } else {
        EquivResult::indet(
            "schwartz_zippel",
            format!("insufficient agreeing domain points ({agree_count}/{needed})"),
        )
    }
}

/// String-level equivalence check for RLVR `\boxed{...}` outputs, solution sets, and algebraic expressions.
pub fn is_equiv_str(lhs: &str, rhs: &str, budget: &mut Budget) -> EquivResult {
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

    is_equiv_expr(&mut arena, ea, eb, budget)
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
