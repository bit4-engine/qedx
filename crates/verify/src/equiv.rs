use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use qedx_core::{
    Budget, ConstKind, ExactRat, ExprArena, ExprId, ExprNode, QedxError, SymId, UniPoly,
    simplify, simplify_identities, substitute,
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

    // Transcendental pole check under StrictDomain (e.g., tan(x)*cos(x) vs sin(x) at pi/2)
    if mode == EquivMode::StrictDomain
        && vars.len() == 1
        && (has_transcendental_pole_op(arena, a) || has_transcendental_pole_op(arena, b))
        && let Some(pole_err) = check_transcendental_poles(arena, a, b, vars[0])
    {
        return pole_err;
    }

    let has_complex = contains_imag_i(arena, a)
        || contains_imag_i(arena, b)
        || (vars.is_empty()
            && (contains_implicit_complex_const(arena, a)
                || contains_implicit_complex_const(arena, b)));
    let mut probes: Vec<ExactRat> = if seed == 0 {
        PROBE_VALUES
            .iter()
            .map(|&(n, d)| ExactRat::Small(n, d))
            .collect()
    } else {
        generate_seeded_probes(seed, 12)
    };
    for p in collect_ast_boundary_probes(arena, a, b, budget) {
        if !probes.contains(&p) {
            probes.push(p);
        }
    }
    for p in collect_domain_interior_probes(arena, a, b, budget) {
        if !probes.contains(&p) {
            probes.push(p);
        }
    }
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
    let a_owned = clean_answer_str(lhs, budget);
    let b_owned = clean_answer_str(rhs, budget);
    let a_clean = a_owned.as_str();
    let b_clean = b_owned.as_str();

    // 1. Semicolon-separated multi-record outputs (e.g. critical points, eigenvalues)
    if let Some(res) = try_compare_semicolon_records(a_clean, b_clean, mode, seed, budget) {
        return res;
    }

    // 2. Modular congruences (e.g. "17 (mod 23)" vs "40 (mod 23)")
    if let Some(res) = try_compare_mod_congruence(a_clean, b_clean, mode, seed, budget) {
        return res;
    }

    // 3. Chemistry reactions ("2 H2 + O2 -> 2 H2O")
    if let Some(res) = try_compare_chem_reaction(a_clean, b_clean) {
        return res;
    }

    // 4. Interval unions ("(-inf, -2) U (2, inf)")
    if let Some(res) = try_compare_interval_unions(a_clean, b_clean, mode, seed, budget) {
        return res;
    }

    // 5. Solution sets / tuple sets ("(3, 5), (5, 3)" or "x = 1, 2")
    if let (Some(a_set), Some(b_set)) = (split_solution_set(a_clean), split_solution_set(b_clean)) {
        if a_set.iter().any(|x| x.starts_with('(') || x.starts_with('[') || x.contains(':'))
            || b_set.iter().any(|x| x.starts_with('(') || x.starts_with('[') || x.contains(':'))
        {
            return compare_structured_sets(&a_set, &b_set, mode, seed, budget);
        }
        return compare_solution_sets(&a_set, &b_set, mode, seed, budget);
    }

    // 6. Vectors, matrices, intervals, and coordinate tuples (with optional trailing unit)
    if let Some(res) = try_compare_delimited(a_clean, b_clean, mode, seed, budget) {
        return res;
    }

    // 7. Unit quantities (e.g. "325/2 (= 162.5) m/s" vs "162.5 m/s", "1000 m" vs "1 km")
    if should_try_unit_qty(a_clean, b_clean, budget) {
        let qty_res = is_equiv_qty_str(a_clean, b_clean, QtyTolerance::exact(), budget);
        if qty_res.equivalent || matches!(qty_res.status, EquivStatus::NotEquivalent(_)) {
            return qty_res;
        }
    }

    // 8. Standard symbolic + Schwartz-Zippel equivalence
    let a_expr_s = normalize_percent_str(a_clean, budget).unwrap_or_else(|| normalize_inf_tokens(a_clean));
    let b_expr_s = normalize_percent_str(b_clean, budget).unwrap_or_else(|| normalize_inf_tokens(b_clean));
    let mut arena = ExprArena::new();
    let ea = parse_expr(&a_expr_s, ParseMode::Lenient, &mut arena, budget);
    let eb = parse_expr(&b_expr_s, ParseMode::Lenient, &mut arena, budget);
    match (ea, eb) {
        (Ok(id_a), Ok(id_b)) => {
            if let Some((ua, ub)) = unwrap_single_var_assignment(&arena, id_a, id_b) {
                return is_equiv_expr_with_options(&mut arena, ua, ub, mode, seed, budget);
            }
            is_equiv_expr_with_options(&mut arena, id_a, id_b, mode, seed, budget)
        }
        (Err(err_a), Err(_)) => {
            if let Some(res) = try_compare_structured_text_or_kv(a_clean, b_clean, mode, seed, budget) {
                res
            } else {
                EquivResult::no("parse", format!("LHS parse error: {err_a}"))
            }
        }
        (Err(err), _) => EquivResult::no("parse", format!("LHS parse error: {err}")),
        (_, Err(err)) => EquivResult::no("parse", format!("RHS parse error: {err}")),
    }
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

fn contains_implicit_complex_const(arena: &ExprArena, id: ExprId) -> bool {
    eval_f64_strict(arena, id, &[]).is_none() && eval_complex_strict(arena, id, &[]).is_some()
}

fn has_transcendental_pole_op(arena: &ExprArena, id: ExprId) -> bool {
    use qedx_core::UnaryOp;
    match arena.node(id) {
        ExprNode::Unary(
            UnaryOp::Tan | UnaryOp::Sec | UnaryOp::Csc | UnaryOp::Cot,
            _,
        ) => true,
        ExprNode::Pow(b, e) => {
            if let ExprNode::Rat(r) = arena.node(*e)
                && r.is_neg()
                && matches!(
                    arena.node(*b),
                    ExprNode::Unary(UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Tan, _)
                )
            {
                return true;
            }
            has_transcendental_pole_op(arena, *b) || has_transcendental_pole_op(arena, *e)
        }
        ExprNode::Add(xs) | ExprNode::Mul(xs) => {
            xs.iter().any(|&x| has_transcendental_pole_op(arena, x))
        }
        ExprNode::Unary(_, x) => has_transcendental_pole_op(arena, *x),
        ExprNode::Rel(_, l, r) => {
            has_transcendental_pole_op(arena, *l) || has_transcendental_pole_op(arena, *r)
        }
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => false,
    }
}

fn check_transcendental_poles(
    arena: &ExprArena,
    a: ExprId,
    b: ExprId,
    var: SymId,
) -> Option<EquivResult> {
    let pts = [
        (0.0_f64, "0"),
        (core::f64::consts::FRAC_PI_2, "pi/2"),
        (core::f64::consts::PI, "pi"),
    ];
    for (pv, label) in pts {
        let va = qedx_core::numeric::eval_expr_f64(arena, a, &[(var, pv)]);
        let vb = qedx_core::numeric::eval_expr_f64(arena, b, &[(var, pv)]);
        let is_bounded = |v: Option<f64>| v.is_some_and(|x| x.is_finite() && x.abs() < 1e8);
        let is_singular = |v: Option<f64>| v.is_none_or(|x| !x.is_finite() || x.abs() > 1e10);
        if (is_bounded(va) && is_singular(vb)) || (is_bounded(vb) && is_singular(va)) {
            return Some(EquivResult::no(
                "transcendental_pole",
                format!(
                    "domain mismatch at transcendental pole {} = {}",
                    arena.sym_name(var),
                    label
                ),
            ));
        }
    }
    None
}

fn collect_domain_args(
    arena: &ExprArena,
    id: ExprId,
    out: &mut Vec<(ExprId, bool)>,
) {
    use qedx_core::UnaryOp;
    if out.len() >= 12 {
        return;
    }
    match arena.node(id) {
        ExprNode::Unary(
            UnaryOp::Sqrt | UnaryOp::Ln | UnaryOp::Log10 | UnaryOp::Log2 | UnaryOp::Acosh,
            x,
        ) => {
            out.push((*x, false));
            collect_domain_args(arena, *x, out);
        }
        ExprNode::Unary(UnaryOp::Asin | UnaryOp::Acos | UnaryOp::Atanh, x) => {
            out.push((*x, true));
            collect_domain_args(arena, *x, out);
        }
        ExprNode::Pow(b, e) => {
            if let ExprNode::Rat(r) = arena.node(*e)
                && !r.is_int()
            {
                out.push((*b, false));
            }
            collect_domain_args(arena, *b, out);
            collect_domain_args(arena, *e, out);
        }
        ExprNode::Add(xs) | ExprNode::Mul(xs) => {
            for &x in xs {
                collect_domain_args(arena, x, out);
            }
        }
        ExprNode::Unary(_, x) => collect_domain_args(arena, *x, out),
        ExprNode::Rel(_, l, r) => {
            collect_domain_args(arena, *l, out);
            collect_domain_args(arena, *r, out);
        }
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => {}
    }
}

pub(crate) fn collect_domain_interior_probes(
    arena: &ExprArena,
    a: ExprId,
    b: ExprId,
    budget: &mut Budget,
) -> Vec<ExactRat> {
    let mut args = Vec::new();
    collect_domain_args(arena, a, &mut args);
    collect_domain_args(arena, b, &mut args);
    let mut out = Vec::new();
    let pos_offsets = [
        ExactRat::Small(1, 3),
        ExactRat::Small(5, 7),
        ExactRat::Small(11, 5),
        ExactRat::Small(19, 3),
        ExactRat::Small(31, 7),
        ExactRat::Small(43, 5),
    ];
    let unit_targets = [
        ExactRat::Small(-5, 7),
        ExactRat::Small(-1, 3),
        ExactRat::Small(1, 4),
        ExactRat::Small(2, 5),
        ExactRat::Small(5, 7),
    ];
    let quad_fracs = [
        ExactRat::Small(1, 5),
        ExactRat::Small(1, 3),
        ExactRat::Small(3, 7),
    ];
    for (u, is_bounded_unit) in args {
        let vars = arena.free_vars(u);
        if vars.len() != 1 {
            continue;
        }
        let Ok(Some(poly)) = UniPoly::from_expr(arena, u, vars[0], budget) else {
            continue;
        };
        if poly.degree() == 1 {
            let c0 = &poly.coeffs[0];
            let c1 = &poly.coeffs[1];
            if c1.is_zero() {
                continue;
            }
            if is_bounded_unit {
                for t in &unit_targets {
                    if let Ok(num) = t.sub(c0, budget)
                        && let Ok(pt) = num.div(c1, budget)
                        && !pt.is_zero()
                        && !out.contains(&pt)
                    {
                        out.push(pt);
                    }
                }
            } else if let Ok(neg_c0) = c0.neg(budget)
                && let Ok(x0) = neg_c0.div(c1, budget)
            {
                let pos_dir = !c1.is_neg();
                for off in &pos_offsets {
                    let cand = if pos_dir {
                        x0.add(off, budget)
                    } else {
                        x0.sub(off, budget)
                    };
                    if let Ok(pt) = cand
                        && !pt.is_zero()
                        && !out.contains(&pt)
                    {
                        out.push(pt);
                    }
                }
            }
        } else if poly.degree() == 2 {
            let c0 = poly.coeffs[0].to_f64_approx();
            let c1 = poly.coeffs[1].to_f64_approx();
            let c2 = poly.coeffs[2].to_f64_approx();
            let disc = c1 * c1 - 4.0 * c2 * c0;
            if c2 < 0.0 && disc > 0.0 {
                let two = ExactRat::Small(2, 1);
                if let Ok(two_c2) = poly.coeffs[2].mul(&two, budget)
                    && !two_c2.is_zero()
                    && let Ok(neg_c1) = poly.coeffs[1].neg(budget)
                    && let Ok(xv) = neg_c1.div(&two_c2, budget)
                {
                    let half_w = qedx_core::float_math::sqrt_f64(disc) / (2.0 * (-c2));
                    let r_int = (half_w * 100.0) as i64;
                    if r_int > 1 {
                        let r_rat = ExactRat::Small(r_int.clamp(2, 10_000) as i32, 100);
                        for k in &quad_fracs {
                            if let Ok(step) = r_rat.mul(k, budget) {
                                if let Ok(p_hi) = xv.add(&step, budget)
                                    && !out.contains(&p_hi)
                                {
                                    out.push(p_hi);
                                }
                                if let Ok(p_lo) = xv.sub(&step, budget)
                                    && !out.contains(&p_lo)
                                {
                                    out.push(p_lo);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn collect_ast_constants(arena: &ExprArena, id: ExprId, out: &mut Vec<ExactRat>) {
    if out.len() >= 6 {
        return;
    }
    match arena.node(id) {
        ExprNode::Rat(r) => {
            let v = r.to_f64_approx().abs();
            if v > 3.0 && v < 1e12 && !out.contains(r) {
                out.push(r.clone());
            }
        }
        ExprNode::Add(xs) | ExprNode::Mul(xs) => {
            for &x in xs {
                collect_ast_constants(arena, x, out);
            }
        }
        ExprNode::Pow(b, e) | ExprNode::Rel(_, b, e) => {
            collect_ast_constants(arena, *b, out);
            collect_ast_constants(arena, *e, out);
        }
        ExprNode::Unary(_, x) => collect_ast_constants(arena, *x, out),
        ExprNode::Const(_) | ExprNode::Var(_) => {}
    }
}

pub(crate) fn collect_ast_boundary_probes(
    arena: &ExprArena,
    a: ExprId,
    b: ExprId,
    budget: &mut Budget,
) -> Vec<ExactRat> {
    let mut consts = Vec::new();
    collect_ast_constants(arena, a, &mut consts);
    collect_ast_constants(arena, b, &mut consts);
    let offsets = [ExactRat::Small(7, 3), ExactRat::Small(17, 3)];
    let mut out = Vec::new();
    for c in consts {
        for offset in &offsets {
            if let Ok(hi) = c.add(offset, budget)
                && !hi.is_zero()
                && !out.contains(&hi)
            {
                out.push(hi);
            }
            if let Ok(lo) = c.sub(offset, budget)
                && !lo.is_zero()
                && !out.contains(&lo)
            {
                out.push(lo);
            }
            if let Ok(neg_c) = c.neg(budget)
                && let Ok(opp) = neg_c.add(offset, budget)
                && !opp.is_zero()
                && !out.contains(&opp)
            {
                out.push(opp);
            }
        }
    }
    out
}

fn check_denominator_poles(
    arena: &mut ExprArena,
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
        if vars.is_empty() {
            continue;
        }
        if vars.len() == 1 {
            let var = vars[0];
            if let Some(pole_err) =
                check_univariate_denom_poles(arena, a, b, denom, var, &all_vars, &[], budget)
            {
                return Some(pole_err);
            }
            continue;
        }

        // Multivariate denominator: substitute deterministic rational values for other variables,
        // factor in each remaining variable `vars[v_idx]`, and verify domain agreement at roots.
        let mut tuple_offsets = [0usize, 3, 7];
        for v_idx in 0..vars.len().min(3) {
            let var = vars[v_idx];
            for &offset in &tuple_offsets {
                let mut sub_denom = denom;
                let mut fixed: Vec<(SymId, ExactRat)> = Vec::with_capacity(all_vars.len());
                let mut sub_ok = true;
                let mut pi = 0usize;
                for &ov in &all_vars {
                    if ov == var {
                        continue;
                    }
                    let (n, d) = PROBE_VALUES[(offset + pi * 5) % PROBE_VALUES.len()];
                    let rat = ExactRat::Small(n, d);
                    fixed.push((ov, rat.clone()));
                    if vars.contains(&ov) {
                        match arena.rat(rat, budget).and_then(|repl| substitute(arena, sub_denom, ov, repl, budget)) {
                            Ok(next) => sub_denom = next,
                            Err(_) => {
                                sub_ok = false;
                                break;
                            }
                        }
                    }
                    pi += 1;
                }
                if sub_ok
                    && let Some(pole_err) = check_univariate_denom_poles(
                        arena,
                        a,
                        b,
                        sub_denom,
                        var,
                        &all_vars,
                        &fixed,
                        budget,
                    )
                {
                    return Some(pole_err);
                }
            }
            tuple_offsets[0] += 1;
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn check_univariate_denom_poles(
    arena: &ExprArena,
    a: ExprId,
    b: ExprId,
    denom_expr: ExprId,
    var: SymId,
    all_vars: &[SymId],
    fixed_other: &[(SymId, ExactRat)],
    budget: &mut Budget,
) -> Option<EquivResult> {
    let Ok(Some(poly)) = UniPoly::from_expr(arena, denom_expr, var, budget) else {
        return None;
    };
    let Ok(fact) = poly.factor_over_q(budget) else {
        return None;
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
                        } else if let Some((_, r)) = fixed_other.iter().find(|(ov, _)| *ov == v) {
                            (v, r.clone())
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
    None
}

pub(crate) fn collect_denominators(arena: &ExprArena, id: ExprId, out: &mut Vec<ExprId>) {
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

pub(crate) fn is_defined_at(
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
    let a_owned = clean_answer_str(lhs, budget);
    let b_owned = clean_answer_str(rhs, budget);
    let (a_val_s, a_unit_s) = split_value_and_unit(&a_owned);
    let (b_val_s, b_unit_s) = split_value_and_unit(&b_owned);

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

    let items = split_top_level(inner, ',');
    if items.len() > 1 {
        return Some(items);
    }
    None
}

fn clean_answer_str(s: &str, budget: &mut Budget) -> String {
    let stripped = strip_answer_wrappers(s);
    strip_parenthetical_approx(stripped, budget)
}

fn parenthetical_matches_primary(
    primary: &str,
    paren_val: &str,
    rel_tol: f64,
    budget: &mut Budget,
) -> bool {
    let p = primary.trim();
    let v = paren_val.trim();
    if p.is_empty() || v.is_empty() {
        return false;
    }
    let mut arena = ExprArena::new();
    let Ok(id_p) = parse_expr(p, ParseMode::Lenient, &mut arena, budget) else {
        return false;
    };
    let Ok(id_v) = parse_expr(v, ParseMode::Lenient, &mut arena, budget) else {
        return false;
    };
    if is_equiv_expr_with_options(&mut arena, id_p, id_v, EquivMode::AlgebraicGeneric, 0, budget).equivalent {
        return true;
    }
    if let (Some(fp), Some(fv)) = (eval_f64_strict(&arena, id_p, &[]), eval_f64_strict(&arena, id_v, &[])) {
        let bound = 1e-6_f64.max(rel_tol * fp.abs().max(fv.abs()));
        return (fp - fv).abs() <= bound;
    }
    false
}

fn strip_parenthetical_approx(s: &str, budget: &mut Budget) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'('
            && let Some(end) = find_matching_paren(s, i)
        {
            let inner = s[i + 1..end].trim();
            let lower = inner.to_ascii_lowercase();
            let strip_pure_label = lower == "exact" || lower == "approx";
            let approx_val_and_tol: Option<(&str, f64)> = if let Some(rest) = inner.strip_prefix('=') {
                Some((rest.trim(), 1e-4))
            } else if let Some(rest) = inner.strip_prefix('~').or_else(|| inner.strip_prefix('≈')) {
                Some((rest.trim(), 1e-2))
            } else if let Some(rest) = lower
                .strip_prefix("approx:")
                .or_else(|| lower.strip_prefix("approx."))
                .or_else(|| lower.strip_prefix("approx "))
            {
                let offset = inner.len() - rest.len();
                Some((inner[offset..].trim(), 1e-2))
            } else if let Some(rest) = lower.strip_prefix("exact:").or_else(|| lower.strip_prefix("exact ")) {
                let offset = inner.len() - rest.len();
                Some((inner[offset..].trim(), 1e-6))
            } else {
                None
            };

            let should_strip = if strip_pure_label {
                true
            } else if let Some((pval, rtol)) = approx_val_and_tol {
                let preceded_by_ws = i == 0 || out.ends_with(char::is_whitespace);
                preceded_by_ws && parenthetical_matches_primary(&out, pval, rtol, budget)
            } else {
                false
            };

            if should_strip {
                let tail_has_space = bytes
                    .get(end + 1)
                    .is_some_and(|b| b.is_ascii_whitespace());
                if out.ends_with(char::is_whitespace) && (tail_has_space || end + 1 >= bytes.len()) {
                    while out.ends_with(char::is_whitespace) {
                        out.pop();
                    }
                }
                i = end + 1;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    String::from(out.trim())
}

fn find_matching_paren(s: &str, open_idx: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (rel, ch) in s[open_idx..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open_idx + rel);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level(s: &str, delim: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => p += 1,
            ')' => p = p.saturating_sub(1),
            '[' => b += 1,
            ']' => b = b.saturating_sub(1),
            '{' => c += 1,
            '}' => c = c.saturating_sub(1),
            _ if ch == delim && p == 0 && b == 0 && c == 0 => {
                let seg = s[start..idx].trim();
                if !seg.is_empty() {
                    out.push(seg);
                }
                start = idx + ch.len_utf8();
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

fn find_top_level_char(s: &str, target: char) -> Option<usize> {
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => p += 1,
            ')' => p = p.saturating_sub(1),
            '[' => b += 1,
            ']' => b = b.saturating_sub(1),
            '{' => c += 1,
            '}' => c = c.saturating_sub(1),
            _ if ch == target && p == 0 && b == 0 && c == 0 => return Some(idx),
            _ => {}
        }
    }
    None
}

fn split_top_level_str_delim<'a>(s: &'a str, delims: &[&str]) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut p = 0i32;
    let mut b = 0i32;
    let mut c = 0i32;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < s.len() {
        let rest = &s[i..];
        if p == 0 && b == 0 && c == 0
            && let Some(&d) = delims.iter().find(|d| rest.starts_with(*d))
        {
            let seg = s[start..i].trim();
            if !seg.is_empty() {
                out.push(seg);
            }
            i += d.len();
            start = i;
            continue;
        }
        let ch = rest.chars().next().unwrap_or('\0');
        match ch {
            '(' => p += 1,
            ')' => p = p.saturating_sub(1),
            '[' => b += 1,
            ']' => b = b.saturating_sub(1),
            '{' => c += 1,
            '}' => c = c.saturating_sub(1),
            _ => {}
        }
        i += ch.len_utf8();
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn normalize_inf_tokens(s: &str) -> String {
    s.replace("\\infty", "inf")
        .replace("∞", "inf")
        .replace("+inf", "inf")
}

fn normalize_percent_str(s: &str, budget: &mut Budget) -> Option<String> {
    let trimmed = s.trim();
    let val = trimmed.strip_suffix('%')?.trim();
    if val.is_empty() {
        return None;
    }
    let mut arena = ExprArena::new();
    let id = parse_expr(val, ParseMode::Lenient, &mut arena, budget).ok()?;
    if !arena.free_vars(id).is_empty() {
        return None;
    }
    Some(alloc::format!("({val})/100"))
}

fn unwrap_single_var_assignment(
    arena: &ExprArena,
    a: ExprId,
    b: ExprId,
) -> Option<(ExprId, ExprId)> {
    match (arena.node(a), arena.node(b)) {
        (ExprNode::Rel(qedx_core::RelOp::Eq, la, ra), other)
            if !matches!(other, ExprNode::Rel(_, _, _)) =>
        {
            if let ExprNode::Var(sym) = arena.node(*la)
                && !arena.free_vars(*ra).contains(sym)
                && !arena.free_vars(b).contains(sym)
            {
                return Some((*ra, b));
            }
            None
        }
        (other, ExprNode::Rel(qedx_core::RelOp::Eq, lb, rb))
            if !matches!(other, ExprNode::Rel(_, _, _)) =>
        {
            if let ExprNode::Var(sym) = arena.node(*lb)
                && !arena.free_vars(*rb).contains(sym)
                && !arena.free_vars(a).contains(sym)
            {
                return Some((a, *rb));
            }
            None
        }
        _ => None,
    }
}

fn compare_structured_sets(
    a_items: &[&str],
    b_items: &[&str],
    mode: EquivMode,
    seed: u64,
    budget: &mut Budget,
) -> EquivResult {
    if a_items.len() != b_items.len() {
        return EquivResult::no(
            "structured_set",
            format!("set cardinality {} != {}", a_items.len(), b_items.len()),
        );
    }
    let mut used = alloc::vec![false; b_items.len()];
    for ai in a_items {
        let mut matched = false;
        for (j, bi) in b_items.iter().enumerate() {
            if !used[j] && is_equiv_str_with_options(ai, bi, mode, seed, budget).equivalent {
                used[j] = true;
                matched = true;
                break;
            }
        }
        if !matched {
            return EquivResult::no(
                "structured_set",
                format!("unmatched element '{ai}' in structured set"),
            );
        }
    }
    EquivResult::ok("structured_set")
}

fn try_compare_semicolon_records(
    a: &str,
    b: &str,
    mode: EquivMode,
    seed: u64,
    budget: &mut Budget,
) -> Option<EquivResult> {
    let a_recs = split_top_level(a, ';');
    let b_recs = split_top_level(b, ';');
    if a_recs.len() < 2 && b_recs.len() < 2 {
        return None;
    }
    if a_recs.len() != b_recs.len() {
        return Some(EquivResult::no(
            "record_list",
            format!("record count {} != {}", a_recs.len(), b_recs.len()),
        ));
    }
    let mut used = alloc::vec![false; b_recs.len()];
    for ra in &a_recs {
        let mut matched = false;
        for (j, rb) in b_recs.iter().enumerate() {
            if !used[j] && compare_record_item(ra, rb, mode, seed, budget).equivalent {
                used[j] = true;
                matched = true;
                break;
            }
        }
        if !matched {
            return Some(EquivResult::no(
                "record_list",
                format!("unmatched record '{ra}'"),
            ));
        }
    }
    Some(EquivResult::ok("record_list"))
}

fn compare_record_item(
    a: &str,
    b: &str,
    mode: EquivMode,
    seed: u64,
    budget: &mut Budget,
) -> EquivResult {
    if let (Some(ka), Some(kb)) = (find_top_level_char(a, ':'), find_top_level_char(b, ':')) {
        let (a_key, a_val) = (a[..ka].trim(), a[ka + 1..].trim());
        let (b_key, b_val) = (b[..kb].trim(), b[kb + 1..].trim());
        let k_eq = is_equiv_str_with_options(a_key, b_key, mode, seed, budget);
        if !k_eq.equivalent {
            return k_eq;
        }
        return is_equiv_str_with_options(a_val, b_val, mode, seed, budget);
    }
    is_equiv_str_with_options(a, b, mode, seed, budget)
}

fn try_compare_mod_congruence(
    a: &str,
    b: &str,
    mode: EquivMode,
    seed: u64,
    budget: &mut Budget,
) -> Option<EquivResult> {
    let (va, ra, ma) = parse_mod_congruence(a)?;
    let (vb, rb, mb) = parse_mod_congruence(b)?;
    if let (Some(lhs_v), Some(rhs_v)) = (va, vb) {
        let veq = is_equiv_str_with_options(lhs_v, rhs_v, mode, seed, budget);
        if !veq.equivalent {
            return Some(veq);
        }
    }
    let mod_eq = is_equiv_str_with_options(ma, mb, mode, seed, budget);
    if !mod_eq.equivalent {
        return Some(EquivResult::no(
            "mod_congruence",
            format!("modulus mismatch: {ma} != {mb}"),
        ));
    }

    // Try exact modular congruence check (ra - rb) % m == 0
    let mut arena = ExprArena::new();
    if let (Ok(em), Ok(ea), Ok(eb)) = (
        parse_expr(ma, ParseMode::Lenient, &mut arena, budget),
        parse_expr(ra, ParseMode::Lenient, &mut arena, budget),
        parse_expr(rb, ParseMode::Lenient, &mut arena, budget),
    ) && let (Ok(sm), Ok(sa), Ok(sb)) = (
        simplify(&mut arena, em, budget),
        simplify(&mut arena, ea, budget),
        simplify(&mut arena, eb, budget),
    ) && let (ExprNode::Rat(rm), ExprNode::Rat(r1), ExprNode::Rat(r2)) = (
        arena.node(sm.final_expr),
        arena.node(sa.final_expr),
        arena.node(sb.final_expr),
    ) && !rm.is_zero()
        && let Ok(div_r) = r1.sub(r2, budget).and_then(|d| d.div(rm, budget))
    {
        if div_r.is_int() {
            return Some(EquivResult::ok("mod_congruence"));
        }
        return Some(EquivResult::no(
            "mod_congruence",
            format!("{ra} != {rb} (mod {ma})"),
        ));
    }

    Some(is_equiv_str_with_options(ra, rb, mode, seed, budget))
}

fn parse_mod_congruence(s: &str) -> Option<(Option<&str>, &str, &str)> {
    let trimmed = s.trim();
    let (body, modulus) = if let Some(idx) = trimmed.rfind("(mod ") {
        let rest = trimmed[idx + 5..].trim();
        let modulus = rest.strip_suffix(')')?.trim();
        (trimmed[..idx].trim(), modulus)
    } else if let Some(idx) = trimmed.rfind("\\pmod{") {
        let rest = trimmed[idx + 6..].trim();
        let modulus = rest.strip_suffix('}')?.trim();
        (trimmed[..idx].trim(), modulus)
    } else {
        let idx = trimmed.rfind(" mod ")?;
        (trimmed[..idx].trim(), trimmed[idx + 5..].trim())
    };
    if modulus.is_empty() || body.is_empty() {
        return None;
    }
    if let Some((lhs, rhs)) = body.split_once("≡").or_else(|| body.split_once('=')) {
        Some((Some(lhs.trim()), rhs.trim(), modulus))
    } else {
        Some((None, body, modulus))
    }
}

fn try_compare_chem_reaction(a: &str, b: &str) -> Option<EquivResult> {
    let (ar, ap) = split_chem_reaction(a)?;
    let (br, bp) = split_chem_reaction(b)?;
    let a_reacts = canonicalize_chem_side(ar);
    let b_reacts = canonicalize_chem_side(br);
    let a_prods = canonicalize_chem_side(ap);
    let b_prods = canonicalize_chem_side(bp);
    if a_reacts == b_reacts && a_prods == b_prods {
        Some(EquivResult::ok("chem_reaction"))
    } else {
        Some(EquivResult::no(
            "chem_reaction",
            format!("reaction mismatch: {a} vs {b}"),
        ))
    }
}

fn split_chem_reaction(s: &str) -> Option<(&str, &str)> {
    for arrow in ["<->", "<=>", "⇌", "->", "→"] {
        if let Some((l, r)) = s.split_once(arrow) {
            return Some((l.trim(), r.trim()));
        }
    }
    None
}

fn canonicalize_chem_side(side: &str) -> Vec<(String, String)> {
    let mut terms: Vec<(String, String)> = side
        .split('+')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|term| {
            let trimmed = term.trim();
            let digit_end = trimmed
                .find(|c: char| !c.is_ascii_digit() && c != '/' && c != '.')
                .unwrap_or(trimmed.len());
            let (coeff, formula) = if digit_end > 0 && digit_end < trimmed.len() {
                (trimmed[..digit_end].trim(), trimmed[digit_end..].trim())
            } else {
                ("1", trimmed)
            };
            (String::from(coeff), formula.replace(' ', ""))
        })
        .collect();
    terms.sort();
    terms
}

fn try_compare_interval_unions(
    a: &str,
    b: &str,
    mode: EquivMode,
    seed: u64,
    budget: &mut Budget,
) -> Option<EquivResult> {
    let delims = [" \\cup ", " U ", " ∪ "];
    let a_parts = split_top_level_str_delim(a, &delims);
    let b_parts = split_top_level_str_delim(b, &delims);
    if a_parts.len() < 2 && b_parts.len() < 2 {
        return None;
    }
    Some(compare_structured_sets(&a_parts, &b_parts, mode, seed, budget))
}

fn parse_delimited_with_unit<'a>(
    s: &'a str,
    budget: &mut Budget,
) -> Option<(char, Vec<&'a str>, char, &'a str)> {
    let trimmed = s.trim();
    let mut chars = trimmed.chars();
    let open = chars.next()?;
    if open != '[' && open != '(' {
        return None;
    }
    let mut depth = 0i32;
    let mut close_idx = None;
    let mut close = '\0';
    for (idx, ch) in trimmed.char_indices() {
        match ch {
            '[' | '(' => depth += 1,
            ']' | ')' => {
                depth -= 1;
                if depth == 0 {
                    close_idx = Some(idx);
                    close = ch;
                    break;
                }
            }
            _ => {}
        }
    }
    let end = close_idx?;
    let inner = trimmed[open.len_utf8()..end].trim();
    let tail = trimmed[end + close.len_utf8()..].trim();
    if !tail.is_empty() && (open != '[' || close != ']' || lookup_unit(tail, budget).is_err()) {
        return None;
    }
    let elems = if inner.is_empty() {
        Vec::new()
    } else {
        split_top_level(inner, ',')
    };
    if open == '(' && close == ')' && elems.len() < 2 {
        return None;
    }
    Some((open, elems, close, tail))
}

fn try_compare_delimited(
    a: &str,
    b: &str,
    mode: EquivMode,
    seed: u64,
    budget: &mut Budget,
) -> Option<EquivResult> {
    let da = parse_delimited_with_unit(a, budget);
    let db = parse_delimited_with_unit(b, budget);
    match (da, db) {
        (Some((oa, ea, ca, ua)), Some((ob, eb, cb, ub))) => {
            if oa != ob || ca != cb {
                return Some(EquivResult::no(
                    "delimited",
                    format!("bracket mismatch: {oa}..{ca} vs {ob}..{cb}"),
                ));
            }
            if ea.len() != eb.len() {
                return Some(EquivResult::no(
                    "delimited",
                    format!("dimension mismatch: {} != {}", ea.len(), eb.len()),
                ));
            }
            let has_unit = !ua.is_empty() || !ub.is_empty();
            if has_unit {
                let unit_a = if ua.is_empty() { "1" } else { ua };
                let unit_b = if ub.is_empty() { "1" } else { ub };
                for (xa, xb) in ea.iter().zip(eb.iter()) {
                    if xa.starts_with('[') || xb.starts_with('[') {
                        if unit_a != unit_b {
                            return Some(EquivResult::no(
                                "units",
                                format!("nested matrix unit mismatch: {unit_a} vs {unit_b}"),
                            ));
                        }
                        let inner_res = is_equiv_str_with_options(xa, xb, mode, seed, budget);
                        if !inner_res.equivalent {
                            return Some(inner_res);
                        }
                    } else {
                        let qa = alloc::format!("{xa} {unit_a}");
                        let qb = alloc::format!("{xb} {unit_b}");
                        let q_res = is_equiv_qty_str(&qa, &qb, QtyTolerance::exact(), budget);
                        if !q_res.equivalent {
                            if matches!(q_res.status, EquivStatus::Indeterminate(_))
                                && unit_a == unit_b
                            {
                                let s_res = is_equiv_str_with_options(xa, xb, mode, seed, budget);
                                if !s_res.equivalent {
                                    return Some(s_res);
                                }
                            } else {
                                return Some(q_res);
                            }
                        }
                    }
                }
                return Some(EquivResult::ok("delimited_with_unit"));
            }
            for (xa, xb) in ea.iter().zip(eb.iter()) {
                let r = is_equiv_str_with_options(xa, xb, mode, seed, budget);
                if !r.equivalent {
                    return Some(r);
                }
            }
            Some(EquivResult::ok("delimited"))
        }
        (Some(_), None) | (None, Some(_)) => None,
        (None, None) => None,
    }
}

fn has_real_unit_token(u: &str) -> bool {
    !u.is_empty()
        && u.chars()
            .any(|c| c.is_ascii_alphabetic() || matches!(c, '°' | '%' | 'Ω' | 'µ'))
}

fn should_try_unit_qty(a: &str, b: &str, budget: &mut Budget) -> bool {
    if a.contains('=') || b.contains('=') || a.contains(';') || b.contains(';') {
        return false;
    }
    let (a_val, a_unit) = split_value_and_unit(a);
    let (b_val, b_unit) = split_value_and_unit(b);
    if a_val.is_empty()
        || b_val.is_empty()
        || !has_real_unit_token(a_unit)
        || !has_real_unit_token(b_unit)
    {
        return false;
    }
    if matches!(a_val.as_bytes().last(), Some(b'+' | b'-' | b'*' | b'/' | b'^'))
        || matches!(b_val.as_bytes().last(), Some(b'+' | b'-' | b'*' | b'/' | b'^'))
    {
        return false;
    }
    if lookup_unit(a_unit, budget).is_err() || lookup_unit(b_unit, budget).is_err() {
        return false;
    }
    let mut arena = ExprArena::new();
    match (
        parse_expr(a_val, ParseMode::Lenient, &mut arena, budget),
        parse_expr(b_val, ParseMode::Lenient, &mut arena, budget),
    ) {
        (Ok(ia), Ok(ib)) => arena.free_vars(ia).is_empty() && arena.free_vars(ib).is_empty(),
        _ => false,
    }
}

fn try_compare_structured_text_or_kv(
    a: &str,
    b: &str,
    mode: EquivMode,
    seed: u64,
    budget: &mut Budget,
) -> Option<EquivResult> {
    if find_top_level_char(a, ':').is_some() && find_top_level_char(b, ':').is_some() {
        return Some(compare_record_item(a, b, mode, seed, budget));
    }
    if let (Some(ea), Some(eb)) = (find_top_level_char(a, '='), find_top_level_char(b, '=')) {
        let (a_lhs, a_rhs) = (a[..ea].trim(), a[ea + 1..].trim());
        let (b_lhs, b_rhs) = (b[..eb].trim(), b[eb + 1..].trim());
        let lhs_ok = a_lhs.replace(' ', "") == b_lhs.replace(' ', "")
            || is_equiv_str_with_options(a_lhs, b_lhs, mode, seed, budget).equivalent;
        if lhs_ok {
            return Some(is_equiv_str_with_options(a_rhs, b_rhs, mode, seed, budget));
        }
        return Some(EquivResult::no(
            "structured_kv",
            format!("LHS label mismatch: {a_lhs} != {b_lhs}"),
        ));
    }

    let na = normalize_verdict_text(a);
    let nb = normalize_verdict_text(b);
    if !na.is_empty() && na == nb {
        return Some(EquivResult::ok("structured_text_exact"));
    }
    None
}

fn normalize_verdict_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last_space = true;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            last_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn compare_solution_sets(
    a: &[&str],
    b: &[&str],
    mode: EquivMode,
    seed: u64,
    budget: &mut Budget,
) -> EquivResult {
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

    if a_ids.len() != b_ids.len() {
        return EquivResult::no(
            "solution_set",
            format!("solution set cardinality mismatch: {} vs {}", a_ids.len(), b_ids.len()),
        );
    }

    for (set_name, ids) in [("LHS", &a_ids), ("RHS", &b_ids)] {
        for i in 0..ids.len() {
            for j in i + 1..ids.len() {
                if is_equiv_expr_with_options(&mut arena, ids[i], ids[j], mode, seed, budget)
                    .equivalent
                {
                    return EquivResult::no(
                        "solution_set",
                        format!("{set_name} solution set contains duplicate elements"),
                    );
                }
            }
        }
    }

    let all_a_in_b = a_ids.iter().all(|&ai| {
        b_ids
            .iter()
            .any(|&bi| is_equiv_expr_with_options(&mut arena, ai, bi, mode, seed, budget).equivalent)
    });
    let all_b_in_a = b_ids.iter().all(|&bi| {
        a_ids
            .iter()
            .any(|&ai| is_equiv_expr_with_options(&mut arena, ai, bi, mode, seed, budget).equivalent)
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

#[cfg(test)]
mod phase1_tests {
    use super::*;

    #[test]
    fn narrow_domain_implicit_complex_and_transcendental_poles() {
        let mut b = Budget::default_native();

        // Narrow-domain interior probing
        assert!(is_equiv_str("ln(x - 50) + ln(x - 50)", "2*ln(x - 50)", &mut b).equivalent);
        assert!(is_equiv_str("sqrt(1 - x^2)^2", "1 - x^2", &mut b).equivalent);

        // Strict real-domain invariant MUST remain false for free variables
        assert!(!is_equiv_str("sqrt(x^2)", "x", &mut b).equivalent);

        // Implicit complex constants (vars.is_empty() only)
        assert!(is_equiv_str("sqrt(-4)", "2*i", &mut b).equivalent);
        assert!(is_equiv_str("(-8)^(1/3)", "1 + sqrt(3)*i", &mut b).equivalent);
        assert!(!is_equiv_str("(-8)^(1/3)", "-2", &mut b).equivalent);

        // Transcendental denominator pole under StrictDomain vs AlgebraicGeneric
        let r_strict = is_equiv_str_with_options(
            "tan(x)*cos(x)",
            "sin(x)",
            EquivMode::StrictDomain,
            0,
            &mut b,
        );
        assert!(!r_strict.equivalent, "StrictDomain should reject tan(x)*cos(x) == sin(x): {r_strict:?}");
        let r_gen = is_equiv_str_with_options(
            "tan(x)*cos(x)",
            "sin(x)",
            EquivMode::AlgebraicGeneric,
            0,
            &mut b,
        );
        assert!(r_gen.equivalent, "AlgebraicGeneric should accept tan(x)*cos(x) == sin(x): {r_gen:?}");
    }
}
