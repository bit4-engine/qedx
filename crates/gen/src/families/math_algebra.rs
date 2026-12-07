use qedx_core::{
    Budget, EquationSolution, ExactInt, ExactRat, ExprArena, ExprNode, QuadMethod, RelOp,
    UniPoly, expand_expr, partial_fractions, solve_equation, solve_equation_complex,
    solve_inequality,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::is_equiv_str;

use crate::config::{DifficultyVec, SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{
    build_sample, fmt_cubic, fmt_linear, fmt_quad, fmt_shift, pick_var, should_emit_tir,
};
use crate::rng::SplitMix64;

pub fn gen_math_algebra(
    id: u64,
    tier: u8,
    diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match rng.next_u64() % 7 {
        0 => gen_poly_expand_factor(id, tier, rng),
        1 => gen_partial_fractions(id, tier, trace_mode, rng),
        2 => gen_factor_cancel_rational(id, tier, rng),
        3 => gen_linear_quadratic_cubic(id, tier, diff, trace_mode, rng),
        4 => gen_complex_quadratic(id, tier, trace_mode, rng),
        5 => gen_nonlinear_elementary(id, tier, rng),
        _ => gen_inequality_interval(id, tier, rng),
    }
}

pub fn gen_poly_expand_factor(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let sym = arena.intern_sym(v);

    let a = rng.range_i64(1, 7);
    let r1 = rng.range_i64(-15, 15);
    let mut r2 = rng.range_i64(-15, 15);
    if r2 == r1 {
        r2 = r1 + 3;
    }

    if rng.chance(50) {
        let mut b = rng.range_i64(-12, 12);
        if b == 0 {
            b = 3;
        }
        let p = if tier >= 4 { 3 } else { 2 };
        let base_s = fmt_linear(a, b, v);
        let expr_s = format!("({base_s})^{p}");
        let parsed = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
        let exp = expand_expr(&mut arena, parsed, &mut budget).ok()?;
        let ans = format_expr(&arena, exp, FormatKind::Plain);
        if !is_equiv_str(&expr_s, &ans, &mut budget).equivalent {
            return None;
        }
        let a_term = fmt_linear(a, 0, v);
        let steps = if p == 2 {
            format!("Apply (A + B)^2 = A^2 + 2AB + B^2 with A = {a_term}, B = {b}:\n{ans}")
        } else {
            format!("Apply (A + B)^3 = A^3 + 3A^2B + 3AB^2 + B^3 with A = {a_term}, B = {b}:\n{ans}")
        };
        Some(build_sample(
            id,
            "math",
            "poly_expand_factor",
            tier.clamp(2, 4),
            TraceStyle::DirectCoT,
            0,
            vec![String::from("expand"), String::from("polynomial")],
            format!("Expand and collect like terms: {expr_s}"),
            steps,
            ans,
            rng,
        ))
    } else {
        let c2 = a;
        let c1 = -a * (r1 + r2);
        let c0 = a * r1 * r2;
        let poly_s = fmt_quad(c2, c1, c0, v);
        let parsed = parse_expr(&poly_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
        let upoly = UniPoly::from_expr(&arena, parsed, sym, &mut budget).ok()??;
        let fact = upoly.factor_over_q(&mut budget).ok()?;
        let ans = fact.format_plain(v).replace(&format!("({v})"), v);
        if !is_equiv_str(&poly_s, &ans, &mut budget).equivalent {
            return None;
        }
        let steps = format!(
            "Leading coeff = {c2}, constant = {c0}, sum of roots = {}, product of roots = {}.\n\
             Roots over Q: {v} = {r1}, {r2}.\n\
             Factored form: {ans}",
            r1 + r2,
            r1 * r2
        );
        Some(build_sample(
            id,
            "math",
            "poly_expand_factor",
            tier.clamp(2, 4),
            TraceStyle::DirectCoT,
            1,
            vec![String::from("factoring"), String::from("polynomial")],
            format!("Factor over Q: {poly_s}"),
            steps,
            ans,
            rng,
        ))
    }
}

pub fn gen_partial_fractions(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let sym = arena.intern_sym(v);

    let r1 = rng.range_i64(-10, 8);
    let r2 = r1 + rng.range_i64(1, 9);
    let p_c = rng.range_i64(1, 9);
    let q_c = rng.range_i64(-12, 12);
    if p_c == 0 && q_c == 0 {
        return None;
    }

    let numer_s = fmt_linear(p_c, q_c, v);
    let denom_s = fmt_quad(1, -(r1 + r2), r1 * r2, v);
    let n_id = parse_expr(&numer_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let d_id = parse_expr(&denom_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let n_poly = UniPoly::from_expr(&arena, n_id, sym, &mut budget).ok()??;
    let d_poly = UniPoly::from_expr(&arena, d_id, sym, &mut budget).ok()??;

    let (quot, terms) = partial_fractions(&n_poly, &d_poly, &mut budget).ok()?;
    if !quot.is_zero() || terms.is_empty() {
        return None;
    }

    // Explicit cover-up residues in canonical (r1, r2) order
    let a_num = ExactInt::from_i64(p_c * r1 + q_c);
    let a_den = ExactInt::from_i64(r1 - r2);
    let a_rat = ExactRat::new(a_num, a_den, &mut budget).ok()?;

    let b_num = ExactInt::from_i64(p_c * r2 + q_c);
    let b_den = ExactInt::from_i64(r2 - r1);
    let b_rat = ExactRat::new(b_num, b_den, &mut budget).ok()?;

    let f1 = fmt_shift(v, r1);
    let f2 = fmt_shift(v, r2);
    let fmt_rat_num = |r: &ExactRat, abs_only: bool| -> String {
        let s = if abs_only {
            r.neg(&mut Budget::default_native())
                .map(|x| x.to_string())
                .unwrap_or_else(|_| r.to_string())
        } else {
            r.to_string()
        };
        if s.contains('/') { format!("({s})") } else { s }
    };

    let ans = if a_rat.is_zero() {
        format!("{}/({f2})", fmt_rat_num(&b_rat, false))
    } else if b_rat.is_zero() {
        format!("{}/({f1})", fmt_rat_num(&a_rat, false))
    } else if b_rat.is_neg() {
        format!("{}/({f1}) - {}/({f2})", fmt_rat_num(&a_rat, false), fmt_rat_num(&b_rat, true))
    } else {
        format!("{}/({f1}) + {}/({f2})", fmt_rat_num(&a_rat, false), fmt_rat_num(&b_rat, false))
    };

    let full_orig = format!("({numer_s})/({denom_s})");
    if !is_equiv_str(&full_orig, &ans, &mut budget).equivalent {
        return None;
    }

    let use_tir = should_emit_tir(trace_mode, 25, rng);
    let (style, steps) = if use_tir {
        (
            TraceStyle::Tir,
            format!(
                "<c>partial_fractions({numer_s}, {denom_s}, {v})</c><r>{ans}</r>\n\
                 Denominator factors: ({f1})({f2})."
            ),
        )
    } else {
        (
            TraceStyle::DirectCoT,
            format!(
                "Factor denominator: {denom_s} = ({f1})({f2})\n\
                 Set ({numer_s})/({denom_s}) = A/({f1}) + B/({f2}), so {numer_s} = A({f2}) + B({f1})\n\
                 At {v} = {r1}: A = ({}) / ({}) = {a_rat}; at {v} = {r2}: B = ({}) / ({}) = {b_rat}\n\
                 Combine: {ans}",
                p_c * r1 + q_c,
                r1 - r2,
                p_c * r2 + q_c,
                r2 - r1
            ),
        )
    };

    Some(build_sample(
        id,
        "math",
        "partial_fractions",
        tier.max(3),
        style,
        0,
        vec![String::from("partial_fractions"), String::from("algebra")],
        format!("Decompose into partial fractions: ({numer_s}) / ({denom_s})"),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_factor_cancel_rational(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let r = rng.range_i64(-15, 15);
    let s = rng.range_i64(-15, 15);
    if r == s || r == 0 {
        return None;
    }

    let num_s = fmt_quad(1, -(r + s), r * s, v);
    let den_s = fmt_shift(v, r);
    let simplified = fmt_shift(v, s);

    let mut arena = ExprArena::new();
    let simp_id = parse_expr(&simplified, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let canon_ans = format_expr(&arena, simp_id, FormatKind::Plain);
    let ans = format!("{canon_ans} ({v} != {r})");

    let steps = format!(
        "Factor numerator: {num_s} = ({den_s})({simplified})\n\
         Cancel common factor ({den_s}) for {v} != {r}\n\
         Reduced expression: {canon_ans}"
    );

    Some(build_sample(
        id,
        "math",
        "factor_cancel_rational",
        tier.clamp(2, 3),
        TraceStyle::DirectCoT,
        0,
        vec![String::from("factoring"), String::from("simplify"), String::from("rational")],
        format!("Factor and simplify the rational expression ({num_s}) / ({den_s}), noting any excluded value."),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_linear_quadratic_cubic(
    id: u64,
    tier: u8,
    diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let sym = arena.intern_sym(v);

    if rng.chance(30) && tier >= 3 {
        let mut roots = [
            rng.range_i64(-10, 10),
            rng.range_i64(-10, 10),
            rng.range_i64(-10, 10),
        ];
        roots.sort_unstable();
        let [r1, r2, r3] = roots;
        let c2 = -(r1 + r2 + r3);
        let c1 = r1 * r2 + r2 * r3 + r1 * r3;
        let c0 = -(r1 * r2 * r3);
        let poly = fmt_cubic(c2, c1, c0, v);
        let eq_s = format!("{poly} = 0");
        let parsed = parse_expr(&eq_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
        let ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(parsed).clone() else {
            return None;
        };
        let res = solve_equation(&mut arena, lhs, rhs, sym, QuadMethod::QuadraticFormula, &mut budget).ok()?;
        let EquationSolution::Roots(r_ids) = res.solution else {
            return None;
        };
        let ans = r_ids
            .iter()
            .map(|&id| format_expr(&arena, id, FormatKind::Plain))
            .collect::<Vec<_>>()
            .join(", ");
        let use_tir = should_emit_tir(trace_mode, 25, rng);
        let (style, steps) = if use_tir {
            (
                TraceStyle::Tir,
                format!("<c>solve({eq_s}, {v})</c><r>{v} in {{{ans}}}</r>"),
            )
        } else {
            (
                TraceStyle::DirectCoT,
                res.steps
                    .iter()
                    .map(|s| format!("[{}] {}", s.rule, s.description))
                    .collect::<Vec<_>>()
                    .join("\n"),
            )
        };
        Some(build_sample(
            id,
            "math",
            "linear_quadratic_cubic",
            tier.max(3),
            style,
            2,
            vec![String::from("cubic"), String::from("RationalRootTheorem")],
            format!("Find all real roots of {eq_s}."),
            steps,
            ans,
            rng,
        ))
    } else {
        let den = *rng.choose(&[1i64, 2, 3, 4]);
        let num1 = rng.range_i64(-24, 24);
        let mut num2 = rng.range_i64(-24, 24);
        if num1 == num2 {
            num2 += 3;
        }
        let a = den * den;
        let b = -den * (num1 + num2);
        let c = num1 * num2;
        let eq_s = format!("{} = 0", fmt_quad(a, b, c, v));
        let parsed = parse_expr(&eq_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
        let ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(parsed).clone() else {
            return None;
        };
        let res_f = solve_equation(&mut arena, lhs, rhs, sym, QuadMethod::Factoring, &mut budget).ok()?;
        let res_s = solve_equation(&mut arena, lhs, rhs, sym, QuadMethod::CompletingSquare, &mut budget).ok()?;
        let (EquationSolution::Roots(rf), EquationSolution::Roots(rs)) = (&res_f.solution, &res_s.solution) else {
            return None;
        };
        if rf != rs {
            return None;
        }
        let ans = rf
            .iter()
            .map(|&id| format_expr(&arena, id, FormatKind::Plain))
            .collect::<Vec<_>>()
            .join(", ");

        let use_tir = diff.include_tir && should_emit_tir(trace_mode, 25, rng);
        let (style, steps) = if use_tir {
            (
                TraceStyle::Tir,
                format!("<c>solve({eq_s}, {v})</c><r>{v} in {{{ans}}}</r>\nDiscriminant = {}", b * b - 4 * a * c),
            )
        } else if rng.chance(50) {
            (
                TraceStyle::MultiPath,
                format!(
                    "Path 1 (Factoring): {}\nPath 2 (Completing Square): {}",
                    res_f.steps.iter().map(|s| s.description.as_str()).collect::<Vec<_>>().join("; "),
                    res_s.steps.iter().map(|s| s.description.as_str()).collect::<Vec<_>>().join("; "),
                ),
            )
        } else {
            (
                TraceStyle::DirectCoT,
                res_f.steps.iter().map(|s| s.description.as_str()).collect::<Vec<_>>().join("\n"),
            )
        };
        Some(build_sample(
            id,
            "math",
            "linear_quadratic_cubic",
            tier.clamp(1, 3),
            style,
            if den == 1 { 0 } else { 1 },
            vec![String::from("quadratic"), String::from(res_f.method_used)],
            format!("Solve the quadratic equation for {v}: {eq_s}"),
            steps,
            ans,
            rng,
        ))
    }
}

pub fn gen_complex_quadratic(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let sym = arena.intern_sym(v);

    let alpha = rng.range_i64(-15, 15);
    let beta = rng.range_i64(1, 15);
    let b = -2 * alpha;
    let c = alpha * alpha + beta * beta;
    let eq_s = format!("{} = 0", fmt_quad(1, b, c, v));
    let parsed = parse_expr(&eq_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(parsed).clone() else {
        return None;
    };
    let res = solve_equation_complex(&mut arena, lhs, rhs, sym, QuadMethod::QuadraticFormula, &mut budget).ok()?;
    let EquationSolution::Roots(roots) = res.solution else {
        return None;
    };
    if roots.len() != 2 {
        return None;
    }
    let imag_term = if beta == 1 { String::from("i") } else { format!("{beta}*i") };
    let (r_minus, r_plus) = if alpha == 0 {
        (format!("-{imag_term}"), imag_term.clone())
    } else {
        (format!("{alpha} - {imag_term}"), format!("{alpha} + {imag_term}"))
    };
    let solved_joined = roots
        .iter()
        .map(|&r| format_expr(&arena, r, FormatKind::Plain))
        .collect::<Vec<_>>()
        .join(", ");
    let ans = format!("{r_minus}, {r_plus}");
    if !is_equiv_str(&ans, &solved_joined, &mut budget).equivalent {
        return None;
    }
    let disc = b * b - 4 * c;
    let two_imag = format!("{}*i", 2 * beta);
    let use_tir = should_emit_tir(trace_mode, 25, rng);
    let (style, steps) = if use_tir {
        (
            TraceStyle::Tir,
            format!("<c>solve_complex({eq_s}, {v})</c><r>{v} in {{{ans}}}</r>"),
        )
    } else {
        let pm_display = if alpha == 0 {
            format!("+/- {imag_term}")
        } else {
            format!("{alpha} +/- {imag_term}")
        };
        (
            TraceStyle::DirectCoT,
            format!(
                "Discriminant Δ = ({b})^2 - 4(1)({c}) = {disc} < 0\n\
                 sqrt({disc}) = {two_imag}\n\
                 {v} = ({} +/- {two_imag}) / 2 = {pm_display}",
                -b
            ),
        )
    };
    Some(build_sample(
        id,
        "math",
        "complex_quadratic",
        tier.max(3),
        style,
        0,
        vec![String::from("complex_roots"), String::from("quadratic")],
        format!("Solve for all complex roots in C: {eq_s}"),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_nonlinear_elementary(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let sym = arena.intern_sym(v);
    let a = rng.range_i64(2, 12);
    let b = rng.range_i64(1, 20);
    let c = rng.range_i64(2, 24);
    let lin_plus = fmt_linear(a, b, v);
    let lin_minus = fmt_linear(a, -b, v);

    let tpl = (rng.next_u64() % 4) as u16;
    let (eq_s, note) = match tpl {
        0 => (
            format!("exp({lin_plus}) = {c}"),
            format!("Take natural log: {lin_plus} = ln({c}) => {v} = (ln({c}) - {b}) / {a}"),
        ),
        1 => (
            format!("ln({lin_plus}) = {c}"),
            format!("Exponentiate both sides: {lin_plus} = e^{c} => {v} = (e^{c} - {b}) / {a}"),
        ),
        2 => {
            let r_hi = ExactRat::new(ExactInt::from_i64(b + c), ExactInt::from_i64(a), &mut budget).ok()?;
            let r_lo = ExactRat::new(ExactInt::from_i64(b - c), ExactInt::from_i64(a), &mut budget).ok()?;
            (
                format!("abs({lin_minus}) = {c}"),
                format!(
                    "Split absolute value into two branches:\n\
                     Branch 1: {lin_minus} = {c} => {a}*{v} = {} => {v} = {r_hi}\n\
                     Branch 2: {lin_minus} = -{c} => {a}*{v} = {} => {v} = {r_lo}",
                    b + c,
                    b - c
                ),
            )
        }
        _ => (
            format!("sqrt({lin_plus}) = {c}"),
            format!("Square both sides (valid since RHS = {c} >= 0): {lin_plus} = {}", c * c),
        ),
    };
    let parsed = parse_expr(&eq_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(parsed).clone() else {
        return None;
    };
    let res = solve_equation(&mut arena, lhs, rhs, sym, QuadMethod::QuadraticFormula, &mut budget).ok()?;
    let EquationSolution::Roots(roots) = res.solution else {
        return None;
    };
    let ans = roots
        .iter()
        .map(|&r| format_expr(&arena, r, FormatKind::Plain))
        .collect::<Vec<_>>()
        .join(", ");
    let steps = if tpl == 2 {
        format!("{note}\nSolution set: {ans}")
    } else {
        format!("{note}\nSolve isolated linear equation -> {ans}")
    };
    Some(build_sample(
        id,
        "math",
        "nonlinear_elementary",
        tier.max(3),
        TraceStyle::DirectCoT,
        tpl,
        vec![String::from("solve"), String::from("nonlinear")],
        format!("Solve for real {v}: {eq_s}"),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_inequality_interval(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let sym = arena.intern_sym(v);
    let r1 = rng.range_i64(-18, 6);
    let r2 = r1 + rng.range_i64(2, 16);
    let b = -(r1 + r2);
    let c = r1 * r2;
    let op_str = if rng.chance(50) { "<=" } else { "<" };
    let quad_s = fmt_quad(1, b, c, v);
    let ineq_s = format!("{quad_s} {op_str} 0");
    let parsed = parse_expr(&ineq_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let ExprNode::Rel(op, lhs, rhs) = arena.node(parsed).clone() else {
        return None;
    };
    let iset = solve_inequality(&mut arena, op, lhs, rhs, sym, &mut budget).ok()?;
    if iset.0.len() != 1 {
        return None;
    }
    let ans = if op_str == "<=" {
        format!("[{r1}, {r2}]")
    } else {
        format!("({r1}, {r2})")
    };
    let steps = format!(
        "Factor boundary equation: ({})({}) = 0 => critical points {r1}, {r2}\n\
         Upward-opening parabola is {op_str} 0 between its roots -> {ans}",
        fmt_shift(v, r1),
        fmt_shift(v, r2)
    );
    Some(build_sample(
        id,
        "math",
        "inequality_interval",
        tier.clamp(2, 4),
        TraceStyle::DirectCoT,
        if op_str == "<=" { 0 } else { 1 },
        vec![String::from("inequality"), String::from("quadratic")],
        format!("Find the real solution interval for: {ineq_s}"),
        steps,
        ans,
        rng,
    ))
}
