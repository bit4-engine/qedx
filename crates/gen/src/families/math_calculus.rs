use qedx_core::{
    Budget, ExactRat, ExprArena, LimitPoint, LimitValue, definite_integral, diff, eval_expr_f64,
    integrate, limit, nintegrate_simpson, nroots_interval, substitute, taylor_series,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::is_equiv_expr;

use crate::config::{DifficultyVec, SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{build_sample, fmt_linear, fmt_quad, pick_var};
use crate::rng::SplitMix64;

pub fn gen_math_calculus(
    id: u64,
    tier: u8,
    diff_cfg: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match rng.next_u64() % 6 {
        0 => gen_diff_dense(id, tier, diff_cfg, trace_mode, rng),
        1 => gen_integrate_dense(id, tier, diff_cfg, trace_mode, rng),
        2 => gen_definite_integral_dense(id, tier, rng),
        3 => gen_limit_lhopital_dense(id, tier, rng),
        4 => gen_taylor_dense(id, tier, rng),
        _ => gen_numeric_quad_roots(id, tier, rng),
    }
}

pub fn gen_diff_dense(
    id: u64,
    tier: u8,
    diff_cfg: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let sym = arena.intern_sym(v);
    let a = rng.range_i64(2, 7);
    let b = rng.range_i64(1, 6);
    let k = rng.range_i64(2, 4);

    let tpl = (rng.next_u64() % 4) as u16;
    let (expr_s, trace_body) = match tpl {
        0 => {
            // Product rule with explicit g, g', h, h' (avoids shadowing var u/w)
            let g_s = format!("{a}*{v}^{k} + {b}");
            let h_s = format!("sin({})", fmt_linear(b, 0, v));
            let g_id = parse_expr(&g_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let h_id = parse_expr(&h_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let dg = diff(&mut arena, g_id, sym, &mut budget).ok()?;
            let dh = diff(&mut arena, h_id, sym, &mut budget).ok()?;
            let full = format!("({g_s}) * ({h_s})");
            let body = format!(
                "Let g = {g_s}, h = {h_s}\n\
                 g' = {}, h' = {}\n\
                 Product rule (g*h)' = g'*h + g*h'",
                format_expr(&arena, dg, FormatKind::Plain),
                format_expr(&arena, dh, FormatKind::Plain),
            );
            (full, body)
        }
        1 => {
            // Inverse trig chain rule: asin / atan
            let inner = fmt_linear(a, b, v);
            let inner_id = parse_expr(&inner, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let di = diff(&mut arena, inner_id, sym, &mut budget).ok()?;
            let (fname, rule_line) = if rng.chance(50) {
                ("atan", format!("d/d{v} atan(g) = g' / (1 + g^2)"))
            } else {
                ("asin", format!("d/d{v} asin(g) = g' / sqrt(1 - g^2)"))
            };
            let full = format!("{fname}({inner})");
            let body = format!(
                "Inner g = {inner}, g' = {}\n{rule_line}",
                format_expr(&arena, di, FormatKind::Plain)
            );
            (full, body)
        }
        2 => {
            // Hyperbolic chain rule: sinh / cosh / tanh
            let inner = fmt_quad(a, b, 0, v);
            let inner_id = parse_expr(&inner, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let di = diff(&mut arena, inner_id, sym, &mut budget).ok()?;
            let (fname, rule_line) = match rng.next_u64() % 3 {
                0 => ("sinh", format!("d/d{v} sinh(g) = cosh(g) * g'")),
                1 => ("cosh", format!("d/d{v} cosh(g) = sinh(g) * g'")),
                _ => ("tanh", format!("d/d{v} tanh(g) = (1 / cosh(g)^2) * g'")),
            };
            let full = format!("{fname}({inner})");
            let body = format!(
                "Inner g = {inner}, g' = {}\n{rule_line}",
                format_expr(&arena, di, FormatKind::Plain)
            );
            (full, body)
        }
        _ => {
            // Product & chain rule with exp
            let g_s = fmt_linear(a, b, v);
            let full = format!("({g_s}) * exp(-{v}^2)");
            let g_id = parse_expr(&g_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let h_id = parse_expr(&format!("exp(-{v}^2)"), ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let dg = diff(&mut arena, g_id, sym, &mut budget).ok()?;
            let dh = diff(&mut arena, h_id, sym, &mut budget).ok()?;
            let body = format!(
                "g = {g_s}, g' = {}\n\
                 h = exp(-{v}^2), h' = {}\n\
                 Apply product & chain rules: f' = g'*h + g*h'",
                format_expr(&arena, dg, FormatKind::Plain),
                format_expr(&arena, dh, FormatKind::Plain),
            );
            (full, body)
        }
    };

    let expr = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let deriv = diff(&mut arena, expr, sym, &mut budget).ok()?;
    let ans = format_expr(&arena, deriv, FormatKind::Plain);
    let use_tir = trace_mode == TraceMode::Tir && diff_cfg.include_tir && rng.chance(25);
    let (style, steps) = if use_tir {
        (TraceStyle::Tir, format!("<c>diff({expr_s}, {v})</c><r>{ans}</r>\n{trace_body}"))
    } else {
        (TraceStyle::DirectCoT, format!("{trace_body}\nResulting derivative: {ans}"))
    };

    Some(build_sample(
        id,
        "math",
        "diff_dense",
        tier.clamp(2, 4),
        style,
        tpl,
        vec![String::from("calculus"), String::from("diff")],
        format!("Differentiate with respect to {v}: f({v}) = {expr_s}"),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_integrate_dense(
    id: u64,
    tier: u8,
    diff_cfg: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let sym = arena.intern_sym(v);
    let a = rng.range_i64(2, 25);
    let b = rng.range_i64(1, 25);
    let k = rng.range_i64(1, 5);

    let tpl = (rng.next_u64() % 6) as u16;
    let bv = fmt_linear(b, 0, v);
    let expr_s = match tpl {
        0 => format!("{a}*{v}^{} + {bv}", k + 1),
        1 => format!("2*{a}*{v}*exp({a}*{v}^2 + {b})"),
        2 => format!("{a}*{v}*exp({bv})"),
        3 => format!("1/({v}^2 - {})", a * a),
        4 => format!("1/({v}^2 + {})", a * a),
        _ => {
            if rng.chance(50) {
                format!("sin({bv})^2")
            } else {
                format!("sinh({a}*{v}) + cosh({bv})")
            }
        }
    };

    let expr = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let res = integrate(&mut arena, expr, sym, &mut budget).ok()?;
    let check = diff(&mut arena, res.antiderivative, sym, &mut budget).ok()?;
    if !is_equiv_expr(&mut arena, check, expr, &mut budget).equivalent {
        return None;
    }
    let ans = format_expr(&arena, res.antiderivative, FormatKind::Plain);
    let detail = if res.steps.is_empty() {
        format!("Method: {}", res.method)
    } else {
        format!("Method ({}):\n{}", res.method, res.steps.join("\n"))
    };
    let use_tir = trace_mode == TraceMode::Tir && diff_cfg.include_tir && rng.chance(25);
    let (style, steps) = if use_tir {
        (
            TraceStyle::Tir,
            format!("<c>integrate({expr_s}, {v})</c><r>{ans}</r>\n{detail}"),
        )
    } else {
        (
            TraceStyle::DirectCoT,
            format!("{detail}\nCheck d/d{v}({ans}) = {expr_s}"),
        )
    };

    Some(build_sample(
        id,
        "math",
        "integrate_dense",
        tier.max(3),
        style,
        tpl,
        vec![String::from("calculus"), String::from("integrate")],
        format!("Find an antiderivative of {expr_s} with respect to {v}."),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_definite_integral_dense(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let sym = arena.intern_sym(v);
    let a_c = rng.range_i64(1, 5);
    let b_c = rng.range_i64(-4, 5);
    let lo = rng.range_i64(0, 2);
    let hi = lo + rng.range_i64(1, 4);

    let expr_s = fmt_quad(a_c, b_c, 0, v);
    let expr = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let indef = integrate(&mut arena, expr, sym, &mut budget).ok()?;
    let lo_id = arena.int(lo, &mut budget).ok()?;
    let hi_id = arena.int(hi, &mut budget).ok()?;
    let def_val = definite_integral(&mut arena, expr, sym, lo_id, hi_id, &mut budget).ok()?;
    let fa_id = substitute(&mut arena, indef.antiderivative, sym, lo_id, &mut budget).ok()?;
    let fb_id = substitute(&mut arena, indef.antiderivative, sym, hi_id, &mut budget).ok()?;

    let f_plain = format_expr(&arena, indef.antiderivative, FormatKind::Plain);
    let fa_s = format_expr(&arena, fa_id, FormatKind::Plain);
    let fb_s = format_expr(&arena, fb_id, FormatKind::Plain);
    let ans = format_expr(&arena, def_val, FormatKind::Plain);

    let steps = format!(
        "Antiderivative F({v}) = {f_plain}\n\
         F({hi}) = {fb_s}, F({lo}) = {fa_s}\n\
         FTC: F({hi}) - F({lo}) = {fb_s} - ({fa_s}) = {ans}"
    );
    Some(build_sample(
        id,
        "math",
        "definite_integral",
        tier.clamp(2, 4),
        TraceStyle::DirectCoT,
        0,
        vec![String::from("calculus"), String::from("definite_integral")],
        format!("Evaluate the definite integral of ({expr_s}) from {v} = {lo} to {v} = {hi}."),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_limit_lhopital_dense(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let sym = arena.intern_sym(v);
    let a = rng.range_i64(2, 40);
    let b = rng.range_i64(1, 35);

    let tpl = (rng.next_u64() % 3) as u16;
    let bv = fmt_linear(b, 0, v);
    let (num_s, den_s) = match tpl {
        0 => (format!("1 - cos({a}*{v})"), format!("{v}^2")),
        1 => (format!("exp({a}*{v}) - 1"), bv),
        _ => (format!("sin({a}*{v})"), bv),
    };
    let num_id = parse_expr(&num_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let den_id = parse_expr(&den_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let full_id = arena.div(num_id, den_id, &mut budget).ok()?;

    let LimitValue::Finite(lim_id) =
        limit(&mut arena, full_id, sym, LimitPoint::Finite(ExactRat::zero()), &mut budget).ok()?
    else {
        return None;
    };
    let ans = format_expr(&arena, lim_id, FormatKind::Plain);

    let dn1 = diff(&mut arena, num_id, sym, &mut budget).ok()?;
    let dd1 = diff(&mut arena, den_id, sym, &mut budget).ok()?;
    let mut lines = vec![
        format!("At {v} -> 0: num(0) = 0, den(0) = 0 -> 0/0 indeterminate"),
        format!(
            "L'Hopital step 1: num'({v}) = {}, den'({v}) = {}",
            format_expr(&arena, dn1, FormatKind::Plain),
            format_expr(&arena, dd1, FormatKind::Plain)
        ),
    ];
    if tpl == 0 {
        let dn2 = diff(&mut arena, dn1, sym, &mut budget).ok()?;
        let dd2 = diff(&mut arena, dd1, sym, &mut budget).ok()?;
        lines.push(format!(
            "Still 0/0; L'Hopital step 2: num''({v}) = {}, den''({v}) = {}",
            format_expr(&arena, dn2, FormatKind::Plain),
            format_expr(&arena, dd2, FormatKind::Plain)
        ));
    }
    lines.push(format!("Evaluate at {v} = 0 -> {ans}"));

    Some(build_sample(
        id,
        "math",
        "limit_lhopital",
        tier.clamp(3, 5),
        TraceStyle::DirectCoT,
        tpl,
        vec![String::from("calculus"), String::from("limit")],
        format!("Evaluate lim_({v} -> 0) ({num_s}) / ({den_s})."),
        lines.join("\n"),
        ans,
        rng,
    ))
}

pub fn gen_taylor_dense(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let sym = arena.intern_sym(v);
    let a = if rng.chance(65) {
        rng.range_i64(1, 15)
    } else {
        -rng.range_i64(1, 15)
    };
    let scale = rng.range_i64(1, 12);
    let order = rng.range_i64(2, 4) as u32;
    let tpl = (rng.next_u64() % 3) as u16;
    let arg = fmt_linear(a, 0, v);
    let base_fn = match tpl {
        0 => format!("exp({arg})"),
        1 => format!("sin({arg})"),
        _ => format!("cos({arg})"),
    };
    let expr_s = if scale == 1 {
        base_fn
    } else {
        format!("{scale}*{base_fn}")
    };
    let expr = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let poly = taylor_series(&mut arena, expr, sym, &ExactRat::zero(), order, &mut budget).ok()?;
    let ans = format_expr(&arena, poly, FormatKind::Plain);

    let zero = arena.int(0, &mut budget).ok()?;
    let mut cur = expr;
    let mut lines = Vec::new();
    for k in 0..=order {
        let val_id = substitute(&mut arena, cur, sym, zero, &mut budget).ok()?;
        let val_s = format_expr(&arena, val_id, FormatKind::Plain);
        lines.push(format!("f^({k})(0) = {val_s} -> coeff {val_s}/{k}!"));
        if k < order {
            cur = diff(&mut arena, cur, sym, &mut budget).ok()?;
        }
    }
    lines.push(format!("P_{order}({v}) = {ans}"));

    Some(build_sample(
        id,
        "math",
        "taylor_dense",
        tier.clamp(3, 5),
        TraceStyle::DirectCoT,
        tpl,
        vec![String::from("calculus"), String::from("taylor")],
        format!("Find the Maclaurin polynomial of degree {order} for f({v}) = {expr_s}."),
        lines.join("\n"),
        ans,
        rng,
    ))
}

pub fn gen_numeric_quad_roots(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");
    if rng.chance(50) {
        let a_t = rng.range_i64(2, 45);
        let a_s = crate::format_helpers::fmt_exact_decimal(a_t, 10)?;
        let kind = rng.next_u64() % 3;
        let expr_s = match kind {
            0 => format!("exp(-{a_s}*x^2)"),
            1 => format!("sin({a_s}*x^2)"),
            _ => format!("1/(1 + {a_s}*x^3)"),
        };
        let expr = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
        let lo_t = rng.range_i64(0, 15);
        let hi_t = lo_t + rng.range_i64(5, 35);
        let lo = (lo_t as f64) / 10.0;
        let hi = (hi_t as f64) / 10.0;
        let val = nintegrate_simpson(&arena, expr, x, lo, hi, 1e-6, &mut budget).ok()?;
        let mid = 0.5 * (lo + hi);
        let f0 = eval_expr_f64(&arena, expr, &[(x, lo)])?;
        let fm = eval_expr_f64(&arena, expr, &[(x, mid)])?;
        let fb = eval_expr_f64(&arena, expr, &[(x, hi)])?;
        let coarse = ((hi - lo) / 6.0) * (f0 + 4.0 * fm + fb);
        let ans = format!("{val:.6}");
        let steps = format!(
            "No elementary closed form needed; use Adaptive Simpson on [{lo:.1}, {hi:.1}].\n\
             Coarse 2-panel S([{lo:.1}, {hi:.1}]) = (({hi:.1} - {lo:.1})/6)*({f0:.4} + 4*{fm:.4} + {fb:.4}) = {coarse:.6}\n\
             Adaptive refinement to tol=1e-6 yields {ans}"
        );
        Some(build_sample(
            id,
            "math",
            "numeric_simpson_roots",
            tier.max(4),
            TraceStyle::DirectCoT,
            kind as u16,
            vec![String::from("numeric"), String::from("nintegrate")],
            format!("Approximate the definite integral of {expr_s} from x = {lo:.1} to {hi:.1} to 6 decimal places."),
            steps,
            ans,
            rng,
        ))
    } else {
        let a = rng.range_i64(1, 20);
        let k = rng.range_i64(1, 20);
        let c = rng.range_i64(1, 60);
        let kind = rng.next_u64() % 3;
        let (expr_s, lo, hi) = match kind {
            0 => (format!("cos({a}*x) - {k}*x"), 0.0_f64, 1.5_f64),
            1 => (format!("exp(-{a}*x) - {k}*x"), 0.0_f64, 1.5_f64),
            _ => (format!("x^3 + {a}*x - {c}"), 0.0_f64, 4.0_f64),
        };
        let expr = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
        let f_lo = eval_expr_f64(&arena, expr, &[(x, lo)])?;
        let f_hi = eval_expr_f64(&arena, expr, &[(x, hi)])?;
        if f_lo * f_hi >= 0.0 {
            return None;
        }
        let roots = nroots_interval(&arena, expr, x, lo, hi, 240, &mut budget).ok()?;
        let r = *roots.first()?;
        let ans = format!("{r:.6}");
        let steps = format!(
            "Check bracket [{lo:.1}, {hi:.1}]: f({lo:.1}) = {f_lo:.4}, f({hi:.1}) = {f_hi:.4} (opposite signs -> root exists).\n\
             Bisection narrows root to |f(x)| < 1e-12 -> x ≈ {ans}"
        );
        Some(build_sample(
            id,
            "math",
            "numeric_simpson_roots",
            tier.max(4),
            TraceStyle::DirectCoT,
            (3 + kind) as u16,
            vec![String::from("numeric"), String::from("nroots")],
            format!("Approximate the real root of {expr_s} = 0 in [{lo:.1}, {hi:.1}] to 6 decimal places."),
            steps,
            ans,
            rng,
        ))
    }
}
