use qedx_core::{
    Budget, CriticalPointKind, EquationSolution, ExactInt, ExactRat, ExprArena, LimitPoint,
    LimitValue, QuadMethod, binomial_prob, catalan, classify_critical_2d, combinations, factorial,
    limit, linear_regression, permutations, simplify_identities, solve_equation, summarize,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::{EquivMode, is_equiv_str_with_options};

use crate::config::{DifficultyVec, SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{build_sample, fmt_linear, fmt_quad, fmt_shift, pick_var};
use crate::rng::SplitMix64;

pub fn gen_math_v07(
    id: u64,
    tier: u8,
    _diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match rng.next_u64() % 4 {
        0 => gen_v07_combinatorics(id, tier, trace_mode, rng),
        1 => gen_v07_rational_gcd_radical(id, tier, trace_mode, rng),
        2 => gen_v07_stats_linreg(id, tier, trace_mode, rng),
        _ => gen_v07_limits_critical2d(id, tier, trace_mode, rng),
    }
}

pub fn gen_v07_combinatorics(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            let n = rng.range_i64(5, 14) as u32;
            let k = rng.range_i64(2, i64::from(n - 2)) as u32;
            let c_val = combinations(n, k, &mut budget).ok()?;
            let fn_val = factorial(n, &mut budget).ok()?;
            let fk_val = factorial(k, &mut budget).ok()?;
            let fnk_val = factorial(n - k, &mut budget).ok()?;
            let den = fk_val.mul(&fnk_val, &mut budget).ok()?;
            if c_val.mul(&den, &mut budget).ok()? != fn_val {
                return None;
            }
            let ans = c_val.to_string();
            let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!(
                        "Verify exact binomial coefficient via CAS:\n<c>comb({n}, {k})</c><r>{ans}</r>"
                    ),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Formula: C(n, k) = n! / (k!(n - k)!)\n\
                         Compute factorials: {n}! = {fn_val}, {k}! = {fk_val}, ({n} - {k})! = {fnk_val}\n\
                         Denominator product: {fk_val} * {fnk_val} = {den}\n\
                         Divide: {fn_val} / {den} = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "v07_combinatorics",
                tier.clamp(1, 3),
                style,
                0,
                vec![String::from("combinatorics"), String::from("binomial")],
                format!("A committee of {k} members is chosen from {n} candidates. How many distinct committees are possible? Compute C({n}, {k})."),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            let n = rng.range_i64(5, 10) as u32;
            let k = rng.range_i64(2, 4) as u32;
            let p_val = permutations(n, k, &mut budget).ok()?;
            let fn_val = factorial(n, &mut budget).ok()?;
            let fnk_val = factorial(n - k, &mut budget).ok()?;
            if p_val.mul(&fnk_val, &mut budget).ok()? != fn_val {
                return None;
            }
            let ans = p_val.to_string();
            let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>perm({n}, {k})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Ordered selection formula: P(n, k) = n! / (n - k)!\n\
                         Substitute n = {n}, k = {k}: {n}! / {}! = {fn_val} / {fnk_val} = {ans}",
                        n - k
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "v07_combinatorics",
                tier.clamp(1, 3),
                style,
                1,
                vec![String::from("combinatorics"), String::from("permutations")],
                format!("How many ordered {k}-tuples of distinct elements can be formed from a set of size {n}? Evaluate P({n}, {k})."),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            let n = rng.range_i64(3, 8) as u32;
            let cat = catalan(n, &mut budget).ok()?;
            let c2n = combinations(2 * n, n, &mut budget).ok()?;
            let np1 = ExactInt::from_i64(i64::from(n + 1));
            if cat.mul(&np1, &mut budget).ok()? != c2n {
                return None;
            }
            let ans = cat.to_string();
            let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>catalan({n})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "The n-th Catalan number is C_n = C(2n, n) / (n + 1).\n\
                         Compute C({}, {n}) = {c2n}\n\
                         Divide by ({n} + 1) = {}: {c2n} / {} = {ans}",
                        2 * n,
                        n + 1,
                        n + 1
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "v07_combinatorics",
                tier.clamp(2, 4),
                style,
                2,
                vec![String::from("combinatorics"), String::from("catalan")],
                format!("Find the {n}-th Catalan number C_{n}, counting the number of valid balanced parenthesizations with {n} pairs of parentheses."),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            let n = rng.range_i64(3, 6) as u32;
            let k = rng.range_i64(1, i64::from(n - 1)) as u32;
            let (p_num, p_den): (i64, i64) = match rng.next_u64() % 4 {
                0 => (1, 2),
                1 => (1, 3),
                2 => (2, 3),
                _ => (1, 4),
            };
            let p_rat = ExactRat::new(ExactInt::from_i64(p_num), ExactInt::from_i64(p_den), &mut budget).ok()?;
            let ways = combinations(n, k, &mut budget).ok()?;
            let prob = binomial_prob(n, k, &p_rat, &mut budget).ok()?;
            let ans = prob.to_string();
            let q_num = p_den - p_num;
            let steps = format!(
                "Binomial distribution formula: P(X = {k}) = C({n}, {k}) * ({p_num}/{p_den})^{k} * ({q_num}/{p_den})^{}\n\
                 Combinations: C({n}, {k}) = {ways}\n\
                 Multiply exact rational factors: {ways} * ({p_num}/{p_den})^{k} * ({q_num}/{p_den})^{} = {ans}",
                n - k,
                n - k
            );
            Some(build_sample(
                id,
                "math",
                "v07_combinatorics",
                tier.clamp(2, 4),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("combinatorics"), String::from("probability"), String::from("binomial")],
                format!("Let X ~ Binomial(n = {n}, p = {p_num}/{p_den}). Compute the exact rational probability P(X = {k})."),
                steps,
                ans,
                rng,
            ))
        }
    }
}

pub fn gen_v07_rational_gcd_radical(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    if rng.chance(50) {
        // Rational polynomial GCD cancellation: ((v - r1)*(v - r2)) / ((v - r1)*(v - r3))
        let v = pick_var(rng);
        let r1 = rng.range_i64(-7, 7);
        let mut r2 = rng.range_i64(-8, 8);
        if r2 == r1 {
            r2 += 2;
        }
        let mut r3 = rng.range_i64(-8, 8);
        if r3 == r1 || r3 == r2 {
            r3 = if r1 >= 0 { -9 } else { 9 };
        }
        let num_str = fmt_quad(1, -(r1 + r2), r1 * r2, v);
        let den_str = fmt_quad(1, -(r1 + r3), r1 * r3, v);
        let full_expr = format!("({num_str}) / ({den_str})");

        let mut arena = ExprArena::new();
        let eid = parse_expr(&full_expr, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
        let sg = simplify_identities(&mut arena, eid, &mut budget).ok()?;
        let simplified = format_expr(&arena, sg.final_expr, FormatKind::Plain);
        if simplified.contains("^2") {
            return None;
        }

        let f_common = fmt_shift(v, r1);
        let f_num = fmt_shift(v, r2);
        let f_den = fmt_shift(v, r3);
        let expected_rhs = format!("({f_num}) / ({f_den})");

        if !is_equiv_str_with_options(
            &simplified,
            &expected_rhs,
            EquivMode::AlgebraicGeneric,
            42,
            &mut budget,
        )
        .equivalent
        {
            return None;
        }

        let ans = simplified.clone();
        let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
        let (style, steps) = if use_tir {
            (
                TraceStyle::Tir,
                format!("<c>{full_expr}</c><r>{ans}</r>"),
            )
        } else {
            (
                TraceStyle::DirectCoT,
                format!(
                    "Factor numerator and denominator polynomials:\n\
                     Numerator: {num_str} = ({f_common})({f_num})\n\
                     Denominator: {den_str} = ({f_common})({f_den})\n\
                     Cancel the polynomial GCD ({f_common}) for {v} != {r1}: {ans}"
                ),
            )
        };
        Some(build_sample(
            id,
            "math",
            "v07_rational_gcd_radical",
            tier.clamp(2, 4),
            style,
            0,
            vec![String::from("algebra"), String::from("rational_gcd"), String::from("simplify")],
            format!("Simplify the rational function {full_expr} (assuming generic domain where denominator != 0)."),
            steps,
            ans,
            rng,
        ))
    } else {
        // Construct exact radical equation sqrt(x + a) + sqrt(x) = s with x0 = t^2
        let t = rng.range_i64(1, 5);
        let d = rng.range_i64(1, 6);
        let x0 = t * t;
        let a = d * (2 * t + d);
        let s = 2 * t + d;

        let mut arena = ExprArena::new();
        let lhs = parse_expr(
            &format!("sqrt(x + {a}) + sqrt(x)"),
            ParseMode::Lenient,
            &mut arena,
            &mut budget,
        )
        .ok()?;
        let rhs = arena.int(s, &mut budget).ok()?;
        let x_sym = arena.intern_sym("x");
        let sol = solve_equation(&mut arena, lhs, rhs, x_sym, QuadMethod::QuadraticFormula, &mut budget).ok()?;
        let EquationSolution::Roots(roots) = sol.solution else {
            return None;
        };
        if roots.len() != 1 || format_expr(&arena, roots[0], FormatKind::Plain) != x0.to_string() {
            return None;
        }

        let ans = format!("x = {x0}");
        let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
        let (style, steps) = if use_tir {
            (
                TraceStyle::Tir,
                format!("<c>solve(sqrt(x + {a}) + sqrt(x) = {s}, x)</c><r>x in {{{x0}}}</r>"),
            )
        } else {
            (
                TraceStyle::DirectCoT,
                format!(
                    "Domain requires x >= 0. Isolate one radical: sqrt(x + {a}) = {s} - sqrt(x)\n\
                     Square both sides: x + {a} = {} - {}*sqrt(x) + x\n\
                     Simplify: {}*sqrt(x) = {} - {a} = {}\n\
                     Solve: sqrt(x) = {t} => x = {x0}\n\
                     Verify domain & equation: sqrt({x0} + {a}) + sqrt({x0}) = {} + {t} = {s}",
                    s * s,
                    2 * s,
                    2 * s,
                    s * s,
                    s * s - a,
                    t + d
                ),
            )
        };
        Some(build_sample(
            id,
            "math",
            "v07_rational_gcd_radical",
            tier.clamp(3, 5),
            style,
            1,
            vec![String::from("algebra"), String::from("radical_equation"), String::from("solve")],
            format!("Solve the radical equation for real x: sqrt(x + {a}) + sqrt(x) = {s}."),
            steps,
            ans,
            rng,
        ))
    }
}

pub fn gen_v07_stats_linreg(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    if rng.chance(50) {
        // Descriptive statistics on symmetric 6-element integer sample with exact integer mean/median
        let mu = rng.range_i64(10, 40);
        let d1 = rng.range_i64(1, 3);
        let d2 = d1 + rng.range_i64(1, 4);
        let d3 = d2 + rng.range_i64(1, 5);
        let raw = [mu - d3, mu - d2, mu - d1, mu + d1, mu + d2, mu + d3];
        let vals: Vec<f64> = raw.iter().map(|&v| v as f64).collect();
        let s = summarize(&vals).ok()?;
        let sum_sq = 2 * (d1 * d1 + d2 * d2 + d3 * d3);
        let ans = format!(
            "mean={:.4}, median={:.4}, std_sample={:.4}",
            s.mean, s.median, s.std_sample
        );
        let data_str = raw
            .iter()
            .map(std::string::ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
        let (style, steps) = if use_tir {
            (
                TraceStyle::Tir,
                format!("<c>stats({data_str})</c><r>n=6, mean={:.4}, median={:.4}, std_sample={:.4}</r>", s.mean, s.median, s.std_sample),
            )
        } else {
            (
                TraceStyle::DirectCoT,
                format!(
                    "Sorted sample (n = 6): [{data_str}]\n\
                     Sum = 6 * {mu} = {}, so mean = {mu}\n\
                     Median = average of middle elements ({} + {}) / 2 = {:.4}\n\
                     Sum of squared deviations = 2*({d1}^2 + {d2}^2 + {d3}^2) = {sum_sq}\n\
                     Sample variance = {sum_sq} / 5 = {:.4}, sample std = sqrt({:.4}) = {:.4}",
                    6 * mu,
                    mu - d1,
                    mu + d1,
                    s.median,
                    s.variance_sample,
                    s.variance_sample,
                    s.std_sample
                ),
            )
        };
        Some(build_sample(
            id,
            "math",
            "v07_stats_linreg",
            tier.clamp(1, 3),
            style,
            0,
            vec![String::from("statistics"), String::from("summary")],
            format!("Given the sample [{data_str}], compute the mean, median, and sample standard deviation (4 decimal places)."),
            steps,
            ans,
            rng,
        ))
    } else {
        // OLS Linear Regression with exact orthogonal residual perturbation
        let x0 = rng.range_i64(2, 8);
        let m = rng.range_i64(-5, 6);
        let m = if m == 0 { 2 } else { m };
        let b0 = rng.range_i64(-4, 12);
        let c = rng.range_i64(1, 3);
        let x_int = [x0 - 2, x0 - 1, x0, x0 + 1, x0 + 2];
        let eps = [c, -2 * c, 0, 2 * c, -c];
        let y_int: Vec<i64> = x_int
            .iter()
            .zip(eps.iter())
            .map(|(&x, &e)| m * x + b0 + e)
            .collect();

        let xs: Vec<f64> = x_int.iter().map(|&v| v as f64).collect();
        let ys: Vec<f64> = y_int.iter().map(|&v| v as f64).collect();
        let lr = linear_regression(&xs, &ys).ok()?;
        if (lr.slope - m as f64).abs() > 1e-6 || (lr.intercept - b0 as f64).abs() > 1e-6 {
            return None;
        }
        let x_str = x_int.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
        let y_str = y_int.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
        let y_bar = m * x0 + b0;
        let b_str = fmt_linear(m, b0, "x");
        let ans = format!(
            "y = {:.4}*x + {:.4} (R^2={:.4})",
            lr.slope, lr.intercept, lr.r_squared
        );
        let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
        let (style, steps) = if use_tir {
            (
                TraceStyle::Tir,
                format!("<c>linreg([{x_str}], [{y_str}])</c><r>{ans}</r>"),
            )
        } else {
            (
                TraceStyle::DirectCoT,
                format!(
                    "Compute sample means: x_bar = {x0}, y_bar = {y_bar}\n\
                     Notice S_xx = sum((x_i - x_bar)^2) = 10, and residuals [{c}, {}, 0, {}, {}] are orthogonal to (x - x_bar).\n\
                     Thus S_xy = {m} * 10 = {}, giving OLS slope m = {m}.\n\
                     Intercept: b = y_bar - m * x_bar = {y_bar} - ({m}) * {x0} = {b0}.\n\
                     Fitted line: y = {b_str} with R^2 = {:.4}, RMSE = {:.4}",
                    -2 * c,
                    2 * c,
                    -c,
                    m * 10,
                    lr.r_squared,
                    lr.rmse
                ),
            )
        };
        Some(build_sample(
            id,
            "math",
            "v07_stats_linreg",
            tier.clamp(2, 4),
            style,
            1,
            vec![String::from("statistics"), String::from("linear_regression"), String::from("ols")],
            format!("Fit the ordinary least-squares regression line y = m*x + b to x = [{x_str}], y = [{y_str}] and report slope, intercept, and R^2."),
            steps,
            ans,
            rng,
        ))
    }
}

pub fn gen_v07_limits_critical2d(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let mut arena = ExprArena::new();
    if rng.chance(50) {
        // Transcendental / one-sided limit verified via qedx_core::limit
        let x_sym = arena.intern_sym("x");
        if rng.chance(60) {
            let k = rng.range_i64(1, 6);
            let expr_s = if k == 1 {
                String::from("(1 + 1/x)^x")
            } else {
                format!("(1 + {k}/x)^x")
            };
            let eid = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let LimitValue::Finite(res_id) = limit(&mut arena, eid, x_sym, LimitPoint::PosInf, &mut budget).ok()? else {
                return None;
            };
            let ans = format_expr(&arena, res_id, FormatKind::Plain);
            let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>limit({expr_s}, x, inf)</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Standard 1^inf indeterminate form: take logarithm y = x * ln(1 + {k}/x)\n\
                         As x -> inf, ln(1 + {k}/x) ~ {k}/x, so x * ({k}/x) -> {k}\n\
                         Exponentiate: lim_(x->inf) {expr_s} = exp({k}) = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "v07_limits_critical2d",
                tier.clamp(3, 5),
                style,
                0,
                vec![String::from("calculus"), String::from("limit"), String::from("transcendental")],
                format!("Evaluate the exact limit: lim_(x -> +inf) {expr_s}."),
                steps,
                ans,
                rng,
            ))
        } else {
            let r = rng.range_i64(-5, 5);
            let k = rng.range_i64(1, 7);
            let denom = fmt_shift("x", r);
            let expr_s = format!("{k}/({denom})");
            let eid = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let pt = LimitPoint::FromRight(ExactRat::from_i64(r));
            let val = limit(&mut arena, eid, x_sym, pt, &mut budget).ok()?;
            if val != LimitValue::PosInf {
                return None;
            }
            let ans = String::from("+inf");
            let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>limit({expr_s}, x, {r}+)</c><r>+inf</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "As x approaches {r} from the right (x -> {r}+), ({denom}) -> 0+.\n\
                         Since the numerator {k} > 0, the quotient {expr_s} grows without bound: +inf."
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "v07_limits_critical2d",
                tier.clamp(2, 4),
                style,
                1,
                vec![String::from("calculus"), String::from("limit"), String::from("one_sided")],
                format!("Evaluate the right-hand limit: lim_(x -> {r}+) {expr_s}."),
                steps,
                ans,
                rng,
            ))
        }
    } else {
        // 2D critical point classification via Hessian determinant test
        let a = rng.range_i64(1, 4);
        let k = rng.range_i64(1, 4);
        let f_s = format!("x^3 - {}*x + {k}*y^2", 3 * a * a);
        let f_id = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
        let sx = arena.intern_sym("x");
        let sy = arena.intern_sym("y");
        let cps = classify_critical_2d(&mut arena, f_id, sx, sy, &mut budget).ok()?;
        if cps.len() != 2 {
            return None;
        }
        let mut summary = Vec::with_capacity(cps.len());
        for cp in &cps {
            let cx = format_expr(&arena, cp.x, FormatKind::Plain);
            let cy = format_expr(&arena, cp.y, FormatKind::Plain);
            let kind_s = match cp.kind {
                CriticalPointKind::LocalMin => "local_min",
                CriticalPointKind::LocalMax => "local_max",
                CriticalPointKind::Saddle => "saddle",
                CriticalPointKind::Degenerate => "degenerate",
            };
            summary.push(format!("({cx}, {cy}): {kind_s}"));
        }
        let ans = summary.join("; ");
        let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
        let (style, steps) = if use_tir {
            (
                TraceStyle::Tir,
                format!("<c>critical2d({f_s}, x, y)</c><r>{ans}</r>"),
            )
        } else {
            (
                TraceStyle::DirectCoT,
                format!(
                    "Compute first partial derivatives and set ∇f = 0:\n\
                     f_x = 3*x^2 - {} = 0 => x = +/-{a}\n\
                     f_y = {}*y = 0 => y = 0\n\
                     Critical points: ({a}, 0) and (-{a}, 0)\n\
                     Hessian entries: f_xx = 6*x, f_xy = 0, f_yy = {}\n\
                     Discriminant D = 6*x * {} = {}*x:\n\
                     - At ({a}, 0): D > 0 and f_xx = {} > 0 => local_min\n\
                     - At (-{a}, 0): D < 0 => saddle",
                    3 * a * a,
                    2 * k,
                    2 * k,
                    2 * k,
                    12 * k,
                    6 * a
                ),
            )
        };
        Some(build_sample(
            id,
            "math",
            "v07_limits_critical2d",
            tier.clamp(3, 5),
            style,
            2,
            vec![String::from("calculus"), String::from("critical2d"), String::from("hessian")],
            format!("Find and classify all real critical points of f(x, y) = {f_s}."),
            steps,
            ans,
            rng,
        ))
    }
}
