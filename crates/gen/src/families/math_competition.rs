use qedx_core::{
    Budget, EquationSolution, ExactInt, ExactRat, ExprArena, OdeForcing, QuadMethod, gradient,
    mod_euclid, mod_pow, solve_equation_complex, solve_ode2_const_coeff, solve_system_2x2,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::is_equiv_str;

use crate::config::{DifficultyVec, SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{
    build_sample, fmt_linear, fmt_quad, fmt_shift, pick_var, should_emit_tir,
};
use crate::rng::SplitMix64;

pub fn gen_math_competition(
    id: u64,
    tier: u8,
    _diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match rng.next_u64() % 5 {
        0 => gen_comp_vieta_symmetric(id, tier, rng),
        1 => gen_comp_telescoping_sum(id, tier, rng),
        2 => gen_comp_ineq_amgm_cs(id, tier, rng),
        3 => gen_comp_mod_chain(id, tier, rng),
        _ => gen_comp_deg4_sys2_ode2(id, tier, trace_mode, rng),
    }
}

pub fn gen_comp_vieta_symmetric(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let a = rng.range_i64(1, 12);
    let b = rng.range_i64(-30, 30);
    let mut c = rng.range_i64(-25, 25);
    if c == 0 {
        c = 5;
    }
    // Guarantee non-zero b for nontrivial queries
    let b = if b == 0 { 7 } else { b };
    let eq_s = format!("{} = 0", fmt_quad(a, b, c, v));

    let s_sum = ExactRat::new(ExactInt::from_i64(-b), ExactInt::from_i64(a), &mut budget).ok()?;
    let p_prod = ExactRat::new(ExactInt::from_i64(c), ExactInt::from_i64(a), &mut budget).ok()?;
    let s2 = s_sum.mul(&s_sum, &mut budget).ok()?;
    let two = ExactRat::from_i64(2);
    let three = ExactRat::from_i64(3);
    let four = ExactRat::from_i64(4);

    let tpl = (rng.next_u64() % 4) as u16;
    let (query, val, steps) = match tpl {
        0 => {
            // r^2 + s^2 = S^2 - 2P
            let val = s2.sub(&two.mul(&p_prod, &mut budget).ok()?, &mut budget).ok()?;
            let steps = format!(
                "By Vieta's formulas: r + s = -({b})/{a} = {s_sum}, r*s = {c}/{a} = {p_prod}\n\
                 Use identity r^2 + s^2 = (r + s)^2 - 2*r*s\n\
                 r^2 + s^2 = ({s_sum})^2 - 2*({p_prod}) = {s2} - {} = {val}",
                two.mul(&p_prod, &mut budget).ok()?
            );
            ("r^2 + s^2", val, steps)
        }
        1 => {
            // r^3 + s^3 = S^3 - 3*P*S
            let s3 = s2.mul(&s_sum, &mut budget).ok()?;
            let sub_t = three
                .mul(&p_prod, &mut budget)
                .ok()?
                .mul(&s_sum, &mut budget)
                .ok()?;
            let val = s3.sub(&sub_t, &mut budget).ok()?;
            let steps = format!(
                "By Vieta's formulas: S = r + s = {s_sum}, P = r*s = {p_prod}\n\
                 Identity: r^3 + s^3 = (r + s)^3 - 3*r*s*(r + s) = S^3 - 3*P*S\n\
                 r^3 + s^3 = ({s_sum})^3 - 3*({p_prod})*({s_sum}) = {s3} - ({sub_t}) = {val}"
            );
            ("r^3 + s^3", val, steps)
        }
        2 => {
            // 1/r + 1/s = S / P
            let val = s_sum.div(&p_prod, &mut budget).ok()?;
            let steps = format!(
                "By Vieta's formulas: r + s = {s_sum}, r*s = {p_prod} != 0\n\
                 Combine fractions: 1/r + 1/s = (r + s) / (r*s) = ({s_sum}) / ({p_prod}) = {val}"
            );
            ("1/r + 1/s", val, steps)
        }
        _ => {
            // (r - s)^2 = S^2 - 4*P
            let four_p = four.mul(&p_prod, &mut budget).ok()?;
            let val = s2.sub(&four_p, &mut budget).ok()?;
            let steps = format!(
                "By Vieta's formulas: S = r + s = {s_sum}, P = r*s = {p_prod}\n\
                 Identity: (r - s)^2 = (r + s)^2 - 4*r*s = ({s_sum})^2 - 4*({p_prod}) = {s2} - ({four_p}) = {val}"
            );
            ("(r - s)^2", val, steps)
        }
    };

    let ans = val.to_string();
    Some(build_sample(
        id,
        "math",
        "comp_vieta_symmetric",
        tier.clamp(3, 5),
        TraceStyle::DirectCoT,
        tpl,
        vec![String::from("competition"), String::from("vieta"), String::from("algebra")],
        format!("Let r and s be the roots (in C) of {eq_s}. Compute the exact value of {query}."),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_comp_telescoping_sum(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let d = rng.range_i64(1, 5);
    let b = rng.range_i64(0, 7);
    let c = rng.range_i64(1, 6);
    let lo = rng.range_i64(1, 5);
    let hi = lo + rng.range_i64(12, 95);

    // Term(k) = (d * c) / ((d*k + b) * (d*(k + 1) + b)) = c/(d*k + b) - c/(d*(k+1) + b)
    let left_den = d * lo + b;
    let right_den = d * (hi + 1) + b;
    if left_den <= 0 || right_den <= 0 {
        return None;
    }

    let t_left = ExactRat::new(ExactInt::from_i64(c), ExactInt::from_i64(left_den), &mut budget).ok()?;
    let t_right = ExactRat::new(ExactInt::from_i64(c), ExactInt::from_i64(right_den), &mut budget).ok()?;
    let collapsed = t_left.sub(&t_right, &mut budget).ok()?;

    // Direct finite verification check
    let mut direct = ExactRat::zero();
    for k in lo..=hi {
        let dk_b = d * k + b;
        let term = ExactRat::new(
            ExactInt::from_i64(d * c),
            ExactInt::from_i64(dk_b * (dk_b + d)),
            &mut budget,
        )
        .ok()?;
        direct = direct.add(&term, &mut budget).ok()?;
    }
    if direct != collapsed {
        return None;
    }

    let numer = d * c;
    let factor1 = fmt_linear(d, b, "k");
    let factor2 = fmt_linear(d, b + d, "k");
    let ans = collapsed.to_string();
    let steps = format!(
        "Partial fraction split: {numer} / (({factor1})({factor2})) = {c}/({factor1}) - {c}/({factor2})\n\
         Write terms for k = {lo}..{hi}:\n\
         ({c}/{left_den} - {c}/{}) + ({c}/{} - {c}/{}) + ... + ({c}/{} - {c}/{right_den})\n\
         Intermediate terms cancel pairwise (telescoping sum), leaving:\n\
         {c}/{left_den} - {c}/{right_den} = {t_left} - {t_right} = {ans}",
        d * (lo + 1) + b,
        d * (lo + 1) + b,
        d * (lo + 2) + b,
        d * hi + b
    );

    Some(build_sample(
        id,
        "math",
        "comp_telescoping_sum",
        tier.clamp(3, 5),
        TraceStyle::DirectCoT,
        0,
        vec![String::from("competition"), String::from("telescoping"), String::from("partial_fractions")],
        format!("Evaluate the exact telescoping sum: sum_(k={lo})^{hi} {numer} / (({factor1}) * ({factor2}))."),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_comp_ineq_amgm_cs(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    if rng.chance(50) {
        // AM-GM: minimize a*x + b/x for x > 0 where a*b = m^2
        let a = rng.range_i64(1, 16);
        let k = rng.range_i64(1, 18);
        let b = a * k * k;
        let min_val = 2 * a * k;
        let x_eq = k;
        let expr_s = if a == 1 {
            format!("x + {b}/x")
        } else {
            format!("{a}*x + {b}/x")
        };
        let ans = format!("{min_val}");
        let steps = format!(
            "Apply AM-GM for x > 0: ({a}*x + {b}/x) / 2 >= sqrt(({a}*x) * ({b}/x)) = sqrt({}) = {}\n\
             Multiply by 2: {expr_s} >= {min_val}\n\
             Equality check: {a}*x = {b}/x => x^2 = {} => x = {x_eq} > 0, giving {} + {} = {min_val}",
            a * b,
            a * k,
            k * k,
            a * x_eq,
            b / x_eq
        );
        Some(build_sample(
            id,
            "math",
            "comp_ineq_amgm_cs",
            tier.clamp(3, 5),
            TraceStyle::ProofAndRefutation,
            0,
            vec![String::from("competition"), String::from("am_gm"), String::from("inequality")],
            format!("For real x > 0, find the exact minimum value of f(x) = {expr_s}."),
            steps,
            ans,
            rng,
        ))
    } else {
        // Cauchy-Schwarz: maximize a*x + b*y subject to x^2 + y^2 = R^2 using Pythagorean triples
        const TRIPLES: [(i64, i64, i64); 6] = [
            (3, 4, 5),
            (5, 12, 13),
            (8, 15, 17),
            (7, 24, 25),
            (20, 21, 29),
            (9, 40, 41),
        ];
        let (p0, q0, r0) = *rng.choose(&TRIPLES);
        let scale_ab = rng.range_i64(1, 4);
        let a = p0 * scale_ab;
        let b = q0 * scale_ab;
        let norm_ab = r0 * scale_ab;
        let rad = rng.range_i64(2, 15);
        let r2 = rad * rad;
        let max_val = norm_ab * rad;

        // Verify equality point (x*, y*) = (a*rad/norm_ab, b*rad/norm_ab) satisfies both
        let x_eq = ExactRat::new(ExactInt::from_i64(a * rad), ExactInt::from_i64(norm_ab), &mut budget).ok()?;
        let y_eq = ExactRat::new(ExactInt::from_i64(b * rad), ExactInt::from_i64(norm_ab), &mut budget).ok()?;
        let check_norm = x_eq
            .mul(&x_eq, &mut budget)
            .ok()?
            .add(&y_eq.mul(&y_eq, &mut budget).ok()?, &mut budget)
            .ok()?;
        if check_norm != ExactRat::from_i64(r2) {
            return None;
        }

        let ans = max_val.to_string();
        let steps = format!(
            "Apply Cauchy-Schwarz inequality: ({a}*x + {b}*y)^2 <= ({a}^2 + {b}^2)*(x^2 + y^2)\n\
             Compute {a}^2 + {b}^2 = {} + {} = {} = {norm_ab}^2\n\
             Thus ({a}*x + {b}*y)^2 <= {norm_ab}^2 * {r2} = {max_val}^2 => {a}*x + {b}*y <= {max_val}\n\
             Equality achieved at (x, y) = ({x_eq}, {y_eq}) on x^2 + y^2 = {r2}",
            a * a,
            b * b,
            norm_ab * norm_ab
        );
        Some(build_sample(
            id,
            "math",
            "comp_ineq_amgm_cs",
            tier.clamp(4, 5),
            TraceStyle::ProofAndRefutation,
            1,
            vec![String::from("competition"), String::from("cauchy_schwarz"), String::from("inequality")],
            format!("Given real x, y satisfying x^2 + y^2 = {r2}, find the maximum value of {a}*x + {b}*y."),
            steps,
            ans,
            rng,
        ))
    }
}

pub fn gen_comp_mod_chain(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let m = rng.range_i64(7, 97);
    let base_raw = rng.range_i64(2, 60);
    if base_raw % m == 0 {
        return None;
    }
    let exp = rng.range_i64(17, 999);
    let b_int = ExactInt::from_i64(base_raw);
    let e_int = ExactInt::from_i64(exp);
    let m_int = ExactInt::from_i64(m);
    let exact = mod_pow(&b_int, &e_int, &m_int, &mut budget).ok()?;

    // Trace binary exponentiation steps explicitly
    let mut trace_lines = Vec::new();
    let mut cur = mod_euclid(&b_int, &m_int, &mut budget).ok()?.to_string().parse::<i64>().ok()?;
    let mut res = 1_i64;
    let mut e_rem = exp;
    let mut pow_idx = 1_u32;
    trace_lines.push(format!("Reduce base: {base_raw} ≡ {cur} (mod {m}), binary exponent {exp} = {exp:#b}"));
    while e_rem > 0 {
        if e_rem & 1 == 1 {
            let next_res = (res * cur) % m;
            trace_lines.push(format!("  bit {pow_idx} is 1: res <- ({res} * {cur}) mod {m} = {next_res}"));
            res = next_res;
        }
        e_rem >>= 1;
        if e_rem > 0 {
            let next_cur = (cur * cur) % m;
            trace_lines.push(format!("  square: {cur}^2 mod {m} = {next_cur}"));
            cur = next_cur;
            pow_idx *= 2;
        }
    }
    if ExactInt::from_i64(res) != exact {
        return None;
    }

    let ans = exact.to_string();
    Some(build_sample(
        id,
        "math",
        "comp_mod_chain",
        tier.clamp(3, 5),
        TraceStyle::DirectCoT,
        0,
        vec![String::from("competition"), String::from("mod_pow"), String::from("number_theory")],
        format!("Compute the exact remainder when {base_raw}^{exp} is divided by {m}."),
        trace_lines.join("\n"),
        ans,
        rng,
    ))
}

pub fn gen_comp_deg4_sys2_ode2(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();

    match rng.next_u64() % 4 {
        0 => {
            // Degree-4 complex & real equation: (v - r1)*(v - r2)*(v^2 + alpha^2) = 0
            let v = pick_var(rng);
            let sym = arena.intern_sym(v);
            let r1 = rng.range_i64(-8, 8);
            let mut r2 = rng.range_i64(-8, 8);
            if r2 == r1 {
                r2 += 2;
            }
            let alpha = rng.range_i64(1, 7);
            let q_s = fmt_quad(1, -(r1 + r2), r1 * r2, v);
            let f1_s = fmt_shift(v, r1);
            let f2_s = fmt_shift(v, r2);
            let a2 = alpha * alpha;

            // Build expanded degree-4 polynomial string carefully via qedx_parse
            let factored = format!("({f1_s})*({f2_s})*({v}^2 + {a2})");
            let parsed_f = parse_expr(&factored, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let expanded_id = qedx_core::expand_expr(&mut arena, parsed_f, &mut budget).ok()?;
            let poly_s = format_expr(&arena, expanded_id, FormatKind::Plain);
            let eq_s = format!("{poly_s} = 0");
            let zero = arena.int(0, &mut budget).ok()?;
            let res = solve_equation_complex(
                &mut arena,
                expanded_id,
                zero,
                sym,
                QuadMethod::QuadraticFormula,
                &mut budget,
            )
            .ok()?;
            let EquationSolution::Roots(roots) = res.solution else {
                return None;
            };
            let ans = roots
                .iter()
                .map(|&r| format_expr(&arena, r, FormatKind::Plain))
                .collect::<Vec<_>>()
                .join(", ");
            let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
            let (style, steps) = if use_tir {
                (TraceStyle::Tir, format!("<c>solve_complex({eq_s}, {v})</c><r>{v} in {{{ans}}}</r>"))
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Factor polynomial over Q: {poly_s} = ({f1_s})({f2_s})({v}^2 + {a2}) = ({q_s})({v}^2 + {a2})\n\
                         Real roots: {v} = {r1}, {r2}\n\
                         Imaginary roots from {v}^2 + {a2} = 0: {v} = -{alpha}*i, {alpha}*i\n\
                         All 4 roots in C: {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "comp_deg4_sys2_ode2",
                tier.max(4),
                style,
                0,
                vec![String::from("competition"), String::from("deg4"), String::from("complex_roots")],
                format!("Find all real and complex roots in C of {eq_s}."),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // 2x2 nonlinear system: x + y = S, x*y = P (guaranteed distinct/integer roots)
            let mut x_true = rng.range_i64(-15, 15);
            let mut y_true = rng.range_i64(-15, 15);
            if x_true == 0 && y_true == 0 {
                x_true = 3;
                y_true = 5;
            }
            if x_true == y_true {
                y_true += 2;
            }
            let sum = x_true + y_true;
            let prod = x_true * y_true;
            let e1_s = format!("x + y = {sum}");
            let e2_s = format!("x*y = {prod}");
            let e1 = parse_expr(&e1_s, ParseMode::Strict, &mut arena, &mut budget).ok()?;
            let e2 = parse_expr(&e2_s, ParseMode::Strict, &mut arena, &mut budget).ok()?;
            let sx = arena.intern_sym("x");
            let sy = arena.intern_sym("y");
            let pairs = solve_system_2x2(&mut arena, e1, e2, sx, sy, &mut budget).ok()?;
            if pairs.is_empty() {
                return None;
            }
            let ans = pairs
                .iter()
                .map(|&(px, py)| {
                    format!(
                        "({}, {})",
                        format_expr(&arena, px, FormatKind::Plain),
                        format_expr(&arena, py, FormatKind::Plain)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            let (x_lo, x_hi) = if x_true < y_true { (x_true, y_true) } else { (y_true, x_true) };
            let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
            let (style, steps) = if use_tir {
                (TraceStyle::Tir, format!("<c>sys2({e1_s}, {e2_s}, x, y)</c><r>{ans}</r>"))
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Isolate y = {sum} - x from first equation and substitute into x*y = {prod}:\n\
                         x*({sum} - x) = {prod} => x^2 - ({sum})*x + ({prod}) = 0\n\
                         Factor: (x - ({x_lo}))(x - ({x_hi})) = 0 => x = {x_lo}, {x_hi}\n\
                         Back-substitute y = {sum} - x -> {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "comp_deg4_sys2_ode2",
                tier.max(3),
                style,
                1,
                vec![String::from("competition"), String::from("sys2"), String::from("nonlinear")],
                format!("Solve the nonlinear system for all real pairs (x, y): {e1_s} and {e2_s}."),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            // 2nd-order constant-coefficient ODE IVP: y'' + b*y' + c*y = k with distinct integer roots r1, r2
            let r1 = rng.range_i64(-6, 5);
            let mut r2 = rng.range_i64(-6, 5);
            if r2 == r1 {
                r2 += 1;
            }
            if r1 == 0 || r2 == 0 {
                return None;
            }
            let b = -(r1 + r2);
            let c = r1 * r2;
            let y0 = rng.range_i64(-6, 6);
            let dy0 = rng.range_i64(-8, 8);
            let k_mult = rng.range_i64(-4, 4);
            let k = k_mult * c;
            let t_sym = arena.intern_sym("t");
            let forcing = if k == 0 {
                OdeForcing::Zero
            } else {
                OdeForcing::Constant(ExactRat::from_i64(k))
            };
            let sol = solve_ode2_const_coeff(
                &mut arena,
                &ExactRat::one(),
                &ExactRat::from_i64(b),
                &ExactRat::from_i64(c),
                &ExactRat::from_i64(y0),
                &ExactRat::from_i64(dy0),
                t_sym,
                &forcing,
                &mut budget,
            )
            .ok()?;
            let ans = format_expr(&arena, sol.y_expr, FormatKind::Plain);
            let rhs_str = k.to_string();
            let ode_lhs = fmt_quad(1, b, c, "r");
            let use_tir = should_emit_tir(trace_mode, 25, rng);
            let (style, steps) = if use_tir {
                (TraceStyle::Tir, format!("<c>ode2(1, {b}, {c}, {y0}, {dy0}, {k})</c><r>{ans}</r>"))
            } else {
                (TraceStyle::DirectCoT, format!("Characteristic polynomial: {ode_lhs} = 0\n{}", sol.steps.join("\n")))
            };
            let y_part = if b == 0 {
                format!("y'' + ({c})*y")
            } else if b > 0 {
                format!("y'' + {b}*y' + ({c})*y")
            } else {
                format!("y'' - {}*y' + ({c})*y", -b)
            };
            Some(build_sample(
                id,
                "math",
                "comp_deg4_sys2_ode2",
                tier.max(4),
                style,
                2,
                vec![String::from("competition"), String::from("ode2"), String::from("calculus")],
                format!("Solve the initial value problem: {y_part} = {rhs_str}, y(0) = {y0}, y'(0) = {dy0}."),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Multivariate gradient: grad(a*x^p*y^q + b*x*y^2 + c*y)
            let a = rng.range_i64(2, 9);
            let b = rng.range_i64(-8, 8);
            let c = rng.range_i64(-10, 10);
            let p = rng.range_i64(2, 4);
            let q = rng.range_i64(1, 3);
            let f_s = format!("{a}*x^{p}*y^{q} + ({b})*x*y^2 + ({c})*y");
            let f_id = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let sx = arena.intern_sym("x");
            let sy = arena.intern_sym("y");
            let g = gradient(&mut arena, f_id, &[sx, sy], &mut budget).ok()?;
            let gx = format_expr(&arena, g[0], FormatKind::Plain);
            let gy = format_expr(&arena, g[1], FormatKind::Plain);
            if !is_equiv_str(&gx, &format!("{}*x^{}*y^{q} + ({b})*y^2", a * p, p - 1), &mut budget).equivalent {
                return None;
            }
            let ans = format!("[{gx}, {gy}]");
            let use_tir = should_emit_tir(trace_mode, 25, rng);
            let (style, steps) = if use_tir {
                (TraceStyle::Tir, format!("<c>grad({f_s}, x, y)</c><r>{ans}</r>"))
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Partial derivative wrt x (hold y fixed): ∂f/∂x = {gx}\n\
                         Partial derivative wrt y (hold x fixed): ∂f/∂y = {gy}\n\
                         Gradient vector: ∇f(x, y) = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "comp_deg4_sys2_ode2",
                tier.clamp(3, 4),
                style,
                3,
                vec![String::from("competition"), String::from("grad"), String::from("multivariate")],
                format!("Compute the gradient vector ∇f(x, y) for f(x, y) = {f_s}."),
                steps,
                ans,
                rng,
            ))
        }
    }
}
