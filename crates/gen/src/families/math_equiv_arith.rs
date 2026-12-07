use qedx_core::{
    Budget, ExactInt, ExactRat, ExprArena, Verbosity, expand_expr, extended_gcd, prime_factorize,
    simplify_identities, verify_graph,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::is_equiv_str;

use crate::config::{DifficultyVec, SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{
    build_sample, fmt_exact_decimal, fmt_linear, fmt_quad, pick_var, should_emit_tir,
};
use crate::rng::SplitMix64;

pub fn gen_math_equiv_arith(
    id: u64,
    tier: u8,
    _diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match rng.next_u64() % 7 {
        0 => gen_equiv_frac_decimal(id, tier, trace_mode, rng),
        1 => gen_prime_cancel_ratio(id, tier, rng),
        2 => gen_distributive_mental(id, tier, rng),
        3 => gen_radical_exponent_norm(id, tier, rng),
        4 => gen_algebraic_equiv_judge(id, tier, trace_mode, rng),
        5 => gen_stepgraph_simplify(id, tier, rng),
        _ => gen_exact_frac_chain(id, tier, rng),
    }
}

pub fn gen_equiv_frac_decimal(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    const TERM_DENOMS: [i64; 14] = [2, 4, 5, 8, 10, 16, 20, 25, 40, 50, 80, 100, 125, 200];

    let q_raw = *rng.choose(&TERM_DENOMS);
    let p_raw = rng.range_i64(1, (q_raw * 2 - 1).max(3));
    let rat = ExactRat::new(ExactInt::from_i64(p_raw), ExactInt::from_i64(q_raw), &mut budget).ok()?;
    let reduced_s = rat.to_string();
    let (p_str, q_str) = reduced_s.split_once('/').unwrap_or((&reduced_s, "1"));
    let p = p_str.parse::<i64>().ok()?;
    let q = q_str.parse::<i64>().ok()?;
    if q == 1 {
        return None;
    }
    let dec = fmt_exact_decimal(p, q)?;

    let tpl = (rng.next_u64() % 4) as u16;
    match tpl {
        0 => {
            let mult = rng.range_i64(2, if tier >= 3 { 45 } else { 20 });
            let num = p * mult;
            let den = q * mult;
            let pct = fmt_exact_decimal(p * 100, q).unwrap_or_else(|| format!("{dec}*100%"));
            let ans = format!("{p}/{q} = {dec}");
            if !is_equiv_str(&format!("{num}/{den}"), &format!("{p}/{q}"), &mut budget).equivalent
                || !is_equiv_str(&format!("{p}/{q}"), &dec, &mut budget).equivalent
            {
                return None;
            }
            let prompt = match rng.next_u64() % 3 {
                0 => format!("Simplify {num}/{den} to lowest terms and express its exact decimal value."),
                1 => format!("Show the reduced fraction and decimal form equivalent to {num}/{den}."),
                _ => format!("Reduce {num}/{den} using GCD and convert to a terminating decimal."),
            };
            let steps = format!(
                "gcd({num}, {den}) = {mult}\n\
                 {num}/{den} = ({num} / {mult}) / ({den} / {mult}) = {p}/{q}\n\
                 {p}/{q} = {dec} = {pct}%"
            );
            Some(build_sample(
                id,
                "math",
                "equiv_frac_decimal",
                tier.min(2),
                TraceStyle::DirectCoT,
                0,
                vec![String::from("equiv"), String::from("simplify"), String::from("fraction")],
                prompt,
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            let digits = dec.split_once('.').map_or(1, |(_, d)| d.len()) as u32;
            let scale = 10_i64.pow(digits);
            let raw_num = p * (scale / q);
            let g = scale / q;
            if !is_equiv_str(&dec, &format!("{p}/{q}"), &mut budget).equivalent {
                return None;
            }
            let ans = format!("{p}/{q}");
            let steps = format!(
                "{dec} = {raw_num}/{scale}\n\
                 gcd({raw_num}, {scale}) = {g}\n\
                 ({raw_num} / {g}) / ({scale} / {g}) = {p}/{q}"
            );
            Some(build_sample(
                id,
                "math",
                "equiv_frac_decimal",
                1,
                TraceStyle::DirectCoT,
                1,
                vec![String::from("equiv"), String::from("fraction")],
                format!("Convert the decimal {dec} to an exact fraction in lowest terms."),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            let k1 = rng.range_i64(2, 24);
            let mut k2 = rng.range_i64(2, 24);
            if k1 == k2 {
                k2 += 1;
            }
            let n1 = p * k1;
            let d1 = q * k1;
            let n2 = p * k2;
            let d2 = q * k2;
            let ans = format!("{n1}, {d2}");
            let steps = format!(
                "{p}/{q} = {dec}\n\
                 Scale by {d1}/{q} = {k1}: numerator = {p} * {k1} = {n1}\n\
                 Scale by {n2}/{p} = {k2}: denominator = {q} * {k2} = {d2}\n\
                 Check: {n1}/{d1} = {n2}/{d2} = {p}/{q} = {dec}"
            );
            Some(build_sample(
                id,
                "math",
                "equiv_frac_decimal",
                1,
                TraceStyle::DirectCoT,
                2,
                vec![String::from("equiv"), String::from("proportion")],
                format!("Fill in the integers A and B so that {p}/{q} = A/{d1} = {n2}/B."),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            let d1 = rng.range_i64(3, 35);
            let d2 = rng.range_i64(3, 35);
            let n1 = rng.range_i64(1, d1 - 1);
            let mut n2 = rng.range_i64(1, d2 - 1);
            if n1 * d2 == n2 * d1 {
                n2 = (n2 % (d2 - 1)) + 1;
            }
            let r1 = ExactRat::new(ExactInt::from_i64(n1), ExactInt::from_i64(d1), &mut budget).ok()?;
            let r2 = ExactRat::new(ExactInt::from_i64(n2), ExactInt::from_i64(d2), &mut budget).ok()?;
            let lhs_cross = n1 * d2;
            let rhs_cross = n2 * d1;
            let (sym, ans) = if lhs_cross > rhs_cross {
                (">", format!("{n1}/{d1} > {n2}/{d2}"))
            } else if lhs_cross < rhs_cross {
                ("<", format!("{n1}/{d1} < {n2}/{d2}"))
            } else {
                ("=", format!("{n1}/{d1} = {n2}/{d2}"))
            };
            let use_tir = should_emit_tir(trace_mode, 25, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!(
                        "<c>eval({n1}/{d1} - {n2}/{d2})</c><r>{}</r>\nCross-multiply: {n1}*{d2} = {lhs_cross} {sym} {n2}*{d1} = {rhs_cross}",
                        r1.sub(&r2, &mut budget).ok()?
                    ),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Common denominator {d1}*{d2} = {}\n\
                         {n1}/{d1} = {lhs_cross}/{}, {n2}/{d2} = {rhs_cross}/{}\n\
                         Since {lhs_cross} {sym} {rhs_cross}, {n1}/{d1} {sym} {n2}/{d2}",
                        d1 * d2,
                        d1 * d2,
                        d1 * d2
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "equiv_frac_decimal",
                tier.min(2),
                style,
                3,
                vec![String::from("equiv"), String::from("comparison")],
                format!("Determine whether {n1}/{d1} is less than, greater than, or equal to {n2}/{d2}."),
                steps,
                ans,
                rng,
            ))
        }
    }
}

pub fn gen_prime_cancel_ratio(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let a = rng.range_i64(4, 60) * rng.range_i64(2, 9);
    let b = rng.range_i64(5, 55) * rng.range_i64(2, 9);
    let c = rng.range_i64(3, 50) * rng.range_i64(2, 9);
    let d = rng.range_i64(4, 52) * rng.range_i64(2, 9);

    let num_prod = ExactInt::from_i64(a * b);
    let den_prod = ExactInt::from_i64(c * d);
    let ratio = ExactRat::new(num_prod.clone(), den_prod.clone(), &mut budget).ok()?;
    let eg = extended_gcd(&num_prod, &den_prod, &mut budget).ok()?;
    let fa = prime_factorize(&ExactInt::from_i64(a), &mut budget).ok()?;
    let fb = prime_factorize(&ExactInt::from_i64(b), &mut budget).ok()?;
    let fc = prime_factorize(&ExactInt::from_i64(c), &mut budget).ok()?;
    let fd = prime_factorize(&ExactInt::from_i64(d), &mut budget).ok()?;

    let fmt_fac = |v: &[(ExactInt, u32)]| -> String {
        v.iter()
            .map(|(p, e)| if *e == 1 { p.to_string() } else { format!("{p}^{e}") })
            .collect::<Vec<_>>()
            .join("*")
    };

    let ans = ratio.to_string();
    let steps = format!(
        "Factor numerator: {a} = {}, {b} = {}\n\
         Factor denominator: {c} = {}, {d} = {}\n\
         Product ratio = {num_prod}/{den_prod}, gcd = {}\n\
         Cancel common prime factors -> {ans}",
        fmt_fac(&fa),
        fmt_fac(&fb),
        fmt_fac(&fc),
        fmt_fac(&fd),
        eg.g
    );

    Some(build_sample(
        id,
        "math",
        "prime_cancel_ratio",
        tier.clamp(2, 4),
        TraceStyle::DirectCoT,
        (rng.next_u64() % 2) as u16,
        vec![String::from("prime_cancel"), String::from("simplify"), String::from("gcd")],
        format!("Simplify ({a} * {b}) / ({c} * {d}) by factoring and canceling common prime factors."),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_distributive_mental(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    if rng.chance(50) {
        let k = rng.range_i64(11, 350);
        let a = rng.range_i64(12, 240);
        let target_sum = 10 * rng.range_i64(5, 40);
        let b = target_sum - a;
        let prod = k * target_sum;
        let expr = if b >= 0 {
            format!("{k}*{a} + {k}*{b}")
        } else {
            format!("{k}*{a} - {k}*{}", -b)
        };
        let mut budget = Budget::default_native();
        if !is_equiv_str(&expr, &prod.to_string(), &mut budget).equivalent {
            return None;
        }
        let sign_term = if b >= 0 {
            format!("{a} + {b}")
        } else {
            format!("{a} - {}", -b)
        };
        let steps = format!(
            "Factor common multiplier {k}: {k} * ({sign_term})\n\
             {k} * {target_sum} = {prod}"
        );
        Some(build_sample(
            id,
            "math",
            "distributive_mental",
            tier.min(2),
            TraceStyle::DirectCoT,
            0,
            vec![String::from("factoring"), String::from("distributive"), String::from("simplify")],
            format!("Compute {expr} cleanly by factoring out common terms."),
            steps,
            prod.to_string(),
            rng,
        ))
    } else {
        let a = rng.range_i64(25, 450);
        let delta = rng.range_i64(2, 35);
        let b = a - delta;
        let sum = a + b;
        let val = delta * sum;
        let mut budget = Budget::default_native();
        if !is_equiv_str(&format!("{a}^2 - {b}^2"), &val.to_string(), &mut budget).equivalent {
            return None;
        }
        let steps = format!(
            "Use difference of squares: a^2 - b^2 = (a - b)(a + b)\n\
             ({a} - {b}) * ({a} + {b}) = {delta} * {sum} = {val}"
        );
        Some(build_sample(
            id,
            "math",
            "distributive_mental",
            2,
            TraceStyle::DirectCoT,
            1,
            vec![String::from("factoring"), String::from("difference_of_squares")],
            format!("Evaluate {a}^2 - {b}^2 by factoring."),
            steps,
            val.to_string(),
            rng,
        ))
    }
}

pub fn gen_radical_exponent_norm(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    if rng.chance(55) {
        let sq = rng.range_i64(2, 120);
        let sf = *rng.choose(&[
            2i64, 3, 5, 6, 7, 10, 11, 13, 14, 15, 17, 19, 21, 22, 23, 26, 29, 30, 31, 33, 34, 35,
            37, 38, 39,
        ]);
        let outer_c = rng.range_i64(1, 12);
        let rad = sq * sq * sf;
        let ans = format!("{}*sqrt({sf})", outer_c * sq);
        let prompt_expr = if outer_c == 1 {
            format!("sqrt({rad})")
        } else {
            format!("{outer_c}*sqrt({rad})")
        };
        if !is_equiv_str(&prompt_expr, &ans, &mut budget).equivalent {
            return None;
        }
        let steps = if outer_c == 1 {
            format!(
                "Factor largest square out of {rad}: {rad} = {} * {sf} = {sq}^2 * {sf}\n\
                 sqrt({rad}) = sqrt({sq}^2) * sqrt({sf}) = {ans}",
                sq * sq
            )
        } else {
            format!(
                "Factor largest square out of {rad}: {rad} = {} * {sf} = {sq}^2 * {sf}\n\
                 {outer_c}*sqrt({rad}) = {outer_c} * {sq}*sqrt({sf}) = {ans}",
                sq * sq
            )
        };
        Some(build_sample(
            id,
            "math",
            "radical_exponent_norm",
            tier.min(3),
            TraceStyle::DirectCoT,
            if outer_c == 1 { 0 } else { 2 },
            vec![String::from("radical"), String::from("simplify")],
            format!("Simplify {prompt_expr} to canonical radical form."),
            steps,
            ans,
            rng,
        ))
    } else {
        let base = rng.range_i64(2, 18);
        let root_idx = rng.range_i64(2, 5);
        let outer_pow = rng.range_i64(1, 7);
        let rad_base = base.checked_pow(root_idx as u32)?;
        let ans = base.checked_pow(outer_pow as u32)?;
        let expr = format!("{rad_base}^({outer_pow}/{root_idx})");
        if !is_equiv_str(&expr, &ans.to_string(), &mut budget).equivalent {
            return None;
        }
        let steps = format!(
            "Rewrite base as power: {rad_base} = {base}^{root_idx}\n\
             ({base}^{root_idx})^({outer_pow}/{root_idx}) = {base}^{outer_pow} = {ans}"
        );
        Some(build_sample(
            id,
            "math",
            "radical_exponent_norm",
            2,
            TraceStyle::DirectCoT,
            1,
            vec![String::from("exponent"), String::from("simplify")],
            format!("Evaluate exactly: {expr}"),
            steps,
            ans.to_string(),
            rng,
        ))
    }
}

pub fn gen_algebraic_equiv_judge(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let a = rng.range_i64(2, 25);
    let b = rng.range_i64(2, 25);
    let tpl = (rng.next_u64() % 5) as u16;

    match tpl {
        0 => {
            let lin = fmt_linear(a, b, v);
            let lhs = format!("({lin})^2");
            let rhs = fmt_quad(a * a, 2 * a * b, b * b, v);
            if !is_equiv_str(&lhs, &rhs, &mut budget).equivalent {
                return None;
            }
            let use_tir = should_emit_tir(trace_mode, 25, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>equiv({lhs}, {rhs})</c><r>true</r>\nExpand binomial: ({a}*{v})^2 + 2*({a}*{v})*{b} + {b}^2 = {rhs}"),
                )
            } else {
                (
                    TraceStyle::ProofAndRefutation,
                    format!("Expand LHS: ({lin})({lin}) = {rhs}, matching RHS identically."),
                )
            };
            Some(build_sample(
                id,
                "math",
                "algebraic_equiv_judge",
                tier.min(3),
                style,
                0,
                vec![String::from("equiv"), String::from("expansion")],
                format!("Are {lhs} and {rhs} algebraically equivalent for all real {v}?"),
                steps,
                String::from("Equivalent"),
                rng,
            ))
        }
        1 => {
            let lhs = format!("({v} + {a})^2");
            let rhs = format!("{v}^2 + {}", a * a);
            if is_equiv_str(&lhs, &rhs, &mut budget).equivalent {
                return None;
            }
            let test_x = rng.range_i64(1, 5);
            let lv = (test_x + a) * (test_x + a);
            let rv = test_x * test_x + a * a;
            let expanded = fmt_quad(1, 2 * a, a * a, v);
            let steps = format!(
                "Expand LHS: ({v} + {a})^2 = {expanded} != {rhs} (missing cross term {}*{v}).\n\
                 Counterexample at {v} = {test_x}: LHS = {lv}, RHS = {rv}.",
                2 * a
            );
            Some(build_sample(
                id,
                "math",
                "algebraic_equiv_judge",
                2,
                TraceStyle::ProofAndRefutation,
                1,
                vec![String::from("equiv"), String::from("counterexample")],
                format!("Determine whether {lhs} = {rhs} is an algebraic identity for all real {v}."),
                steps,
                format!("Not equivalent (counterexample: {v} = {test_x})"),
                rng,
            ))
        }
        2 => {
            let lhs = format!("({v}^2 - {})/({v} - {a})", a * a);
            let rhs = format!("{v} + {a}");
            if is_equiv_str(&lhs, &rhs, &mut budget).equivalent {
                return None;
            }
            let steps = format!(
                "Factor numerator: ({v} - {a})({v} + {a}) / ({v} - {a}) = {v} + {a} for {v} != {a}.\n\
                 However, at {v} = {a} the LHS has 0/0 (removable singularity), whereas RHS = {}.",
                2 * a
            );
            Some(build_sample(
                id,
                "math",
                "algebraic_equiv_judge",
                3,
                TraceStyle::ProofAndRefutation,
                2,
                vec![String::from("equiv"), String::from("domain_trap"), String::from("factoring")],
                format!("Compare {lhs} and {rhs} over all real {v}, paying attention to domain restrictions."),
                steps,
                format!("Equal for {v} != {a}; undefined on LHS at {v} = {a}"),
                rng,
            ))
        }
        3 => {
            let test_x = rng.range_i64(1, 5);
            let lhs = format!("1/({v} + {a})");
            let rhs = format!("1/{v} + 1/{a}");
            if is_equiv_str(&lhs, &rhs, &mut budget).equivalent {
                return None;
            }
            let r_lhs = ExactRat::new(ExactInt::one(), ExactInt::from_i64(test_x + a), &mut budget).ok()?;
            let r_rhs = ExactRat::new(ExactInt::one(), ExactInt::from_i64(test_x), &mut budget)
                .ok()?
                .add(&ExactRat::new(ExactInt::one(), ExactInt::from_i64(a), &mut budget).ok()?, &mut budget)
                .ok()?;
            let steps = format!(
                "Addition does not split across denominators.\n\
                 Test {v} = {test_x}: LHS = {r_lhs}, while RHS = 1/{test_x} + 1/{a} = {r_rhs} != {r_lhs}."
            );
            Some(build_sample(
                id,
                "math",
                "algebraic_equiv_judge",
                2,
                TraceStyle::ProofAndRefutation,
                3,
                vec![String::from("equiv"), String::from("counterexample")],
                format!("Is {lhs} equivalent to {rhs} for nonzero real values?"),
                steps,
                format!("Not equivalent (counterexample: {v} = {test_x})"),
                rng,
            ))
        }
        _ => {
            let d1 = rng.range_i64(2, 16);
            let d2 = rng.range_i64(2, 16);
            let n1 = rng.range_i64(1, d1 + 6);
            let n2 = rng.range_i64(1, d2 + 6);
            let r1 = ExactRat::new(ExactInt::from_i64(n1), ExactInt::from_i64(d1), &mut budget).ok()?;
            let r2 = ExactRat::new(ExactInt::from_i64(n2), ExactInt::from_i64(d2), &mut budget).ok()?;
            let sum = r1.add(&r2, &mut budget).ok()?;
            let lhs = format!("{n1}/{d1}*{v} + {n2}/{d2}*{v}");
            let rhs = format!("({sum})*{v}");
            if !is_equiv_str(&lhs, &rhs, &mut budget).equivalent {
                return None;
            }
            let steps = format!(
                "Combine like coefficients: {n1}/{d1} + {n2}/{d2} = {sum}\n\
                 Both expressions simplify identically to {rhs}."
            );
            Some(build_sample(
                id,
                "math",
                "algebraic_equiv_judge",
                1,
                TraceStyle::ProofAndRefutation,
                4,
                vec![String::from("equiv"), String::from("fraction")],
                format!("Verify whether {lhs} simplifies to {rhs}."),
                steps,
                String::from("Equivalent"),
                rng,
            ))
        }
    }
}

pub fn gen_stepgraph_simplify(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let v = pick_var(rng);
    let a = rng.range_i64(2, 35);
    let b = rng.range_i64(2, 35);
    let c = rng.range_i64(1, 25);

    let tpl = (rng.next_u64() % 4) as u16;
    let c_term = fmt_linear(c, 0, v);
    let expr_s = match tpl {
        0 => format!("{a}/{v} + {b}/{v} - {c}/{v}"),
        1 => format!("{a}*({v} + {b}) - {c_term} + 0"),
        2 => format!("({v}^{c} * {v}^{a}) / {v}^{}", c + rng.range_i64(1, a - 1)),
        _ => format!("sin({a}*{v})^2 + cos({a}*{v})^2 + ln(e^{b})"),
    };
    let root = parse_expr(&expr_s, ParseMode::Strict, &mut arena, &mut budget).ok()?;
    let graph = simplify_identities(&mut arena, root, &mut budget).ok()?;
    verify_graph(&arena, &graph, &mut budget).ok()?;

    let mut lines: Vec<String> = Vec::new();
    for step in graph.steps_for_verbosity(Verbosity::Pedagogic) {
        let bp = format_expr(&arena, step.before, FormatKind::Plain);
        let ap = format_expr(&arena, step.after, FormatKind::Plain);
        if bp != ap {
            lines.push(format!("[{}] {} -> {}", step.rule_id.as_str(), bp, ap));
        }
    }
    let ans = if tpl == 1 {
        let _expanded = expand_expr(&mut arena, graph.final_expr, &mut budget).ok()?;
        let clean_ans = fmt_linear(a - c, a * b, v);
        if !is_equiv_str(&expr_s, &clean_ans, &mut budget).equivalent {
            return None;
        }
        let ab = a * b;
        lines.push(format!(
            "[Distribute] {a}*({v} + {b}) - {c_term} = {a}*{v} + {ab} - {c_term}"
        ));
        lines.push(format!(
            "[CollectLikeTerms] ({a} - {c})*{v} + {ab} = {clean_ans}"
        ));
        clean_ans
    } else {
        format_expr(&arena, graph.final_expr, FormatKind::Plain)
    };
    if lines.is_empty() {
        lines.push(format!("Canonical reduction yields {ans}"));
    }
    Some(build_sample(
        id,
        "math",
        "stepgraph_simplify",
        tier.clamp(1, 3),
        TraceStyle::DirectCoT,
        tpl,
        vec![String::from("simplify"), String::from("stepgraph")],
        format!("Simplify the expression completely: {expr_s}"),
        lines.join("\n"),
        ans,
        rng,
    ))
}

pub fn gen_exact_frac_chain(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let d1 = rng.range_i64(2, 20);
    let d2 = rng.range_i64(2, 20);
    let d3 = rng.range_i64(2, 18);
    let n1 = rng.range_i64(-35, 35);
    let n2 = rng.range_i64(1, 35);
    let n3 = rng.range_i64(1, 30);

    let r1 = ExactRat::new(ExactInt::from_i64(n1), ExactInt::from_i64(d1), &mut budget).ok()?;
    let r2 = ExactRat::new(ExactInt::from_i64(n2), ExactInt::from_i64(d2), &mut budget).ok()?;
    let r3 = ExactRat::new(ExactInt::from_i64(n3), ExactInt::from_i64(d3), &mut budget).ok()?;
    let mid = r1.add(&r2, &mut budget).ok()?;
    let total = mid.sub(&r3, &mut budget).ok()?;
    let ans = total.to_string();

    let steps = format!(
        "Combine first two fractions: {r1} + {r2} = {mid}\n\
         Subtract third fraction: {mid} - {r3} = {ans}"
    );
    Some(build_sample(
        id,
        "math",
        "exact_frac_chain",
        tier.min(2),
        TraceStyle::DirectCoT,
        0,
        vec![String::from("arithmetic"), String::from("fraction")],
        format!("Compute the exact reduced fraction: {n1}/{d1} + {n2}/{d2} - {n3}/{d3}"),
        steps,
        ans,
        rng,
    ))
}
