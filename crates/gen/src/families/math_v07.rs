use qedx_core::{
    Budget, CriticalPointKind, EquationSolution, ExactInt, ExactRat, ExprArena, LimitPoint,
    LimitValue, QuadMethod, binomial_prob, catalan, classify_critical_2d, combinations,
    hypergeometric_prob, limit, linear_regression, multinomial, permutations,
    simplify_identities, solve_equation, summarize,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_verify::{EquivMode, is_equiv_str_with_options};

use crate::config::{DifficultyVec, SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{
    build_sample, fmt_linear, fmt_quad, fmt_shift, format_poly_terms, pick_var, should_emit_tir,
};
use crate::rng::SplitMix64;

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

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
    match rng.next_u64() % 8 {
        0 => {
            if rng.chance(25) {
                let n = rng.range_i64(6, 35) as u32;
                let max_k = (n - 2).min(12);
                let k = rng.range_i64(2, i64::from(max_k)) as u32;
                let c_val = combinations(n, k, &mut budget).ok()?;
                let p_left = combinations(n - 1, k - 1, &mut budget).ok()?;
                let p_right = combinations(n - 1, k, &mut budget).ok()?;
                if p_left.add(&p_right, &mut budget).ok()? != c_val {
                    return None;
                }
                let ans = c_val.to_string();
                let use_tir = should_emit_tir(trace_mode, 25, rng);
                let (style, steps) = if use_tir {
                    (
                        TraceStyle::Tir,
                        format!("Evaluate binomial coefficient:\n<c>comb({n}, {k})</c><r>{ans}</r>"),
                    )
                } else {
                    (
                        TraceStyle::DirectCoT,
                        format!(
                            "Formula: C(n, k) = n! / (k!(n - k)!)\n\
                             Pascal cross-check: C({}, {}) + C({}, {k}) = {p_left} + {p_right} = {ans}",
                            n - 1,
                            k - 1,
                            n - 1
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
                    format!(
                        "A subset of {k} elements is selected without order from {n} distinct items. Compute C({n}, {k})."
                    ),
                    steps,
                    ans,
                    rng,
                ))
            } else {
                const GROUPS: [(&str, &str); 4] = [
                    ("engineers", "physicists"),
                    ("chemists", "biologists"),
                    ("servers", "routers"),
                    ("sensors", "actuators"),
                ];
                let (g1, g2) = GROUPS[(rng.next_u64() as usize) % GROUPS.len()];
                let n1 = rng.range_i64(4, 24) as u32;
                let n2 = rng.range_i64(4, 24) as u32;
                let k1 = rng.range_i64(1, i64::from((n1 - 1).min(6))) as u32;
                let k2 = rng.range_i64(1, i64::from((n2 - 1).min(6))) as u32;
                let c1 = combinations(n1, k1, &mut budget).ok()?;
                let c2 = combinations(n2, k2, &mut budget).ok()?;
                let total = c1.mul(&c2, &mut budget).ok()?;
                let ans = total.to_string();
                let use_tir = should_emit_tir(trace_mode, 25, rng);
                let (style, steps) = if use_tir {
                    (
                        TraceStyle::Tir,
                        format!("<c>comb({n1}, {k1}) * comb({n2}, {k2})</c><r>{ans}</r>"),
                    )
                } else {
                    (
                        TraceStyle::DirectCoT,
                        format!(
                            "Choose {k1} from {n1} {g1}: C({n1}, {k1}) = {c1}\n\
                             Choose {k2} from {n2} {g2}: C({n2}, {k2}) = {c2}\n\
                             By the multiplication principle: {c1} * {c2} = {ans}"
                        ),
                    )
                };
                Some(build_sample(
                    id,
                    "math",
                    "v07_combinatorics",
                    tier.clamp(2, 4),
                    style,
                    0,
                    vec![String::from("combinatorics"), String::from("binomial"), String::from("product_rule")],
                    format!(
                        "From {n1} {g1} and {n2} {g2}, how many distinct teams contain exactly {k1} {g1} and {k2} {g2}?"
                    ),
                    steps,
                    ans,
                    rng,
                ))
            }
        }
        1 => {
            if rng.chance(25) {
                let n = rng.range_i64(5, 25) as u32;
                let k = rng.range_i64(2, 7) as u32;
                let p_val = permutations(n, k, &mut budget).ok()?;
                let c_val = combinations(n, k, &mut budget).ok()?;
                let k_fac = qedx_core::factorial(k, &mut budget).ok()?;
                if c_val.mul(&k_fac, &mut budget).ok()? != p_val {
                    return None;
                }
                let ans = p_val.to_string();
                let use_tir = should_emit_tir(trace_mode, 25, rng);
                let (style, steps) = if use_tir {
                    (
                        TraceStyle::Tir,
                        format!("<c>perm({n}, {k})</c><r>{ans}</r>"),
                    )
                } else {
                    (
                        TraceStyle::DirectCoT,
                        format!(
                            "Ordered selection formula: P({n}, {k}) = C({n}, {k}) * {k}!\n\
                             Substitute: {c_val} * {k_fac} = {ans}"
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
                    format!(
                        "How many ordered {k}-tuples of distinct elements can be formed from a set of size {n}? Evaluate P({n}, {k})."
                    ),
                    steps,
                    ans,
                    rng,
                ))
            } else {
                let n1 = rng.range_i64(4, 18) as u32;
                let n2 = rng.range_i64(4, 18) as u32;
                let k1 = rng.range_i64(2, i64::from((n1 - 1).min(5))) as u32;
                let k2 = rng.range_i64(2, i64::from((n2 - 1).min(5))) as u32;
                let p1 = permutations(n1, k1, &mut budget).ok()?;
                let p2 = permutations(n2, k2, &mut budget).ok()?;
                let total = p1.mul(&p2, &mut budget).ok()?;
                let ans = total.to_string();
                let use_tir = should_emit_tir(trace_mode, 25, rng);
                let (style, steps) = if use_tir {
                    (
                        TraceStyle::Tir,
                        format!("<c>perm({n1}, {k1}) * perm({n2}, {k2})</c><r>{ans}</r>"),
                    )
                } else {
                    (
                        TraceStyle::DirectCoT,
                        format!(
                            "Stage 1 ordered slots: P({n1}, {k1}) = {p1}\n\
                             Stage 2 ordered slots: P({n2}, {k2}) = {p2}\n\
                             Total ordered codes: {p1} * {p2} = {ans}"
                        ),
                    )
                };
                Some(build_sample(
                    id,
                    "math",
                    "v07_combinatorics",
                    tier.clamp(2, 4),
                    style,
                    1,
                    vec![String::from("combinatorics"), String::from("permutations")],
                    format!(
                        "An access badge starts with {k1} distinct letters chosen from {n1} symbols followed by {k2} distinct digits chosen from {n2} tokens. How many ordered badges exist?"
                    ),
                    steps,
                    ans,
                    rng,
                ))
            }
        }
        2 => {
            // Multinomial coefficient for 3 or 4 labeled buckets
            let num_buckets = if rng.chance(50) { 3 } else { 4 };
            let mut ks = Vec::with_capacity(num_buckets);
            for i in 0..num_buckets {
                let hi = if i == 3 { 5 } else { 7 };
                ks.push(rng.range_i64(1, hi) as u32);
            }
            let total_n: u32 = ks.iter().sum();
            let mn = multinomial(&ks, &mut budget).ok()?;
            let ans = mn.to_string();
            let ks_str = ks.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
            let denom_str = ks.iter().map(|k| format!("{k}!")).collect::<Vec<_>>().join(" * ");
            let steps = format!(
                "Multinomial coefficient for partition ({ks_str}) summing to {total_n}:\n\
                 {total_n}! / ({denom_str}) = {ans}"
            );
            Some(build_sample(
                id,
                "math",
                "v07_combinatorics",
                tier.clamp(2, 4),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("combinatorics"), String::from("multinomial")],
                format!(
                    "In how many distinct ways can {total_n} identical slots be partitioned into {num_buckets} labeled groups of sizes ({ks_str})? Compute the multinomial coefficient."
                ),
                steps,
                ans,
                rng,
            ))
        }
        3 => {
            // Hypergeometric probability without replacement
            let pop = rng.range_i64(8, 40) as u32;
            let succ = rng.range_i64(3, i64::from(pop - 3)) as u32;
            let max_draws = (pop - 2).min(8);
            let draws = rng.range_i64(2, i64::from(max_draws)) as u32;
            let k_min = draws.saturating_sub(pop - succ);
            let k_max = succ.min(draws);
            if k_min > k_max {
                return None;
            }
            let k = rng.range_i64(i64::from(k_min), i64::from(k_max)) as u32;
            let prob = hypergeometric_prob(pop, succ, draws, k, &mut budget).ok()?;
            let c1 = combinations(succ, k, &mut budget).ok()?;
            let c2 = combinations(pop - succ, draws - k, &mut budget).ok()?;
            let den = combinations(pop, draws, &mut budget).ok()?;
            let ans = prob.to_string();
            let steps = format!(
                "Hypergeometric probability without replacement:\n\
                 P(X = {k}) = C({succ}, {k}) * C({}, {}) / C({pop}, {draws})\n\
                 Numerator = {c1} * {c2} = {}, Denominator = {den}\n\
                 Reduced exact fraction: {ans}",
                pop - succ,
                draws - k,
                c1.mul(&c2, &mut budget).ok()?
            );
            Some(build_sample(
                id,
                "math",
                "v07_combinatorics",
                tier.clamp(2, 4),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("combinatorics"), String::from("hypergeometric"), String::from("probability")],
                format!(
                    "A lot of {pop} components contains {succ} defective units. If {draws} units are sampled without replacement, find the exact probability of getting exactly {k} defective units."
                ),
                steps,
                ans,
                rng,
            ))
        }
        4 => {
            // Binomial probability over wide reduced rational p = a/d
            let n = rng.range_i64(3, 14) as u32;
            let k = rng.range_i64(1, i64::from(n - 1)) as u32;
            let d_raw = rng.range_i64(2, 15);
            let a_raw = rng.range_i64(1, d_raw - 1);
            let g = gcd_i64(a_raw, d_raw);
            let p_num = a_raw / g;
            let p_den = d_raw / g;
            let p_rat =
                ExactRat::new(ExactInt::from_i64(p_num), ExactInt::from_i64(p_den), &mut budget)
                    .ok()?;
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
                4,
                vec![String::from("combinatorics"), String::from("probability"), String::from("binomial")],
                format!(
                    "Let X ~ Binomial(n = {n}, p = {p_num}/{p_den}). Compute the exact rational probability P(X = {k})."
                ),
                steps,
                ans,
                rng,
            ))
        }
        5 => {
            if rng.chance(20) {
                let n = rng.range_i64(3, 16) as u32;
                let cat = catalan(n, &mut budget).ok()?;
                let c2n = combinations(2 * n, n, &mut budget).ok()?;
                let ans = cat.to_string();
                let use_tir = should_emit_tir(trace_mode, 25, rng);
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
                    5,
                    vec![String::from("combinatorics"), String::from("catalan")],
                    format!(
                        "Find the {n}-th Catalan number C_{n}, counting the number of valid balanced parenthesizations with {n} pairs of parentheses."
                    ),
                    steps,
                    ans,
                    rng,
                ))
            } else {
                let m = rng.range_i64(2, 12) as u32;
                let mut n = rng.range_i64(2, 12) as u32;
                if n == m {
                    n = if m < 12 { m + 1 } else { m - 1 };
                }
                let cm = catalan(m, &mut budget).ok()?;
                let cn = catalan(n, &mut budget).ok()?;
                let a = rng.range_i64(1, 12);
                let b = rng.range_i64(1, 12);
                let ax = cm.mul(&ExactInt::from_i64(a), &mut budget).ok()?;
                let bx = cn.mul(&ExactInt::from_i64(b), &mut budget).ok()?;
                let sum_val = ax.add(&bx, &mut budget).ok()?;
                let ans = sum_val.to_string();
                let use_tir = should_emit_tir(trace_mode, 25, rng);
                let (style, steps) = if use_tir {
                    (
                        TraceStyle::Tir,
                        format!("<c>{a}*catalan({m}) + {b}*catalan({n})</c><r>{ans}</r>"),
                    )
                } else {
                    (
                        TraceStyle::DirectCoT,
                        format!(
                            "Compute Catalan values: C_{m} = {cm}, C_{n} = {cn}\n\
                             Linear combination: {a} * {cm} + {b} * {cn} = {ax} + {bx} = {ans}"
                        ),
                    )
                };
                Some(build_sample(
                    id,
                    "math",
                    "v07_combinatorics",
                    tier.clamp(3, 5),
                    style,
                    5,
                    vec![String::from("combinatorics"), String::from("catalan")],
                    format!("Evaluate the exact integer expression {a} * C_{m} + {b} * C_{n}, where C_k denotes the k-th Catalan number."),
                    steps,
                    ans,
                    rng,
                ))
            }
        }
        6 => {
            // Stars-and-bars integer compositions with lower bounds
            let r = rng.range_i64(3, 6) as usize;
            let lbs: Vec<i64> = (0..r).map(|_| rng.range_i64(0, 5)).collect();
            let lb_sum: i64 = lbs.iter().sum();
            let n_rem = rng.range_i64(2, 26) as u32;
            let total_s = lb_sum + i64::from(n_rem);
            let ways = combinations(n_rem + (r as u32) - 1, (r as u32) - 1, &mut budget).ok()?;
            let ans = ways.to_string();

            let vars_lhs = (1..=r).map(|i| format!("x_{i}")).collect::<Vec<_>>().join(" + ");
            let conds = (1..=r)
                .map(|i| format!("x_{i} >= {}", lbs[i - 1]))
                .collect::<Vec<_>>()
                .join(", ");
            let steps = format!(
                "Shift variables by setting y_i = x_i - lb_i >= 0.\n\
                 Remaining sum: S' = {total_s} - ({lb_sum}) = {n_rem}\n\
                 Stars-and-bars count for {r} non-negative variables summing to {n_rem}:\n\
                 C({n_rem} + {r} - 1, {r} - 1) = C({}, {}) = {ans}",
                i64::from(n_rem) + (r as i64) - 1,
                r - 1
            );
            Some(build_sample(
                id,
                "math",
                "v07_combinatorics",
                tier.clamp(2, 4),
                TraceStyle::DirectCoT,
                6,
                vec![String::from("combinatorics"), String::from("stars_and_bars")],
                format!(
                    "How many integer solutions satisfy {vars_lhs} = {total_s} subject to {conds}?"
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Finite quadratic/linear series sum verified directly + via Faulhaber formulas
            let lo = rng.range_i64(1, 15);
            let hi = lo + rng.range_i64(3, 40);
            let a = rng.range_i64(1, 9);
            let b = rng.range_i64(-12, 12);
            let c = rng.range_i64(-15, 15);
            let term_expr = fmt_quad(a, b, c, "k");

            let faulhaber_prefix = |n: i128| -> i128 {
                if n <= 0 {
                    return 0;
                }
                i128::from(a) * n * (n + 1) * (2 * n + 1) / 6
                    + i128::from(b) * n * (n + 1) / 2
                    + i128::from(c) * n
            };
            let closed = faulhaber_prefix(i128::from(hi)) - faulhaber_prefix(i128::from(lo - 1));
            let direct: i128 = (lo..=hi)
                .map(|k| i128::from(a) * i128::from(k) * i128::from(k) + i128::from(b) * i128::from(k) + i128::from(c))
                .sum();
            if closed != direct {
                return None;
            }
            let ans = direct.to_string();
            let use_tir = should_emit_tir(trace_mode, 25, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>sum({term_expr}, k, {lo}, {hi})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Split linearity: {a}*sum(k^2) + ({b})*sum(k) + ({c})*sum(1) over k = {lo}..{hi}\n\
                         Apply Faulhaber prefix S(hi) - S(lo - 1): S({hi}) - S({}) = {} - {} = {ans}",
                        lo - 1,
                        faulhaber_prefix(i128::from(hi)),
                        faulhaber_prefix(i128::from(lo - 1))
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "v07_combinatorics",
                tier.clamp(2, 4),
                style,
                7,
                vec![String::from("combinatorics"), String::from("summation"), String::from("faulhaber")],
                format!("Compute the exact finite sum: sum_(k={lo})^{hi} ({term_expr})."),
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
        // Rational polynomial GCD cancellation: ((v - r1)*(a*v - r2)) / ((v - r1)*(a*v - r3)) or monic
        let v = pick_var(rng);
        let r1 = rng.range_i64(-15, 15);
        let mut r2 = rng.range_i64(-15, 15);
        if r2 == r1 {
            r2 = if r1 >= 0 { r1 - 3 } else { r1 + 3 };
        }
        let mut r3 = rng.range_i64(-15, 15);
        if r3 == r1 || r3 == r2 {
            r3 = if r1 >= 0 { -16 } else { 16 };
        }
        let a = rng.range_i64(1, 4);
        let num_str = fmt_quad(a, -(a * r1 + r2), r1 * r2, v);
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
        let f_num = fmt_linear(a, -r2, v);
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
        let use_tir = should_emit_tir(trace_mode, 25, rng);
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
        // Construct exact radical equation sqrt(x + a) + sqrt(x + b) = s with x0 = t^2 - b
        let t = rng.range_i64(1, 15);
        let d = rng.range_i64(1, 15);
        let b = rng.range_i64(-10, 10);
        let x0 = t * t - b;
        let u = t + d;
        let a = u * u - x0;
        let s = u + t;

        let arg1 = fmt_linear(1, a, "x");
        let arg2 = fmt_linear(1, b, "x");
        let mut arena = ExprArena::new();
        let lhs = parse_expr(
            &format!("sqrt({arg1}) + sqrt({arg2})"),
            ParseMode::Lenient,
            &mut arena,
            &mut budget,
        )
        .ok()?;
        let rhs = arena.int(s, &mut budget).ok()?;
        let x_sym = arena.intern_sym("x");
        let sol =
            solve_equation(&mut arena, lhs, rhs, x_sym, QuadMethod::QuadraticFormula, &mut budget)
                .ok()?;
        let EquationSolution::Roots(roots) = sol.solution else {
            return None;
        };
        if roots.len() != 1 || format_expr(&arena, roots[0], FormatKind::Plain) != x0.to_string() {
            return None;
        }

        let ans = format!("x = {x0}");
        let use_tir = should_emit_tir(trace_mode, 25, rng);
        let (style, steps) = if use_tir {
            (
                TraceStyle::Tir,
                format!("<c>solve(sqrt({arg1}) + sqrt({arg2}) = {s}, x)</c><r>x in {{{x0}}}</r>"),
            )
        } else {
            (
                TraceStyle::DirectCoT,
                format!(
                    "Domain requires {arg1} >= 0 and {arg2} >= 0. Isolate one radical: sqrt({arg1}) = {s} - sqrt({arg2})\n\
                     Square both sides: {arg1} = {} - {}*sqrt({arg2}) + {arg2}\n\
                     Simplify: {}*sqrt({arg2}) = {}\n\
                     Solve: sqrt({arg2}) = {t} => {arg2} = {} => x = {x0}\n\
                     Verify equation: sqrt({}) + sqrt({}) = {u} + {t} = {s}",
                    s * s,
                    2 * s,
                    2 * s,
                    2 * s * t,
                    t * t,
                    x0 + a,
                    x0 + b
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
            format!("Solve the radical equation for real x: sqrt({arg1}) + sqrt({arg2}) = {s}."),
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
        // Descriptive statistics on symmetric 6- or 8-element integer sample with exact mean/median
        let mu = rng.range_i64(-40, 140);
        let d1 = rng.range_i64(1, 12);
        let d2 = d1 + rng.range_i64(1, 14);
        let d3 = d2 + rng.range_i64(1, 16);
        let raw: Vec<i64> = if rng.chance(50) {
            vec![mu - d3, mu - d2, mu - d1, mu + d1, mu + d2, mu + d3]
        } else {
            let d4 = d3 + rng.range_i64(1, 16);
            vec![mu - d4, mu - d3, mu - d2, mu - d1, mu + d1, mu + d2, mu + d3, mu + d4]
        };
        let n_len = raw.len() as i64;
        let vals: Vec<f64> = raw.iter().map(|&v| v as f64).collect();
        let s = summarize(&vals).ok()?;
        let sum_sq: i64 = raw.iter().map(|&v| (v - mu) * (v - mu)).sum();
        let ans = format!(
            "mean={:.4}, median={:.4}, std_sample={:.4}",
            s.mean, s.median, s.std_sample
        );
        let data_str = raw
            .iter()
            .map(std::string::ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let use_tir = should_emit_tir(trace_mode, 25, rng);
        let (style, steps) = if use_tir {
            (
                TraceStyle::Tir,
                format!(
                    "<c>stats({data_str})</c><r>[{},{},{},{},{},{}]</r>",
                    super::fmt_compact_f64(s.mean),
                    super::fmt_compact_f64(s.median),
                    super::fmt_compact_f64(s.std_sample),
                    super::fmt_compact_f64(s.variance_sample),
                    super::fmt_compact_f64(s.min),
                    super::fmt_compact_f64(s.max)
                ),
            )
        } else {
            (
                TraceStyle::DirectCoT,
                format!(
                    "Sorted sample (n = {n_len}): [{data_str}]\n\
                     Sum = {n_len} * {mu} = {}, so mean = {mu}\n\
                     Median = average of middle elements ({} + {}) / 2 = {:.4}\n\
                     Sum of squared deviations = {sum_sq}\n\
                     Sample variance = {sum_sq} / {} = {:.4}, sample std = sqrt({:.4}) = {:.4}",
                    n_len * mu,
                    mu - d1,
                    mu + d1,
                    s.median,
                    n_len - 1,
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
        let x0 = rng.range_i64(-25, 40);
        let step = rng.range_i64(1, 3);
        let mut m = rng.range_i64(-15, 15);
        if m == 0 {
            m = 2;
        }
        let b0 = rng.range_i64(-40, 40);
        let c = rng.range_i64(1, 8);
        let x_int = [x0 - 2 * step, x0 - step, x0, x0 + step, x0 + 2 * step];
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
        let sxx = 10 * step * step;
        let b_str = fmt_linear(m, b0, "x");
        let ans = format!(
            "y = {:.4}*x + {:.4} (R^2={:.4})",
            lr.slope, lr.intercept, lr.r_squared
        );
        let tir_res = format!(
            "[{},{},{},{}]",
            super::fmt_compact_f64(lr.slope),
            super::fmt_compact_f64(lr.intercept),
            super::fmt_compact_f64(lr.r_squared),
            super::fmt_compact_f64(lr.r)
        );
        let use_tir = should_emit_tir(trace_mode, 25, rng);
        let (style, steps) = if use_tir {
            (
                TraceStyle::Tir,
                format!("<c>linreg([{x_str}], [{y_str}])</c><r>{tir_res}</r>"),
            )
        } else {
            (
                TraceStyle::DirectCoT,
                format!(
                    "Compute sample means: x_bar = {x0}, y_bar = {y_bar}\n\
                     Notice S_xx = sum((x_i - x_bar)^2) = {sxx}, and residuals [{c}, {}, 0, {}, {}] are orthogonal to (x - x_bar).\n\
                     Thus S_xy = {m} * {sxx} = {}, giving OLS slope m = {m}.\n\
                     Intercept: b = y_bar - m * x_bar = {y_bar} - ({m}) * {x0} = {b0}.\n\
                     Fitted line: y = {b_str} with R^2 = {:.4}, RMSE = {:.4}",
                    -2 * c,
                    2 * c,
                    -c,
                    m * sxx,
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
    match rng.next_u64() % 6 {
        0 => {
            // Compound Euler limit: (1 + k/(m*v + c))^(b*v + d) as v -> +inf
            let v = pick_var(rng);
            let mut k = rng.range_i64(-12, 12);
            if k == 0 {
                k = 3;
            }
            let m = rng.range_i64(1, 8);
            let c = rng.range_i64(-15, 15);
            let b = rng.range_i64(1, 9);
            let d = rng.range_i64(-12, 12);
            let den_str = fmt_linear(m, c, v);
            let exp_str = fmt_linear(b, d, v);
            let expr_s = if k > 0 {
                format!("(1 + {k}/({den_str}))^({exp_str})")
            } else {
                format!("(1 - {}/({den_str}))^({exp_str})", -k)
            };

            let v_sym = arena.intern_sym(v);
            let eid = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let LimitValue::Finite(res_id) =
                limit(&mut arena, eid, v_sym, LimitPoint::PosInf, &mut budget).ok()?
            else {
                return None;
            };
            let ans = format_expr(&arena, res_id, FormatKind::Plain);
            let use_tir = should_emit_tir(trace_mode, 25, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>limit({expr_s}, {v}, inf)</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Indeterminate 1^inf form: take logarithm L = ({exp_str}) * ln(1 + {k}/({den_str}))\n\
                         As {v} -> inf, ln(1 + {k}/({den_str})) ~ {k}/({m}*{v}), so product approaches ({k} * {b}) / {m}\n\
                         Exponentiate: lim_({v}->inf) {expr_s} = exp({k}*{b}/{m}) = {ans}"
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
                format!("Evaluate the exact limit: lim_({v} -> +inf) {expr_s}."),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // One-sided rational pole limit: (a*v + b) / (v - r)^p as v -> r+ or r-
            let v = pick_var(rng);
            let r = rng.range_i64(-18, 18);
            let a = rng.range_i64(-9, 9);
            let mut b = rng.range_i64(-20, 20);
            if a * r + b == 0 {
                b += if b >= 0 { -1 } else { 1 };
            }
            let p = if rng.chance(55) { 1_i64 } else { 2_i64 };
            let from_right = rng.chance(50);

            let num_s = fmt_linear(a, b, v);
            let shifted = fmt_shift(v, r);
            let expr_s = if p == 1 {
                format!("({num_s}) / ({shifted})")
            } else {
                format!("({num_s}) / ({shifted})^2")
            };

            let v_sym = arena.intern_sym(v);
            let eid = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let r_rat = ExactRat::from_i64(r);
            let pt = if from_right {
                LimitPoint::FromRight(r_rat)
            } else {
                LimitPoint::FromLeft(r_rat)
            };
            let val = limit(&mut arena, eid, v_sym, pt, &mut budget).ok()?;
            let ans = match val {
                LimitValue::PosInf => String::from("+inf"),
                LimitValue::NegInf => String::from("-inf"),
                _ => return None,
            };
            let side_ch = if from_right { '+' } else { '-' };
            let den_sign = if p == 2 || from_right { "0+" } else { "0-" };
            let use_tir = should_emit_tir(trace_mode, 25, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>limit({expr_s}, {v}, {r}{side_ch})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Evaluate numerator at {v} = {r}: {num_s} = {}\n\
                         Denominator sign as {v} -> {r}{side_ch}: ({shifted})^{p} -> {den_sign}\n\
                         Combining signs gives {ans}.",
                        a * r + b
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
                format!("Evaluate the one-sided limit: lim_({v} -> {r}{side_ch}) {expr_s}."),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            // Discontinuous one-sided limit: k * |v - r| / (v - r) + m as v -> r+ or r-
            let v = pick_var(rng);
            let r = rng.range_i64(-15, 15);
            let mut k = rng.range_i64(-15, 15);
            if k == 0 {
                k = 2;
            }
            let m = rng.range_i64(-20, 20);
            let from_right = rng.chance(50);

            let shifted = fmt_shift(v, r);
            let expr_s = format!("{k} * |{shifted}| / ({shifted}) + ({m})");
            let v_sym = arena.intern_sym(v);
            let eid = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let r_rat = ExactRat::from_i64(r);
            let pt = if from_right {
                LimitPoint::FromRight(r_rat)
            } else {
                LimitPoint::FromLeft(r_rat)
            };
            let LimitValue::Finite(res_id) = limit(&mut arena, eid, v_sym, pt, &mut budget).ok()? else {
                return None;
            };
            let ans = format_expr(&arena, res_id, FormatKind::Plain);
            let side_ch = if from_right { '+' } else { '-' };
            let sign_val = if from_right { 1 } else { -1 };
            let use_tir = should_emit_tir(trace_mode, 25, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>limit({expr_s}, {v}, {r}{side_ch})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "For {v} -> {r}{side_ch}, sign({shifted}) = {sign_val}, so |{shifted}| / ({shifted}) = {sign_val}\n\
                         Substitute: {k} * ({sign_val}) + ({m}) = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "v07_limits_critical2d",
                tier.clamp(2, 4),
                style,
                2,
                vec![String::from("calculus"), String::from("limit"), String::from("one_sided"), String::from("abs")],
                format!("Evaluate the one-sided limit: lim_({v} -> {r}{side_ch}) ({expr_s})."),
                steps,
                ans,
                rng,
            ))
        }
        3 => {
            // Finite 0/0 removable-hole rational limit: ((v - r)*(a*v + b)) / ((v - r)*(c*v + d))
            let v = pick_var(rng);
            let r = rng.range_i64(-12, 12);
            let a = rng.range_i64(1, 6);
            let c = rng.range_i64(1, 6);
            let b = rng.range_i64(-15, 15);
            let mut d = rng.range_i64(-15, 15);
            if c * r + d == 0 || (a == c && b == d) {
                d += if d >= 0 { -2 } else { 2 };
                if c * r + d == 0 {
                    d += 3;
                }
            }
            let num_s = fmt_quad(a, b - a * r, -r * b, v);
            let den_s = fmt_quad(c, d - c * r, -r * d, v);
            let expr_s = format!("({num_s}) / ({den_s})");

            let v_sym = arena.intern_sym(v);
            let eid = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let LimitValue::Finite(res_id) =
                limit(&mut arena, eid, v_sym, LimitPoint::Finite(ExactRat::from_i64(r)), &mut budget)
                    .ok()?
            else {
                return None;
            };
            let ans = format_expr(&arena, res_id, FormatKind::Plain);
            let f_common = fmt_shift(v, r);
            let f_num = fmt_linear(a, b, v);
            let f_den = fmt_linear(c, d, v);
            let use_tir = should_emit_tir(trace_mode, 25, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>limit({expr_s}, {v}, {r})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Direct substitution yields 0/0. Factor and cancel ({f_common}):\n\
                         Numerator = ({f_common})({f_num}), Denominator = ({f_common})({f_den})\n\
                         Evaluate simplified ratio at {v} = {r}: ({}) / ({}) = {ans}",
                        a * r + b,
                        c * r + d
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "v07_limits_critical2d",
                tier.clamp(2, 4),
                style,
                3,
                vec![String::from("calculus"), String::from("limit"), String::from("rational")],
                format!("Evaluate the indeterminate limit: lim_({v} -> {r}) {expr_s}."),
                steps,
                ans,
                rng,
            ))
        }
        4 => {
            // Shifted 2D cubic+quadratic (2 CPs) or quartic+quadratic (3 CPs)
            let use_quartic = rng.chance(40);
            let s: i64 = if rng.chance(50) { 1 } else { -1 };
            let x0 = rng.range_i64(-10, 10);
            let y0 = rng.range_i64(-10, 10);
            let mut k = rng.range_i64(-9, 9);
            if k == 0 {
                k = 2;
            }
            let c0 = rng.range_i64(-15, 15);
            let (f_s, expected_len, deriv_note) = if !use_quartic {
                let a = rng.range_i64(1, 6);
                let cx2 = -3 * s * x0;
                let cx1 = 3 * s * (x0 * x0 - a * a);
                let cy1 = -2 * k * y0;
                let c_const = -s * x0 * x0 * x0 + 3 * s * a * a * x0 + k * y0 * y0 + c0;
                let poly = format_poly_terms(&[
                    (s, String::from("x^3")),
                    (cx2, String::from("x^2")),
                    (cx1, String::from("x")),
                    (k, String::from("y^2")),
                    (cy1, String::from("y")),
                    (c_const, String::new()),
                ]);
                let note = format!(
                    "Solve ∇f = 0:\n\
                     f_x = 3*({s})*((x - ({x0}))^2 - {a}^2) = 0 => x = {} or x = {}\n\
                     f_y = {}*(y - ({y0})) = 0 => y = {y0}",
                    x0 - a,
                    x0 + a,
                    2 * k
                );
                (poly, 2usize, note)
            } else {
                let a = rng.range_i64(1, 5);
                let cx3 = -4 * s * x0;
                let cx2 = s * (6 * x0 * x0 - 2 * a * a);
                let cx1 = s * (-4 * x0 * x0 * x0 + 4 * a * a * x0);
                let cy1 = -2 * k * y0;
                let c_const =
                    s * (x0 * x0 * x0 * x0 - 2 * a * a * x0 * x0) + k * y0 * y0 + c0;
                let poly = format_poly_terms(&[
                    (s, String::from("x^4")),
                    (cx3, String::from("x^3")),
                    (cx2, String::from("x^2")),
                    (cx1, String::from("x")),
                    (k, String::from("y^2")),
                    (cy1, String::from("y")),
                    (c_const, String::new()),
                ]);
                let note = format!(
                    "Solve ∇f = 0:\n\
                     f_x = 4*({s})*(x - ({x0}))*((x - ({x0}))^2 - {a}^2) = 0 => x in {{{}, {x0}, {}}}\n\
                     f_y = {}*(y - ({y0})) = 0 => y = {y0}",
                    x0 - a,
                    x0 + a,
                    2 * k
                );
                (poly, 3usize, note)
            };

            let f_id = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let sx = arena.intern_sym("x");
            let sy = arena.intern_sym("y");
            let cps = classify_critical_2d(&mut arena, f_id, sx, sy, &mut budget).ok()?;
            if cps.len() != expected_len {
                return None;
            }
            let mut summary = Vec::with_capacity(cps.len());
            let mut hess_lines = Vec::with_capacity(cps.len());
            for cp in &cps {
                let cx = format_expr(&arena, cp.x, FormatKind::Plain);
                let cy = format_expr(&arena, cp.y, FormatKind::Plain);
                let d_s = format_expr(&arena, cp.hessian_det, FormatKind::Plain);
                let fxx_s = format_expr(&arena, cp.f_xx, FormatKind::Plain);
                let kind_s = match cp.kind {
                    CriticalPointKind::LocalMin => "local_min",
                    CriticalPointKind::LocalMax => "local_max",
                    CriticalPointKind::Saddle => "saddle",
                    CriticalPointKind::Degenerate => "degenerate",
                };
                summary.push(format!("({cx}, {cy}): {kind_s}"));
                hess_lines.push(format!("- ({cx}, {cy}): D = {d_s}, f_xx = {fxx_s} => {kind_s}"));
            }
            let ans = summary.join("; ");
            let use_tir = should_emit_tir(trace_mode, 25, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>critical2d({f_s}, x, y)</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "{deriv_note}\n\
                         Apply 2D Hessian test D = f_xx*f_yy - f_xy^2:\n{}",
                        hess_lines.join("\n")
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "v07_limits_critical2d",
                tier.clamp(3, 5),
                style,
                4,
                vec![String::from("calculus"), String::from("critical2d"), String::from("hessian")],
                format!("Find and classify all real critical points of f(x, y) = {f_s}."),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Coupled 2D quadratic form with non-zero mixed term b*x*y
            let x0 = rng.range_i64(-10, 10);
            let y0 = rng.range_i64(-10, 10);
            let mut a = rng.range_i64(-8, 8);
            if a == 0 {
                a = 2;
            }
            let mut c = rng.range_i64(-8, 8);
            if c == 0 {
                c = 3;
            }
            let mut b = rng.range_i64(-8, 8);
            if b == 0 {
                b = 1;
            }
            if 4 * a * c - b * b == 0 {
                b += if b >= 0 { 1 } else { -1 };
            }
            let d = -(2 * a * x0 + b * y0);
            let e = -(b * x0 + 2 * c * y0);
            let f0 = rng.range_i64(-15, 15);
            let f_s = format_poly_terms(&[
                (a, String::from("x^2")),
                (b, String::from("x*y")),
                (c, String::from("y^2")),
                (d, String::from("x")),
                (e, String::from("y")),
                (f0, String::new()),
            ]);

            let f_id = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let sx = arena.intern_sym("x");
            let sy = arena.intern_sym("y");
            let cps = classify_critical_2d(&mut arena, f_id, sx, sy, &mut budget).ok()?;
            if cps.len() != 1 {
                return None;
            }
            let cp = &cps[0];
            let cx = format_expr(&arena, cp.x, FormatKind::Plain);
            let cy = format_expr(&arena, cp.y, FormatKind::Plain);
            let kind_s = match cp.kind {
                CriticalPointKind::LocalMin => "local_min",
                CriticalPointKind::LocalMax => "local_max",
                CriticalPointKind::Saddle => "saddle",
                CriticalPointKind::Degenerate => "degenerate",
            };
            let ans = format!("({cx}, {cy}): {kind_s}");
            let det_h = 4 * a * c - b * b;
            let use_tir = should_emit_tir(trace_mode, 25, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>critical2d({f_s}, x, y)</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Set gradient to zero:\n\
                         f_x = {}*x + ({b})*y + ({d}) = 0\n\
                         f_y = ({b})*x + {}*y + ({e}) = 0\n\
                         Solve linear 2x2 system: (x, y) = ({cx}, {cy})\n\
                         Hessian H = [[{}, {b}], [{b}, {}]], D = 4*({a})*({c}) - ({b})^2 = {det_h}, f_xx = {}\n\
                         Classification: {kind_s}",
                        2 * a,
                        2 * c,
                        2 * a,
                        2 * c,
                        2 * a
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "v07_limits_critical2d",
                tier.clamp(3, 5),
                style,
                5,
                vec![String::from("calculus"), String::from("critical2d"), String::from("hessian")],
                format!("Find and classify the critical point of the coupled quadratic surface f(x, y) = {f_s}."),
                steps,
                ans,
                rng,
            ))
        }
    }
}
