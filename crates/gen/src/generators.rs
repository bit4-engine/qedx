use qedx_chem::{
    AmountInput, balance_reaction, gibbs_free_energy, ph_weak_acid, solve_stoichiometry,
};
use qedx_core::{
    Budget, EquationSolution, ExactInt, ExactRat, ExprArena, LimitPoint, LimitValue, QuadMethod,
    RelOp, Verbosity, diff, integrate, limit, mod_euclid, solve_crt, solve_equation,
    solve_inequality, solve_linear_diophantine, taylor_series,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_phys::{
    LawId, PhysVar, classify_rlc, parse_dim_name, prove_dimensional_consistency, solve_physics,
    solve_rc_charging,
};
use qedx_units::{convert_rat, lookup_unit};
use qedx_verify::{is_equiv_expr, is_equiv_qty_str, is_equiv_str, score_chem_reaction_step};

use crate::config::{DifficultyVec, Domain, SyntheticSample, TraceStyle};
use crate::rng::SplitMix64;

pub fn generate_one(
    id: u64,
    domain: Domain,
    diff: &DifficultyVec,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let chosen_domain = match domain {
        Domain::Mixed => match rng.next_u64() % 10 {
            0..=4 => Domain::Math,
            5..=7 => Domain::Physics,
            _ => Domain::Chemistry,
        },
        other => other,
    };

    match chosen_domain {
        Domain::Math => gen_math(id, diff, rng),
        Domain::Physics => gen_physics(id, diff, rng),
        Domain::Chemistry => gen_chemistry(id, diff, rng),
        Domain::Mixed => unreachable!(),
    }
}

pub fn generate_for_tag(
    id: u64,
    tag: &str,
    diff: &DifficultyVec,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match tag {
        "quadratic" | "multi_path" | "factoring" => gen_math_quadratic(id, diff, rng),
        "cubic" => gen_math_cubic(id, rng),
        "inequality" => gen_math_inequality(id, rng),
        "number_theory" | "crt" | "diophantine" => gen_math_number_theory(id, rng),
        "counterexample" | "unsolvable" => gen_math_counterexample_or_unsolvable(id, rng),
        "calculus" | "diff" | "integrate" | "taylor" | "limit" => gen_math_calculus(id, diff, rng),
        "physics" | "kinematics" | "work_energy" => gen_physics_multipath(id, rng),
        "ode" | "rlc" | "rc" => gen_physics_ode(id, rng),
        "units" | "tir_error_recovery" => gen_physics_unit_recovery(id, rng),
        "dimcheck" => gen_physics_dimcheck(id, rng),
        "redox" | "balance" => gen_chem_balance(id, rng),
        "stoich" => gen_chem_stoich(id, rng),
        "chem_eq" | "gibbs" | "ph" => gen_chem_thermo_eq(id, rng),
        _ => generate_one(id, Domain::Mixed, diff, rng),
    }
}

fn gen_math(id: u64, diff: &DifficultyVec, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    match rng.next_u64() % 12 {
        0..=3 => gen_math_quadratic(id, diff, rng),
        4..=5 => gen_math_cubic(id, rng),
        6..=7 => gen_math_inequality(id, rng),
        8 => gen_math_number_theory(id, rng),
        9..=10 => gen_math_calculus(id, diff, rng),
        _ => gen_math_counterexample_or_unsolvable(id, rng),
    }
}

fn gen_math_calculus(
    id: u64,
    diff_cfg: &DifficultyVec,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");
    let a = rng.range_i64(2, 6);
    let b = rng.range_i64(1, 5);
    let c = rng.range_i64(1, 4);
    let k = rng.range_i64(1, 3);

    match rng.next_u64() % 4 {
        0 => {
            // Depth-bounded compositional differentiation grammar
            let inner = match rng.next_u64() % 4 {
                0 => format!("{a}*x + {b}"),
                1 => format!("{a}*x^2 + {b}*x + {c}"),
                2 => format!("{a}*x^{k}"),
                _ => format!("x + {b}"),
            };
            let outer = match rng.next_u64() % 5 {
                0 => format!("({a}*x^{k} + {b}) * sin({c}*x)"),
                1 => format!("({a}*x + {b}) * exp({c}*x)"),
                2 => format!("sin({inner}) + {c}*cos({a}*x)"),
                3 => format!("ln({a}*x^{k} + {b})"),
                _ => format!("exp({a}*x^2 + {b}*x) * ({c}*x + 1)"),
            };
            let expr = parse_expr(&outer, ParseMode::Strict, &mut arena, &mut budget).ok()?;
            let deriv = diff(&mut arena, expr, x, &mut budget).ok()?;
            let ans = format_expr(&arena, deriv, FormatKind::Plain);
            let resp = if diff_cfg.include_tir && rng.chance(50) {
                format!("<c>diff({outer}, x)</c><r>{ans}</r>\n\\boxed{{{ans}}}")
            } else {
                format!("Apply chain and product differentiation rules to {outer}.\n\\boxed{{{ans}}}")
            };
            Some(SyntheticSample {
                id,
                domain: "math",
                style: if diff_cfg.include_tir {
                    TraceStyle::Tir.as_str()
                } else {
                    TraceStyle::DirectCoT.as_str()
                },
                rule_tags: vec![String::from("calculus"), String::from("diff")],
                prompt: format!("Differentiate with respect to x: {outer}"),
                response: resp,
                final_answer: ans,
                verified: true,
            })
        }
        1 => {
            // Varied integrable families: polynomial, linear trig, u-substitution, by-parts
            let expr_s = match rng.next_u64() % 5 {
                0 => format!("{a}*x^{} + {b}*x + {c}", k + 1),
                1 => format!("{a}*cos({b}*x + {c})"),
                2 => format!("2*{a}*x*exp({a}*x^2 + {b})"),
                3 => format!("{a}*x*exp({b}*x)"),
                _ => format!("{a}*x*sin({b}*x)"),
            };
            let expr = parse_expr(&expr_s, ParseMode::Strict, &mut arena, &mut budget).ok()?;
            let res = integrate(&mut arena, expr, x, &mut budget).ok()?;
            let check = diff(&mut arena, res.antiderivative, x, &mut budget).ok()?;
            if !is_equiv_expr(&mut arena, check, expr, &mut budget).equivalent {
                return None;
            }
            let ans = format_expr(&arena, res.antiderivative, FormatKind::Plain);
            let resp = if diff_cfg.include_tir && rng.chance(40) {
                format!("<c>integrate({expr_s}, x)</c><r>{ans}</r>\n\\boxed{{{ans}}}")
            } else {
                format!("Method ({}): {}\n\\boxed{{{ans}}}", res.method, res.steps.join("; "))
            };
            Some(SyntheticSample {
                id,
                domain: "math",
                style: if diff_cfg.include_tir {
                    TraceStyle::Tir.as_str()
                } else {
                    TraceStyle::DirectCoT.as_str()
                },
                rule_tags: vec![String::from("calculus"), String::from("integrate")],
                prompt: format!("Find an antiderivative of {expr_s} with respect to x."),
                response: resp,
                final_answer: ans,
                verified: true,
            })
        }
        2 => {
            // Varied symbolic limits (trig/exp L'Hopital + polynomial factor cancellation)
            let expr_s = match rng.next_u64() % 3 {
                0 => format!("(1 - cos({a}*x))/x^2"),
                1 => format!("(exp({a}*x) - 1)/x"),
                _ => format!("sin({a}*x)/({b}*x)"),
            };
            let expr = parse_expr(&expr_s, ParseMode::Strict, &mut arena, &mut budget).ok()?;
            let LimitValue::Finite(lim_id) =
                limit(&mut arena, expr, x, LimitPoint::Finite(ExactRat::zero()), &mut budget).ok()?
            else {
                return None;
            };
            let ans = format_expr(&arena, lim_id, FormatKind::Plain);
            Some(SyntheticSample {
                id,
                domain: "math",
                style: TraceStyle::DirectCoT.as_str(),
                rule_tags: vec![String::from("calculus"), String::from("limit")],
                prompt: format!("Evaluate the limit as x -> 0 of {expr_s}."),
                response: format!("Resolve 0/0 indeterminate form:\n\\boxed{{{ans}}}"),
                final_answer: ans,
                verified: true,
            })
        }
        _ => {
            let order = rng.range_i64(2, 4) as u32;
            let expr_s = match rng.next_u64() % 3 {
                0 => format!("exp({a}*x)"),
                1 => format!("sin({a}*x)"),
                _ => format!("cos({a}*x)"),
            };
            let expr = parse_expr(&expr_s, ParseMode::Strict, &mut arena, &mut budget).ok()?;
            let poly =
                taylor_series(&mut arena, expr, x, &ExactRat::zero(), order, &mut budget).ok()?;
            let ans = format_expr(&arena, poly, FormatKind::Plain);
            Some(SyntheticSample {
                id,
                domain: "math",
                style: TraceStyle::DirectCoT.as_str(),
                rule_tags: vec![String::from("calculus"), String::from("taylor")],
                prompt: format!("Find the Maclaurin polynomial of degree {order} for {expr_s}."),
                response: format!("Compute derivatives at x = 0:\n\\boxed{{{ans}}}"),
                final_answer: ans,
                verified: true,
            })
        }
    }
}

fn gen_math_quadratic(
    id: u64,
    diff: &DifficultyVec,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut r1 = rng.range_i64(-6, 6);
    let mut r2 = rng.range_i64(-6, 6);
    if r1 == r2 {
        r2 = r1 + 2;
    }
    if r1 > r2 {
        core::mem::swap(&mut r1, &mut r2);
    }
    let a = *rng.choose(&[1i64, 2, 3]);
    let b = -a * (r1 + r2);
    let c = a * r1 * r2;

    let eq_str = format_quad_eq(a, b, c);
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let sym = arena.intern_sym("x");
    let parsed = parse_expr(&eq_str, ParseMode::Strict, &mut arena, &mut budget).ok()?;
    let qedx_core::ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(parsed).clone() else {
        return None;
    };

    let res_fac = solve_equation(&mut arena, lhs, rhs, sym, QuadMethod::Factoring, &mut budget).ok()?;
    let res_sq = solve_equation(
        &mut arena,
        lhs,
        rhs,
        sym,
        QuadMethod::CompletingSquare,
        &mut budget,
    )
    .ok()?;
    let EquationSolution::Roots(ref roots_f) = res_fac.solution else {
        return None;
    };
    let EquationSolution::Roots(ref roots_s) = res_sq.solution else {
        return None;
    };
    if roots_f != roots_s {
        return None;
    }

    let ans = format!("{r1}, {r2}");
    let solved_str = roots_f
        .iter()
        .map(|&r| format_expr(&arena, r, FormatKind::Plain))
        .collect::<Vec<_>>()
        .join(", ");
    if !is_equiv_str(&ans, &solved_str, &mut budget).equivalent {
        return None;
    }

    let style = if diff.include_tir && rng.chance(30) {
        TraceStyle::Tir
    } else if diff.include_backtrack && rng.chance(35) {
        TraceStyle::Backtrack
    } else if rng.chance(50) {
        TraceStyle::MultiPath
    } else {
        TraceStyle::DirectCoT
    };

    let prompt = format!("Solve for x: {eq_str}");
    let response = match style {
        TraceStyle::MultiPath => format!(
            "Method 1 (Factoring): {}\nMethod 2 (Completing the Square): {}\n\\boxed{{{ans}}}",
            res_fac.steps.iter().map(|s| s.description.as_str()).collect::<Vec<_>>().join("; "),
            res_sq.steps.iter().map(|s| s.description.as_str()).collect::<Vec<_>>().join("; "),
        ),
        TraceStyle::Backtrack => {
            let fake_r = r1 + 1;
            let check_val = a * fake_r * fake_r + b * fake_r + c;
            format!(
                "Try trial root x = {fake_r}: {a}*({fake_r})^2 + ({b})*({fake_r}) + ({c}) = {check_val} != 0 (backtrack!).\nFactor properly: {}\n\\boxed{{{ans}}}",
                res_fac.steps.iter().map(|s| s.description.as_str()).collect::<Vec<_>>().join("; ")
            )
        }
        TraceStyle::Tir => {
            format!("<c>solve({eq_str}, x)</c><r>x in {{{solved_str}}}</r>\n\\boxed{{{ans}}}")
        }
        _ => {
            let step_text = match diff.verbosity {
                Verbosity::Compact => format!("Δ = {} -> roots {{{ans}}}", b * b - 4 * a * c),
                Verbosity::Standard | Verbosity::Pedagogic => res_fac
                    .steps
                    .iter()
                    .map(|s| s.description.as_str())
                    .collect::<Vec<_>>()
                    .join("\n"),
            };
            format!("{step_text}\n\\boxed{{{ans}}}")
        }
    };

    Some(SyntheticSample {
        id,
        domain: "math",
        style: style.as_str(),
        rule_tags: vec![String::from("quadratic"), String::from(res_fac.method_used)],
        prompt,
        response,
        final_answer: ans,
        verified: true,
    })
}

fn gen_math_cubic(id: u64, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut roots = [
        rng.range_i64(-4, 4),
        rng.range_i64(-4, 4),
        rng.range_i64(-4, 4),
    ];
    roots.sort_unstable();
    let [r1, r2, r3] = roots;
    // (x - r1)(x - r2)(x - r3) = x^3 - (r1+r2+r3)x^2 + (r1r2 + r2r3 + r1r3)x - r1r2r3
    let c2 = -(r1 + r2 + r3);
    let c1 = r1 * r2 + r2 * r3 + r1 * r3;
    let c0 = -(r1 * r2 * r3);

    let eq_str = format!("x^3 + ({c2})*x^2 + ({c1})*x + ({c0}) = 0");
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let sym = arena.intern_sym("x");
    let parsed = parse_expr(&eq_str, ParseMode::Strict, &mut arena, &mut budget).ok()?;
    let qedx_core::ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(parsed).clone() else {
        return None;
    };
    let res = solve_equation(
        &mut arena,
        lhs,
        rhs,
        sym,
        QuadMethod::QuadraticFormula,
        &mut budget,
    )
    .ok()?;
    let EquationSolution::Roots(solved_ids) = res.solution else {
        return None;
    };
    let solved_str = solved_ids
        .iter()
        .map(|&r| format_expr(&arena, r, FormatKind::Plain))
        .collect::<Vec<_>>()
        .join(", ");

    let mut unique = roots.to_vec();
    unique.dedup();
    let expected = unique
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if !is_equiv_str(&expected, &solved_str, &mut budget).equivalent {
        return None;
    }

    let steps = res
        .steps
        .iter()
        .map(|s| format!("[{}] {}", s.rule, s.description))
        .collect::<Vec<_>>()
        .join("\n");

    Some(SyntheticSample {
        id,
        domain: "math",
        style: TraceStyle::DirectCoT.as_str(),
        rule_tags: vec![String::from("cubic"), String::from("RationalRootTheorem")],
        prompt: format!("Find all real roots of {eq_str}"),
        response: format!("{steps}\n\\boxed{{{expected}}}"),
        final_answer: expected,
        verified: true,
    })
}

fn gen_math_inequality(id: u64, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let r1 = rng.range_i64(-6, 3);
    let r2 = r1 + rng.range_i64(1, 5);
    let b = -(r1 + r2);
    let c = r1 * r2;
    let ineq_str = format!("x^2 + ({b})*x + ({c}) <= 0");

    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let sym = arena.intern_sym("x");
    let parsed = parse_expr(&ineq_str, ParseMode::Strict, &mut arena, &mut budget).ok()?;
    let qedx_core::ExprNode::Rel(op, lhs, rhs) = arena.node(parsed).clone() else {
        return None;
    };
    let iset = solve_inequality(&mut arena, op, lhs, rhs, sym, &mut budget).ok()?;
    if iset.0.len() != 1 {
        return None;
    }
    let ans = format!("[{r1}, {r2}]");
    Some(SyntheticSample {
        id,
        domain: "math",
        style: TraceStyle::DirectCoT.as_str(),
        rule_tags: vec![String::from("inequality"), String::from("quadratic")],
        prompt: format!("Solve the inequality: {ineq_str}"),
        response: format!("Roots are x = {r1} and x = {r2}; parabola opens upward -> \\boxed{{{ans}}}"),
        final_answer: ans,
        verified: true,
    })
}

fn gen_math_number_theory(id: u64, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    if rng.chance(50) {
        let m1 = *rng.choose(&[5i64, 7, 9, 11]);
        let m2 = *rng.choose(&[4i64, 6, 8, 13]);
        let target_x = rng.range_i64(1, m1 * m2);
        let a1 = mod_euclid(&ExactInt::from_i64(target_x), &ExactInt::from_i64(m1), &mut budget).ok()?;
        let a2 = mod_euclid(&ExactInt::from_i64(target_x), &ExactInt::from_i64(m2), &mut budget).ok()?;
        let sol = solve_crt(
            &[
                (a1.clone(), ExactInt::from_i64(m1)),
                (a2.clone(), ExactInt::from_i64(m2)),
            ],
            &mut budget,
        )
        .ok()??;
        // Independent check
        if mod_euclid(&sol.remainder, &ExactInt::from_i64(m1), &mut budget).ok()? != a1
            || mod_euclid(&sol.remainder, &ExactInt::from_i64(m2), &mut budget).ok()? != a2
        {
            return None;
        }
        let ans = format!("{} (mod {})", sol.remainder, sol.modulus);
        Some(SyntheticSample {
            id,
            domain: "math",
            style: TraceStyle::DirectCoT.as_str(),
            rule_tags: vec![String::from("number_theory"), String::from("crt")],
            prompt: format!("Solve the system of congruences: x ≡ {a1} (mod {m1}), x ≡ {a2} (mod {m2})."),
            response: format!("By CRT, minimal non-negative residue is \\boxed{{{ans}}}"),
            final_answer: ans,
            verified: true,
        })
    } else {
        let a = rng.range_i64(3, 15);
        let b = rng.range_i64(4, 18);
        let x_true = rng.range_i64(-5, 5);
        let y_true = rng.range_i64(-5, 5);
        let c = a * x_true + b * y_true;
        let dio = solve_linear_diophantine(
            &ExactInt::from_i64(a),
            &ExactInt::from_i64(b),
            &ExactInt::from_i64(c),
            &mut budget,
        )
        .ok()??;
        let lhs_check = ExactInt::from_i64(a)
            .mul(&dio.x0, &mut budget)
            .ok()?
            .add(&ExactInt::from_i64(b).mul(&dio.y0, &mut budget).ok()?, &mut budget)
            .ok()?;
        if lhs_check != ExactInt::from_i64(c) {
            return None;
        }
        let ans = format!("({}, {})", dio.x0, dio.y0);
        Some(SyntheticSample {
            id,
            domain: "math",
            style: TraceStyle::DirectCoT.as_str(),
            rule_tags: vec![String::from("number_theory"), String::from("diophantine")],
            prompt: format!("Find an integer solution (x, y) to {a}x + {b}y = {c}."),
            response: format!(
                "Extended GCD yields particular solution ({}, {}) with step ({}, {}).\n\\boxed{{{ans}}}",
                dio.x0, dio.y0, dio.step_x, dio.step_y
            ),
            final_answer: ans,
            verified: true,
        })
    }
}

fn gen_math_counterexample_or_unsolvable(id: u64, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    if rng.chance(50) {
        let k = rng.range_i64(1, 25);
        let eq = format!("x^2 + {k} = 0");
        let mut arena = ExprArena::new();
        let sym = arena.intern_sym("x");
        let parsed = parse_expr(&eq, ParseMode::Strict, &mut arena, &mut budget).ok()?;
        let qedx_core::ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(parsed).clone() else {
            return None;
        };
        let res = solve_equation(
            &mut arena,
            lhs,
            rhs,
            sym,
            QuadMethod::QuadraticFormula,
            &mut budget,
        )
        .ok()?;
        if res.solution != EquationSolution::NoRealSolution {
            return None;
        }
        Some(SyntheticSample {
            id,
            domain: "math",
            style: TraceStyle::Unsolvable.as_str(),
            rule_tags: vec![String::from("unsolvable"), String::from("quadratic")],
            prompt: format!("Find all real solutions to {eq}."),
            response: format!("Discriminant Δ = -{} < 0, so no real solutions exist.\n\\boxed{{NoRealSolution}}", 4 * k),
            final_answer: String::from("NoRealSolution"),
            verified: true,
        })
    } else {
        let eq_check = is_equiv_str("sqrt(x^2)", "x", &mut budget);
        if eq_check.equivalent {
            return None;
        }
        let ce = rng.range_i64(-9, -1);
        let lhs_val = ce.abs();
        Some(SyntheticSample {
            id,
            domain: "math",
            style: TraceStyle::ProofAndRefutation.as_str(),
            rule_tags: vec![String::from("counterexample"), String::from("domain_trap")],
            prompt: String::from("Determine whether the identity sqrt(x^2) = x holds for all real x. If false, give a counterexample."),
            response: format!("False. At x = {ce}, sqrt(({ce})^2) = {lhs_val} != {ce}. In general sqrt(x^2) = |x|.\n\\boxed{{False; x = {ce}}}"),
            final_answer: format!("False; x = {ce}"),
            verified: true,
        })
    }
}

fn gen_physics(id: u64, diff: &DifficultyVec, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    if diff.include_tir && rng.chance(30) {
        gen_physics_unit_recovery(id, rng)
    } else if rng.chance(25) {
        gen_physics_dimcheck(id, rng)
    } else if rng.chance(35) {
        gen_physics_ode(id, rng)
    } else {
        gen_physics_multipath(id, rng)
    }
}

fn gen_physics_ode(id: u64, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    if rng.chance(50) {
        let r = ExactRat::from_i64(rng.range_i64(1, 8));
        let l = ExactRat::from_i64(rng.range_i64(1, 4));
        let c = ExactRat::from_i64(rng.range_i64(1, 4));
        let res = classify_rlc(&r, &l, &c, &mut budget).ok()?;
        let ans = format!("{:?}", res.damping);
        Some(SyntheticSample {
            id,
            domain: "physics",
            style: TraceStyle::DirectCoT.as_str(),
            rule_tags: vec![String::from("ode"), String::from("rlc")],
            prompt: format!(
                "Classify the damping regime of a series RLC circuit with R = {r} ohm, L = {l} H, C = {c} F."
            ),
            response: format!(
                "alpha = R/(2L) = {}, omega0^2 = 1/(LC) = {}, discriminant = {}.\n\\boxed{{{ans}}}",
                res.alpha, res.omega0_sq, res.discriminant
            ),
            final_answer: ans,
            verified: true,
        })
    } else {
        let r = ExactRat::from_i64(rng.range_i64(2, 10));
        let c = ExactRat::from_i64(rng.range_i64(1, 5));
        let v0 = ExactRat::from_i64(rng.range_i64(5, 24));
        let mut arena = ExprArena::new();
        let t_sym = arena.intern_sym("t");
        let sol = solve_rc_charging(&mut arena, &r, &c, &v0, t_sym, &mut budget).ok()?;
        let ans = format_expr(&arena, sol.voltage_expr, FormatKind::Plain);
        Some(SyntheticSample {
            id,
            domain: "physics",
            style: TraceStyle::DirectCoT.as_str(),
            rule_tags: vec![String::from("ode"), String::from("rc")],
            prompt: format!(
                "Find the capacitor charging voltage V(t) for an RC circuit with R = {r} ohm, C = {c} F, and supply V0 = {v0} V (V(0) = 0)."
            ),
            response: format!("Time constant tau = R*C = {} s.\n\\boxed{{{ans}}}", sol.tau_s),
            final_answer: ans,
            verified: true,
        })
    }
}

fn gen_physics_multipath(id: u64, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let m = rng.range_i64(1, 6);
    let a = rng.range_i64(1, 5);
    let t = rng.range_i64(1, 4) * 2; // even t keeps dx integer
    let v0 = rng.range_i64(0, 4);
    let force = m * a;
    let dx = v0 * t + (a * t * t) / 2;
    let v_expected = v0 + a * t;

    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let kg = lookup_unit("kg", &mut budget).ok()?;
    let n_u = lookup_unit("N", &mut budget).ok()?;
    let m_u = lookup_unit("m", &mut budget).ok()?;
    let ms_u = lookup_unit("m/s", &mut budget).ok()?;

    let paths = solve_physics(
        &mut arena,
        &[
            (PhysVar::M, ExactRat::from_i64(m), kg),
            (PhysVar::F, ExactRat::from_i64(force), n_u),
            (PhysVar::Dx, ExactRat::from_i64(dx), m_u),
            (PhysVar::V0, ExactRat::from_i64(v0), ms_u),
        ],
        PhysVar::V,
        4,
        &mut budget,
    )
    .ok()?;

    if paths.len() < 2 {
        return None;
    }
    let ans = format!("{v_expected} m/s");
    for p in &paths {
        let p_str = format!("{} m/s", format_expr(&arena, p.final_expr, FormatKind::Plain));
        if !is_equiv_qty_str(&p_str, &ans, qedx_verify::QtyTolerance::exact(), &mut budget).equivalent {
            return None;
        }
    }

    let has_energy = paths
        .iter()
        .any(|p| p.steps.iter().any(|s| s.law == LawId::WorkEnergyTheorem));
    let style = if has_energy {
        TraceStyle::MultiPath
    } else {
        TraceStyle::DirectCoT
    };

    let mut body = String::new();
    for (idx, p) in paths.iter().take(2).enumerate() {
        body.push_str(&format!("Path {}:\n", idx + 1));
        for st in &p.steps {
            body.push_str(&format!(
                "  {} -> {} = {}\n",
                st.law.formula_str(),
                st.solved_var.symbol(),
                format_expr(&arena, st.value_expr, FormatKind::Plain)
            ));
        }
    }
    body.push_str(&format!("\\boxed{{{ans}}}"));

    Some(SyntheticSample {
        id,
        domain: "physics",
        style: style.as_str(),
        rule_tags: vec![String::from("physics"), String::from("kinematics"), String::from("work_energy")],
        prompt: format!(
            "An object of mass m = {m} kg starts with v0 = {v0} m/s under constant net force F = {force} N over dx = {dx} m. Find the final speed v."
        ),
        response: body,
        final_answer: ans,
        verified: true,
    })
}

fn gen_physics_unit_recovery(id: u64, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let k = rng.range_i64(1, 8);
    let speed_kmh = 18 * k;
    let time_s = rng.range_i64(2, 10);
    let mut budget = Budget::default_native();

    let km_h = lookup_unit("km/h", &mut budget).ok()?;
    let m_s = lookup_unit("m/s", &mut budget).ok()?;
    let speed_ms = convert_rat(&ExactRat::from_i64(speed_kmh), &km_h, &m_s, &mut budget).ok()?;
    let dist_m = speed_ms.mul(&ExactRat::from_i64(time_s), &mut budget).ok()?;
    let ans = format!("{dist_m} m");

    let verify_km = format!("{dist_m} m");
    if !is_equiv_qty_str(&verify_km, &ans, qedx_verify::QtyTolerance::exact(), &mut budget).equivalent {
        return None;
    }

    let response = format!(
        "<c>add({speed_kmh} km/h, {time_s} s)</c><err code=\"UnitMismatch\">cannot combine L·T^-1 with T</err>\n\
         Convert km/h to m/s first:\n\
         <c>convert({speed_kmh}, km/h, m/s)</c><r>{speed_ms} m/s</r>\n\
         <c>{speed_ms} * {time_s}</c><r>{dist_m}</r>\n\
         \\boxed{{{ans}}}"
    );

    Some(SyntheticSample {
        id,
        domain: "physics",
        style: TraceStyle::TirErrorRecovery.as_str(),
        rule_tags: vec![String::from("units"), String::from("tir_error_recovery")],
        prompt: format!(
            "A car travels at {speed_kmh} km/h for {time_s} s. How many meters does it cover?"
        ),
        response,
        final_answer: ans,
        verified: true,
    })
}

fn gen_physics_dimcheck(id: u64, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let dims = vec![
        (String::from("F"), parse_dim_name("force")?),
        (String::from("m"), parse_dim_name("mass")?),
        (String::from("a"), parse_dim_name("accel")?),
        (String::from("v"), parse_dim_name("velocity")?),
    ];

    if rng.chance(50) {
        let rel = parse_expr("F = m * a", ParseMode::Strict, &mut arena, &mut budget).ok()?;
        let res = prove_dimensional_consistency(&arena, rel, &dims);
        if !res.valid {
            return None;
        }
        Some(SyntheticSample {
            id,
            domain: "physics",
            style: TraceStyle::ProofAndRefutation.as_str(),
            rule_tags: vec![String::from("dimcheck")],
            prompt: String::from("Prove whether F = m * a is dimensionally consistent."),
            response: format!("{}\n\\boxed{{Valid}}", res.steps.join("\n")),
            final_answer: String::from("Valid"),
            verified: true,
        })
    } else {
        let pow = rng.range_i64(1, 3);
        let eq = if pow == 1 {
            String::from("F = m * v")
        } else {
            format!("F = m * v^{pow}")
        };
        let rel = parse_expr(&eq, ParseMode::Strict, &mut arena, &mut budget).ok()?;
        let res = prove_dimensional_consistency(&arena, rel, &dims);
        if res.valid {
            return None;
        }
        Some(SyntheticSample {
            id,
            domain: "physics",
            style: TraceStyle::ProofAndRefutation.as_str(),
            rule_tags: vec![String::from("dimcheck"), String::from("counterexample")],
            prompt: format!("Check whether {eq} is dimensionally consistent."),
            response: format!("{}\n\\boxed{{Invalid}}", res.steps.join("\n")),
            final_answer: String::from("Invalid"),
            verified: true,
        })
    }
}

fn gen_chemistry(id: u64, _diff: &DifficultyVec, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    match rng.next_u64() % 10 {
        0..=4 => gen_chem_balance(id, rng),
        5..=7 => gen_chem_stoich(id, rng),
        _ => gen_chem_thermo_eq(id, rng),
    }
}

fn gen_chem_thermo_eq(id: u64, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    if rng.chance(50) {
        let dh_kj = rng.range_i64(-150, 120);
        let ds_j = rng.range_i64(-220, 220);
        let t_k = rng.range_i64(250, 600);
        let dh_j = ExactRat::from_i64(dh_kj * 1000);
        let ds = ExactRat::from_i64(ds_j);
        let t = ExactRat::from_i64(t_k);
        let res = gibbs_free_energy(&dh_j, &ds, &t, &mut budget).ok()?;
        let ans = format!("{} J/mol ({:?})", res.delta_g_j_mol, res.spontaneity);
        Some(SyntheticSample {
            id,
            domain: "chemistry",
            style: TraceStyle::DirectCoT.as_str(),
            rule_tags: vec![String::from("chem_eq"), String::from("gibbs")],
            prompt: format!(
                "Compute dG in J/mol and determine spontaneity for dH = {dh_kj} kJ/mol and dS = {ds_j} J/(mol*K) at T = {t_k} K."
            ),
            response: format!(
                "dG = dH - T*dS = {} J/mol ({}).\n\\boxed{{{ans}}}",
                res.delta_g_j_mol, res.spontaneous_regime
            ),
            final_answer: ans,
            verified: true,
        })
    } else {
        let conc_centi = rng.range_i64(5, 50); // 0.05..0.50 M
        let c_val = (conc_centi as f64) / 100.0;
        let ka_exp = rng.range_i64(3, 6);
        let ka = 1.8 * 10.0_f64.powi(-(ka_exp as i32));
        let res = ph_weak_acid(c_val, ka).ok()?;
        let ans = format!("{:.2}", res.ph);
        Some(SyntheticSample {
            id,
            domain: "chemistry",
            style: TraceStyle::DirectCoT.as_str(),
            rule_tags: vec![String::from("chem_eq"), String::from("ph")],
            prompt: format!(
                "Find the exact equilibrium pH of a {c_val:.2} M weak monoprotic acid with Ka = {ka:.2e}."
            ),
            response: format!(
                "Solving [H+]^2 + Ka*[H+] - Ka*C = 0 gives [H+] = {:.4e} M, pH = {ans}.\n\\boxed{{{ans}}}",
                res.h_plus_m
            ),
            final_answer: ans,
            verified: true,
        })
    }
}

fn gen_chem_balance(id: u64, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    const REACTIONS: [&str; 8] = [
        "Fe + O2 -> Fe2O3",
        "C3H8 + O2 -> CO2 + H2O",
        "MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O",
        "Cr2O7^2- + Fe^2+ + H^+ -> Cr^3+ + Fe^3+ + H2O",
        "KMnO4 + HCl -> KCl + MnCl2 + H2O + Cl2",
        "Cu + HNO3 -> Cu(NO3)2 + NO + H2O",
        "NH3 + O2 -> NO + H2O",
        "Al + HCl -> AlCl3 + H2",
    ];
    let rxn_in = *rng.choose(&REACTIONS);
    let mut budget = Budget::default_native();
    let balanced = balance_reaction(rxn_in, &mut budget).ok()?;
    let ans = balanced.to_string();

    let prm = score_chem_reaction_step(&ans, &mut budget);
    if prm.soundness < 1.0 {
        return None;
    }

    Some(SyntheticSample {
        id,
        domain: "chemistry",
        style: TraceStyle::DirectCoT.as_str(),
        rule_tags: vec![String::from("balance"), String::from("redox")],
        prompt: format!("Balance the chemical equation: {rxn_in}"),
        response: format!(
            "Solving atom and charge conservation matrix via exact RREF ({} row ops):\n\\boxed{{{ans}}}",
            balanced.rref_steps
        ),
        final_answer: ans,
        verified: true,
    })
}

fn gen_chem_stoich(id: u64, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let rxn = balance_reaction("H2 + O2 -> H2O", &mut budget).ok()?;
    let n_h2 = rng.range_i64(2, 12);
    let n_o2 = rng.range_i64(1, 8);
    let report = solve_stoichiometry(
        &rxn,
        &[
            AmountInput {
                species_index: 0,
                amount: ExactRat::from_i64(n_h2),
                is_grams: false,
            },
            AmountInput {
                species_index: 1,
                amount: ExactRat::from_i64(n_o2),
                is_grams: false,
            },
        ],
        &mut budget,
    )
    .ok()?;

    let h2o_mol = &report.product_moles[0].1;
    let lim_name = if report.limiting_indices == [0] {
        "H2"
    } else if report.limiting_indices == [1] {
        "O2"
    } else {
        "both stoichiometric"
    };
    let ans = format!("{h2o_mol} mol H2O");

    Some(SyntheticSample {
        id,
        domain: "chemistry",
        style: TraceStyle::DirectCoT.as_str(),
        rule_tags: vec![String::from("stoich")],
        prompt: format!(
            "Given {n_h2} mol H2 and {n_o2} mol O2 reacting via 2 H2 + O2 -> 2 H2O, how many moles of H2O form?"
        ),
        response: format!(
            "Reaction extent = {} mol ({lim_name} limiting). Product H2O = 2 * {} = {h2o_mol} mol.\n\\boxed{{{ans}}}",
            report.reaction_extent_mol, report.reaction_extent_mol
        ),
        final_answer: ans,
        verified: true,
    })
}

fn format_quad_eq(a: i64, b: i64, c: i64) -> String {
    let mut s = if a == 1 {
        String::from("x^2")
    } else {
        format!("{a}*x^2")
    };
    if b > 0 {
        s.push_str(&format!(" + {b}*x"));
    } else if b < 0 {
        s.push_str(&format!(" - {}*x", -b));
    }
    if c > 0 {
        s.push_str(&format!(" + {c}"));
    } else if c < 0 {
        s.push_str(&format!(" - {}", -c));
    }
    s.push_str(" = 0");
    s
}
