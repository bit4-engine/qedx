use qedx_chem::balance_reaction;
use qedx_core::linalg::{ExactMatrix, LinearSolution, solve_linear_system};
use qedx_core::{
    Budget, EquationSolution, ExactRat, ExprArena, ExprNode, QuadMethod, RelOp, solve_equation,
};
use qedx_parse::{ParseMode, parse_expr};
use qedx_units::{convert_rat, lookup_unit};
use qedx_verify::{QtyTolerance, is_equiv_qty_str};

use crate::config::{DifficultyVec, SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{build_sample, fmt_linear, fmt_quad, fmt_shift, pick_var};
use crate::rng::SplitMix64;

pub fn gen_adversarial(
    id: u64,
    tier: u8,
    diff_cfg: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match rng.next_u64() % 10 {
        0..=2 => gen_adv_distractor(id, tier, rng),
        3..=5 => gen_adv_unsolvable_mismatch(id, tier, rng),
        6..=8 => gen_adv_backtrack(id, tier, rng),
        _ => {
            if matches!(trace_mode, TraceMode::Tir | TraceMode::Mixed) && diff_cfg.include_tir {
                gen_adv_tir_recovery(id, tier, rng)
            } else {
                gen_adv_backtrack(id, tier, rng)
            }
        }
    }
}

pub fn gen_adv_distractor(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    if rng.chance(50) {
        let v0 = rng.range_i64(2, 35);
        let a = rng.range_i64(1, 14);
        let t = rng.range_i64(2, 20);
        let distractor_mass = rng.range_i64(3, 120);
        let distractor_temp = rng.range_i64(260, 380);
        let v = v0 + a * t;
        let ans = format!("{v} m/s");
        if !is_equiv_qty_str(&format!("{} m/s", v0 + a * t), &ans, QtyTolerance::exact(), &mut budget).equivalent {
            return None;
        }
        let steps = format!(
            "Identify relevant quantities: v0 = {v0} m/s, a = {a} m/s^2, t = {t} s\n\
             unused: mass m = {distractor_mass} kg and T = {distractor_temp} K do not enter constant-acceleration velocity\n\
             v = v0 + a*t = {v0} + {a}*{t} = {ans}"
        );
        Some(build_sample(
            id,
            "physics",
            "adv_distractor",
            tier.clamp(2, 3),
            TraceStyle::DirectCoT,
            0,
            vec![String::from("distractor"), String::from("kinematics")],
            format!(
                "A {distractor_mass} kg cart at ambient temperature {distractor_temp} K moves with initial velocity v0 = {v0} m/s and constant acceleration a = {a} m/s^2 for t = {t} s. Find final velocity v."
            ),
            steps,
            ans,
            rng,
        ))
    } else {
        let v_sym = pick_var(rng);
        let r = rng.range_i64(-20, 20);
        let a = rng.range_i64(2, 14);
        let c = rng.range_i64(1, 18);
        let rhs = a * r + c;
        let unused_k = rng.range_i64(10, 500);
        let ans = r.to_string();
        let lin = fmt_linear(a, c, v_sym);
        let steps = format!(
            "unused: auxiliary parameter k = {unused_k} does not appear in {lin} = {rhs}\n\
             Subtract {c}: {a}*{v_sym} = {}\n\
             Divide by {a}: {v_sym} = {r}",
            rhs - c
        );
        Some(build_sample(
            id,
            "math",
            "adv_distractor",
            2,
            TraceStyle::DirectCoT,
            1,
            vec![String::from("distractor"), String::from("algebra")],
            format!("Given auxiliary constant k = {unused_k}, solve {lin} = {rhs} for {v_sym}."),
            steps,
            ans,
            rng,
        ))
    }
}

pub fn gen_adv_unsolvable_mismatch(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let v_sym = pick_var(rng);
    match rng.next_u64() % 5 {
        0 => {
            // General Δ < 0 quadratic: a*v^2 + b*v + c = 0 with 4*a*c > b^2
            let a = rng.range_i64(1, 6);
            let h = rng.range_i64(-10, 10);
            let k = rng.range_i64(1, 30);
            // a*(v - h)^2 + k = 0 => a*v^2 - 2ah*v + (a*h^2 + k) = 0
            let b = -2 * a * h;
            let c = a * h * h + k;
            let eq = format!("{} = 0", fmt_quad(a, b, c, v_sym));
            let mut arena = ExprArena::new();
            let sym = arena.intern_sym(v_sym);
            let p = parse_expr(&eq, ParseMode::Strict, &mut arena, &mut budget).ok()?;
            let ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(p).clone() else {
                return None;
            };
            let res = solve_equation(&mut arena, lhs, rhs, sym, QuadMethod::QuadraticFormula, &mut budget).ok()?;
            if res.solution != EquationSolution::NoRealSolution {
                return None;
            }
            let disc = b * b - 4 * a * c;
            let steps = format!("Discriminant Delta = ({b})^2 - 4*({a})*({c}) = {disc} < 0; no real roots exist.");
            Some(build_sample(
                id,
                "math",
                "adv_unsolvable_mismatch",
                tier.min(3),
                TraceStyle::Unsolvable,
                0,
                vec![String::from("unsolvable"), String::from("empty_set")],
                format!("Find all real solutions to {eq}."),
                steps,
                String::from("NoRealSolution (empty set)"),
                rng,
            ))
        }
        1 => {
            // Dynamic inconsistent linear system: rows [p, q] and [m*p, m*q] with mismatched RHS
            let p = rng.range_i64(1, 7);
            let q = rng.range_i64(-7, 7);
            if q == 0 {
                return None;
            }
            let m = rng.range_i64(2, 5);
            let k = rng.range_i64(-12, 12);
            let err = rng.range_i64(1, 9);
            let b2 = m * k + err;
            let a = ExactMatrix::new(
                2,
                2,
                vec![
                    ExactRat::from_i64(p),
                    ExactRat::from_i64(q),
                    ExactRat::from_i64(m * p),
                    ExactRat::from_i64(m * q),
                ],
            )
            .ok()?;
            let b = vec![ExactRat::from_i64(k), ExactRat::from_i64(b2)];
            let LinearSolution::NoSolution = solve_linear_system(&a, &b, &mut budget).ok()? else {
                return None;
            };
            let steps = format!(
                "Row operation R2 <- R2 - {m}*R1 on [[{p}, {q}, {k}], [{}, {}, {b2}]] yields [0, 0 | {err}]\n\
                 Contradiction 0 = {err} != 0 => inconsistent system.",
                m * p,
                m * q
            );
            Some(build_sample(
                id,
                "math",
                "adv_unsolvable_mismatch",
                3,
                TraceStyle::Unsolvable,
                1,
                vec![String::from("unsolvable"), String::from("linalg")],
                format!("Solve [[{p}, {q}], [{}, {}]] * x = [{k}, {b2}].", m * p, m * q),
                steps,
                String::from("NoSolution (inconsistent)"),
                rng,
            ))
        }
        2 => {
            // Dynamic singular 2x2 matrix inverse
            let p = rng.range_i64(1, 9);
            let q = rng.range_i64(-9, 9);
            let m = rng.range_i64(2, 7);
            let mat = ExactMatrix::new(
                2,
                2,
                vec![
                    ExactRat::from_i64(p),
                    ExactRat::from_i64(q),
                    ExactRat::from_i64(m * p),
                    ExactRat::from_i64(m * q),
                ],
            )
            .ok()?;
            if !mat.det(&mut budget).ok()?.is_zero() || mat.inverse(&mut budget).ok()?.is_some() {
                return None;
            }
            let steps = format!(
                "det(A) = ({p})*({}) - ({q})*({}) = 0\n\
                 Zero determinant implies linearly dependent rows; matrix is singular.",
                m * q,
                m * p
            );
            Some(build_sample(
                id,
                "math",
                "adv_unsolvable_mismatch",
                2,
                TraceStyle::Unsolvable,
                2,
                vec![String::from("unsolvable"), String::from("linalg"), String::from("det")],
                format!("Compute the inverse of A = [[{p}, {q}], [{}, {}]], or state why it does not exist.", m * p, m * q),
                steps,
                String::from("Singular (no inverse)"),
                rng,
            ))
        }
        3 => {
            const INCOMPAT_PAIRS: [(&str, &str); 10] = [
                ("m/s", "s"),
                ("kg", "m"),
                ("N", "J"),
                ("Pa", "K"),
                ("mol", "s"),
                ("W", "N"),
                ("km/h", "kg"),
                ("m^2", "m^3"),
                ("J", "s"),
                ("m/s^2", "m"),
            ];
            let (u1_s, u2_s) = *rng.choose(&INCOMPAT_PAIRS);
            let v1 = rng.range_i64(2, 250);
            let v2 = rng.range_i64(2, 250);
            let u1 = lookup_unit(u1_s, &mut budget).ok()?;
            let u2 = lookup_unit(u2_s, &mut budget).ok()?;
            if u1.dim == u2.dim {
                return None;
            }
            let steps = format!(
                "Dimension of {v1} {u1_s} is [{}]\n\
                 Dimension of {v2} {u2_s} is [{}]\n\
                 Incompatible SI dimensions cannot be added.",
                u1.dim, u2.dim
            );
            Some(build_sample(
                id,
                "physics",
                "adv_unsolvable_mismatch",
                2,
                TraceStyle::Unsolvable,
                3,
                vec![String::from("UnitMismatch"), String::from("units")],
                format!("Evaluate the quantity expression {v1} {u1_s} + {v2} {u2_s}."),
                steps,
                String::from("UnitMismatch (undefined)"),
                rng,
            ))
        }
        _ => {
            let n = rng.range_i64(1, 10);
            let (rxn, reason) = match rng.next_u64() % 4 {
                0 => (
                    format!("C{n}H{} + O2 -> CO2 + N2", 2 * n + 2),
                    "Nitrogen (N) appears on RHS (N2) with 0 atoms on LHS, and Hydrogen (H) has 0 atoms on RHS.",
                ),
                1 => (
                    String::from("Fe + O2 -> Fe2O3 + S"),
                    "Sulfur (S) appears on RHS with 0 atoms on LHS.",
                ),
                2 => (
                    String::from("H2O -> H2 + CO2"),
                    "Carbon (C) appears on RHS (CO2) with 0 atoms on LHS (H2O).",
                ),
                _ => (
                    String::from("NaCl + H2O -> KCl + NaOH"),
                    "Potassium (K) appears on RHS (KCl) with 0 atoms on LHS.",
                ),
            };
            if balance_reaction(&rxn, &mut budget).is_ok() {
                return None;
            }
            let steps = format!("{reason}\nPositive integer stoichiometric balancing is impossible.");
            Some(build_sample(
                id,
                "chemistry",
                "adv_unsolvable_mismatch",
                2,
                TraceStyle::Unsolvable,
                4,
                vec![String::from("Unbalanceable"), String::from("balance")],
                format!("Balance the chemical equation {rxn}, or prove why it cannot be balanced."),
                steps,
                String::from("Unbalanceable"),
                rng,
            ))
        }
    }
}

pub fn gen_adv_backtrack(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let v_sym = pick_var(rng);
    match rng.next_u64() % 4 {
        0 => {
            let r1 = rng.range_i64(-15, 10);
            let r2 = r1 + rng.range_i64(2, 12);
            let b = -(r1 + r2);
            let c = r1 * r2;
            let wrong = r1 + 1;
            let val_wrong = wrong * wrong + b * wrong + c;
            if val_wrong == 0 {
                return None;
            }
            let quad_s = fmt_quad(1, b, c, v_sym);
            let ans = format!("{r1}, {r2}");
            let f1 = fmt_shift(v_sym, r1);
            let f2 = fmt_shift(v_sym, r2);
            let steps = format!(
                "Attempt trial root {v_sym} = {wrong}: substitute into {quad_s} => {} + ({}) + ({c}) = {val_wrong} != 0 -> backtrack!\n\
                 Factor instead: sum = {}, product = {c} => ({f1})({f2}) = 0\n\
                 Verify: {v_sym} = {r1}, {r2} both yield 0.",
                wrong * wrong,
                b * wrong,
                r1 + r2
            );
            Some(build_sample(
                id,
                "math",
                "adv_backtrack",
                tier.clamp(2, 4),
                TraceStyle::Backtrack,
                0,
                vec![String::from("backtrack"), String::from("quadratic")],
                format!("Solve {quad_s} = 0 for {v_sym}."),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            let a = rng.range_i64(1, 5);
            let k = rng.range_i64(1, 20);
            let m = rng.range_i64(2, 14);
            let rhs_sq = m * m;
            let lin = fmt_linear(a, k, v_sym);
            let cand_rat = ExactRat::new(
                qedx_core::ExactInt::from_i64(rhs_sq - k),
                qedx_core::ExactInt::from_i64(a),
                &mut budget,
            )
            .ok()?;
            let ans = String::from("NoRealSolution");
            let steps = format!(
                "Square both sides gives candidate {lin} = {rhs_sq} => {v_sym} = {cand_rat}.\n\
                 Check candidate in original equation: sqrt({rhs_sq}) = {m} != -{m} (extraneous root -> backtrack!).\n\
                 Principal square root is always >= 0, so it cannot equal -{m}."
            );
            Some(build_sample(
                id,
                "math",
                "adv_backtrack",
                tier.max(3),
                TraceStyle::Backtrack,
                1,
                vec![String::from("backtrack"), String::from("extraneous_root")],
                format!("Find all real solutions to sqrt({lin}) = -{m}."),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            let kmh = 18 * rng.range_i64(2, 16);
            let t_s = rng.range_i64(3, 45);
            let u_kmh = lookup_unit("km/h", &mut budget).ok()?;
            let u_ms = lookup_unit("m/s", &mut budget).ok()?;
            let v_ms = convert_rat(&ExactRat::from_i64(kmh), &u_kmh, &u_ms, &mut budget).ok()?;
            let dist = v_ms.mul(&ExactRat::from_i64(t_s), &mut budget).ok()?;
            let ans = format!("{dist} m");
            let steps = format!(
                "Naive product {kmh} * {t_s} mixes km/h and s -> dimension mismatch (backtrack!).\n\
                 Convert speed first: {kmh} km/h = {v_ms} m/s.\n\
                 Now dimensions match [L*T^-1] * [T] = [L]: d = {v_ms} * {t_s} = {ans}"
            );
            Some(build_sample(
                id,
                "physics",
                "adv_backtrack",
                2,
                TraceStyle::Backtrack,
                2,
                vec![String::from("backtrack"), String::from("units")],
                format!("A train moves at {kmh} km/h for {t_s} s. How many meters does it travel?"),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            let k = rng.range_i64(1, 9);
            let ce = rng.range_i64(-25, -1);
            let abs_v = (k * ce).abs();
            let kv = fmt_linear(k, 0, v_sym);
            let inner_sq = if k == 1 {
                format!("{v_sym}^2")
            } else {
                format!("({kv})^2")
            };
            let steps = format!(
                "Checking claim sqrt({inner_sq}) = {kv} for positive {v_sym} = 2 works ({} = {}), which could mislead.\n\
                 Backtrack and test negative {v_sym} = {ce}: sqrt(({})^2) = {abs_v} != {}.\n\
                 Correct identity over all real {v_sym} is sqrt({inner_sq}) = |{kv}|.",
                2 * k,
                2 * k,
                k * ce,
                k * ce
            );
            Some(build_sample(
                id,
                "math",
                "adv_backtrack",
                2,
                TraceStyle::Backtrack,
                3,
                vec![String::from("backtrack"), String::from("domain_trap")],
                format!("Is sqrt({inner_sq}) = {kv} true for all real {v_sym}? Verify carefully."),
                steps,
                format!("False (counterexample: {v_sym} = {ce})"),
                rng,
            ))
        }
    }
}

pub fn gen_adv_tir_recovery(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let k = rng.range_i64(1, 15);
    let speed_kmh = 18 * k;
    let time_s = rng.range_i64(2, 30);
    let mut budget = Budget::default_native();
    let km_h = lookup_unit("km/h", &mut budget).ok()?;
    let m_s = lookup_unit("m/s", &mut budget).ok()?;
    let s_unit = lookup_unit("s", &mut budget).ok()?;
    let speed_ms = convert_rat(&ExactRat::from_i64(speed_kmh), &km_h, &m_s, &mut budget).ok()?;
    let dist_m = speed_ms.mul(&ExactRat::from_i64(time_s), &mut budget).ok()?;
    let ans = format!("{dist_m} m");

    let steps = format!(
        "<c>add({speed_kmh} km/h, {time_s} s)</c><err code=\"UnitMismatch\">cannot combine {} with {}</err>\n\
         Convert km/h to m/s first:\n\
         <c>convert({speed_kmh}, km/h, m/s)</c><r>{speed_ms} m/s</r>\n\
         <c>{speed_ms} * {time_s}</c><r>{dist_m}</r>",
        km_h.dim, s_unit.dim
    );
    Some(build_sample(
        id,
        "physics",
        "adv_tir_recovery",
        tier.clamp(2, 3),
        TraceStyle::TirErrorRecovery,
        0,
        vec![String::from("tir_error_recovery"), String::from("units")],
        format!("A car travels at {speed_kmh} km/h for {time_s} s. How many meters does it cover?"),
        steps,
        ans,
        rng,
    ))
}
