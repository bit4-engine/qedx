use qedx_chem::{AmountInput, balance_reaction, solve_stoichiometry};
use qedx_core::{
    Budget, EquationSolution, ExactInt, ExactRat, ExprArena, ExprNode, QuadMethod, RelOp, diff,
    solve_equation_complex, substitute,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_phys::{
    IdealGasQuery, classify_rlc, heat_transfer, solve_ideal_gas,
};
use qedx_units::{convert_rat, lookup_unit};

use crate::config::{SyntheticSample, TraceStyle};
use crate::format_helpers::build_sample;
use crate::rng::SplitMix64;

pub fn gen_cross_domain(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match rng.next_u64() % 4 {
        0 => gen_cross_chem_to_gas(id, tier, rng),
        1 => gen_cross_chem_to_thermo(id, tier, rng),
        2 => gen_cross_phys_to_complex(id, tier, rng),
        _ => gen_cross_unit_phys_calc(id, tier, rng),
    }
}

pub(crate) fn gen_cross_chem_to_gas(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    // Chem stoich (n_H2, n_O2 or Al + HCl -> H2 gas) -> PV = nRT
    let mut budget = Budget::default_native();
    let bal = balance_reaction("Al + HCl -> AlCl3 + H2", &mut budget).ok()?;
    let n_al = rng.range_i64(2, 40);
    let n_hcl = rng.range_i64(4, 120);
    let rep = solve_stoichiometry(
        &bal,
        &[
            AmountInput {
                species_index: 0,
                amount: ExactRat::from_i64(n_al),
                is_grams: false,
            },
            AmountInput {
                species_index: 1,
                amount: ExactRat::from_i64(n_hcl),
                is_grams: false,
            },
        ],
        &mut budget,
    )
    .ok()?;
    let n_h2 = rep.product_moles[1].1.clone();
    if n_h2.is_zero() {
        return None;
    }

    let t_k = rng.range_i64(260, 520);
    let vol_l = rng.range_i64(5, 250);
    let vol_m3 = ExactRat::new(ExactInt::from_i64(vol_l), ExactInt::from_i64(1000), &mut budget).ok()?;
    let mol_u = lookup_unit("mol", &mut budget).ok()?;
    let m3_u = lookup_unit("m^3", &mut budget).ok()?;
    let k_u = lookup_unit("K", &mut budget).ok()?;
    let (p_pa, _) = solve_ideal_gas(
        &IdealGasQuery {
            p: None,
            v: Some((vol_m3.clone(), m3_u)),
            n: Some((n_h2.clone(), mol_u)),
            t: Some((ExactRat::from_i64(t_k), k_u)),
        },
        &mut budget,
    )
    .ok()?;
    let ans = format!("{:.2} Pa", p_pa.to_f64_approx());
    let steps = format!(
        "Step 1 (Chemistry): {bal}\n\
         Extents: Al => {n_al}/2, HCl => {n_hcl}/6 => extent xi = {} mol\n\
         Moles of H2 gas formed = 3 * xi = {n_h2} mol\n\
         Step 2 (Units): V = {vol_l} L = {vol_m3} m^3\n\
         Step 3 (Physics): P = n*R*T/V = ({n_h2}) * 8.3144626 * {t_k} / ({vol_m3}) = {ans}",
        rep.reaction_extent_mol
    );
    Some(build_sample(
        id,
        "physics",
        "cross_chem_to_gas",
        tier.max(4),
        TraceStyle::DirectCoT,
        0,
        vec![String::from("cross_domain"), String::from("stoich"), String::from("ideal_gas")],
        format!(
            "{n_al} mol Al reacts with {n_hcl} mol HCl (Al + HCl -> AlCl3 + H2). Collected H2 gas fills a {vol_l} L vessel at {t_k} K. Find the exact gas pressure in Pa."
        ),
        steps,
        ans,
        rng,
    ))
}

pub(crate) fn gen_cross_chem_to_thermo(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let bal = balance_reaction("CH4 + O2 -> CO2 + H2O", &mut budget).ok()?;
    let n_ch4 = rng.range_i64(1, 30);
    let n_o2 = rng.range_i64(2, 90);
    let rep = solve_stoichiometry(
        &bal,
        &[
            AmountInput {
                species_index: 0,
                amount: ExactRat::from_i64(n_ch4),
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
    let xi = &rep.reaction_extent_mol;
    let q_j = xi.mul(&ExactRat::from_i64(890_000), &mut budget).ok()?;
    let m_water = ExactRat::from_i64(rng.range_i64(20, 800));
    let c_water = ExactRat::from_i64(4184);
    let cap = heat_transfer(&m_water, &c_water, &ExactRat::one(), &mut budget).ok()?;
    let dt = q_j.div(&cap, &mut budget).ok()?;
    let ans = format!("{:.3} K", dt.to_f64_approx());
    let steps = format!(
        "Step 1 (Chem): {bal}; CH4: {n_ch4}/1, O2: {n_o2}/2 => extent xi = {xi} mol\n\
         Step 2 (Heat): Q = xi * 890000 J/mol = {q_j} J\n\
         Step 3 (Calorimetry): delta_T = Q / (m * c) = ({q_j}) / ({m_water} * 4184) = {ans}"
    );
    Some(build_sample(
        id,
        "chemistry",
        "cross_chem_to_thermo",
        tier.max(4),
        TraceStyle::DirectCoT,
        0,
        vec![String::from("cross_domain"), String::from("stoich"), String::from("heat_transfer")],
        format!(
            "Burning {n_ch4} mol CH4 with {n_o2} mol O2 (dH_comb = -890 kJ/mol rxn) heats {m_water} kg of water (c = 4184 J/(kg*K)). Find the temperature rise delta_T in K."
        ),
        steps,
        ans,
        rng,
    ))
}

pub(crate) fn gen_cross_phys_to_complex(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let r_i = rng.range_i64(1, 80);
    let l_i = rng.range_i64(1, 40);
    let c_i = rng.range_i64(1, 25);
    let r = ExactRat::from_i64(r_i);
    let l = ExactRat::from_i64(l_i);
    let c = ExactRat::from_i64(c_i);
    let rlc = classify_rlc(&r, &l, &c, &mut budget).ok()?;

    // Multiply L*s^2 + R*s + 1/C = 0 by C => (L*C)*s^2 + (R*C)*s + 1 = 0
    let lc = l_i * c_i;
    let rc = r_i * c_i;
    let mut arena = ExprArena::new();
    let s = arena.intern_sym("s");
    let eq_s = format!("{lc}*s^2 + {rc}*s + 1 = 0");
    let parsed = parse_expr(&eq_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let ExprNode::Rel(RelOp::Eq, lhs, rhs) = arena.node(parsed).clone() else {
        return None;
    };
    let solved = solve_equation_complex(&mut arena, lhs, rhs, s, QuadMethod::QuadraticFormula, &mut budget).ok()?;
    let EquationSolution::Roots(roots) = solved.solution else {
        return None;
    };
    let r_str = roots
        .iter()
        .map(|&id| format_expr(&arena, id, FormatKind::Plain))
        .collect::<Vec<_>>()
        .join(", ");
    let ans = format!("{:?}; s in {{{r_str}}}", rlc.damping);
    let steps = format!(
        "Step 1 (ODE Characteristic): {l_i}*s^2 + {r_i}*s + 1/{c_i} = 0 => {eq_s}\n\
         Step 2 (Physics Damping): alpha = {}, omega0^2 = {}, Delta = {} => {:?}\n\
         Step 3 (Complex/Real Roots): s = {r_str}",
        rlc.alpha, rlc.omega0_sq, rlc.discriminant, rlc.damping
    );
    Some(build_sample(
        id,
        "physics",
        "cross_phys_to_complex",
        tier.max(4),
        TraceStyle::DirectCoT,
        0,
        vec![String::from("cross_domain"), String::from("rlc"), String::from("complex_roots")],
        format!("Given series RLC circuit R = {r} ohm, L = {l} H, C = {c} F, classify damping and solve characteristic roots s."),
        steps,
        ans,
        rng,
    ))
}

pub(crate) fn gen_cross_unit_phys_calc(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let t = arena.intern_sym("t");
    let a_c = rng.range_i64(1, 15);
    let b_c = rng.range_i64(1, 25);
    let c0 = rng.range_i64(1, 50);
    let mass_g = rng.range_i64(1, 40) * 100;
    let t0 = rng.range_i64(1, 25);

    let g_u = lookup_unit("g", &mut budget).ok()?;
    let kg_u = lookup_unit("kg", &mut budget).ok()?;
    let m_kg = convert_rat(&ExactRat::from_i64(mass_g), &g_u, &kg_u, &mut budget).ok()?;

    let pos_s = format!("{a_c}*t^3 + {b_c}*t^2 + {c0}");
    let pos_id = parse_expr(&pos_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
    let vel_id = diff(&mut arena, pos_id, t, &mut budget).ok()?;
    let acc_id = diff(&mut arena, vel_id, t, &mut budget).ok()?;

    let t0_id = arena.int(t0, &mut budget).ok()?;
    let acc_val_id = substitute(&mut arena, acc_id, t, t0_id, &mut budget).ok()?;
    let acc_simp = qedx_core::simplify(&mut arena, acc_val_id, &mut budget).ok()?.final_expr;
    let acc_str = format_expr(&arena, acc_simp, FormatKind::Plain);
    let acc_num = acc_str.parse::<i64>().ok()?;
    let force_n = m_kg.mul(&ExactRat::from_i64(acc_num), &mut budget).ok()?;

    let ans = format!("{force_n} N");
    let steps = format!(
        "Step 1 (Units): m = {mass_g} / 1000 = {m_kg} kg\n\
         Step 2 (Calculus): v(t) = {}, a(t) = {}\n\
         Evaluate acceleration at t = {t0} s: a = {acc_num} m/s^2\n\
         Step 3 (Newton's 2nd Law): F = ({m_kg}) * ({acc_num}) = {ans}",
        format_expr(&arena, vel_id, FormatKind::Plain),
        format_expr(&arena, acc_id, FormatKind::Plain),
    );
    Some(build_sample(
        id,
        "physics",
        "cross_unit_phys_calc",
        tier.clamp(3, 5),
        TraceStyle::DirectCoT,
        0,
        vec![String::from("cross_domain"), String::from("units"), String::from("diff"), String::from("physics")],
        format!("A {mass_g} g particle moves along x(t) = {pos_s} (m). Find the net force at t = {t0} s."),
        steps,
        ans,
        rng,
    ))
}
