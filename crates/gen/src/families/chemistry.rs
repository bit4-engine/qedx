use qedx_chem::{
    AmountInput, BalancedReaction, arrhenius_rate_ratio, balance_reaction, buffer_ph, element_by_z,
    faraday_electrolysis, gibbs_free_energy, kinetics_conc, kinetics_half_life, molar_mass,
    molar_solubility_ksp, nernst_potential, parse_smiles_formula, ph_strong_acid, ph_weak_acid,
    solve_hess_law, solve_ice_ab_to_cd, solve_stoichiometry,
};
use qedx_core::{Budget, ExactRat};

use crate::config::{DifficultyVec, SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{build_sample, fmt_exact_decimal, should_emit_tir};
use crate::rng::SplitMix64;

pub fn gen_chemistry(
    id: u64,
    tier: u8,
    _diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match rng.next_u64() % 5 {
        0 => gen_chem_balance_dense(id, tier, trace_mode, rng),
        1 => gen_chem_stoich_dense(id, tier, rng),
        2 => gen_chem_ph_buffer_ksp(id, tier, rng),
        3 => gen_chem_thermo_kinetics(id, tier, rng),
        _ => gen_chem_advanced_v06(id, tier, trace_mode, rng),
    }
}

pub fn gen_chem_advanced_v06(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            // ICE equilibrium A + B <-> C + D
            let c0_a = (rng.range_i64(2, 40) as f64) / 10.0;
            let c0_b = (rng.range_i64(2, 40) as f64) / 10.0;
            let c0_c = if rng.chance(25) {
                (rng.range_i64(1, 10) as f64) / 10.0
            } else {
                0.0
            };
            let kc = (rng.range_i64(1, 50) as f64) * 0.5;
            let res = solve_ice_ab_to_cd(c0_a, c0_b, c0_c, 0.0, kc).ok()?;
            let q_eq = (res.eq_c * res.eq_d) / (res.eq_a * res.eq_b);
            if (q_eq - kc).abs() > 1e-4 * kc.max(1.0) {
                return None;
            }
            let ans = format!("[C]_eq = {:.4} M", res.eq_c);
            let steps = format!(
                "ICE table for A + B <-> C + D:\n\
                 Initial: [A]={c0_a:.2} M, [B]={c0_b:.2} M, [C]={c0_c:.2} M, [D]=0.00 M\n\
                 Equilibrium: ({c0_c:.2} + x)*x / (({c0_a:.2} - x)*({c0_b:.2} - x)) = {kc:.2}\n\
                 Physical root x = {:.4} M -> [A]={:.4} M, [B]={:.4} M, {ans}, [D]={:.4} M",
                res.x, res.eq_a, res.eq_b, res.eq_d
            );
            Some(build_sample(
                id,
                "chemistry",
                "chem_advanced_v06",
                tier.max(3),
                TraceStyle::DirectCoT,
                0,
                vec![String::from("chemistry"), String::from("ice"), String::from("equilibrium")],
                format!(
                    "For the gas-phase equilibrium A + B <-> C + D with Kc = {kc:.2} and initial concentrations [A]0 = {c0_a:.2} M, [B]0 = {c0_b:.2} M, [C]0 = {c0_c:.2} M, [D]0 = 0 M, find the equilibrium concentration [C]_eq."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Arrhenius rate ratio k2 / k1
            let ea = rng.range_i64(25, 140) as f64;
            let t1 = rng.range_i64(270, 360) as f64;
            let dt = rng.range_i64(15, 120) as f64;
            let t2 = t1 + dt;
            let ratio = arrhenius_rate_ratio(ea, t1, t2).ok()?;
            let ans = format!("{ratio:.4}");
            let steps = format!(
                "Arrhenius equation: ln(k2 / k1) = (Ea / R) * (1/T1 - 1/T2)\n\
                 With Ea = {ea:.0} kJ/mol, R = 8.31446e-3 kJ/(mol*K), T1 = {t1:.0} K, T2 = {t2:.0} K:\n\
                 ln(k2 / k1) = {:.4} -> k2 / k1 = {ans}",
                ratio.ln()
            );
            Some(build_sample(
                id,
                "chemistry",
                "chem_advanced_v06",
                tier.max(3),
                TraceStyle::DirectCoT,
                1,
                vec![String::from("chemistry"), String::from("arrhenius"), String::from("kinetics")],
                format!(
                    "A reaction has activation energy Ea = {ea:.0} kJ/mol. By what factor (k2/k1) does its rate constant increase when heated from T1 = {t1:.0} K to T2 = {t2:.0} K?"
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            // Faraday electrolysis
            const METALS: [(&str, u32, f64); 6] = [
                ("Cu2+", 2, 63.546),
                ("Ag+", 1, 107.8682),
                ("Al3+", 3, 26.9815),
                ("Zn2+", 2, 65.38),
                ("Fe3+", 3, 55.845),
                ("Ni2+", 2, 58.6934),
            ];
            let &(ion, n_e, molar_m) = rng.choose(&METALS);
            let cur = (rng.range_i64(1, 50) as f64) * 0.5;
            let time_s = (rng.range_i64(5, 120) * 60) as f64;
            let res = faraday_electrolysis(cur, time_s, n_e, molar_m).ok()?;
            let ans = format!("{:.4} g", res.mass_deposited_g);
            let use_tir = should_emit_tir(trace_mode, 30, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!(
                        "<c>faraday({cur}, {time_s}, {n_e}, {molar_m})</c><r>[{},{}]</r>",
                        super::fmt_compact_f64(res.mass_deposited_g),
                        super::fmt_compact_f64(res.moles_deposited)
                    ),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Total charge: Q = I*t = {cur:.1} * {time_s:.0} = {:.1} C\n\
                         Moles deposited: n(e-) = {:.6} mol, n(M) = {:.6} mol\n\
                         Deposited mass: m = n(M)*M = {ans}",
                        res.charge_c, res.moles_e, res.moles_deposited
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "chem_advanced_v06",
                tier.max(2),
                style,
                2,
                vec![String::from("chemistry"), String::from("faraday"), String::from("electrochem")],
                format!(
                    "Electrolysis of an aqueous {ion} solution (M = {molar_m} g/mol, z = {n_e}) runs at constant current I = {cur:.1} A for t = {time_s:.0} s. What mass of metal is deposited at the cathode?"
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Organic SMILES -> Hill formula + IHD + molar mass (both named and procedural chains)
            let (label, smiles) = if rng.chance(25) {
                const NAMED: [(&str, &str); 8] = [
                    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
                    ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
                    ("benzene", "c1ccccc1"),
                    ("ethanol", "CCO"),
                    ("acetic acid", "CC(=O)O"),
                    ("pyrrole", "c1cc[nH]c1"),
                    ("acrylonitrile", "C=CC#N"),
                    ("ibuprofen", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"),
                ];
                let &(name, smi) = rng.choose(&NAMED);
                (format!("{name} ({smi})"), smi.to_string())
            } else {
                let len = rng.range_i64(2, 16) as usize;
                let mut smi = String::new();
                let unsat = rng.next_u64() % 4; // 0: alkane, 1: alkene, 2: alkyne, 3: diene/carbonyl
                for idx in 0..len {
                    if idx > 0 {
                        if idx == 1 && unsat == 1 {
                            smi.push('=');
                        } else if idx == 1 && unsat == 2 && len >= 3 {
                            smi.push('#');
                        } else if idx == 2 && unsat == 3 && len >= 4 {
                            smi.push('=');
                        }
                    }
                    smi.push('C');
                    if idx > 0 && idx + 1 < len && rng.chance(30) {
                        smi.push_str("(C)");
                    }
                }
                match rng.next_u64() % 6 {
                    0 => smi.push('O'),
                    1 => smi.push_str("(=O)O"),
                    2 => smi.push('N'),
                    3 => smi.push_str("Cl"),
                    4 => smi.push_str("Br"),
                    _ => {}
                }
                (smi.clone(), smi)
            };

            let analysis = parse_smiles_formula(&smiles, &mut budget).ok()?;
            let mass_f64 = analysis.molar_mass_g_mol.to_f64_approx();
            let ans = format!("{}, IHD = {}, M = {:.2} g/mol", analysis.hill_formula, analysis.ihd, mass_f64);
            let use_tir = should_emit_tir(trace_mode, 30, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!(
                        "<c>smiles({smiles})</c><r>[{},{},{}]</r>",
                        analysis.hill_formula,
                        super::fmt_compact_f64(mass_f64),
                        analysis.ihd
                    ),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Expand SMILES implicit hydrogens and count heavy atoms -> Hill formula {}\n\
                         Index of hydrogen deficiency: IHD = C + 1 - (H + X - N)/2 = {}\n\
                         Sum standard atomic weights -> {ans}",
                        analysis.hill_formula, analysis.ihd
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "chem_advanced_v06",
                tier.max(3),
                style,
                3,
                vec![String::from("chemistry"), String::from("smiles"), String::from("organic")],
                format!(
                    "Determine the molecular formula (Hill order), index of hydrogen deficiency (IHD), and molar mass for SMILES {label}."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

fn fmt_side_terms(terms: &[(char, u32)]) -> String {
    let parts: Vec<String> = terms
        .iter()
        .filter(|&&(_, cnt)| cnt > 0)
        .map(|&(var, cnt)| {
            if cnt == 1 {
                var.to_string()
            } else {
                format!("{cnt}*{var}")
            }
        })
        .collect();
    if parts.is_empty() {
        String::from("0")
    } else {
        parts.join(" + ")
    }
}

fn describe_conservation_steps(bal: &BalancedReaction) -> String {
    const VARS: [char; 12] = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'm', 'n', 'p', 'q'];
    let n_r = bal.reactants.len();
    let mut coeff_assigns = Vec::new();
    let mut symbolic_lhs = Vec::new();
    let mut symbolic_rhs = Vec::new();

    for (idx, (coeff, sp)) in bal.reactants.iter().enumerate() {
        let v = VARS.get(idx).copied().unwrap_or('u');
        symbolic_lhs.push(format!("{v} {}", sp.raw));
        coeff_assigns.push(format!("{v} = {coeff}"));
    }
    for (idx, (coeff, sp)) in bal.products.iter().enumerate() {
        let v = VARS.get(n_r + idx).copied().unwrap_or('w');
        symbolic_rhs.push(format!("{v} {}", sp.raw));
        coeff_assigns.push(format!("{v} = {coeff}"));
    }

    let mut elements: Vec<u8> = Vec::new();
    for (_, sp) in bal.reactants.iter().chain(bal.products.iter()) {
        for &(z, _) in &sp.atoms {
            if !elements.contains(&z) {
                elements.push(z);
            }
        }
    }

    let mut lines = vec![format!(
        "Assign unknown coefficients: {} -> {}",
        symbolic_lhs.join(" + "),
        symbolic_rhs.join(" + ")
    )];

    let mut checks = Vec::new();
    for z in elements {
        let sym = element_by_z(z).map_or("?", |e| e.symbol);
        let l_terms: Vec<(char, u32)> = bal
            .reactants
            .iter()
            .enumerate()
            .map(|(i, (_, sp))| {
                let cnt = sp.atoms.iter().find(|&&(az, _)| az == z).map_or(0, |&(_, c)| c);
                (VARS.get(i).copied().unwrap_or('u'), cnt)
            })
            .collect();
        let r_terms: Vec<(char, u32)> = bal
            .products
            .iter()
            .enumerate()
            .map(|(i, (_, sp))| {
                let cnt = sp.atoms.iter().find(|&&(az, _)| az == z).map_or(0, |&(_, c)| c);
                (VARS.get(n_r + i).copied().unwrap_or('w'), cnt)
            })
            .collect();
        lines.push(format!(
            "  {sym} balance: {} = {}",
            fmt_side_terms(&l_terms),
            fmt_side_terms(&r_terms)
        ));

        let lhs_count: i64 = bal
            .reactants
            .iter()
            .map(|(c, sp)| {
                let n = sp.atoms.iter().find(|&&(az, _)| az == z).map_or(0, |&(_, cnt)| cnt);
                c.to_string().parse::<i64>().unwrap_or(1) * i64::from(n)
            })
            .sum();
        let rhs_count: i64 = bal
            .products
            .iter()
            .map(|(c, sp)| {
                let n = sp.atoms.iter().find(|&&(az, _)| az == z).map_or(0, |&(_, cnt)| cnt);
                c.to_string().parse::<i64>().unwrap_or(1) * i64::from(n)
            })
            .sum();
        checks.push(format!("{sym}: {lhs_count}={rhs_count}"));
    }

    let has_charge = bal
        .reactants
        .iter()
        .chain(bal.products.iter())
        .any(|(_, sp)| sp.charge != 0);
    let q_lhs: i64 = bal
        .reactants
        .iter()
        .map(|(c, sp)| c.to_string().parse::<i64>().unwrap_or(1) * i64::from(sp.charge))
        .sum();
    let q_rhs: i64 = bal
        .products
        .iter()
        .map(|(c, sp)| c.to_string().parse::<i64>().unwrap_or(1) * i64::from(sp.charge))
        .sum();
    if has_charge {
        let q_l: Vec<String> = bal
            .reactants
            .iter()
            .enumerate()
            .filter(|(_, (_, sp))| sp.charge != 0)
            .map(|(i, (_, sp))| format!("({:+})*{}", sp.charge, VARS.get(i).copied().unwrap_or('u')))
            .collect();
        let q_r: Vec<String> = bal
            .products
            .iter()
            .enumerate()
            .filter(|(_, (_, sp))| sp.charge != 0)
            .map(|(i, (_, sp))| {
                format!("({:+})*{}", sp.charge, VARS.get(n_r + i).copied().unwrap_or('w'))
            })
            .collect();
        lines.push(format!("  Charge balance: {} = {}", q_l.join(" + "), q_r.join(" + ")));
        checks.push(format!("charge: {q_lhs}={q_rhs}"));
    }

    lines.push(format!(
        "Solve smallest positive integers: {}",
        coeff_assigns.join(", ")
    ));
    lines.push(format!("Verify conservation: {}", checks.join(", ")));
    lines.join("\n")
}

pub fn gen_chem_balance_dense(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    const STATIC_RXNS: [&str; 16] = [
        "Fe + O2 -> Fe2O3",
        "MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O",
        "Cr2O7^2- + Fe^2+ + H^+ -> Cr^3+ + Fe^3+ + H2O",
        "KMnO4 + HCl -> KCl + MnCl2 + H2O + Cl2",
        "Cu + HNO3 -> Cu(NO3)2 + NO + H2O",
        "NH3 + O2 -> NO + H2O",
        "Al + HCl -> AlCl3 + H2",
        "P4 + O2 -> P4O10",
        "FeS2 + O2 -> Fe2O3 + SO2",
        "H2SO4 + NaOH -> Na2SO4 + H2O",
        "Ca3(PO4)2 + H2SO4 -> CaSO4 + H3PO4",
        "KClO3 -> KCl + O2",
        "C2H5OH + O2 -> CO2 + H2O",
        "IO3^- + I^- + H^+ -> I2 + H2O",
        "MnO4^- + C2O4^2- + H^+ -> Mn^2+ + CO2 + H2O",
        "Al + NaOH + H2O -> NaAl(OH)4 + H2",
    ];
    let rxn_owned: String = if rng.chance(82) {
        let n = rng.range_i64(1, 60);
        match rng.next_u64() % 6 {
            0 => format!("C{n}H{} + O2 -> CO2 + H2O", 2 * n + 2),
            1 => format!("C{n}H{} + O2 -> CO2 + H2O", 2 * n),
            2 => {
                let n2 = n.max(2);
                format!("C{n2}H{} + O2 -> CO2 + H2O", 2 * n2 - 2)
            }
            3 => format!("C{n}H{}OH + O2 -> CO2 + H2O", 2 * n + 1),
            4 => {
                let n2 = n.max(2);
                format!("C{n2}H{}O + O2 -> CO2 + H2O", 2 * n2)
            }
            _ => {
                let n2 = n.max(2);
                format!("C{n2}H{}O2 + O2 -> CO2 + H2O", 2 * n2)
            }
        }
    } else {
        String::from(*rng.choose(&STATIC_RXNS))
    };

    let mut budget = Budget::default_native();
    let balanced = balance_reaction(&rxn_owned, &mut budget).ok()?;
    let ans = balanced.to_string();
    let prm = qedx_verify::score_chem_reaction_step(&ans, &mut budget);
    if prm.soundness < 1.0 {
        return None;
    }

    let detail = describe_conservation_steps(&balanced);
    let (style, steps) = if should_emit_tir(trace_mode, 25, rng) {
        (
            TraceStyle::Tir,
            format!("<c>balance_chem({rxn_owned})</c><r>{ans}</r>"),
        )
    } else {
        (TraceStyle::DirectCoT, detail)
    };

    Some(build_sample(
        id,
        "chemistry",
        "chem_balance_dense",
        tier.clamp(2, 4),
        style,
        if rxn_owned.contains('^') { 1 } else { 0 },
        vec![String::from("balance"), String::from("redox")],
        format!("Balance the chemical reaction with smallest positive integers: {rxn_owned}"),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_chem_stoich_dense(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    const RXNS: [&str; 16] = [
        "H2 + O2 -> H2O",
        "N2 + H2 -> NH3",
        "CH4 + O2 -> CO2 + H2O",
        "Fe + O2 -> Fe2O3",
        "Al + HCl -> AlCl3 + H2",
        "C2H4 + O2 -> CO2 + H2O",
        "C3H8 + O2 -> CO2 + H2O",
        "C2H6 + O2 -> CO2 + H2O",
        "Mg + HCl -> MgCl2 + H2",
        "Na + Cl2 -> NaCl",
        "CaCO3 + HCl -> CaCl2 + H2O + CO2",
        "Zn + H2SO4 -> ZnSO4 + H2",
        "Fe2O3 + CO -> Fe + CO2",
        "NH3 + O2 -> NO + H2O",
        "P4 + O2 -> P4O10",
        "Al + O2 -> Al2O3",
    ];
    let raw = *rng.choose(&RXNS);
    let mut budget = Budget::default_native();
    let bal = balance_reaction(raw, &mut budget).ok()?;
    let use_grams = rng.chance(50) && tier >= 2;
    let a1 = rng.range_i64(2, 60);
    let a2 = rng.range_i64(2, 60);
    let (v0, sp0) = &bal.reactants[0];
    let (v1, sp1) = &bal.reactants[1];

    let report = solve_stoichiometry(
        &bal,
        &[
            AmountInput {
                species_index: 0,
                amount: ExactRat::from_i64(a1),
                is_grams: use_grams,
            },
            AmountInput {
                species_index: 1,
                amount: ExactRat::from_i64(a2),
                is_grams: use_grams,
            },
        ],
        &mut budget,
    )
    .ok()?;

    let (prod_name, prod_mol) = &report.product_moles[0];
    let (_, prod_g) = &report.product_grams[0];
    let lim_str = report
        .limiting_indices
        .iter()
        .filter_map(|&idx| bal.reactants.get(idx).map(|r| r.1.raw.as_str()))
        .collect::<Vec<_>>()
        .join(" & ");

    let (prompt, steps, ans) = if use_grams {
        fn fmt_chem_qty(r: &ExactRat, unit: &str) -> String {
            let s = r.to_string();
            if let Some((n_s, d_s)) = s.split_once('/') {
                if let (Ok(n), Ok(d)) = (n_s.parse::<i64>(), d_s.parse::<i64>())
                    && let Some(dec) = fmt_exact_decimal(n, d)
                {
                    return if unit == "g/mol" {
                        format!("{dec} {unit}")
                    } else {
                        format!("{dec} {unit} (exact {s})")
                    };
                }
                format!("{:.4} {unit} (exact {s})", r.to_f64_approx())
            } else {
                format!("{s} {unit}")
            }
        }

        let m0 = molar_mass(sp0, &mut budget).ok()?;
        let m1 = molar_mass(sp1, &mut budget).ok()?;
        let n0 = ExactRat::from_i64(a1).div(&m0, &mut budget).ok()?;
        let n1 = ExactRat::from_i64(a2).div(&m1, &mut budget).ok()?;
        let ext0 = n0.div(&ExactRat::from_int(v0.clone()), &mut budget).ok()?;
        let ext1 = n1.div(&ExactRat::from_int(v1.clone()), &mut budget).ok()?;
        let ans = format!(
            "{} {prod_name} ({})",
            fmt_chem_qty(prod_mol, "mol"),
            fmt_chem_qty(prod_g, "g")
        );
        let steps = format!(
            "Balanced equation: {bal}\n\
             Moles {}: {a1} g / ({}) = {}; extent = {}\n\
             Moles {}: {a2} g / ({}) = {}; extent = {}\n\
             Limiting reagent: {lim_str}, reaction extent xi = {}\n\
             Product {prod_name}: {} ({})",
            sp0.raw,
            fmt_chem_qty(&m0, "g/mol"),
            fmt_chem_qty(&n0, "mol"),
            fmt_chem_qty(&ext0, "mol"),
            sp1.raw,
            fmt_chem_qty(&m1, "g/mol"),
            fmt_chem_qty(&n1, "mol"),
            fmt_chem_qty(&ext1, "mol"),
            fmt_chem_qty(&report.reaction_extent_mol, "mol"),
            fmt_chem_qty(prod_mol, "mol"),
            fmt_chem_qty(prod_g, "g"),
        );
        (
            format!(
                "Given {a1} g of {} and {a2} g of {} reacting via {bal}, find the exact moles and mass of {prod_name} formed.",
                sp0.raw, sp1.raw
            ),
            steps,
            ans,
        )
    } else {
        let ans = format!("{prod_mol} mol {prod_name}");
        let steps = format!(
            "Balanced equation: {bal}\n\
             Compare normalized moles: {} => {a1}/{v0}, {} => {a2}/{v1}\n\
             Limiting reagent: {lim_str}, extent xi = {} mol\n\
             Product {prod_name}: {} * xi = {prod_mol} mol",
            sp0.raw, sp1.raw, report.reaction_extent_mol, bal.products[0].0
        );
        (
            format!(
                "If {a1} mol {} and {a2} mol {} react via {bal}, how many moles of {prod_name} are produced?",
                sp0.raw, sp1.raw
            ),
            steps,
            ans,
        )
    };

    Some(build_sample(
        id,
        "chemistry",
        "chem_stoich_dense",
        if use_grams { tier.max(3) } else { tier.clamp(1, 3) },
        TraceStyle::DirectCoT,
        if use_grams { 1 } else { 0 },
        vec![String::from("stoich"), String::from("chemistry")],
        prompt,
        steps,
        ans,
        rng,
    ))
}

pub fn gen_chem_ph_buffer_ksp(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    match rng.next_u64() % 4 {
        0 => {
            let exp = rng.range_i64(1, 5);
            let mult = (rng.range_i64(10, 99) as f64) / 10.0;
            let conc = mult * 10.0_f64.powi(-(exp as i32));
            let conc_disp = if exp <= 3 {
                format!("{conc:.4}")
            } else {
                format!("{conc:.2e}")
            };
            let res = ph_strong_acid(conc).ok()?;
            let ans = format!("{:.2}", res.ph);
            let steps = format!("[H+] = {conc:.4e} M (complete dissociation) => pH = -log10([H+]) = {ans}");
            Some(build_sample(
                id,
                "chemistry",
                "chem_ph_buffer_ksp",
                1,
                TraceStyle::DirectCoT,
                0,
                vec![String::from("ph"), String::from("acid_base")],
                format!("Compute the pH of a {conc_disp} M strong monoprotic acid (HCl) solution."),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            let conc = (rng.range_i64(5, 250) as f64) / 100.0;
            let ka_mant = (rng.range_i64(10, 99) as f64) / 10.0;
            let ka_exp = rng.range_i64(2, 8);
            let ka = ka_mant * 10.0_f64.powi(-(ka_exp as i32));
            let res = ph_weak_acid(conc, ka).ok()?;
            let ans = format!("{:.2}", res.ph);
            let steps = format!(
                "Solve quadratic equilibrium [H+]^2 + Ka*[H+] - Ka*C = 0 with C = {conc:.2} M, Ka = {ka:.2e}:\n\
                 [H+] = (-Ka + sqrt(Ka^2 + 4*Ka*C)) / 2 = {:.4e} M\n\
                 pH = -log10({:.4e}) = {ans}",
                res.h_plus_m, res.h_plus_m
            );
            Some(build_sample(
                id,
                "chemistry",
                "chem_ph_buffer_ksp",
                tier.clamp(2, 4),
                TraceStyle::DirectCoT,
                1,
                vec![String::from("ph"), String::from("weak_acid")],
                format!("Find the pH of a {conc:.2} M weak monoprotic acid solution with Ka = {ka:.2e}."),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            let pka = 2.0 + (rng.range_i64(0, 180) as f64) * 0.05;
            let acid_m = (rng.range_i64(5, 200) as f64) / 100.0;
            let base_m = (rng.range_i64(5, 200) as f64) / 100.0;
            let ph = buffer_ph(pka, acid_m, base_m).ok()?;
            let ans = format!("{ph:.2}");
            let steps = format!(
                "Henderson-Hasselbalch: pH = pKa + log10([A-]/[HA])\n\
                 pH = {pka:.2} + log10({base_m:.2} / {acid_m:.2}) = {ans}"
            );
            Some(build_sample(
                id,
                "chemistry",
                "chem_ph_buffer_ksp",
                tier.clamp(2, 3),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("buffer"), String::from("ph")],
                format!("Calculate the pH of a buffer with pKa = {pka:.2}, [HA] = {acid_m:.2} M, and [A-] = {base_m:.2} M."),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            const STOICH: [(u32, u32); 6] = [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 3)];
            let (m, n) = *rng.choose(&STOICH);
            let ksp_mant = (rng.range_i64(10, 99) as f64) / 10.0;
            let exp = rng.range_i64(5, 28);
            let ksp = ksp_mant * 10.0_f64.powi(-(exp as i32));
            let s = molar_solubility_ksp(ksp, m, n).ok()?;
            let ans = format!("{s:.3e} M");
            let coeff = m.pow(m) * n.pow(n);
            let m_sub = if m == 1 { String::new() } else { m.to_string() };
            let n_sub = if n == 1 { String::new() } else { n.to_string() };
            let formula = format!("M{m_sub}A{n_sub}");
            let m_term = if m == 1 { String::from("M") } else { format!("{m} M") };
            let n_term = if n == 1 { String::from("A") } else { format!("{n} A") };
            let ksp_term = if coeff == 1 {
                format!("s^{}", m + n)
            } else {
                format!("{coeff} * s^{}", m + n)
            };
            let steps = format!(
                "Dissociation {formula} <-> {m_term} + {n_term}: Ksp = {ksp_term}\n\
                 s = ({ksp:.2e} / {coeff})^(1/{}) = {ans}",
                m + n
            );
            Some(build_sample(
                id,
                "chemistry",
                "chem_ph_buffer_ksp",
                tier.max(3),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("ksp"), String::from("equilibrium")],
                format!("Compute molar solubility s (in mol/L) for salt {formula} with Ksp = {ksp:.2e}."),
                steps,
                ans,
                rng,
            ))
        }
    }
}

pub fn gen_chem_thermo_kinetics(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            let dh_kj = rng.range_i64(-180, 140);
            let ds_j = rng.range_i64(-240, 240);
            let t_k = rng.range_i64(250, 650);
            let res = gibbs_free_energy(
                &ExactRat::from_i64(dh_kj * 1000),
                &ExactRat::from_i64(ds_j),
                &ExactRat::from_i64(t_k),
                &mut budget,
            )
            .ok()?;
            let ans = format!("{} J/mol ({:?})", res.delta_g_j_mol, res.spontaneity);
            let mut steps = format!(
                "Convert dH = {dh_kj} kJ/mol = {} J/mol\n\
                 dG = dH - T*dS = {} - {t_k}*({ds_j}) = {} J/mol ({})",
                dh_kj * 1000,
                dh_kj * 1000,
                res.delta_g_j_mol,
                res.spontaneous_regime
            );
            if let Some(t_star) = res.crossover_temp_k {
                steps.push_str(&format!("\nCrossover temperature T* = dH/dS = {t_star} K"));
            }
            Some(build_sample(
                id,
                "chemistry",
                "chem_thermo_kinetics",
                tier.clamp(2, 4),
                TraceStyle::DirectCoT,
                0,
                vec![String::from("gibbs"), String::from("thermochemistry")],
                format!("Compute dG (J/mol) and spontaneity for dH = {dh_kj} kJ/mol, dS = {ds_j} J/(mol*K) at T = {t_k} K."),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            if rng.chance(50) {
                // Real NIST/CRC standard enthalpy Hess's Law cycles scaled by k = 1..=4
                #[derive(Clone, Copy)]
                struct RealHessCycle {
                    r1: &'static str,
                    dh1: &'static str,
                    r2: &'static str,
                    dh2: &'static str,
                    target: &'static str,
                }
                const REAL_CYCLES: [RealHessCycle; 4] = [
                    RealHessCycle {
                        r1: "C + O2 -> CO2",
                        dh1: "-393.5",
                        r2: "2 CO + O2 -> 2 CO2",
                        dh2: "-566.0",
                        target: "C + 1/2 O2 -> CO",
                    },
                    RealHessCycle {
                        r1: "S + O2 -> SO2",
                        dh1: "-296.8",
                        r2: "2 SO2 + O2 -> 2 SO3",
                        dh2: "-197.8",
                        target: "S + 3/2 O2 -> SO3",
                    },
                    RealHessCycle {
                        r1: "N2 + O2 -> 2 NO",
                        dh1: "180.6",
                        r2: "2 NO + O2 -> 2 NO2",
                        dh2: "-114.2",
                        target: "N2 + 2 O2 -> 2 NO2",
                    },
                    RealHessCycle {
                        r1: "H2 + O2 -> H2O2",
                        dh1: "-187.8",
                        r2: "2 H2 + O2 -> 2 H2O",
                        dh2: "-571.6",
                        target: "2 H2O2 -> 2 H2O + O2",
                    },
                ];
                let cyc = *rng.choose(&REAL_CYCLES);
                let scale = rng.range_i64(1, 5);
                let dh1_r = ExactRat::from_decimal_str(cyc.dh1, &mut budget).ok()?;
                let dh2_r = ExactRat::from_decimal_str(cyc.dh2, &mut budget).ok()?;
                let basis = [
                    qedx_chem::HessStep {
                        reaction: String::from(cyc.r1),
                        delta_h_kj: dh1_r.clone(),
                    },
                    qedx_chem::HessStep {
                        reaction: String::from(cyc.r2),
                        delta_h_kj: dh2_r.clone(),
                    },
                ];
                let res = solve_hess_law(&basis, cyc.target, &mut budget).ok()?;
                let scaled_dh = res
                    .target_delta_h_kj
                    .mul(&ExactRat::from_i64(scale), &mut budget)
                    .ok()?;
                let m0 = res.multipliers[0].mul(&ExactRat::from_i64(scale), &mut budget).ok()?;
                let m1 = res.multipliers[1].mul(&ExactRat::from_i64(scale), &mut budget).ok()?;
                let ans = format!("{:.1} kJ", scaled_dh.to_f64_approx());
                let prompt = if scale == 1 {
                    format!(
                        "Using standard literature enthalpies (1) {} (dH° = {} kJ) and (2) {} (dH° = {} kJ), compute dH° for {}.",
                        cyc.r1, cyc.dh1, cyc.r2, cyc.dh2, cyc.target
                    )
                } else {
                    format!(
                        "Using (1) {} (dH° = {} kJ) and (2) {} (dH° = {} kJ), find dH° for {} times the target reaction ({}).",
                        cyc.r1, cyc.dh1, cyc.r2, cyc.dh2, scale, cyc.target
                    )
                };
                let steps = format!(
                    "Target basis decomposition: {scale} * ({}) = ({m0})*(1) + ({m1})*(2)\n\
                     dH°_target = ({m0})*({}) + ({m1})*({}) = {ans}",
                    cyc.target, cyc.dh1, cyc.dh2
                );
                Some(build_sample(
                    id,
                    "chemistry",
                    "chem_thermo_kinetics",
                    tier.max(3),
                    TraceStyle::DirectCoT,
                    1,
                    vec![String::from("hess"), String::from("thermochemistry")],
                    prompt,
                    steps,
                    ans,
                    rng,
                ))
            } else {
                // Abstract hypothetical species so randomized enthalpies never collide with real physical constants
                const SP_SETS: [[&str; 4]; 3] = [
                    ["A", "B", "C", "D"],
                    ["X", "Y", "Z", "W"],
                    ["M", "L", "Q", "R"],
                ];
                let [a_sp, b_sp, c_sp, d_sp] = *rng.choose(&SP_SETS);
                let dh1 = rng.range_i64(-480, -80);
                let dh2 = rng.range_i64(-600, -120);
                let k1 = rng.range_i64(1, 3);
                // (1) k1*A + k1*B -> k1*C (dh1), (2) 2*D + B -> 2*C (dh2) => A + 1/2 B -> D = (1/k1)*dh1 - (1/2)*dh2
                let d1 = ExactRat::from_i64(dh1);
                let d2 = ExactRat::from_i64(dh2);
                let m1 = ExactRat::new(qedx_core::ExactInt::one(), qedx_core::ExactInt::from_i64(k1), &mut budget).ok()?;
                let m2 = ExactRat::new(qedx_core::ExactInt::from_i64(-1), qedx_core::ExactInt::from_i64(2), &mut budget).ok()?;
                let total = m1.mul(&d1, &mut budget).ok()?.add(&m2.mul(&d2, &mut budget).ok()?, &mut budget).ok()?;
                let ans = format!("{total} kJ");
                let r1_str = if k1 == 1 {
                    format!("{a_sp} + {b_sp} -> {c_sp}")
                } else {
                    format!("{k1} {a_sp} + {k1} {b_sp} -> {k1} {c_sp}")
                };
                let r2_str = format!("2 {d_sp} + {b_sp} -> 2 {c_sp}");
                let tgt_str = format!("{a_sp} + 1/2 {b_sp} -> {d_sp}");
                let steps = format!(
                    "Cancel intermediate {c_sp} and match {a_sp}, {d_sp}:\n\
                     Combine ({m1}) * Rxn(1) + ({m2}) * Rxn(2) to obtain {tgt_str}\n\
                     dH_target = ({m1})*({dh1}) + ({m2})*({dh2}) = {ans}"
                );
                Some(build_sample(
                    id,
                    "chemistry",
                    "chem_thermo_kinetics",
                    tier.max(3),
                    TraceStyle::DirectCoT,
                    1,
                    vec![String::from("hess"), String::from("thermochemistry")],
                    format!("For hypothetical reactions (1) {r1_str} (dH = {dh1} kJ) and (2) {r2_str} (dH = {dh2} kJ), find dH for {tgt_str}."),
                    steps,
                    ans,
                    rng,
                ))
            }
        }
        2 => {
            let e0 = (rng.range_i64(30, 150) as f64) / 100.0;
            let n_e = rng.range_i64(1, 3) as u32;
            let q = 10.0_f64.powi(rng.range_i64(-3, 3) as i32);
            let temp = 298.15;
            let e_cell = nernst_potential(e0, n_e, q, temp).ok()?;
            let ans = format!("{e_cell:.4} V");
            let steps = format!(
                "Nernst equation: E = E0 - (R*T/(n*F)) * ln(Q)\n\
                 With E0 = {e0:.2} V, n = {n_e}, T = {temp} K, Q = {q:.3e}: E = {ans}"
            );
            Some(build_sample(
                id,
                "chemistry",
                "chem_thermo_kinetics",
                tier.max(3),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("nernst"), String::from("electrochemistry")],
                format!("Calculate cell potential E (in V) at T = {temp} K when E0 = {e0:.2} V, n = {n_e}, Q = {q:.3e}."),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            let order = rng.range_i64(1, 2) as u8;
            let (order_word, k_unit) = if order == 1 {
                ("first-order", "s^-1")
            } else {
                ("second-order", "M^-1 s^-1")
            };
            let c0 = (rng.range_i64(10, 80) as f64) / 100.0;
            let k = (rng.range_i64(2, 25) as f64) / 100.0;
            let t = rng.range_i64(2, 12) as f64;
            let ct = kinetics_conc(order, c0, k, t).ok()?;
            let thalf = kinetics_half_life(order, c0, k).ok()?;
            let ans = format!("[A]_t = {ct:.4} M, t_1/2 = {thalf:.4} s");
            let steps = if order == 1 {
                format!(
                    "First-order integrated rate law (k = {k:.2} {k_unit}): [A]_t = [A]_0 * exp(-k*t) = {c0:.2} * exp(-{k:.2}*{t:.1}) = {ct:.4} M\n\
                     Half-life t_1/2 = ln(2) / k = {thalf:.4} s"
                )
            } else {
                format!(
                    "Second-order integrated rate law (k = {k:.2} {k_unit}): 1/[A]_t = 1/[A]_0 + k*t = 1/{c0:.2} + {k:.2}*{t:.1} => [A]_t = {ct:.4} M\n\
                     Half-life t_1/2 = 1 / (k * [A]_0) = {thalf:.4} s"
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "chem_thermo_kinetics",
                tier.clamp(2, 4),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("kinetics"), String::from("chemistry")],
                format!("For a {order_word} reaction with [A]_0 = {c0:.2} M and rate constant k = {k:.2} {k_unit}, find [A] at t = {t:.1} s and half-life t_1/2."),
                steps,
                ans,
                rng,
            ))
        }
    }
}
