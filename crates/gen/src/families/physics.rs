use qedx_core::{Budget, ExactRat, ExprArena};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_phys::{
    IdealGasQuery, LawId, PhysVar, Vec3Rat, bohr_hydrogen_transition, buoyant_force,
    capacitor_energy, carnot_efficiency, classify_rlc, heat_transfer, hydrostatic_pressure,
    lorentz_force, parse_dim_name, photoelectric_max_ke_ev, prove_dimensional_consistency,
    relativistic_kinematics, resistors_parallel, resistors_series, solve_harmonic_oscillator,
    solve_ideal_gas, solve_physics, solve_rc_charging, solve_rotation_const_alpha, solve_thin_lens,
    wave_speed,
};
use qedx_units::{convert_rat, lookup_unit};
use qedx_verify::{QtyTolerance, is_equiv_qty_str, is_equiv_str};

use crate::config::{DifficultyVec, SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{build_sample, fmt_rat_with_decimal, should_emit_tir};
use crate::rng::SplitMix64;

pub fn gen_physics(
    id: u64,
    tier: u8,
    diff_cfg: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match rng.next_u64() % 8 {
        0 | 1 => gen_phys_kinematics_energy(id, tier, rng),
        2 => gen_phys_thermo(id, tier, rng),
        3 => gen_phys_waves_optics(id, tier, rng),
        4 => gen_phys_fluids_em(id, tier, rng),
        5 => gen_phys_ode(id, tier, rng),
        6 => gen_phys_modern_vec(id, tier, trace_mode, rng),
        _ => {
            if rng.chance(55) {
                gen_phys_units_dense(id, tier, diff_cfg, trace_mode, rng)
            } else {
                gen_phys_dimcheck(id, tier, rng)
            }
        }
    }
}

pub fn gen_phys_modern_vec(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let pick = rng.next_u64() % 100;
    let sub = if pick < 22 {
        0u16 // 3D Lorentz force
    } else if pick < 44 {
        1u16 // Rotational kinematics
    } else if pick < 64 {
        2u16 // Series-parallel resistors
    } else if pick < 80 {
        3u16 // Special relativity
    } else if pick < 92 {
        4u16 // Photoelectric effect
    } else {
        5u16 // Bohr hydrogen transition
    };

    match sub {
        0 => {
            let mut q = rng.range_i64(-6, 6);
            if q == 0 {
                q = 2;
            }
            let ex = rng.range_i64(-8, 8);
            let ey = rng.range_i64(-8, 8);
            let ez = rng.range_i64(-8, 8);
            let mut vx = rng.range_i64(-7, 7);
            let vy = rng.range_i64(-7, 7);
            let vz = rng.range_i64(-7, 7);
            if vx == 0 && vy == 0 && vz == 0 {
                vx = 3;
            }
            let bx = rng.range_i64(-6, 6);
            let mut by = rng.range_i64(-6, 6);
            let bz = rng.range_i64(-6, 6);
            if bx == 0 && by == 0 && bz == 0 {
                by = 4;
            }

            let e_vec = Vec3Rat::from_i64(ex, ey, ez);
            let v_vec = Vec3Rat::from_i64(vx, vy, vz);
            let b_vec = Vec3Rat::from_i64(bx, by, bz);
            let vxb = v_vec.cross(&b_vec, &mut budget).ok()?;
            let q_rat = ExactRat::from_i64(q);
            let force = lorentz_force(&q_rat, &e_vec, &v_vec, &b_vec, &mut budget).ok()?;

            let ans = format!("[{}, {}, {}] N", force.x, force.y, force.z);
            let use_tir = should_emit_tir(trace_mode, 30, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!(
                        "<c>lorentz({q}, {ex}, {ey}, {ez}, {vx}, {vy}, {vz}, {bx}, {by}, {bz})</c><r>{ans}</r>"
                    ),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Compute v x B = [({vy})*({bz}) - ({vz})*({by}), ({vz})*({bx}) - ({vx})*({bz}), ({vx})*({by}) - ({vy})*({bx})] = [{}, {}, {}] V/m\n\
                         Lorentz force F = q*(E + v x B) = {q}*([{ex}, {ey}, {ez}] + [{}, {}, {}]) = {ans}",
                        vxb.x, vxb.y, vxb.z, vxb.x, vxb.y, vxb.z
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_modern_vec",
                tier.max(3),
                style,
                0,
                vec![String::from("physics"), String::from("lorentz"), String::from("vectors")],
                format!(
                    "A charge q = {q} C moves at v = [{vx}, {vy}, {vz}] m/s in fields E = [{ex}, {ey}, {ez}] V/m and B = [{bx}, {by}, {bz}] T. Find the Lorentz force vector F = q*(E + v x B)."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            let inertia = rng.range_i64(1, 15);
            let torque = rng.range_i64(1, 28);
            let omega0 = rng.range_i64(0, 14);
            let t = rng.range_i64(1, 12);
            let res = solve_rotation_const_alpha(
                &ExactRat::from_i64(inertia),
                &ExactRat::from_i64(torque),
                &ExactRat::from_i64(omega0),
                &ExactRat::from_i64(t),
                &mut budget,
            )
            .ok()?;

            let ask_ke = rng.chance(50);
            let (query_text, ans, extra_step) = if ask_ke {
                let ans = format!("{} J", fmt_rat_with_decimal(&res.ke_rot_j));
                let s = format!("Rotational kinetic energy: K_rot = (1/2)*I*omega^2 = (1/2)*{inertia}*({})^2 = {ans}", res.omega);
                ("the final rotational kinetic energy K_rot", ans, s)
            } else {
                let ans = format!("{} rad", fmt_rat_with_decimal(&res.delta_theta));
                let s = format!(
                    "Angular displacement: theta = omega0*t + (1/2)*alpha*t^2 = {omega0}*{t} + (1/2)*({})*{t}^2 = {ans}",
                    res.alpha
                );
                ("the total angular displacement Delta_theta", ans, s)
            };

            let use_tir = should_emit_tir(trace_mode, 30, rng);
            let (style, steps) = if use_tir {
                let (mode, tir_val) = if ask_ke {
                    ("ke", format!("{} J", res.ke_rot_j))
                } else {
                    ("theta", format!("{} rad", res.delta_theta))
                };
                (
                    TraceStyle::Tir,
                    format!("<c>rotation({inertia}, {torque}, {omega0}, {t}, {mode})</c><r>{tir_val}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Angular acceleration: alpha = tau / I = {torque} / {inertia} = {} rad/s^2\n\
                         Final angular speed: omega = omega0 + alpha*t = {omega0} + ({})*{t} = {} rad/s\n\
                         {extra_step}",
                        res.alpha, res.alpha, res.omega
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_modern_vec",
                tier.max(3),
                style,
                1,
                vec![String::from("physics"), String::from("rotation"), String::from("mechanics")],
                format!(
                    "A rigid body with moment of inertia I = {inertia} kg*m^2 and initial angular speed omega0 = {omega0} rad/s experiences a constant net torque tau = {torque} N*m for t = {t} s. Find {query_text}."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            let r1 = rng.range_i64(2, 60);
            let r2 = rng.range_i64(2, 60);
            let r3 = rng.range_i64(1, 50);
            let r_par = resistors_parallel(&[ExactRat::from_i64(r1), ExactRat::from_i64(r2)], &mut budget).ok()?;
            let r_tot = resistors_series(&[r_par.clone(), ExactRat::from_i64(r3)], &mut budget).ok()?;
            if !is_equiv_str(&r_tot.to_string(), &format!("({r1}*{r2})/({r1}+{r2}) + {r3}"), &mut budget).equivalent {
                return None;
            }
            let ans = format!("{} Ohm", fmt_rat_with_decimal(&r_tot));
            let use_tir = should_emit_tir(trace_mode, 30, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>resistors({r1}, {r2}, {r3})</c><r>{r_tot} Ohm</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Parallel branch: R_par = (R1 * R2) / (R1 + R2) = ({r1} * {r2}) / ({r1} + {r2}) = {} Ohm\n\
                         Add series resistor R3 = {r3} Ohm: R_eq = {} + {r3} = {ans}",
                        fmt_rat_with_decimal(&r_par),
                        r_par
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_modern_vec",
                tier.max(2),
                style,
                2,
                vec![String::from("physics"), String::from("circuits"), String::from("resistors")],
                format!(
                    "Resistors R1 = {r1} Ohm and R2 = {r2} Ohm are connected in parallel, and this combination is connected in series with R3 = {r3} Ohm. Find the equivalent resistance R_eq."
                ),
                steps,
                ans,
                rng,
            ))
        }
        3 => {
            let mass_kg = rng.range_i64(1, 50) as f64;
            let beta_pct = rng.range_i64(20, 96);
            let beta = (beta_pct as f64) / 100.0;
            let res = relativistic_kinematics(mass_kg, beta).ok()?;
            let ans = format!("gamma = {:.6}, K = {:.4e} J", res.gamma, res.kinetic_energy_j);
            let use_tir = should_emit_tir(trace_mode, 30, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!(
                        "<c>relativity({mass_kg}, {beta:.2})</c><r>[{},{},{}]</r>",
                        super::fmt_compact_f64(res.gamma),
                        super::fmt_compact_f64(res.total_energy_j),
                        super::fmt_compact_f64(res.kinetic_energy_j)
                    ),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Lorentz factor: gamma = 1 / sqrt(1 - beta^2) = 1 / sqrt(1 - {beta:.2}^2) = {:.6}\n\
                         Rest energy: E0 = m*c^2 = {:.4e} J\n\
                         Relativistic kinetic energy: K = (gamma - 1)*E0 = {:.4e} J",
                        res.gamma, res.rest_energy_j, res.kinetic_energy_j
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_modern_vec",
                tier.max(3),
                style,
                3,
                vec![String::from("physics"), String::from("relativity")],
                format!(
                    "An object of rest mass m = {mass_kg} kg moves at speed v = {beta:.2}*c. Calculate its Lorentz factor gamma and relativistic kinetic energy K."
                ),
                steps,
                ans,
                rng,
            ))
        }
        4 => {
            let lambda_nm = rng.range_i64(120, 750);
            let phi_tenths = rng.range_i64(15, 55);
            let phi_ev = (phi_tenths as f64) / 10.0;
            let res = photoelectric_max_ke_ev(lambda_nm as f64, phi_ev).ok()?;
            let ans = if res.ejected {
                format!("{:.3} eV", res.max_ke_ev)
            } else {
                String::from("0 eV (no photoelectrons ejected)")
            };
            let use_tir = should_emit_tir(trace_mode, 30, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>photoelectric({lambda_nm}, {phi_ev:.1})</c><r>{ans}</r>"),
                )
            } else if res.ejected {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Photon energy: E_photon = h*c / lambda = {:.3} eV\n\
                         Compare with work function phi = {phi_ev:.1} eV: E_photon > phi, so electrons are ejected\n\
                         K_max = E_photon - phi = {:.3} - {phi_ev:.1} = {ans}",
                        res.photon_energy_ev, res.photon_energy_ev
                    ),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Photon energy: E_photon = h*c / lambda = {:.3} eV\n\
                         Since E_photon = {:.3} eV <= phi = {phi_ev:.1} eV, the threshold is not reached: {ans}",
                        res.photon_energy_ev, res.photon_energy_ev
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_modern_vec",
                tier.max(3),
                style,
                4,
                vec![String::from("physics"), String::from("quantum"), String::from("photoelectric")],
                format!(
                    "Monochromatic light of wavelength lambda = {lambda_nm} nm illuminates a metal surface with work function phi = {phi_ev:.1} eV. Find the maximum kinetic energy K_max of emitted photoelectrons."
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            let n_init = rng.range_i64(1, 8) as u32;
            let mut n_final = rng.range_i64(1, 8) as u32;
            if n_final == n_init {
                n_final = if n_init == 1 { 2 } else { 1 };
            }
            let b = bohr_hydrogen_transition(n_init, n_final).ok()?;
            let kind = if b.is_emission { "emission" } else { "absorption" };
            let ans = format!("dE = {:.4} eV, lambda = {:.2} nm", b.delta_e_ev, b.wavelength_nm);
            let use_tir = should_emit_tir(trace_mode, 30, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!(
                        "<c>bohr({n_init}, {n_final})</c><r>[{},{}]</r>",
                        super::fmt_compact_f64(b.delta_e_ev),
                        super::fmt_compact_f64(b.wavelength_nm)
                    ),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Bohr energy levels: dE = |13.6057*(1/{n_final}^2 - 1/{n_init}^2)| = {:.4} eV ({kind})\n\
                         Photon wavelength: lambda = h*c / dE = {:.2} nm",
                        b.delta_e_ev, b.wavelength_nm
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_modern_vec",
                tier.max(3),
                style,
                5,
                vec![String::from("physics"), String::from("quantum"), String::from("bohr")],
                format!(
                    "An electron in a hydrogen atom transitions from state n_i = {n_init} to n_f = {n_final}. Find the transition photon energy dE (eV) and wavelength lambda (nm)."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

pub fn gen_phys_kinematics_energy(
    id: u64,
    tier: u8,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let m = rng.range_i64(1, 25);
    let a = rng.range_i64(1, 15);
    let t = rng.range_i64(1, 10) * 2;
    let v0 = rng.range_i64(0, 20);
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
        if !is_equiv_qty_str(&p_str, &ans, QtyTolerance::exact(), &mut budget).equivalent {
            return None;
        }
    }

    let has_energy = paths
        .iter()
        .any(|p| p.steps.iter().any(|s| s.law == LawId::WorkEnergyTheorem));
    let mut lines = Vec::new();
    for (idx, p) in paths.iter().take(2).enumerate() {
        lines.push(format!("Path {}:", idx + 1));
        for st in &p.steps {
            lines.push(format!(
                "  {} => {} = {} {}",
                st.law.formula_str(),
                st.solved_var.symbol(),
                format_expr(&arena, st.value_expr, FormatKind::Plain),
                st.solved_var.si_unit_str()
            ));
        }
    }

    Some(build_sample(
        id,
        "physics",
        "phys_kinematics_energy",
        tier.clamp(2, 4),
        if has_energy { TraceStyle::MultiPath } else { TraceStyle::DirectCoT },
        0,
        vec![String::from("physics"), String::from("kinematics"), String::from("work_energy")],
        format!(
            "A body of mass m = {m} kg starts at v0 = {v0} m/s under constant net force F = {force} N over displacement dx = {dx} m. Find final speed v."
        ),
        lines.join("\n"),
        ans,
        rng,
    ))
}

pub fn gen_phys_thermo(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 3 {
        0 => {
            // Ideal gas: solve for P in kPa or Pa
            let n_mol = rng.range_i64(1, 6);
            let t_k = rng.range_i64(250, 450);
            let v_m3_tenths = rng.range_i64(2, 20);
            let mol = lookup_unit("mol", &mut budget).ok()?;
            let kelvin = lookup_unit("K", &mut budget).ok()?;
            let m3 = lookup_unit("m^3", &mut budget).ok()?;
            let v_rat = ExactRat::from_decimal_str(&format!("{}.{}", v_m3_tenths / 10, v_m3_tenths % 10), &mut budget).ok()?;
            let (p_pa, _) = solve_ideal_gas(
                &IdealGasQuery {
                    p: None,
                    v: Some((v_rat.clone(), m3)),
                    n: Some((ExactRat::from_i64(n_mol), mol)),
                    t: Some((ExactRat::from_i64(t_k), kelvin)),
                },
                &mut budget,
            )
            .ok()?;
            let ans = format!("{:.2} Pa", p_pa.to_f64_approx());
            let steps = format!(
                "Ideal Gas Law: P * V = n * R * T (R = 8.31446261815324 J/(mol*K))\n\
                 P = ({n_mol} * 8.31446261815324 * {t_k}) / ({v_rat}) = {} Pa",
                p_pa.to_f64_approx()
            );
            Some(build_sample(
                id,
                "physics",
                "phys_thermo",
                tier.clamp(2, 4),
                TraceStyle::DirectCoT,
                0,
                vec![String::from("physics"), String::from("ideal_gas")],
                format!("Compute the pressure in Pa of {n_mol} mol of ideal gas in V = {v_rat} m^3 at T = {t_k} K."),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Carnot efficiency with °C -> K unit conversion
            let tc_c = rng.range_i64(0, 120);
            let th_c = tc_c + rng.range_i64(150, 500);
            let c_unit = lookup_unit("C", &mut budget).ok()?;
            let k_unit = lookup_unit("K", &mut budget).ok()?;
            let tc_r = ExactRat::from_i64(tc_c);
            let th_r = ExactRat::from_i64(th_c);
            let tc_k = convert_rat(&tc_r, &c_unit, &k_unit, &mut budget).ok()?;
            let th_k = convert_rat(&th_r, &c_unit, &k_unit, &mut budget).ok()?;
            let eta = carnot_efficiency(&tc_r, &c_unit, &th_r, &c_unit, &mut budget).ok()?;
            let ans = eta.to_string();
            let steps = format!(
                "Convert temperatures to Kelvin: T_cold = {tc_c} + 273.15 = {tc_k} K, T_hot = {th_c} + 273.15 = {th_k} K\n\
                 eta_max = 1 - T_cold / T_hot = 1 - ({tc_k}) / ({th_k}) = {ans}"
            );
            Some(build_sample(
                id,
                "physics",
                "phys_thermo",
                tier.clamp(2, 3),
                TraceStyle::DirectCoT,
                1,
                vec![String::from("physics"), String::from("carnot"), String::from("units")],
                format!("Find the maximum exact Carnot efficiency between {tc_c} °C and {th_c} °C."),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Heat transfer Q = m * c * delta_T
            let m = rng.range_i64(1, 8);
            let c_spec = *rng.choose(&[4184i64, 900, 385, 450]);
            let dt = rng.range_i64(5, 45);
            let q = heat_transfer(
                &ExactRat::from_i64(m),
                &ExactRat::from_i64(c_spec),
                &ExactRat::from_i64(dt),
                &mut budget,
            )
            .ok()?;
            let ans = format!("{q} J");
            let steps = format!("Q = m * c * delta_T = {m} kg * {c_spec} J/(kg*K) * {dt} K = {q} J");
            Some(build_sample(
                id,
                "physics",
                "phys_thermo",
                1,
                TraceStyle::DirectCoT,
                2,
                vec![String::from("physics"), String::from("heat_transfer")],
                format!("How much heat Q is required to raise {m} kg (c = {c_spec} J/(kg*K)) by {dt} K?"),
                steps,
                ans,
                rng,
            ))
        }
    }
}

pub fn gen_phys_waves_optics(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    if rng.chance(50) {
        let f_cm = rng.range_i64(5, 25);
        let d_o = f_cm + rng.range_i64(4, 30);
        let res = solve_thin_lens(
            &ExactRat::from_i64(f_cm),
            &ExactRat::from_i64(d_o),
            &mut budget,
        )
        .ok()?;
        let kind = if res.is_real { "real" } else { "virtual" };
        let ans = format!("d_i = {} cm, M = {}", res.image_dist, res.magnification);
        let steps = format!(
            "Thin lens formula: 1/d_i = 1/f - 1/d_o = 1/{f_cm} - 1/{d_o}\n\
             d_i = {} cm ({kind} image)\n\
             Magnification M = -d_i / d_o = {}",
            res.image_dist, res.magnification
        );
        Some(build_sample(
            id,
            "physics",
            "phys_waves_optics",
            tier.clamp(2, 4),
            TraceStyle::DirectCoT,
            0,
            vec![String::from("physics"), String::from("optics")],
            format!("An object is placed d_o = {d_o} cm from a converging lens of focal length f = {f_cm} cm. Find exact image distance d_i and magnification M."),
            steps,
            ans,
            rng,
        ))
    } else {
        let f = rng.range_i64(50, 800);
        let lam_cm = rng.range_i64(5, 90);
        let lam_m = ExactRat::new(qedx_core::ExactInt::from_i64(lam_cm), qedx_core::ExactInt::from_i64(100), &mut budget).ok()?;
        let v = wave_speed(&ExactRat::from_i64(f), &lam_m, &mut budget).ok()?;
        let v_disp = fmt_rat_with_decimal(&v);
        let ans = format!("{v_disp} m/s");
        let steps = format!(
            "Convert wavelength: lambda = {lam_cm} cm = {} m\n\
             Wave speed v = f * lambda = {f} Hz * {} m = {v_disp} m/s",
            fmt_rat_with_decimal(&lam_m),
            fmt_rat_with_decimal(&lam_m)
        );
        Some(build_sample(
            id,
            "physics",
            "phys_waves_optics",
            tier.min(2),
            TraceStyle::DirectCoT,
            1,
            vec![String::from("physics"), String::from("waves")],
            format!("A wave has frequency {f} Hz and wavelength {lam_cm} cm. Find its speed in m/s."),
            steps,
            ans,
            rng,
        ))
    }
}

pub fn gen_phys_fluids_em(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 3 {
        0 => {
            let p0 = ExactRat::from_i64(101_325);
            const LIQUIDS: [(&str, i64); 5] = [
                ("water", 1000),
                ("seawater", 1025),
                ("olive oil", 920),
                ("glycerin", 1260),
                ("ethanol", 789),
            ];
            let (liq, rho_i) = *rng.choose(&LIQUIDS);
            let rho = ExactRat::from_i64(rho_i);
            let g = ExactRat::new(qedx_core::ExactInt::from_i64(98), qedx_core::ExactInt::from_i64(10), &mut budget).ok()?;
            let h = ExactRat::from_i64(rng.range_i64(2, 400));
            let p = hydrostatic_pressure(&p0, &rho, &g, &h, &mut budget).ok()?;
            let p_disp = fmt_rat_with_decimal(&p);
            let ans = format!("{p_disp} Pa");
            let steps = format!("P = P0 + rho * g * h = 101325 + {rho_i} * 9.8 * {h} = {p_disp} Pa");
            Some(build_sample(
                id,
                "physics",
                "phys_fluids_em",
                2,
                TraceStyle::DirectCoT,
                0,
                vec![String::from("physics"), String::from("fluids")],
                format!("Calculate absolute hydrostatic pressure at depth {h} m in {liq} (rho = {rho_i} kg/m^3, g = 9.8 m/s^2, P0 = 101325 Pa)."),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            let c_uf = rng.range_i64(2, 2000);
            let c = ExactRat::new(qedx_core::ExactInt::from_i64(c_uf), qedx_core::ExactInt::from_i64(1_000_000), &mut budget).ok()?;
            let v = ExactRat::from_i64(rng.range_i64(5, 400));
            let u = capacitor_energy(&c, &v, &mut budget).ok()?;
            let u_disp = fmt_rat_with_decimal(&u);
            let ans = format!("{u_disp} J");
            let steps = format!(
                "Convert C = {c_uf} uF = {c} F\n\
                 U = (1/2) * C * V^2 = (1/2) * ({c}) * {v}^2 = {u_disp} J"
            );
            Some(build_sample(
                id,
                "physics",
                "phys_fluids_em",
                2,
                TraceStyle::DirectCoT,
                1,
                vec![String::from("physics"), String::from("electromagnetism")],
                format!("Find the exact electrostatic energy stored in a {c_uf} uF capacitor charged to {v} V."),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            let v_cm3 = rng.range_i64(50, 9500);
            let vol = ExactRat::new(qedx_core::ExactInt::from_i64(v_cm3), qedx_core::ExactInt::from_i64(1_000_000), &mut budget).ok()?;
            let rho = ExactRat::from_i64(1000);
            let g = ExactRat::new(qedx_core::ExactInt::from_i64(98), qedx_core::ExactInt::from_i64(10), &mut budget).ok()?;
            let fb = buoyant_force(&rho, &vol, &g, &mut budget).ok()?;
            let fb_disp = fmt_rat_with_decimal(&fb);
            let ans = format!("{fb_disp} N");
            let steps = format!(
                "Convert V = {v_cm3} cm^3 = {} m^3\n\
                 F_b = rho * V * g = 1000 * ({vol}) * 9.8 = {fb_disp} N",
                fmt_rat_with_decimal(&vol)
            );
            Some(build_sample(
                id,
                "physics",
                "phys_fluids_em",
                tier.clamp(2, 3),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("physics"), String::from("buoyancy")],
                format!("A {v_cm3} cm^3 object is submerged in water (rho = 1000 kg/m^3, g = 9.8 m/s^2). Find buoyant force in N."),
                steps,
                ans,
                rng,
            ))
        }
    }
}

pub fn gen_phys_ode(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 3 {
        0 => {
            let r = ExactRat::from_i64(rng.range_i64(1, 90));
            let l = ExactRat::from_i64(rng.range_i64(1, 45));
            let c = ExactRat::from_i64(rng.range_i64(1, 35));
            let res = classify_rlc(&r, &l, &c, &mut budget).ok()?;
            let ans = format!("{:?}", res.damping);
            let steps = format!(
                "alpha = R / (2L) = {r} / (2*{l}) = {}\n\
                 omega0^2 = 1 / (L*C) = {}\n\
                 Discriminant alpha^2 - omega0^2 = {} -> {:?}",
                res.alpha, res.omega0_sq, res.discriminant, res.damping
            );
            Some(build_sample(
                id,
                "physics",
                "phys_ode",
                tier.max(3),
                TraceStyle::DirectCoT,
                0,
                vec![String::from("ode"), String::from("rlc")],
                format!("Classify the damping regime of a series RLC circuit with R = {r} ohm, L = {l} H, C = {c} F."),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            let r = ExactRat::from_i64(rng.range_i64(2, 90));
            let c = ExactRat::from_i64(rng.range_i64(1, 45));
            let v0 = ExactRat::from_i64(rng.range_i64(5, 240));
            let mut arena = ExprArena::new();
            let t_sym = arena.intern_sym("t");
            let sol = solve_rc_charging(&mut arena, &r, &c, &v0, t_sym, &mut budget).ok()?;
            let raw_v = format_expr(&arena, sol.voltage_expr, FormatKind::Plain);
            let ans = if sol.tau_s == ExactRat::one() {
                format!("{v0}*(1 - exp(-t))")
            } else {
                format!("{v0}*(1 - exp(-t/{}))", sol.tau_s)
            };
            if !is_equiv_str(&ans, &raw_v, &mut budget).equivalent {
                return None;
            }
            let steps = format!(
                "Solve R*C*dV/dt + V = V0, V(0) = 0 with time constant tau = R*C = {r}*{c} = {} s:\n\
                 V(t) = V0*(1 - exp(-t/tau)) = {ans}",
                sol.tau_s
            );
            Some(build_sample(
                id,
                "physics",
                "phys_ode",
                tier.max(3),
                TraceStyle::DirectCoT,
                1,
                vec![String::from("ode"), String::from("rc")],
                format!("Find V(t) for an initially uncharged RC circuit with R = {r} ohm, C = {c} F, supply V0 = {v0} V."),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            let k_mult = rng.range_i64(1, 20);
            let m = ExactRat::from_i64(rng.range_i64(1, 40));
            let k = m.mul(&ExactRat::from_i64(k_mult * k_mult), &mut budget).ok()?;
            let x0 = ExactRat::from_i64(rng.range_i64(1, 50));
            let v0 = ExactRat::from_i64(0);
            let mut arena = ExprArena::new();
            let t_sym = arena.intern_sym("t");
            let sol = solve_harmonic_oscillator(&mut arena, &m, &k, &x0, &v0, t_sym, &mut budget).ok()?;
            let ans = format_expr(&arena, sol.position_expr, FormatKind::Plain);
            let steps = format!(
                "omega^2 = k / m = {}, so omega = {}\n\
                 Period T = 2*pi/omega = {}\n\
                 General solution x(t) = x0*cos(omega*t) + (v0/omega)*sin(omega*t) = {ans}",
                sol.omega_sq,
                format_expr(&arena, sol.omega_expr, FormatKind::Plain),
                format_expr(&arena, sol.period_expr, FormatKind::Plain),
            );
            Some(build_sample(
                id,
                "physics",
                "phys_ode",
                tier.max(4),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("ode"), String::from("sho")],
                format!("Find x(t) for mass m = {m} kg on spring k = {k} N/m released from rest at x(0) = {x0} m."),
                steps,
                ans,
                rng,
            ))
        }
    }
}

pub fn gen_phys_units_dense(
    id: u64,
    tier: u8,
    diff_cfg: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 3 {
        0 => {
            if rng.chance(60) {
                let kmh = rng.range_i64(2, 900);
                let u_from = lookup_unit("km/h", &mut budget).ok()?;
                let u_to = lookup_unit("m/s", &mut budget).ok()?;
                let ms = convert_rat(&ExactRat::from_i64(kmh), &u_from, &u_to, &mut budget).ok()?;
                let ms_disp = fmt_rat_with_decimal(&ms);
                let ans = format!("{ms_disp} m/s");
                let use_tir = diff_cfg.include_tir && should_emit_tir(trace_mode, 25, rng);
                let (style, steps) = if use_tir {
                    (TraceStyle::Tir, format!("<c>convert({kmh}, km/h, m/s)</c><r>{ms} m/s</r>"))
                } else {
                    (
                        TraceStyle::DirectCoT,
                        format!(
                            "{kmh} km/h * (1000 m / 1 km) * (1 h / 3600 s) = {kmh} * (5 / 18) m/s = {ans}"
                        ),
                    )
                };
                Some(build_sample(
                    id,
                    "physics",
                    "phys_units_dense",
                    1,
                    style,
                    0,
                    vec![String::from("units"), String::from("simplify")],
                    format!("Convert {kmh} km/h to m/s with unit cancellation steps."),
                    steps,
                    ans,
                    rng,
                ))
            } else {
                let ms = rng.range_i64(1, 350);
                let u_from = lookup_unit("m/s", &mut budget).ok()?;
                let u_to = lookup_unit("km/h", &mut budget).ok()?;
                let kmh = convert_rat(&ExactRat::from_i64(ms), &u_from, &u_to, &mut budget).ok()?;
                let kmh_disp = fmt_rat_with_decimal(&kmh);
                let ans = format!("{kmh_disp} km/h");
                let steps = format!(
                    "{ms} m/s * (1 km / 1000 m) * (3600 s / 1 h) = {ms} * (18 / 5) km/h = {ans}"
                );
                Some(build_sample(
                    id,
                    "physics",
                    "phys_units_dense",
                    1,
                    TraceStyle::DirectCoT,
                    3,
                    vec![String::from("units"), String::from("simplify")],
                    format!("Convert {ms} m/s to km/h with exact unit cancellation."),
                    steps,
                    ans,
                    rng,
                ))
            }
        }
        1 => {
            let c_temp = rng.range_i64(-120, 1500);
            if rng.chance(55) {
                let u_c = lookup_unit("C", &mut budget).ok()?;
                let u_f = lookup_unit("F", &mut budget).ok()?;
                let f_val = convert_rat(&ExactRat::from_i64(c_temp), &u_c, &u_f, &mut budget).ok()?;
                let f_disp = fmt_rat_with_decimal(&f_val);
                let ans = format!("{f_disp} F");
                let steps = format!(
                    "F = (9/5)*C + 32\n\
                     F = (9/5)*({c_temp}) + 32 = {ans}"
                );
                Some(build_sample(
                    id,
                    "physics",
                    "phys_units_dense",
                    1,
                    TraceStyle::DirectCoT,
                    1,
                    vec![String::from("units"), String::from("temperature")],
                    format!("Convert {c_temp} °C exactly to degrees Fahrenheit."),
                    steps,
                    ans,
                    rng,
                ))
            } else {
                let u_c = lookup_unit("C", &mut budget).ok()?;
                let u_k = lookup_unit("K", &mut budget).ok()?;
                let k_val = convert_rat(&ExactRat::from_i64(c_temp), &u_c, &u_k, &mut budget).ok()?;
                let k_disp = fmt_rat_with_decimal(&k_val);
                let ans = format!("{k_disp} K");
                let steps = format!("T(K) = T(°C) + 273.15 = {c_temp} + 273.15 = {ans}");
                Some(build_sample(
                    id,
                    "physics",
                    "phys_units_dense",
                    1,
                    TraceStyle::DirectCoT,
                    4,
                    vec![String::from("units"), String::from("temperature")],
                    format!("Convert {c_temp} °C exactly to Kelvin (K)."),
                    steps,
                    ans,
                    rng,
                ))
            }
        }
        _ => {
            const SCALES: [(&str, &str, i64); 4] = [
                ("kJ", "J", 1000),
                ("MJ", "kJ", 1000),
                ("kPa", "Pa", 1000),
                ("MPa", "kPa", 1000),
            ];
            let (from_u, to_u, factor) = *rng.choose(&SCALES);
            let val = rng.range_i64(2, 5000);
            let u_from = lookup_unit(from_u, &mut budget).ok()?;
            let u_to = lookup_unit(to_u, &mut budget).ok()?;
            let out_val = convert_rat(&ExactRat::from_i64(val), &u_from, &u_to, &mut budget).ok()?;
            let ans = format!("{out_val} {to_u}");
            let steps = format!("1 {from_u} = {factor} {to_u} => {val} {from_u} * ({factor} {to_u} / 1 {from_u}) = {ans}");
            Some(build_sample(
                id,
                "physics",
                "phys_units_dense",
                tier.min(2),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("units")],
                format!("Express {val} {from_u} in {to_u}."),
                steps,
                ans,
                rng,
            ))
        }
    }
}

pub fn gen_phys_dimcheck(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let dims = vec![
        (String::from("F"), parse_dim_name("force")?),
        (String::from("m"), parse_dim_name("mass")?),
        (String::from("a"), parse_dim_name("accel")?),
        (String::from("v"), parse_dim_name("velocity")?),
        (String::from("E"), parse_dim_name("energy")?),
        (String::from("P"), parse_dim_name("power")?),
        (String::from("p"), parse_dim_name("pressure")?),
        (String::from("h"), parse_dim_name("length")?),
        (String::from("t"), parse_dim_name("time")?),
        (String::from("q"), parse_dim_name("charge")?),
        (String::from("I"), parse_dim_name("current")?),
        (String::from("V"), parse_dim_name("voltage")?),
        (String::from("R"), parse_dim_name("resistance")?),
        (String::from("f"), parse_dim_name("frequency")?),
        (String::from("J"), parse_dim_name("momentum")?),
        (String::from("A"), parse_dim_name("area")?),
    ];

    const VALID_EQS: [&str; 20] = [
        "F = m * a",
        "E = 1/2 * m * v^2",
        "P = F * v",
        "E = F * h",
        "p = F / h^2",
        "p = F / A",
        "F = E / h",
        "P = E / t",
        "a = v^2 / h",
        "J = m * v",
        "J = F * t",
        "v = a * t",
        "h = v * t",
        "A = h^2",
        "q = I * t",
        "V = I * R",
        "P = V * I",
        "P = I^2 * R",
        "E = q * V",
        "f = 1 / t",
    ];
    let is_valid = rng.chance(55);
    let eq = if is_valid {
        let base = *rng.choose(&VALID_EQS);
        let k = rng.range_i64(1, 25);
        if k == 1 {
            String::from(base)
        } else {
            let (lhs, rhs) = base.split_once(" = ")?;
            format!("{lhs} = {k} * ({rhs})")
        }
    } else {
        let p = rng.range_i64(1, 12);
        match rng.next_u64() % 20 {
            0 => format!("F = m * v^{p}"),
            1 => format!("E = m * a^{p}"),
            2 => format!("P = m * v^{p}"),
            3 => format!("p = F * h^{p}"),
            4 => format!("F = P * h^{p}"),
            5 => format!("E = F * v^{p}"),
            6 => format!("a = v * h^{p}"),
            7 => format!("p = E * h^{p}"),
            8 => format!("J = m * a^{p}"),
            9 => format!("V = I * t^{p}"),
            10 => format!("P = V * R^{p}"),
            11 => format!("E = q * R^{p}"),
            12 => format!("q = I * R^{p}"),
            13 => format!("f = v * t^{p}"),
            14 => format!("v = a * t^{}", p + 1),
            15 => format!("A = h * t^{p}"),
            16 => format!("P = F * t^{p}"),
            17 => format!("J = E * t^{p}"),
            18 => format!("V = q * I^{p}"),
            _ => format!("R = V * I^{p}"),
        }
    };

    let rel = parse_expr(&eq, ParseMode::Strict, &mut arena, &mut budget).ok()?;
    let res = prove_dimensional_consistency(&arena, rel, &dims);
    if res.valid != is_valid {
        return None;
    }
    let ans = if is_valid { String::from("Valid") } else { String::from("Invalid") };
    Some(build_sample(
        id,
        "physics",
        "phys_dimcheck",
        tier.clamp(2, 4),
        TraceStyle::ProofAndRefutation,
        if is_valid { 0 } else { 1 },
        vec![String::from("dimcheck"), String::from("physics")],
        format!("Check whether the physical equation {eq} is dimensionally consistent in SI."),
        res.steps.join("\n"),
        ans,
        rng,
    ))
}
