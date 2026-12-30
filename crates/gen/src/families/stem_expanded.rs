use qedx_chem::{
    classify_sub_elim, colligative_delta_t, ir_band_group, nmr_multiplicity, vsepr_geometry,
};
use qedx_core::{
    Budget, ExactInt, ExactRat, Point2Rat, bayes_posterior, discrete_moments, intersect_lines_2d,
    markov_steady_state_2x2, point_to_line_dist_sq_2d, solid_volume_pi_coeff, triangle_area_2d,
    uniform_moments,
};
use qedx_phys::{
    RigidBodyShape, angular_momentum_omega2, double_slit_fringe_spacing, faraday_emf,
    infinite_well_energy_ratio, moment_of_inertia, rolling_incline_speed_sq,
};

use crate::config::{SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{build_sample, should_emit_tir};
use crate::rng::SplitMix64;

fn rat(n: i64, d: i64, budget: &mut Budget) -> Option<ExactRat> {
    ExactRat::new(ExactInt::from_i64(n), ExactInt::from_i64(d), budget).ok()
}

/// Analytic & 3D solid geometry family (`math_geometry_analytic`, L2).
pub fn gen_math_geometry_analytic(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            // Exact triangle area via shoelace formula
            let x1 = rng.range_i64(-15, 15);
            let y1 = rng.range_i64(-15, 15);
            let x2 = rng.range_i64(-15, 15);
            let y2 = rng.range_i64(-15, 15);
            let x3 = rng.range_i64(-15, 15);
            let y3 = rng.range_i64(-15, 15);
            let p1 = Point2Rat {
                x: ExactRat::from_i64(x1),
                y: ExactRat::from_i64(y1),
            };
            let p2 = Point2Rat {
                x: ExactRat::from_i64(x2),
                y: ExactRat::from_i64(y2),
            };
            let p3 = Point2Rat {
                x: ExactRat::from_i64(x3),
                y: ExactRat::from_i64(y3),
            };
            let area = triangle_area_2d(&p1, &p2, &p3, &mut budget).ok()?;
            if area.is_zero() {
                return None;
            }
            let ans = area.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!(
                        "<c>triangle_area({x1}, {y1}, {x2}, {y2}, {x3}, {y3})</c><r>{ans}</r>"
                    ),
                )
            } else {
                let det = x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2);
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Apply shoelace formula A = |x1*(y2 - y3) + x2*(y3 - y1) + x3*(y1 - y2)| / 2\n\
                         Determinant term: {x1}*({y2} - {y3}) + {x2}*({y3} - {y1}) + {x3}*({y1} - {y2}) = {det}\n\
                         Half magnitude: |{det}| / 2 = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "math_geometry_analytic",
                tier.max(2),
                style,
                0,
                vec![String::from("geometry"), String::from("shoelace"), String::from("area")],
                format!(
                    "Find the exact area of the triangle with vertices ({x1}, {y1}), ({x2}, {y2}), and ({x3}, {y3})."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Exact squared distance from point to line
            let x0 = rng.range_i64(-12, 12);
            let y0 = rng.range_i64(-12, 12);
            let a = rng.range_i64(1, 12);
            let b = rng.range_i64(-12, 12);
            if b == 0 {
                return None;
            }
            let c = rng.range_i64(-20, 20);
            let d2 = point_to_line_dist_sq_2d(
                &Point2Rat {
                    x: ExactRat::from_i64(x0),
                    y: ExactRat::from_i64(y0),
                },
                &ExactRat::from_i64(a),
                &ExactRat::from_i64(b),
                &ExactRat::from_i64(c),
                &mut budget,
            )
            .ok()?;
            let ans = d2.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>point_line_dist2({x0}, {y0}, {a}, {b}, {c})</c><r>{ans}</r>"),
                )
            } else {
                let numer = a * x0 + b * y0 + c;
                let denom = a * a + b * b;
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Squared point-to-line distance: d^2 = (a*x0 + b*y0 + c)^2 / (a^2 + b^2)\n\
                         Numerator: ({a})*({x0}) + ({b})*({y0}) + ({c}) = {numer}, squared = {}\n\
                         Denominator: ({a})^2 + ({b})^2 = {denom}\n\
                         Reduced ratio: d^2 = {ans}",
                        numer * numer
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "math_geometry_analytic",
                tier.max(2),
                style,
                1,
                vec![String::from("geometry"), String::from("line_distance")],
                format!(
                    "Compute the exact squared Euclidean distance from point ({x0}, {y0}) to the line {a}*x + ({b})*y + ({c}) = 0."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            // Exact 2D line intersection
            if trace_mode == TraceMode::Tir {
                return None;
            }
            let a1 = rng.range_i64(1, 9);
            let b1 = rng.range_i64(-9, 9);
            let a2 = rng.range_i64(-9, 9);
            let b2 = rng.range_i64(1, 9);
            let x_true = rng.range_i64(-10, 10);
            let y_true = rng.range_i64(-10, 10);
            let c1 = a1 * x_true + b1 * y_true;
            let c2 = a2 * x_true + b2 * y_true;
            let pt = intersect_lines_2d(
                &ExactRat::from_i64(a1),
                &ExactRat::from_i64(b1),
                &ExactRat::from_i64(c1),
                &ExactRat::from_i64(a2),
                &ExactRat::from_i64(b2),
                &ExactRat::from_i64(c2),
                &mut budget,
            )
            .ok()??;
            let ans = format!("({}, {})", pt.x, pt.y);
            let det = a1 * b2 - a2 * b1;
            let steps = format!(
                "Determinant: det = ({a1})*({b2}) - ({a2})*({b1}) = {det}\n\
                 Cramer's rule: x = (({c1})*({b2}) - ({c2})*({b1})) / ({det}) = {}\n\
                 y = (({a1})*({c2}) - ({a2})*({c1})) / ({det}) = {}",
                pt.x, pt.y
            );
            Some(build_sample(
                id,
                "math",
                "math_geometry_analytic",
                tier.max(2),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("geometry"), String::from("line_intersection")],
                format!(
                    "Find the intersection point of the lines {a1}*x + ({b1})*y = {c1} and ({a2})*x + {b2}*y = {c2}."
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Exact 3D solid volume in multiples of pi
            if trace_mode == TraceMode::Tir {
                return None;
            }
            const KINDS: [&str; 3] = ["sphere", "cylinder", "cone"];
            let kind = *rng.choose(&KINDS);
            let r_i = rng.range_i64(1, 20);
            let h_i = rng.range_i64(2, 30);
            let r_rat = ExactRat::from_i64(r_i);
            let h_rat = ExactRat::from_i64(h_i);
            let coeff = solid_volume_pi_coeff(
                kind,
                &r_rat,
                if kind == "sphere" { None } else { Some(&h_rat) },
                &mut budget,
            )
            .ok()?;
            let ans = format!("{coeff}*pi");
            let (prompt, formula_line) = match kind {
                "sphere" => (
                    format!("Find the exact volume of a sphere with radius r = {r_i} (in terms of pi)."),
                    format!("Sphere volume: V = (4/3)*pi*r^3 = (4/3)*({r_i}^3)*pi = {ans}"),
                ),
                "cylinder" => (
                    format!("Find the exact volume of a right circular cylinder with radius r = {r_i} and height h = {h_i} (in terms of pi)."),
                    format!("Cylinder volume: V = pi*r^2*h = ({r_i}^2)*{h_i}*pi = {ans}"),
                ),
                _ => (
                    format!("Find the exact volume of a right circular cone with radius r = {r_i} and height h = {h_i} (in terms of pi)."),
                    format!("Cone volume: V = (1/3)*pi*r^2*h = (1/3)*({r_i}^2)*{h_i}*pi = {ans}"),
                ),
            };
            Some(build_sample(
                id,
                "math",
                "math_geometry_analytic",
                tier.max(2),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("geometry"), String::from("solid_volume")],
                prompt,
                formula_line,
                ans,
                rng,
            ))
        }
    }
}

/// Bayesian inference, Markov chains & random-variable moments (`math_prob_stochastic`, L3).
pub fn gen_math_prob_stochastic(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            // Exact Bayesian posterior
            let p_den = rng.range_i64(5, 40);
            let p_num = rng.range_i64(1, p_den - 1);
            let l_den = rng.range_i64(4, 20);
            let l_num = rng.range_i64(1, l_den - 1);
            let fp_den = rng.range_i64(5, 25);
            let fp_num = rng.range_i64(1, fp_den - 1);

            let prior = rat(p_num, p_den, &mut budget)?;
            let lik = rat(l_num, l_den, &mut budget)?;
            let fp = rat(fp_num, fp_den, &mut budget)?;
            let post = bayes_posterior(&prior, &lik, &fp, &mut budget).ok()?;
            let ans = post.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>bayes({prior}, {lik}, {fp})</c><r>{ans}</r>"),
                )
            } else {
                let comp = ExactRat::one().sub(&prior, &mut budget).ok()?;
                let num = prior.mul(&lik, &mut budget).ok()?;
                let false_term = comp.mul(&fp, &mut budget).ok()?;
                let ev = num.add(&false_term, &mut budget).ok()?;
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Bayes theorem: P(A|B) = P(A)*P(B|A) / (P(A)*P(B|A) + (1-P(A))*P(B|~A))\n\
                         Joint numerator: ({prior})*({lik}) = {num}\n\
                         Evidence denominator: {num} + ({comp})*({fp}) = {ev}\n\
                         Posterior: P(A|B) = ({num}) / ({ev}) = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "math_prob_stochastic",
                tier.max(3),
                style,
                0,
                vec![String::from("probability"), String::from("bayes")],
                format!(
                    "In a Bayes test problem, prior P(A) = {prior}, sensitivity P(B|A) = {lik}, and false-positive rate P(B|~A) = {fp}. Compute the exact posterior probability P(A|B)."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Exact 2-state Markov stationary distribution
            let d1 = rng.range_i64(2, 16);
            let n1 = rng.range_i64(1, d1 - 1);
            let d2 = rng.range_i64(2, 16);
            let n2 = rng.range_i64(1, d2 - 1);
            let p01 = rat(n1, d1, &mut budget)?;
            let p10 = rat(n2, d2, &mut budget)?;
            let (pi0, pi1) = markov_steady_state_2x2(&p01, &p10, &mut budget).ok()?;
            let ans = format!("[{pi0}, {pi1}]");
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>markov2({p01}, {p10})</c><r>{ans}</r>"),
                )
            } else {
                let sum_p = p01.add(&p10, &mut budget).ok()?;
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Detailed balance for 2-state Markov chain: pi_0 * p01 = pi_1 * p10 and pi_0 + pi_1 = 1\n\
                         Denominator p01 + p10 = {p01} + {p10} = {sum_p}\n\
                         pi_0 = ({p10}) / ({sum_p}) = {pi0}, pi_1 = ({p01}) / ({sum_p}) = {pi1}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "math_prob_stochastic",
                tier.max(3),
                style,
                1,
                vec![String::from("stochastic"), String::from("markov")],
                format!(
                    "Find the exact stationary distribution [pi_0, pi_1] of a 2-state Markov chain with transition rates P(0->1) = {p01} and P(1->0) = {p10}."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            // Discrete E[X] and Var[X]
            if trace_mode == TraceMode::Tir {
                return None;
            }
            let x1 = rng.range_i64(-5, 3);
            let x2 = x1 + rng.range_i64(1, 6);
            let x3 = x2 + rng.range_i64(1, 6);
            let den = rng.range_i64(4, 20);
            let a = rng.range_i64(1, den - 2);
            let b = rng.range_i64(1, den - a - 1);
            let c = den - a - b;
            let p1 = rat(a, den, &mut budget)?;
            let p2 = rat(b, den, &mut budget)?;
            let p3 = rat(c, den, &mut budget)?;
            let (mu, var) = discrete_moments(
                &[
                    ExactRat::from_i64(x1),
                    ExactRat::from_i64(x2),
                    ExactRat::from_i64(x3),
                ],
                &[p1.clone(), p2.clone(), p3.clone()],
                &mut budget,
            )
            .ok()?;
            let ans = format!("E[X]={mu}, Var[X]={var}");
            let steps = format!(
                "Verify probability sum: {p1} + {p2} + {p3} = 1\n\
                 Mean: E[X] = ({x1})*({p1}) + ({x2})*({p2}) + ({x3})*({p3}) = {mu}\n\
                 Variance: Var[X] = E[X^2] - E[X]^2 = {var}"
            );
            Some(build_sample(
                id,
                "math",
                "math_prob_stochastic",
                tier.max(3),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("probability"), String::from("moments")],
                format!(
                    "A discrete random variable X takes values {x1}, {x2}, {x3} with probabilities {p1}, {p2}, {p3}. Compute exact E[X] and Var[X]."
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Continuous Uniform(a, b) mean and variance
            if trace_mode == TraceMode::Tir {
                return None;
            }
            let a = rng.range_i64(-15, 15);
            let width = rng.range_i64(2, 24);
            let b = a + width;
            let (mu, var) = uniform_moments(
                &ExactRat::from_i64(a),
                &ExactRat::from_i64(b),
                &mut budget,
            )
            .ok()?;
            let ans = format!("E[X]={mu}, Var[X]={var}");
            let steps = format!(
                "For X ~ Uniform({a}, {b}):\n\
                 E[X] = ({a} + {b}) / 2 = {mu}\n\
                 Var[X] = ({b} - ({a}))^2 / 12 = {}/12 = {var}",
                width * width
            );
            Some(build_sample(
                id,
                "math",
                "math_prob_stochastic",
                tier.max(3),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("probability"), String::from("uniform")],
                format!(
                    "Find the exact mean E[X] and variance Var[X] of a continuous random variable X ~ Uniform({a}, {b})."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

/// Rotational rigid-body dynamics, Maxwell-Faraday induction, double-slit optics & quantum well (`phys_rotational_maxwell`, L5).
pub fn gen_phys_rotational_maxwell(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 5 {
        0 => {
            // Moment of inertia I = k * m * R^2
            let shape = *rng.choose(&RigidBodyShape::ALL);
            let m_i = rng.range_i64(1, 30);
            let r_i = rng.range_i64(1, 15);
            let m = ExactRat::from_i64(m_i);
            let r = ExactRat::from_i64(r_i);
            let k = shape.inertia_factor(&mut budget).ok()?;
            let inertia = moment_of_inertia(shape, &m, &r, &mut budget).ok()?;
            let ans = inertia.to_string();
            let sname = shape.as_str();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>inertia({sname}, {m_i}, {r_i})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Inertia factor for {sname}: k = {k}\n\
                         I = k * m * R^2 = ({k}) * {m_i} * ({r_i})^2 = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_rotational_maxwell",
                tier.max(4),
                style,
                0,
                vec![String::from("physics"), String::from("rotation"), String::from("inertia")],
                format!(
                    "Compute the exact moment of inertia (in kg*m^2) of a uniform {sname} with mass m = {m_i} kg and radius/length R = {r_i} m."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Rolling incline v^2 = 2*g*h / (1 + k)
            let rolling_shapes = [
                RigidBodyShape::SolidSphere,
                RigidBodyShape::HollowSphere,
                RigidBodyShape::SolidCylinder,
                RigidBodyShape::ThinHoop,
            ];
            let shape = *rng.choose(&rolling_shapes);
            let h_i = rng.range_i64(1, 25);
            let g_i = 10i64;
            let k = shape.inertia_factor(&mut budget).ok()?;
            let v2 = rolling_incline_speed_sq(
                shape,
                &ExactRat::from_i64(h_i),
                &ExactRat::from_i64(g_i),
                &mut budget,
            )
            .ok()?;
            let ans = v2.to_string();
            let sname = shape.as_str();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>rolling_v2({sname}, {h_i}, {g_i})</c><r>{ans}</r>"),
                )
            } else {
                let denom = ExactRat::one().add(&k, &mut budget).ok()?;
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Energy conservation for rolling without slipping: m*g*h = 0.5*m*v^2*(1 + k)\n\
                         With {sname} (k = {k}), 1 + k = {denom}\n\
                         v^2 = (2 * {g_i} * {h_i}) / ({denom}) = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_rotational_maxwell",
                tier.max(4),
                style,
                1,
                vec![String::from("physics"), String::from("rotation"), String::from("rolling")],
                format!(
                    "A uniform {sname} rolls without slipping from rest down a ramp of height h = {h_i} m (g = {g_i} m/s^2). Find the exact squared speed v^2 at the bottom (in m^2/s^2)."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            // Maxwell-Faraday induced EMF = -N * dPhi_B/dt
            let n_turns = rng.range_i64(5, 250);
            let num = rng.range_i64(-20, 20);
            if num == 0 {
                return None;
            }
            let den = rng.range_i64(1, 10);
            let dflux = rat(num, den, &mut budget)?;
            let emf = faraday_emf(n_turns, &dflux, &mut budget).ok()?;
            let ans = emf.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>faraday_emf({n_turns}, {dflux})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Faraday-Lenz induction law: EMF = -N * (dPhi_B / dt)\n\
                         EMF = -({n_turns}) * ({dflux}) = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_rotational_maxwell",
                tier.max(4),
                style,
                2,
                vec![String::from("physics"), String::from("maxwell"), String::from("faraday_emf")],
                format!(
                    "A coil with N = {n_turns} turns experiences a magnetic flux change rate dPhi_B/dt = {dflux} Wb/s. Compute the exact induced EMF (in V) using Faraday's law."
                ),
                steps,
                ans,
                rng,
            ))
        }
        3 => {
            // Young's double-slit fringe spacing
            let lam_nm = rng.range_i64(400, 750);
            let l_m = rng.range_i64(1, 5);
            let d_mm_tenths = rng.range_i64(2, 20);
            // Express exact ratios in mm: lambda in nm = lam_nm * 1e-6 mm, L in m = l_m * 1000 mm, d in mm = d_mm_tenths / 10
            let lambda = rat(lam_nm, 1_000_000, &mut budget)?;
            let screen = ExactRat::from_i64(l_m * 1000);
            let slit = rat(d_mm_tenths, 10, &mut budget)?;
            let dy = double_slit_fringe_spacing(&lambda, &screen, &slit, &mut budget).ok()?;
            let ans = dy.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>double_slit({lambda}, {screen}, {slit})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Double-slit fringe spacing (in mm): dy = lambda * L / d\n\
                         With lambda = {lambda} mm, L = {screen} mm, d = {slit} mm:\n\
                         dy = ({lambda}) * ({screen}) / ({slit}) = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_rotational_maxwell",
                tier.max(4),
                style,
                3,
                vec![String::from("physics"), String::from("optics"), String::from("double_slit")],
                format!(
                    "In a double-slit interference experiment, light of wavelength lambda = {lambda} mm strikes a screen at L = {screen} mm with slit separation d = {slit} mm. Find the exact fringe spacing in mm."
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            if trace_mode == TraceMode::Tir {
                return None;
            }
            // Angular momentum conservation OR 1D infinite quantum well ratio
            if rng.chance(50) {
                let i1_i = rng.range_i64(2, 20);
                let w1_i = rng.range_i64(1, 15);
                let i2_i = rng.range_i64(1, 20);
                let w2 = angular_momentum_omega2(
                    &ExactRat::from_i64(i1_i),
                    &ExactRat::from_i64(w1_i),
                    &ExactRat::from_i64(i2_i),
                    &mut budget,
                )
                .ok()?;
                let ans = w2.to_string();
                let steps = format!(
                    "No external torque: L = I1 * omega1 = I2 * omega2\n\
                     omega2 = ({i1_i} * {w1_i}) / {i2_i} = {ans}"
                );
                Some(build_sample(
                    id,
                    "physics",
                    "phys_rotational_maxwell",
                    tier.max(4),
                    TraceStyle::DirectCoT,
                    4,
                    vec![String::from("physics"), String::from("rotation"), String::from("angular_momentum")],
                    format!(
                        "An isolated rotor changes its moment of inertia from I1 = {i1_i} kg*m^2 (at omega1 = {w1_i} rad/s) to I2 = {i2_i} kg*m^2. Find the exact final angular speed omega2 (in rad/s)."
                    ),
                    steps,
                    ans,
                    rng,
                ))
            } else {
                let n = rng.range_i64(2, 12) as u64;
                let ratio = infinite_well_energy_ratio(n);
                let ans = ratio.to_string();
                let steps = format!(
                    "1D infinite square well eigenvalues scale as E_n proportional to n^2\n\
                     E_{n} / E_1 = ({n}^2) / (1^2) = {ans}"
                );
                Some(build_sample(
                    id,
                    "physics",
                    "phys_rotational_maxwell",
                    tier.max(4),
                    TraceStyle::DirectCoT,
                    5,
                    vec![String::from("physics"), String::from("quantum"), String::from("infinite_well")],
                    format!(
                        "For a particle in a 1D infinite potential well, find the exact energy ratio E_{n} / E_1 between level n = {n} and the ground state n = 1."
                    ),
                    steps,
                    ans,
                    rng,
                ))
            }
        }
    }
}

/// Organic mechanisms (SN1/SN2/E1/E2), VSEPR 3D geometry, colligative properties & NMR/IR (`chem_organic_mechanisms`, L5).
pub fn gen_chem_organic_mechanisms(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            // SN1/SN2/E1/E2 classification
            const SUBS: [&str; 4] = ["methyl", "primary", "secondary", "tertiary"];
            const REAGS: [&str; 4] = [
                "strong_nu_weak_base",
                "strong_nu_strong_base",
                "bulky_base",
                "weak_nu_weak_base",
            ];
            const SOLS: [&str; 2] = ["polar_aprotic", "polar_protic"];
            let sub = *rng.choose(&SUBS);
            let reg = *rng.choose(&REAGS);
            let sol = *rng.choose(&SOLS);
            let out = classify_sub_elim(sub, reg, sol).ok()?;
            let ans = format!("{} ({}; {})", out.pathway, out.rate_law, out.stereochemistry);
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>mech_classify({sub}, {reg}, {sol})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Assess substrate steric hindrance ({sub}), reagent ({reg}), and solvent ({sol}).\n\
                         Dominant pathway: {}, rate law: {}, stereochemistry: {}.",
                        out.pathway, out.rate_law, out.stereochemistry
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "chem_organic_mechanisms",
                tier.max(4),
                style,
                0,
                vec![String::from("chemistry"), String::from("organic_mech")],
                format!(
                    "Classify the dominant substitution/elimination pathway (with rate law and stereochemistry) for substrate {sub}, reagent {reg}, in {sol} solvent."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // VSEPR hybridization & 3D geometry
            const PAIRS: [(u8, u8); 13] = [
                (2, 0), (3, 0), (2, 1), (4, 0), (3, 1), (2, 2),
                (5, 0), (4, 1), (3, 2), (2, 3), (6, 0), (5, 1), (4, 2),
            ];
            let &(bp, lp) = rng.choose(&PAIRS);
            let v = vsepr_geometry(bp, lp).ok()?;
            let ans = format!("{}, {} ({})", v.hybridization, v.molecular_geometry, v.ideal_angle);
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>vsepr({bp}, {lp})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Steric number SN = {bp} + {lp} = {} -> electron geometry: {}\n\
                         With {lp} lone pair(s): hybridization {}, molecular geometry {}, angle {}.",
                        v.steric_number, v.electron_geometry, v.hybridization, v.molecular_geometry, v.ideal_angle
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "chem_organic_mechanisms",
                tier.max(4),
                style,
                1,
                vec![String::from("chemistry"), String::from("vsepr")],
                format!(
                    "Determine the hybridization, molecular geometry, and ideal bond angle (via VSEPR) for a central atom with {bp} bonding pairs and {lp} lone pair(s)."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            // Exact rational colligative property Delta T = i * K * m
            let van_hoff = rng.range_i64(1, 4);
            let k_choices = [(51, 100), (186, 100), (253, 100), (512, 100)];
            let &(kn, kd) = rng.choose(&k_choices);
            let m_num = rng.range_i64(1, 40);
            let m_den = rng.range_i64(1, 10);
            let k_rat = rat(kn, kd, &mut budget)?;
            let m_rat = rat(m_num, m_den, &mut budget)?;
            let dt = colligative_delta_t(van_hoff, &k_rat, &m_rat, &mut budget).ok()?;
            let ans = dt.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>colligative_dt({van_hoff}, {k_rat}, {m_rat})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Colligative shift: Delta T = i * K * m\n\
                         With van't Hoff i = {van_hoff}, K = {k_rat}, molality m = {m_rat}:\n\
                         Delta T = {van_hoff} * ({k_rat}) * ({m_rat}) = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "chem_organic_mechanisms",
                tier.max(4),
                style,
                2,
                vec![String::from("chemistry"), String::from("colligative")],
                format!(
                    "Compute the exact colligative temperature shift Delta T (in K) for a solution with van't Hoff factor i = {van_hoff}, constant K = {k_rat} K/m, and molality m = {m_rat} m."
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            if trace_mode == TraceMode::Tir {
                return None;
            }
            if rng.chance(50) {
                let n = rng.range_i64(0, 6) as u8;
                let (mult, ratio) = nmr_multiplicity(n).ok()?;
                let ans = format!("{mult} ({ratio})");
                let steps = format!(
                    "First-order 1H NMR n+1 rule: {n} equivalent vicinal proton(s) split the signal into {} + 1 = {} lines.\n\
                     Pascal intensity ratio: {ratio} ({mult}).",
                    n,
                    n + 1
                );
                Some(build_sample(
                    id,
                    "chemistry",
                    "chem_organic_mechanisms",
                    tier.max(4),
                    TraceStyle::DirectCoT,
                    3,
                    vec![String::from("chemistry"), String::from("nmr"), String::from("spectroscopy")],
                    format!(
                        "In a first-order 1H NMR spectrum, predict the splitting multiplicity and Pascal intensity ratio for a proton coupled to {n} equivalent neighboring proton(s)."
                    ),
                    steps,
                    ans,
                    rng,
                ))
            } else {
                const BANDS: [(u32, bool); 6] = [
                    (3350, true),
                    (3380, false),
                    (2980, false),
                    (2210, false),
                    (1715, false),
                    (1640, false),
                ];
                let &(wn, broad) = rng.choose(&BANDS);
                let grp = ir_band_group(wn, broad);
                let ans = grp.to_string();
                let shape = if broad { "broad" } else { "sharp" };
                let steps = format!(
                    "Infrared diagnostic stretch at {wn} cm^-1 ({shape}) corresponds to {grp}."
                );
                Some(build_sample(
                    id,
                    "chemistry",
                    "chem_organic_mechanisms",
                    tier.max(4),
                    TraceStyle::DirectCoT,
                    4,
                    vec![String::from("chemistry"), String::from("ir"), String::from("spectroscopy")],
                    format!(
                        "Identify the characteristic functional group associated with a {shape} IR absorption band at {wn} cm^-1."
                    ),
                    steps,
                    ans,
                    rng,
                ))
            }
        }
    }
}
