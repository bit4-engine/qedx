use qedx_chem::{
    alkene_addition_regio, formal_charge, huckel_aromaticity, octahedral_cfse_dq,
    standard_cell_potential,
};
use qedx_core::{
    Budget, ExactInt, ExactRat, Point3Rat, binomial_pmf, circle_power_chord_segment,
    conic_eccentricity_sq, dijkstra_shortest_path, geometric_pmf, gram_schmidt_2d_orth,
    hypergeometric_pmf, kruskal_mst_weight, law_of_cosines_c_sq, linear_recurrence_nth,
    point_to_plane_dist_sq_3d, z_score_exact,
};
use qedx_phys::{
    acoustic_doppler_freq, capacitor_parallel_shared_v, kepler_period_ratio_sq,
    kirchhoff_two_loop, radioactive_remaining,
};

use crate::config::{SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{build_sample, should_emit_tir};
use crate::rng::SplitMix64;

fn rat(n: i64, d: i64, budget: &mut Budget) -> Option<ExactRat> {
    ExactRat::new(ExactInt::from_i64(n), ExactInt::from_i64(d), budget).ok()
}

/// Trigonometry, 3D plane distance, circle chord power & conic sections (`math_trig_conics`, L2).
pub fn gen_math_trig_conics(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            // 3D point-to-plane squared distance
            let x0 = rng.range_i64(-10, 10);
            let y0 = rng.range_i64(-10, 10);
            let z0 = rng.range_i64(-10, 10);
            let a = rng.range_i64(1, 8);
            let b = rng.range_i64(-8, 8);
            let c = rng.range_i64(-8, 8);
            if b == 0 && c == 0 {
                return None;
            }
            let d = rng.range_i64(-15, 15);
            let d2 = point_to_plane_dist_sq_3d(
                &Point3Rat {
                    x: ExactRat::from_i64(x0),
                    y: ExactRat::from_i64(y0),
                    z: ExactRat::from_i64(z0),
                },
                &ExactRat::from_i64(a),
                &ExactRat::from_i64(b),
                &ExactRat::from_i64(c),
                &ExactRat::from_i64(d),
                &mut budget,
            )
            .ok()?;
            let ans = d2.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>point_plane_dist2({x0}, {y0}, {z0}, {a}, {b}, {c}, {d})</c><r>{ans}</r>"),
                )
            } else {
                let num = a * x0 + b * y0 + c * z0 + d;
                let den = a * a + b * b + c * c;
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "3D plane distance squared: d^2 = (a*x0 + b*y0 + c*z0 + d)^2 / (a^2 + b^2 + c^2)\n\
                         Numerator: ({a})*({x0}) + ({b})*({y0}) + ({c})*({z0}) + ({d}) = {num}, squared = {}\n\
                         Denominator: {a}^2 + ({b})^2 + ({c})^2 = {den}\n\
                         Reduced ratio: d^2 = {ans}",
                        num * num
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "math_trig_conics",
                tier.max(2),
                style,
                0,
                vec![String::from("geometry"), String::from("plane_distance")],
                format!(
                    "Compute the exact squared Euclidean distance from point ({x0}, {y0}, {z0}) to the plane {a}*x + ({b})*y + ({c})*z + ({d}) = 0."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Law of cosines c^2 = a^2 + b^2 - 2*a*b*cos(theta)
            let a_i = rng.range_i64(2, 18);
            let b_i = rng.range_i64(2, 18);
            const COS_VALS: [(i64, i64); 5] = [(-1, 2), (0, 1), (1, 2), (3, 5), (-3, 5)];
            let &(cn, cd) = rng.choose(&COS_VALS);
            let cos_t = rat(cn, cd, &mut budget)?;
            let c2 = law_of_cosines_c_sq(
                &ExactRat::from_i64(a_i),
                &ExactRat::from_i64(b_i),
                &cos_t,
                &mut budget,
            )
            .ok()?;
            let ans = c2.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>law_cosines_c2({a_i}, {b_i}, {cos_t})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Law of cosines: c^2 = a^2 + b^2 - 2*a*b*cos(theta)\n\
                         c^2 = {a_i}^2 + {b_i}^2 - 2*({a_i})*({b_i})*({cos_t}) = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "math_trig_conics",
                tier.max(2),
                style,
                1,
                vec![String::from("trig"), String::from("law_of_cosines")],
                format!(
                    "In a triangle with side lengths a = {a_i}, b = {b_i}, and included angle cosine cos(theta) = {cos_t}, find the exact squared third side c^2."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            // Conic section squared eccentricity e^2
            let is_ellipse = rng.chance(55);
            let (kind, a2_i, b2_i) = if is_ellipse {
                let b_base = rng.range_i64(2, 12);
                let a_base = b_base + rng.range_i64(1, 10);
                ("ellipse", a_base * a_base, b_base * b_base)
            } else {
                let a_base = rng.range_i64(2, 12);
                let b_base = rng.range_i64(2, 12);
                ("hyperbola", a_base * a_base, b_base * b_base)
            };
            let e2 = conic_eccentricity_sq(
                kind,
                &ExactRat::from_i64(a2_i),
                &ExactRat::from_i64(b2_i),
                &mut budget,
            )
            .ok()?;
            let ans = e2.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>conic_e2({kind}, {a2_i}, {b2_i})</c><r>{ans}</r>"),
                )
            } else {
                let sign = if is_ellipse { "-" } else { "+" };
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "For a standard {kind} with a^2 = {a2_i}, b^2 = {b2_i}:\n\
                         Squared eccentricity e^2 = 1 {sign} b^2/a^2 = 1 {sign} {b2_i}/{a2_i} = {ans}"
                    ),
                )
            };
            let eq = if is_ellipse {
                format!("x^2/{a2_i} + y^2/{b2_i} = 1")
            } else {
                format!("x^2/{a2_i} - y^2/{b2_i} = 1")
            };
            Some(build_sample(
                id,
                "math",
                "math_trig_conics",
                tier.max(2),
                style,
                2,
                vec![String::from("conics"), String::from("eccentricity")],
                format!(
                    "Find the exact squared eccentricity e^2 of the {kind} given by {eq}."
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
            // Intersecting chords power of a point: a*b = c*d
            let a_i = rng.range_i64(2, 16);
            let b_i = rng.range_i64(2, 16);
            let c_i = rng.range_i64(2, 12);
            let d = circle_power_chord_segment(
                &ExactRat::from_i64(a_i),
                &ExactRat::from_i64(b_i),
                &ExactRat::from_i64(c_i),
                &mut budget,
            )
            .ok()?;
            let ans = d.to_string();
            let steps = format!(
                "Power of a point for intersecting chords: a*b = c*d\n\
                 d = ({a_i} * {b_i}) / {c_i} = {}/{} = {ans}",
                a_i * b_i,
                c_i
            );
            Some(build_sample(
                id,
                "math",
                "math_trig_conics",
                tier.max(2),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("geometry"), String::from("circle_chords")],
                format!(
                    "Two chords intersect inside a circle, dividing the first into segments {a_i} and {b_i}, and the second into {c_i} and d. Compute the exact length d."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

/// Discrete math, graph algorithms, recurrences & orthogonalization (`math_discrete_graph_la`, L5).
pub fn gen_math_discrete_graph_la(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            // 2nd-order linear recurrence a_n = p*a_{n-1} + q*a_{n-2}
            let p_i = rng.range_i64(1, 3);
            let q_i = rng.range_i64(-2, 3);
            if q_i == 0 {
                return None;
            }
            let a0_i = rng.range_i64(0, 4);
            let a1_i = rng.range_i64(1, 5);
            let n = rng.range_i64(4, 9) as u32;
            let an = linear_recurrence_nth(
                &ExactRat::from_i64(p_i),
                &ExactRat::from_i64(q_i),
                &ExactRat::from_i64(a0_i),
                &ExactRat::from_i64(a1_i),
                n,
                &mut budget,
            )
            .ok()?;
            let ans = an.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>recurrence_nth({p_i}, {q_i}, {a0_i}, {a1_i}, {n})</c><r>{ans}</r>"),
                )
            } else {
                let mut seq = vec![a0_i, a1_i];
                for i in 2..=(n as usize) {
                    seq.push(p_i * seq[i - 1] + q_i * seq[i - 2]);
                }
                let seq_s: Vec<String> = seq.iter().map(i64::to_string).collect();
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Iterate recurrence a_k = ({p_i})*a_{{k-1}} + ({q_i})*a_{{k-2}} from a_0={a0_i}, a_1={a1_i}:\n\
                         Terms [a_0..a_{n}] = [{}]\n\
                         Hence a_{n} = {ans}.",
                        seq_s.join(", ")
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "math_discrete_graph_la",
                tier.max(4),
                style,
                0,
                vec![String::from("discrete"), String::from("recurrence")],
                format!(
                    "Given the linear recurrence sequence a_n = ({p_i})*a_{{n-1}} + ({q_i})*a_{{n-2}} with a_0 = {a0_i} and a_1 = {a1_i}, compute the exact value of a_{n}."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // 2D Gram-Schmidt orthogonal component v_perp
            let u1 = rng.range_i64(1, 6);
            let u2 = rng.range_i64(-6, 6);
            if u2 == 0 {
                return None;
            }
            let v1 = rng.range_i64(-6, 6);
            let v2 = rng.range_i64(-6, 6);
            let u = [ExactRat::from_i64(u1), ExactRat::from_i64(u2)];
            let v = [ExactRat::from_i64(v1), ExactRat::from_i64(v2)];
            let orth = gram_schmidt_2d_orth(&u, &v, &mut budget).ok()?;
            if orth[0].is_zero() && orth[1].is_zero() {
                return None;
            }
            let ans = format!("[{}, {}]", orth[0], orth[1]);
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>gram_schmidt2({u1}, {u2}, {v1}, {v2})</c><r>{ans}</r>"),
                )
            } else {
                let uu = u1 * u1 + u2 * u2;
                let vu = v1 * u1 + v2 * u2;
                let proj = rat(vu, uu, &mut budget)?;
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Gram-Schmidt orthogonal component: v_perp = v - ((v.u)/(u.u))*u\n\
                         u.u = {uu}, v.u = {vu}, scalar = {proj}\n\
                         v_perp = [{v1}, {v2}] - ({proj})*[{u1}, {u2}] = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "math_discrete_graph_la",
                tier.max(4),
                style,
                1,
                vec![String::from("linalg"), String::from("gram_schmidt")],
                format!(
                    "Using Gram-Schmidt orthogonalization, find the exact component of v = [{v1}, {v2}] orthogonal to u = [{u1}, {u2}]."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            if trace_mode == TraceMode::Tir {
                return None;
            }
            // 4-node weighted undirected Dijkstra shortest path
            let w01 = rng.range_i64(1, 6) as u64;
            let w02 = rng.range_i64(3, 12) as u64;
            let w12 = rng.range_i64(1, 5) as u64;
            let w13 = rng.range_i64(4, 14) as u64;
            let w23 = rng.range_i64(1, 6) as u64;
            let edges = [(0, 1, w01), (0, 2, w02), (1, 2, w12), (1, 3, w13), (2, 3, w23)];
            let dist = dijkstra_shortest_path(4, &edges, 0, 3)?;
            let ans = dist.to_string();
            let steps = format!(
                "Compare candidate path weights from vertex 0 to vertex 3:\n\
                 path (0,1,3): {w01} + {w13} = {}\n\
                 path (0,2,3): {w02} + {w23} = {}\n\
                 path (0,1,2,3): {w01} + {w12} + {w23} = {}\n\
                 path (0,2,1,3): {w02} + {w12} + {w13} = {}\n\
                 Minimum Dijkstra distance: {ans}.",
                w01 + w13,
                w02 + w23,
                w01 + w12 + w23,
                w02 + w12 + w13
            );
            Some(build_sample(
                id,
                "math",
                "math_discrete_graph_la",
                tier.max(4),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("graph"), String::from("dijkstra")],
                format!(
                    "In an undirected graph on vertices 0..3 with edge weights (0,1)={w01}, (0,2)={w02}, (1,2)={w12}, (1,3)={w13}, (2,3)={w23}, find the shortest path weight from 0 to 3."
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
            // 4-node Kruskal MST total weight
            let w01 = rng.range_i64(1, 9) as u64;
            let w02 = rng.range_i64(2, 11) as u64;
            let w12 = rng.range_i64(1, 8) as u64;
            let w13 = rng.range_i64(2, 10) as u64;
            let w23 = rng.range_i64(1, 9) as u64;
            let edges = [(0, 1, w01), (0, 2, w02), (1, 2, w12), (1, 3, w13), (2, 3, w23)];
            let mst = kruskal_mst_weight(4, &edges)?;
            let ans = mst.to_string();
            let steps = format!(
                "Sort edges by weight and greedily add 3 acyclic edges (Kruskal's algorithm) spanning vertices 0, 1, 2, 3.\n\
                 Total MST weight = {ans}."
            );
            Some(build_sample(
                id,
                "math",
                "math_discrete_graph_la",
                tier.max(4),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("graph"), String::from("mst")],
                format!(
                    "Compute the minimum spanning tree (MST) total weight for the undirected graph with edges (0,1)={w01}, (0,2)={w02}, (1,2)={w12}, (1,3)={w13}, (2,3)={w23}."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

/// Probability distributions & standardized z-scores (`math_distributions_stats`, L3).
pub fn gen_math_distributions_stats(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            // Exact Binomial PMF
            let n = rng.range_i64(3, 6) as u32;
            let k = rng.range_i64(1, (n - 1) as i64) as u32;
            let p_den = rng.range_i64(2, 6);
            let p_num = rng.range_i64(1, p_den - 1);
            let p = rat(p_num, p_den, &mut budget)?;
            let prob = binomial_pmf(n, k, &p, &mut budget).ok()?;
            let ans = prob.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>binom_pmf({n}, {k}, {p})</c><r>{ans}</r>"),
                )
            } else {
                let q = ExactRat::one().sub(&p, &mut budget).ok()?;
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Binomial PMF: P(X = {k}) = C({n}, {k}) * ({p})^{k} * ({q})^{} = {ans}",
                        n - k
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "math_distributions_stats",
                tier.max(3),
                style,
                0,
                vec![String::from("probability"), String::from("binomial")],
                format!(
                    "For a binomial random variable X ~ Binomial(n = {n}, p = {p}) with {n} independent trials, compute the exact probability P(X = {k})."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Exact Geometric PMF (first success on trial k)
            let k = rng.range_i64(2, 5) as u32;
            let p_den = rng.range_i64(2, 7);
            let p_num = rng.range_i64(1, p_den - 1);
            let p = rat(p_num, p_den, &mut budget)?;
            let prob = geometric_pmf(k, &p, &mut budget).ok()?;
            let ans = prob.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>geom_pmf({k}, {p})</c><r>{ans}</r>"),
                )
            } else {
                let q = ExactRat::one().sub(&p, &mut budget).ok()?;
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Geometric first-success PMF: P(X = {k}) = ({q})^{} * ({p}) = {ans}",
                        k - 1
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "math_distributions_stats",
                tier.max(3),
                style,
                1,
                vec![String::from("probability"), String::from("geometric")],
                format!(
                    "In independent Bernoulli trials with success probability p = {p}, find the exact geometric probability that the first success occurs on trial k = {k}."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            if trace_mode == TraceMode::Tir {
                return None;
            }
            // Exact Hypergeometric PMF
            let pop_n = rng.range_i64(6, 12) as u32;
            let succ_k = rng.range_i64(2, (pop_n - 2) as i64) as u32;
            let draws_n = rng.range_i64(2, 4) as u32;
            let min_ok = draws_n.saturating_sub(pop_n - succ_k);
            let max_ok = draws_n.min(succ_k);
            let obs_k = rng.range_i64(min_ok as i64, max_ok as i64) as u32;
            let prob = hypergeometric_pmf(pop_n, succ_k, draws_n, obs_k, &mut budget).ok()?;
            let ans = prob.to_string();
            let steps = format!(
                "Hypergeometric PMF: P(X = {obs_k}) = C({succ_k}, {obs_k}) * C({}, {}) / C({pop_n}, {draws_n}) = {ans}",
                pop_n - succ_k,
                draws_n - obs_k
            );
            Some(build_sample(
                id,
                "math",
                "math_distributions_stats",
                tier.max(3),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("probability"), String::from("hypergeometric")],
                format!(
                    "From a population of N = {pop_n} items containing K = {succ_k} successes, we draw n = {draws_n} items without replacement. Compute exact P(X = {obs_k})."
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
            // Exact z-score
            let mu = rng.range_i64(10, 100);
            let sigma = rng.range_i64(2, 16);
            let delta = rng.range_i64(-24, 24);
            if delta == 0 {
                return None;
            }
            let x = mu + delta;
            let z = z_score_exact(
                &ExactRat::from_i64(x),
                &ExactRat::from_i64(mu),
                &ExactRat::from_i64(sigma),
                &mut budget,
            )
            .ok()?;
            let ans = z.to_string();
            let steps = format!(
                "Standardized z-score: z = (x - mu) / sigma = ({x} - {mu}) / {sigma} = {delta}/{sigma} = {ans}"
            );
            Some(build_sample(
                id,
                "math",
                "math_distributions_stats",
                tier.max(3),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("stats"), String::from("z_score")],
                format!(
                    "Compute the exact standardized z-score for observation x = {x} from a distribution with mean mu = {mu} and standard deviation sigma = {sigma}."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

/// Kirchhoff 2-loop circuits, Kepler orbits, radioactive half-life, capacitor sharing & Doppler (`phys_circuits_orbit_nuclear`, L5).
pub fn gen_phys_circuits_orbit_nuclear(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 5 {
        0 => {
            // 2-loop Kirchhoff currents
            let v1 = rng.range_i64(4, 24);
            let v2 = rng.range_i64(2, 20);
            let r1 = rng.range_i64(1, 8);
            let r2 = rng.range_i64(1, 8);
            let r3 = rng.range_i64(1, 8);
            let (i1, i2) = kirchhoff_two_loop(
                &ExactRat::from_i64(v1),
                &ExactRat::from_i64(v2),
                &ExactRat::from_i64(r1),
                &ExactRat::from_i64(r2),
                &ExactRat::from_i64(r3),
                &mut budget,
            )
            .ok()?;
            let ans = format!("[{i1}, {i2}]");
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>kirchhoff2({v1}, {v2}, {r1}, {r2}, {r3})</c><r>{ans}</r>"),
                )
            } else {
                let a = r1 + r3;
                let d = r2 + r3;
                let det = a * d - r3 * r3;
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Kirchhoff mesh equations: ({a})*I1 - ({r3})*I2 = {v1}, -({r3})*I1 + ({d})*I2 = {v2}\n\
                         Determinant det = {det}, Cramer solution: [I1, I2] = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_circuits_orbit_nuclear",
                tier.max(4),
                style,
                0,
                vec![String::from("physics"), String::from("kirchhoff")],
                format!(
                    "Solve the 2-loop Kirchhoff mesh system (R1={r1}, R2={r2}, shared R3={r3} Ohm; V1={v1} V, V2={v2} V) for exact loop currents [I1, I2] in A."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Kepler 3rd law squared period ratio (T2/T1)^2 = (a2/a1)^3
            let a1 = rng.range_i64(1, 5);
            let a2 = a1 + rng.range_i64(1, 5);
            let ratio = kepler_period_ratio_sq(
                &ExactRat::from_i64(a1),
                &ExactRat::from_i64(a2),
                &mut budget,
            )
            .ok()?;
            let ans = ratio.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>kepler_t2_ratio({a1}, {a2})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Kepler's 3rd law: (T2/T1)^2 = (a2/a1)^3 = ({a2}/{a1})^3 = {ans}"
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_circuits_orbit_nuclear",
                tier.max(4),
                style,
                1,
                vec![String::from("physics"), String::from("kepler"), String::from("orbit")],
                format!(
                    "Two planets orbit the same star with semi-major axes a1 = {a1} AU and a2 = {a2} AU. By Kepler's third law, find the exact squared orbital period ratio (T2/T1)^2."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            // Radioactive half-life decay N = N0 / 2^k
            let n0 = rng.range_i64(10, 200);
            let k = rng.range_i64(1, 6) as u32;
            let rem = radioactive_remaining(&ExactRat::from_i64(n0), k, &mut budget).ok()?;
            let ans = rem.to_string();
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>half_life({n0}, {k})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Exponential half-life decay: N = N0 / 2^k = {n0} / 2^{k} = {n0} / {} = {ans}",
                        1u64 << k
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phys_circuits_orbit_nuclear",
                tier.max(4),
                style,
                2,
                vec![String::from("physics"), String::from("nuclear"), String::from("half_life")],
                format!(
                    "A radioactive sample initially has mass N0 = {n0} g. How much exact mass remains after k = {k} half-lives?"
                ),
                steps,
                ans,
                rng,
            ))
        }
        3 => {
            if trace_mode == TraceMode::Tir {
                return None;
            }
            // Parallel capacitor shared voltage
            let c1 = rng.range_i64(1, 10);
            let v1 = rng.range_i64(2, 24);
            let c2 = rng.range_i64(1, 10);
            let v2 = rng.range_i64(0, 20);
            let vf = capacitor_parallel_shared_v(
                &ExactRat::from_i64(c1),
                &ExactRat::from_i64(v1),
                &ExactRat::from_i64(c2),
                &ExactRat::from_i64(v2),
                &mut budget,
            )
            .ok()?;
            let ans = vf.to_string();
            let steps = format!(
                "Charge conservation: V_f = (C1*V1 + C2*V2) / (C1 + C2) = ({c1}*{v1} + {c2}*{v2}) / ({c1} + {c2}) = {ans}"
            );
            Some(build_sample(
                id,
                "physics",
                "phys_circuits_orbit_nuclear",
                tier.max(4),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("physics"), String::from("capacitor")],
                format!(
                    "Two capacitors (C1 = {c1} uF at V1 = {v1} V and C2 = {c2} uF at V2 = {v2} V) are connected in parallel with matching polarity. Find the exact final shared voltage (in V)."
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
            // Acoustic Doppler shift
            let f0 = rng.range_i64(200, 900);
            let vs = 340i64;
            let v_obs = rng.range_i64(0, 40);
            let v_src = rng.range_i64(10, 60);
            let f = acoustic_doppler_freq(
                &ExactRat::from_i64(f0),
                &ExactRat::from_i64(vs),
                &ExactRat::from_i64(v_obs),
                &ExactRat::from_i64(v_src),
                &mut budget,
            )
            .ok()?;
            let ans = f.to_string();
            let steps = format!(
                "Doppler formula (approaching): f = f0*(v + v_obs)/(v - v_src) = {f0}*({vs} + {v_obs})/({vs} - {v_src}) = {ans}"
            );
            Some(build_sample(
                id,
                "physics",
                "phys_circuits_orbit_nuclear",
                tier.max(4),
                TraceStyle::DirectCoT,
                4,
                vec![String::from("physics"), String::from("doppler")],
                format!(
                    "A sound source emitting f0 = {f0} Hz moves toward an observer at {v_src} m/s while the observer moves toward the source at {v_obs} m/s (speed of sound = {vs} m/s). Find the exact observed frequency in Hz."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

/// Electrochemistry, octahedral crystal-field theory, aromaticity, formal charge & regioselectivity (`chem_inorg_electro_stereo`, L5).
pub fn gen_chem_inorg_electro_stereo(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 5 {
        0 => {
            // Standard cell potential E0_cell = E0_cathode - E0_anode
            const POTENTIALS: [(i64, i64); 10] = [
                (-237, 100), (-166, 100), (-76, 100), (-44, 100), (-25, 100),
                (0, 100), (34, 100), (77, 100), (80, 100), (150, 100),
            ];
            let &(cn, cd) = rng.choose(&POTENTIALS);
            let &(an, ad) = rng.choose(&POTENTIALS);
            if cn == an {
                return None;
            }
            let e_cat = rat(cn, cd, &mut budget)?;
            let e_an = rat(an, ad, &mut budget)?;
            let (ecell, spont) = standard_cell_potential(&e_cat, &e_an, &mut budget).ok()?;
            let verdict = if spont { "spontaneous" } else { "nonspontaneous" };
            let ans = format!("{ecell} ({verdict})");
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>cell_emf({e_cat}, {e_an})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Standard electrochemical cell potential: E0_cell = E0_cathode - E0_anode\n\
                         E0_cell = ({e_cat}) - ({e_an}) = {ecell} V -> {verdict}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "chem_inorg_electro_stereo",
                tier.max(4),
                style,
                0,
                vec![String::from("chemistry"), String::from("electrochem")],
                format!(
                    "Compute the exact standard cell potential E0_cell (in V) and classify spontaneity for a cell with cathode E0_cathode = {e_cat} V and anode E0_anode = {e_an} V."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Octahedral CFSE in Dq & unpaired electrons
            let d_e = rng.range_i64(1, 9) as u8;
            let strong = rng.chance(50);
            let field_lbl = if strong { "strong" } else { "weak" };
            let (cfse, unpaired) = octahedral_cfse_dq(d_e, strong, &mut budget).ok()?;
            let ans = format!("{cfse} Dq; unpaired={unpaired}");
            let use_tir = should_emit_tir(trace_mode, 45, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>cfse_oct({d_e}, {field_lbl})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Fill octahedral t2g (-4 Dq each) and eg (+6 Dq each) orbitals for d^{d_e} under {field_lbl}-field splitting:\n\
                         CFSE = {cfse} Dq, unpaired electrons = {unpaired}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "chem_inorg_electro_stereo",
                tier.max(4),
                style,
                1,
                vec![String::from("chemistry"), String::from("cfse"), String::from("inorganic")],
                format!(
                    "For an octahedral d^{d_e} coordination complex with a {field_lbl}-field ligand, compute the exact crystal-field stabilization energy (CFSE in Dq) and number of unpaired electrons."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            if trace_mode == TraceMode::Tir {
                return None;
            }
            // Huckel 4n+2 aromaticity
            let pi_choices = [2u32, 4, 6, 8, 10, 12, 14];
            let pi_e = *rng.choose(&pi_choices);
            let cpc = rng.chance(75);
            let verdict = huckel_aromaticity(pi_e, cpc);
            let ans = verdict.to_string();
            let cpc_s = if cpc {
                "cyclic, planar, and fully conjugated"
            } else {
                "NOT fully planar/conjugated"
            };
            let steps = format!(
                "Apply Huckel's rule (4n + 2 -> aromatic, 4n -> antiaromatic if cyclic, planar, fully conjugated):\n\
                 With {pi_e} pi electrons ({cpc_s}) -> {ans}."
            );
            Some(build_sample(
                id,
                "chemistry",
                "chem_inorg_electro_stereo",
                tier.max(4),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("chemistry"), String::from("aromaticity")],
                format!(
                    "Classify a ring system with {pi_e} pi electrons that is {cpc_s} as aromatic, antiaromatic, or nonaromatic."
                ),
                steps,
                ans,
                rng,
            ))
        }
        3 => {
            if trace_mode == TraceMode::Tir {
                return None;
            }
            // Formal charge V - N - B/2
            let val_e = rng.range_i64(4, 7);
            let nb_e = rng.range_i64(0, 3) * 2;
            let bond_e = rng.range_i64(1, 4) * 2;
            let fc = formal_charge(val_e, nb_e, bond_e).ok()?;
            let ans = fc.to_string();
            let steps = format!(
                "Formal charge: FC = V - N - B/2 = {val_e} - {nb_e} - {bond_e}/2 = {ans}"
            );
            Some(build_sample(
                id,
                "chemistry",
                "chem_inorg_electro_stereo",
                tier.max(4),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("chemistry"), String::from("formal_charge")],
                format!(
                    "Calculate the exact formal charge on an atom with {val_e} valence electrons, {nb_e} nonbonding electrons, and {bond_e} bonding electrons."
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
            const REAGENTS: [&str; 6] = ["HBr", "HCl", "H2O_H+", "H2O_HgOAc2", "HBr_ROOR", "BH3_H2O2"];
            let reag = *rng.choose(&REAGENTS);
            let regio = alkene_addition_regio(reag).ok()?;
            let ans = regio.to_string();
            let steps = format!(
                "Alkene addition with {reag} proceeds with {ans} regioselectivity."
            );
            Some(build_sample(
                id,
                "chemistry",
                "chem_inorg_electro_stereo",
                tier.max(4),
                TraceStyle::DirectCoT,
                4,
                vec![String::from("chemistry"), String::from("regioselectivity")],
                format!(
                    "Predict whether addition of reagent {reag} to an unsymmetrical alkene follows Markovnikov or anti-Markovnikov regioselectivity."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}
