use qedx_chem::{
    catalytic_step_delta, eas_directing_effect, nmr_2d_counts, organometallic_electron_count,
    secular_2orbital_energies, synthesis_chain_product, woodward_hoffmann_cycloaddition,
    woodward_hoffmann_electrocyclic,
};
use qedx_core::{
    Budget, ExactInt, ExactMatrix, ExactRat, ExprArena, LieAlgebraKind,
    betti_number_from_boundaries, ito_lemma_1d, l2_inner_product_poly, l2_proj_coeff,
    lie_bracket_basis, ricci_scalar_2d_diagonal, su2_casimir_eigenvalue,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_phys::{dirac_trace_4, fock_ladder_action, mandelstam_missing_var, schwarzschild_redshift_sq};

use crate::config::{SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{build_sample, should_emit_tir};
use crate::rng::SplitMix64;

fn rat(n: i64, d: i64, budget: &mut Budget) -> Option<ExactRat> {
    ExactRat::new(ExactInt::from_i64(n), ExactInt::from_i64(d), budget).ok()
}

/// Differential geometry, Ricci curvature, Lie algebras & simplicial homology (`phd_diffgeom_lie`, L6).
pub fn gen_phd_diffgeom_lie(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            // 2D Ricci scalar on scaled polar flat plane or Poincare half-plane
            let mut arena = ExprArena::new();
            let (g00_s, g11_s, u_s, v_s, desc) = if rng.chance(55) {
                let k = rng.range_i64(1, 5);
                let g00 = format!("{k}");
                let g11 = format!("{k}*r^2");
                (g00, g11, "r", "theta", format!("scaled polar plane ds^2 = {k} dr^2 + {k}*r^2 dtheta^2"))
            } else {
                let k = rng.range_i64(1, 4);
                let k2 = k * k;
                let g = format!("{k2}/y^2");
                (g.clone(), g, "x", "y", format!("hyperbolic metric ds^2 = ({k2}/y^2)*(dx^2 + dy^2)"))
            };
            let g00 = parse_expr(&g00_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let g11 = parse_expr(&g11_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let su = arena.intern_sym(u_s);
            let sv = arena.intern_sym(v_s);
            let ric = ricci_scalar_2d_diagonal(&mut arena, [su, sv], g00, g11, &mut budget).ok()?;
            let ans = format_expr(&arena, ric, FormatKind::Plain);
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>ricci_2d({g00_s}, {g11_s}, {u_s}, {v_s})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Apply 2D diagonal Ricci scalar formula to {desc}:\n\
                         R = (A_v*B_v*A + A_u*B_u*B + A_v^2*B + B_u^2*A - 2*A*B*(A_vv + B_uu)) / (2*A^2*B^2) = {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "phd_diffgeom_lie",
                tier.clamp(6, 8),
                style,
                0,
                vec![String::from("diffgeom"), String::from("ricci")],
                format!(
                    "Compute the exact Ricci scalar curvature R for the 2D diagonal metric {desc} with coordinates ({u_s}, {v_s})."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Lie algebra basis commutator
            let is_sl2 = rng.chance(50);
            let alg_name = if is_sl2 { "sl2r" } else { "so3" };
            let alg = if is_sl2 {
                LieAlgebraKind::Sl2R
            } else {
                LieAlgebraKind::So3
            };
            let a = (rng.next_u64() as usize) % 3;
            let b = (a + 1 + ((rng.next_u64() as usize) % 2)) % 3;
            let [c0, c1, c2] = lie_bracket_basis(alg, a, b, &mut budget).ok()?;
            let ans = format!("[{c0}, {c1}, {c2}]");
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>lie_bracket({alg_name}, {a}, {b})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Evaluate structure constants for Lie algebra {alg_name}: [e_{a}, e_{b}] = {c0}*e_0 + {c1}*e_1 + {c2}*e_2 -> {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "phd_diffgeom_lie",
                tier.clamp(6, 8),
                style,
                1,
                vec![String::from("lie_algebra"), String::from("commutator")],
                format!(
                    "In the standard basis (e_0, e_1, e_2) of the Lie algebra {alg_name}, compute the coefficient vector [c_0, c_1, c_2] of the Lie bracket [e_{a}, e_{b}]."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            // Exact su(2) Casimir eigenvalue j(j+1)
            let two_j = rng.range_i64(1, 14) as u32;
            let cas = su2_casimir_eigenvalue(two_j, &mut budget).ok()?;
            let ans = cas.to_string();
            let j_str = if two_j.is_multiple_of(2) {
                format!("{}", two_j / 2)
            } else {
                format!("{two_j}/2")
            };
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>su2_casimir({two_j})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Quadratic Casimir of spin-j irrep of su(2): C_2 = j*(j + 1) with j = {j_str}:\n\
                         C_2 = ({two_j})*({}) / 4 = {ans}.",
                        two_j + 2
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "phd_diffgeom_lie",
                tier.clamp(6, 8),
                style,
                2,
                vec![String::from("lie_algebra"), String::from("casimir")],
                format!(
                    "Compute the exact eigenvalue of the su(2) quadratic Casimir operator C_2 = j(j+1) for the spin j = {j_str} irreducible representation."
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Exact simplicial homology Betti number beta_1 for S^1 vs D^2
            let filled = rng.chance(50);
            let d1 = ExactMatrix::new(
                3,
                3,
                vec![
                    ExactRat::from_i64(-1), ExactRat::zero(), ExactRat::from_i64(1),
                    ExactRat::from_i64(1), ExactRat::from_i64(-1), ExactRat::zero(),
                    ExactRat::zero(), ExactRat::from_i64(1), ExactRat::from_i64(-1),
                ],
            )
            .ok()?;
            let d2_s = if filled { "[[1], [1], [1]]" } else { "[[0], [0], [0]]" };
            let d2 = ExactMatrix::new(
                3,
                1,
                if filled {
                    vec![ExactRat::one(); 3]
                } else {
                    vec![ExactRat::zero(); 3]
                },
            )
            .ok()?;
            let beta = betti_number_from_boundaries(&d1, &d2, &mut budget).ok()?;
            let ans = beta.to_string();
            let space = if filled { "filled triangle D^2" } else { "hollow triangle S^1" };
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!(
                        "<c>betti_check([[-1, 0, 1], [1, -1, 0], [0, 1, -1]], {d2_s})</c><r>{ans}</r>"
                    ),
                )
            } else {
                let r2 = if filled { 1 } else { 0 };
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Verify chain-complex axiom d_1 * d_2 = 0 for the {space}.\n\
                         dim(ker d_1) = 3 - rank(d_1) = 3 - 2 = 1, rank(d_2) = {r2}.\n\
                         Betti number beta_1 = 1 - {r2} = {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "phd_diffgeom_lie",
                tier.clamp(6, 8),
                style,
                3,
                vec![String::from("topology"), String::from("homology"), String::from("betti")],
                format!(
                    "Compute the first homology Betti number beta_1 for the {space} with boundary matrix d_1 = [[-1, 0, 1], [1, -1, 0], [0, 1, -1]] and d_2 = {d2_s}."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

/// Functional analysis `L^2` inner products, orthogonal projection & 1D Ito lemma (`phd_func_analysis_ito`, L6).
pub fn gen_phd_func_analysis_ito(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 3 {
        0 => {
            // Exact L^2[a, b] polynomial inner product
            let deg_f = rng.range_i64(1, 3);
            let deg_g = rng.range_i64(0, 2);
            let c_f = rng.range_i64(1, 4);
            let f_s = format!("{c_f}*x^{deg_f}");
            let g_s = if deg_g == 0 {
                String::from("1")
            } else {
                format!("x^{deg_g}")
            };
            let lo = rng.range_i64(-1, 0);
            let hi = rng.range_i64(1, 2);
            let mut arena = ExprArena::new();
            let sx = arena.intern_sym("x");
            let fe = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let ge = parse_expr(&g_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let ae = arena.int(lo, &mut budget).ok()?;
            let be = arena.int(hi, &mut budget).ok()?;
            let ip = l2_inner_product_poly(&mut arena, fe, ge, sx, ae, be, &mut budget).ok()?;
            let ans = format_expr(&arena, ip, FormatKind::Plain);
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>l2_inner({f_s}, {g_s}, x, {lo}, {hi})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Hilbert L^2[{lo}, {hi}] inner product: <{f_s}, {g_s}> = integral_{lo}^{hi} ({f_s})*({g_s}) dx = {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "phd_func_analysis_ito",
                tier.clamp(6, 8),
                style,
                0,
                vec![String::from("functional_analysis"), String::from("l2_inner")],
                format!(
                    "Compute the exact Hilbert L^2[{lo}, {hi}] inner product <f, g> of f(x) = {f_s} and g(x) = {g_s}."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Symbolic 1D Ito lemma drift & diffusion
            let n_pow = rng.range_i64(2, 4);
            let f_s = format!("x^{n_pow}");
            let mu_s = "mu";
            let sg_s = "sigma";
            let mut arena = ExprArena::new();
            let st = arena.intern_sym("t");
            let sx = arena.intern_sym("x");
            let fe = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let mue = parse_expr(mu_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let sge = parse_expr(sg_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let (dr, df) = ito_lemma_1d(&mut arena, fe, mue, sge, st, sx, &mut budget).ok()?;
            let ans = format!(
                "drift={}; diff={}",
                format_expr(&arena, dr, FormatKind::Plain),
                format_expr(&arena, df, FormatKind::Plain)
            );
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>ito_sde({f_s}, {mu_s}, {sg_s}, t, x)</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Apply 1D Ito lemma to f(t, x) = {f_s} with dX = mu dt + sigma dW:\n\
                         drift = f_t + mu*f_x + (1/2)*sigma^2*f_xx, diffusion = sigma*f_x -> {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "phd_func_analysis_ito",
                tier.clamp(6, 8),
                style,
                1,
                vec![String::from("stochastic"), String::from("ito_sde")],
                format!(
                    "Given dX_t = mu dt + sigma dW_t, apply Ito's lemma to f(t, x) = {f_s} and report 'drift=...; diff=...'."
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
            // L^2[0, 1] projection coefficient of x^m onto x
            let m = rng.range_i64(2, 5);
            let f_s = format!("x^{m}");
            let mut arena = ExprArena::new();
            let sx = arena.intern_sym("x");
            let fe = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let be = arena.sym_var(sx, &mut budget).ok()?;
            let zero = arena.int(0, &mut budget).ok()?;
            let one = arena.int(1, &mut budget).ok()?;
            let coeff = l2_proj_coeff(&mut arena, fe, be, sx, zero, one, &mut budget).ok()?;
            let ans = format_expr(&arena, coeff, FormatKind::Plain);
            let steps = format!(
                "Projection coeff in L^2[0, 1]: <{f_s}, x> / <x, x> = (1/{}) / (1/3) = {ans}.",
                m + 2
            );
            Some(build_sample(
                id,
                "math",
                "phd_func_analysis_ito",
                tier.clamp(6, 8),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("functional_analysis"), String::from("projection")],
                format!(
                    "Compute the exact orthogonal projection coefficient of f(x) = {f_s} onto basis e(x) = x in the Hilbert space L^2[0, 1]."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

/// QFT Dirac traces, second-quantization Fock operators & Mandelstam kinematics (`phd_qft_second_quant`, L6).
pub fn gen_phd_qft_second_quant(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 3 {
        0 => {
            // 4-gamma Dirac trace
            let mu = (rng.next_u64() as usize) % 4;
            let nu = (rng.next_u64() as usize) % 4;
            let rho = (rng.next_u64() as usize) % 4;
            let sig = (rng.next_u64() as usize) % 4;
            let tr = dirac_trace_4(mu, nu, rho, sig, &mut budget).ok()?;
            let ans = tr.to_string();
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>dirac_tr4({mu}, {nu}, {rho}, {sig})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Using 4D Minkowski signature (+,-,-,-) and Tr(g^a g^b g^c g^d) = 4*(eta^{{ab}} eta^{{cd}} - eta^{{ac}} eta^{{bd}} + eta^{{ad}} eta^{{bc}}):\n\
                         Tr(gamma^{mu} gamma^{nu} gamma^{rho} gamma^{sig}) = {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phd_qft_second_quant",
                tier.clamp(6, 8),
                style,
                0,
                vec![String::from("qft"), String::from("dirac_trace")],
                format!(
                    "Evaluate the exact 4D Dirac gamma-matrix trace Tr(gamma^{mu} gamma^{nu} gamma^{rho} gamma^{sig}) using metric signature (+, -, -, -)."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Second-quantization Fock ladder action
            const OPS: [&str; 4] = ["a", "adag", "c", "cdag"];
            let op = *rng.choose(&OPS);
            let n = if matches!(op, "c" | "cdag") {
                rng.range_i64(0, 1) as u32
            } else {
                rng.range_i64(0, 8) as u32
            };
            let ans = fock_ladder_action(op, n).ok()?;
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>fock_ladder({op}, {n})</c><r>{ans}</r>"),
                )
            } else {
                let kind = if matches!(op, "c" | "cdag") { "fermionic" } else { "bosonic" };
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Apply {kind} Fock ladder operator {op} to occupation state |{n}>: {op}|{n}> = {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phd_qft_second_quant",
                tier.clamp(6, 8),
                style,
                1,
                vec![String::from("qft"), String::from("fock_ladder")],
                format!(
                    "Apply the second-quantization ladder operator '{op}' to the Fock occupation state |{n}>."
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
            // Mandelstam conservation s + t + u = sum m_i^2
            let m1_sq = rng.range_i64(0, 4);
            let m2_sq = rng.range_i64(0, 4);
            let m3_sq = rng.range_i64(0, 4);
            let m4_sq = rng.range_i64(0, 4);
            let s = rng.range_i64(8, 30);
            let t = rng.range_i64(-15, -1);
            let u = mandelstam_missing_var(
                &ExactRat::from_i64(s),
                &ExactRat::from_i64(t),
                &[
                    ExactRat::from_i64(m1_sq),
                    ExactRat::from_i64(m2_sq),
                    ExactRat::from_i64(m3_sq),
                    ExactRat::from_i64(m4_sq),
                ],
                &mut budget,
            )
            .ok()?;
            let ans = u.to_string();
            let sum_m2 = m1_sq + m2_sq + m3_sq + m4_sq;
            let steps = format!(
                "Mandelstam invariant sum: s + t + u = sum(m_i^2) = {m1_sq} + {m2_sq} + {m3_sq} + {m4_sq} = {sum_m2}\n\
                 u = {sum_m2} - ({s}) - ({t}) = {ans}."
            );
            Some(build_sample(
                id,
                "physics",
                "phd_qft_second_quant",
                tier.clamp(6, 8),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("qft"), String::from("mandelstam")],
                format!(
                    "In a 2-to-2 scattering process with squared masses [{m1_sq}, {m2_sq}, {m3_sq}, {m4_sq}], Mandelstam s = {s} and t = {t}, find the exact Mandelstam variable u."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

/// General relativity (Schwarzschild redshift, Christoffel symbols) & 1D Ising transfer matrix (`phd_gr_statmech_rg`, L6).
pub fn gen_phd_gr_statmech_rg(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 2 {
        0 => {
            // Exact Schwarzschild gravitational redshift squared (nu_inf / nu_e)^2 = 1 - r_s/r
            let num = rng.range_i64(3, 18);
            let den = rng.range_i64(1, num - 1);
            let ratio = rat(num, den, &mut budget)?;
            let z2 = schwarzschild_redshift_sq(&ratio, &mut budget).ok()?;
            let ans = z2.to_string();
            let use_tir = should_emit_tir(trace_mode, 55, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>schwarzschild_z2({ratio})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Schwarzschild metric time dilation outside the event horizon (r/r_s = {ratio} > 1):\n\
                         (nu_inf / nu_e)^2 = 1 - 1/({ratio}) = {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phd_gr_statmech_rg",
                tier.clamp(6, 8),
                style,
                0,
                vec![String::from("gr"), String::from("schwarzschild")],
                format!(
                    "Outside a Schwarzschild black hole at radius ratio r/r_s = {ratio}, compute the exact squared gravitational redshift factor (nu_inf / nu_e)^2."
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Exact 2D flat polar Christoffel or 2-sphere Ricci scalar via TIR
            let r_val = rng.range_i64(2, 9);
            let g00_s = format!("{}", r_val * r_val);
            let g11_s = format!("{}*sin(theta)^2", r_val * r_val);
            let mut arena = ExprArena::new();
            let sth = arena.intern_sym("theta");
            let sph = arena.intern_sym("phi");
            let g00 = parse_expr(&g00_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let g11 = parse_expr(&g11_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let ric = ricci_scalar_2d_diagonal(&mut arena, [sth, sph], g00, g11, &mut budget).ok()?;
            let ans = format_expr(&arena, ric, FormatKind::Plain);
            let use_tir = should_emit_tir(trace_mode, 55, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>ricci_2d({g00_s}, {g11_s}, theta, phi)</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "For a 2-sphere of radius r = {r_val} with ds^2 = {g00_s} dtheta^2 + {g11_s} dphi^2, exact Ricci scalar curvature is R = 2/r^2 = {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phd_gr_statmech_rg",
                tier.clamp(6, 8),
                style,
                1,
                vec![String::from("gr"), String::from("curvature"), String::from("ricci")],
                format!(
                    "Compute the exact Ricci scalar curvature R of the 2-sphere metric ds^2 = {g00_s} dtheta^2 + {g11_s} dphi^2 (coordinates theta, phi)."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

/// Organometallic 18-electron counting, catalytic steps & Woodward-Hoffmann rules (`phd_organomet_pericyclic`, L6).
pub fn gen_phd_organomet_pericyclic(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match rng.next_u64() % 4 {
        0 => {
            // 18-electron count
            let grp = rng.range_i64(6, 10) as u8;
            let q = rng.range_i64(-1, 1) as i8;
            let xl = rng.range_i64(0, 2) as u8;
            let ll = rng.range_i64(1, 5) as u8;
            let cp = rng.range_i64(0, 2) as u8;
            let rep = organometallic_electron_count(grp, q, xl, ll, cp).ok()?;
            let ans = format!(
                "VE={}; OS={}; d{} ({})",
                rep.valence_electrons, rep.oxidation_state, rep.d_electrons, rep.status
            );
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>ve_count({grp}, {q}, {xl}, {ll}, {cp})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Neutral-ligand organometallic count: VE = {grp} - ({q}) + {xl} + 2*{ll} + 5*{cp} = {}; OS = {q} + {xl} + {cp} = {}; d{} ({}).",
                        rep.valence_electrons, rep.oxidation_state, rep.d_electrons, rep.status
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "phd_organomet_pericyclic",
                tier.clamp(6, 8),
                style,
                0,
                vec![String::from("organometallic"), String::from("18_electron")],
                format!(
                    "For an organometallic complex with metal group {grp}, overall charge {q}, {xl} X-type ligand(s), {ll} L-type ligand(s), and {cp} eta^5-Cp ligand(s), report exact valence electron count, oxidation state, d^n, and 18-electron status."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Catalytic elementary step deltas
            const STEPS: [&str; 6] = [
                "oxidative_addition",
                "reductive_elimination",
                "migratory_insertion",
                "beta_hydride_elim",
                "ligand_dissociation",
                "ligand_association",
            ];
            let step = *rng.choose(&STEPS);
            let (dv, do_, dc) = catalytic_step_delta(step).ok()?;
            let ans = format!("dVE={dv}, dOS={do_}, dCN={dc}");
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>cat_step({step})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Elementary organometallic step '{step}' changes valence electrons, oxidation state, and coordination number by {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "phd_organomet_pericyclic",
                tier.clamp(6, 8),
                style,
                1,
                vec![String::from("organometallic"), String::from("catalytic")],
                format!(
                    "Report the exact changes (dVE, dOS, dCN) for the organometallic catalytic cycle step '{step}'."
                ),
                steps,
                ans,
                rng,
            ))
        }
        2 => {
            // Woodward-Hoffmann electrocyclic rule
            const PIES: [u32; 4] = [4, 6, 8, 10];
            let pi_e = *rng.choose(&PIES);
            let cond = if rng.chance(50) { "thermal" } else { "photochemical" };
            let ans = woodward_hoffmann_electrocyclic(pi_e, cond).ok()?.to_string();
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>wh_electro({pi_e}, {cond})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Apply Woodward-Hoffmann electrocyclic selection rule for {pi_e} pi electrons under {cond} activation: {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "phd_organomet_pericyclic",
                tier.clamp(6, 8),
                style,
                2,
                vec![String::from("pericyclic"), String::from("woodward_hoffmann")],
                format!(
                    "By the Woodward-Hoffmann rules, is the {cond} electrocyclic ring closure of a {pi_e}-pi-electron system conrotatory or disrotatory?"
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Woodward-Hoffmann cycloaddition rule
            const PAIRS: [(u32, u32); 4] = [(2, 2), (4, 2), (4, 4), (6, 4)];
            let &(m_pi, n_pi) = rng.choose(&PAIRS);
            let cond = if rng.chance(50) { "thermal" } else { "photochemical" };
            let ans = woodward_hoffmann_cycloaddition(m_pi, n_pi, cond)
                .ok()?
                .to_string();
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>wh_cyclo({m_pi}, {n_pi}, {cond})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Woodward-Hoffmann [{m_pi}+{n_pi}] cycloaddition ({} total pi electrons) under {cond} conditions is {ans}.",
                        m_pi + n_pi
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "phd_organomet_pericyclic",
                tier.clamp(6, 8),
                style,
                3,
                vec![String::from("pericyclic"), String::from("cycloaddition")],
                format!(
                    "Predict whether the {cond} [{m_pi}+{n_pi}] pericyclic cycloaddition is allowed_supra_supra or forbidden_supra_supra by Woodward-Hoffmann symmetry rules."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}

/// Multi-step organic synthesis, EAS directing, 2-orbital secular energies & 2D NMR (`phd_retrosynth_quantchem`, L6).
pub fn gen_phd_retrosynth_quantchem(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 4 {
        0 => {
            // Exact 2-orbital variational secular energies
            let alpha_i = rng.range_i64(-15, -5);
            let beta_i = rng.range_i64(-6, -1);
            const S_CHOICES: [(i64, i64); 3] = [(1, 5), (1, 4), (1, 2)];
            let &(sn, sd) = rng.choose(&S_CHOICES);
            let s_rat = rat(sn, sd, &mut budget)?;
            let (eb, eab) = secular_2orbital_energies(
                &ExactRat::from_i64(alpha_i),
                &ExactRat::from_i64(beta_i),
                &s_rat,
                &mut budget,
            )
            .ok()?;
            let ans = format!("[{eb}, {eab}]");
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>secular2({alpha_i}, {beta_i}, {s_rat})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Solve 2-orbital secular determinant with overlap S = {s_rat}:\n\
                         E_bond = ({alpha_i} + ({beta_i})) / (1 + {s_rat}) = {eb}, E_antibond = ({alpha_i} - ({beta_i})) / (1 - {s_rat}) = {eab}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "phd_retrosynth_quantchem",
                tier.clamp(6, 8),
                style,
                0,
                vec![String::from("quantchem"), String::from("secular")],
                format!(
                    "Solve the 2-orbital variational secular equation with alpha = {alpha_i}, resonance integral beta = {beta_i}, and overlap integral S = {s_rat} for [E_bond, E_antibond]."
                ),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            if trace_mode == TraceMode::Tir {
                return None;
            }
            const SUBS: [&str; 10] = ["OH", "NH2", "OCH3", "CH3", "Cl", "Br", "NO2", "CN", "COOH", "CHO"];
            let sub = *rng.choose(&SUBS);
            let eff = eas_directing_effect(sub).ok()?;
            let ans = format!("{}, {}", eff.activation, eff.directing);
            let steps = format!(
                "Substituent -{sub} on benzene shows electronic effect: {} and {} directing in EAS.",
                eff.activation, eff.directing
            );
            Some(build_sample(
                id,
                "chemistry",
                "phd_retrosynth_quantchem",
                tier.clamp(6, 8),
                TraceStyle::DirectCoT,
                1,
                vec![String::from("eas"), String::from("aromatic")],
                format!(
                    "Classify the substituent -{sub} in electrophilic aromatic substitution (EAS) as activating/deactivating and ortho_para/meta directing."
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
            const CHAINS: [(&str, &[&str]); 6] = [
                ("alkene", &["HBr_ROOR", "NaCN"]),
                ("alkene", &["BH3_H2O2", "PCC"]),
                ("alkene", &["H2O_H+", "PCC", "NaBH4"]),
                ("alkyne", &["H2_Pd", "HBr"]),
                ("primary_alcohol", &["KMnO4", "SOCl2", "NH3"]),
                ("primary_alcohol", &["KMnO4", "MeOH_H+"]),
            ];
            let &(start, reags) = rng.choose(&CHAINS);
            let prod = synthesis_chain_product(start, reags).ok()?;
            let ans = prod.to_string();
            let steps = format!(
                "Trace functional group sequence from {start} via [{}] -> final product class: {ans}.",
                reags.join(" -> ")
            );
            Some(build_sample(
                id,
                "chemistry",
                "phd_retrosynth_quantchem",
                tier.clamp(6, 8),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("retrosynthesis"), String::from("organic_synthesis")],
                format!(
                    "Starting from {start}, predict the final functional group after sequential reagents: {}.",
                    reags.join(", then ")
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
            let pairs = rng.range_i64(2, 7) as usize;
            let carbons = rng.range_i64(2, 9) as usize;
            let (cosy, hsqc) = nmr_2d_counts(pairs, carbons);
            let ans = format!("COSY={cosy}, HSQC={hsqc}");
            let steps = format!(
                "Each vicinal coupled proton pair gives 2 symmetric off-diagonal COSY cross-peaks ({cosy}), and each protonated carbon gives 1 HSQC correlation ({hsqc})."
            );
            Some(build_sample(
                id,
                "chemistry",
                "phd_retrosynth_quantchem",
                tier.clamp(6, 8),
                TraceStyle::DirectCoT,
                3,
                vec![String::from("spectroscopy"), String::from("nmr_2d")],
                format!(
                    "For a molecule with {pairs} distinct vicinal 1H-1H coupled pairs and {carbons} distinct protonated carbons, report expected off-diagonal COSY cross-peaks and HSQC correlation counts."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}
