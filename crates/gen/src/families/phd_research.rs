use qedx_chem::{
    MolGraph, apply_smiles_reaction, catalytic_step_delta, cip_ez_alkenes, cip_rs_centers,
    eas_directing_effect, nmr_2d_counts, organometallic_electron_count,
    organometallic_electron_count_ext, secular_2orbital_energies, synthesis_chain_product,
    woodward_hoffmann_cycloaddition, woodward_hoffmann_electrocyclic,
};
use qedx_core::{
    Budget, ExactInt, ExactMatrix, ExactRat, ExprArena, GeneralMetric, LieAlgebraKind,
    betti_number_from_boundaries, ito_lemma_1d, l2_inner_product_poly, l2_proj_coeff,
    lie_bracket_basis, lie_su3_bracket, ricci_scalar_2d_diagonal, ricci_scalar_general,
    su2_casimir_eigenvalue,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_phys::{
    dirac_trace_4, dirac_trace_gamma5_4, dirac_trace_slashed_4, fock_ladder_action,
    mandelstam_missing_var, parse_boson_ops, schwarzschild_redshift_sq, wick_vev_boson,
};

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
    match rng.next_u64() % 6 {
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
        3 => {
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
        4 => {
            // General / hyperbolic sinh(u)^2 or off-diagonal flat 2D metric via ricci_metric
            let mut arena = ExprArena::new();
            let (mat_s, coords_s, g00_s, g01_s, g11_s, u_s, v_s, explain) = if rng.chance(50) {
                let k = rng.range_i64(1, 4);
                let g = format!("[[{k}, 0], [0, {k}*sinh(u)^2]]");
                (
                    g,
                    "[u, v]",
                    format!("{k}"),
                    String::from("0"),
                    format!("{k}*sinh(u)^2"),
                    "u",
                    "v",
                    format!("Constant-curvature hyperbolic 2-surface with scale C = {k}"),
                )
            } else {
                let a = rng.range_i64(1, 3);
                let c = a + rng.range_i64(1, 3);
                let g = format!("[[{a}, 1], [1, {c}]]");
                (
                    g,
                    "[x, y]",
                    format!("{a}"),
                    String::from("1"),
                    format!("{c}"),
                    "x",
                    "y",
                    String::from("Constant off-diagonal metric => all partial derivatives d_k g_{ij} vanish"),
                )
            };
            let g00 = parse_expr(&g00_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let g01 = parse_expr(&g01_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let g11 = parse_expr(&g11_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let su = arena.intern_sym(u_s);
            let sv = arena.intern_sym(v_s);
            let metric = GeneralMetric {
                coords: vec![su, sv],
                g: vec![vec![g00, g01], vec![g01, g11]],
            };
            let ric = ricci_scalar_general(&mut arena, &metric, &mut budget).ok()?;
            let ans = format_expr(&arena, ric, FormatKind::Plain);
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>ricci_metric({mat_s}, {coords_s})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Step 1: Invert the 2x2 symmetric metric g = {mat_s} (non-degenerate).\n\
                         Step 2: {explain}.\n\
                         Step 3: Contract R = g^{{mu nu}} R_{{mu nu}} = {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "phd_diffgeom_lie",
                tier.clamp(6, 8),
                style,
                4,
                vec![String::from("diffgeom"), String::from("ricci"), String::from("metric")],
                format!(
                    "Compute the exact Ricci scalar curvature R for the general symmetric 2D metric g = {mat_s} in coordinates {coords_s}."
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // su(3) Gell-Mann Lie algebra commutator
            let mut arena = ExprArena::new();
            const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 3), (1, 4), (2, 3), (3, 4), (5, 6)];
            let &(a, b) = rng.choose(&PAIRS);
            let terms = lie_su3_bracket(&mut arena, a, b, &mut budget).ok()?;
            let ans = if terms.is_empty() {
                String::from("0")
            } else {
                terms
                    .iter()
                    .map(|(c, expr_id)| {
                        format!("({})*T_{c}", format_expr(&arena, *expr_id, FormatKind::Plain))
                    })
                    .collect::<Vec<_>>()
                    .join(" + ")
            };
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>lie_su3_bracket({a}, {b})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Step 1: Use the su(3) Gell-Mann commutation relation [T_a, T_b] = i * sum_c f_{{abc}} T_c.\n\
                         Step 2: Look up all totally antisymmetric non-zero structure constants f_{{{a},{b},c}}.\n\
                         Step 3: Combine terms to obtain {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "phd_diffgeom_lie",
                tier.clamp(6, 8),
                style,
                5,
                vec![String::from("lie_algebra"), String::from("su3"), String::from("commutator")],
                format!(
                    "In the 0-indexed Gell-Mann basis (T_0..T_7) of su(3), compute the structure-constant expansion of the commutator [T_{a}, T_{b}] / i."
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
    match rng.next_u64() % 6 {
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
        2 => {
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
        3 => {
            // Momentum-slashed 4-Dirac trace
            let e = rng.range_i64(1, 4);
            let px = rng.range_i64(0, 2);
            let p1 = [ExactRat::from_i64(e), ExactRat::from_i64(px), ExactRat::zero(), ExactRat::zero()];
            let p2 = [ExactRat::from_i64(e), ExactRat::from_i64(-px), ExactRat::zero(), ExactRat::zero()];
            let p3 = [ExactRat::from_i64(1), ExactRat::zero(), ExactRat::from_i64(1), ExactRat::zero()];
            let p4 = [ExactRat::from_i64(1), ExactRat::zero(), ExactRat::from_i64(-1), ExactRat::zero()];
            let tr = dirac_trace_slashed_4(&p1, &p2, &p3, &p4, &mut budget).ok()?;
            let ans = tr.to_string();
            let s1 = format!("[{e}, {px}, 0, 0]");
            let s2 = format!("[{e}, {}, 0, 0]", -px);
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>dirac_slash4({s1}, {s2}, [1, 0, 1, 0], [1, 0, -1, 0])</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Step 1: Compute Minkowski dots with signature (+,-,-,-): p1.p2 = {}, p3.p4 = 2, p1.p3 = p2.p3 = p1.p4 = p2.p4 = {e}.\n\
                         Step 2: Apply Tr(p1/ p2/ p3/ p4/) = 4*((p1.p2)(p3.p4) - (p1.p3)(p2.p4) + (p1.p4)(p2.p3)).\n\
                         Step 3: Evaluate to {ans}.",
                        e * e + px * px
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phd_qft_second_quant",
                tier.clamp(6, 8),
                style,
                3,
                vec![String::from("qft"), String::from("dirac"), String::from("slashed")],
                format!(
                    "Evaluate the exact momentum-slashed 4-Dirac trace Tr(p1_slash p2_slash p3_slash p4_slash) for four-momenta p1 = {s1}, p2 = {s2}, p3 = [1, 0, 1, 0], p4 = [1, 0, -1, 0]."
                ),
                steps,
                ans,
                rng,
            ))
        }
        4 => {
            // gamma^5 4-index Dirac trace
            let idx = *rng.choose(&[
                [0usize, 1, 2, 3],
                [1, 0, 2, 3],
                [0, 2, 3, 1],
                [0, 0, 1, 2],
                [2, 3, 0, 1],
            ]);
            let c = dirac_trace_gamma5_4(idx[0], idx[1], idx[2], idx[3]).ok()?;
            let ans = if c == 0 {
                String::from("0")
            } else {
                format!("{c}*i")
            };
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>dirac_g5({}, {}, {}, {})</c><r>{ans}</r>", idx[0], idx[1], idx[2], idx[3]),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Step 1: Recall Tr(gamma^5 gamma^mu gamma^nu gamma^rho gamma^sigma) = -4*i*eps^{{mu nu rho sigma}} with eps^{{0123}} = +1.\n\
                         Step 2: Compute the permutation parity of ({}, {}, {}, {}) -> coeff {c}.\n\
                         Step 3: Trace evaluates to {ans}.",
                        idx[0], idx[1], idx[2], idx[3]
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phd_qft_second_quant",
                tier.clamp(6, 8),
                style,
                4,
                vec![String::from("qft"), String::from("gamma5"), String::from("dirac")],
                format!(
                    "Compute the exact trace Tr(gamma^5 gamma^{} gamma^{} gamma^{} gamma^{}) using convention eps^{{0123}} = +1.",
                    idx[0], idx[1], idx[2], idx[3]
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Multi-mode bosonic Wick VEV
            const WORDS: [&str; 5] = [
                "a0, a0+",
                "a0, a0, a0+, a0+",
                "a0, a0+, a1, a1+",
                "a0, a1+, a1, a0+",
                "a0, a1+",
            ];
            let word = *rng.choose(&WORDS);
            let ops = parse_boson_ops(word).ok()?;
            let vev = wick_vev_boson(&ops, &mut budget).ok()?;
            let ans = vev.to_string();
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>wick_boson({word})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Step 1: Apply Wick's theorem for multi-mode bosons with [a_i, a_j^dag] = delta_{{ij}}.\n\
                         Step 2: Sum over all valid forward contractions pairing a_m to the left of a_m^dag in ({word}).\n\
                         Step 3: Total vacuum expectation value <0| {word} |0> = {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "physics",
                "phd_qft_second_quant",
                tier.clamp(6, 8),
                style,
                5,
                vec![String::from("qft"), String::from("wick"), String::from("boson")],
                format!(
                    "Using the multi-mode bosonic canonical commutation relation [a_i, a_j^dag] = delta_{{ij}}, evaluate the vacuum expectation value <0| {word} |0>."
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
    match rng.next_u64() % 5 {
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
        3 => {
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
        _ => {
            // Extended organometallic electron count (eta3-allyl, eta6-arene, M-M bond)
            struct ExtComplexSpec {
                name: &'static str,
                grp: u8,
                q: i8,
                xl: u8,
                ll: u8,
                allyl: u8,
                cp: u8,
                arene: u8,
                mm: u8,
            }
            const COMPLEXES: [ExtComplexSpec; 4] = [
                ExtComplexSpec { name: "(eta6-C6H6)Cr(CO)3", grp: 6, q: 0, xl: 0, ll: 3, allyl: 0, cp: 0, arene: 1, mm: 0 },
                ExtComplexSpec { name: "(eta3-allyl)Mn(CO)4", grp: 7, q: 0, xl: 0, ll: 4, allyl: 1, cp: 0, arene: 0, mm: 0 },
                ExtComplexSpec { name: "Mn2(CO)10 (per Mn center)", grp: 7, q: 0, xl: 0, ll: 5, allyl: 0, cp: 0, arene: 0, mm: 1 },
                ExtComplexSpec { name: "(eta6-C6H6)Fe(CO)2", grp: 8, q: 0, xl: 0, ll: 2, allyl: 0, cp: 0, arene: 1, mm: 0 },
            ];
            let c = rng.choose(&COMPLEXES);
            let (name, grp, q, xl, ll, allyl, cp, arene, mm) =
                (c.name, c.grp, c.q, c.xl, c.ll, c.allyl, c.cp, c.arene, c.mm);
            let rep = organometallic_electron_count_ext(grp, q, xl, ll, allyl, cp, arene, mm).ok()?;
            let ans = format!(
                "VE={}; OS={}; d{} ({})",
                rep.valence_electrons, rep.oxidation_state, rep.d_electrons, rep.status
            );
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>ve_count_ext({grp}, {q}, {xl}, {ll}, {allyl}, {cp}, {arene}, {mm})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Step 1: Neutral-ligand count for {name}: group {grp}, charge {q}, X={xl}, L={ll}, eta3-allyl={allyl}, eta5-Cp={cp}, eta6-arene={arene}, M-M={mm}.\n\
                         Step 2: Oxidation state OS = {q} + {xl} + {allyl} + {cp} = {}, giving d{}.\n\
                         Step 3: Total VE = {} ({}).",
                        rep.oxidation_state, rep.d_electrons, rep.valence_electrons, rep.status
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "phd_organomet_pericyclic",
                tier.clamp(6, 8),
                style,
                4,
                vec![String::from("organometallic"), String::from("18e")],
                format!(
                    "Using the neutral-ligand convention, determine total valence electrons (VE), formal oxidation state (OS), and d-count for the organometallic complex {name}."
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
    match rng.next_u64() % 6 {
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
        3 => {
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
        4 => {
            // Graph-level SMILES organic reaction
            const RXNS: [(&str, &str); 6] = [
                ("CC=C", "HBr"),
                ("CC=C", "HBr_ROOR"),
                ("CCO", "PCC"),
                ("CCO", "KMnO4"),
                ("CC(=O)C", "NaBH4"),
                ("Cc1ccccc1", "Br2_FeBr3"),
            ];
            let &(smi, reagent) = rng.choose(&RXNS);
            let res = apply_smiles_reaction(smi, reagent).ok()?;
            let ans = format!("{} ({})", res.product_smiles, res.hill_formula);
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>smiles_react({smi}, {reagent})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Step 1: Parse substrate SMILES {smi} into its atom-bond molecular graph.\n\
                         Step 2: Apply selective transformation ({}) with reagent {reagent}.\n\
                         Step 3: Emit canonical product SMILES and Hill formula: {ans}.",
                        res.reaction_type
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "phd_retrosynth_quantchem",
                tier.clamp(6, 8),
                style,
                4,
                vec![String::from("organic_synthesis"), String::from("smiles")],
                format!(
                    "Predict the product SMILES and Hill formula when substrate SMILES {smi} reacts with reagent {reagent}."
                ),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // CIP R/S or E/Z stereochemistry
            const STEREO: [&str; 6] = [
                "N[C@@H](C)C(=O)O",
                "N[C@H](C)C(=O)O",
                "C[C@H](F)Cl",
                "F/C=C/F",
                "F/C=C\\F",
                "Cl/C(C)=C(\\F)Br",
            ];
            let smi = *rng.choose(&STEREO);
            let g = MolGraph::from_smiles(smi).ok()?;
            let mut tags = Vec::new();
            for (_, rs) in cip_rs_centers(&g) {
                tags.push(rs);
            }
            for (_, _, ez) in cip_ez_alkenes(&g) {
                tags.push(ez);
            }
            let ans = if tags.is_empty() {
                String::from("achiral")
            } else {
                tags.join(",")
            };
            let use_tir = should_emit_tir(trace_mode, 50, rng);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>cip_stereo({smi})</c><r>{ans}</r>"),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Step 1: Parse stereochemical SMILES {smi} preserving @/@@ and /,\\ markers.\n\
                         Step 2: Rank substituents sphere-by-sphere using Cahn-Ingold-Prelog (CIP) atomic numbers.\n\
                         Step 3: Assign configuration descriptor: {ans}."
                    ),
                )
            };
            Some(build_sample(
                id,
                "chemistry",
                "phd_retrosynth_quantchem",
                tier.clamp(6, 8),
                style,
                5,
                vec![String::from("stereochemistry"), String::from("cip"), String::from("smiles")],
                format!(
                    "Determine the Cahn-Ingold-Prelog (CIP) stereochemical descriptor (R/S or E/Z) for the chiral/alkene SMILES {smi}."
                ),
                steps,
                ans,
                rng,
            ))
        }
    }
}
