use qedx_chem::{eyring_rate_ball, huckel_mo, point_group_reduce};
use qedx_core::{
    BoundaryCond, Budget, ExactMatrix, ExactRat, ExprArena, MonomialOrder, MultiPoly, PdeKind,
    UniPoly, asymptotic_inf, contour_integral_real_axis, curl, groebner_basis,
    inv_laplace_transform, jordan_normal_form, lagrange_multipliers_2d, laplace_transform,
    laplacian, matrix_exp_2x2, residue_at_pole, series_convergence, solve_pde_mode, sylow_counts,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_phys::{
    canonical_partition_discrete, euler_lagrange, legendre_hamiltonian, matrix_commutator,
    minkowski_dot, poisson_bracket,
};

use crate::config::{Domain, SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{build_sample, should_emit_tir};
use crate::rng::SplitMix64;

fn fmt_exact_mat_plain(m: &ExactMatrix) -> String {
    let mut rows = Vec::with_capacity(m.rows);
    for r in 0..m.rows {
        let cols: Vec<String> = (0..m.cols).map(|c| format!("{}", m.get(r, c))).collect();
        rows.push(format!("[{}]", cols.join(", ")));
    }
    format!("[{}]", rows.join(", "))
}

#[allow(clippy::too_many_arguments)]
fn finish_grad_sample(
    id: u64,
    domain: &'static str,
    family: &'static str,
    tier: u8,
    template_id: u16,
    rule_tags: Vec<String>,
    prompt: String,
    cot_body: String,
    tir_cmd: String,
    tir_res: String,
    final_answer: String,
    use_tir: bool,
    rng: &mut SplitMix64,
) -> SyntheticSample {
    let (style, body) = if use_tir {
        (
            TraceStyle::Tir,
            format!("Let's evaluate using the exact computation engine:\n<c>{tir_cmd}</c><r>{tir_res}</r>"),
        )
    } else {
        (TraceStyle::DirectCoT, cot_body)
    };
    build_sample(
        id,
        domain,
        family,
        tier,
        style,
        template_id,
        rule_tags,
        prompt,
        body,
        final_answer,
        rng,
    )
}

pub fn generate_one_grad(
    id: u64,
    domain: Domain,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let t = tier.clamp(6, 8);
    match domain {
        Domain::Math => match rng.next_u64() % 3 {
            0 => gen_grad_multivar_vec(id, t, trace_mode, rng),
            1 => gen_grad_transforms_pde(id, t, trace_mode, rng),
            _ => gen_grad_pure_math(id, t, trace_mode, rng),
        },
        Domain::Physics => gen_grad_phys_theoretical(id, t, trace_mode, rng),
        Domain::Chemistry => gen_grad_chem_quantum(id, t, trace_mode, rng),
        Domain::Mixed => match rng.next_u64() % 5 {
            0 => gen_grad_multivar_vec(id, t, trace_mode, rng),
            1 => gen_grad_transforms_pde(id, t, trace_mode, rng),
            2 => gen_grad_pure_math(id, t, trace_mode, rng),
            3 => gen_grad_phys_theoretical(id, t, trace_mode, rng),
            _ => gen_grad_chem_quantum(id, t, trace_mode, rng),
        },
    }
}

pub fn gen_grad_multivar_vec(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let use_tir = should_emit_tir(trace_mode, 70, rng);
    let mut budget = Budget::default_native();
    let mut arena = ExprArena::new();
    let sx = arena.intern_sym("x");
    let sy = arena.intern_sym("y");
    let sz = arena.intern_sym("z");

    match rng.next_u64() % 3 {
        0 => {
            let a = rng.range_i64(2, 9);
            let b = rng.range_i64(2, 9);
            let k = rng.range_i64(1, 6);
            let fx_s = format!("-{a}*y");
            let fy_s = format!("{b}*x");
            let fz_s = format!("{k}*z");
            let fx = parse_expr(&fx_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let fy = parse_expr(&fy_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let fz = parse_expr(&fz_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let c = curl(&mut arena, [fx, fy, fz], [sx, sy, sz], &mut budget).ok()?;
            let ans = format!(
                "[{}, {}, {}]",
                format_expr(&arena, c[0], FormatKind::Plain),
                format_expr(&arena, c[1], FormatKind::Plain),
                format_expr(&arena, c[2], FormatKind::Plain),
            );
            Some(finish_grad_sample(
                id,
                "math",
                "grad_multivar_vec",
                tier,
                801,
                vec![String::from("curl"), String::from("vector_calculus")],
                format!("Compute the curl $\\nabla \\times \\mathbf{{F}}$ of $\\mathbf{{F}}(x, y, z) = ({fx_s}, {fy_s}, {fz_s})$."),
                format!(
                    "Compute each component of $\\nabla \\times \\mathbf{{F}}$:\n\
                     1. $(\\nabla \\times \\mathbf{{F}})_x = \\partial_y ({fz_s}) - \\partial_z ({fy_s}) = 0$.\n\
                     2. $(\\nabla \\times \\mathbf{{F}})_y = \\partial_z ({fx_s}) - \\partial_x ({fz_s}) = 0$.\n\
                     3. $(\\nabla \\times \\mathbf{{F}})_z = \\partial_x ({fy_s}) - \\partial_y ({fx_s}) = {b} - (-{a}) = {}.",
                    a + b
                ),
                format!("curl({fx_s}, {fy_s}, {fz_s}, x, y, z)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        1 => {
            let a = rng.range_i64(1, 6);
            let b = rng.range_i64(1, 6);
            let c = rng.range_i64(1, 6);
            let f_s = format!("{a}*x^2 + {b}*y^2 - {c}*z^2");
            let f_e = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let lap = laplacian(&mut arena, f_e, &[sx, sy, sz], &mut budget).ok()?;
            let ans = format_expr(&arena, lap, FormatKind::Plain);
            Some(finish_grad_sample(
                id,
                "math",
                "grad_multivar_vec",
                tier,
                802,
                vec![String::from("laplacian"), String::from("multivar")],
                format!("Evaluate the Laplacian $\\nabla^2 f$ for $f(x, y, z) = {f_s}$."),
                format!(
                    "Differentiate twice in each coordinate:\n\
                     $\\partial_{{xx}} f = {}$, $\\partial_{{yy}} f = {}$, $\\partial_{{zz}} f = -{}$.\n\
                     Sum: $\\nabla^2 f = {ans}$.",
                    2 * a,
                    2 * b,
                    2 * c
                ),
                format!("laplacian({f_s}, x, y, z)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        _ => {
            let half_c = rng.range_i64(2, 9);
            let c = 2 * half_c;
            let f_s = String::from("x^2 + y^2");
            let g_s = format!("x + y - {c}");
            let f_e = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let g_e = parse_expr(&g_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let pts = lagrange_multipliers_2d(&mut arena, f_e, g_e, sx, sy, &mut budget).ok()?;
            let (xv, yv, fv) = &pts[0];
            let tir_res = pts
                .iter()
                .map(|(x0, y0, f0)| format!("({x0}, {y0}) -> f={f0}"))
                .collect::<Vec<_>>()
                .join("; ");
            let ans = fv.to_string();
            Some(finish_grad_sample(
                id,
                "math",
                "grad_multivar_vec",
                tier,
                803,
                vec![String::from("lagrange_multipliers"), String::from("optimization")],
                format!("Using Lagrange multipliers, find the minimum value of $f(x, y) = x^2 + y^2$ subject to $x + y - {c} = 0$."),
                format!(
                    "Set $\\nabla f = \\lambda \\nabla g$: $2x = \\lambda$, $2y = \\lambda \\implies x = y$.\n\
                     Substituting into $x + y = {c}$ gives $(x, y) = ({xv}, {yv})$, so $f_{{\\min}} = {ans}$."
                ),
                format!("lagrange2d({f_s}, {g_s}, x, y)"),
                tir_res,
                ans,
                use_tir,
                rng,
            ))
        }
    }
}

pub fn gen_grad_transforms_pde(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let use_tir = should_emit_tir(trace_mode, 75, rng);
    let mut budget = Budget::default_native();
    let mut arena = ExprArena::new();
    let st = arena.intern_sym("t");
    let ss = arena.intern_sym("s");

    match rng.next_u64() % 4 {
        0 => {
            let a = rng.range_i64(1, 4);
            let w = rng.range_i64(2, 8);
            let f_s = match rng.next_u64() % 3 {
                0 => format!("sin({w}*t)"),
                1 => format!("exp(-{a}*t)*cos({w}*t)"),
                _ => format!("t^2*exp({a}*t)"),
            };
            let f_e = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let lap = laplace_transform(&mut arena, f_e, st, ss, &mut budget).ok()?;
            let ans = format_expr(&arena, lap, FormatKind::Plain);
            Some(finish_grad_sample(
                id,
                "math",
                "grad_transforms_pde",
                tier,
                811,
                vec![String::from("laplace_transform")],
                format!("Compute the Laplace transform $\\mathcal{{L}}\\{{ {f_s} \\}}(s)$."),
                format!("Applying standard Laplace transform frequency-shift / power rules to ${f_s}$ gives `{ans}`."),
                format!("laplace({f_s}, t, s)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        1 => {
            let w = rng.range_i64(2, 6);
            let a = rng.range_i64(1, 4);
            let b1 = rng.range_i64(1, 4);
            let w2 = w * w;
            let p_c = 2 * a;
            let q_c = a * a + w2;
            let num_s = if b1 == 1 { format!("s + {a}") } else { format!("{b1}*s + {}", b1 * a + w) };
            let cap_f_s = format!("({num_s})/(s^2 + {p_c}*s + {q_c})");
            let cap_f_e = parse_expr(&cap_f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let inv = inv_laplace_transform(&mut arena, cap_f_e, ss, st, &mut budget).ok()?;
            let ans = format_expr(&arena, inv, FormatKind::Plain);
            Some(finish_grad_sample(
                id,
                "math",
                "grad_transforms_pde",
                tier,
                812,
                vec![String::from("inv_laplace"), String::from("completing_square")],
                format!("Find the inverse Laplace transform $\\mathcal{{L}}^{{-1}}\\left\\{{ \\frac{{{num_s}}}{{s^2 + {p_c}s + {q_c}}} \\right\\}}(t)$."),
                format!("Complete the square $s^2 + {p_c}s + {q_c} = (s + {a})^2 + {w}^2$ and invert using damped sine/cosine terms to `{ans}`."),
                format!("inv_laplace({cap_f_s}, s, t)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        2 => {
            let a = rng.range_i64(1, 5);
            let mat = ExactMatrix::new(
                2,
                2,
                vec![
                    ExactRat::from_i64(a),
                    ExactRat::one(),
                    ExactRat::zero(),
                    ExactRat::from_i64(a),
                ],
            )
            .ok()?;
            let exp_m = matrix_exp_2x2(&mut arena, &mat, st, &mut budget).ok()?;
            let ans = format!(
                "[[{}, {}], [{}, {}]]",
                format_expr(&arena, exp_m[0][0], FormatKind::Plain),
                format_expr(&arena, exp_m[0][1], FormatKind::Plain),
                format_expr(&arena, exp_m[1][0], FormatKind::Plain),
                format_expr(&arena, exp_m[1][1], FormatKind::Plain),
            );
            Some(finish_grad_sample(
                id,
                "math",
                "grad_transforms_pde",
                tier,
                813,
                vec![String::from("matrix_exp"), String::from("ode_system")],
                format!("Compute the exact matrix exponential $\\exp(At)$ for the Jordan block $A = \\begin{{bmatrix}} {a} & 1 \\\\ 0 & {a} \\end{{bmatrix}}$."),
                format!("Write $A = {a}I + N$ with $N^2 = 0$. Since $I$ and $N$ commute, $\\exp(At) = e^{{{a}t}}(I + Nt) = {ans}$."),
                format!("expm2({a}, 1, 0, {a}, t)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        _ => {
            let alpha = rng.range_i64(1, 5);
            let len = rng.range_i64(1, 3);
            let n_mode = rng.range_i64(1, 4) as u32;
            let sol = solve_pde_mode(
                &mut arena,
                PdeKind::Heat1D,
                &ExactRat::from_i64(alpha),
                &ExactRat::from_i64(len),
                BoundaryCond::DirichletZero,
                n_mode,
                &ExactRat::one(),
                &mut budget,
            )
            .ok()?;
            let ans = format_expr(&arena, sol.full_expr, FormatKind::Plain);
            Some(finish_grad_sample(
                id,
                "math",
                "grad_transforms_pde",
                tier,
                814,
                vec![String::from("pde_heat1d"), String::from("separation_of_vars")],
                format!("Find the unit-amplitude mode $n = {n_mode}$ Dirichlet solution $u_{n_mode}(x, t)$ to the 1D Heat PDE $u_t = {alpha} u_{{xx}}$ on $(0, {len})$."),
                format!("Separating variables with $u(0,t)=u({len},t)=0$ gives spatial eigenfunction $\\sin({n_mode}\\pi x/{len})$ and temporal decay factor, yielding `{ans}`."),
                format!("pde_mode(heat, {alpha}, {len}, {n_mode})"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
    }
}

pub fn gen_grad_pure_math(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let use_tir = should_emit_tir(trace_mode, 70, rng);
    let mut budget = Budget::default_native();
    let mut arena = ExprArena::new();

    match rng.next_u64() % 7 {
        0 => {
            let sz = arena.intern_sym("z");
            let c = rng.range_i64(2, 9);
            let f_s = format!("{c}*sin(z)/z^4");
            let f_e = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let z0 = arena.int(0, &mut budget).ok()?;
            let res = residue_at_pole(&mut arena, f_e, sz, z0, &mut budget).ok()?;
            let ans = format_expr(&arena, res, FormatKind::Plain);
            Some(finish_grad_sample(
                id,
                "math",
                "grad_pure_math",
                tier,
                821,
                vec![String::from("complex_residue")],
                format!("Compute the Cauchy residue $\\operatorname{{Res}}_{{z=0}} \\left( \\frac{{{c} \\sin z}}{{z^4}} \\right)$."),
                format!("Using $\\sin z = z - \\frac{{z^3}}{{6}} + O(z^5)$, the $z^{{-1}}$ coefficient of $\\frac{{{c}\\sin z}}{{z^4}}$ is $-{c}/6 = {ans}$."),
                format!("residue({f_s}, z, 0)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        1 => {
            let a = rng.range_i64(2, 7);
            let c = rng.range_i64(1, 5);
            let a_sq = a * a;
            let num = UniPoly::constant(ExactRat::from_i64(c));
            let den = UniPoly::from_coeffs(vec![
                ExactRat::from_i64(a_sq),
                ExactRat::zero(),
                ExactRat::one(),
            ]);
            let val = contour_integral_real_axis(&mut arena, &num, &den, &mut budget).ok()?;
            let ans = format_expr(&arena, val, FormatKind::Plain);
            Some(finish_grad_sample(
                id,
                "math",
                "grad_pure_math",
                tier,
                822,
                vec![String::from("contour_integral"), String::from("residue_theorem")],
                format!("Evaluate the improper real integral $\\int_{{-\\infty}}^{{\\infty}} \\frac{{{c}}}{{x^2 + {a_sq}}} \\, dx$ via contour integration."),
                format!("Close in the upper half-plane enclosing simple pole $z_+ = {a}i$; $2\\pi i \\cdot \\operatorname{{Res}} = \\frac{{{c}\\pi}}{{{a}}} = {ans}$."),
                format!("contour_int({c}, x^2 + {a_sq}, x)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        2 => {
            let sx = arena.intern_sym("x");
            let a = rng.range_i64(2, 8);
            let b = rng.range_i64(1, 9);
            let expr_s = format!("({a}*x^3 + {b})/(x^2 + 1)");
            let e = parse_expr(&expr_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let asym = asymptotic_inf(&mut arena, e, sx, &mut budget).ok()?;
            let ans = format_expr(&arena, asym.dominant, FormatKind::Plain);
            Some(finish_grad_sample(
                id,
                "math",
                "grad_pure_math",
                tier,
                823,
                vec![String::from("asymptotic_analysis")],
                format!("Determine the leading asymptotic term of $f(x) = {expr_s}$ as $x \\to +\\infty$."),
                format!("Divide numerator and denominator by highest powers: ${a}x^3 / x^2 = {ans}$ dominates as $x \\to +\\infty$."),
                format!("asymptotic({expr_s}, x)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        3 => {
            let sn = arena.intern_sym("n");
            let p = rng.range_i64(1, 5);
            let term_s = format!("1/n^{p}");
            let e = parse_expr(&term_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let rep = series_convergence(&mut arena, e, sn, &mut budget).ok()?;
            let ans = format!("{:?} ({})", rep.verdict, rep.test_name);
            Some(finish_grad_sample(
                id,
                "math",
                "grad_pure_math",
                tier,
                824,
                vec![String::from("series_convergence")],
                format!("Determine whether the infinite series $\\sum_{{n=1}}^{{\\infty}} \\frac{{1}}{{n^{p}}}$ is Convergent or Divergent."),
                format!("By the $p$-series criterion ($p = {p}$), the series is `{ans}`."),
                format!("series_test({term_s}, n)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        4 => {
            const ORDERS: [u64; 6] = [12, 15, 20, 24, 30, 36];
            let order = ORDERS[(rng.next_u64() as usize) % ORDERS.len()];
            let sy = sylow_counts(order).ok()?;
            let ans = sy
                .into_iter()
                .map(|(p, k, np)| format!("p={p}^{k}: {np:?}"))
                .collect::<Vec<_>>()
                .join("; ");
            Some(finish_grad_sample(
                id,
                "math",
                "grad_pure_math",
                tier,
                825,
                vec![String::from("sylow_theorems"), String::from("group_theory")],
                format!("For any finite group $G$ of order $|G| = {order}$, list all Sylow $p$-subgroup counts $n_p$ permitted by Sylow's theorems."),
                format!("Factor $|G| = {order}$ and apply $n_p \\equiv 1 \\pmod p$ and $n_p \\mid |G|/p^k$ to obtain `{ans}`."),
                format!("sylow({order})"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        5 => {
            let lam = rng.range_i64(2, 7);
            let mat_s = format!("[[{lam}, 1], [0, {lam}]]");
            let mat = ExactMatrix::new(
                2,
                2,
                vec![
                    ExactRat::from_i64(lam),
                    ExactRat::one(),
                    ExactRat::zero(),
                    ExactRat::from_i64(lam),
                ],
            )
            .ok()?;
            let j = jordan_normal_form(&mat, &mut budget).ok()?;
            let ans = fmt_exact_mat_plain(&j.jordan_matrix);
            Some(finish_grad_sample(
                id,
                "math",
                "grad_pure_math",
                tier,
                826,
                vec![String::from("jordan_normal_form")],
                format!("Compute the Jordan Normal Form of $A = {mat_s}$."),
                format!("Characteristic polynomial is $(\\lambda - {lam})^2$ with geometric multiplicity 1, giving a single Jordan block `{ans}`."),
                format!("jordan({mat_s})"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        _ => {
            let sx = arena.intern_sym("x");
            let sy = arena.intern_sym("y");
            let r = rng.range_i64(2, 9);
            let p1_s = format!("x^2 + y^2 - {r}");
            let p2_s = String::from("x - y");
            let p1_e = parse_expr(&p1_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let p2_e = parse_expr(&p2_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let mp1 = MultiPoly::from_expr(&arena, p1_e, &[sx, sy], MonomialOrder::Lex, &mut budget).ok()?;
            let mp2 = MultiPoly::from_expr(&arena, p2_e, &[sx, sy], MonomialOrder::Lex, &mut budget).ok()?;
            let basis = groebner_basis(&[mp1, mp2], &mut budget).ok()?;
            let mut out = Vec::with_capacity(basis.len());
            for b in basis {
                let eid = b.to_expr(&mut arena, &[sx, sy], &mut budget).ok()?;
                out.push(format_expr(&arena, eid, FormatKind::Plain));
            }
            let ans = format!("[{}]", out.join(", "));
            Some(finish_grad_sample(
                id,
                "math",
                "grad_pure_math",
                tier,
                827,
                vec![String::from("groebner_basis")],
                format!("Compute the reduced lexicographic Gröbner basis ($x > y$) for the ideal $\\langle {p1_s}, {p2_s} \\rangle$."),
                format!("Substituting $x - y = 0$ eliminates $x$ from $x^2 + y^2 - {r}$, producing monic reduced basis `{ans}`."),
                format!("groebner({p1_s}; {p2_s}, x, y)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
    }
}

pub fn gen_grad_phys_theoretical(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let use_tir = should_emit_tir(trace_mode, 75, rng);
    let mut budget = Budget::default_native();
    let mut arena = ExprArena::new();

    match rng.next_u64() % 6 {
        0 => {
            let m = rng.range_i64(2, 8);
            let k = rng.range_i64(2, 9);
            let sq = arena.intern_sym("q");
            let sdq = arena.intern_sym("dq");
            let sddq = arena.intern_sym("ddq");
            let st = arena.intern_sym("t");
            let lag_s = format!("(1/2)*{m}*dq^2 - (1/2)*{k}*q^2");
            let lag_e = parse_expr(&lag_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let eom = euler_lagrange(&mut arena, lag_e, sq, sdq, sddq, st, &mut budget).ok()?;
            let ans = format_expr(&arena, eom, FormatKind::Plain);
            Some(finish_grad_sample(
                id,
                "physics",
                "grad_phys_theoretical",
                tier,
                831,
                vec![String::from("euler_lagrange"), String::from("classical_mechanics")],
                format!("Derive the Euler-Lagrange equation $\\frac{{d}}{{dt}}\\frac{{\\partial L}}{{\\partial \\dot{{q}}}} - \\frac{{\\partial L}}{{\\partial q}}$ for the Lagrangian $L = {lag_s}$ (denote $\\dot{{q}}$ as `dq` and $\\ddot{{q}}$ as `ddq`)."),
                format!("Here $\\partial L/\\partial \\dot{{q}} = {m}\\ddot{{q}}$ rate, $\\partial L/\\partial q = -{k}q$, giving `{ans}`."),
                format!("euler_lagrange({lag_s}, q, dq)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        1 => {
            let m = rng.range_i64(2, 7);
            let k = rng.range_i64(2, 9);
            let sdq = arena.intern_sym("dq");
            let sp = arena.intern_sym("p");
            let lag_s = format!("(1/2)*{m}*dq^2 - (1/2)*{k}*q^2");
            let lag_e = parse_expr(&lag_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let (_, ham) = legendre_hamiltonian(&mut arena, lag_e, sdq, sp, &mut budget).ok()?;
            let ans = format_expr(&arena, ham, FormatKind::Plain);
            Some(finish_grad_sample(
                id,
                "physics",
                "grad_phys_theoretical",
                tier,
                832,
                vec![String::from("hamiltonian"), String::from("legendre_transform")],
                format!("Perform a Legendre transformation on $L = {lag_s}$ (`dq` $= \\dot{{q}}$) to express the Hamiltonian $H(q, p)$."),
                format!("Conjugate momentum $p = {m}\\dot{{q}} \\implies \\dot{{q}} = p/{m}$, so $H = p\\dot{{q}} - L = {ans}$."),
                format!("hamiltonian({lag_s}, dq, p)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        2 => {
            let a = rng.range_i64(2, 6);
            let b = rng.range_i64(2, 6);
            let sq = arena.intern_sym("q");
            let sp = arena.intern_sym("p");
            let f_s = format!("{a}*q^2");
            let g_s = format!("{b}*p");
            let f_e = parse_expr(&f_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let g_e = parse_expr(&g_s, ParseMode::Lenient, &mut arena, &mut budget).ok()?;
            let pb = poisson_bracket(&mut arena, f_e, g_e, sq, sp, &mut budget).ok()?;
            let ans = format_expr(&arena, pb, FormatKind::Plain);
            Some(finish_grad_sample(
                id,
                "physics",
                "grad_phys_theoretical",
                tier,
                833,
                vec![String::from("poisson_bracket")],
                format!("Compute the canonical Poisson bracket $\\{{ {f_s}, {g_s} \\}}_{{q,p}}$."),
                format!("Apply $\\partial_q({f_s})\\partial_p({g_s}) - \\partial_p({f_s})\\partial_q({g_s}) = (2\\cdot {a}q)({b}) - 0 = {ans}$."),
                format!("poisson({f_s}, {g_s}, q, p)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        3 => {
            let a00 = rng.range_i64(-3, 4);
            let a01 = rng.range_i64(1, 5);
            let a10 = rng.range_i64(-4, 3);
            let a11 = rng.range_i64(-3, 4);
            let b00 = rng.range_i64(-3, 4);
            let b01 = rng.range_i64(-4, 4);
            let b10 = rng.range_i64(1, 5);
            let b11 = rng.range_i64(-3, 4);
            let a_mat_s = format!("[[{a00}, {a01}], [{a10}, {a11}]]");
            let b_mat_s = format!("[[{b00}, {b01}], [{b10}, {b11}]]");
            let ma = ExactMatrix::new(
                2,
                2,
                vec![
                    ExactRat::from_i64(a00),
                    ExactRat::from_i64(a01),
                    ExactRat::from_i64(a10),
                    ExactRat::from_i64(a11),
                ],
            )
            .ok()?;
            let mb = ExactMatrix::new(
                2,
                2,
                vec![
                    ExactRat::from_i64(b00),
                    ExactRat::from_i64(b01),
                    ExactRat::from_i64(b10),
                    ExactRat::from_i64(b11),
                ],
            )
            .ok()?;
            let comm = matrix_commutator(&ma, &mb, &mut budget).ok()?;
            let ans = fmt_exact_mat_plain(&comm);
            Some(finish_grad_sample(
                id,
                "physics",
                "grad_phys_theoretical",
                tier,
                834,
                vec![String::from("quantum_commutator"), String::from("matrix_algebra")],
                format!("Evaluate the matrix operator commutator $[A, B] = AB - BA$ for $A = {a_mat_s}$ and $B = {b_mat_s}$."),
                format!("Compute $AB - BA$ directly to obtain `{ans}`."),
                format!("commutator({a_mat_s}, {b_mat_s})"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        4 => {
            let e1 = rng.range_i64(4, 12);
            let px = rng.range_i64(1, 3);
            let py = rng.range_i64(1, 3);
            let p = [
                ExactRat::from_i64(e1),
                ExactRat::from_i64(px),
                ExactRat::from_i64(py),
                ExactRat::zero(),
            ];
            let dot = minkowski_dot(p.clone(), p, &mut budget).ok()?;
            let ans = dot.to_string();
            Some(finish_grad_sample(
                id,
                "physics",
                "grad_phys_theoretical",
                tier,
                835,
                vec![String::from("minkowski_inner_product"), String::from("relativity")],
                format!("Using metric signature $(+, -, -, -)$, compute the invariant norm squared $p \\cdot p$ of 4-momentum $p^\\mu = ({e1}, {px}, {py}, 0)$."),
                format!("Compute $p_0^2 - p_1^2 - p_2^2 - p_3^2 = {e1}^2 - {px}^2 - {py}^2 = {ans}$."),
                format!("minkowski({e1}, {px}, {py}, 0, {e1}, {px}, {py}, 0)"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        _ => {
            let e1 = rng.range_i64(1, 4);
            let g1 = rng.range_i64(1, 3);
            let beta = 1.0_f64;
            let rep = canonical_partition_discrete(&[(0.0, 1.0), (e1 as f64, g1 as f64)], beta).ok()?;
            let tir_res = format!(
                "Z={:.6}, <E>={:.6}, F={:.6}",
                rep.z.mid, rep.mean_e.mid, rep.free_energy_f.mid
            );
            Some(finish_grad_sample(
                id,
                "physics",
                "grad_phys_theoretical",
                tier,
                836,
                vec![String::from("canonical_partition"), String::from("stat_mech")],
                format!("Compute the canonical partition function $Z$, mean energy $\\langle E \\rangle$, and Helmholtz free energy $F$ at $\\beta = 1.0$ for a two-level system with $(E_0=0, g_0=1)$ and $(E_1={e1}, g_1={g1})$."),
                format!("$Z = 1 + {g1} e^{{-{e1}}}$, $\\langle E \\rangle = {e1} {g1} e^{{-{e1}}} / Z$, $F = -\\ln Z$: `{tir_res}`."),
                format!("partition_z(0, 1, {e1}, {g1}, 1.0)"),
                tir_res.clone(),
                tir_res,
                use_tir,
                rng,
            ))
        }
    }
}

pub fn gen_grad_chem_quantum(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let use_tir = should_emit_tir(trace_mode, 75, rng);
    match rng.next_u64() % 3 {
        0 => {
            const NS: [usize; 5] = [4, 5, 6, 8, 10];
            let n = NS[(rng.next_u64() as usize) % NS.len()];
            let cyclic = rng.chance(60);
            let topo = if cyclic { "cyclic" } else { "linear" };
            let res = huckel_mo(n, cyclic).ok()?;
            let ans = format!(
                "E_pi={:.4} beta, deloc={:.4} beta, {}",
                res.total_pi_beta, res.deloc_energy_beta, res.aromatic_class
            );
            Some(finish_grad_sample(
                id,
                "chemistry",
                "grad_chem_quantum",
                tier,
                841,
                vec![String::from("huckel_mo"), String::from("quantum_chem")],
                format!("Using Hückel Molecular Orbital theory for a neutral {topo} {n}-carbon conjugated system, compute the total $\\pi$-electron energy, delocalization energy, and aromaticity classification."),
                format!("Fill the {topo} Hückel orbital eigenvalues with {n} $\\pi$-electrons to obtain `{ans}`."),
                format!("huckel({topo}, {n})"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        1 => {
            // Rotate across C2v, C3v, and Oh point groups using valid irrep sums
            let (grp, chars) = match rng.next_u64() % 3 {
                0 => {
                    let wa1 = rng.range_i64(1, 4);
                    let wa2 = rng.range_i64(0, 2);
                    let wb1 = rng.range_i64(1, 3);
                    let wb2 = rng.range_i64(1, 3);
                    (
                        "C2v",
                        vec![
                            wa1 + wa2 + wb1 + wb2,
                            wa1 + wa2 - wb1 - wb2,
                            wa1 - wa2 + wb1 - wb2,
                            wa1 - wa2 - wb1 + wb2,
                        ],
                    )
                }
                1 => {
                    let wa1 = rng.range_i64(1, 4);
                    let wa2 = rng.range_i64(0, 3);
                    let we = rng.range_i64(1, 3);
                    (
                        "C3v",
                        vec![wa1 + wa2 + 2 * we, wa1 + wa2 - we, wa1 - wa2],
                    )
                }
                _ => {
                    let wa1g = rng.range_i64(1, 3);
                    let weg = rng.range_i64(1, 2);
                    let wt1u = rng.range_i64(1, 2);
                    // Classes: E, 8C3, 6C2, 6C4, 3C2', i, 6S4, 8S6, 3sh, 6sd
                    (
                        "Oh",
                        vec![
                            wa1g + 2 * weg + 3 * wt1u,
                            wa1g - weg,
                            wa1g - wt1u,
                            wa1g + wt1u,
                            wa1g + 2 * weg - wt1u,
                            wa1g + 2 * weg - 3 * wt1u,
                            wa1g - wt1u,
                            wa1g - weg,
                            wa1g + 2 * weg + wt1u,
                            wa1g + wt1u,
                        ],
                    )
                }
            };
            let reduced = point_group_reduce(grp, &chars).ok()?;
            let ans = reduced
                .into_iter()
                .map(|(ir, mult)| {
                    if mult.is_one() {
                        ir.to_string()
                    } else {
                        format!("{mult}{ir}")
                    }
                })
                .collect::<Vec<_>>()
                .join(" + ");
            let char_csv = chars.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(", ");
            Some(finish_grad_sample(
                id,
                "chemistry",
                "grad_chem_quantum",
                tier,
                842,
                vec![String::from("point_group"), String::from("group_theory")],
                format!("Reduce the ${grp}$ representation $\\Gamma = [{char_csv}]$ into irreducible representations using the Great Orthogonality Theorem."),
                format!("Project $\\Gamma$ onto each ${grp}$ irreducible character row to obtain `{ans}`."),
                format!("point_group({grp}, {char_csv})"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
        _ => {
            let temp_k = 298.15_f64;
            let dg = 70.0_f64 + (rng.range_i64(0, 15) as f64);
            let k_val = eyring_rate_ball(temp_k, dg).ok()?;
            let ans = format!("{:.6} s^-1", k_val.mid);
            Some(finish_grad_sample(
                id,
                "chemistry",
                "grad_chem_quantum",
                tier,
                843,
                vec![String::from("eyring_equation"), String::from("chemical_kinetics")],
                format!("Calculate the Eyring transition-state rate constant $k$ at $T = {temp_k:.2}\\,\\text{{K}}$ with $\\Delta G^\\ddagger = {dg:.1}\\,\\text{{kJ/mol}}$ (assuming $\\kappa = 1$)."),
                format!("Using $k = \\frac{{k_B T}}{{h}} \\exp(-\\Delta G^\\ddagger / RT)$ gives `{ans}`."),
                format!("eyring({temp_k:.2}, {dg:.1})"),
                ans.clone(),
                ans,
                use_tir,
                rng,
            ))
        }
    }
}
