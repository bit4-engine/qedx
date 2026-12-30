use qedx_core::{
    BoundaryCond, Budget, ExactMatrix, ExprArena, GeneralMetric, LieAlgebraKind, MonomialOrder,
    MultiPoly, PdeKind, Point2Rat, Point3Rat, UniPoly, asymptotic_inf, bayes_posterior,
    betti_number_from_boundaries, binomial_pmf, conic_eccentricity_sq, contour_integral_real_axis,
    curl, einstein_tensor_general, eval_expr_ball, geometric_pmf, gram_schmidt_2d_orth,
    groebner_basis, inv_laplace_transform, ito_lemma_1d, jordan_normal_form, l2_inner_product_poly,
    lagrange_multipliers_2d, lagrange_multipliers_2d_exact, laplace_transform, laplacian,
    law_of_cosines_c_sq, lie_bracket_basis, lie_su3_bracket, linear_recurrence_nth,
    markov_steady_state_2x2, matrix_exp_2x2, point_to_line_dist_sq_2d, point_to_plane_dist_sq_3d,
    residue_at_pole, ricci_scalar_2d_diagonal, ricci_scalar_general, series_convergence,
    solve_pde_mode, su2_casimir_eigenvalue, sylow_counts, triangle_area_2d,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};
use qedx_tcb::{
    check_antiderivative_str, check_derivative_str, check_poly_identity_str, check_sos_str,
};

use crate::matrix_api::format_matrix_plain;
#[cfg(feature = "chem")]
use crate::tir::err_from_chem;
#[cfg(feature = "phys")]
use crate::tir::err_from_phys;
use crate::tir::{
    TirValue, err_from_qedx, err_tag, ok_tag, parse_with_bindings, resolve_f64, resolve_i64,
    resolve_indexed_bindings, resolve_matrix, resolve_rat, resolve_rat_vec, resolve_u32,
    resolve_u64, resolve_usize, split_top_args,
};

#[cfg(feature = "chem")]
use qedx_chem::{
    apply_smiles_reaction, catalytic_step_delta, cip_ez_alkenes, cip_rs_centers,
    classify_sub_elim, colligative_delta_t, eyring_rate_ball, huckel_mo, MolGraph,
    octahedral_cfse_dq, organometallic_electron_count, organometallic_electron_count_ext,
    point_group_reduce, secular_2orbital_energies, standard_cell_potential, vsepr_geometry,
    woodward_hoffmann_cycloaddition, woodward_hoffmann_electrocyclic,
};
#[cfg(feature = "phys")]
use qedx_phys::{
    RigidBodyShape, canonical_partition_discrete, dirac_trace_4, dirac_trace_gamma5_4,
    dirac_trace_slashed_4, double_slit_fringe_spacing, euler_lagrange, faraday_emf,
    fock_ladder_action, kepler_period_ratio_sq, kirchhoff_two_loop, legendre_hamiltonian,
    matrix_commutator, minkowski_dot, moment_of_inertia, parse_boson_ops, poisson_bracket,
    radioactive_remaining, rolling_incline_speed_sq, schwarzschild_redshift_sq, wick_vev_boson,
};

pub(crate) fn try_exec_grad(
    fn_name: &str,
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> Option<String> {
    let res = match fn_name {
        "tcb_poly_eq" => exec_tcb_poly_eq(inner, bindings, budget),
        "tcb_deriv" => exec_tcb_deriv(inner, bindings, budget),
        "tcb_antideriv" => exec_tcb_antideriv(inner, bindings, budget),
        "tcb_sos" => exec_tcb_sos(inner, bindings, budget),
        "eval_ball" => exec_eval_ball(inner, bindings, budget),
        "curl" => exec_curl(inner, bindings, budget),
        "laplacian" => exec_laplacian(inner, bindings, budget),
        "lagrange2d" => exec_lagrange2d(inner, bindings, budget),
        "laplace" => exec_laplace(inner, bindings, budget),
        "inv_laplace" => exec_inv_laplace(inner, bindings, budget),
        "expm2" => exec_expm2(inner, bindings, budget),
        "pde_mode" => exec_pde_mode(inner, bindings, budget),
        "groebner" => exec_groebner(inner, bindings, budget),
        "residue" => exec_residue(inner, bindings, budget),
        "contour_int" => exec_contour_int(inner, bindings, budget),
        "asymptotic" => exec_asymptotic(inner, bindings, budget),
        "series_test" => exec_series_test(inner, bindings, budget),
        "sylow" => exec_sylow(inner, bindings, budget),
        "jordan" => exec_jordan(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "euler_lagrange" => exec_euler_lagrange(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "hamiltonian" => exec_hamiltonian(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "poisson" => exec_poisson(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "commutator" => exec_commutator(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "minkowski" => exec_minkowski(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "partition_z" => exec_partition_z(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "huckel" => exec_huckel(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "point_group" => exec_point_group(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "eyring" => exec_eyring(inner, bindings, budget),
        "triangle_area" => exec_triangle_area(inner, bindings, budget),
        "point_line_dist2" => exec_point_line_dist2(inner, bindings, budget),
        "bayes" => exec_bayes(inner, bindings, budget),
        "markov2" => exec_markov2(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "inertia" => exec_inertia(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "rolling_v2" => exec_rolling_v2(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "faraday_emf" => exec_faraday_emf(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "double_slit" => exec_double_slit(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "vsepr" => exec_vsepr(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "mech_classify" => exec_mech_classify(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "colligative_dt" => exec_colligative_dt(inner, bindings, budget),
        "point_plane_dist2" => exec_point_plane_dist2(inner, bindings, budget),
        "law_cosines_c2" => exec_law_cosines_c2(inner, bindings, budget),
        "conic_e2" => exec_conic_e2(inner, bindings, budget),
        "recurrence_nth" => exec_recurrence_nth(inner, bindings, budget),
        "gram_schmidt2" => exec_gram_schmidt2(inner, bindings, budget),
        "binom_pmf" => exec_binom_pmf(inner, bindings, budget),
        "geom_pmf" => exec_geom_pmf(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "kirchhoff2" => exec_kirchhoff2(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "kepler_t2_ratio" => exec_kepler_t2_ratio(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "half_life" => exec_half_life(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "cell_emf" => exec_cell_emf(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "cfse_oct" => exec_cfse_oct(inner, bindings, budget),
        "ricci_2d" => exec_ricci_2d(inner, bindings, budget),
        "lie_bracket" => exec_lie_bracket(inner, bindings, budget),
        "su2_casimir" => exec_su2_casimir(inner, bindings, budget),
        "betti_check" => exec_betti_check(inner, bindings, budget),
        "l2_inner" => exec_l2_inner(inner, bindings, budget),
        "ito_sde" => exec_ito_sde(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "dirac_tr4" => exec_dirac_tr4(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "fock_ladder" => exec_fock_ladder(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "schwarzschild_z2" => exec_schwarzschild_z2(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "ve_count" => exec_ve_count(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "cat_step" => exec_cat_step(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "wh_electro" => exec_wh_electro(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "wh_cyclo" => exec_wh_cyclo(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "secular2" => exec_secular2(inner, bindings, budget),
        "ricci_metric" => exec_ricci_metric(inner, bindings, budget),
        "einstein_metric" => exec_einstein_metric(inner, bindings, budget),
        "lie_su3_bracket" => exec_lie_su3_bracket(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "dirac_slash4" => exec_dirac_slash4(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "dirac_g5" => exec_dirac_g5(inner, bindings, budget),
        #[cfg(feature = "phys")]
        "wick_boson" => exec_wick_boson(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "smiles_react" => exec_smiles_react(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "cip_stereo" => exec_cip_stereo(inner, bindings, budget),
        #[cfg(feature = "chem")]
        "ve_count_ext" => exec_ve_count_ext(inner, bindings, budget),
        _ => return None,
    };
    Some(res)
}

fn resolve_tcb_arg(
    raw: &str,
    bindings: &[(String, TirValue)],
    bound_vars: &[&str],
    budget: &mut Budget,
) -> Result<String, String> {
    if bindings.is_empty() {
        return Ok(raw.to_string());
    }
    let resolved = resolve_indexed_bindings(raw, bindings)?;
    let mut arena = ExprArena::new();
    let Ok(id) = parse_expr(&resolved, ParseMode::Lenient, &mut arena, budget) else {
        return Ok(resolved);
    };
    let free = arena.free_vars(id);
    let touches_binding = bindings.iter().any(|(name, _)| {
        !bound_vars.contains(&name.as_str()) && free.contains(&arena.intern_sym(name))
    });
    if !touches_binding {
        return Ok(resolved);
    }
    let substituted = parse_with_bindings(&resolved, bindings, bound_vars, &mut arena, budget)?;
    Ok(format_expr(&arena, substituted, FormatKind::Plain))
}

fn exec_tcb_poly_eq(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "tcb_poly_eq expects tcb_poly_eq(lhs, rhs)");
    }
    let lhs = match resolve_tcb_arg(args[0], bindings, &[], budget) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let rhs = match resolve_tcb_arg(args[1], bindings, &[], budget) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match check_poly_identity_str(&lhs, &rhs) {
        Ok(_) => ok_tag("valid"),
        Err(e) => err_tag("TcbVerificationFailed", &format!("{e}")),
    }
}

fn exec_tcb_deriv(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "tcb_deriv expects tcb_deriv(expr, var, claimed)");
    }
    let var = args[1].trim();
    let expr = match resolve_tcb_arg(args[0], bindings, &[var], budget) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let claimed = match resolve_tcb_arg(args[2], bindings, &[var], budget) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match check_derivative_str(&expr, var, &claimed) {
        Ok(_) => ok_tag("valid"),
        Err(e) => err_tag("TcbVerificationFailed", &format!("{e}")),
    }
}

fn exec_tcb_sos(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() < 3 || !(args.len() - 1).is_multiple_of(2) {
        return err_tag("InvalidArgs", "tcb_sos expects tcb_sos(poly, w1, q1[, w2, q2, ...])");
    }
    let poly_s = match resolve_tcb_arg(args[0], bindings, &[], budget) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let mut resolved_pairs = Vec::new();
    for &[w, q] in args[1..].as_chunks::<2>().0 {
        let ws = match resolve_tcb_arg(w, bindings, &[], budget) {
            Ok(s) => s,
            Err(e) => return e,
        };
        let qs = match resolve_tcb_arg(q, bindings, &[], budget) {
            Ok(s) => s,
            Err(e) => return e,
        };
        resolved_pairs.push((ws, qs));
    }
    let pairs: Vec<(&str, &str)> = resolved_pairs
        .iter()
        .map(|(w, q)| (w.as_str(), q.as_str()))
        .collect();
    match check_sos_str(&poly_s, &pairs) {
        Ok(_) => ok_tag("valid"),
        Err(e) => err_tag("TcbVerificationFailed", &format!("{e}")),
    }
}

fn exec_tcb_antideriv(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag(
            "InvalidArgs",
            "tcb_antideriv expects tcb_antideriv(integrand, var, antideriv)",
        );
    }
    let var = args[1].trim();
    let integrand = match resolve_tcb_arg(args[0], bindings, &[var], budget) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let antideriv = match resolve_tcb_arg(args[2], bindings, &[var], budget) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match check_antiderivative_str(&integrand, var, &antideriv) {
        Ok(_) => ok_tag("valid"),
        Err(e) => err_tag("TcbVerificationFailed", &format!("{e}")),
    }
}

fn exec_eval_ball(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let mut arena = ExprArena::new();
    let id = match parse_with_bindings(inner, bindings, &[], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    match eval_expr_ball(&arena, id, &[], budget) {
        Ok(b) => ok_tag(&b.format_pm()),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_curl(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 6 {
        return err_tag("InvalidArgs", "curl expects curl(fx, fy, fz, x, y, z)");
    }
    let vars = [args[3].trim(), args[4].trim(), args[5].trim()];
    let mut arena = ExprArena::new();
    let fx = match parse_with_bindings(args[0], bindings, &vars, &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let fy = match parse_with_bindings(args[1], bindings, &vars, &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let fz = match parse_with_bindings(args[2], bindings, &vars, &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let syms = [
        arena.intern_sym(vars[0]),
        arena.intern_sym(vars[1]),
        arena.intern_sym(vars[2]),
    ];
    match curl(&mut arena, [fx, fy, fz], syms, budget) {
        Ok([c0, c1, c2]) => ok_tag(&format!(
            "[{}, {}, {}]",
            format_expr(&arena, c0, FormatKind::Plain),
            format_expr(&arena, c1, FormatKind::Plain),
            format_expr(&arena, c2, FormatKind::Plain),
        )),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_laplacian(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() < 3 || args.len() > 4 {
        return err_tag(
            "InvalidArgs",
            "laplacian expects laplacian(f, x, y[, z])",
        );
    }
    let var_names: Vec<&str> = args[1..].iter().map(|s| s.trim()).collect();
    let mut arena = ExprArena::new();
    let f = match parse_with_bindings(args[0], bindings, &var_names, &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let syms: Vec<_> = var_names.iter().map(|v| arena.intern_sym(v)).collect();
    match laplacian(&mut arena, f, &syms, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_lagrange2d(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag(
            "InvalidArgs",
            "lagrange2d expects lagrange2d(f, g, x, y)",
        );
    }
    let vars = [args[2].trim(), args[3].trim()];
    let mut arena = ExprArena::new();
    let f = match parse_with_bindings(args[0], bindings, &vars, &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let g = match parse_with_bindings(args[1], bindings, &vars, &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let sx = arena.intern_sym(vars[0]);
    let sy = arena.intern_sym(vars[1]);
    match lagrange_multipliers_2d(&mut arena, f, g, sx, sy, budget) {
        Ok(pts) => {
            let formatted: Vec<String> = pts
                .iter()
                .map(|(xv, yv, fv)| format!("({xv}, {yv}) -> f={fv}"))
                .collect();
            ok_tag(&formatted.join("; "))
        }
        Err(_) => match lagrange_multipliers_2d_exact(&mut arena, f, g, sx, sy, budget) {
            Ok(pts) => {
                let formatted: Vec<String> = pts
                    .iter()
                    .map(|(xv, yv, fv)| {
                        format!(
                            "({}, {}) -> f={}",
                            format_expr(&arena, *xv, FormatKind::Plain),
                            format_expr(&arena, *yv, FormatKind::Plain),
                            format_expr(&arena, *fv, FormatKind::Plain)
                        )
                    })
                    .collect();
                ok_tag(&formatted.join("; "))
            }
            Err(e) => err_from_qedx(&e),
        },
    }
}

fn exec_laplace(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    let (expr_s, t_name, s_name) = match args.len() {
        1 => (args[0], "t", "s"),
        3 => (args[0], args[1].trim(), args[2].trim()),
        _ => return err_tag("InvalidArgs", "laplace expects laplace(f, t, s)"),
    };
    let mut arena = ExprArena::new();
    let f = match parse_with_bindings(expr_s, bindings, &[t_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let st = arena.intern_sym(t_name);
    let ss = arena.intern_sym(s_name);
    match laplace_transform(&mut arena, f, st, ss, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_inv_laplace(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    let (expr_s, s_name, t_name) = match args.len() {
        1 => (args[0], "s", "t"),
        3 => (args[0], args[1].trim(), args[2].trim()),
        _ => return err_tag("InvalidArgs", "inv_laplace expects inv_laplace(F, s, t)"),
    };
    let mut arena = ExprArena::new();
    let f = match parse_with_bindings(expr_s, bindings, &[s_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let ss = arena.intern_sym(s_name);
    let st = arena.intern_sym(t_name);
    match inv_laplace_transform(&mut arena, f, ss, st, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_expm2(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 5 {
        return err_tag(
            "InvalidArgs",
            "expm2 expects expm2(a00, a01, a10, a11, t)",
        );
    }
    let mut vals = Vec::with_capacity(4);
    for a in &args[..4] {
        match resolve_rat(a, bindings, budget) {
            Ok(v) => vals.push(v),
            Err(e) => return e,
        }
    }
    let mat = match ExactMatrix::new(2, 2, vals) {
        Ok(m) => m,
        Err(e) => return err_from_qedx(&e),
    };
    let mut arena = ExprArena::new();
    let t_sym = arena.intern_sym(args[4].trim());
    match matrix_exp_2x2(&mut arena, &mat, t_sym, budget) {
        Ok(e) => ok_tag(&format!(
            "[[{}, {}], [{}, {}]]",
            format_expr(&arena, e[0][0], FormatKind::Plain),
            format_expr(&arena, e[0][1], FormatKind::Plain),
            format_expr(&arena, e[1][0], FormatKind::Plain),
            format_expr(&arena, e[1][1], FormatKind::Plain),
        )),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_pde_mode(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag(
            "InvalidArgs",
            "pde_mode expects pde_mode(heat|wave|laplace, param, L, n)",
        );
    }
    let kind = match args[0].trim().to_ascii_lowercase().as_str() {
        "heat" | "heat1d" => PdeKind::Heat1D,
        "wave" | "wave1d" => PdeKind::Wave1D,
        "laplace" | "laplace2d" => PdeKind::LaplaceRect2D,
        _ => return err_tag("InvalidArgs", "pde_mode kind must be heat, wave, or laplace"),
    };
    let param = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let len = match resolve_rat(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let n = match resolve_u32(args[3], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let mut arena = ExprArena::new();
    match solve_pde_mode(
        &mut arena,
        kind,
        &param,
        &len,
        BoundaryCond::DirichletZero,
        n,
        &qedx_core::ExactRat::one(),
        budget,
    ) {
        Ok(sol) => ok_tag(&format_expr(&arena, sol.full_expr, FormatKind::Plain)),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_groebner(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() < 2 {
        return err_tag(
            "InvalidArgs",
            "groebner expects groebner(p1; p2; ..., x, y[, z])",
        );
    }
    let var_names: Vec<&str> = args[1..].iter().map(|s| s.trim()).collect();
    let poly_strs: Vec<&str> = args[0].split(';').map(str::trim).filter(|s| !s.is_empty()).collect();
    if poly_strs.is_empty() {
        return err_tag("InvalidArgs", "groebner needs at least one polynomial");
    }
    let mut arena = ExprArena::new();
    let syms: Vec<_> = var_names.iter().map(|v| arena.intern_sym(v)).collect();
    let mut polys = Vec::with_capacity(poly_strs.len());
    for ps in poly_strs {
        let e = match parse_with_bindings(ps, bindings, &var_names, &mut arena, budget) {
            Ok(id) => id,
            Err(err) => return err,
        };
        match MultiPoly::from_expr(&arena, e, &syms, MonomialOrder::Lex, budget) {
            Ok(mp) => polys.push(mp),
            Err(err) => return err_from_qedx(&err),
        }
    }
    match groebner_basis(&polys, budget) {
        Ok(basis) => {
            let mut out = Vec::with_capacity(basis.len());
            for b in basis {
                match b.to_expr(&mut arena, &syms, budget) {
                    Ok(eid) => out.push(format_expr(&arena, eid, FormatKind::Plain)),
                    Err(e) => return err_from_qedx(&e),
                }
            }
            ok_tag(&format!("[{}]", out.join(", ")))
        }
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_residue(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "residue expects residue(expr, z, z0)");
    }
    let z_name = args[1].trim();
    let mut arena = ExprArena::new();
    let f = match parse_with_bindings(args[0], bindings, &[z_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let z0 = match parse_with_bindings(args[2], bindings, &[], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let sz = arena.intern_sym(z_name);
    match residue_at_pole(&mut arena, f, sz, z0, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_contour_int(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag(
            "InvalidArgs",
            "contour_int expects contour_int(numer, denom, x)",
        );
    }
    let var_name = args[2].trim();
    let mut arena = ExprArena::new();
    let num_e = match parse_with_bindings(args[0], bindings, &[var_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let den_e = match parse_with_bindings(args[1], bindings, &[var_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let x_sym = arena.intern_sym(var_name);
    let Some(num_p) = (match UniPoly::from_expr(&arena, num_e, x_sym, budget) {
        Ok(p) => p,
        Err(e) => return err_from_qedx(&e),
    }) else {
        return err_tag("InvalidArgs", "contour_int numerator must be univariate polynomial");
    };
    let Some(den_p) = (match UniPoly::from_expr(&arena, den_e, x_sym, budget) {
        Ok(p) => p,
        Err(e) => return err_from_qedx(&e),
    }) else {
        return err_tag("InvalidArgs", "contour_int denominator must be univariate polynomial");
    };
    match contour_integral_real_axis(&mut arena, &num_p, &den_p, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_asymptotic(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    let (expr_s, var_s) = match args.len() {
        1 => (args[0], "x"),
        2 => (args[0], args[1].trim()),
        _ => return err_tag("InvalidArgs", "asymptotic expects asymptotic(expr, x)"),
    };
    let mut arena = ExprArena::new();
    let e = match parse_with_bindings(expr_s, bindings, &[var_s], &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return err,
    };
    let sx = arena.intern_sym(var_s);
    match asymptotic_inf(&mut arena, e, sx, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res.dominant, FormatKind::Plain)),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_series_test(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    let (expr_s, var_s) = match args.len() {
        1 => (args[0], "n"),
        2 => (args[0], args[1].trim()),
        _ => return err_tag("InvalidArgs", "series_test expects series_test(term, n)"),
    };
    let mut arena = ExprArena::new();
    let e = match parse_with_bindings(expr_s, bindings, &[var_s], &mut arena, budget) {
        Ok(id) => id,
        Err(err) => return err,
    };
    let sn = arena.intern_sym(var_s);
    match series_convergence(&mut arena, e, sn, budget) {
        Ok(rep) => ok_tag(&format!("{:?} ({})", rep.verdict, rep.test_name)),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_sylow(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let order = match resolve_u64(inner, bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match sylow_counts(order) {
        Ok(items) => {
            let parts: Vec<String> = items
                .into_iter()
                .map(|(p, k, np)| format!("p={p}^{k}: {np:?}"))
                .collect();
            ok_tag(&parts.join("; "))
        }
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_jordan(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let mat = match resolve_matrix(inner, bindings, budget) {
        Ok(m) => m,
        Err(e) => return e,
    };
    match jordan_normal_form(&mat, budget) {
        Ok(j) => ok_tag(&format_matrix_plain(&j.jordan_matrix)),
        Err(e) => err_from_qedx(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_euler_lagrange(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    let (l_s, q_name, dq_name, ddq_name, t_name) = match args.len() {
        3 => (args[0], args[1].trim(), args[2].trim(), "ddq", "t"),
        4 => (args[0], args[1].trim(), args[2].trim(), args[3].trim(), "t"),
        5 => (args[0], args[1].trim(), args[2].trim(), args[3].trim(), args[4].trim()),
        _ => {
            return err_tag(
                "InvalidArgs",
                "euler_lagrange expects euler_lagrange(L, q, dq[, ddq[, t]])",
            );
        }
    };
    let mut arena = ExprArena::new();
    let lag = match parse_with_bindings(l_s, bindings, &[q_name, dq_name, t_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let sq = arena.intern_sym(q_name);
    let sdq = arena.intern_sym(dq_name);
    let sddq = arena.intern_sym(ddq_name);
    let st = arena.intern_sym(t_name);
    match euler_lagrange(&mut arena, lag, sq, sdq, sddq, st, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_hamiltonian(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag(
            "InvalidArgs",
            "hamiltonian expects hamiltonian(L, dq, p)",
        );
    }
    let dq_name = args[1].trim();
    let p_name = args[2].trim();
    let mut arena = ExprArena::new();
    let lag = match parse_with_bindings(args[0], bindings, &[dq_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let sdq = arena.intern_sym(dq_name);
    let sp = arena.intern_sym(p_name);
    match legendre_hamiltonian(&mut arena, lag, sdq, sp, budget) {
        Ok((_, h)) => ok_tag(&format_expr(&arena, h, FormatKind::Plain)),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_poisson(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag("InvalidArgs", "poisson expects poisson(f, g, q, p)");
    }
    let vars = [args[2].trim(), args[3].trim()];
    let mut arena = ExprArena::new();
    let f = match parse_with_bindings(args[0], bindings, &vars, &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let g = match parse_with_bindings(args[1], bindings, &vars, &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let sq = arena.intern_sym(vars[0]);
    let sp = arena.intern_sym(vars[1]);
    match poisson_bracket(&mut arena, f, g, sq, sp, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_commutator(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "commutator expects commutator(A, B)");
    }
    let a = match resolve_matrix(args[0], bindings, budget) {
        Ok(m) => m,
        Err(e) => return e,
    };
    let b = match resolve_matrix(args[1], bindings, budget) {
        Ok(m) => m,
        Err(e) => return e,
    };
    match matrix_commutator(&a, &b, budget) {
        Ok(c) => ok_tag(&format_matrix_plain(&c)),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_minkowski(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    let (a4, b4) = if args.len() == 2 {
        let va = match resolve_rat_vec(args[0], bindings, budget) {
            Ok(v) if v.len() == 4 => v,
            Ok(_) => return err_tag("InvalidArgs", "minkowski 4-vectors must have length 4"),
            Err(e) => return e,
        };
        let vb = match resolve_rat_vec(args[1], bindings, budget) {
            Ok(v) if v.len() == 4 => v,
            Ok(_) => return err_tag("InvalidArgs", "minkowski 4-vectors must have length 4"),
            Err(e) => return e,
        };
        (
            [va[0].clone(), va[1].clone(), va[2].clone(), va[3].clone()],
            [vb[0].clone(), vb[1].clone(), vb[2].clone(), vb[3].clone()],
        )
    } else if args.len() == 8 {
        let mut vals = Vec::with_capacity(8);
        for a in args {
            match resolve_rat(a, bindings, budget) {
                Ok(v) => vals.push(v),
                Err(e) => return e,
            }
        }
        (
            [vals[0].clone(), vals[1].clone(), vals[2].clone(), vals[3].clone()],
            [vals[4].clone(), vals[5].clone(), vals[6].clone(), vals[7].clone()],
        )
    } else {
        return err_tag(
            "InvalidArgs",
            "minkowski expects minkowski(a0..a3, b0..b3) or minkowski(vec4_a, vec4_b)",
        );
    };
    match minkowski_dot(a4, b4, budget) {
        Ok(v) => ok_tag(&format!("{v}")),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_partition_z(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    // Requires odd count >= 3: E1, g1, ..., Ek, gk, beta
    if args.len() < 3 || args.len().is_multiple_of(2) {
        return err_tag(
            "InvalidArgs",
            "partition_z expects partition_z(E1, g1, ..., beta)",
        );
    }
    let mut nums = Vec::with_capacity(args.len());
    for a in args {
        match resolve_f64(a, bindings, budget) {
            Ok(v) => nums.push(v),
            Err(e) => return e,
        }
    }
    let beta = *nums.last().unwrap();
    let pairs: Vec<(f64, f64)> = nums[..nums.len() - 1]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[e, g]| (e, g))
        .collect();
    match canonical_partition_discrete(&pairs, beta) {
        Ok(rep) => ok_tag(&format!(
            "Z={:.6}, <E>={:.6}, F={:.6}",
            rep.z.mid, rep.mean_e.mid, rep.free_energy_f.mid
        )),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_huckel(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "huckel expects huckel(linear|cyclic, n_atoms)");
    }
    let cyclic = match args[0].trim().to_ascii_lowercase().as_str() {
        "cyclic" | "ring" | "true" => true,
        "linear" | "chain" | "false" => false,
        _ => return err_tag("InvalidArgs", "huckel topology must be linear or cyclic"),
    };
    let n = match resolve_usize(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match huckel_mo(n, cyclic) {
        Ok(r) => ok_tag(&format!(
            "E_pi={:.4} beta, deloc={:.4} beta, {}",
            r.total_pi_beta, r.deloc_energy_beta, r.aromatic_class
        )),
        Err(e) => err_from_chem(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_point_group(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() < 2 {
        return err_tag(
            "InvalidArgs",
            "point_group expects point_group(group, c1, c2, ...)",
        );
    }
    let group = args[0].trim();
    let mut chars = Vec::with_capacity(args.len() - 1);
    for a in &args[1..] {
        match resolve_i64(a, bindings, budget) {
            Ok(c) => chars.push(c),
            Err(e) => return e,
        }
    }
    match point_group_reduce(group, &chars) {
        Ok(terms) => {
            let formatted: Vec<String> = terms
                .into_iter()
                .map(|(ir, mult)| {
                    if mult.is_one() {
                        ir.to_string()
                    } else {
                        format!("{mult}{ir}")
                    }
                })
                .collect();
            ok_tag(&formatted.join(" + "))
        }
        Err(e) => err_from_chem(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_eyring(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "eyring expects eyring(temp_K, dG_dagger_kJ)");
    }
    let t_k = match resolve_f64(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let dg = match resolve_f64(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match eyring_rate_ball(t_k, dg) {
        Ok(k) => {
            if k.mid.abs() > 0.0 && k.mid.abs() < 1e-3 {
                ok_tag(&format!("{:.6e} s^-1", k.mid))
            } else {
                ok_tag(&format!("{:.6} s^-1", k.mid))
            }
        }
        Err(e) => err_from_chem(&e),
    }
}

fn exec_triangle_area(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 6 {
        return err_tag(
            "InvalidArgs",
            "triangle_area expects triangle_area(x1, y1, x2, y2, x3, y3)",
        );
    }
    let mut coords = Vec::with_capacity(6);
    for a in &args {
        match resolve_rat(a, bindings, budget) {
            Ok(v) => coords.push(v),
            Err(e) => return e,
        }
    }
    let p1 = Point2Rat {
        x: coords[0].clone(),
        y: coords[1].clone(),
    };
    let p2 = Point2Rat {
        x: coords[2].clone(),
        y: coords[3].clone(),
    };
    let p3 = Point2Rat {
        x: coords[4].clone(),
        y: coords[5].clone(),
    };
    match triangle_area_2d(&p1, &p2, &p3, budget) {
        Ok(area) => ok_tag(&area.to_string()),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_point_line_dist2(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 5 {
        return err_tag(
            "InvalidArgs",
            "point_line_dist2 expects point_line_dist2(x0, y0, a, b, c)",
        );
    }
    let mut vals = Vec::with_capacity(5);
    for a in &args {
        match resolve_rat(a, bindings, budget) {
            Ok(v) => vals.push(v),
            Err(e) => return e,
        }
    }
    let p = Point2Rat {
        x: vals[0].clone(),
        y: vals[1].clone(),
    };
    match point_to_line_dist_sq_2d(&p, &vals[2], &vals[3], &vals[4], budget) {
        Ok(d2) => ok_tag(&d2.to_string()),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_bayes(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "bayes expects bayes(prior, likelihood, false_pos)");
    }
    let prior = match resolve_rat(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let lik = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let fp = match resolve_rat(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match bayes_posterior(&prior, &lik, &fp, budget) {
        Ok(post) => ok_tag(&post.to_string()),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_markov2(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "markov2 expects markov2(p01, p10)");
    }
    let p01 = match resolve_rat(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let p10 = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match markov_steady_state_2x2(&p01, &p10, budget) {
        Ok((pi0, pi1)) => ok_tag(&format!("[{pi0}, {pi1}]")),
        Err(e) => err_from_qedx(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_inertia(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "inertia expects inertia(shape, m, r)");
    }
    let Some(shape) = RigidBodyShape::parse_shape(args[0]) else {
        return err_tag("InvalidArgs", "unknown rigid body shape");
    };
    let m = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let r = match resolve_rat(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match moment_of_inertia(shape, &m, &r, budget) {
        Ok(val) => ok_tag(&val.to_string()),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_rolling_v2(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "rolling_v2 expects rolling_v2(shape, h, g)");
    }
    let Some(shape) = RigidBodyShape::parse_shape(args[0]) else {
        return err_tag("InvalidArgs", "unknown rigid body shape");
    };
    let h = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let g = match resolve_rat(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match rolling_incline_speed_sq(shape, &h, &g, budget) {
        Ok(val) => ok_tag(&val.to_string()),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_faraday_emf(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "faraday_emf expects faraday_emf(n_turns, dflux_dt)");
    }
    let n = match resolve_i64(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let dflux = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match faraday_emf(n, &dflux, budget) {
        Ok(emf) => ok_tag(&emf.to_string()),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_double_slit(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "double_slit expects double_slit(lambda, L, d)");
    }
    let lambda = match resolve_rat(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let dist_l = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let sep_d = match resolve_rat(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match double_slit_fringe_spacing(&lambda, &dist_l, &sep_d, budget) {
        Ok(dy) => ok_tag(&dy.to_string()),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_vsepr(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "vsepr expects vsepr(bonding_pairs, lone_pairs)");
    }
    let bp = match resolve_u32(args[0], bindings, budget) {
        Ok(v) if v <= 6 => v as u8,
        Ok(_) => return err_tag("InvalidArgs", "bonding_pairs out of range"),
        Err(e) => return e,
    };
    let lp = match resolve_u32(args[1], bindings, budget) {
        Ok(v) if v <= 6 => v as u8,
        Ok(_) => return err_tag("InvalidArgs", "lone_pairs out of range"),
        Err(e) => return e,
    };
    match vsepr_geometry(bp, lp) {
        Ok(v) => ok_tag(&format!(
            "{}, {} ({})",
            v.hybridization, v.molecular_geometry, v.ideal_angle
        )),
        Err(e) => err_from_chem(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_mech_classify(inner: &str, _bindings: &[(String, TirValue)], _budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag(
            "InvalidArgs",
            "mech_classify expects mech_classify(substrate, reagent, solvent)",
        );
    }
    match classify_sub_elim(args[0], args[1], args[2]) {
        Ok(out) => ok_tag(&format!(
            "{} ({}; {})",
            out.pathway, out.rate_law, out.stereochemistry
        )),
        Err(e) => err_from_chem(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_colligative_dt(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "colligative_dt expects colligative_dt(i, K, m)");
    }
    let i_val = match resolve_i64(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let k_val = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let m_val = match resolve_rat(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match colligative_delta_t(i_val, &k_val, &m_val, budget) {
        Ok(dt) => ok_tag(&dt.to_string()),
        Err(e) => err_from_chem(&e),
    }
}

fn exec_point_plane_dist2(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 7 {
        return err_tag(
            "InvalidArgs",
            "point_plane_dist2 expects point_plane_dist2(x0, y0, z0, a, b, c, d)",
        );
    }
    let mut vals = Vec::with_capacity(7);
    for raw in &args {
        match resolve_rat(raw, bindings, budget) {
            Ok(v) => vals.push(v),
            Err(e) => return e,
        }
    }
    let p = Point3Rat {
        x: vals[0].clone(),
        y: vals[1].clone(),
        z: vals[2].clone(),
    };
    match point_to_plane_dist_sq_3d(&p, &vals[3], &vals[4], &vals[5], &vals[6], budget) {
        Ok(d2) => ok_tag(&d2.to_string()),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_law_cosines_c2(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag(
            "InvalidArgs",
            "law_cosines_c2 expects law_cosines_c2(a, b, cos_t)",
        );
    }
    let a = match resolve_rat(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let b = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let cos_t = match resolve_rat(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match law_of_cosines_c_sq(&a, &b, &cos_t, budget) {
        Ok(c2) => ok_tag(&c2.to_string()),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_conic_e2(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "conic_e2 expects conic_e2(kind, a2, b2)");
    }
    let a2 = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let b2 = match resolve_rat(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match conic_eccentricity_sq(args[0], &a2, &b2, budget) {
        Ok(e2) => ok_tag(&e2.to_string()),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_recurrence_nth(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 5 {
        return err_tag(
            "InvalidArgs",
            "recurrence_nth expects recurrence_nth(p, q, a0, a1, n)",
        );
    }
    let p = match resolve_rat(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let q = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let a0 = match resolve_rat(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let a1 = match resolve_rat(args[3], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let n = match resolve_u32(args[4], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match linear_recurrence_nth(&p, &q, &a0, &a1, n, budget) {
        Ok(an) => ok_tag(&an.to_string()),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_gram_schmidt2(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag(
            "InvalidArgs",
            "gram_schmidt2 expects gram_schmidt2(u1, u2, v1, v2)",
        );
    }
    let mut vals = Vec::with_capacity(4);
    for raw in &args {
        match resolve_rat(raw, bindings, budget) {
            Ok(v) => vals.push(v),
            Err(e) => return e,
        }
    }
    match gram_schmidt_2d_orth(
        &[vals[0].clone(), vals[1].clone()],
        &[vals[2].clone(), vals[3].clone()],
        budget,
    ) {
        Ok([vx, vy]) => ok_tag(&format!("[{vx}, {vy}]")),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_binom_pmf(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "binom_pmf expects binom_pmf(n, k, p)");
    }
    let n = match resolve_u32(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let k = match resolve_u32(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let p = match resolve_rat(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match binomial_pmf(n, k, &p, budget) {
        Ok(prob) => ok_tag(&prob.to_string()),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_geom_pmf(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "geom_pmf expects geom_pmf(k, p)");
    }
    let k = match resolve_u32(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let p = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match geometric_pmf(k, &p, budget) {
        Ok(prob) => ok_tag(&prob.to_string()),
        Err(e) => err_from_qedx(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_kirchhoff2(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 5 {
        return err_tag(
            "InvalidArgs",
            "kirchhoff2 expects kirchhoff2(v1, v2, r1, r2, r3)",
        );
    }
    let mut vals = Vec::with_capacity(5);
    for raw in &args {
        match resolve_rat(raw, bindings, budget) {
            Ok(v) => vals.push(v),
            Err(e) => return e,
        }
    }
    match kirchhoff_two_loop(&vals[0], &vals[1], &vals[2], &vals[3], &vals[4], budget) {
        Ok((i1, i2)) => ok_tag(&format!("[{i1}, {i2}]")),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_kepler_t2_ratio(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag(
            "InvalidArgs",
            "kepler_t2_ratio expects kepler_t2_ratio(a1, a2)",
        );
    }
    let a1 = match resolve_rat(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let a2 = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match kepler_period_ratio_sq(&a1, &a2, budget) {
        Ok(r) => ok_tag(&r.to_string()),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_half_life(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "half_life expects half_life(n0, k)");
    }
    let n0 = match resolve_rat(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let k = match resolve_u32(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match radioactive_remaining(&n0, k, budget) {
        Ok(rem) => ok_tag(&rem.to_string()),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_cell_emf(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "cell_emf expects cell_emf(e_cat, e_an)");
    }
    let e_cat = match resolve_rat(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let e_an = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match standard_cell_potential(&e_cat, &e_an, budget) {
        Ok((ecell, spont)) => {
            let tag = if spont { "spontaneous" } else { "nonspontaneous" };
            ok_tag(&format!("{ecell} ({tag})"))
        }
        Err(e) => err_from_chem(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_cfse_oct(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "cfse_oct expects cfse_oct(d_e, field)");
    }
    let d_e = match resolve_u32(args[0], bindings, budget) {
        Ok(v) if v <= 10 => v as u8,
        Ok(_) => return err_tag("InvalidArgs", "d_e must be in 0..=10"),
        Err(e) => return e,
    };
    let field_s = args[1].trim().to_ascii_lowercase();
    let strong = match field_s.as_str() {
        "strong" | "low_spin" => true,
        "weak" | "high_spin" => false,
        _ => return err_tag("InvalidArgs", "field must be strong or weak"),
    };
    match octahedral_cfse_dq(d_e, strong, budget) {
        Ok((cfse, unpaired)) => ok_tag(&format!("{cfse} Dq; unpaired={unpaired}")),
        Err(e) => err_from_chem(&e),
    }
}

fn exec_ricci_2d(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag("InvalidArgs", "ricci_2d expects ricci_2d(g00, g11, u, v)");
    }
    let u_name = args[2].trim();
    let v_name = args[3].trim();
    let mut arena = ExprArena::new();
    let g00 = match parse_with_bindings(args[0], bindings, &[u_name, v_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let g11 = match parse_with_bindings(args[1], bindings, &[u_name, v_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let su = arena.intern_sym(u_name);
    let sv = arena.intern_sym(v_name);
    match ricci_scalar_2d_diagonal(&mut arena, [su, sv], g00, g11, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_lie_bracket(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "lie_bracket expects lie_bracket(alg, a, b)");
    }
    let Some(alg) = LieAlgebraKind::parse_kind(args[0]) else {
        return err_tag("InvalidArgs", "alg must be su2, so3, or sl2r");
    };
    let a = match resolve_usize(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let b = match resolve_usize(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match lie_bracket_basis(alg, a, b, budget) {
        Ok([c0, c1, c2]) => ok_tag(&format!("[{c0}, {c1}, {c2}]")),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_su2_casimir(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 1 {
        return err_tag("InvalidArgs", "su2_casimir expects su2_casimir(two_j)");
    }
    let two_j = match resolve_u32(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match su2_casimir_eigenvalue(two_j, budget) {
        Ok(v) => ok_tag(&v.to_string()),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_betti_check(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "betti_check expects betti_check(dk, dk1)");
    }
    let dk = match resolve_matrix(args[0], bindings, budget) {
        Ok(m) => m,
        Err(e) => return e,
    };
    let dk1 = match resolve_matrix(args[1], bindings, budget) {
        Ok(m) => m,
        Err(e) => return e,
    };
    match betti_number_from_boundaries(&dk, &dk1, budget) {
        Ok(beta) => ok_tag(&beta.to_string()),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_l2_inner(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 5 {
        return err_tag("InvalidArgs", "l2_inner expects l2_inner(f, g, x, a, b)");
    }
    let x_name = args[2].trim();
    let mut arena = ExprArena::new();
    let f = match parse_with_bindings(args[0], bindings, &[x_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let g = match parse_with_bindings(args[1], bindings, &[x_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let a = match parse_with_bindings(args[3], bindings, &[], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let b = match parse_with_bindings(args[4], bindings, &[], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let sx = arena.intern_sym(x_name);
    match l2_inner_product_poly(&mut arena, f, g, sx, a, b, budget) {
        Ok(res) => ok_tag(&format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_ito_sde(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 5 {
        return err_tag("InvalidArgs", "ito_sde expects ito_sde(f, mu, sigma, t, x)");
    }
    let t_name = args[3].trim();
    let x_name = args[4].trim();
    let mut arena = ExprArena::new();
    let f = match parse_with_bindings(args[0], bindings, &[t_name, x_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let mu = match parse_with_bindings(args[1], bindings, &[t_name, x_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let sigma = match parse_with_bindings(args[2], bindings, &[t_name, x_name], &mut arena, budget) {
        Ok(e) => e,
        Err(e) => return e,
    };
    let st = arena.intern_sym(t_name);
    let sx = arena.intern_sym(x_name);
    match ito_lemma_1d(&mut arena, f, mu, sigma, st, sx, budget) {
        Ok((dr, df)) => ok_tag(&format!(
            "drift={}; diff={}",
            format_expr(&arena, dr, FormatKind::Plain),
            format_expr(&arena, df, FormatKind::Plain)
        )),
        Err(e) => err_from_qedx(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_dirac_tr4(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag("InvalidArgs", "dirac_tr4 expects dirac_tr4(mu, nu, rho, sigma)");
    }
    let mut idx = [0usize; 4];
    for (slot, raw) in idx.iter_mut().zip(args.iter()) {
        match resolve_usize(raw, bindings, budget) {
            Ok(v) => *slot = v,
            Err(e) => return e,
        }
    }
    match dirac_trace_4(idx[0], idx[1], idx[2], idx[3], budget) {
        Ok(v) => ok_tag(&v.to_string()),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_fock_ladder(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "fock_ladder expects fock_ladder(op, n)");
    }
    let n = match resolve_u32(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match fock_ladder_action(args[0], n) {
        Ok(s) => ok_tag(&s),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_schwarzschild_z2(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 1 {
        return err_tag("InvalidArgs", "schwarzschild_z2 expects schwarzschild_z2(r_over_rs)");
    }
    let r = match resolve_rat(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match schwarzschild_redshift_sq(&r, budget) {
        Ok(v) => ok_tag(&v.to_string()),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_ve_count(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 5 {
        return err_tag("InvalidArgs", "ve_count expects ve_count(group, charge, x_lig, l_lig, cp)");
    }
    let grp = match resolve_u32(args[0], bindings, budget) {
        Ok(v) if v <= 20 => v as u8,
        Ok(_) => return err_tag("InvalidArgs", "metal group out of range"),
        Err(e) => return e,
    };
    let q = match resolve_i64(args[1], bindings, budget) {
        Ok(v) if (-8..=8).contains(&v) => v as i8,
        Ok(_) => return err_tag("InvalidArgs", "charge out of range"),
        Err(e) => return e,
    };
    let xl = match resolve_u32(args[2], bindings, budget) {
        Ok(v) if v <= 12 => v as u8,
        Ok(_) => return err_tag("InvalidArgs", "x_lig out of range"),
        Err(e) => return e,
    };
    let ll = match resolve_u32(args[3], bindings, budget) {
        Ok(v) if v <= 12 => v as u8,
        Ok(_) => return err_tag("InvalidArgs", "l_lig out of range"),
        Err(e) => return e,
    };
    let cp = match resolve_u32(args[4], bindings, budget) {
        Ok(v) if v <= 4 => v as u8,
        Ok(_) => return err_tag("InvalidArgs", "cp out of range"),
        Err(e) => return e,
    };
    match organometallic_electron_count(grp, q, xl, ll, cp) {
        Ok(rep) => ok_tag(&format!(
            "VE={}; OS={}; d{} ({})",
            rep.valence_electrons, rep.oxidation_state, rep.d_electrons, rep.status
        )),
        Err(e) => err_from_chem(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_cat_step(inner: &str, _bindings: &[(String, TirValue)], _budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 1 {
        return err_tag("InvalidArgs", "cat_step expects cat_step(step_kind)");
    }
    match catalytic_step_delta(args[0]) {
        Ok((dv, do_, dc)) => ok_tag(&format!("dVE={dv}, dOS={do_}, dCN={dc}")),
        Err(e) => err_from_chem(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_wh_electro(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "wh_electro expects wh_electro(pi_e, cond)");
    }
    let pi_e = match resolve_u32(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match woodward_hoffmann_electrocyclic(pi_e, args[1]) {
        Ok(s) => ok_tag(s),
        Err(e) => err_from_chem(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_wh_cyclo(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "wh_cyclo expects wh_cyclo(m_pi, n_pi, cond)");
    }
    let m_pi = match resolve_u32(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let n_pi = match resolve_u32(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match woodward_hoffmann_cycloaddition(m_pi, n_pi, args[2]) {
        Ok(s) => ok_tag(s),
        Err(e) => err_from_chem(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_secular2(inner: &str, bindings: &[(String, TirValue)], budget: &mut Budget) -> String {
    let args = split_top_args(inner);
    if args.len() != 3 {
        return err_tag("InvalidArgs", "secular2 expects secular2(alpha, beta, s)");
    }
    let alpha = match resolve_rat(args[0], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let beta = match resolve_rat(args[1], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let s = match resolve_rat(args[2], bindings, budget) {
        Ok(v) => v,
        Err(e) => return e,
    };
    match secular_2orbital_energies(&alpha, &beta, &s, budget) {
        Ok((eb, eab)) => ok_tag(&format!("[{eb}, {eab}]")),
        Err(e) => err_from_chem(&e),
    }
}

fn parse_sym_matrix_and_coords(
    mat_raw: &str,
    coords_raw: &str,
    arena: &mut ExprArena,
    budget: &mut Budget,
) -> Result<GeneralMetric, String> {
    let m = mat_raw.trim();
    if !(m.starts_with('[') && m.ends_with(']')) {
        return Err(err_tag("InvalidArgs", "metric matrix must be [[...], [...]]"));
    }
    let inner_m = &m[1..m.len() - 1];
    let row_strs = split_top_args(inner_m);
    if !(2..=4).contains(&row_strs.len()) {
        return Err(err_tag("InvalidArgs", "metric dimension must be 2..=4"));
    }
    let mut g = Vec::with_capacity(row_strs.len());
    for rs in row_strs {
        let r = rs.trim();
        if !(r.starts_with('[') && r.ends_with(']')) {
            return Err(err_tag("InvalidArgs", "metric row must be [...]"));
        }
        let cols = split_top_args(&r[1..r.len() - 1]);
        if cols.len() != g.capacity() {
            return Err(err_tag("InvalidArgs", "metric matrix must be square"));
        }
        let mut row = Vec::with_capacity(cols.len());
        for c in cols {
            match parse_expr(c.trim(), ParseMode::Lenient, arena, budget) {
                Ok(id) => row.push(id),
                Err(e) => return Err(err_tag("ParseError", &format!("{e}"))),
            }
        }
        g.push(row);
    }
    let cs = coords_raw.trim();
    let cs_inner = cs
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(cs);
    let coord_strs = split_top_args(cs_inner);
    if coord_strs.len() != g.len() {
        return Err(err_tag("InvalidArgs", "coords length must match metric dimension"));
    }
    let coords = coord_strs
        .into_iter()
        .map(|s| arena.intern_sym(s.trim()))
        .collect();
    Ok(GeneralMetric { coords, g })
}

fn exec_ricci_metric(
    inner: &str,
    _bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "ricci_metric expects ricci_metric([[...]], [coords])");
    }
    let mut arena = ExprArena::new();
    let metric = match parse_sym_matrix_and_coords(args[0], args[1], &mut arena, budget) {
        Ok(m) => m,
        Err(e) => return e,
    };
    match ricci_scalar_general(&mut arena, &metric, budget) {
        Ok(id) => ok_tag(&format_expr(&arena, id, FormatKind::Plain)),
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_einstein_metric(
    inner: &str,
    _bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag(
            "InvalidArgs",
            "einstein_metric expects einstein_metric([[...]], [coords])",
        );
    }
    let mut arena = ExprArena::new();
    let metric = match parse_sym_matrix_and_coords(args[0], args[1], &mut arena, budget) {
        Ok(m) => m,
        Err(e) => return e,
    };
    match einstein_tensor_general(&mut arena, &metric, budget) {
        Ok(mat) => {
            let rows: Vec<String> = mat
                .into_iter()
                .map(|row| {
                    let cols: Vec<String> = row
                        .into_iter()
                        .map(|id| format_expr(&arena, id, FormatKind::Plain))
                        .collect();
                    format!("[{}]", cols.join(", "))
                })
                .collect();
            ok_tag(&format!("[{}]", rows.join(", ")))
        }
        Err(e) => err_from_qedx(&e),
    }
}

fn exec_lie_su3_bracket(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "lie_su3_bracket expects lie_su3_bracket(a, b)");
    }
    let a = match resolve_usize(args[0], bindings, budget) {
        Ok(v) if v < 8 => v,
        Ok(_) => return err_tag("DomainError", "su(3) index must be in 0..=7"),
        Err(e) => return e,
    };
    let b = match resolve_usize(args[1], bindings, budget) {
        Ok(v) if v < 8 => v,
        Ok(_) => return err_tag("DomainError", "su(3) index must be in 0..=7"),
        Err(e) => return e,
    };
    let mut arena = ExprArena::new();
    match lie_su3_bracket(&mut arena, a, b, budget) {
        Ok(terms) if terms.is_empty() => ok_tag("0"),
        Ok(terms) => {
            let parts: Vec<String> = terms
                .into_iter()
                .map(|(c, id)| format!("({})*T_{c}", format_expr(&arena, id, FormatKind::Plain)))
                .collect();
            ok_tag(&parts.join(" + "))
        }
        Err(e) => err_from_qedx(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_dirac_slash4(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag(
            "InvalidArgs",
            "dirac_slash4 expects dirac_slash4([p1], [p2], [p3], [p4])",
        );
    }
    let mut vecs = Vec::with_capacity(4);
    for a in args {
        let v = match resolve_rat_vec(a, bindings, budget) {
            Ok(v) if v.len() == 4 => [v[0].clone(), v[1].clone(), v[2].clone(), v[3].clone()],
            Ok(_) => return err_tag("InvalidArgs", "each 4-momentum must have length 4"),
            Err(e) => return e,
        };
        vecs.push(v);
    }
    match dirac_trace_slashed_4(&vecs[0], &vecs[1], &vecs[2], &vecs[3], budget) {
        Ok(r) => ok_tag(&r.to_string()),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_dirac_g5(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 4 {
        return err_tag("InvalidArgs", "dirac_g5 expects dirac_g5(mu, nu, rho, sigma)");
    }
    let mut idx = [0usize; 4];
    for i in 0..4 {
        idx[i] = match resolve_usize(args[i], bindings, budget) {
            Ok(v) => v,
            Err(e) => return e,
        };
    }
    match dirac_trace_gamma5_4(idx[0], idx[1], idx[2], idx[3]) {
        Ok(0) => ok_tag("0"),
        Ok(c) => ok_tag(&format!("{c}*i")),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "phys")]
fn exec_wick_boson(
    inner: &str,
    _bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let ops = match parse_boson_ops(inner) {
        Ok(v) => v,
        Err(e) => return err_from_phys(&e),
    };
    match wick_vev_boson(&ops, budget) {
        Ok(v) => ok_tag(&v.to_string()),
        Err(e) => err_from_phys(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_smiles_react(
    inner: &str,
    _bindings: &[(String, TirValue)],
    _budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 2 {
        return err_tag("InvalidArgs", "smiles_react expects smiles_react(smiles, reagent)");
    }
    match apply_smiles_reaction(args[0].trim(), args[1].trim()) {
        Ok(res) => ok_tag(&format!("{} ({})", res.product_smiles, res.hill_formula)),
        Err(e) => err_from_chem(&e),
    }
}

#[cfg(feature = "chem")]
fn exec_cip_stereo(
    inner: &str,
    _bindings: &[(String, TirValue)],
    _budget: &mut Budget,
) -> String {
    let smi = inner.trim();
    if smi.is_empty() {
        return err_tag("InvalidArgs", "cip_stereo expects cip_stereo(smiles)");
    }
    let g = match MolGraph::from_smiles(smi) {
        Ok(g) => g,
        Err(e) => return err_from_chem(&e),
    };
    let mut tags: Vec<&'static str> = Vec::new();
    for (_, rs) in cip_rs_centers(&g) {
        tags.push(rs);
    }
    for (_, _, ez) in cip_ez_alkenes(&g) {
        tags.push(ez);
    }
    if tags.is_empty() {
        ok_tag("achiral")
    } else {
        ok_tag(&tags.join(","))
    }
}

#[cfg(feature = "chem")]
fn exec_ve_count_ext(
    inner: &str,
    bindings: &[(String, TirValue)],
    budget: &mut Budget,
) -> String {
    let args = split_top_args(inner);
    if args.len() != 8 {
        return err_tag(
            "InvalidArgs",
            "ve_count_ext expects ve_count_ext(group, charge, x, l, allyl, cp, arene, mm)",
        );
    }
    let grp = match resolve_u32(args[0], bindings, budget) {
        Ok(v) if v <= 12 => v as u8,
        Ok(_) => return err_tag("InvalidArgs", "group out of range"),
        Err(e) => return e,
    };
    let q = match resolve_i64(args[1], bindings, budget) {
        Ok(v) if (-4..=6).contains(&v) => v as i8,
        Ok(_) => return err_tag("InvalidArgs", "charge out of range"),
        Err(e) => return e,
    };
    let mut counts = [0u8; 6];
    for i in 0..6 {
        counts[i] = match resolve_u32(args[i + 2], bindings, budget) {
            Ok(v) if v <= 12 => v as u8,
            Ok(_) => return err_tag("InvalidArgs", "ligand/bond count out of range"),
            Err(e) => return e,
        };
    }
    match organometallic_electron_count_ext(
        grp, q, counts[0], counts[1], counts[2], counts[3], counts[4], counts[5],
    ) {
        Ok(rep) => ok_tag(&format!(
            "VE={}; OS={}; d{} ({})",
            rep.valence_electrons, rep.oxidation_state, rep.d_electrons, rep.status
        )),
        Err(e) => err_from_chem(&e),
    }
}
