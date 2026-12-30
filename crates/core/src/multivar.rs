use alloc::vec;
use alloc::vec::Vec;

use crate::ast::{ExprArena, ExprId, ExprNode, SymId};
use crate::budget::Budget;
use crate::calculus::{diff, gradient, hessian, is_free_of, substitute};
use crate::error::{QedxError, QedxResult};
use crate::groebner::{MonomialOrder, MultiPoly, groebner_basis};
use crate::identities::simplify_identities;
use crate::num::ExactRat;
use crate::simplify::simplify;
use crate::solve::{EquationSolution, QuadMethod, solve_equation};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SylvesterKind {
    LocalMin,
    LocalMax,
    Saddle,
    Degenerate,
}

/// 3D symbolic curl `∇ × F = (∂Fz/∂y - ∂Fy/∂z, ∂Fx/∂z - ∂Fz/∂x, ∂Fy/∂x - ∂Fx/∂y)`.
pub fn curl(
    arena: &mut ExprArena,
    f_vec: [ExprId; 3],
    vars: [SymId; 3],
    budget: &mut Budget,
) -> QedxResult<[ExprId; 3]> {
    let [fx, fy, fz] = f_vec;
    let [x, y, z] = vars;

    let dfz_dy = diff(arena, fz, y, budget)?;
    let dfy_dz = diff(arena, fy, z, budget)?;
    let c0_raw = arena.sub(dfz_dy, dfy_dz, budget)?;

    let dfx_dz = diff(arena, fx, z, budget)?;
    let dfz_dx = diff(arena, fz, x, budget)?;
    let c1_raw = arena.sub(dfx_dz, dfz_dx, budget)?;

    let dfy_dx = diff(arena, fy, x, budget)?;
    let dfx_dy = diff(arena, fx, y, budget)?;
    let c2_raw = arena.sub(dfy_dx, dfx_dy, budget)?;

    Ok([
        simplify_identities(arena, c0_raw, budget)?.final_expr,
        simplify_identities(arena, c1_raw, budget)?.final_expr,
        simplify_identities(arena, c2_raw, budget)?.final_expr,
    ])
}

/// Symbolic scalar Laplacian `∇²f = ∑ ∂²f / ∂x_i²`.
pub fn laplacian(
    arena: &mut ExprArena,
    expr: ExprId,
    vars: &[SymId],
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    if vars.is_empty() {
        return arena.int(0, budget);
    }
    let mut terms = Vec::with_capacity(vars.len());
    for &v in vars {
        let d1 = diff(arena, expr, v, budget)?;
        let d2 = diff(arena, d1, v, budget)?;
        terms.push(d2);
    }
    let sum = arena.add(terms, budget)?;
    Ok(simplify_identities(arena, sum, budget)?.final_expr)
}

/// Symbolic directional derivative `D_v f = ∇f · dir` (or normalized `∇f · (dir / ||dir||)`).
pub fn directional_derivative(
    arena: &mut ExprArena,
    expr: ExprId,
    vars: &[SymId],
    dir: &[ExprId],
    normalize: bool,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    if vars.len() != dir.len() {
        return Err(QedxError::DomainError(
            "directional derivative requires dir length to match vars",
        ));
    }
    let g = gradient(arena, expr, vars, budget)?;
    let mut dot_terms = Vec::with_capacity(vars.len());
    for (&gi, &di) in g.iter().zip(dir.iter()) {
        dot_terms.push(arena.mul(vec![gi, di], budget)?);
    }
    let dot = arena.add(dot_terms, budget)?;
    if !normalize {
        return Ok(simplify_identities(arena, dot, budget)?.final_expr);
    }
    let two = arena.int(2, budget)?;
    let mut sq_terms = Vec::with_capacity(dir.len());
    for &di in dir {
        sq_terms.push(arena.pow(di, two, budget)?);
    }
    let norm_sq = arena.add(sq_terms, budget)?;
    let norm = arena.unary(crate::ast::UnaryOp::Sqrt, norm_sq, budget)?;
    let out = arena.div(dot, norm, budget)?;
    Ok(simplify_identities(arena, out, budget)?.final_expr)
}

/// Evaluate an `ExprId` to an exact rational at a rational variable assignment if all operations are rational.
pub(crate) fn eval_at_rat(
    arena: &mut ExprArena,
    expr: ExprId,
    pt: &[(SymId, ExactRat)],
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    let mut cur = expr;
    for (sym, val) in pt {
        let val_id = arena.rat(val.clone(), budget)?;
        cur = substitute(arena, cur, *sym, val_id, budget)?;
    }
    let simp = simplify_identities(arena, cur, budget)?.final_expr;
    let simp2 = simplify(arena, simp, budget)?.final_expr;
    match arena.node(simp2) {
        ExprNode::Rat(r) => Ok(r.clone()),
        _ => Err(QedxError::DomainError(
            "expression did not evaluate to exact rational at point",
        )),
    }
}

/// Classify a critical point of `f` using exact rational symmetric congruence (inertia `(n+, n-, n0)`)
/// on the Hessian `H(f)` at `pt`, after verifying `grad f(pt) == 0`.
pub fn classify_hessian_sylvester(
    arena: &mut ExprArena,
    f: ExprId,
    vars: &[SymId],
    pt: &[(SymId, ExactRat)],
    budget: &mut Budget,
) -> QedxResult<SylvesterKind> {
    let n = vars.len();
    if n == 0 {
        return Ok(SylvesterKind::Degenerate);
    }
    let g_exprs = gradient(arena, f, vars, budget)?;
    for &gi in &g_exprs {
        let gv = eval_at_rat(arena, gi, pt, budget)?;
        if !gv.is_zero() {
            return Err(QedxError::DomainError(
                "point is not a critical point (gradient is non-zero)",
            ));
        }
    }

    let h_exprs = hessian(arena, f, vars, budget)?;
    let mut h = vec![vec![ExactRat::zero(); n]; n];
    for (i, row) in h_exprs.iter().enumerate() {
        for (j, &cell) in row.iter().enumerate() {
            h[i][j] = eval_at_rat(arena, cell, pt, budget)?;
        }
    }

    // Exact symmetric congruence P * H * P^T = D to compute inertia (n_plus, n_minus, n_zero)
    let mut n_plus = 0usize;
    let mut n_minus = 0usize;
    for k in 0..n {
        if h[k][k].is_zero() {
            if let Some(j) = ((k + 1)..n).find(|&j| !h[j][j].is_zero()) {
                h.swap(k, j);
                for row in &mut h {
                    row.swap(k, j);
                }
            } else if let Some(j) = ((k + 1)..n).find(|&j| !h[k][j].is_zero()) {
                // Symmetric congruence: row_k += row_j, then col_k += col_j => h[k][k] = 2 * h[k][j] != 0
                #[allow(clippy::needless_range_loop)]
                for c in k..n {
                    let add_v = h[j][c].clone();
                    h[k][c] = h[k][c].add(&add_v, budget)?;
                }
                for row in h.iter_mut().take(n).skip(k) {
                    let add_v = row[j].clone();
                    row[k] = row[k].add(&add_v, budget)?;
                }
            } else {
                continue;
            }
        }
        let piv = h[k][k].clone();
        if piv.is_neg() {
            n_minus += 1;
        } else {
            n_plus += 1;
        }
        let piv_row: Vec<ExactRat> = h[k][k..n].to_vec();
        #[allow(clippy::needless_range_loop)]
        for i in (k + 1)..n {
            if h[i][k].is_zero() {
                continue;
            }
            let factor = h[i][k].div(&piv, budget)?;
            for (c_off, pv) in piv_row.iter().enumerate() {
                let c = k + c_off;
                let sub = factor.mul(pv, budget)?;
                h[i][c] = h[i][c].sub(&sub, budget)?;
            }
            h[k][i] = ExactRat::zero();
        }
    }

    if n_plus == n {
        Ok(SylvesterKind::LocalMin)
    } else if n_minus == n {
        Ok(SylvesterKind::LocalMax)
    } else if n_plus > 0 && n_minus > 0 {
        Ok(SylvesterKind::Saddle)
    } else {
        Ok(SylvesterKind::Degenerate)
    }
}

/// Exact 2D Lagrange multiplier critical points `(x, y, f(x, y))` for `f(x, y)` subject to `g(x, y) = 0`.
/// Handles linear/quadratic objectives under linear constraints (`a*x + b*y + c = 0`)
/// and concentric circular/elliptic constraints where `fx*gy - fy*gx = 0` yields rational/linear elimination.
pub fn lagrange_multipliers_2d(
    arena: &mut ExprArena,
    f: ExprId,
    g: ExprId,
    x: SymId,
    y: SymId,
    budget: &mut Budget,
) -> QedxResult<Vec<(ExactRat, ExactRat, ExactRat)>> {
    let fx = diff(arena, f, x, budget)?;
    let fy = diff(arena, f, y, budget)?;
    let gx = diff(arena, g, x, budget)?;
    let gy = diff(arena, g, y, budget)?;

    // Elimination condition `det([fx, fy; gx, gy]) = fx*gy - fy*gx = 0`
    let p1 = arena.mul(vec![fx, gy], budget)?;
    let p2 = arena.mul(vec![fy, gx], budget)?;
    let cross = arena.sub(p1, p2, budget)?;
    let cross_simp = simplify_identities(arena, cross, budget)?.final_expr;

    // Strategy 1: Solve linear constraint `g(x,y) = 0` for `y` (or `x`)
    let mut candidates: Vec<(ExactRat, ExactRat)> = Vec::new();
    if let Ok(sol_y) = try_solve_linear_in_var(arena, g, y, budget) {
        let g_sub = substitute(arena, cross_simp, y, sol_y, budget)?;
        let xs = extract_rational_roots(arena, g_sub, x, budget)?;
        for xv in xs {
            let yv = eval_at_rat(arena, sol_y, &[(x, xv.clone())], budget)?;
            candidates.push((xv, yv));
        }
    } else if let Ok(sol_x) = try_solve_linear_in_var(arena, g, x, budget) {
        let g_sub = substitute(arena, cross_simp, x, sol_x, budget)?;
        let ys = extract_rational_roots(arena, g_sub, y, budget)?;
        for yv in ys {
            let xv = eval_at_rat(arena, sol_x, &[(y, yv.clone())], budget)?;
            candidates.push((xv, yv));
        }
    } else if is_free_of(arena, cross_simp, x) || !cross_factors_cleanly(arena, cross_simp, g, x, y, budget, &mut candidates)? {
        // Strategy 2: Try solving `cross = 0` linearly for `y` or `x` and substituting into `g = 0`
        if let Ok(sol_y) = try_solve_linear_in_var(arena, cross_simp, y, budget) {
            let g_sub = substitute(arena, g, y, sol_y, budget)?;
            let xs = extract_rational_roots(arena, g_sub, x, budget)?;
            for xv in xs {
                let yv = eval_at_rat(arena, sol_y, &[(x, xv.clone())], budget)?;
                candidates.push((xv, yv));
            }
        } else if let Ok(sol_x) = try_solve_linear_in_var(arena, cross_simp, x, budget) {
            let g_sub = substitute(arena, g, x, sol_x, budget)?;
            let ys = extract_rational_roots(arena, g_sub, y, budget)?;
            for yv in ys {
                let xv = eval_at_rat(arena, sol_x, &[(y, yv.clone())], budget)?;
                candidates.push((xv, yv));
            }
        }
    }

    // Strategy 3: General polynomial Gröbner elimination in Lex(x > y) (handles ellipses, hyperbolas, coupled quadratics)
    if candidates.is_empty()
        && let (Ok(mp_cross), Ok(mp_g)) = (
            MultiPoly::from_expr(arena, cross_simp, &[x, y], MonomialOrder::Lex, budget),
            MultiPoly::from_expr(arena, g, &[x, y], MonomialOrder::Lex, budget),
        )
        && let Ok(gb) = groebner_basis(&[mp_cross, mp_g], budget)
    {
        for b in &gb {
            let b_expr = b.to_expr(arena, &[x, y], budget)?;
            if is_free_of(arena, b_expr, x) && !is_free_of(arena, b_expr, y) {
                let ys = extract_rational_roots(arena, b_expr, y, budget)?;
                for yv in ys {
                    let y_id = arena.rat(yv.clone(), budget)?;
                    let g_sub = substitute(arena, g, y, y_id, budget)?;
                    let xs = extract_rational_roots(arena, g_sub, x, budget)?;
                    for xv in xs {
                        let c_val = eval_at_rat(arena, cross_simp, &[(x, xv.clone()), (y, yv.clone())], budget)?;
                        if c_val.is_zero() {
                            candidates.push((xv, yv.clone()));
                        }
                    }
                }
            }
        }
    }

    if candidates.is_empty() {
        return Err(QedxError::DomainError(
            "could not isolate rational Lagrange multiplier critical points",
        ));
    }

    let mut out = Vec::new();
    for (xv, yv) in candidates {
        // Dedup, verify g(xv, yv) == 0, and enforce LICQ (grad g != 0)
        let g_val = eval_at_rat(arena, g, &[(x, xv.clone()), (y, yv.clone())], budget)?;
        if !g_val.is_zero() {
            continue;
        }
        let gx_val = eval_at_rat(arena, gx, &[(x, xv.clone()), (y, yv.clone())], budget)?;
        let gy_val = eval_at_rat(arena, gy, &[(x, xv.clone()), (y, yv.clone())], budget)?;
        if gx_val.is_zero() && gy_val.is_zero() {
            continue;
        }
        let f_val = eval_at_rat(arena, f, &[(x, xv.clone()), (y, yv.clone())], budget)?;
        if !out.iter().any(|(ox, oy, _)| *ox == xv && *oy == yv) {
            out.push((xv, yv, f_val));
        }
    }
    if out.is_empty() {
        return Err(QedxError::DomainError(
            "no rational critical points satisfied constraint g = 0",
        ));
    }
    Ok(out)
}

/// Symbolic 2D Lagrange multiplier critical points `(x, y, f(x, y))` including quadratic surds/radicals.
pub fn lagrange_multipliers_2d_exact(
    arena: &mut ExprArena,
    f: ExprId,
    g: ExprId,
    x: SymId,
    y: SymId,
    budget: &mut Budget,
) -> QedxResult<Vec<(ExprId, ExprId, ExprId)>> {
    let fx = diff(arena, f, x, budget)?;
    let fy = diff(arena, f, y, budget)?;
    let gx = diff(arena, g, x, budget)?;
    let gy = diff(arena, g, y, budget)?;
    let p1 = arena.mul(vec![fx, gy], budget)?;
    let p2 = arena.mul(vec![fy, gx], budget)?;
    let cross = arena.sub(p1, p2, budget)?;
    let cross_simp = simplify_identities(arena, cross, budget)?.final_expr;

    let pts = crate::solve::solve_system_2x2(arena, cross_simp, g, x, y, budget)?;
    if pts.is_empty() {
        return Err(QedxError::DomainError(
            "no Lagrange multiplier critical points satisfied constraint g = 0",
        ));
    }
    let mut out = Vec::with_capacity(pts.len());
    for (xv, yv) in pts {
        let fx_sub = substitute(arena, f, x, xv, budget)?;
        let fxy_sub = substitute(arena, fx_sub, y, yv, budget)?;
        let f_val = simplify_identities(arena, fxy_sub, budget)?.final_expr;
        if !out.iter().any(|(ox, oy, _)| *ox == xv && *oy == yv) {
            out.push((xv, yv, f_val));
        }
    }
    Ok(out)
}

fn cross_factors_cleanly(
    arena: &mut ExprArena,
    cross: ExprId,
    g: ExprId,
    x: SymId,
    y: SymId,
    budget: &mut Budget,
    candidates: &mut Vec<(ExactRat, ExactRat)>,
) -> QedxResult<bool> {
    // Handle axis-aligned decoupling e.g. `x * y = 0` or `(x - x0) * (...) = 0`
    if let ExprNode::Mul(factors) = arena.node(cross).clone() {
        let mut any = false;
        for f in factors {
            if is_free_of(arena, f, x) && is_free_of(arena, f, y) {
                continue;
            }
            if let Ok(sol_y) = try_solve_linear_in_var(arena, f, y, budget) {
                let g_sub = substitute(arena, g, y, sol_y, budget)?;
                if let Ok(xs) = extract_rational_roots(arena, g_sub, x, budget) {
                    for xv in xs {
                        if let Ok(yv) = eval_at_rat(arena, sol_y, &[(x, xv.clone())], budget) {
                            candidates.push((xv, yv.clone()));
                            any = true;
                        }
                    }
                }
            } else if let Ok(sol_x) = try_solve_linear_in_var(arena, f, x, budget) {
                let g_sub = substitute(arena, g, x, sol_x, budget)?;
                if let Ok(ys) = extract_rational_roots(arena, g_sub, y, budget) {
                    for yv in ys {
                        if let Ok(xv) = eval_at_rat(arena, sol_x, &[(y, yv.clone())], budget) {
                            candidates.push((xv, yv.clone()));
                            any = true;
                        }
                    }
                }
            }
        }
        return Ok(any);
    }
    Ok(false)
}

/// Check if `expr = a*var + b = 0` with `a` nonzero and return `-b / a`.
fn try_solve_linear_in_var(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let a = diff(arena, expr, var, budget)?;
    if !is_free_of(arena, a, var) {
        return Err(QedxError::DomainError("not linear in target variable"));
    }
    let a_simp = simplify_identities(arena, a, budget)?.final_expr;
    if let ExprNode::Rat(r) = arena.node(a_simp)
        && r.is_zero()
    {
        return Err(QedxError::DomainError("zero coefficient"));
    }
    let zero = arena.int(0, budget)?;
    let b = substitute(arena, expr, var, zero, budget)?;
    let neg_b = arena.neg(b, budget)?;
    let sol = arena.div(neg_b, a_simp, budget)?;
    Ok(simplify_identities(arena, sol, budget)?.final_expr)
}

fn extract_rational_roots(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    budget: &mut Budget,
) -> QedxResult<Vec<ExactRat>> {
    let zero = arena.int(0, budget)?;
    let res = solve_equation(arena, expr, zero, var, QuadMethod::QuadraticFormula, budget)?;
    match res.solution {
        EquationSolution::Roots(roots) => {
            let mut out = Vec::new();
            for r in roots {
                let rs = simplify(arena, r, budget)?.final_expr;
                if let ExprNode::Rat(rv) = arena.node(rs) {
                    out.push(rv.clone());
                }
            }
            Ok(out)
        }
        _ => Ok(Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::ExactRat;

    #[test]
    fn curl_of_conservative_grad_is_zero_and_rotational_field_is_exact() {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();
        let x = arena.intern_sym("x");
        let y = arena.intern_sym("y");
        let z = arena.intern_sym("z");
        let vx = arena.sym_var(x, &mut budget).unwrap();
        let vy = arena.sym_var(y, &mut budget).unwrap();
        let vz = arena.sym_var(z, &mut budget).unwrap();

        // F = (-y, x, 0) -> curl F = (0, 0, 2)
        let neg_y = arena.neg(vy, &mut budget).unwrap();
        let zero = arena.int(0, &mut budget).unwrap();
        let c = curl(&mut arena, [neg_y, vx, zero], [x, y, z], &mut budget).unwrap();
        assert_eq!(arena.node(c[0]), &ExprNode::Rat(ExactRat::zero()));
        assert_eq!(arena.node(c[1]), &ExprNode::Rat(ExactRat::zero()));
        assert_eq!(arena.node(c[2]), &ExprNode::Rat(ExactRat::from_i64(2)));

        // Harmonic function f = x^2 - y^2 -> Laplacian(f) = 0
        let two = arena.int(2, &mut budget).unwrap();
        let x2 = arena.pow(vx, two, &mut budget).unwrap();
        let y2 = arena.pow(vy, two, &mut budget).unwrap();
        let harm = arena.sub(x2, y2, &mut budget).unwrap();
        let lap = laplacian(&mut arena, harm, &[x, y, z], &mut budget).unwrap();
        assert_eq!(arena.node(lap), &ExprNode::Rat(ExactRat::zero()));
        let _ = vz;
    }

    #[test]
    fn sylvester_and_lagrange_2d_exact() {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();
        let x = arena.intern_sym("x");
        let y = arena.intern_sym("y");
        let vx = arena.sym_var(x, &mut budget).unwrap();
        let vy = arena.sym_var(y, &mut budget).unwrap();
        let two = arena.int(2, &mut budget).unwrap();
        let x2 = arena.pow(vx, two, &mut budget).unwrap();
        let y2 = arena.pow(vy, two, &mut budget).unwrap();

        // f = x^2 + 2*y^2 at (0,0) -> LocalMin
        let ty2 = arena.mul(vec![two, y2], &mut budget).unwrap();
        let f = arena.add(vec![x2, ty2], &mut budget).unwrap();
        let kind = classify_hessian_sylvester(
            &mut arena,
            f,
            &[x, y],
            &[(x, ExactRat::zero()), (y, ExactRat::zero())],
            &mut budget,
        )
        .unwrap();
        assert_eq!(kind, SylvesterKind::LocalMin);

        // Minimize f = x^2 + y^2 subject to g = x + y - 4 = 0 -> (2, 2, 8)
        let circ = arena.add(vec![x2, y2], &mut budget).unwrap();
        let four = arena.int(4, &mut budget).unwrap();
        let xpy = arena.add(vec![vx, vy], &mut budget).unwrap();
        let g = arena.sub(xpy, four, &mut budget).unwrap();
        let pts = lagrange_multipliers_2d(&mut arena, circ, g, x, y, &mut budget).unwrap();
        assert_eq!(pts.len(), 1);
        assert_eq!(
            pts[0],
            (
                ExactRat::from_i64(2),
                ExactRat::from_i64(2),
                ExactRat::from_i64(8)
            )
        );

        // Ellipse Groebner elimination: x*y on x^2 + 4*y^2 - 8 = 0 -> extrema at (±2, ±1), f = ±2
        let four_y2 = arena.mul(vec![four, y2], &mut budget).unwrap();
        let eight = arena.int(8, &mut budget).unwrap();
        let ell_sum = arena.add(vec![x2, four_y2], &mut budget).unwrap();
        let g_ell = arena.sub(ell_sum, eight, &mut budget).unwrap();
        let f_xy = arena.mul(vec![vx, vy], &mut budget).unwrap();
        let ell_pts = lagrange_multipliers_2d(&mut arena, f_xy, g_ell, x, y, &mut budget).unwrap();
        assert_eq!(ell_pts.len(), 4);
        assert!(ell_pts.contains(&(ExactRat::from_i64(2), ExactRat::one(), ExactRat::from_i64(2))));

        // Saddle with zero leading principal minor: f = x*y at (0,0) -> Saddle (NOT Degenerate!)
        let k_xy = classify_hessian_sylvester(
            &mut arena,
            f_xy,
            &[x, y],
            &[(x, ExactRat::zero()), (y, ExactRat::zero())],
            &mut budget,
        )
        .unwrap();
        assert_eq!(k_xy, SylvesterKind::Saddle);

        // 3D indefinite degenerate: f = x^2 - y^2 at (0,0,0) -> Saddle (n+=1, n-=1, n0=1)
        let z = arena.intern_sym("z");
        let x2_m_y2 = arena.sub(x2, y2, &mut budget).unwrap();
        let k_indef = classify_hessian_sylvester(
            &mut arena,
            x2_m_y2,
            &[x, y, z],
            &[(x, ExactRat::zero()), (y, ExactRat::zero()), (z, ExactRat::zero())],
            &mut budget,
        )
        .unwrap();
        assert_eq!(k_indef, SylvesterKind::Saddle);

        // Truly degenerate: f = x^2 + y^4 at (0,0) -> Degenerate
        let y4 = arena.pow(vy, four, &mut budget).unwrap();
        let f_deg = arena.add(vec![x2, y4], &mut budget).unwrap();
        let k_deg = classify_hessian_sylvester(
            &mut arena,
            f_deg,
            &[x, y],
            &[(x, ExactRat::zero()), (y, ExactRat::zero())],
            &mut budget,
        )
        .unwrap();
        assert_eq!(k_deg, SylvesterKind::Degenerate);

        // Non-critical point rejected
        assert!(classify_hessian_sylvester(
            &mut arena,
            circ,
            &[x, y],
            &[(x, ExactRat::one()), (y, ExactRat::zero())],
            &mut budget,
        ).is_err());

        // LICQ singular cusp g = y^2 - x^3 at (0,0) must NOT be returned;
        // genuine non-singular point (4/9, -8/27) where grad g = (-16/27, -16/27) IS kept
        let three = arena.int(3, &mut budget).unwrap();
        let x3 = arena.pow(vx, three, &mut budget).unwrap();
        let g_cusp = arena.sub(y2, x3, &mut budget).unwrap();
        let cusp_pts = lagrange_multipliers_2d(&mut arena, xpy, g_cusp, x, y, &mut budget).unwrap();
        assert!(!cusp_pts.iter().any(|(xv, yv, _)| xv.is_zero() && yv.is_zero()));
        let expected_x = ExactRat::new(
            crate::num::ExactInt::from_i64(4),
            crate::num::ExactInt::from_i64(9),
            &mut budget,
        )
        .unwrap();
        let expected_y = ExactRat::new(
            crate::num::ExactInt::from_i64(-8),
            crate::num::ExactInt::from_i64(27),
            &mut budget,
        )
        .unwrap();
        assert!(cusp_pts.iter().any(|(xv, yv, _)| *xv == expected_x && *yv == expected_y));
    }
}
